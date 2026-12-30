"""VoiceStudio Qwen3-TTS 1.7B Direct Batched GPU Worker.

Standalone binary-framed sidecar speaking the exact 4-byte big-endian (`!I`) JSON
wire protocol:
  ready, ping/pong, synthesize -> progress* -> audio | error,
  synthesize_batch -> progress* -> audio_batch | error, shutdown

Features:
  - Redirects FD 1 -> stderr BEFORE importing torch / qwen_tts so SoX / flash-attn /
    HuggingFace warnings NEVER corrupt binary frames.
  - Enables CUDA Ada Lovelace TF32 + cuDNN benchmark + high matmul precision.
  - Loads Qwen3-TTS-12Hz-1.7B-Base in bfloat16 with PyTorch SDPA (~4.0 GB VRAM).
  - Caches GPU `voice_clone_prompt` (LRU up to 6 voices keyed by file stat + ref_text).
  - Supports native multi-phrase GPU batching (`synthesize_batch`) for ~0.9x RTF on RTX 4060!
"""
from __future__ import annotations

import base64
from collections import OrderedDict
import contextlib
import functools
import hashlib
import json
import os
import re
import struct
import sys
import threading
import time
import traceback

MAX_FRAME_BYTES = 64 * 1024 * 1024
QWEN3_SAMPLE_RATE = 24_000
_HEARTBEAT_S = 5.0
_PROMPT_CACHE_MAX = 12
_SPEAKER_EMB_CACHE_MAX = 12
_DEFAULT_ANCHOR_WEIGHT = 0.85
_STYLE_ANCHOR_WEIGHTS = {
    "amused": 0.25,
    "whisper": 0.30,
}


def _resolve_anchor_weight(style_key: str | None, explicit_val) -> float:
    if explicit_val is not None:
        return _clamp_anchor_weight(explicit_val)
    key = (style_key or "").strip().lower()
    if key in _STYLE_ANCHOR_WEIGHTS:
        return _STYLE_ANCHOR_WEIGHTS[key]
    return _DEFAULT_ANCHOR_WEIGHT
_ROLLING_MIN_FRAMES = 24
_ROLLING_MAX_FRAMES = 320
_ROLLING_MAX_DEPTH = 3
_URL_RE = re.compile(r"^[a-z][a-z0-9+.\-]*://", re.IGNORECASE)
_MULTI_DIGIT_RE = re.compile(r"\d{2,}")
_DEFAULT_REPO = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"

_MODEL = None
_BASE_SNAPSHOT_DIR: str | None = None
_ACTIVE_LORA_KEY: tuple[str, int, int] | None = None
_ACTIVE_LORA_MODIFIED: list[str] = []
_ACTIVE_LORA_FALLBACK_DELTAS: dict[str, object] = {}
_PROMPT_CACHE: OrderedDict[tuple, object] = OrderedDict()
_SPEAKER_EMB_CACHE: OrderedDict[tuple, object] = OrderedDict()
_CP_GRAPH_CACHE: dict[tuple[int, int, bool], object] = {}
_CP_GRAPH_FAILED_KEYS: set[tuple[int, int, bool]] = set()
_CP_GRAPH_POOL = None
_TALKER_STATIC_MAX_LEN = 1024
_TALKER_KV_POOL = None
_TALKER_GRAPH_POOL = None
_TALKER_GRAPH_CACHE: dict[int, object] = {}
_TALKER_GRAPH_FAILED_KEYS: set[int] = set()
_TALKER_STATIC_CACHE_CLS = None
_ACTIVE_SUBTALKER_SAMPLING: tuple[list[float], list[float]] | None = None
_send_lock = threading.Lock()


# -- wire protocol -----------------------------------------------------------


def _send(stream, obj: dict) -> None:
    body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    with _send_lock:
        stream.write(struct.pack("!I", len(body)))
        stream.write(body)
        stream.flush()


def _recv(stream):
    header = stream.read(4)
    if len(header) < 4:
        return None
    (n,) = struct.unpack("!I", header)
    if n > MAX_FRAME_BYTES:
        raise IOError(f"frame too large: {n}")
    body = bytearray()
    while len(body) < n:
        chunk = stream.read(n - len(body))
        if not chunk:
            raise IOError("short read")
        body.extend(chunk)
    return json.loads(bytes(body).decode("utf-8"))


def _measure_vram_mb() -> float:
    try:
        torch = sys.modules.get("torch")
        if torch is None:
            return 0.0
        if torch.cuda.is_available():
            return float(torch.cuda.memory_allocated()) / (1024 * 1024)
    except Exception:
        pass
    return 0.0


@contextlib.contextmanager
def _heartbeating(stdout, stage: str, message: str | None = None):
    stop = threading.Event()

    def _beat() -> None:
        pct = 1
        while not stop.wait(_HEARTBEAT_S):
            pct = min(pct + 2, 99)
            payload = {"op": "progress", "stage": stage, "percent": pct}
            if message:
                payload["message"] = message
            _send(stdout, payload)

    thread = threading.Thread(target=_beat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=_HEARTBEAT_S + 1)


# -- language & parameter helpers --------------------------------------------


_LANG_MAP = {
    "es": "Spanish",
    "es-mx": "Spanish",
    "es-419": "Spanish",
    "es-co": "Spanish",
    "es-ar": "Spanish",
    "es-es": "Spanish",
    "spanish": "Spanish",
    "espanol": "Spanish",
    "español": "Spanish",
    "en": "English",
    "en-us": "English",
    "en-gb": "English",
    "english": "English",
    "fr": "French",
    "fr-fr": "French",
    "french": "French",
    "pt": "Portuguese",
    "pt-br": "Portuguese",
    "pt-pt": "Portuguese",
    "portuguese": "Portuguese",
    "de": "German",
    "de-de": "German",
    "german": "German",
    "it": "Italian",
    "it-it": "Italian",
    "italian": "Italian",
    "ja": "Japanese",
    "jp": "Japanese",
    "japanese": "Japanese",
    "ko": "Korean",
    "kr": "Korean",
    "korean": "Korean",
    "zh": "Chinese",
    "zh-cn": "Chinese",
    "zh-tw": "Chinese",
    "chinese": "Chinese",
    "ru": "Russian",
    "russian": "Russian",
}


def map_language(raw: str | None) -> str:
    if not raw or not isinstance(raw, str):
        return "Spanish"
    key = raw.strip().lower().replace("_", "-")
    if not key or key == "auto":
        return "Spanish"
    if key in _LANG_MAP:
        return _LANG_MAP[key]
    prefix = key.split("-", 1)[0]
    if prefix in _LANG_MAP:
        return _LANG_MAP[prefix]
    return "Spanish"


def _clamp_temp(val) -> float:
    try:
        t = float(val)
    except (TypeError, ValueError):
        t = 0.7
    return min(1.3, max(0.3, t))


def _clamp_top_p(val) -> float:
    try:
        p = float(val)
    except (TypeError, ValueError):
        p = 0.9
    return min(1.0, max(0.5, p))


def _clamp_anchor_weight(val) -> float:
    if val is None:
        return _DEFAULT_ANCHOR_WEIGHT
    try:
        w = float(val)
    except (TypeError, ValueError):
        w = _DEFAULT_ANCHOR_WEIGHT
    return min(1.0, max(0.0, w))


# -- model discovery & loading -----------------------------------------------


def _find_local_snapshot() -> str:
    explicit = os.environ.get("QWEN3_TTS_MODEL", "").strip()
    if explicit and os.path.isdir(explicit):
        return explicit

    search_roots = []
    hf_cache = os.environ.get("HF_HUB_CACHE", "").strip()
    if hf_cache:
        search_roots.append(hf_cache)
    user_home = os.environ.get("USERPROFILE") or os.environ.get("HOME") or ""
    if user_home:
        search_roots.append(os.path.join(user_home, ".cache", "huggingface", "hub"))

    for root in search_roots:
        snaps = os.path.join(root, "models--Qwen--Qwen3-TTS-12Hz-1.7B-Base", "snapshots")
        if not os.path.isdir(snaps):
            continue
        for entry in sorted(os.listdir(snaps)):
            cand = os.path.join(snaps, entry)
            if not os.path.isdir(cand):
                continue
            has_cfg = os.path.isfile(os.path.join(cand, "config.json"))
            has_w = os.path.isfile(os.path.join(cand, "model.safetensors")) or os.path.isfile(
                os.path.join(cand, "pytorch_model.bin")
            )
            if has_cfg and has_w:
                return cand

    return _DEFAULT_REPO


def _configure_cuda() -> None:
    import torch

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")


def _sample_code_predictor_gpu(
    logits,
    inv_temp_buf,
    top_k: int,
    top_p_buf,
    do_sample: bool = True,
):
    import torch
    import torch.nn.functional as F

    if not do_sample:
        return torch.argmax(logits, dim=-1, keepdim=True)
    logits = logits.float() * inv_temp_buf
    if top_k > 0 and top_k < logits.shape[-1]:
        vals, idx = torch.topk(logits, top_k, dim=-1, sorted=True)
        probs = F.softmax(vals, dim=-1)
        cumprobs = probs.cumsum(dim=-1)
        remove = (cumprobs - probs) > top_p_buf
        remove[..., 0] = False
        probs = probs.masked_fill(remove, 0.0)
        picked = torch.multinomial(probs, num_samples=1)
        return idx.gather(-1, picked)
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    probs = F.softmax(sorted_logits, dim=-1)
    cumprobs = probs.cumsum(dim=-1)
    remove = (cumprobs - probs) > top_p_buf
    remove[..., 0] = False
    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
    logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def _cp_sdpa(q, k, v, is_causal: bool, use_cudnn: bool, force_contig: bool, scaling: float, causal_mask_2x2=None):
    import torch
    import torch.nn.functional as F

    if force_contig:
        k = k.contiguous()
        v = v.contiguous()
    if use_cudnn:
        from torch.nn.attention import sdpa_kernel, SDPBackend

        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, enable_gqa=True)

    batch_size, n_heads, q_len, head_dim = q.shape
    n_kv = k.shape[1]
    n_rep = n_heads // n_kv
    kv_len = k.shape[2]
    q_g = q.view(batch_size, n_kv, n_rep * q_len, head_dim)
    scores = torch.matmul(q_g, k.transpose(-2, -1)) * scaling
    if is_causal and q_len == 2 and causal_mask_2x2 is not None:
        scores = scores.view(batch_size, n_kv, n_rep, q_len, kv_len) + causal_mask_2x2
        scores = scores.view(batch_size, n_kv, n_rep * q_len, kv_len)
    probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    return torch.matmul(probs, v).view(batch_size, n_heads, q_len, head_dim)


class FastCodePredictorGraph:
    """Pure-PyTorch CUDA-Graph wrapper for Qwen3-TTS's 15-step acoustic code predictor.

    Eliminates ~15 nested HuggingFace `generate()` loops per audio frame while keeping
    identical model weights, static KV cache, dynamic temperature/top_p buffers, and
    native PyTorch multinomial RNG diversity across replays.
    """

    def __init__(self, cp_mod, batch_size: int, top_k: int = 50, do_sample: bool = True, graph_pool=None):
        from types import SimpleNamespace
        import torch
        from qwen_tts.core.models.modeling_qwen3_tts import apply_rotary_pos_emb

        self._SimpleNamespace = SimpleNamespace
        self._apply_rotary_pos_emb = apply_rotary_pos_emb
        self.cp = cp_mod
        cp_cfg = cp_mod.config
        self.B = int(batch_size)
        self.top_k = int(top_k or 0)
        self.do_sample = bool(do_sample)
        self.n_layers = int(cp_cfg.num_hidden_layers)
        self.n_kv = int(cp_cfg.num_key_value_heads)
        self.head_dim = int(
            getattr(cp_cfg, "head_dim", cp_cfg.hidden_size // cp_cfg.num_attention_heads)
        )
        self.n_groups = int(cp_cfg.num_code_groups - 1)
        self.max_cp_len = 2 + self.n_groups
        self.device = next(cp_mod.parameters()).device
        self.dtype = next(cp_mod.parameters()).dtype

        proj = cp_mod.small_to_mtp_projection
        in_dim = int(proj.in_features) if hasattr(proj, "in_features") else int(cp_cfg.hidden_size)

        dummy = torch.empty(
            (1, self.max_cp_len, cp_cfg.hidden_size), device=self.device, dtype=self.dtype
        )
        pos_all = torch.arange(self.max_cp_len, device=self.device).unsqueeze(0)
        self.cos_all, self.sin_all = cp_mod.model.rotary_emb(dummy, pos_all)

        self.in_embeds = torch.zeros(
            (self.B, 2, in_dim), device=self.device, dtype=self.dtype
        )
        self.inv_temp_buf = torch.ones((self.B, 1), device=self.device, dtype=torch.float32)
        self.top_p_buf = torch.full((self.B, 1), 0.88, device=self.device, dtype=torch.float32)
        self.out_seqs = torch.zeros(
            (self.B, self.n_groups), device=self.device, dtype=torch.long
        )
        self.k_cache = torch.zeros(
            (self.n_layers, self.B, self.n_kv, self.max_cp_len, self.head_dim),
            device=self.device,
            dtype=self.dtype,
        )
        self.v_cache = torch.zeros(
            (self.n_layers, self.B, self.n_kv, self.max_cp_len, self.head_dim),
            device=self.device,
            dtype=self.dtype,
        )
        self.causal_mask_2x2 = torch.tensor(
            [[[[0.0, float("-inf")], [0.0, 0.0]]]],
            device=self.device,
            dtype=torch.float32,
        )
        self.n_heads = int(cp_cfg.num_attention_heads)
        self.use_cudnn, self.force_contig = self._probe_cudnn_sdpa()

        with torch.inference_mode():
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(device=self.device))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._run_body()
            torch.cuda.current_stream(device=self.device).wait_stream(stream)

            self.graph = torch.cuda.CUDAGraph()
            if graph_pool is not None:
                with torch.cuda.graph(self.graph, pool=graph_pool):
                    self._run_body()
            else:
                with torch.cuda.graph(self.graph):
                    self._run_body()

    def _probe_cudnn_sdpa(self) -> tuple[bool, bool]:
        import torch

        q2 = torch.zeros((self.B, self.n_heads, 2, self.head_dim), device=self.device, dtype=self.dtype)
        q1 = torch.zeros((self.B, self.n_heads, 1, self.head_dim), device=self.device, dtype=self.dtype)
        for force_contig in (False, True):
            try:
                with torch.inference_mode():
                    _ = _cp_sdpa(
                        q2,
                        self.k_cache[0, :, :, :2, :],
                        self.v_cache[0, :, :, :2, :],
                        True,
                        True,
                        force_contig,
                        self.head_dim ** -0.5,
                    )
                    _ = _cp_sdpa(
                        q1,
                        self.k_cache[0, :, :, :3, :],
                        self.v_cache[0, :, :, :3, :],
                        False,
                        True,
                        force_contig,
                        self.head_dim ** -0.5,
                    )
                return True, force_contig
            except Exception:
                continue
        print(
            f"[qwen3_worker] cuDNN SDPA unavailable for code_predictor B={self.B}; using explicit GQA matmul",
            file=sys.stderr,
            flush=True,
        )
        return False, False

    def _layer_step(self, x, start_pos: int, seq_len: int):
        end_pos = start_pos + seq_len
        cos = self.cos_all[:, start_pos:end_pos, :]
        sin = self.sin_all[:, start_pos:end_pos, :]
        for li, layer in enumerate(self.cp.model.layers):
            res = x
            h = layer.input_layernorm(x)
            attn = layer.self_attn
            q = attn.q_norm(attn.q_proj(h).view(self.B, seq_len, -1, self.head_dim)).transpose(
                1, 2
            )
            k = attn.k_norm(attn.k_proj(h).view(self.B, seq_len, -1, self.head_dim)).transpose(
                1, 2
            )
            v = attn.v_proj(h).view(self.B, seq_len, -1, self.head_dim).transpose(1, 2)
            q, k = self._apply_rotary_pos_emb(q, k, cos, sin)
            self.k_cache[li, :, :, start_pos:end_pos, :].copy_(k)
            self.v_cache[li, :, :, start_pos:end_pos, :].copy_(v)
            out = _cp_sdpa(
                q,
                self.k_cache[li, :, :, :end_pos, :],
                self.v_cache[li, :, :, :end_pos, :],
                seq_len > 1,
                self.use_cudnn,
                self.force_contig,
                attn.scaling,
                self.causal_mask_2x2 if seq_len == 2 else None,
            )
            out = out.transpose(1, 2).reshape(self.B, seq_len, -1)
            x = res + attn.o_proj(out)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return self.cp.model.norm(x)

    def _run_body(self) -> None:
        x = self.cp.small_to_mtp_projection(self.in_embeds)
        h = self._layer_step(x, 0, 2)
        logits = self.cp.lm_head[0](h[:, -1, :])
        tok = _sample_code_predictor_gpu(
            logits, self.inv_temp_buf, self.top_k, self.top_p_buf, self.do_sample
        )
        self.out_seqs[:, 0:1].copy_(tok)
        for step in range(1, self.n_groups):
            emb = self.cp.model.codec_embedding[step - 1](tok)
            x = self.cp.small_to_mtp_projection(emb)
            h = self._layer_step(x, step + 1, 1)
            logits = self.cp.lm_head[step](h[:, -1, :])
            tok = _sample_code_predictor_gpu(
                logits, self.inv_temp_buf, self.top_k, self.top_p_buf, self.do_sample
            )
            self.out_seqs[:, step : step + 1].copy_(tok)

    def run(self, inputs_embeds, temperature=0.54, top_p=0.88):
        import torch

        self.in_embeds.copy_(inputs_embeds)
        if isinstance(temperature, (list, tuple)):
            inv_t = torch.tensor(
                [[1.0 / max(float(t), 1e-4)] for t in temperature],
                device=self.device,
                dtype=torch.float32,
            )
            self.inv_temp_buf.copy_(inv_t)
        else:
            self.inv_temp_buf.fill_(1.0 / max(float(temperature), 1e-4))
        if isinstance(top_p, (list, tuple)):
            tp = torch.tensor(
                [[float(1.0 if p is None else p)] for p in top_p],
                device=self.device,
                dtype=torch.float32,
            )
            self.top_p_buf.copy_(tp)
        else:
            self.top_p_buf.fill_(float(1.0 if top_p is None else top_p))
        self.graph.replay()
        return self._SimpleNamespace(sequences=self.out_seqs.clone())


def _install_fast_code_predictor(model) -> bool:
    if os.environ.get("QWEN3_DISABLE_CUDA_GRAPH", "").strip() == "1":
        return False
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return False
    try:
        cp = model.model.talker.code_predictor
        orig_generate = cp.generate
        expected_tokens = int(cp.config.num_code_groups - 1)
    except AttributeError:
        return False

    if getattr(cp, "_vs_cuda_graph_installed", False):
        return True

    def _fast_cp_generate(*args, **kwargs):
        inputs_embeds = kwargs.get("inputs_embeds")
        max_new_tokens = kwargs.get("max_new_tokens")
        if (
            inputs_embeds is None
            or not getattr(inputs_embeds, "is_cuda", False)
            or inputs_embeds.ndim != 3
            or inputs_embeds.shape[1] != 2
            or not (1 <= inputs_embeds.shape[0] <= 4)
            or (max_new_tokens is not None and int(max_new_tokens) != expected_tokens)
        ):
            return orig_generate(*args, **kwargs)

        batch_size = int(inputs_embeds.shape[0])
        do_sample = bool(kwargs.get("do_sample", True))
        raw_top_k = kwargs.get("top_k")
        top_k = int(raw_top_k) if raw_top_k is not None else 0
        raw_temp = kwargs.get("temperature")
        temperature = float(raw_temp) if raw_temp is not None else 0.54
        raw_top_p = kwargs.get("top_p", 1.0)
        top_p = float(raw_top_p) if raw_top_p is not None else 1.0
        scoped_sub = _ACTIVE_SUBTALKER_SAMPLING
        run_temp = temperature
        run_top_p = top_p
        if scoped_sub is not None:
            sub_temps, sub_top_ps = scoped_sub
            if len(sub_temps) == batch_size and len(sub_top_ps) == batch_size:
                run_temp = sub_temps
                run_top_p = sub_top_ps

        key = (batch_size, top_k, do_sample)
        if key in _CP_GRAPH_FAILED_KEYS:
            return orig_generate(*args, **kwargs)

        graph = _CP_GRAPH_CACHE.get(key)
        if graph is None:
            global _CP_GRAPH_POOL
            try:
                if _CP_GRAPH_POOL is None:
                    _CP_GRAPH_POOL = torch.cuda.graphs.graph_pool_handle()
                graph = FastCodePredictorGraph(
                    cp,
                    batch_size=batch_size,
                    top_k=top_k,
                    do_sample=do_sample,
                    graph_pool=_CP_GRAPH_POOL,
                )
                _CP_GRAPH_CACHE[key] = graph
                print(
                    f"[qwen3_worker] CUDA Graph captured for code_predictor key={key}",
                    file=sys.stderr,
                    flush=True,
                )
            except Exception as exc:
                _CP_GRAPH_FAILED_KEYS.add(key)
                print(
                    f"[qwen3_worker] CUDA Graph capture failed for key={key}: {exc}; falling back to eager",
                    file=sys.stderr,
                    flush=True,
                )
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                return orig_generate(*args, **kwargs)

        try:
            return graph.run(inputs_embeds, temperature=run_temp, top_p=run_top_p)
        except Exception as exc:
            _CP_GRAPH_CACHE.pop(key, None)
            _CP_GRAPH_FAILED_KEYS.add(key)
            print(
                f"[qwen3_worker] CUDA Graph replay failed for key={key}: {exc}; falling back to eager",
                file=sys.stderr,
                flush=True,
            )
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            return orig_generate(*args, **kwargs)

    cp.generate = _fast_cp_generate
    cp._vs_cuda_graph_installed = True
    return True


def _talker_sdpa(q, k, v, attn_mask, use_cudnn: bool, scaling: float):
    import torch
    import torch.nn.functional as F

    if use_cudnn:
        from torch.nn.attention import sdpa_kernel, SDPBackend

        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, enable_gqa=True)

    batch_size, n_heads, _, head_dim = q.shape
    n_kv = k.shape[1]
    n_rep = n_heads // n_kv
    q_g = q.view(batch_size, n_kv, n_rep, head_dim)
    scores = torch.matmul(q_g, k.transpose(-2, -1)) * scaling + attn_mask
    probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    return torch.matmul(probs, v).view(batch_size, n_heads, 1, head_dim)


def _extract_kv_from_cache(pkv, n_layers: int):
    layers = getattr(pkv, "layers", None)
    if layers is not None and len(layers) >= n_layers:
        return [(layers[i].keys, layers[i].values) for i in range(n_layers)]
    kc = getattr(pkv, "key_cache", None)
    vc = getattr(pkv, "value_cache", None)
    if kc is not None and vc is not None and len(kc) >= n_layers:
        return [(kc[i], vc[i]) for i in range(n_layers)]
    raise RuntimeError(f"Unsupported past_key_values cache type: {type(pkv).__name__}")


class _TalkerStaticKVPool:
    """Single contiguous static KV + mask + RoPE backing pool shared across Talker graphs."""

    def __init__(self, talker_model, max_batch: int, max_len: int = _TALKER_STATIC_MAX_LEN):
        import torch

        cfg = talker_model.config
        self.n_layers = int(cfg.num_hidden_layers)
        self.n_heads = int(cfg.num_attention_heads)
        self.n_kv = int(cfg.num_key_value_heads)
        self.head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads))
        self.hidden_size = int(cfg.hidden_size)
        self.max_batch = int(max_batch)
        self.max_len = int(max_len)

        first_param = next(talker_model.parameters())
        self.device = first_param.device
        self.dtype = first_param.dtype

        self.k_cache = torch.zeros(
            (self.n_layers, self.max_batch, self.n_kv, self.max_len, self.head_dim),
            device=self.device,
            dtype=self.dtype,
        )
        self.v_cache = torch.zeros(
            (self.n_layers, self.max_batch, self.n_kv, self.max_len, self.head_dim),
            device=self.device,
            dtype=self.dtype,
        )
        self.attn_mask_buf = torch.full(
            (self.max_batch, 1, 1, self.max_len),
            float("-inf"),
            device=self.device,
            dtype=self.dtype,
        )

        dummy = torch.empty((1, self.max_len, self.hidden_size), device=self.device, dtype=self.dtype)
        pos_all = torch.arange(self.max_len, device=self.device).view(1, 1, self.max_len).expand(3, 1, self.max_len)
        cos_all, sin_all = talker_model.rotary_emb(dummy, pos_all)
        self.cos_table = cos_all[0, 0].contiguous().to(dtype=self.dtype)
        self.sin_table = sin_all[0, 0].contiguous().to(dtype=self.dtype)

    def populate_from_prefill(self, kv_pairs, attention_mask, batch_size: int, prefill_len: int) -> None:
        import torch

        for li in range(self.n_layers):
            k_p, v_p = kv_pairs[li]
            self.k_cache[li, :batch_size, :, :prefill_len, :].copy_(k_p)
            self.v_cache[li, :batch_size, :, :prefill_len, :].copy_(v_p)

        mask_view = self.attn_mask_buf[:batch_size]
        mask_view.fill_(float("-inf"))
        if attention_mask is not None and attention_mask.ndim == 2:
            valid = attention_mask[:, :prefill_len].bool().view(batch_size, 1, 1, prefill_len)
            zeros = torch.zeros_like(mask_view[:, :, :, :prefill_len])
            mask_view[:, :, :, :prefill_len].copy_(torch.where(valid, zeros, mask_view[:, :, :, :prefill_len]))
        else:
            mask_view[:, :, :, :prefill_len].zero_()


def _get_talker_static_cache_cls():
    global _TALKER_STATIC_CACHE_CLS
    if _TALKER_STATIC_CACHE_CLS is not None:
        return _TALKER_STATIC_CACHE_CLS

    try:
        from transformers.cache_utils import Cache as _BaseCache
    except Exception:
        _BaseCache = object

    class _TalkerStaticCache(_BaseCache):
        """Lightweight transformers Cache facade backed by `_TalkerStaticKVPool`."""

        def __init__(self, pool, batch_size: int, n_layers: int, max_len: int, seen_tokens: int = 0):
            if _BaseCache is not object:
                super().__init__(layers=[])
            self.pool = pool
            self.batch_size = int(batch_size)
            self.n_layers = int(n_layers)
            self.max_len = int(max_len)
            self._seen_tokens = int(seen_tokens)

        def get_seq_length(self, layer_idx: int = 0) -> int:
            return self._seen_tokens

        def get_max_cache_shape(self, layer_idx: int = 0):
            return None

        def __len__(self) -> int:
            return self.n_layers

        def crop(self, max_length: int) -> None:
            if max_length < 0:
                new_len = self._seen_tokens + int(max_length)
            else:
                new_len = int(max_length)
            new_len = max(0, min(self.max_len, new_len))
            self._seen_tokens = new_len
            if self.pool is not None and hasattr(self.pool, "attn_mask_buf"):
                self.pool.attn_mask_buf[: self.batch_size, :, :, new_len:].fill_(float("-inf"))

        def to_dynamic_cache(self):
            from transformers.cache_utils import DynamicCache

            dyn = DynamicCache()
            s = max(0, min(self.max_len, self._seen_tokens))
            for li in range(self.n_layers):
                k = self.pool.k_cache[li, : self.batch_size, :, :s, :].clone()
                v = self.pool.v_cache[li, : self.batch_size, :, :s, :].clone()
                dyn.update(k, v, li)
            return dyn

        def update(self, key_states, value_states, layer_idx: int, cache_kwargs=None):
            import torch

            cache_position = cache_kwargs.get("cache_position") if cache_kwargs else None
            if cache_position is None:
                pos = torch.tensor([self._seen_tokens], device=key_states.device, dtype=torch.long)
            else:
                pos = cache_position.to(device=key_states.device, dtype=torch.long)
            self.pool.k_cache[layer_idx, : self.batch_size].index_copy_(2, pos, key_states)
            self.pool.v_cache[layer_idx, : self.batch_size].index_copy_(2, pos, value_states)
            end = int(pos.max().item()) + 1
            if layer_idx == self.n_layers - 1 and end > self._seen_tokens:
                self._seen_tokens = end
            return (
                self.pool.k_cache[layer_idx, : self.batch_size, :, :end, :],
                self.pool.v_cache[layer_idx, : self.batch_size, :, :end, :],
            )

    _TALKER_STATIC_CACHE_CLS = _TalkerStaticCache
    return _TalkerStaticCache


def _make_talker_static_cache(pool, batch_size: int, n_layers: int, max_len: int, seen_tokens: int = 0):
    cls = _get_talker_static_cache_cls()
    return cls(pool, batch_size, n_layers, max_len, seen_tokens=seen_tokens)


class FastTalkerDecodeGraph:
    """Pure-PyTorch CUDA-Graph wrapper for the 28-layer Qwen3-TTS Talker decode step (seq_len=1).

    Reads weights directly from `talker_model.layers` in-place so per-voice LoRA weight merges
    (`copy_` on the exact same parameter storage) take effect immediately without recapturing.
    """

    def __init__(self, talker_model, pool: _TalkerStaticKVPool, batch_size: int, graph_pool=None):
        import torch
        from qwen_tts.core.models.modeling_qwen3_tts import rotate_half

        self._rotate_half = rotate_half
        self.talker_model = talker_model
        self.pool = pool
        self.B = int(batch_size)
        self.n_layers = pool.n_layers
        self.n_heads = pool.n_heads
        self.n_kv = pool.n_kv
        self.head_dim = pool.head_dim
        self.max_len = pool.max_len
        self.device = pool.device
        self.dtype = pool.dtype

        self.k_cache_views = [pool.k_cache[li, : self.B] for li in range(self.n_layers)]
        self.v_cache_views = [pool.v_cache[li, : self.B] for li in range(self.n_layers)]
        self.attn_mask_view = pool.attn_mask_buf[: self.B]

        self.in_embeds = torch.zeros(
            (self.B, 1, pool.hidden_size), device=self.device, dtype=self.dtype
        )
        self.pos_ids_buf = torch.zeros((self.B, 1), device=self.device, dtype=torch.long)
        self.cache_pos_buf = torch.zeros((1,), device=self.device, dtype=torch.long)
        self.new_mask_val_buf = torch.zeros(
            (self.B, 1, 1, 1), device=self.device, dtype=self.dtype
        )
        self.out_hidden = torch.zeros(
            (self.B, 1, pool.hidden_size), device=self.device, dtype=self.dtype
        )

        # Ensure slot 0 is unmasked during probe/warmup so softmax never sees all -inf
        self.attn_mask_view.fill_(float("-inf"))
        self.attn_mask_view[:, :, :, 0].zero_()

        self.use_cudnn = self._probe_cudnn_sdpa()

        with torch.inference_mode():
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(device=self.device))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._run_body()
            torch.cuda.current_stream(device=self.device).wait_stream(stream)

            self.graph = torch.cuda.CUDAGraph()
            if graph_pool is not None:
                with torch.cuda.graph(self.graph, pool=graph_pool):
                    self._run_body()
            else:
                with torch.cuda.graph(self.graph):
                    self._run_body()

    def _probe_cudnn_sdpa(self) -> bool:
        import torch

        try:
            q = torch.zeros(
                (self.B, self.n_heads, 1, self.head_dim), device=self.device, dtype=self.dtype
            )
            with torch.inference_mode():
                _ = _talker_sdpa(
                    q,
                    self.k_cache_views[0],
                    self.v_cache_views[0],
                    self.attn_mask_view,
                    True,
                    self.head_dim ** -0.5,
                )
            return True
        except Exception as exc:
            print(
                f"[qwen3_worker] cuDNN SDPA unavailable for Talker B={self.B}: {exc}; using explicit GQA matmul",
                file=sys.stderr,
                flush=True,
            )
            return False

    def _run_body(self) -> None:
        self.attn_mask_view.index_copy_(3, self.cache_pos_buf, self.new_mask_val_buf)
        cos = self.pool.cos_table[self.pos_ids_buf].unsqueeze(1)
        sin = self.pool.sin_table[self.pos_ids_buf].unsqueeze(1)
        x = self.in_embeds

        for li, layer in enumerate(self.talker_model.layers):
            res = x
            h = layer.input_layernorm(x)
            attn = layer.self_attn
            q = attn.q_norm(
                attn.q_proj(h).view(self.B, 1, self.n_heads, self.head_dim)
            ).transpose(1, 2)
            k = attn.k_norm(
                attn.k_proj(h).view(self.B, 1, self.n_kv, self.head_dim)
            ).transpose(1, 2)
            v = attn.v_proj(h).view(self.B, 1, self.n_kv, self.head_dim).transpose(1, 2)
            q = (q * cos) + (self._rotate_half(q) * sin)
            k = (k * cos) + (self._rotate_half(k) * sin)
            k_l = self.k_cache_views[li]
            v_l = self.v_cache_views[li]
            k_l.index_copy_(2, self.cache_pos_buf, k)
            v_l.index_copy_(2, self.cache_pos_buf, v)
            out = _talker_sdpa(q, k_l, v_l, self.attn_mask_view, self.use_cudnn, attn.scaling)
            out = out.transpose(1, 2).reshape(self.B, 1, -1)
            x = res + attn.o_proj(out)
            x = x + layer.mlp(layer.post_attention_layernorm(x))

        self.out_hidden.copy_(self.talker_model.norm(x))

    def run(self, inputs_embeds, position_ids, cache_position, new_mask_col=None):
        self.in_embeds.copy_(inputs_embeds)
        pos_2d = position_ids[0] if position_ids.ndim == 3 else position_ids
        self.pos_ids_buf.copy_(pos_2d[:, :1].clamp(0, self.max_len - 1).long())
        self.cache_pos_buf.copy_(cache_position[:1].long())
        if new_mask_col is not None:
            self.new_mask_val_buf.copy_(new_mask_col)
        else:
            self.new_mask_val_buf.zero_()
        self.graph.replay()
        return self.out_hidden.clone()


def _ensure_talker_kv_pool(talker_model, batch_size: int):
    global _TALKER_KV_POOL, _TALKER_GRAPH_POOL
    if _TALKER_KV_POOL is not None and _TALKER_KV_POOL.max_batch >= batch_size:
        return _TALKER_KV_POOL

    import gc
    import torch

    if _TALKER_KV_POOL is not None:
        _TALKER_GRAPH_CACHE.clear()
        _TALKER_GRAPH_POOL = None
        _TALKER_KV_POOL = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    _TALKER_KV_POOL = _TalkerStaticKVPool(
        talker_model, max_batch=batch_size, max_len=_TALKER_STATIC_MAX_LEN
    )
    return _TALKER_KV_POOL


def _install_fast_talker_decode(model) -> bool:
    if (
        os.environ.get("QWEN3_DISABLE_CUDA_GRAPH", "").strip() == "1"
        or os.environ.get("QWEN3_DISABLE_TALKER_GRAPH", "").strip() == "1"
    ):
        return False
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return False
    try:
        talker_model = model.model.talker.model
        orig_forward = talker_model.forward
        n_layers = int(talker_model.config.num_hidden_layers)
    except AttributeError:
        return False

    if getattr(talker_model, "_vs_talker_graph_installed", False):
        return True

    from transformers.modeling_outputs import BaseModelOutputWithPast

    def _fast_talker_forward(*args, **kwargs):
        inputs_embeds = kwargs.get("inputs_embeds")
        past_key_values = kwargs.get("past_key_values")
        output_hidden_states = kwargs.get("output_hidden_states", False)
        output_attentions = kwargs.get("output_attentions", False)
        use_cache = kwargs.get("use_cache", True)
        attention_mask = kwargs.get("attention_mask")
        position_ids = kwargs.get("position_ids")
        cache_position = kwargs.get("cache_position")

        cache_cls = _TALKER_STATIC_CACHE_CLS
        is_static_cache = cache_cls is not None and isinstance(past_key_values, cache_cls)

        # Pass-through guard for unsupported shapes/options
        if (
            output_hidden_states
            or output_attentions
            or use_cache is False
            or inputs_embeds is None
            or not getattr(inputs_embeds, "is_cuda", False)
            or inputs_embeds.ndim != 3
            or not (1 <= inputs_embeds.shape[0] <= 4)
        ):
            if is_static_cache:
                kwargs["past_key_values"] = past_key_values.to_dynamic_cache()
            return orig_forward(*args, **kwargs)

        batch_size = int(inputs_embeds.shape[0])
        seq_len = int(inputs_embeds.shape[1])

        # Prefill path: run standard eager prefill, then copy K/V into shared static pool
        seen_before = past_key_values.get_seq_length() if past_key_values is not None else 0
        if (
            seq_len > 1
            and seen_before == 0
            and seq_len < _TALKER_STATIC_MAX_LEN
            and batch_size not in _TALKER_GRAPH_FAILED_KEYS
        ):
            if is_static_cache:
                kwargs["past_key_values"] = None
            out = orig_forward(*args, **kwargs)
            pkv = getattr(out, "past_key_values", None)
            if pkv is None:
                return out
            try:
                kv_pairs = _extract_kv_from_cache(pkv, n_layers)
                prefill_len = int(kv_pairs[0][0].shape[2])
                if prefill_len >= _TALKER_STATIC_MAX_LEN:
                    return out
                pool = _ensure_talker_kv_pool(talker_model, batch_size)
                # Lazily capture BEFORE populating live prefill K/V so warmup never clobbers slot 0
                if batch_size not in _TALKER_GRAPH_CACHE:
                    global _TALKER_GRAPH_POOL
                    if _TALKER_GRAPH_POOL is None:
                        _TALKER_GRAPH_POOL = torch.cuda.graphs.graph_pool_handle()
                    graph = FastTalkerDecodeGraph(
                        talker_model, pool, batch_size, graph_pool=_TALKER_GRAPH_POOL
                    )
                    _TALKER_GRAPH_CACHE[batch_size] = graph
                    print(
                        f"[qwen3_worker] Talker CUDA Graph captured B={batch_size} "
                        f"max_len={_TALKER_STATIC_MAX_LEN} cudnn={graph.use_cudnn}",
                        file=sys.stderr,
                        flush=True,
                    )
                pool.populate_from_prefill(kv_pairs, attention_mask, batch_size, prefill_len)
                del kv_pairs, pkv
                out.past_key_values = _make_talker_static_cache(
                    pool, batch_size, n_layers, _TALKER_STATIC_MAX_LEN, seen_tokens=prefill_len
                )
            except Exception as exc:
                _TALKER_GRAPH_CACHE.pop(batch_size, None)
                _TALKER_GRAPH_FAILED_KEYS.add(batch_size)
                print(
                    f"[qwen3_worker] Talker CUDA Graph setup failed B={batch_size}: {exc}; falling back to eager",
                    file=sys.stderr,
                    flush=True,
                )
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            return out

        # Decode path (seq_len == 1 with our static KV cache)
        if seq_len == 1 and is_static_cache:
            if (
                past_key_values._seen_tokens >= past_key_values.max_len
                or batch_size in _TALKER_GRAPH_FAILED_KEYS
            ):
                kwargs["past_key_values"] = past_key_values.to_dynamic_cache()
                return orig_forward(*args, **kwargs)

            graph = _TALKER_GRAPH_CACHE.get(batch_size)
            try:
                if graph is None:
                    kwargs["past_key_values"] = past_key_values.to_dynamic_cache()
                    return orig_forward(*args, **kwargs)

                if cache_position is None:
                    eff_cache_pos = torch.tensor(
                        [past_key_values._seen_tokens],
                        device=inputs_embeds.device,
                        dtype=torch.long,
                    )
                else:
                    eff_cache_pos = cache_position

                if position_ids is None:
                    eff_pos_ids = eff_cache_pos[:1].view(1, 1).expand(batch_size, 1)
                else:
                    eff_pos_ids = position_ids

                new_mask_col = None
                if attention_mask is not None and attention_mask.ndim == 2:
                    zeros = torch.zeros(
                        (batch_size, 1, 1, 1),
                        device=inputs_embeds.device,
                        dtype=inputs_embeds.dtype,
                    )
                    neginf = torch.full_like(zeros, float("-inf"))
                    new_mask_col = torch.where(
                        attention_mask[:, -1:].bool().view(batch_size, 1, 1, 1),
                        zeros,
                        neginf,
                    )

                hidden = graph.run(inputs_embeds, eff_pos_ids, eff_cache_pos, new_mask_col)
                past_key_values._seen_tokens += 1
                return BaseModelOutputWithPast(
                    last_hidden_state=hidden,
                    past_key_values=past_key_values,
                    hidden_states=None,
                    attentions=None,
                )
            except Exception as exc:
                _TALKER_GRAPH_CACHE.pop(batch_size, None)
                _TALKER_GRAPH_FAILED_KEYS.add(batch_size)
                print(
                    f"[qwen3_worker] Talker CUDA Graph replay failed B={batch_size}: {exc}; falling back to eager",
                    file=sys.stderr,
                    flush=True,
                )
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                kwargs["past_key_values"] = past_key_values.to_dynamic_cache()
                return orig_forward(*args, **kwargs)

        if is_static_cache:
            kwargs["past_key_values"] = past_key_values.to_dynamic_cache()
        return orig_forward(*args, **kwargs)

    talker_model.forward = _fast_talker_forward
    talker_model._vs_talker_graph_installed = True
    return True


def _ensure_model_downloaded(stdout) -> str:
    snapshot_dir = _find_local_snapshot()
    if snapshot_dir != _DEFAULT_REPO:
        return snapshot_dir

    # First run on a fresh PC: download explicitly with retries + heartbeats
    # so the UI clearly explains what is happening instead of looking frozen.
    msg = "Descargando Qwen3-TTS 1.7B (~3.5 GB, solo la primera vez)..."
    _send(stdout, {"op": "progress", "stage": "downloading_model", "percent": 0, "message": msg})
    from huggingface_hub import snapshot_download

    last_err: Exception | None = None
    with _heartbeating(stdout, "downloading_model", message=msg):
        for attempt in range(1, 4):
            try:
                local_dir = snapshot_download(
                    repo_id=_DEFAULT_REPO,
                    etag_timeout=30,
                    max_workers=4,
                )
                if local_dir and os.path.isdir(local_dir):
                    return local_dir
            except Exception as exc:
                last_err = exc
                print(
                    f"[qwen3_worker] download attempt {attempt}/3 failed: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                if attempt < 3:
                    time.sleep(3 * attempt)

    raise RuntimeError(
        "No se pudo descargar Qwen3-TTS 1.7B tras 3 intentos. "
        "Verificá tu conexión a internet o ejecutá scripts\\setup.ps1. "
        f"Detalle: {last_err}"
    )


def _resolve_lora_files(lora_path: str | None) -> tuple[str, str | None] | None:
    if not lora_path or not isinstance(lora_path, str):
        return None
    raw = lora_path.strip()
    if not raw:
        return None
    if os.path.isdir(raw):
        sf_path = os.path.join(raw, "adapter_model.safetensors")
        cfg_path = os.path.join(raw, "adapter_config.json")
    else:
        sf_path = raw
        cfg_path = os.path.join(os.path.dirname(raw), "adapter_config.json")
    if not os.path.isfile(sf_path):
        print(
            f"[qwen3_worker] WARNING: LoRA adapter not found: {raw}",
            file=sys.stderr,
            flush=True,
        )
        return None
    return os.path.abspath(sf_path), (os.path.abspath(cfg_path) if os.path.isfile(cfg_path) else None)


def _strip_lora_prefix(raw_key: str) -> tuple[str, str] | None:
    kind: str | None = None
    stem = ""
    for suffix, k in (
        (".lora_A.default.weight", "A"),
        (".lora_B.default.weight", "B"),
        (".lora_A.weight", "A"),
        (".lora_B.weight", "B"),
    ):
        if raw_key.endswith(suffix):
            stem = raw_key[: -len(suffix)]
            kind = k
            break
    if kind is None or not stem:
        return None
    for prefix in ("base_model.model.", "talker."):
        while stem.startswith(prefix):
            stem = stem[len(prefix) :]
    if not stem:
        return None
    return stem, kind


def _resolve_submodule(root, dotted_path: str):
    cur = root
    for part in dotted_path.split("."):
        if not part:
            return None
        if part.isdigit():
            try:
                cur = cur[int(part)]
            except (TypeError, IndexError, KeyError):
                return None
        else:
            cur = getattr(cur, part, None)
            if cur is None:
                return None
    return cur


def _restore_base_talker_weights(model) -> None:
    global _ACTIVE_LORA_KEY
    if _ACTIVE_LORA_KEY is None:
        return

    talker = getattr(getattr(model, "model", None), "talker", None)
    if talker is not None and _ACTIVE_LORA_MODIFIED:
        import torch

        base_sf = (
            os.path.join(_BASE_SNAPSHOT_DIR, "model.safetensors")
            if _BASE_SNAPSHOT_DIR
            else None
        )
        if base_sf and os.path.isfile(base_sf):
            from safetensors import safe_open

            sample_mod = _resolve_submodule(talker, _ACTIVE_LORA_MODIFIED[0])
            target_dev = (
                str(sample_mod.weight.device)
                if sample_mod is not None and hasattr(sample_mod, "weight")
                else "cpu"
            )
            with safe_open(base_sf, framework="pt", device=target_dev) as f:
                base_keys = set(f.keys())
                for sub in _ACTIVE_LORA_MODIFIED:
                    mod = _resolve_submodule(talker, sub)
                    if mod is None or not hasattr(mod, "weight"):
                        continue
                    tkey = f"talker.{sub}.weight"
                    if tkey not in base_keys:
                        tkey = f"{sub}.weight"
                    if tkey in base_keys:
                        tensor = f.get_tensor(tkey)
                        mod.weight.data.copy_(
                            tensor.to(dtype=mod.weight.dtype, device=mod.weight.device)
                        )
        elif _ACTIVE_LORA_FALLBACK_DELTAS:
            for sub, delta in _ACTIVE_LORA_FALLBACK_DELTAS.items():
                mod = _resolve_submodule(talker, sub)
                if mod is None or not hasattr(mod, "weight"):
                    continue
                mod.weight.data.copy_(
                    (mod.weight.data.float() - delta.to(mod.weight.device)).to(
                        mod.weight.dtype
                    )
                )

    _ACTIVE_LORA_KEY = None
    _ACTIVE_LORA_MODIFIED.clear()
    _ACTIVE_LORA_FALLBACK_DELTAS.clear()


def _ensure_lora_adapter(model, lora_adapter_path: str | None) -> str | None:
    global _ACTIVE_LORA_KEY

    resolved = _resolve_lora_files(lora_adapter_path)
    target_key: tuple[str, int, int] | None = None
    if resolved is not None:
        sf_path, cfg_path = resolved
        st = os.stat(sf_path)
        target_key = (sf_path, st.st_mtime_ns, st.st_size)
    else:
        sf_path, cfg_path = "", None

    if target_key == _ACTIVE_LORA_KEY:
        return sf_path if target_key is not None else None

    _restore_base_talker_weights(model)
    if target_key is None:
        return None

    talker = getattr(getattr(model, "model", None), "talker", None)
    if talker is None:
        print(
            "[qwen3_worker] WARNING: model has no talker submodule; skipping LoRA merge",
            file=sys.stderr,
            flush=True,
        )
        return None

    r = 16
    lora_alpha = 32.0
    if cfg_path and os.path.isfile(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as cf:
                cfg = json.load(cf)
            if isinstance(cfg, dict):
                r = int(cfg.get("r", r) or r)
                lora_alpha = float(cfg.get("lora_alpha", lora_alpha))
        except Exception as exc:
            print(
                f"[qwen3_worker] WARNING: could not parse {cfg_path}: {exc}",
                file=sys.stderr,
                flush=True,
            )
    scale = float(lora_alpha) / float(max(r, 1))

    import torch
    from safetensors import safe_open

    base_sf = (
        os.path.join(_BASE_SNAPSHOT_DIR, "model.safetensors")
        if _BASE_SNAPSHOT_DIR
        else None
    )
    use_fallback = not (base_sf and os.path.isfile(base_sf))

    pairs: dict[str, dict[str, object]] = {}
    with safe_open(sf_path, framework="pt", device="cpu") as f:
        for k in f.keys():
            parsed = _strip_lora_prefix(k)
            if parsed is None:
                continue
            sub, kind = parsed
            pairs.setdefault(sub, {})[kind] = f.get_tensor(k)

    modified: list[str] = []
    with torch.no_grad():
        for sub, ab in pairs.items():
            if "A" not in ab or "B" not in ab:
                continue
            mod = _resolve_submodule(talker, sub)
            if mod is None or not hasattr(mod, "weight"):
                continue
            dev = mod.weight.device
            A = ab["A"].to(device=dev, dtype=torch.float32)
            B = ab["B"].to(device=dev, dtype=torch.float32)
            delta = (B @ A) * scale
            mod.weight.data.copy_((mod.weight.data.float() + delta).to(mod.weight.dtype))
            modified.append(sub)
            if use_fallback:
                _ACTIVE_LORA_FALLBACK_DELTAS[sub] = delta.detach().cpu()
            del A, B, delta

    _ACTIVE_LORA_MODIFIED.clear()
    _ACTIVE_LORA_MODIFIED.extend(modified)
    _ACTIVE_LORA_KEY = target_key
    print(
        f"[qwen3_worker] Loaded LoRA adapter ({sf_path}) layers={len(modified)} scale={scale:.4f}",
        file=sys.stderr,
        flush=True,
    )
    return sf_path


def _load_model(stdout):
    global _MODEL, _BASE_SNAPSHOT_DIR
    if _MODEL is not None:
        return _MODEL

    snapshot_dir = _ensure_model_downloaded(stdout)
    _BASE_SNAPSHOT_DIR = snapshot_dir

    _send(stdout, {"op": "progress", "stage": "loading_model", "percent": 0})
    with _heartbeating(stdout, "loading_model"):
        _configure_cuda()
        import torch
        from qwen_tts import Qwen3TTSModel

        device_map = "cuda:0" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        _MODEL = Qwen3TTSModel.from_pretrained(
            snapshot_dir,
            device_map=device_map,
            dtype=dtype,
            attn_implementation="sdpa",
        )
        _install_fast_code_predictor(_MODEL)
        _install_fast_talker_decode(_MODEL)
    _send(stdout, {"op": "progress", "stage": "loading_model", "percent": 100})
    return _MODEL


# -- voice_clone_prompt LRU & PCM serialization ------------------------------


def _prompt_cache_key(ref_audio: str, ref_text: str) -> tuple:
    if os.path.exists(ref_audio):
        st = os.stat(ref_audio)
        mtime_ns = st.st_mtime_ns
        size = st.st_size
    else:
        mtime_ns = 0
        size = 0
    return (ref_audio, mtime_ns, size, ref_text)


def _prompt_cache_dir() -> str | None:
    d = os.environ.get("QWEN3_PROMPT_CACHE_DIR", "").strip()
    if not d:
        return None
    try:
        os.makedirs(d, exist_ok=True)
    except OSError:
        return None
    return d


def _disk_prompt_cache_path(ref_audio: str, ref_text: str) -> str | None:
    cache_dir = _prompt_cache_dir()
    if not cache_dir or not os.path.isfile(ref_audio):
        return None
    h = hashlib.sha256()
    h.update(b"qwen3_prompt_v1\0")
    try:
        with open(ref_audio, "rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                h.update(chunk)
    except OSError:
        return None
    h.update(b"\0")
    h.update(ref_text.encode("utf-8"))
    return os.path.join(cache_dir, f"{h.hexdigest()}.pt")


def _load_prompt_from_disk(cache_path: str):
    import torch

    if not os.path.isfile(cache_path):
        return None
    try:
        from qwen_tts.inference.qwen3_tts_model import VoiceClonePromptItem

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        payload = torch.load(cache_path, map_location=device, weights_only=True)
        if not isinstance(payload, dict) or payload.get("version") != 1:
            return None
        ref_code = payload.get("ref_code")
        ref_spk = payload.get("ref_spk_embedding")
        if ref_spk is None:
            return None
        if ref_code is not None and hasattr(ref_code, "to"):
            ref_code = ref_code.to(device)
        if hasattr(ref_spk, "to"):
            ref_spk = ref_spk.to(device)
        return VoiceClonePromptItem(
            ref_code=ref_code,
            ref_spk_embedding=ref_spk,
            x_vector_only_mode=bool(payload.get("x_vector_only_mode", False)),
            icl_mode=bool(payload.get("icl_mode", True)),
            ref_text=payload.get("ref_text"),
        )
    except Exception as exc:
        print(
            f"[qwen3_worker] disk prompt_cache load ignored ({cache_path}): {exc}",
            file=sys.stderr,
            flush=True,
        )
        return None


def _save_prompt_to_disk(cache_path: str, prompt_item) -> None:
    import torch

    try:
        ref_code = getattr(prompt_item, "ref_code", None)
        ref_spk = getattr(prompt_item, "ref_spk_embedding", None)
        if ref_spk is None:
            return
        payload = {
            "version": 1,
            "ref_code": ref_code.detach().cpu() if ref_code is not None else None,
            "ref_spk_embedding": ref_spk.detach().cpu(),
            "x_vector_only_mode": bool(getattr(prompt_item, "x_vector_only_mode", False)),
            "icl_mode": bool(getattr(prompt_item, "icl_mode", True)),
            "ref_text": getattr(prompt_item, "ref_text", None),
        }
        tmp_path = f"{cache_path}.{os.getpid()}.tmp"
        torch.save(payload, tmp_path)
        os.replace(tmp_path, cache_path)
    except Exception as exc:
        print(
            f"[qwen3_worker] disk prompt_cache save ignored ({cache_path}): {exc}",
            file=sys.stderr,
            flush=True,
        )


def _get_or_build_prompt(model, ref_audio: str, ref_text: str) -> tuple[object, bool]:
    key = _prompt_cache_key(ref_audio, ref_text)
    if key in _PROMPT_CACHE:
        _PROMPT_CACHE.move_to_end(key)
        return _PROMPT_CACHE[key], True

    disk_path = _disk_prompt_cache_path(ref_audio, ref_text)
    if disk_path is not None:
        loaded = _load_prompt_from_disk(disk_path)
        if loaded is not None:
            _PROMPT_CACHE[key] = loaded
            while len(_PROMPT_CACHE) > _PROMPT_CACHE_MAX:
                _PROMPT_CACHE.popitem(last=False)
            return loaded, True

    x_vec_only = not bool(ref_text)
    prompt_raw = model.create_voice_clone_prompt(
        ref_audio=ref_audio,
        ref_text=ref_text if ref_text else None,
        x_vector_only_mode=x_vec_only,
    )
    prompt_item = prompt_raw[0] if isinstance(prompt_raw, list) else prompt_raw
    if disk_path is not None:
        _save_prompt_to_disk(disk_path, prompt_item)
    _PROMPT_CACHE[key] = prompt_item
    while len(_PROMPT_CACHE) > _PROMPT_CACHE_MAX:
        _PROMPT_CACHE.popitem(last=False)
    return prompt_item, False


def _blend_speaker_embedding(style_spk, anchor_spk, anchor_weight: float = _DEFAULT_ANCHOR_WEIGHT):
    """Blend style and canonical anchor speaker embeddings on the unit sphere,
    re-normalized to anchor_spk's L2 norm while preserving original dtype and device.
    """
    import torch

    w = _clamp_anchor_weight(anchor_weight)
    if w <= 0.0:
        return style_spk.clone()

    orig_dtype = style_spk.dtype
    orig_device = style_spk.device
    s = style_spk.detach().to(device=orig_device, dtype=torch.float32)
    a = anchor_spk.detach().to(device=orig_device, dtype=torch.float32)

    eps = 1e-8
    s_norm = torch.linalg.norm(s, dim=-1, keepdim=True).clamp_min(eps)
    a_norm = torch.linalg.norm(a, dim=-1, keepdim=True).clamp_min(eps)
    if w >= 1.0:
        return a.to(device=orig_device, dtype=orig_dtype).clone()

    mixed = w * (a / a_norm) + (1.0 - w) * (s / s_norm)
    mixed_norm = torch.linalg.norm(mixed, dim=-1, keepdim=True).clamp_min(eps)
    blended = (mixed / mixed_norm) * a_norm
    return blended.to(device=orig_device, dtype=orig_dtype)


def _apply_anchor_to_prompt(prompt_item, anchor_spk, anchor_weight: float = _DEFAULT_ANCHOR_WEIGHT):
    """Return a NEW VoiceClonePromptItem with blended ref_spk_embedding while preserving
    the style clip's ref_code, ref_text, and icl_mode intact (never mutates cached item).
    """
    style_spk = getattr(prompt_item, "ref_spk_embedding", None)
    if style_spk is None or anchor_spk is None:
        return prompt_item
    blended_spk = _blend_speaker_embedding(style_spk, anchor_spk, anchor_weight)
    try:
        from qwen_tts.inference.qwen3_tts_model import VoiceClonePromptItem

        return VoiceClonePromptItem(
            ref_code=getattr(prompt_item, "ref_code", None),
            ref_spk_embedding=blended_spk,
            x_vector_only_mode=bool(getattr(prompt_item, "x_vector_only_mode", False)),
            icl_mode=bool(getattr(prompt_item, "icl_mode", True)),
            ref_text=getattr(prompt_item, "ref_text", None),
        )
    except Exception:
        from types import SimpleNamespace

        return SimpleNamespace(
            ref_code=getattr(prompt_item, "ref_code", None),
            ref_spk_embedding=blended_spk,
            x_vector_only_mode=bool(getattr(prompt_item, "x_vector_only_mode", False)),
            icl_mode=bool(getattr(prompt_item, "icl_mode", True)),
            ref_text=getattr(prompt_item, "ref_text", None),
        )


def _get_or_build_anchor_spk(model, anchor_ref_audio: str):
    key = _prompt_cache_key(anchor_ref_audio, "__anchor_spk__")
    if key in _SPEAKER_EMB_CACHE:
        _SPEAKER_EMB_CACHE.move_to_end(key)
        return _SPEAKER_EMB_CACHE[key]

    # Reuse already-cached GPU speaker embedding from _PROMPT_CACHE if anchor clip was already loaded
    base_stat = key[:3]
    for pkey, pitem in _PROMPT_CACHE.items():
        if pkey[:3] == base_stat and getattr(pitem, "ref_spk_embedding", None) is not None:
            spk = pitem.ref_spk_embedding
            _SPEAKER_EMB_CACHE[key] = spk
            while len(_SPEAKER_EMB_CACHE) > _SPEAKER_EMB_CACHE_MAX:
                _SPEAKER_EMB_CACHE.popitem(last=False)
            return spk

    disk_path = _disk_prompt_cache_path(anchor_ref_audio, "__anchor_spk__")
    if disk_path is not None:
        loaded = _load_prompt_from_disk(disk_path)
        if loaded is not None and getattr(loaded, "ref_spk_embedding", None) is not None:
            spk = loaded.ref_spk_embedding
            _SPEAKER_EMB_CACHE[key] = spk
            while len(_SPEAKER_EMB_CACHE) > _SPEAKER_EMB_CACHE_MAX:
                _SPEAKER_EMB_CACHE.popitem(last=False)
            return spk

    prompt_raw = model.create_voice_clone_prompt(
        ref_audio=anchor_ref_audio,
        ref_text=None,
        x_vector_only_mode=True,
    )
    prompt_item = prompt_raw[0] if isinstance(prompt_raw, list) else prompt_raw
    if disk_path is not None:
        _save_prompt_to_disk(disk_path, prompt_item)
    spk = prompt_item.ref_spk_embedding
    _SPEAKER_EMB_CACHE[key] = spk
    while len(_SPEAKER_EMB_CACHE) > _SPEAKER_EMB_CACHE_MAX:
        _SPEAKER_EMB_CACHE.popitem(last=False)
    return spk


def _to_pcm_b64(wav, audio_format: str = "f32le") -> tuple[str, int]:
    import numpy as np

    if hasattr(wav, "detach"):
        wav = wav.detach().float().cpu().numpy()
    arr = np.asarray(wav, dtype=np.float32).squeeze()
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    arr = np.clip(arr, -1.0, 1.0)
    if audio_format not in ("s16le", "f32le"):
        raise ValueError(f"Unsupported audio_format: {audio_format}")
    pcm = (
        arr.astype("<f4").tobytes()
        if audio_format == "f32le"
        else np.rint(arr * 32767.0).astype("<i2").tobytes()
    )
    return base64.b64encode(pcm).decode("ascii"), int(arr.shape[-1])


@contextlib.contextmanager
def _slim_talker_hidden_states(model):
    """Avoid retaining all 29 Talker transformer layer outputs per decode step.

    `qwen_tts`'s `modeling_qwen3_tts.py` hardcodes `output_hidden_states=True`
    (checking `getattr(dict, ...)` on a dict) and builds `talker_hidden_states`
    only from `hid[0][-1][:, -1:]`. Wrapping `talker.forward` runs the backbone
    with `output_hidden_states=False` and passes `(out.past_hidden,)` so output
    tokens/hidden states stay bit-identical while saving ~370 MiB (B=2) to
    ~1.1 GiB (B=4) of VRAM per batch.
    """
    talker = getattr(getattr(model, "model", None), "talker", None)
    if talker is None or not hasattr(talker, "forward"):
        yield
        return

    orig_forward = talker.forward

    @functools.wraps(orig_forward)
    def _wrapped_forward(*args, **kwargs):
        kwargs["output_hidden_states"] = False
        out = orig_forward(*args, **kwargs)
        hs = getattr(out, "hidden_states", None)
        past_h = getattr(out, "past_hidden", None)
        if isinstance(hs, tuple) and len(hs) == 2 and hs[0] is None and past_h is not None:
            out.hidden_states = ((past_h,), hs[1])
        return out

    talker.forward = _wrapped_forward
    try:
        yield
    finally:
        talker.forward = orig_forward


def _validate_ref_audio(ref_audio: str) -> None:
    if not ref_audio or not isinstance(ref_audio, str):
        raise ValueError("qwen3_tts requires a local 'ref_audio' file path")
    if _URL_RE.match(ref_audio):
        raise ValueError("ref_audio must be a local file path; URLs are not accepted (local-first).")
    if not os.path.isfile(ref_audio):
        raise FileNotFoundError(f"ref_audio not found: {ref_audio}")


def _compute_max_new_tokens(texts: list[str]) -> int:
    if not texts:
        return 160
    best = 160
    for t in texts:
        digit_bonus = len(_MULTI_DIGIT_RE.findall(t)) * 18
        budget = int(len(t) * 2.1 + digit_bonus + 48)
        if budget > best:
            best = budget
    return min(1536, max(160, best))


def _build_rolling_prompt_item(
    prev_codes,
    prev_text: str | None,
    canonical_spk,
    rolling_depth: int = 0,
):
    """Build an ICL VoiceClonePromptItem continuing directly off Take N's codec tokens
    (`prev_codes`) + `prev_text`, while ALWAYS anchoring `ref_spk_embedding` to the original
    canonical speaker embedding (zero speaker identity drift!).

    Returns None whenever bounds (`24 <= frames <= 320`), text, or anti-drift depth (`< 3`)
    require a fresh static reference prompt.
    """
    if prev_codes is None or canonical_spk is None:
        return None
    if rolling_depth >= _ROLLING_MAX_DEPTH:
        return None
    clean_text = (prev_text or "").strip()
    if not clean_text:
        return None
    n_frames = int(prev_codes.shape[0]) if hasattr(prev_codes, "shape") else len(prev_codes)
    if n_frames < _ROLLING_MIN_FRAMES or n_frames > _ROLLING_MAX_FRAMES:
        return None
    detached_codes = prev_codes.detach() if hasattr(prev_codes, "detach") else prev_codes
    try:
        from qwen_tts.inference.qwen3_tts_model import VoiceClonePromptItem

        return VoiceClonePromptItem(
            ref_code=detached_codes,
            ref_spk_embedding=canonical_spk,
            x_vector_only_mode=False,
            icl_mode=True,
            ref_text=clean_text,
        )
    except Exception:
        from types import SimpleNamespace

        return SimpleNamespace(
            ref_code=detached_codes,
            ref_spk_embedding=canonical_spk,
            x_vector_only_mode=False,
            icl_mode=True,
            ref_text=clean_text,
        )


def _compute_subtalker_params(temperature: float) -> tuple[float, float]:
    sub_temp = round(min(0.85, max(0.42, 0.42 + (temperature - 0.4) * 0.55)), 3)
    sub_top_p = round(min(0.96, max(0.84, 0.84 + (temperature - 0.4) * 0.16)), 3)
    return sub_temp, sub_top_p


@contextlib.contextmanager
def _subtalker_sampling_scope(sub_temps: list[float], sub_top_ps: list[float]):
    global _ACTIVE_SUBTALKER_SAMPLING
    prev = _ACTIVE_SUBTALKER_SAMPLING
    _ACTIVE_SUBTALKER_SAMPLING = (sub_temps, sub_top_ps)
    try:
        yield
    finally:
        _ACTIVE_SUBTALKER_SAMPLING = prev


def _build_per_row_logits_processor(temps: list[float], top_ps: list[float], top_k: int, device):
    """Apply exact per-row temperature + top_k + nucleus top_p inside a mixed batch."""
    import torch
    import torch.nn.functional as F
    from transformers import LogitsProcessor, LogitsProcessorList

    class _PerRowTempTopPProcessor(LogitsProcessor):
        def __init__(self, row_temps, row_top_ps, row_top_k, dev):
            self.inv_temps = torch.tensor(
                [[1.0 / max(float(t), 1e-4)] for t in row_temps],
                device=dev,
                dtype=torch.float32,
            )
            self.top_ps = torch.tensor(
                [[float(p)] for p in row_top_ps],
                device=dev,
                dtype=torch.float32,
            )
            self.top_k = int(row_top_k or 0)

        def __call__(self, input_ids, scores):
            if scores.shape[0] != self.inv_temps.shape[0]:
                return scores
            orig_dtype = scores.dtype
            logits = scores.float() * self.inv_temps.to(scores.device)
            if self.top_k > 0 and self.top_k < logits.shape[-1]:
                kth = torch.topk(logits, self.top_k, dim=-1).values[..., -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
            probs = F.softmax(sorted_logits, dim=-1)
            cumprobs = probs.cumsum(dim=-1)
            remove = (cumprobs - probs) > self.top_ps.to(scores.device)
            remove[..., 0] = False
            sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
            out = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
            return out.to(orig_dtype)

    return LogitsProcessorList([_PerRowTempTopPProcessor(temps, top_ps, top_k, device)])


def _run_heterogeneous_clone_generation(
    model,
    batch_items: list[tuple[str, str, str, str, str, str | None]],
    temperature: float,
    top_p: float,
    seed,
    stdout,
    anchor_weight: float | None = None,
    item_temps: list[float] | None = None,
    item_top_ps: list[float] | None = None,
):
    import numpy as np
    import torch

    if not batch_items:
        raise ValueError("qwen3_tts requires at least one synthesis item")

    texts: list[str] = []
    langs: list[str] = []
    for text, lang, ref_audio, _ref_text, _style_key, anchor_ref_audio in batch_items:
        if not text:
            raise ValueError("qwen3_tts: empty text item in batch")
        _validate_ref_audio(ref_audio)
        if anchor_ref_audio:
            _validate_ref_audio(anchor_ref_audio)
        texts.append(text)
        langs.append(lang)

    if seed is not None:
        seed_int = int(seed)
        torch.manual_seed(seed_int)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed_int)

    max_new_tokens = _compute_max_new_tokens(texts)
    eff_temps = [
        _clamp_temp(item_temps[i]) if (item_temps and i < len(item_temps) and item_temps[i] is not None) else temperature
        for i in range(len(batch_items))
    ]
    eff_top_ps = [
        _clamp_top_p(item_top_ps[i]) if (item_top_ps and i < len(item_top_ps) and item_top_ps[i] is not None) else top_p
        for i in range(len(batch_items))
    ]
    eff_sub_params = [_compute_subtalker_params(t) for t in eff_temps]
    eff_sub_temps = [sp[0] for sp in eff_sub_params]
    eff_sub_top_ps = [sp[1] for sp in eff_sub_params]
    is_hetero_sampling = len(batch_items) > 1 and (
        len({round(t, 4) for t in eff_temps}) > 1
        or len({round(p, 4) for p in eff_top_ps}) > 1
    )
    sub_temp, sub_top_p = eff_sub_params[0]
    prompt_cache_hits = 0
    per_item_prompts = []

    can_sequential_vocoder = (
        hasattr(model, "model")
        and hasattr(model.model, "generate")
        and hasattr(model.model, "speech_tokenizer")
        and hasattr(model.model.speech_tokenizer, "decode")
        and hasattr(model, "_prompt_items_to_voice_clone_prompt")
        and hasattr(model, "_tokenize_texts")
        and hasattr(model, "_build_assistant_text")
        and hasattr(model, "_build_ref_text")
        and hasattr(model, "_merge_generate_kwargs")
    )

    try:
        with _heartbeating(stdout, "generating"):
            for _text, _lang, ref_audio, ref_text, style_key, anchor_ref_audio in batch_items:
                item_prompt, hit = _get_or_build_prompt(model, ref_audio, ref_text)
                if hit:
                    prompt_cache_hits += 1
                item_w = _resolve_anchor_weight(style_key, anchor_weight)
                if (
                    anchor_ref_audio
                    and item_w > 0.0
                    and os.path.abspath(anchor_ref_audio) != os.path.abspath(ref_audio)
                ):
                    anchor_spk = _get_or_build_anchor_spk(model, anchor_ref_audio)
                    item_prompt = _apply_anchor_to_prompt(item_prompt, anchor_spk, item_w)
                per_item_prompts.append(item_prompt)

            if can_sequential_vocoder:
                with torch.inference_mode():
                    if hasattr(model, "_validate_languages"):
                        model._validate_languages(langs)

                    voice_clone_prompt_dict = model._prompt_items_to_voice_clone_prompt(
                        per_item_prompts
                    )
                    input_ids = model._tokenize_texts(
                        [model._build_assistant_text(t) for t in texts]
                    )
                    ref_ids = []
                    for item_p in per_item_prompts:
                        rt = getattr(item_p, "ref_text", None)
                        if rt is None or rt == "":
                            ref_ids.append(None)
                        else:
                            ref_ids.append(
                                model._tokenize_texts([model._build_ref_text(rt)])[0]
                            )

                    if is_hetero_sampling:
                        base_kw = model._merge_generate_kwargs(
                            temperature=1.0,
                            top_p=1.0,
                            subtalker_temperature=round(sum(eff_sub_temps) / len(eff_sub_temps), 3),
                            subtalker_top_p=round(sum(eff_sub_top_ps) / len(eff_sub_top_ps), 3),
                            repetition_penalty=1.05,
                            do_sample=True,
                            max_new_tokens=max_new_tokens,
                        )
                        eff_top_k = int(base_kw.get("top_k", 50) or 50)
                        base_kw["top_k"] = 0
                        dev = next(model.model.parameters()).device
                        lp = _build_per_row_logits_processor(eff_temps, eff_top_ps, eff_top_k, dev)
                        with _slim_talker_hidden_states(model), _subtalker_sampling_scope(
                            eff_sub_temps, eff_sub_top_ps
                        ):
                            talker_codes_list, _ = model.model.generate(
                                input_ids=input_ids,
                                ref_ids=ref_ids,
                                voice_clone_prompt=voice_clone_prompt_dict,
                                languages=langs,
                                non_streaming_mode=True,
                                logits_processor=lp,
                                **base_kw,
                            )
                    else:
                        gen_kwargs = model._merge_generate_kwargs(
                            temperature=eff_temps[0],
                            top_p=eff_top_ps[0],
                            subtalker_temperature=eff_sub_temps[0],
                            subtalker_top_p=eff_sub_top_ps[0],
                            repetition_penalty=1.05,
                            do_sample=True,
                            max_new_tokens=max_new_tokens,
                        )
                        with _slim_talker_hidden_states(model):
                            talker_codes_list, _ = model.model.generate(
                                input_ids=input_ids,
                                ref_ids=ref_ids,
                                voice_clone_prompt=voice_clone_prompt_dict,
                                languages=langs,
                                non_streaming_mode=True,
                                **gen_kwargs,
                            )
                    talker_codes_list = list(talker_codes_list)

                    # Detect silent truncation (hit max_new_tokens ceiling) and retry ONLY that item once
                    retry_tokens = min(2048, max_new_tokens * 2)
                    for i, codes in enumerate(talker_codes_list):
                        codes_len = int(codes.shape[0]) if hasattr(codes, "shape") else len(codes)
                        if codes_len >= max_new_tokens and retry_tokens > max_new_tokens:
                            print(
                                f"[qwen3_worker] WARNING: item {i} hit max_new_tokens={max_new_tokens} "
                                f"(len={codes_len}); retrying item once with max_new_tokens={retry_tokens}",
                                file=sys.stderr,
                                flush=True,
                            )
                            single_prompt_dict = model._prompt_items_to_voice_clone_prompt(
                                [per_item_prompts[i]]
                            )
                            retry_kwargs = model._merge_generate_kwargs(
                                temperature=eff_temps[i],
                                top_p=eff_top_ps[i],
                                subtalker_temperature=eff_sub_temps[i],
                                subtalker_top_p=eff_sub_top_ps[i],
                                repetition_penalty=1.05,
                                do_sample=True,
                                max_new_tokens=retry_tokens,
                            )
                            with _slim_talker_hidden_states(model):
                                retry_codes, _ = model.model.generate(
                                    input_ids=[input_ids[i]],
                                    ref_ids=[ref_ids[i]],
                                    voice_clone_prompt=single_prompt_dict,
                                    languages=[langs[i]],
                                    non_streaming_mode=True,
                                    **retry_kwargs,
                                )
                            if retry_codes:
                                talker_codes_list[i] = retry_codes[0]

                    # Decode speech_tokenizer ONE item at a time to slash peak vocoder VRAM by ~1.5-2.0 GB
                    wavs = []
                    fs = QWEN3_SAMPLE_RATE
                    ref_code_list = voice_clone_prompt_dict.get("ref_code", None)
                    for i, codes in enumerate(talker_codes_list):
                        ref_code = (
                            ref_code_list[i]
                            if (ref_code_list is not None and i < len(ref_code_list))
                            else None
                        )
                        if ref_code is not None:
                            combined = torch.cat([ref_code.to(codes.device), codes], dim=0)
                            ref_len = int(ref_code.shape[0])
                            total_len = int(combined.shape[0])
                        else:
                            combined = codes
                            ref_len = 0
                            total_len = int(codes.shape[0])

                        decoded_wavs, item_fs = model.model.speech_tokenizer.decode(
                            [{"audio_codes": combined}]
                        )
                        if item_fs:
                            fs = int(item_fs)
                        wav_item = decoded_wavs[0]
                        if hasattr(wav_item, "detach"):
                            wav_np = wav_item.detach().float().cpu().numpy()
                        else:
                            wav_np = np.asarray(wav_item, dtype=np.float32)
                        if ref_code is not None and ref_len > 0:
                            cut = int(ref_len / max(total_len, 1) * wav_np.shape[0])
                            wav_np = wav_np[cut:]
                        wavs.append(np.ascontiguousarray(wav_np, dtype=np.float32))
                        del combined, decoded_wavs, wav_item

                    del talker_codes_list, input_ids, ref_ids
            else:
                with torch.inference_mode():
                    try:
                        wavs, fs = model.generate_voice_clone(
                            text=texts,
                            language=langs,
                            voice_clone_prompt=per_item_prompts,
                            non_streaming_mode=True,
                            temperature=temperature,
                            top_p=top_p,
                            subtalker_temperature=sub_temp,
                            subtalker_top_p=sub_top_p,
                            repetition_penalty=1.05,
                            do_sample=True,
                            max_new_tokens=max_new_tokens,
                        )
                    except TypeError:
                        wavs, fs = model.generate_voice_clone(
                            text=texts,
                            language=langs,
                            voice_clone_prompt=per_item_prompts,
                            temperature=temperature,
                            top_p=top_p,
                            do_sample=True,
                        )
    except torch.cuda.OutOfMemoryError:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise

    return wavs, int(fs or QWEN3_SAMPLE_RATE), prompt_cache_hits


def _run_continuous_clone_generation(
    model,
    continuous_items: list[tuple[str, str, str, str, str, str | None, bool]],
    temperature: float,
    top_p: float,
    seed,
    stdout,
    anchor_weight: float | None = None,
):
    """Sequential continuous-take synthesis with Rolling Acoustic Context.

    Each tuple in `continuous_items` is:
      `(text, lang, ref_audio, ref_text, style_key, anchor_ref_audio, allow_rolling)`.
    Consecutive same-style takes reuse Take N's `talker_codes` + `text` as the ICL prefix
    while keeping `ref_spk_embedding` strictly locked to the original canonical style/anchored
    embedding (resetting every `_ROLLING_MAX_DEPTH` hops to prevent drift).
    """
    import numpy as np
    import torch

    if not continuous_items:
        raise ValueError("qwen3_tts: synthesize_continuous requires at least one item")

    for text, _lang, ref_audio, _ref_text, _style_key, anchor_ref_audio, _allow_rolling in continuous_items:
        if not text:
            raise ValueError("qwen3_tts: empty text item in synthesize_continuous")
        _validate_ref_audio(ref_audio)
        if anchor_ref_audio:
            _validate_ref_audio(anchor_ref_audio)

    if seed is not None:
        seed_int = int(seed)
        torch.manual_seed(seed_int)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed_int)

    sub_temp, sub_top_p = _compute_subtalker_params(temperature)
    prompt_cache_hits = 0
    rolling_hits = 0
    results: list[tuple[object, bool]] = []
    fs = QWEN3_SAMPLE_RATE
    total_items = len(continuous_items)

    can_sequential_vocoder = (
        hasattr(model, "model")
        and hasattr(model.model, "generate")
        and hasattr(model.model, "speech_tokenizer")
        and hasattr(model.model.speech_tokenizer, "decode")
        and hasattr(model, "_prompt_items_to_voice_clone_prompt")
        and hasattr(model, "_tokenize_texts")
        and hasattr(model, "_build_assistant_text")
        and hasattr(model, "_build_ref_text")
        and hasattr(model, "_merge_generate_kwargs")
    )

    prev_codes = None
    prev_text: str | None = None
    prev_style_key: str | None = None
    rolling_depth = 0
    canonical_spk_by_style: dict[str, object] = {}

    try:
        with _heartbeating(stdout, "generating"):
            for i, (
                text,
                lang,
                ref_audio,
                ref_text,
                style_key,
                anchor_ref_audio,
                allow_rolling,
            ) in enumerate(continuous_items):
                used_rolling = False
                active_prompt = None

                if (
                    can_sequential_vocoder
                    and allow_rolling
                    and prev_style_key is not None
                    and prev_style_key == style_key
                    and prev_codes is not None
                ):
                    canonical_spk = canonical_spk_by_style.get(style_key)
                    if canonical_spk is None:
                        base_prompt, hit = _get_or_build_prompt(model, ref_audio, ref_text)
                        if hit:
                            prompt_cache_hits += 1
                        item_w = _resolve_anchor_weight(style_key, anchor_weight)
                        if (
                            anchor_ref_audio
                            and item_w > 0.0
                            and os.path.abspath(anchor_ref_audio) != os.path.abspath(ref_audio)
                        ):
                            anchor_spk = _get_or_build_anchor_spk(model, anchor_ref_audio)
                            base_prompt = _apply_anchor_to_prompt(base_prompt, anchor_spk, item_w)
                        canonical_spk = getattr(base_prompt, "ref_spk_embedding", None)
                        if canonical_spk is not None:
                            canonical_spk_by_style[style_key] = canonical_spk

                    rolling_prompt = _build_rolling_prompt_item(
                        prev_codes,
                        prev_text,
                        canonical_spk,
                        rolling_depth=rolling_depth,
                    )
                    if rolling_prompt is not None:
                        active_prompt = rolling_prompt
                        used_rolling = True
                        rolling_depth += 1
                        rolling_hits += 1

                if active_prompt is None:
                    static_prompt, hit = _get_or_build_prompt(model, ref_audio, ref_text)
                    if hit:
                        prompt_cache_hits += 1
                    item_w = _resolve_anchor_weight(style_key, anchor_weight)
                    if (
                        anchor_ref_audio
                        and item_w > 0.0
                        and os.path.abspath(anchor_ref_audio) != os.path.abspath(ref_audio)
                    ):
                        anchor_spk = _get_or_build_anchor_spk(model, anchor_ref_audio)
                        static_prompt = _apply_anchor_to_prompt(static_prompt, anchor_spk, item_w)
                    spk = getattr(static_prompt, "ref_spk_embedding", None)
                    if spk is not None:
                        canonical_spk_by_style[style_key] = spk
                    active_prompt = static_prompt
                    used_rolling = False
                    rolling_depth = 0

                max_new_tokens = _compute_max_new_tokens([text])

                if can_sequential_vocoder:
                    with torch.inference_mode():
                        if hasattr(model, "_validate_languages"):
                            model._validate_languages([lang])

                        voice_clone_prompt_dict = model._prompt_items_to_voice_clone_prompt(
                            [active_prompt]
                        )
                        input_ids = model._tokenize_texts([model._build_assistant_text(text)])
                        rt = getattr(active_prompt, "ref_text", None)
                        ref_ids = [
                            None
                            if (rt is None or rt == "")
                            else model._tokenize_texts([model._build_ref_text(rt)])[0]
                        ]
                        gen_kwargs = model._merge_generate_kwargs(
                            temperature=temperature,
                            top_p=top_p,
                            subtalker_temperature=sub_temp,
                            subtalker_top_p=sub_top_p,
                            repetition_penalty=1.05,
                            do_sample=True,
                            max_new_tokens=max_new_tokens,
                        )
                        with _slim_talker_hidden_states(model):
                            talker_codes_list, _ = model.model.generate(
                                input_ids=input_ids,
                                ref_ids=ref_ids,
                                voice_clone_prompt=voice_clone_prompt_dict,
                                languages=[lang],
                                non_streaming_mode=True,
                                **gen_kwargs,
                            )
                        codes = talker_codes_list[0]
                        codes_len = int(codes.shape[0]) if hasattr(codes, "shape") else len(codes)
                        retry_tokens = min(2048, max_new_tokens * 2)
                        if codes_len >= max_new_tokens and retry_tokens > max_new_tokens:
                            print(
                                f"[qwen3_worker] WARNING: continuous item {i} hit max_new_tokens={max_new_tokens} "
                                f"(len={codes_len}); retrying once with max_new_tokens={retry_tokens}",
                                file=sys.stderr,
                                flush=True,
                            )
                            retry_kwargs = model._merge_generate_kwargs(
                                temperature=temperature,
                                top_p=top_p,
                                subtalker_temperature=sub_temp,
                                subtalker_top_p=sub_top_p,
                                repetition_penalty=1.05,
                                do_sample=True,
                                max_new_tokens=retry_tokens,
                            )
                            with _slim_talker_hidden_states(model):
                                retry_codes, _ = model.model.generate(
                                    input_ids=input_ids,
                                    ref_ids=ref_ids,
                                    voice_clone_prompt=voice_clone_prompt_dict,
                                    languages=[lang],
                                    non_streaming_mode=True,
                                    **retry_kwargs,
                                )
                            if retry_codes:
                                codes = retry_codes[0]

                        ref_code_list = voice_clone_prompt_dict.get("ref_code", None)
                        ref_code = ref_code_list[0] if ref_code_list else None
                        if ref_code is not None:
                            combined = torch.cat([ref_code.to(codes.device), codes], dim=0)
                            ref_len = int(ref_code.shape[0])
                            total_len = int(combined.shape[0])
                        else:
                            combined = codes
                            ref_len = 0
                            total_len = int(codes.shape[0])

                        decoded_wavs, item_fs = model.model.speech_tokenizer.decode(
                            [{"audio_codes": combined}]
                        )
                        if item_fs:
                            fs = int(item_fs)
                        wav_item = decoded_wavs[0]
                        if hasattr(wav_item, "detach"):
                            wav_np = wav_item.detach().float().cpu().numpy()
                        else:
                            wav_np = np.asarray(wav_item, dtype=np.float32)
                        if ref_code is not None and ref_len > 0:
                            cut = int(ref_len / max(total_len, 1) * wav_np.shape[0])
                            wav_np = wav_np[cut:]
                        wav_out = np.ascontiguousarray(wav_np, dtype=np.float32)

                        prev_codes = codes.detach() if hasattr(codes, "detach") else codes
                        prev_text = text
                        prev_style_key = style_key

                        del combined, decoded_wavs, wav_item, input_ids, ref_ids
                else:
                    with torch.inference_mode():
                        wavs_one, item_fs = model.generate_voice_clone(
                            text=[text],
                            language=[lang],
                            voice_clone_prompt=[active_prompt],
                            non_streaming_mode=True,
                            temperature=temperature,
                            top_p=top_p,
                            subtalker_temperature=sub_temp,
                            subtalker_top_p=sub_top_p,
                            repetition_penalty=1.05,
                            do_sample=True,
                            max_new_tokens=max_new_tokens,
                        )
                        if item_fs:
                            fs = int(item_fs)
                        wav_out = wavs_one[0]
                        prev_codes = None
                        prev_text = None
                        prev_style_key = style_key

                results.append((wav_out, used_rolling))
                pct = min(99, max(5, int(((i + 1) / max(total_items, 1)) * 100)))
                _send(
                    stdout,
                    {
                        "op": "progress",
                        "stage": "generating",
                        "item_index": i + 1,
                        "total_items": total_items,
                        "rolling_used": used_rolling,
                        "percent": pct,
                    },
                )
    except torch.cuda.OutOfMemoryError:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise

    return results, int(fs or QWEN3_SAMPLE_RATE), prompt_cache_hits, rolling_hits


def _handle_synthesize(msg: dict, stdout) -> None:
    text = msg.get("text")
    if not text or not isinstance(text, str) or not text.strip():
        raise ValueError("synthesize: missing or empty 'text'")

    model = _load_model(stdout)
    _ensure_lora_adapter(model, msg.get("lora_adapter_path"))
    lang = map_language(msg.get("language"))
    ref_audio = msg.get("ref_audio") or ""
    ref_text = (msg.get("ref_text") or "").strip()
    anchor_ref_audio = (msg.get("anchor_ref_audio") or "").strip() or None
    anchor_weight = msg.get("anchor_weight")
    style_key = str(msg.get("style_key") or "default").strip() or "default"
    temperature = _clamp_temp(msg.get("temperature", 0.62))
    top_p = _clamp_top_p(msg.get("top_p", 0.88))
    audio_format = msg.get("audio_format", "f32le")

    wavs, fs, hits = _run_heterogeneous_clone_generation(
        model,
        [(text.strip(), lang, ref_audio, ref_text, style_key, anchor_ref_audio)],
        temperature,
        top_p,
        msg.get("seed"),
        stdout,
        anchor_weight=anchor_weight,
    )

    pcm_b64, n_samples = _to_pcm_b64(wavs[0], audio_format)
    _send(
        stdout,
        {
            "op": "audio",
            "audio_pcm_b64": pcm_b64,
            "audio_format": audio_format,
            "sample_rate": fs,
            "n_samples": n_samples,
            "prompt_cache_hit": hits > 0,
            "prompt_cache_hits": hits,
        },
    )


def _handle_synthesize_batch(msg: dict, stdout) -> None:
    default_lang = map_language(msg.get("language"))
    temperature = _clamp_temp(msg.get("temperature", 0.62))
    top_p = _clamp_top_p(msg.get("top_p", 0.88))
    anchor_weight = msg.get("anchor_weight")
    top_anchor_ref = (msg.get("anchor_ref_audio") or "").strip() or None
    top_style_key = str(msg.get("style_key") or "default").strip() or "default"
    audio_format = msg.get("audio_format", "f32le")

    raw_items = msg.get("items")
    batch_items: list[tuple[str, str, str, str, str, str | None]] = []
    item_temps: list[float] = []
    item_top_ps: list[float] = []
    if isinstance(raw_items, list) and raw_items:
        for entry in raw_items:
            if not isinstance(entry, dict):
                raise ValueError("synthesize_batch: each entry in 'items' must be an object")
            text = str(entry.get("text") or "").strip()
            if not text:
                raise ValueError("synthesize_batch: empty text in 'items'")
            item_lang = map_language(entry.get("language") or default_lang)
            ref_audio = entry.get("ref_audio") or msg.get("ref_audio") or ""
            ref_text = (entry.get("ref_text") or "").strip()
            item_style = str(entry.get("style_key") or top_style_key).strip() or "default"
            if "anchor_ref_audio" in entry:
                item_anchor = (entry.get("anchor_ref_audio") or "").strip() or None
            else:
                item_anchor = top_anchor_ref
            batch_items.append((text, item_lang, ref_audio, ref_text, item_style, item_anchor))
            item_temps.append(
                _clamp_temp(entry["temperature"]) if entry.get("temperature") is not None else temperature
            )
            item_top_ps.append(
                _clamp_top_p(entry["top_p"]) if entry.get("top_p") is not None else top_p
            )
    else:
        raw_texts = msg.get("texts")
        if not isinstance(raw_texts, list) or not raw_texts:
            raise ValueError("synthesize_batch: missing or empty 'items' or 'texts' list")
        ref_audio = msg.get("ref_audio") or ""
        ref_text = (msg.get("ref_text") or "").strip()
        for raw_t in raw_texts:
            text = str(raw_t).strip()
            if not text:
                raise ValueError("synthesize_batch: empty text item in batch")
            batch_items.append((text, default_lang, ref_audio, ref_text, top_style_key, top_anchor_ref))
            item_temps.append(temperature)
            item_top_ps.append(top_p)

    model = _load_model(stdout)
    _ensure_lora_adapter(model, msg.get("lora_adapter_path"))
    wavs, fs, hits = _run_heterogeneous_clone_generation(
        model,
        batch_items,
        temperature,
        top_p,
        msg.get("seed"),
        stdout,
        anchor_weight=anchor_weight,
        item_temps=item_temps,
        item_top_ps=item_top_ps,
    )

    items = []
    for wav in wavs:
        pcm_b64, n_samples = _to_pcm_b64(wav, audio_format)
        items.append({"audio_pcm_b64": pcm_b64, "n_samples": n_samples})

    _send(
        stdout,
        {
            "op": "audio_batch",
            "sample_rate": fs,
            "audio_format": audio_format,
            "prompt_cache_hit": hits > 0,
            "prompt_cache_hits": hits,
            "items": items,
        },
    )


def _handle_synthesize_continuous(msg: dict, stdout) -> None:
    default_lang = map_language(msg.get("language"))
    temperature = _clamp_temp(msg.get("temperature", 0.62))
    top_p = _clamp_top_p(msg.get("top_p", 0.88))
    anchor_weight = msg.get("anchor_weight")
    top_anchor_ref = (msg.get("anchor_ref_audio") or "").strip() or None
    audio_format = msg.get("audio_format", "f32le")

    raw_items = msg.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError("synthesize_continuous: missing or empty 'items' list")

    continuous_items: list[tuple[str, str, str, str, str, str | None, bool]] = []
    for entry in raw_items:
        if not isinstance(entry, dict):
            raise ValueError("synthesize_continuous: each entry in 'items' must be an object")
        text = str(entry.get("text") or "").strip()
        if not text:
            raise ValueError("synthesize_continuous: empty text in 'items'")
        item_lang = map_language(entry.get("language") or default_lang)
        ref_audio = entry.get("ref_audio") or msg.get("ref_audio") or ""
        ref_text = (entry.get("ref_text") or "").strip()
        style_key = str(entry.get("style_key") or "default").strip() or "default"
        if "anchor_ref_audio" in entry:
            item_anchor = (entry.get("anchor_ref_audio") or "").strip() or None
        else:
            item_anchor = top_anchor_ref
        allow_rolling = bool(entry.get("allow_rolling", True))
        continuous_items.append(
            (text, item_lang, ref_audio, ref_text, style_key, item_anchor, allow_rolling)
        )

    model = _load_model(stdout)
    _ensure_lora_adapter(model, msg.get("lora_adapter_path"))
    results, fs, hits, rolling_hits = _run_continuous_clone_generation(
        model,
        continuous_items,
        temperature,
        top_p,
        msg.get("seed"),
        stdout,
        anchor_weight=anchor_weight,
    )

    items = []
    for wav, used_rolling in results:
        pcm_b64, n_samples = _to_pcm_b64(wav, audio_format)
        items.append(
            {
                "audio_pcm_b64": pcm_b64,
                "n_samples": n_samples,
                "rolling_used": bool(used_rolling),
            }
        )

    _send(
        stdout,
        {
            "op": "audio_batch",
            "sample_rate": fs,
            "audio_format": audio_format,
            "prompt_cache_hit": hits > 0,
            "prompt_cache_hits": hits,
            "rolling_hits": rolling_hits,
            "items": items,
        },
    )


def _cleanup_vram() -> None:
    global _MODEL, _BASE_SNAPSHOT_DIR, _ACTIVE_LORA_KEY
    global _CP_GRAPH_POOL, _TALKER_KV_POOL, _TALKER_GRAPH_POOL
    _TALKER_GRAPH_CACHE.clear()
    _TALKER_GRAPH_FAILED_KEYS.clear()
    _TALKER_KV_POOL = None
    _TALKER_GRAPH_POOL = None
    _CP_GRAPH_CACHE.clear()
    _CP_GRAPH_FAILED_KEYS.clear()
    _CP_GRAPH_POOL = None
    _PROMPT_CACHE.clear()
    _SPEAKER_EMB_CACHE.clear()
    _ACTIVE_LORA_KEY = None
    _ACTIVE_LORA_MODIFIED.clear()
    _ACTIVE_LORA_FALLBACK_DELTAS.clear()
    _BASE_SNAPSHOT_DIR = None
    _MODEL = None
    try:
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


# -- main loop ---------------------------------------------------------------


def main() -> int:
    stdin = sys.stdin.buffer
    _frame_fd = os.dup(1)
    os.dup2(2, 1)
    stdout = os.fdopen(_frame_fd, "wb")

    _send(
        stdout,
        {
            "op": "ready",
            "engine": "qwen3_tts",
            "sample_rate": QWEN3_SAMPLE_RATE,
            "supports_batch": True,
            "supports_continuous": True,
            "supports_lora": True,
            "cuda_graph": True,
        },
    )

    while True:
        try:
            msg = _recv(stdin)
        except Exception as exc:
            _send(
                stdout,
                {
                    "op": "error",
                    "stage": "recv",
                    "message": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                },
            )
            return 1
        if msg is None:
            _cleanup_vram()
            return 0
        op = msg.get("op") if isinstance(msg, dict) else None
        try:
            if op == "ping":
                _send(
                    stdout,
                    {
                        "op": "pong",
                        "vram_mb": _measure_vram_mb(),
                        "prompt_cache_entries": len(_PROMPT_CACHE),
                        "cuda_graph_entries": len(_CP_GRAPH_CACHE),
                        "talker_cuda_graph_entries": len(_TALKER_GRAPH_CACHE),
                        "supports_batch": True,
                        "supports_continuous": True,
                        "supports_lora": True,
                        "active_lora": _ACTIVE_LORA_KEY[0] if _ACTIVE_LORA_KEY else None,
                    },
                )
            elif op == "synthesize":
                _handle_synthesize(msg, stdout)
            elif op == "synthesize_batch":
                _handle_synthesize_batch(msg, stdout)
            elif op == "synthesize_continuous":
                _handle_synthesize_continuous(msg, stdout)
            elif op == "shutdown":
                _cleanup_vram()
                return 0
            else:
                _send(
                    stdout,
                    {
                        "op": "error",
                        "stage": "dispatch",
                        "message": f"unknown op: {op!r}",
                    },
                )
        except Exception as exc:
            _send(
                stdout,
                {
                    "op": "error",
                    "stage": op or "unknown",
                    "message": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                },
            )


if __name__ == "__main__":
    sys.exit(main())
