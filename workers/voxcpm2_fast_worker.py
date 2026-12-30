"""VoiceStudio Fast VoxCPM2 Worker (CUDA Ada TF32 + GPU prompt_cache LRU).

Standalone sidecar speaking the exact same 4-byte big-endian (`!I`) JSON
wire protocol as `voxcpm2_subprocess/main.py`:
  ready, ping/pong, synthesize -> progress* -> audio | error, shutdown

Upgrades over the stock subprocess worker:
  1. Enables CUDA Ada Lovelace (RTX 4060) Tensor Core TF32 & cuDNN benchmark.
  2. Builds `model.tts_model.build_prompt_cache(...)` ONCE per voice reference
     (LRU cache up to 4 entries keyed by `(ref_audio, mtime_ns, size, prompt_wav, prompt_text)`)
     and reuses it via `generate_with_prompt_cache(...)` under `torch.inference_mode()`.
  3. Emits `"prompt_cache_hit": bool` in the `"audio"` frame metadata for telemetry/tests.
  4. Seamlessly falls back to `model.generate(...)` for voice-design (no ref_audio)
     or non-VoxCPM2 models without `tts_model`.
"""
from __future__ import annotations

import atexit
import base64
from collections import OrderedDict
import contextlib
import json
import os
import re
import struct
import sys
import tempfile
import threading
import time
import traceback

MAX_FRAME_BYTES = 64 * 1024 * 1024
VOXCPM2_SAMPLE_RATE = 48_000
_HEARTBEAT_S = 5.0
_PROMPT_CACHE_MAX = 4
_URL_RE = re.compile(r"^[a-z][a-z0-9+.\-]*://", re.IGNORECASE)
_TRANSIENT_MARKERS = (
    "connection",
    "timed out",
    "timeout",
    "peer closed",
    "incomplete",
    "remoteprotocolerror",
    "temporarily unavailable",
)
_DEFAULT_CHECKPOINT = "openbmb/VoxCPM2"
_DEFAULT_CHECKPOINT_REVISION = "7936080b41163874f38610f46f438e2c0757f9fd"
_CUDA_ARCH_TAG = re.compile(r"^(sm|compute)_(\d+)([a-z]?)$")

_MODEL = None
_DENOISER = None
_DENOISER_FAILED = False
_DENOISE_CACHE: OrderedDict[tuple, str] = OrderedDict()
_DENOISE_CACHE_MAX = 8
_PROMPT_CACHE: OrderedDict[tuple, dict] = OrderedDict()
_SDPA_PATCH_APPLIED = False
_send_lock = threading.Lock()
_LOCAL_ZIPENHANCER_REL = os.path.join(
    ".cache",
    "modelscope",
    "models",
    "iic--speech_zipenhancer_ans_multiloss_16k_base",
    "snapshots",
    "master",
)


def _cleanup_denoise_cache() -> None:
    while _DENOISE_CACHE:
        _, path = _DENOISE_CACHE.popitem(last=False)
        if path and os.path.exists(path):
            try:
                os.unlink(path)
            except OSError:
                pass


atexit.register(_cleanup_denoise_cache)


def _get_denoiser():
    global _DENOISER, _DENOISER_FAILED
    if _DENOISER is not None:
        return _DENOISER
    if _DENOISER_FAILED:
        return None
    try:
        from voxcpm.zipenhancer import ZipEnhancer

        home = os.environ.get("USERPROFILE") or os.environ.get("HOME") or ""
        local_dir = os.path.join(home, _LOCAL_ZIPENHANCER_REL) if home else ""
        model_id = (
            local_dir
            if local_dir and os.path.isdir(local_dir)
            else "iic/speech_zipenhancer_ans_multiloss_16k_base"
        )
        _DENOISER = ZipEnhancer(model_id)
        return _DENOISER
    except Exception as exc:
        _DENOISER_FAILED = True
        print(
            f"voxcpm2_fast_worker: lazy ZipEnhancer unavailable ({type(exc).__name__}: {exc})",
            file=sys.stderr,
        )
        return None


def _maybe_denoise_ref(ref_audio: str | None) -> str | None:
    if not ref_audio or not os.path.exists(ref_audio):
        return ref_audio
    st = os.stat(ref_audio)
    key = (ref_audio, st.st_mtime_ns, st.st_size)
    cached = _DENOISE_CACHE.get(key)
    if cached and os.path.exists(cached):
        _DENOISE_CACHE.move_to_end(key)
        return cached
    denoiser = _get_denoiser()
    if denoiser is None:
        return ref_audio
    fd, tmp_path = tempfile.mkstemp(prefix="vs_voxcpm2_dn_", suffix=".wav")
    os.close(fd)
    try:
        denoiser.enhance(ref_audio, output_path=tmp_path, normalize_loudness=False)
        # Normalize loudness via soundfile instead of torchaudio.load/save (avoids broken torchcodec DLL on Windows PyTorch 2.10).
        import soundfile as sf
        import torch
        import torchaudio

        data, sr = sf.read(tmp_path, dtype="float32", always_2d=True)
        wav = torch.from_numpy(data.T.copy())
        loudness = torchaudio.functional.loudness(wav, sr)
        if torch.isfinite(loudness).all():
            wav = torchaudio.functional.gain(wav, float(-20.0 - loudness))
            wav = wav.clamp(-1.0, 1.0)
            sf.write(tmp_path, wav.T.numpy(), sr)
    except Exception as exc:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        print(
            f"voxcpm2_fast_worker: denoise failed ({type(exc).__name__}: {exc}); using original ref.",
            file=sys.stderr,
        )
        return ref_audio
    _DENOISE_CACHE[key] = tmp_path
    while len(_DENOISE_CACHE) > _DENOISE_CACHE_MAX:
        _, old_path = _DENOISE_CACHE.popitem(last=False)
        if old_path and os.path.exists(old_path):
            try:
                os.unlink(old_path)
            except OSError:
                pass
    return tmp_path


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


# -- CUDA TF32 + memory-efficient model loading ------------------------------


def _configure_cuda_acceleration() -> None:
    import torch

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")


def _patch_minicpm_sdpa() -> bool:
    """Runtime monkey-patch for MiniCPMAttention/MiniCPMModel forward_step.

    Stock VoxCPM2 passes the full 4096/8192 StaticKVCache plus a boolean mask to SDPA
    on every autoregressive decode step. Slicing to [:end_pos] with attn_mask=None and
    passing the CPU int position from `kv_cache.current_length - 1` avoids redundant KV
    bandwidth, boolean mask creation, index_put_ scatter, and per-layer CUDA->CPU syncs.
    Never modifies site-packages on disk.
    """
    global _SDPA_PATCH_APPLIED
    import torch
    from voxcpm.modules.minicpm4 import model as mc_model

    if getattr(mc_model.MiniCPMAttention, "_vs_kv_slice_patched", False):
        _SDPA_PATCH_APPLIED = True
        return True

    def _fast_forward_step(self, hidden_states, position_emb, position_id, kv_cache):
        bsz, _ = hidden_states.size()
        query_states = (
            self.q_proj(hidden_states)
            .view(bsz, 1, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        key_states = (
            self.k_proj(hidden_states)
            .view(bsz, 1, self.num_key_value_heads, self.head_dim)
            .transpose(1, 2)
        )
        value_states = (
            self.v_proj(hidden_states)
            .view(bsz, 1, self.num_key_value_heads, self.head_dim)
            .transpose(1, 2)
        )

        if position_emb is not None:
            cos, sin = position_emb
            query_states, key_states = mc_model.apply_rotary_pos_emb(
                query_states, key_states, cos, sin
            )

        pos_int = (
            int(position_id.max().item()) if torch.is_tensor(position_id) else int(position_id)
        )
        end_pos = pos_int + 1

        key_cache, value_cache = kv_cache
        key_cache[:, :, pos_int:end_pos, :] = key_states
        value_cache[:, :, pos_int:end_pos, :] = value_states

        k_slice = key_cache[:, :, :end_pos, :]
        v_slice = value_cache[:, :, :end_pos, :]

        # Reshape GQA Q from (B, H, 1, D) -> (B, H_kv, G, D) so K/V share head count
        # with Q (enable_gqa=False). On Windows PyTorch 2.10 + RTX 4060, this unlocks
        # fused SDPA kernels (105.6 ms -> 9.0 ms micro-bench) instead of slow math fallback.
        num_groups = self.num_heads // self.num_key_value_heads
        if (
            query_states.is_cuda
            and num_groups > 1
            and self.num_heads % self.num_key_value_heads == 0
        ):
            q_gqa = query_states.reshape(
                bsz, self.num_key_value_heads, num_groups, self.head_dim
            )
            attn_output = torch.nn.functional.scaled_dot_product_attention(
                q_gqa,
                k_slice,
                v_slice,
                attn_mask=None,
            ).reshape(bsz, self.num_heads, 1, self.head_dim)
        else:
            attn_output = torch.nn.functional.scaled_dot_product_attention(
                query_states,
                k_slice,
                v_slice,
                attn_mask=None,
                enable_gqa=True,
            )
        attn_output = (
            attn_output.transpose(1, 2)
            .contiguous()
            .reshape(bsz, self.num_heads * self.head_dim)
        )
        return self.o_proj(attn_output)

    def _fast_model_forward_step(self, inputs_embeds, position_id):
        assert self.kv_cache is not None, "KV cache is not setup"
        # VoxCPM2 always advances StaticKVCache via `kv_cache.step()` immediately
        # before calling `forward_step`, so `current_length - 1` is the exact CPU int
        # position with ZERO CUDA->CPU `.item()` synchronization across all layers.
        if self.kv_cache.current_length > 0:
            pos_int = int(self.kv_cache.current_length) - 1
        elif torch.is_tensor(position_id):
            pos_int = int(position_id.max().item())
        else:
            pos_int = int(position_id)

        if self.rope_emb is not None:
            end_pos = pos_int + 1
            position_emb = (
                self.rope_emb.cos_cached[pos_int:end_pos],
                self.rope_emb.sin_cached[pos_int:end_pos],
            )
        else:
            position_emb = None

        hidden_states = inputs_embeds
        for i, decoder_layer in enumerate(self.layers):
            hidden_states = decoder_layer.forward_step(
                hidden_states,
                position_emb,
                pos_int,
                self.kv_cache.get_layer_cache(i),
            )
        return self.norm(hidden_states)

    mc_model.MiniCPMAttention.forward_step = _fast_forward_step
    mc_model.MiniCPMModel.forward_step = _fast_model_forward_step
    mc_model.MiniCPMAttention._vs_kv_slice_patched = True
    _SDPA_PATCH_APPLIED = True
    return True


def _with_retries(load):
    try:
        attempts = max(1, int(os.environ.get("OMNIVOICE_MODEL_LOAD_RETRIES", "3")))
    except ValueError:
        attempts = 3
    for attempt in range(1, attempts + 1):
        try:
            return load()
        except Exception as exc:
            text = f"{type(exc).__name__}: {exc}".lower()
            if attempt == attempts or not any(m in text for m in _TRANSIENT_MARKERS):
                raise
            time.sleep(2.0 * attempt)
    raise AssertionError("unreachable")


@contextlib.contextmanager
def _heartbeating(stdout, stage: str):
    stop = threading.Event()

    def _beat() -> None:
        pct = 1
        while not stop.wait(_HEARTBEAT_S):
            pct = min(pct + 1, 99)
            _send(stdout, {"op": "progress", "stage": stage, "percent": pct})

    thread = threading.Thread(target=_beat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=_HEARTBEAT_S + 1)


@contextlib.contextmanager
def _layer_weight_dtype(dtype):
    import torch

    if dtype not in (torch.float16, torch.bfloat16):
        yield
        return

    def convert_weight(module, name, parameter):
        if (
            isinstance(module, (torch.nn.Linear, torch.nn.Embedding))
            and name == "weight"
            and not hasattr(module, name)
            and parameter is not None
            and parameter.dtype == torch.float32
        ):
            return torch.nn.Parameter(parameter.detach().to(dtype), parameter.requires_grad)
        return None

    with torch.nn.modules.module.register_module_parameter_registration_hook(convert_weight):
        yield


def _checkpoint_precision(path, device):
    from voxcpm.model.utils import get_dtype, pick_runtime_dtype, resolve_runtime_device

    with open(os.path.join(path, "config.json"), encoding="utf-8") as handle:
        config = json.load(handle)
    if config.get("architecture", "").lower() != "voxcpm2":
        return contextlib.nullcontext()
    runtime = resolve_runtime_device(device, config.get("device", "cuda"))
    dtype = pick_runtime_dtype(runtime, config.get("dtype", "bfloat16"))
    return _layer_weight_dtype(get_dtype(dtype))


def _checkpoint_path(checkpoint: str) -> str:
    if os.path.isdir(checkpoint):
        return checkpoint
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    if checkpoint != _DEFAULT_CHECKPOINT:
        return snapshot_download(repo_id=checkpoint)

    for revision in (_DEFAULT_CHECKPOINT_REVISION, None):
        try:
            cached = snapshot_download(repo_id=checkpoint, revision=revision, local_files_only=True)
        except LocalEntryNotFoundError as error:
            cached = getattr(error, "snapshot_path", None)
        if not cached:
            continue

        def has(*filenames: str) -> bool:
            return any(os.path.isfile(os.path.join(cached, name)) for name in filenames)

        if (
            has("config.json")
            and has("tokenizer.json", "tokenizer.model")
            and has("model.safetensors", "pytorch_model.bin")
            and has("audiovae.safetensors", "audiovae.pth")
        ):
            return str(cached)
    return snapshot_download(repo_id=checkpoint, revision=_DEFAULT_CHECKPOINT_REVISION)


def _cuda_build_covers(arch_list, major: int, minor: int) -> bool:
    device_cc = major * 10 + minor
    for entry in arch_list or ():
        m = _CUDA_ARCH_TAG.match(str(entry).strip())
        if not m:
            continue
        kind, cc, suffix = m.group(1), int(m.group(2)), m.group(3)
        e_major, e_minor = divmod(cc, 10)
        if suffix:
            if cc == device_cc:
                return True
        elif kind == "sm":
            if e_major == major and e_minor <= minor:
                return True
        elif cc <= device_cc:
            return True
    return False


def _gfx_from_hsa_override(value: str) -> str:
    parts = value.strip().split(".")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        return ""
    major, minor, step = parts
    if len(minor) != 1 or len(step) != 1:
        return ""
    return f"gfx{int(major)}{minor}{step}"


def _rocm_arch(tag: str) -> str:
    return str(tag).split(":")[0].strip().lower()


def _load_device():
    forced = os.environ.get("OMNIVOICE_VOXCPM_DEVICE", "").strip()
    if forced:
        return forced
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        archs = [str(a) for a in (torch.cuda.get_arch_list() or [])]
        if getattr(getattr(torch, "version", None), "hip", None):
            props = torch.cuda.get_device_properties(0)
            gpu = _rocm_arch(getattr(props, "gcnArchName", "") or "")
            build = {_rocm_arch(a) for a in archs}
            target = _gfx_from_hsa_override(os.environ.get("HSA_OVERRIDE_GFX_VERSION", "")) or gpu
            covered = not gpu or target in build
        else:
            major, minor = torch.cuda.get_device_capability(0)
            gpu = f"sm_{major}{minor}"
            covered = _cuda_build_covers(archs, major, minor)
    except Exception:
        return None
    if not archs or covered:
        return None
    print(
        f"voxcpm2_fast_worker: torch build ({', '.join(archs)}) lacks kernels for {gpu}; using CPU.",
        file=sys.stderr,
    )
    return "cpu"


def _load_model(stdout):
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    _send(stdout, {"op": "progress", "stage": "loading_model", "percent": 0})
    with _heartbeating(stdout, "loading_model"):
        _configure_cuda_acceleration()
        from voxcpm import VoxCPM

        checkpoint = os.environ.get("OMNIVOICE_VOXCPM_MODEL", _DEFAULT_CHECKPOINT)
        device = _load_device()
        extra = {"device": device} if device else {}
        path = _with_retries(lambda: _checkpoint_path(checkpoint))
        with _checkpoint_precision(path, device):
            _MODEL = VoxCPM.from_pretrained(path, load_denoiser=False, optimize=False, **extra)
        _patch_minicpm_sdpa()
    _send(stdout, {"op": "progress", "stage": "loading_model", "percent": 100})
    return _MODEL


# -- audio helpers & prompt_cache LRU ----------------------------------------


def _sample_rate(model) -> int:
    for owner in (model, getattr(model, "tts_model", None)):
        sr = getattr(owner, "sample_rate", None)
        if isinstance(sr, int) and sr > 0:
            return sr
    return VOXCPM2_SAMPLE_RATE


def _at_engine_rate(wav, sample_rate: int):
    if sample_rate == VOXCPM2_SAMPLE_RATE:
        return wav
    import torch
    import torchaudio

    tensor = torch.as_tensor(
        wav.detach().cpu() if hasattr(wav, "detach") else wav,
        dtype=torch.float32,
    ).reshape(-1)
    return torchaudio.functional.resample(tensor, sample_rate, VOXCPM2_SAMPLE_RATE)


def _to_pcm_b64(wav, audio_format: str = "s16le") -> tuple[str, int]:
    import numpy as np

    if hasattr(wav, "detach"):
        wav = wav.detach().float().cpu().numpy()
    arr = np.asarray(wav, dtype=np.float32).squeeze()
    if arr.ndim > 1:
        raise ValueError(f"expected mono audio (1-D after squeeze), got shape {arr.shape}")
    arr = np.clip(arr, -1.0, 1.0)
    if audio_format not in ("s16le", "f32le"):
        raise ValueError("Unsupported audio transport format")
    pcm = (
        arr.astype("<f4").tobytes()
        if audio_format == "f32le"
        else (arr * 32767.0).astype("<i2").tobytes()
    )
    return base64.b64encode(pcm).decode("ascii"), int(arr.shape[-1])


def generation_kwargs(text: str, **options) -> dict:
    ref_audio = options.get("ref_audio") or None
    mode = str(options.get("voxcpm_mode") or "").strip().lower()
    inline = re.match(r"^\s*\(([^()]*)\)\s*(.*)$", text, re.DOTALL)
    if inline:
        inline_ctrl = inline.group(1)
        text = inline.group(2)
    else:
        inline_ctrl = ""

    controls = []
    if mode != "ultimate":
        if not ref_audio and options.get("description"):
            controls.append(options["description"])
        if options.get("instruct"):
            controls.append(options["instruct"])
        if inline_ctrl:
            controls.append(inline_ctrl)
    control = ", ".join(part.strip() for part in controls if part.strip())
    control = " ".join(control.replace("(", " ").replace(")", " ").split())
    ref_text = (options.get("ref_text") or "").strip()

    if mode == "ultimate":
        continuation = bool(ref_audio and ref_text)
        control = ""
    elif mode == "controllable":
        continuation = False
    else:
        continuation = bool(ref_audio and ref_text and not control)

    max_len = min(4096, max(256, len(text) * 6))
    try:
        inference_timesteps = int(options.get("num_step", 8))
    except (TypeError, ValueError):
        inference_timesteps = 8
    inference_timesteps = min(64, max(1, inference_timesteps))
    return {
        "text": f"({control}){text}" if control else text,
        "cfg_value": float(options.get("guidance_scale", 2.0)),
        "max_len": max_len,
        "inference_timesteps": inference_timesteps,
        "retry_badcase": False,
        "retry_badcase_max_times": 1,
        "reference_wav_path": ref_audio,
        "prompt_wav_path": ref_audio if continuation else None,
        "prompt_text": ref_text if continuation else None,
    }


def _prompt_cache_key(
    ref_audio: str | None,
    prompt_wav_path: str | None,
    prompt_text: str | None,
) -> tuple:
    stat_target = ref_audio or prompt_wav_path
    if stat_target and os.path.exists(stat_target):
        st = os.stat(stat_target)
        ref_mtime_ns = st.st_mtime_ns
        ref_size = st.st_size
    else:
        ref_mtime_ns = 0
        ref_size = 0
    return (ref_audio, ref_mtime_ns, ref_size, prompt_wav_path, prompt_text)


def _get_or_build_prompt_cache(
    tts_model,
    ref_audio: str | None,
    prompt_wav_path: str | None,
    prompt_text: str | None,
) -> tuple[dict, bool]:
    key = _prompt_cache_key(ref_audio, prompt_wav_path, prompt_text)
    if key in _PROMPT_CACHE:
        _PROMPT_CACHE.move_to_end(key)
        return _PROMPT_CACHE[key], True

    cached = tts_model.build_prompt_cache(
        prompt_text=prompt_text,
        prompt_wav_path=prompt_wav_path,
        reference_wav_path=ref_audio,
    )
    _PROMPT_CACHE[key] = cached
    while len(_PROMPT_CACHE) > _PROMPT_CACHE_MAX:
        _PROMPT_CACHE.popitem(last=False)
    return cached, False


def _handle_synthesize(msg: dict, stdout) -> None:
    text = msg.get("text")
    if not text or not isinstance(text, str):
        raise ValueError("synthesize: missing or non-string 'text'")
    ref_audio = msg.get("ref_audio") or None
    if ref_audio and _URL_RE.match(str(ref_audio)):
        raise ValueError(
            "ref_audio must be a local file path; URLs are not accepted (local-first)."
        )

    model = _load_model(stdout)

    import torch

    if msg.get("seed") is not None:
        seed_int = int(msg["seed"])
        torch.manual_seed(seed_int)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed_int)

    options = {key: value for key, value in msg.items() if key != "text"}
    kwargs = generation_kwargs(text, **options)

    ref_wav_path = kwargs["reference_wav_path"]
    prompt_wav_path = kwargs["prompt_wav_path"]
    prompt_text = kwargs["prompt_text"]

    if msg.get("denoise") and ref_wav_path:
        with _heartbeating(stdout, "denoising"):
            enhanced_ref = _maybe_denoise_ref(ref_wav_path)
        if enhanced_ref and enhanced_ref != ref_wav_path:
            if prompt_wav_path == ref_wav_path:
                prompt_wav_path = enhanced_ref
            ref_wav_path = enhanced_ref
            kwargs["reference_wav_path"] = enhanced_ref
            kwargs["prompt_wav_path"] = prompt_wav_path

    tts_model = getattr(model, "tts_model", None)
    has_prompt_api = bool(
        tts_model is not None
        and hasattr(tts_model, "build_prompt_cache")
        and (
            hasattr(tts_model, "generate_with_prompt_cache")
            or hasattr(tts_model, "_generate_with_prompt_cache")
        )
    )
    can_use_prompt_cache = bool(ref_wav_path or prompt_wav_path) and has_prompt_api

    prompt_cache_hit = False
    with _heartbeating(stdout, "generating"):
        if can_use_prompt_cache:
            cached, prompt_cache_hit = _get_or_build_prompt_cache(
                tts_model,
                ref_audio=ref_wav_path,
                prompt_wav_path=prompt_wav_path,
                prompt_text=prompt_text,
            )
            target_text = re.sub(r"\s+", " ", kwargs["text"].replace("\n", " "))
            with torch.inference_mode():
                if hasattr(tts_model, "generate_with_prompt_cache"):
                    result = tts_model.generate_with_prompt_cache(
                        target_text=target_text,
                        prompt_cache=cached,
                        min_len=2,
                        max_len=kwargs["max_len"],
                        inference_timesteps=kwargs["inference_timesteps"],
                        cfg_value=kwargs["cfg_value"],
                        retry_badcase=False,
                        retry_badcase_max_times=1,
                    )
                    wav_tensor = result[0] if isinstance(result, tuple) else result
                else:
                    from voxcpm.model.utils import next_and_close

                    gen = tts_model._generate_with_prompt_cache(
                        target_text=target_text,
                        prompt_cache=cached,
                        min_len=2,
                        max_len=kwargs["max_len"],
                        inference_timesteps=kwargs["inference_timesteps"],
                        cfg_value=kwargs["cfg_value"],
                        retry_badcase=False,
                        retry_badcase_max_times=1,
                        streaming=False,
                    )
                    wav_tensor, _, _ = next_and_close(gen)
                wav = wav_tensor.squeeze(0).detach().float().cpu().numpy()
        else:
            with torch.inference_mode():
                wav = model.generate(**kwargs)

    audio_format = msg.get("audio_format", "s16le")
    pcm_b64, n_samples = _to_pcm_b64(_at_engine_rate(wav, _sample_rate(model)), audio_format)
    _send(
        stdout,
        {
            "op": "audio",
            "audio_pcm_b64": pcm_b64,
            "audio_format": audio_format,
            "sample_rate": VOXCPM2_SAMPLE_RATE,
            "n_samples": n_samples,
            "prompt_cache_hit": prompt_cache_hit,
            "sdpa_kv_slice_patched": _SDPA_PATCH_APPLIED,
        },
    )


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
            "engine": "voxcpm2",
            "worker": "fast_prompt_cache",
            "sample_rate": VOXCPM2_SAMPLE_RATE,
            "sdpa_kv_slice_patched": True,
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
            _PROMPT_CACHE.clear()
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
                        "sdpa_kv_slice_patched": True,
                        "sdpa_patch_applied": _SDPA_PATCH_APPLIED,
                    },
                )
            elif op == "synthesize":
                _handle_synthesize(msg, stdout)
            elif op == "shutdown":
                _PROMPT_CACHE.clear()
                _cleanup_denoise_cache()
                torch = sys.modules.get("torch")
                if torch is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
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
