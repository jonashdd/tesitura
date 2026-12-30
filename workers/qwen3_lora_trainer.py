"""Standalone pure-PyTorch LoRA trainer for Qwen3-TTS-12Hz-1.7B-Base.

Trains a Talker-only LoRA adapter compatible with PEFT (`adapter_model.safetensors`
+ `adapter_config.json`) without requiring `peft` as a runtime dependency.
Emits strict JSON lines on stdout while redirecting library chatter to stderr.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_TARGET_LAYER_RE = re.compile(
    r"^model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$"
)
_TARGET_MODULES_REGEX = (
    r"model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"
)
_DEFAULT_REPO = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"


def _make_emitter(stream):
    def emit(stage: str, percent: int, message: str, **extra: Any) -> None:
        payload: dict[str, Any] = {
            "stage": stage,
            "percent": int(max(0, min(100, percent))),
            "message": message,
        }
        payload.update(extra)
        line = (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
            "utf-8"
        )
        stream.write(line)
        stream.flush()

    return emit


def _find_local_snapshot(explicit_dir: str | None = None) -> str:
    if explicit_dir and os.path.isdir(explicit_dir):
        return explicit_dir
    env_dir = os.environ.get("QWEN3_TTS_MODEL", "").strip()
    if env_dir and os.path.isdir(env_dir):
        return env_dir

    roots = []
    hf_cache = os.environ.get("HF_HUB_CACHE", "").strip()
    if hf_cache:
        roots.append(hf_cache)
    home = os.environ.get("USERPROFILE") or os.environ.get("HOME") or ""
    if home:
        roots.append(os.path.join(home, ".cache", "huggingface", "hub"))

    for root in roots:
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


def _normalize_lang_code(raw: str | None) -> str:
    key = (raw or "es").strip().lower().replace("_", "-")
    if not key or key == "auto":
        return "es"
    return key.split("-", 1)[0]


def _ffmpeg_to_24k_mono(src: str, dst: str) -> None:
    creation_flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            src,
            "-vn",
            "-sn",
            "-dn",
            "-map",
            "0:a:0",
            "-ar",
            "24000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            dst,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        creationflags=creation_flags,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        if "matches no streams" in err or "does not contain any stream" in err or "Stream map" in err:
            raise ValueError(
                "El archivo de video no contiene pista de audio (verificá que tenga sonido)."
            )
        raise RuntimeError(f"FFmpeg no pudo convertir el audio a 24 kHz mono: {err}")


def _build_lora_linear_class():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _LoraLinear(nn.Module):
        def __init__(
            self,
            base: nn.Linear,
            r: int = 16,
            alpha: float = 32.0,
            dropout: float = 0.05,
        ):
            super().__init__()
            self.base = base
            for p in self.base.parameters():
                p.requires_grad = False
            self.r = int(r)
            self.scaling = float(alpha) / float(max(self.r, 1))
            self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
            dev = base.weight.device
            self.lora_A = nn.Parameter(
                torch.empty((self.r, base.in_features), dtype=torch.float32, device=dev)
            )
            self.lora_B = nn.Parameter(
                torch.zeros((base.out_features, self.r), dtype=torch.float32, device=dev)
            )
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        def forward(self, x):
            out = self.base(x)
            x_d = self.dropout(x).to(dtype=torch.float32)
            delta = F.linear(F.linear(x_d, self.lora_A), self.lora_B) * self.scaling
            return out + delta.to(dtype=out.dtype)

    return _LoraLinear


def _inject_talker_lora(talker, r: int = 16, alpha: float = 32.0, dropout: float = 0.05) -> list[str]:
    import torch.nn as nn

    LoraLinear = _build_lora_linear_class()
    targets: list[tuple[str, nn.Module, str, nn.Linear]] = []
    for name, mod in talker.named_modules():
        if not _TARGET_LAYER_RE.match(name):
            continue
        if not isinstance(mod, nn.Linear):
            continue
        parent_name, attr_name = name.rsplit(".", 1)
        parent = talker.get_submodule(parent_name)
        targets.append((name, parent, attr_name, mod))

    injected: list[str] = []
    for full_name, parent, attr_name, linear_mod in targets:
        setattr(parent, attr_name, LoraLinear(linear_mod, r=r, alpha=alpha, dropout=dropout))
        injected.append(full_name)
    return injected


def _collect_peft_state_dict(talker, injected_names: list[str]) -> dict[str, object]:
    out = {}
    for name in injected_names:
        mod = talker.get_submodule(name)
        out[f"base_model.model.{name}.lora_A.weight"] = mod.lora_A.detach().float().cpu().contiguous()
        out[f"base_model.model.{name}.lora_B.weight"] = mod.lora_B.detach().float().cpu().contiguous()
    return out


def _save_adapter_atomic(
    out_dir: Path,
    state_dict: dict[str, object],
    r: int,
    alpha: int,
    meta: dict[str, Any],
) -> None:
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    parent = out_dir.parent
    parent.mkdir(parents=True, exist_ok=True)

    cfg = {
        "base_model_name_or_path": None,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "lora_alpha": int(alpha),
        "lora_bias": False,
        "lora_dropout": 0.05,
        "peft_type": "LORA",
        "r": int(r),
        "target_modules": _TARGET_MODULES_REGEX,
        "task_type": None,
        "use_dora": False,
        "use_rslora": False,
        "tesitura_meta": meta,
    }

    with tempfile.TemporaryDirectory(prefix=".lora_stage_", dir=str(parent)) as stage:
        stage_dir = Path(stage)
        tmp_sf = stage_dir / "adapter_model.safetensors"
        tmp_cfg = stage_dir / "adapter_config.json"
        save_file(state_dict, str(tmp_sf))
        tmp_cfg.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

        os.replace(tmp_sf, out_dir / "adapter_model.safetensors")
        os.replace(tmp_cfg, out_dir / "adapter_config.json")


def _make_dataset_class():
    import librosa
    import numpy as np
    import torch
    from qwen_tts.core.models.modeling_qwen3_tts import mel_spectrogram
    from torch.utils.data import Dataset

    class _TTSDataset(Dataset):
        def __init__(self, data_list, processor, config):
            self.data_list = data_list
            self.processor = processor
            self.config = config

        def __len__(self):
            return len(self.data_list)

        def _build_assistant_text(self, text: str) -> str:
            return f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"

        def _tokenize_texts(self, text: str):
            inp = self.processor(text=[text], return_tensors="pt", padding=True)
            input_id = inp["input_ids"]
            return input_id.unsqueeze(0) if input_id.dim() == 1 else input_id

        @torch.inference_mode()
        def _extract_mels(self, audio: np.ndarray, sr: int):
            if sr != 24000:
                raise AssertionError(f"Only support 24kHz audio, got {sr}Hz")
            return mel_spectrogram(
                torch.from_numpy(audio).unsqueeze(0),
                n_fft=1024,
                num_mels=128,
                sampling_rate=24000,
                hop_size=256,
                win_size=1024,
                fmin=0,
                fmax=12000,
            ).transpose(1, 2)

        def __getitem__(self, idx):
            item = self.data_list[idx]
            text = self._build_assistant_text(item["text"])
            text_ids = self._tokenize_texts(text)
            audio_codes = torch.tensor(item["audio_codes"], dtype=torch.long)
            wav, sr = librosa.load(item["ref_audio"], sr=None, mono=True)
            if wav.ndim > 1:
                wav = np.mean(wav, axis=-1)
            ref_mel = self._extract_mels(wav.astype(np.float32), int(sr))
            return {
                "text_ids": text_ids[:, :-5],
                "audio_codes": audio_codes,
                "ref_mel": ref_mel,
            }

        def collate_fn(self, batch):
            item_length = [b["text_ids"].shape[1] + b["audio_codes"].shape[0] for b in batch]
            max_length = max(item_length) + 8
            b, t = len(batch), max_length

            input_ids = torch.zeros((b, t, 2), dtype=torch.long)
            codec_ids = torch.zeros((b, t, 16), dtype=torch.long)
            text_embedding_mask = torch.zeros((b, t), dtype=torch.bool)
            codec_embedding_mask = torch.zeros((b, t), dtype=torch.bool)
            codec_mask = torch.zeros((b, t), dtype=torch.bool)
            attention_mask = torch.zeros((b, t), dtype=torch.long)
            codec_0_labels = torch.full((b, t), -100, dtype=torch.long)

            tc = self.config.talker_config
            for i, data in enumerate(batch):
                text_ids = data["text_ids"]
                audio_codecs = data["audio_codes"]
                audio_codec_0 = audio_codecs[:, 0]
                text_ids_len = text_ids.shape[1]
                codec_ids_len = audio_codec_0.shape[0]

                input_ids[i, :3, 0] = text_ids[0, :3]
                input_ids[i, 3:7, 0] = self.config.tts_pad_token_id
                input_ids[i, 7, 0] = self.config.tts_bos_token_id
                input_ids[i, 8 : 8 + text_ids_len - 3, 0] = text_ids[0, 3:]
                input_ids[i, 8 + text_ids_len - 3, 0] = self.config.tts_eos_token_id
                input_ids[i, 8 + text_ids_len - 2 : 8 + text_ids_len + codec_ids_len, 0] = (
                    self.config.tts_pad_token_id
                )
                text_embedding_mask[i, : 8 + text_ids_len + codec_ids_len] = True

                input_ids[i, 3:8, 1] = torch.tensor(
                    [
                        tc.codec_nothink_id,
                        tc.codec_think_bos_id,
                        tc.codec_think_eos_id,
                        0,
                        tc.codec_pad_id,
                    ]
                )
                input_ids[i, 8 : 8 + text_ids_len - 3, 1] = tc.codec_pad_id
                input_ids[i, 8 + text_ids_len - 3, 1] = tc.codec_pad_id
                input_ids[i, 8 + text_ids_len - 2, 1] = tc.codec_bos_id
                input_ids[i, 8 + text_ids_len - 1 : 8 + text_ids_len - 1 + codec_ids_len, 1] = (
                    audio_codec_0
                )
                input_ids[i, 8 + text_ids_len - 1 + codec_ids_len, 1] = tc.codec_eos_token_id

                codec_0_labels[
                    i, 8 + text_ids_len - 1 : 8 + text_ids_len - 1 + codec_ids_len
                ] = audio_codec_0
                codec_0_labels[i, 8 + text_ids_len - 1 + codec_ids_len] = tc.codec_eos_token_id

                codec_ids[i, 8 + text_ids_len - 1 : 8 + text_ids_len - 1 + codec_ids_len, :] = (
                    audio_codecs
                )
                codec_embedding_mask[i, 3 : 8 + text_ids_len + codec_ids_len] = True
                codec_embedding_mask[i, 6] = False
                codec_mask[i, 8 + text_ids_len - 1 : 8 + text_ids_len - 1 + codec_ids_len] = True
                attention_mask[i, : 8 + text_ids_len + codec_ids_len] = True

            ref_mels = torch.cat([d["ref_mel"] for d in batch], dim=0)
            return {
                "input_ids": input_ids,
                "ref_mels": ref_mels,
                "attention_mask": attention_mask,
                "text_embedding_mask": text_embedding_mask.unsqueeze(-1),
                "codec_embedding_mask": codec_embedding_mask.unsqueeze(-1),
                "codec_0_labels": codec_0_labels,
                "codec_ids": codec_ids,
                "codec_mask": codec_mask,
            }

    return _TTSDataset


def _segment_and_transcribe(
    wav_24k: Path,
    clips_dir: Path,
    lang_code: str,
    whisper_dir: str | None,
    max_clips: int,
    emit,
) -> list[dict[str, Any]]:
    import numpy as np
    import soundfile as sf
    from faster_whisper import WhisperModel

    model_id = whisper_dir if (whisper_dir and os.path.isdir(whisper_dir)) else "small"
    emit("transcribing", 12, "Segmentando y transcribiendo audio con Whisper (CPU)...")
    asr = WhisperModel(model_id, device="cpu", compute_type="int8")

    audio, sr = sf.read(str(wav_24k), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    total_dur = max(float(len(audio)) / float(max(sr, 1)), 0.01)

    segs, _ = asr.transcribe(
        str(wav_24k),
        language=lang_code,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=300),
        beam_size=5,
    )

    records: list[dict[str, Any]] = []
    b_txt: list[str] = []
    b_s: float | None = None
    b_e: float | None = None
    idx = 0

    def flush() -> None:
        nonlocal idx, b_txt, b_s, b_e
        if b_s is None or b_e is None or len(records) >= max_clips:
            b_txt, b_s, b_e = [], None, None
            return
        dur = b_e - b_s
        txt = " ".join(x.strip() for x in b_txt if x.strip()).strip()
        if 2.5 <= dur <= 12.5 and len(txt) >= 12:
            s0 = max(0, int(round((b_s - 0.08) * sr)))
            s1 = min(len(audio), int(round((b_e + 0.12) * sr)))
            sw = audio[s0:s1]
            sw = sw - float(np.mean(sw))
            pk = float(np.max(np.abs(sw)) + 1e-9)
            if pk > 0.98:
                sw = sw * (0.98 / pk)
            out_path = clips_dir / f"clip_{idx:04d}.wav"
            sf.write(str(out_path), sw.astype(np.float32), sr, subtype="PCM_16")
            records.append(
                {
                    "audio": str(out_path),
                    "text": txt,
                    "dur": round(float(len(sw)) / float(sr), 2),
                }
            )
            idx += 1
        b_txt, b_s, b_e = [], None, None

    for seg in segs:
        t = seg.text.strip()
        if not t:
            continue
        pct = 12 + int(min(22, (float(seg.end) / total_dur) * 22.0))
        if idx % 4 == 0:
            emit(
                "transcribing",
                pct,
                f"Transcribiendo ({int(min(100, (seg.end / total_dur) * 100))}%) · {len(records)} clips...",
                clips_count=len(records),
            )
        if b_s is None:
            b_s, b_e, b_txt = float(seg.start), float(seg.end), [t]
        elif (float(seg.start) - float(b_e)) <= 0.7 and (float(seg.end) - float(b_s)) <= 11.5:
            b_e = float(seg.end)
            b_txt.append(t)
        else:
            flush()
            if len(records) >= max_clips:
                break
            b_s, b_e, b_txt = float(seg.start), float(seg.end), [t]
    flush()

    del asr
    return records


def main() -> int:
    # Redirect fd 1 -> stderr BEFORE heavy imports so library warnings never corrupt JSONL stdout.
    json_fd = os.dup(1)
    os.dup2(2, 1)
    json_stream = os.fdopen(json_fd, "wb")
    emit = _make_emitter(json_stream)

    parser = argparse.ArgumentParser(description="Tesitura pure-PyTorch Qwen3-TTS LoRA trainer")
    parser.add_argument("--audio", required=True, help="Full clean single-speaker audio")
    parser.add_argument("--ref-audio", required=True, help="Canonical reference WAV")
    parser.add_argument("--out-dir", required=True, help="Output adapter directory")
    parser.add_argument("--language", default="es", help="Language code (e.g. es, es-MX, en)")
    parser.add_argument("--model-dir", default=None, help="Local Qwen3-TTS Base snapshot dir")
    parser.add_argument("--whisper-dir", default=None, help="Local faster-whisper snapshot dir")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--max-clips", type=int, default=100)
    args = parser.parse_args()

    t0 = time.time()
    try:
        if not os.path.isfile(args.audio):
            raise FileNotFoundError(f"Audio de entrenamiento no encontrado: {args.audio}")
        if not os.path.isfile(args.ref_audio):
            raise FileNotFoundError(f"Audio de referencia no encontrado: {args.ref_audio}")

        import soundfile as sf
        import torch
        from qwen_tts import Qwen3TTSTokenizer
        from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel
        from torch.optim import AdamW
        from torch.utils.data import DataLoader
        from transformers import AutoConfig

        if not torch.cuda.is_available():
            raise RuntimeError("El entrenamiento LoRA requiere GPU NVIDIA CUDA.")

        snapshot_dir = _find_local_snapshot(args.model_dir)
        if snapshot_dir == _DEFAULT_REPO:
            raise RuntimeError(
                "No se encontró el snapshot local de Qwen3-TTS 1.7B Base. Ejecutá una generación o scripts\\setup.ps1 primero."
            )
        tok_dir = os.path.join(snapshot_dir, "speech_tokenizer")
        if not os.path.isdir(tok_dir):
            raise RuntimeError(f"Falta speech_tokenizer en {snapshot_dir}")

        lang_code = _normalize_lang_code(args.language)
        out_dir = Path(args.out_dir).resolve()

        with tempfile.TemporaryDirectory(prefix="tesitura_lora_") as tmp_root:
            tmp_path = Path(tmp_root)
            wav_24k = tmp_path / "source_24k.wav"
            ref_24k = tmp_path / "ref_24k.wav"
            clips_dir = tmp_path / "clips"
            clips_dir.mkdir(parents=True, exist_ok=True)

            emit("preparing", 5, "Convirtiendo audio a 24 kHz mono...")
            _ffmpeg_to_24k_mono(args.audio, str(wav_24k))
            _ffmpeg_to_24k_mono(args.ref_audio, str(ref_24k))

            info = sf.info(str(wav_24k))
            if info.duration < 45.0:
                raise ValueError(
                    f"El audio dura {info.duration:.1f}s. Para entrenar un LoRA útil se necesitan al menos 45s (ideal 5+ min limpios)."
                )

            records = _segment_and_transcribe(
                wav_24k=wav_24k,
                clips_dir=clips_dir,
                lang_code=lang_code,
                whisper_dir=args.whisper_dir,
                max_clips=max(6, int(args.max_clips)),
                emit=emit,
            )
            if len(records) < 6:
                raise ValueError(
                    f"Solo se obtuvieron {len(records)} clips válidos de voz (mínimo 6). Probá con un audio más largo o sin música/ruido."
                )

            total_audio_s = round(sum(r["dur"] for r in records), 2)
            emit(
                "encoding",
                36,
                f"Codificando {len(records)} clips ({total_audio_s / 60:.1f} min)...",
                clips_count=len(records),
                audio_seconds=total_audio_s,
            )

            tok = Qwen3TTSTokenizer.from_pretrained(tok_dir, device_map="cuda:0")
            rows: list[dict[str, Any]] = []
            chunk_size = 16
            for start in range(0, len(records), chunk_size):
                chunk = records[start : start + chunk_size]
                enc = tok.encode([r["audio"] for r in chunk])
                for r, codes in zip(chunk, enc.audio_codes):
                    rows.append(
                        {
                            "audio": r["audio"],
                            "text": r["text"],
                            "ref_audio": str(ref_24k),
                            "language": lang_code,
                            "audio_codes": codes.cpu().tolist(),
                        }
                    )
                done = min(len(records), start + chunk_size)
                pct = 36 + int((done / max(len(records), 1)) * 13.0)
                emit(
                    "encoding",
                    pct,
                    f"Codificando clips ({done}/{len(records)})...",
                    clips_count=len(records),
                    audio_seconds=total_audio_s,
                )
            del tok
            torch.cuda.empty_cache()

            emit(
                "training",
                50,
                "Cargando Qwen3-TTS Base en GPU para entrenar LoRA...",
                clips_count=len(rows),
                audio_seconds=total_audio_s,
            )
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

            tts = Qwen3TTSModel.from_pretrained(
                snapshot_dir,
                device_map="cuda:0",
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            config = AutoConfig.from_pretrained(snapshot_dir)
            model = tts.model
            for p in model.parameters():
                p.requires_grad = False
            if hasattr(model.talker.model, "gradient_checkpointing_enable"):
                model.talker.model.gradient_checkpointing_enable()

            injected_names = _inject_talker_lora(
                model.talker, r=args.rank, alpha=float(args.alpha), dropout=0.05
            )
            if not injected_names:
                raise RuntimeError("No se encontraron capas objetivo en model.talker para LoRA.")

            opt_params = [p for p in model.parameters() if p.requires_grad]
            optimizer = AdamW(opt_params, lr=float(args.lr), weight_decay=0.01)

            TTSDataset = _make_dataset_class()
            ds = TTSDataset(rows, tts.processor, config)
            loader = DataLoader(ds, batch_size=1, shuffle=True, collate_fn=ds.collate_fn)

            with torch.inference_mode():
                cached_spk = model.speaker_encoder(
                    ds[0]["ref_mel"].to("cuda:0", dtype=torch.bfloat16)
                ).detach()

            if len(rows) <= 40:
                epochs = 6
            elif len(rows) <= 85:
                epochs = 5
            else:
                epochs = 4

            grad_accum = 4
            model.talker.train()
            optimizer.zero_grad()

            final_main_loss = 0.0
            final_sub_loss = 0.0

            for ep in range(epochs):
                el = 0.0
                es = 0.0
                ns = 0
                for step, batch in enumerate(loader):
                    input_ids = batch["input_ids"].to("cuda:0")
                    codec_ids = batch["codec_ids"].to("cuda:0")
                    text_m = batch["text_embedding_mask"].to("cuda:0")
                    codec_m = batch["codec_embedding_mask"].to("cuda:0")
                    attn_m = batch["attention_mask"].to("cuda:0")
                    labels = batch["codec_0_labels"].to("cuda:0")
                    cm = batch["codec_mask"].to("cuda:0")

                    emb_t = model.talker.model.text_embedding(input_ids[:, :, 0]) * text_m
                    emb_c = model.talker.model.codec_embedding(input_ids[:, :, 1]) * codec_m
                    emb_c = emb_c.clone()
                    emb_c[:, 6, :] = cached_spk
                    in_emb = emb_t + emb_c
                    sub_embs = model.talker.code_predictor.get_input_embeddings()
                    for i in range(1, 16):
                        in_emb = in_emb + sub_embs[i - 1](codec_ids[:, :, i]) * cm.unsqueeze(-1)
                    # Required for gradient checkpointing without PEFT's enable_input_require_grads()
                    in_emb = in_emb.detach().requires_grad_(True)

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = model.talker(
                            inputs_embeds=in_emb[:, :-1, :],
                            attention_mask=attn_m[:, :-1],
                            labels=labels[:, 1:],
                            output_hidden_states=True,
                            use_cache=False,
                        )
                        hs = out.hidden_states[0][-1][cm[:, :-1]]
                        _, sl = model.talker.forward_sub_talker_finetune(codec_ids[cm], hs)
                        loss = (out.loss + 0.3 * sl) / float(grad_accum)
                    loss.backward()
                    el += float(out.loss.item())
                    es += float(sl.item())
                    ns += 1
                    if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
                        torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
                        optimizer.step()
                        optimizer.zero_grad()

                final_main_loss = el / max(ns, 1)
                final_sub_loss = es / max(ns, 1)
                pct = 50 + int(((ep + 1) / epochs) * 44.0)
                emit(
                    "training",
                    pct,
                    f"Época {ep + 1}/{epochs} completada (loss {final_main_loss:.3f})",
                    clips_count=len(rows),
                    audio_seconds=total_audio_s,
                    current_epoch=ep + 1,
                    total_epochs=epochs,
                    main_loss=round(final_main_loss, 4),
                    sub_loss=round(final_sub_loss, 4),
                )

            emit("saving", 96, "Guardando adaptador LoRA...")
            peft_sd = _collect_peft_state_dict(model.talker, injected_names)
            meta = {
                "clips_count": len(rows),
                "audio_seconds": total_audio_s,
                "epochs": epochs,
                "final_main_loss": round(final_main_loss, 4),
                "final_sub_loss": round(final_sub_loss, 4),
                "elapsed_seconds": round(time.time() - t0, 1),
            }
            _save_adapter_atomic(out_dir, peft_sd, r=args.rank, alpha=args.alpha, meta=meta)

            del tts, model, optimizer
            torch.cuda.empty_cache()

            emit(
                "done",
                100,
                f"LoRA entrenado ({len(rows)} clips · {total_audio_s / 60:.1f} min · {epochs} épocas)",
                adapter_dir=str(out_dir),
                clips_count=len(rows),
                audio_seconds=total_audio_s,
                epochs=epochs,
                final_main_loss=round(final_main_loss, 4),
                final_sub_loss=round(final_sub_loss, 4),
            )
        return 0
    except Exception as exc:
        emit("error", 0, f"{type(exc).__name__}: {exc}", error=f"{type(exc).__name__}: {exc}")
        print(f"[qwen3_lora_trainer] ERROR: {exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        try:
            json_stream.flush()
            json_stream.close()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
