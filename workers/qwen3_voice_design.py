"""One-shot CLI worker for Qwen3-TTS 1.7B VoiceDesign.

Runs in its own short-lived Python process so OS exit guarantees 100% VRAM
reclamation and zero CUDA Graph allocator interference with qwen3_tts_worker.py.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import wave


def _resolve_model_path(explicit: str | None) -> str:
    if explicit and os.path.isdir(explicit):
        return explicit
    repo_id = explicit or os.environ.get(
        "QWEN3_VOICE_DESIGN_MODEL",
        "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
    )
    if os.path.isdir(repo_id):
        return repo_id

    # Prefer local HF cache snapshot if already downloaded to avoid network roundtrips.
    roots = []
    for env_key in ("HF_HUB_CACHE", "HF_HOME"):
        val = os.environ.get(env_key)
        if val:
            roots.append(val)
    home = os.environ.get("USERPROFILE") or os.environ.get("HOME") or ""
    if home:
        roots.append(os.path.join(home, ".cache", "huggingface", "hub"))

    for root in roots:
        snaps = os.path.join(
            root, "models--Qwen--Qwen3-TTS-12Hz-1.7B-VoiceDesign", "snapshots"
        )
        if not os.path.isdir(snaps):
            continue
        for name in sorted(os.listdir(snaps)):
            cand = os.path.join(snaps, name)
            if os.path.isfile(os.path.join(cand, "config.json")) and (
                os.path.isfile(os.path.join(cand, "model.safetensors"))
                or os.path.isfile(os.path.join(cand, "pytorch_model.bin"))
            ):
                return cand
    return repo_id


def _write_wav_s16le(path: str, wav_np, sr: int) -> int:
    import numpy as np

    arr = np.asarray(wav_np, dtype=np.float32).squeeze()
    if arr.ndim > 1:
        arr = arr.mean(axis=0)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 0.99:
        arr = arr * (0.98 / peak)
    arr = np.clip(arr, -1.0, 1.0)
    pcm = (arr * 32767.0).astype("<i2")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())
    return int(arr.shape[0])


def main() -> int:
    parser = argparse.ArgumentParser(description="Qwen3-TTS 1.7B VoiceDesign one-shot CLI")
    parser.add_argument("--styles-json", default=None, help="JSON list of {key,text,instruct,language,seed,out} to render in one model load")
    parser.add_argument("--text", default=None)
    parser.add_argument("--instruct", default=None)
    parser.add_argument("--language", default="Spanish")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    if args.styles_json:
        with open(args.styles_json, "r", encoding="utf-8") as fh:
            jobs = json.load(fh)
        if not isinstance(jobs, list) or not jobs:
            raise ValueError("--styles-json must contain a non-empty JSON list.")
    else:
        if not args.text or not args.instruct or not args.out:
            parser.error("Provide --styles-json OR all of --text, --instruct, and --out.")
        jobs = [
            {
                "key": "default",
                "text": args.text,
                "instruct": args.instruct,
                "language": args.language,
                "seed": args.seed,
                "out": args.out,
            }
        ]

    import torch
    from qwen_tts import Qwen3TTSModel

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        device_map = "cuda:0"
        dtype = torch.bfloat16
    else:
        device_map = "cpu"
        dtype = torch.float32

    model_path = _resolve_model_path(args.model)
    print(
        f"[qwen3_voice_design] Loading {model_path} on {device_map} ({dtype}) for {len(jobs)} item(s)",
        file=sys.stderr,
        flush=True,
    )
    model = Qwen3TTSModel.from_pretrained(
        model_path,
        dtype=dtype,
        attn_implementation="sdpa",
        device_map=device_map,
    )

    items_out = []
    for job in jobs:
        seed = job.get("seed")
        if seed is not None:
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))
        with torch.inference_mode():
            wavs, sr = model.generate_voice_design(
                text=job["text"],
                language=job.get("language") or "Spanish",
                instruct=job["instruct"],
            )
        if not wavs:
            raise RuntimeError(f"Qwen3 VoiceDesign returned empty audio for key={job.get('key')!r}.")
        n_samples = _write_wav_s16le(job["out"], wavs[0], int(sr))
        items_out.append(
            {
                "key": job.get("key", "default"),
                "sample_rate": int(sr),
                "n_samples": n_samples,
                "duration_sec": round(n_samples / float(sr), 3) if sr else 0.0,
            }
        )

    if args.styles_json:
        print(json.dumps({"ok": True, "items": items_out}), flush=True)
    else:
        first = items_out[0]
        print(
            json.dumps(
                {
                    "ok": True,
                    "sample_rate": first["sample_rate"],
                    "n_samples": first["n_samples"],
                    "duration_sec": first["duration_sec"],
                }
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
