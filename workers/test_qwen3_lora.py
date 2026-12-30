import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

WORKERS_DIR = str(Path(__file__).resolve().parent)
if WORKERS_DIR not in sys.path:
    sys.path.insert(0, WORKERS_DIR)

import torch
import torch.nn as nn
from safetensors.torch import save_file

import qwen3_lora_trainer as trainer
import qwen3_tts_worker as worker


class _FakeLayer(nn.Module):
    def __init__(self, in_f=16, out_f=16):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(in_f, out_f, bias=False)
        self.self_attn.k_proj = nn.Linear(in_f, out_f, bias=False)
        self.self_attn.v_proj = nn.Linear(in_f, out_f, bias=False)
        self.self_attn.o_proj = nn.Linear(out_f, in_f, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(in_f, out_f, bias=False)
        self.mlp.up_proj = nn.Linear(in_f, out_f, bias=False)
        self.mlp.down_proj = nn.Linear(out_f, in_f, bias=False)


class _FakeTalker(nn.Module):
    def __init__(self, in_f=16, out_f=16):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_FakeLayer(in_f, out_f)])


class Qwen3LoraTest(unittest.TestCase):
    def tearDown(self):
        worker._BASE_SNAPSHOT_DIR = None
        worker._ACTIVE_LORA_KEY = None
        worker._ACTIVE_LORA_MODIFIED.clear()
        worker._ACTIVE_LORA_FALLBACK_DELTAS.clear()

    def test_strip_lora_prefix(self):
        self.assertEqual(
            worker._strip_lora_prefix(
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
            ),
            ("model.layers.0.self_attn.q_proj", "A"),
        )
        self.assertEqual(
            worker._strip_lora_prefix(
                "talker.model.layers.3.mlp.down_proj.lora_B.default.weight"
            ),
            ("model.layers.3.mlp.down_proj", "B"),
        )
        self.assertEqual(
            worker._strip_lora_prefix("model.layers.1.self_attn.v_proj.lora_A.weight"),
            ("model.layers.1.self_attn.v_proj", "A"),
        )
        self.assertIsNone(worker._strip_lora_prefix("model.layers.0.self_attn.q_proj.weight"))

    def _make_adapter(self, directory: Path, q_base_shape, r=4, alpha=16, seed=0):
        torch.manual_seed(seed)
        out_f, in_f = q_base_shape
        A = torch.randn(r, in_f, dtype=torch.float32) * 0.1
        B = torch.randn(out_f, r, dtype=torch.float32) * 0.1
        directory.mkdir(parents=True, exist_ok=True)
        save_file(
            {
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": A,
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": B,
            },
            str(directory / "adapter_model.safetensors"),
        )
        (directory / "adapter_config.json").write_text(
            json.dumps({"peft_type": "LORA", "r": r, "lora_alpha": alpha}),
            encoding="utf-8",
        )
        return A, B, float(alpha) / float(r)

    def test_merge_switch_and_bit_exact_restore_via_base_safetensors(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            talker = _FakeTalker(16, 12)
            base_w = talker.model.layers[0].self_attn.q_proj.weight.detach().clone().to(torch.bfloat16)
            talker.model.layers[0].self_attn.q_proj.weight.data = base_w.clone()

            base_snap = root / "base_snap"
            base_snap.mkdir()
            save_file(
                {"talker.model.layers.0.self_attn.q_proj.weight": base_w.cpu()},
                str(base_snap / "model.safetensors"),
            )
            worker._BASE_SNAPSHOT_DIR = str(base_snap)

            model = SimpleNamespace(model=SimpleNamespace(talker=talker))
            ad_a = root / "ad_a"
            ad_b = root / "ad_b"
            A1, B1, s1 = self._make_adapter(ad_a, base_w.shape, r=4, alpha=16, seed=1)
            A2, B2, s2 = self._make_adapter(ad_b, base_w.shape, r=4, alpha=8, seed=2)

            worker._ensure_lora_adapter(model, str(ad_a))
            expected_a = (base_w.float() + (B1 @ A1) * s1).to(torch.bfloat16)
            diff_a = (
                talker.model.layers[0].self_attn.q_proj.weight.float() - expected_a.float()
            ).abs().max().item()
            self.assertLess(diff_a, 1e-5)

            worker._ensure_lora_adapter(model, str(ad_b))
            expected_b = (base_w.float() + (B2 @ A2) * s2).to(torch.bfloat16)
            diff_b = (
                talker.model.layers[0].self_attn.q_proj.weight.float() - expected_b.float()
            ).abs().max().item()
            self.assertLess(diff_b, 1e-5)

            worker._ensure_lora_adapter(model, None)
            restore_diff = (
                talker.model.layers[0].self_attn.q_proj.weight.float() - base_w.float()
            ).abs().max().item()
            self.assertEqual(restore_diff, 0.0)

    def test_fallback_subtraction_restore_without_base_safetensors(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            worker._BASE_SNAPSHOT_DIR = None
            talker = _FakeTalker(16, 12)
            base_w = talker.model.layers[0].self_attn.q_proj.weight.detach().clone().float()
            model = SimpleNamespace(model=SimpleNamespace(talker=talker))
            ad_a = root / "ad_a"
            self._make_adapter(ad_a, base_w.shape, r=4, alpha=8, seed=7)

            worker._ensure_lora_adapter(model, str(ad_a))
            changed = (
                talker.model.layers[0].self_attn.q_proj.weight.float() - base_w
            ).abs().max().item()
            self.assertGreater(changed, 1e-3)

            worker._ensure_lora_adapter(model, None)
            restored = (
                talker.model.layers[0].self_attn.q_proj.weight.float() - base_w
            ).abs().max().item()
            self.assertLess(restored, 1e-5)

    def test_pure_pytorch_lora_linear_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            talker = _FakeTalker(16, 16)
            base_q = talker.model.layers[0].self_attn.q_proj.weight.detach().clone().float()
            injected = trainer._inject_talker_lora(talker, r=4, alpha=8.0, dropout=0.0)
            self.assertEqual(len(injected), 7)

            x = torch.randn(2, 5, 16)
            loss = talker.model.layers[0].self_attn.q_proj(x).pow(2).sum()
            loss.backward()
            q_mod = talker.model.layers[0].self_attn.q_proj
            self.assertIsNotNone(q_mod.lora_B.grad)
            self.assertGreater(q_mod.lora_B.grad.abs().sum().item(), 0.0)

            # Force non-zero B and verify save -> worker load produces exact merged output
            with torch.no_grad():
                q_mod.lora_B.fill_(0.05)
                expected_y = q_mod(x)
            sd = trainer._collect_peft_state_dict(talker, injected)
            out_dir = root / "saved_adapter"
            trainer._save_adapter_atomic(out_dir, sd, r=4, alpha=8, meta={"clips_count": 1})

            talker2 = _FakeTalker(16, 16)
            talker2.model.layers[0].self_attn.q_proj.weight.data.copy_(base_q)
            model2 = SimpleNamespace(model=SimpleNamespace(talker=talker2))
            worker._ensure_lora_adapter(model2, str(out_dir))
            merged_y = talker2.model.layers[0].self_attn.q_proj(x)
            self.assertLess((expected_y - merged_y).abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
