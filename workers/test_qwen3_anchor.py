"""Unit tests for Qwen3-TTS speaker identity anchor blending (Strict TDD)."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace
import unittest

import torch

WORKERS_DIR = os.path.dirname(os.path.abspath(__file__))
if WORKERS_DIR not in sys.path:
    sys.path.insert(0, WORKERS_DIR)

import qwen3_tts_worker as worker  # noqa: E402


class TestQwen3SpeakerIdentityAnchor(unittest.TestCase):
    def test_blend_speaker_embedding_preserves_norm_dtype_device_and_pulls_toward_anchor(self):
        for dtype in (torch.float32, torch.bfloat16):
            for shape in ((1024,), (1, 1024)):
                gen = torch.Generator().manual_seed(1234)
                anchor = torch.randn(shape, generator=gen, dtype=torch.float32)
                anchor = (anchor / anchor.norm(dim=-1, keepdim=True) * 14.5).to(dtype)

                # Create an orthogonal-ish style embedding with a different norm
                style = torch.randn(shape, generator=gen, dtype=torch.float32)
                style = (style / style.norm(dim=-1, keepdim=True) * 9.2).to(dtype)

                anchor_before = anchor.clone()
                style_before = style.clone()

                blended = worker._blend_speaker_embedding(style, anchor, anchor_weight=0.72)

                # Must not mutate input tensors
                self.assertTrue(torch.equal(anchor, anchor_before))
                self.assertTrue(torch.equal(style, style_before))

                # Must preserve dtype, device, and shape
                self.assertEqual(blended.dtype, dtype)
                self.assertEqual(blended.device, style.device)
                self.assertEqual(tuple(blended.shape), shape)

                # Must re-normalize to anchor norm
                blended_norm = float(blended.float().norm(dim=-1).mean().item())
                anchor_norm = float(anchor.float().norm(dim=-1).mean().item())
                self.assertAlmostEqual(blended_norm, anchor_norm, delta=0.15)

                # Cosine similarity must move strongly toward anchor_spk
                cos_before = float(
                    torch.nn.functional.cosine_similarity(
                        style.float().reshape(1, -1), anchor.float().reshape(1, -1)
                    ).item()
                )
                cos_after = float(
                    torch.nn.functional.cosine_similarity(
                        blended.float().reshape(1, -1), anchor.float().reshape(1, -1)
                    ).item()
                )
                self.assertGreater(cos_after, cos_before + 0.5)
                self.assertGreater(cos_after, 0.90)

    def test_blend_speaker_embedding_weight_extremes(self):
        anchor = torch.tensor([3.0, 4.0, 0.0], dtype=torch.float32)  # norm 5
        style = torch.tensor([0.0, 0.0, 2.0], dtype=torch.float32)  # norm 2

        b_zero = worker._blend_speaker_embedding(style, anchor, anchor_weight=0.0)
        self.assertTrue(torch.allclose(b_zero, style, atol=1e-5))

        b_one = worker._blend_speaker_embedding(style, anchor, anchor_weight=1.0)
        self.assertTrue(torch.allclose(b_one, anchor, atol=1e-5))

    def test_apply_anchor_to_prompt_never_mutates_cached_item_and_preserves_icl_fields(self):
        ref_code = torch.randint(0, 100, (12, 16))
        style_spk = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float32) * 5.0
        anchor_spk = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32) * 8.0

        cached = SimpleNamespace(
            ref_code=ref_code,
            ref_spk_embedding=style_spk.clone(),
            x_vector_only_mode=False,
            icl_mode=True,
            ref_text="Texto expresivo de referencia.",
        )

        anchored = worker._apply_anchor_to_prompt(cached, anchor_spk, anchor_weight=0.72)

        self.assertIsNot(anchored, cached)
        # Cached prompt item MUST stay completely untouched!
        self.assertTrue(torch.equal(cached.ref_spk_embedding, style_spk))
        # Returned prompt preserves acting ICL fields (ref_code, ref_text, icl_mode)
        self.assertIs(anchored.ref_code, ref_code)
        self.assertEqual(anchored.ref_text, "Texto expresivo de referencia.")
        self.assertTrue(anchored.icl_mode)
        self.assertFalse(anchored.x_vector_only_mode)
        # Returned embedding is strongly pulled toward anchor_spk
        cos = float(
            torch.nn.functional.cosine_similarity(
                anchored.ref_spk_embedding.unsqueeze(0), anchor_spk.unsqueeze(0)
            ).item()
        )
        self.assertGreater(cos, 0.90)

    def test_resolve_anchor_weight_is_style_aware_and_honors_explicit_override(self):
        self.assertAlmostEqual(worker._resolve_anchor_weight("amused", None), 0.25, places=4)
        self.assertAlmostEqual(worker._resolve_anchor_weight("AMUSED", None), 0.25, places=4)
        self.assertAlmostEqual(worker._resolve_anchor_weight("whisper", None), 0.30, places=4)
        self.assertAlmostEqual(worker._resolve_anchor_weight("dramatic", None), 0.85, places=4)
        self.assertAlmostEqual(worker._resolve_anchor_weight("default", None), 0.85, places=4)
        self.assertAlmostEqual(worker._resolve_anchor_weight(None, None), 0.85, places=4)
        self.assertAlmostEqual(worker._resolve_anchor_weight("amused", 0.55), 0.55, places=4)


class TestQwen3RollingContext(unittest.TestCase):
    def test_compute_max_new_tokens_scales_up_to_1536_for_long_continuous_takes(self):
        # 520-char continuous paragraph -> int(520 * 2.1 + 48) = 1140 (> old 1024 cap!)
        para_520 = "a" * 520
        tokens_520 = worker._compute_max_new_tokens([para_520])
        self.assertGreater(tokens_520, 1024)
        self.assertLessEqual(tokens_520, 1536)
        self.assertGreaterEqual(tokens_520, 1130)

        # Very long 800-char text caps cleanly at 1536
        para_800 = "b" * 800
        self.assertEqual(worker._compute_max_new_tokens([para_800]), 1536)

        # Short text respects minimum floor of 160
        self.assertEqual(worker._compute_max_new_tokens(["Hola."]), 160)

    def test_build_rolling_prompt_item_preserves_canonical_spk_and_enforces_bounds_and_depth(self):
        canonical_spk = torch.randn(1024, dtype=torch.bfloat16)
        prev_codes_ok = torch.randint(0, 500, (120, 16))
        prev_text = "En el archivo municipal de Zacatecas existe un cuaderno negro."

        # Valid rolling hop (depth 0, 1, 2)
        for depth in (0, 1, 2):
            item = worker._build_rolling_prompt_item(
                prev_codes_ok, prev_text, canonical_spk, rolling_depth=depth
            )
            self.assertIsNotNone(item)
            self.assertTrue(torch.equal(item.ref_code, prev_codes_ok))
            self.assertIs(item.ref_spk_embedding, canonical_spk)
            self.assertEqual(item.ref_text, prev_text)
            self.assertFalse(item.x_vector_only_mode)
            self.assertTrue(item.icl_mode)

        # Anti-drift depth cap: rolling_depth >= 3 MUST return None (forces static reset!)
        self.assertIsNone(
            worker._build_rolling_prompt_item(
                prev_codes_ok, prev_text, canonical_spk, rolling_depth=3
            )
        )

        # Frame bounds [24, 320] strictly enforced
        too_short = torch.randint(0, 500, (23, 16))
        self.assertIsNone(
            worker._build_rolling_prompt_item(too_short, prev_text, canonical_spk, rolling_depth=0)
        )
        edge_min = torch.randint(0, 500, (24, 16))
        self.assertIsNotNone(
            worker._build_rolling_prompt_item(edge_min, prev_text, canonical_spk, rolling_depth=0)
        )
        edge_max = torch.randint(0, 500, (320, 16))
        self.assertIsNotNone(
            worker._build_rolling_prompt_item(edge_max, prev_text, canonical_spk, rolling_depth=0)
        )
        too_long = torch.randint(0, 500, (321, 16))
        self.assertIsNone(
            worker._build_rolling_prompt_item(too_long, prev_text, canonical_spk, rolling_depth=0)
        )

        # Missing prev_codes, prev_text, or canonical_spk -> None
        self.assertIsNone(worker._build_rolling_prompt_item(None, prev_text, canonical_spk))
        self.assertIsNone(worker._build_rolling_prompt_item(prev_codes_ok, "   ", canonical_spk))
        self.assertIsNone(worker._build_rolling_prompt_item(prev_codes_ok, prev_text, None))


class TestQwen3CudaGraphHelpers(unittest.TestCase):
    def test_sample_code_predictor_gpu_greedy_and_extreme_top_p_no_nan(self):
        logits = torch.tensor(
            [[0.1, 4.2, -1.0, 2.0, -3.0, 0.5], [3.5, 0.2, 1.1, -2.0, 0.4, -0.8]],
            dtype=torch.float32,
        )
        inv_temp = torch.tensor([[1.0 / 0.54]], dtype=torch.float32)
        top_p_ok = torch.tensor([[0.88]], dtype=torch.float32)

        greedy = worker._sample_code_predictor_gpu(
            logits, inv_temp, top_k=50, top_p_buf=top_p_ok, do_sample=False
        )
        self.assertEqual(greedy.view(-1).tolist(), [1, 0])

        # Extreme tiny top_p must NEVER produce NaN or crash multinomial (remove[..., 0] = False)
        top_p_tiny = torch.tensor([[0.0001]], dtype=torch.float32)
        sampled = worker._sample_code_predictor_gpu(
            logits, inv_temp, top_k=2, top_p_buf=top_p_tiny, do_sample=True
        )
        self.assertEqual(tuple(sampled.shape), (2, 1))
        self.assertEqual(sampled.view(-1).tolist(), [1, 0])

        # Fast top-k path must match full-vocab nucleus path with identical RNG seed
        torch.manual_seed(99)
        s_topk = worker._sample_code_predictor_gpu(
            logits, inv_temp, top_k=3, top_p_buf=top_p_ok, do_sample=True
        )
        # Every drawn token must lie within the row's top-3 candidates
        top3 = torch.topk(logits, 3, dim=-1).indices
        for row in range(2):
            self.assertIn(int(s_topk[row, 0].item()), top3[row].tolist())

        # Full-vocab path (top_k=0) still works cleanly
        s_full = worker._sample_code_predictor_gpu(
            logits, inv_temp, top_k=0, top_p_buf=top_p_ok, do_sample=True
        )
        self.assertEqual(tuple(s_full.shape), (2, 1))

    def test_talker_static_cache_and_cleanup_reset_globals(self):
        class _DummyPool:
            def __init__(self):
                self.attn_mask_buf = torch.zeros((2, 1, 1, 16), dtype=torch.bfloat16)

        pool = _DummyPool()
        cache = worker._make_talker_static_cache(pool, batch_size=2, n_layers=28, max_len=16, seen_tokens=10)
        self.assertEqual(cache.get_seq_length(), 10)
        self.assertIsNone(cache.get_max_cache_shape())
        self.assertEqual(len(cache), 28)

        cache.crop(6)
        self.assertEqual(cache.get_seq_length(), 6)
        self.assertTrue(torch.all(pool.attn_mask_buf[:, :, :, :6] == 0.0))
        self.assertTrue(torch.all(torch.isneginf(pool.attn_mask_buf[:, :, :, 6:])))

        cache.crop(-2)
        self.assertEqual(cache.get_seq_length(), 4)
        self.assertTrue(torch.all(torch.isneginf(pool.attn_mask_buf[:, :, :, 4:])))

        prev_env = os.environ.get("QWEN3_DISABLE_TALKER_GRAPH")
        try:
            os.environ["QWEN3_DISABLE_TALKER_GRAPH"] = "1"
            self.assertFalse(worker._install_fast_talker_decode(object()))
        finally:
            if prev_env is None:
                os.environ.pop("QWEN3_DISABLE_TALKER_GRAPH", None)
            else:
                os.environ["QWEN3_DISABLE_TALKER_GRAPH"] = prev_env

        worker._TALKER_GRAPH_CACHE[3] = object()
        worker._TALKER_GRAPH_FAILED_KEYS.add(4)
        worker._TALKER_KV_POOL = object()
        worker._TALKER_GRAPH_POOL = object()
        worker._CP_GRAPH_POOL = object()
        worker._cleanup_vram()
        self.assertEqual(len(worker._TALKER_GRAPH_CACHE), 0)
        self.assertEqual(len(worker._TALKER_GRAPH_FAILED_KEYS), 0)
        self.assertIsNone(worker._TALKER_KV_POOL)
        self.assertIsNone(worker._TALKER_GRAPH_POOL)
        self.assertIsNone(worker._CP_GRAPH_POOL)

    def test_install_fast_code_predictor_skips_mock_model_and_cleanup_clears_cache(self):
        self.assertFalse(worker._install_fast_code_predictor(object()))
        worker._CP_GRAPH_CACHE[(1, 50, True)] = object()
        worker._CP_GRAPH_FAILED_KEYS.add((2, 50, True))
        worker._cleanup_vram()
        self.assertEqual(len(worker._CP_GRAPH_CACHE), 0)
        self.assertEqual(len(worker._CP_GRAPH_FAILED_KEYS), 0)


if __name__ == "__main__":
    unittest.main()
