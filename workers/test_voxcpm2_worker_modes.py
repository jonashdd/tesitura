import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import voxcpm2_fast_worker as w


class VoxCpm2WorkerModesTest(unittest.TestCase):
    def test_controllable_mode_keeps_control_and_disables_continuation(self):
        kw = w.generation_kwargs(
            "Alguien tocó la puerta.",
            ref_audio="ref.wav",
            ref_text="Hola mundo",
            instruct="whispering intimately",
            voxcpm_mode="controllable",
            guidance_scale=2.1,
            num_step=10,
        )
        self.assertEqual(kw["text"], "(whispering intimately)Alguien tocó la puerta.")
        self.assertEqual(kw["reference_wav_path"], "ref.wav")
        self.assertIsNone(kw["prompt_wav_path"])
        self.assertIsNone(kw["prompt_text"])
        self.assertAlmostEqual(kw["cfg_value"], 2.1, places=5)
        self.assertEqual(kw["inference_timesteps"], 10)

    def test_ultimate_mode_ignores_control_and_enables_continuation(self):
        kw = w.generation_kwargs(
            "(dramatic) Nadie respondió.",
            ref_audio="ref.wav",
            ref_text="Hola mundo",
            instruct="whispering intimately",
            voxcpm_mode="ultimate",
        )
        self.assertEqual(kw["text"], "Nadie respondió.")
        self.assertEqual(kw["reference_wav_path"], "ref.wav")
        self.assertEqual(kw["prompt_wav_path"], "ref.wav")
        self.assertEqual(kw["prompt_text"], "Hola mundo")

    def test_auto_mode_preserves_legacy_behavior(self):
        kw_tagged = w.generation_kwargs(
            "Hola",
            ref_audio="ref.wav",
            ref_text="Ref",
            instruct="warm",
        )
        self.assertEqual(kw_tagged["text"], "(warm)Hola")
        self.assertIsNone(kw_tagged["prompt_wav_path"])

        kw_plain = w.generation_kwargs(
            "Hola",
            ref_audio="ref.wav",
            ref_text="Ref",
        )
        self.assertEqual(kw_plain["text"], "Hola")
        self.assertEqual(kw_plain["prompt_wav_path"], "ref.wav")
        self.assertEqual(kw_plain["prompt_text"], "Ref")


if __name__ == "__main__":
    unittest.main()
