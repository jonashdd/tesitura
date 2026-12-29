"""Tests del pipeline voice-director (sin red; audio tests requieren ffmpeg)."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from voice_director.audio import (  # noqa: E402
    apply_tempo, assemble_segments, master_loudness, measure_loudness, probe_duration, tool_available,
)
from voice_director.compiler import compile_plan  # noqa: E402
from voice_director.director import (  # noqa: E402
    _merge_llm_annotations, classify_heuristics, create_voice_script, plan_segments_heuristic,
)
from voice_director.engines import (  # noqa: E402
    ENGINE_IDS, api_engine_id, indextts_emotion_fields, resolve_engine,
)
from voice_director.llm import LLMError, parse_json_object  # noqa: E402
from voice_director.models import validate_voice_script  # noqa: E402
from voice_director.playbooks import load_playbooks, resolve_niche  # noqa: E402
from voice_director.text_utils import (  # noqa: E402
    count_words, filter_emphasis, find_word_occurrences, slugify, split_script, wrap_words,
)

EXAMPLES = ROOT / "examples"
TERROR = (EXAMPLES / "terror_la_casa.txt").read_text(encoding="utf-8")
ANIMADO = (EXAMPLES / "animado_manta.txt").read_text(encoding="utf-8")
CURIOSIDAD = (EXAMPLES / "curiosidad_cerebro.txt").read_text(encoding="utf-8")


class TextUtilsTests(unittest.TestCase):
    def test_split_basic_sentences(self):
        self.assertEqual(split_script("Hola. ¿Cómo estás? ¡Bien!"), ["Hola.", "¿Cómo estás?", "¡Bien!"])

    def test_decimal_not_split(self):
        self.assertEqual(split_script("El precio es 1.299,99 pesos. Es caro."),
                         ["El precio es 1.299,99 pesos.", "Es caro."])

    def test_abbreviation_not_split(self):
        self.assertEqual(split_script("El Sr. Pérez llegó. Se sentó."),
                         ["El Sr. Pérez llegó.", "Se sentó."])

    def test_paragraphs_and_ellipsis(self):
        segments = split_script("No… nadie sabe.\n\nSilencio.")
        self.assertEqual(segments, ["No… nadie sabe.", "Silencio."])

    def test_count_words(self):
        self.assertEqual(count_words("¡Hola, mundo! Son 3.5 grados… ¿ok?"), 6)

    def test_wrap_words_first_occurrence(self):
        out = wrap_words("La casa nunca fue casa.", ["nunca", "casa"])
        self.assertEqual(out, "La [emphasis]casa[/emphasis] [emphasis]nunca[/emphasis] fue casa.")

    def test_filter_emphasis_drops_missing_and_dupes(self):
        self.assertEqual(filter_emphasis("Nunca digas nunca.", ["nunca", "NUNCA", "jamás"]), ["nunca"])

    def test_find_word_occurrences_whole_word(self):
        self.assertEqual(find_word_occurrences("casa casamiento casa", "casa"), [(0, 4), (16, 20)])

    def test_slugify(self):
        self.assertEqual(slugify("¡La Casa del Terror!"), "la-casa-del-terror")


class DirectorHeuristicTests(unittest.TestCase):
    def test_classify_terror(self):
        cls = classify_heuristics(TERROR, None)
        self.assertEqual(cls["niche"], "terror", cls)
        self.assertGreater(cls["confidence"], 0.5)
        self.assertTrue(cls["evidence"])

    def test_classify_animado(self):
        cls = classify_heuristics(ANIMADO, None)
        self.assertEqual(cls["niche"], "animado", cls)

    def test_classify_curiosidad(self):
        cls = classify_heuristics(CURIOSIDAD, None)
        self.assertEqual(cls["niche"], "curiosidad", cls)

    def test_classify_dilema(self):
        text = "¿Qué harías si tuvieras que elegir entre dos opciones? Imagina que durante 30 días tenés que seguir una regla."
        cls = classify_heuristics(text, None)
        self.assertEqual(cls["niche"], "dilema", cls)

    def test_resolve_niche_alias(self):
        self.assertEqual(resolve_niche("miedo"), "terror")
        self.assertEqual(resolve_niche("Sabías que"), "curiosidad")
        self.assertEqual(resolve_niche("terror"), "terror")
        self.assertIsNone(resolve_niche("inexistente"))

    def test_playbooks_load(self):
        books = load_playbooks()
        for pid in ("terror", "animado", "curiosidad", "dilema", "historia_real"):
            self.assertIn(pid, books)
            self.assertEqual(len(books[pid]["target_wpm"]), 2)
            self.assertLess(books[pid]["target_wpm"][0], books[pid]["target_wpm"][1])

    def test_create_voice_script_terror(self):
        script = create_voice_script(TERROR, title="La casa vacía", director="heuristic")
        self.assertEqual(script["niche"], "terror")
        self.assertEqual(script["engine"], "voxcpm2")
        self.assertEqual(script["target_wpm"], [135, 155])
        self.assertEqual(script["director"]["provider"], "heuristic")
        self.assertFalse(script["director"]["used_llm"])
        segs = script["segments"]
        self.assertGreaterEqual(len(segs), 4)
        self.assertEqual(segs[-1]["pause_after_ms"], 0)
        self.assertTrue(segs[-1]["whisper"])
        self.assertTrue(any(r["type"] == "breath" for s in segs for r in s["reactions"]))
        for s in segs:
            self.assertLessEqual(s["pause_after_ms"], 1200)
            self.assertGreaterEqual(s["pause_after_ms"], 0)
            self.assertIn(s["emotion"], {"neutral", "calm", "happy", "angry", "sad", "afraid", "disgusted",
                                         "melancholic", "surprised", "tense", "mysterious", "curious",
                                         "excited", "amused"})
            self.assertTrue(all(w.lower() in s["text"].lower() for w in s["emphasis_words"]))
        self.assertEqual(script["source"]["word_count"], count_words(" ".join(s["text"] for s in segs)))

    def test_forced_niche_alias(self):
        script = create_voice_script(ANIMADO, niche="miedo", director="heuristic")
        self.assertEqual(script["niche"], "terror")
        self.assertEqual(script["requested_niche"], "terror")
        self.assertEqual(script["target_wpm"], [135, 155])
        self.assertTrue(script["segments"][-1]["whisper"])

    def test_create_voice_script_animado(self):
        script = create_voice_script(ANIMADO, director="heuristic")
        self.assertEqual(script["niche"], "animado")
        segs = script["segments"]
        self.assertTrue(any(s["emotion"] in ("excited", "happy", "amused") for s in segs))
        self.assertTrue(any("laugh" in [r["type"] for r in s["reactions"]] for s in segs))
        self.assertFalse(any(s["whisper"] for s in segs))
        for s in segs:
            self.assertLessEqual(s["pause_after_ms"], 320)

    def test_empty_script_rejected(self):
        with self.assertRaises(ValueError):
            create_voice_script("   \n  ", director="heuristic")

    def test_unknown_niche_rejected(self):
        with self.assertRaises(ValueError):
            create_voice_script(TERROR, niche="pizza", director="heuristic")

    def test_validate_clamps_pause_and_last_zero(self):
        raw = {
            "niche": "terror",
            "segments": [
                {"text": "Uno.", "emotion": "calm", "intensity": 2, "pace": "slow", "whisper": True,
                 "emphasis_words": ["Uno"], "pause_after_ms": 99999,
                 "reactions": [{"type": "breath"}], "direction": "x" * 500},
                {"text": "Dos.", "emotion": "rara", "pause_after_ms": 5000},
            ],
        }
        out = validate_voice_script(raw)
        self.assertEqual(out["segments"][0]["intensity"], 1.0)
        self.assertEqual(out["segments"][0]["pause_after_ms"], 1200)
        self.assertEqual(out["segments"][0]["direction"], "x" * 180)
        self.assertEqual(out["segments"][1]["pause_after_ms"], 0)
        self.assertEqual(out["segments"][1]["emotion"], "neutral")
        self.assertTrue(any(w["code"] == "emotion_unknown" for w in out["warnings"]))

    def test_llm_merge_sanitizes(self):
        book = load_playbooks()["terror"]
        segments = ["La casa está vacía.", "Nunca mires atrás."]
        heur = plan_segments_heuristic(segments, book)
        raw = {
            "niche": "terror", "niche_confidence": 0.9,
            "segments": [
                {"index": 1, "emotion": "inventada", "intensity": 9, "pace": "turbo", "whisper": True,
                 "emphasis_words": ["palabra_que_no_existe", "casa"], "pause_after_ms": 99999,
                 "reactions": [{"type": "breath"}, {"type": "fart"}], "direction": "slow and low"},
                {"index": 2, "emotion": "afraid", "intensity": 0.8, "pace": "slow", "whisper": True,
                 "emphasis_words": ["Nunca"], "pause_after_ms": 500,
                 "reactions": [{"type": "laugh", "placement": "end"}], "direction": ""},
            ],
        }
        anns, warnings = _merge_llm_annotations(raw, segments, book, heur)
        self.assertEqual(anns[0]["emotion"], heur[0]["emotion"])
        self.assertEqual(anns[0]["intensity"], 1.0)
        self.assertEqual(anns[0]["pace"], heur[0]["pace"])
        self.assertEqual(anns[0]["emphasis_words"], ["casa"])
        self.assertEqual(anns[0]["pause_after_ms"], 1200)
        self.assertEqual(anns[1]["pause_after_ms"], 0)  # último siempre 0
        self.assertEqual(anns[1]["emphasis_words"], ["Nunca"])
        self.assertTrue(anns[1]["whisper"])
        self.assertIsNone(anns[1]["direction"])
        self.assertTrue(any(w["code"] == "reaction_unknown" for w in warnings))

    def test_llm_merge_missing_segment_raises(self):
        book = load_playbooks()["terror"]
        segments = ["Uno.", "Dos."]
        heur = plan_segments_heuristic(segments, book)
        with self.assertRaises(LLMError):
            _merge_llm_annotations({"segments": [{"index": 1}]}, segments, book, heur)

    def test_parse_json_object(self):
        self.assertEqual(parse_json_object("```json\n{\"a\": 1}\n```"), {"a": 1})
        self.assertEqual(parse_json_object("Texto previo {\"a\": {\"b\": 2}} fin"), {"a": {"b": 2}})
        with self.assertRaises(LLMError):
            parse_json_object("no hay json")


class CompilerTests(unittest.TestCase):
    ALLOWED_SPAN_TAGS = {"slow", "/slow", "fast", "/fast", "emphasis", "/emphasis"}

    def _tags(self, text: str) -> set[str]:
        import re
        return {t.strip("[]") for t in re.findall(r"\[[^\]]+\]", text)}

    def test_resolve_engine_aliases(self):
        self.assertEqual(resolve_engine("voxcpm"), "voxcpm2")
        self.assertEqual(resolve_engine("IndexTTS 2.5"), "indextts2")
        self.assertEqual(resolve_engine("cosyvoice"), "cosyvoice3")
        self.assertEqual(resolve_engine("default"), "omnivoice")
        self.assertIsNone(resolve_engine("nope"))

    def test_all_engines_compile_without_leaking_tags(self):
        script = create_voice_script(TERROR, director="heuristic")
        for engine in ENGINE_IDS:
            plan = compile_plan(script, engine=engine)
            self.assertEqual(plan["engine"], engine)
            self.assertEqual(len(plan["calls"]), len(script["segments"]))
            allowed_extra = set()
            for tag in ("[sigh]", "[laughter]", "[breath]"):
                allowed_extra.add(tag.strip("[]"))
            for call in plan["calls"]:
                tags = self._tags(call["compiled_text"])
                for tag in tags:
                    self.assertTrue(tag in self.ALLOWED_SPAN_TAGS or tag in ("sigh", "laughter", "breath"),
                                    f"tag inesperado {tag!r} en {engine}: {call['compiled_text']}")
                if engine == "voxcpm2":
                    self.assertNotIn("breath", tags)
                    self.assertNotIn("sigh", tags)
                    self.assertNotIn("laughter", tags)
                self.assertEqual(call["form"]["engine"], api_engine_id(engine))
                self.assertEqual(call["form"]["text"], call["compiled_text"])

    def test_voxcpm2_uses_instruct_and_whisper(self):
        script = create_voice_script(TERROR, director="heuristic")
        plan = compile_plan(script, engine="voxcpm2")
        last = plan["calls"][-1]
        self.assertIn("whispering", last["form"].get("instruct", ""))
        self.assertTrue(last["meta"]["whisper"])
        self.assertTrue(any(w["code"] == "reaction_unsupported" for w in plan["warnings"]))
        self.assertFalse(any(w["code"] == "engine_emotion_limited" for w in plan["warnings"]))

    def test_cosyvoice3_native_breath_and_laugh(self):
        raw = {
            "niche": "terror", "engine": "cosyvoice3",
            "segments": [
                {"text": "No mires atrás.", "emotion": "tense", "intensity": 0.7, "pace": "slow",
                 "whisper": True, "emphasis_words": ["mires"], "pause_after_ms": 400,
                 "reactions": [{"type": "breath", "placement": "start"}], "direction": None},
                {"text": "Nadie sale igual.", "emotion": "afraid", "intensity": 0.8, "pace": "normal",
                 "whisper": False, "emphasis_words": ["Nadie"], "pause_after_ms": 0,
                 "reactions": [{"type": "laugh", "placement": "end"}], "direction": None},
            ],
        }
        script = validate_voice_script(raw)
        plan = compile_plan(script, engine="cosyvoice3")
        first, second = plan["calls"]
        self.assertTrue(first["compiled_text"].startswith("[breath]"))
        self.assertIn("whispering", first["form"]["instruct"])
        self.assertTrue(second["compiled_text"].endswith("[laughter]"))
        codes = [w["code"] for w in plan["warnings"]]
        self.assertNotIn("reaction_unsupported", codes)
        self.assertNotIn("whisper_unsupported", codes)

    def test_omnivoice_reactions_and_limits(self):
        raw = {
            "niche": "terror", "engine": "omnivoice",
            "segments": [{
                "text": "Hola mundo", "emotion": "calm", "intensity": 0.6, "pace": "slow",
                "whisper": True, "emphasis_words": ["mundo"], "pause_after_ms": 300,
                "reactions": [
                    {"type": "laugh", "placement": "start"},
                    {"type": "sigh", "placement": "end"},
                    {"type": "breath", "placement": "start"},
                ],
                "direction": None,
            }],
        }
        script = validate_voice_script(raw)
        plan = compile_plan(script, engine="omnivoice")
        text = plan["calls"][0]["compiled_text"]
        self.assertEqual(text, "[laughter] [slow]Hola [emphasis]mundo[/emphasis][/slow] [sigh]")
        codes = [w["code"] for w in plan["warnings"]]
        self.assertIn("engine_emotion_limited", codes)
        self.assertIn("whisper_unsupported", codes)
        self.assertIn("reaction_unsupported", codes)
        self.assertNotIn("breath", text)
        self.assertNotIn("instruct", plan["calls"][0]["form"])

    def test_indextts_emotion_vector_and_warnings(self):
        raw = {
            "niche": "terror", "engine": "indextts2",
            "segments": [
                {"text": "Algo se mueve.", "emotion": "afraid", "intensity": 0.8, "pace": "normal",
                 "whisper": True, "emphasis_words": ["mueve"], "pause_after_ms": 300,
                 "reactions": [{"type": "breath", "placement": "start"}], "direction": None},
                {"text": "Fin.", "emotion": "tense", "intensity": 0.5, "pace": "normal",
                 "emphasis_words": [], "pause_after_ms": 0, "reactions": [], "direction": None},
            ],
        }
        script = validate_voice_script(raw)
        plan = compile_plan(script, engine="indextts2")
        form1, form2 = plan["calls"][0]["form"], plan["calls"][1]["form"]
        vector = json.loads(form1["emo_vector"])
        self.assertEqual(len(vector), 8)
        self.assertEqual(vector[3], 0.8)  # afraid en el orden de IndexTTS
        self.assertEqual(form2["emo_text"], "tense and suspenseful")
        self.assertLessEqual(form2["emo_alpha"], 0.6)
        self.assertNotIn("instruct", form1)
        codes = [w["code"] for w in plan["warnings"]]
        self.assertIn("whisper_unsupported", codes)
        self.assertIn("reaction_unsupported", codes)
        self.assertNotIn("engine_emotion_limited", codes)

    def test_indextts_emotion_fields(self):
        self.assertEqual(indextts_emotion_fields("neutral", 0.5), {})
        self.assertEqual(indextts_emotion_fields("amused", 1.0)["emo_vector"][0], 0.7)
        fields = indextts_emotion_fields("mysterious", 0.9)
        self.assertIn("emo_text", fields)
        self.assertLessEqual(fields["emo_alpha"], 0.6)

    def test_compile_plan_rejects_unknown_engine(self):
        script = create_voice_script(TERROR, director="heuristic")
        with self.assertRaises(ValueError):
            compile_plan(script, engine="inexistente")


@unittest.skipUnless(tool_available("ffmpeg") and tool_available("ffprobe"), "requiere ffmpeg/ffprobe")
class AudioTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="vd-test-"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _tone(self, name: str, freq: int, duration: float) -> Path:
        out = self.tmp / name
        subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
            "-i", f"sine=frequency={freq}:duration={duration}", "-ar", "24000", "-ac", "1", str(out),
        ], check=True)
        return out

    def test_assemble_and_tempo_and_master(self):
        a = self._tone("a.wav", 440, 1.5)
        b = self._tone("b.wav", 660, 1.5)
        raw = self.tmp / "raw.wav"
        timeline = assemble_segments([a, b], [300, 0], raw, self.tmp / "work")
        self.assertEqual(len(timeline), 2)
        self.assertAlmostEqual(timeline[0]["duration"], 1.5, delta=0.05)
        self.assertAlmostEqual(timeline[1]["start"], 1.8, delta=0.08)
        self.assertAlmostEqual(probe_duration(raw), 3.3, delta=0.12)

        fitted = self.tmp / "fitted.wav"
        apply_tempo(raw, fitted, 1.1)
        self.assertAlmostEqual(probe_duration(fitted), 3.0, delta=0.12)

        master = self.tmp / "master.wav"
        result = master_loudness(raw, master, -14.4, -1.0)
        self.assertIsNotNone(result["after"]["input_i"])
        self.assertAlmostEqual(result["after"]["input_i"], -14.4, delta=1.2)
        self.assertLessEqual(result["after"]["input_tp"], -0.5)
        measured = measure_loudness(master, -14.4, -1.0)
        self.assertIsNotNone(measured["input_i"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
