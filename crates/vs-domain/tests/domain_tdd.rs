use std::collections::HashMap;
use std::path::PathBuf;

use vs_domain::audio_prep::{
    decode_wav_bytes_mono_f32, encode_wav_f32le, encode_wav_s16le, trim_reference_samples,
    trim_trailing_silence,
};
use vs_domain::compiler::{compile_render_plan, VoiceLookupEntry};
use vs_domain::director::{classify_niche_heuristic, direct_script_heuristic};
use vs_domain::playbook::PlaybookCatalog;
use vs_domain::script::{
    validate_voice_script, Emotion, EngineId, Pace, Reaction, ReactionPlacement, ReactionType,
    Segment, ScriptSourceMeta, VoiceScript, VoiceSpec,
};
use vs_domain::text::{count_words, pick_emphasis, split_script, strip_accents_lower};

fn playbooks_dir() -> PathBuf {
    PathBuf::from(r"C:\Users\josel\Documents\voicestudios\director\playbooks")
}

#[test]
fn loads_all_five_playbooks_and_resolves_spanish_aliases() {
    let catalog = PlaybookCatalog::load_from_dir(&playbooks_dir()).expect("load playbooks");
    assert_eq!(catalog.books.len(), 5);
    assert_eq!(catalog.resolve("terror").unwrap().id, "terror");
    assert_eq!(catalog.resolve("escalofrío").unwrap().id, "terror");
    assert_eq!(catalog.resolve("Sabías que").unwrap().id, "curiosidad");
    assert_eq!(catalog.resolve("Crónica").unwrap().id, "historia_real");
    assert_eq!(catalog.resolve("unminuto").unwrap().id, "dilema");
    assert_eq!(catalog.resolve("divertido").unwrap().id, "animado");
}

#[test]
fn spanish_text_splitting_word_count_and_emphasis() {
    assert_eq!(strip_accents_lower("¡Escalofrío Crónico Ñandú!"), "¡escalofrio cronico ñandu!".replace('ñ', "n"));
    assert_eq!(
        count_words("En 1998 el 85% costaba 1.299 dólares en México."),
        9
    );

    let raw = "El Dr. Pérez caminó aprox. 3 km. por la ruta 1.299 hacia el sótano. ¿Escuchaste ese ruido detrás de la puerta?\n\n¡Nadie sobrevivió esa medianoche!";
    let segs = split_script(raw, 240);
    assert_eq!(
        segs,
        vec![
            "El Dr. Pérez caminó aprox. 3 km. por la ruta 1.299 hacia el sótano.",
            "¿Escuchaste ese ruido detrás de la puerta?",
            "¡Nadie sobrevivió esa medianoche!",
        ]
    );

    // Long sentence > 240 chars falls back to clause splitting
    let long_clause = "Imagina que despiertas en una habitación cerrada sin ventanas y con una puerta blindada, sobre la mesa hay exactamente cien monedas de oro brillante, pero el contrato dice que cada moneda que toques borrará un año entero de los recuerdos con tu familia — y el reloj ya empezó a correr.";
    let split_long = split_script(long_clause, 140);
    assert!(split_long.len() >= 2);
    for piece in &split_long {
        assert!(piece.chars().count() <= 180);
    }

    let emph = pick_emphasis(
        "El 95% del CEREBRO oculta un “secreto” que nadie imaginó.",
        "curiosidad",
        3,
    );
    assert_eq!(emph, vec!["95%", "CEREBRO", "secreto"]);
}

#[test]
fn script_validation_enforces_invariants_and_multi_character_backward_compat() {
    let catalog = PlaybookCatalog::load_from_dir(&playbooks_dir()).expect("load playbooks");
    let curioso = catalog.resolve("curiosidad").unwrap();

    // Deserialize legacy v1 JSON without voice_id or speaker
    let legacy_json = r#"{
        "title": "Prueba",
        "niche": "curiosidad",
        "engine": "voxcpm2",
        "voice": { "language": "es" },
        "target_wpm": [180.0, 155.0],
        "loudness_lufs": -30.0,
        "true_peak_db": 2.5,
        "segments": [
            {
                "id": 99,
                "text": "  ¿Sabías   que el océano brilla? ",
                "emotion": "curious",
                "intensity": 1.8,
                "pace": "normal",
                "whisper": true,
                "emphasis_words": ["océano", "inexistente"],
                "pause_after_ms": 5000,
                "reactions": [{"type": "breath", "placement": "start"}]
            },
            {
                "id": 100,
                "text": "Y nadie sabe por qué.",
                "emotion": "surprised",
                "intensity": -0.5,
                "pace": "slow",
                "whisper": false,
                "emphasis_words": [],
                "pause_after_ms": 400,
                "reactions": [],
                "voice_id": "terror",
                "speaker": "Sombra"
            }
        ]
    }"#;

    let mut script: VoiceScript = serde_json::from_str(legacy_json).expect("deserialize legacy+v2");
    validate_voice_script(&mut script, curioso).expect("validate");

    assert_eq!(script.target_wpm, [155.0, 180.0]);
    assert_eq!(script.loudness_lufs, -24.0);
    assert_eq!(script.true_peak_db, 0.0);
    assert_eq!(script.segments[0].id, 1);
    assert_eq!(script.segments[0].text, "¿Sabías que el océano brilla?");
    assert_eq!(script.segments[0].intensity, 1.0);
    assert!(!script.segments[0].whisper, "curiosidad forbids whisper");
    assert!(script
        .warnings
        .iter()
        .any(|w| w.code == "whisper_not_in_playbook" && w.segment == 1));
    assert_eq!(script.segments[0].emphasis_words, vec!["océano"]);
    assert_eq!(script.segments[0].pause_after_ms, curioso.max_pause_ms);
    assert_eq!(script.segments[0].voice_id, None);

    // Last segment forced to 0 pause_after_ms and preserves multi-character speaker
    assert_eq!(script.segments[1].id, 2);
    assert_eq!(script.segments[1].intensity, 0.0);
    assert_eq!(script.segments[1].pause_after_ms, 0);
    assert_eq!(script.segments[1].voice_id.as_deref(), Some("terror"));
    assert_eq!(script.segments[1].speaker.as_deref(), Some("Sombra"));
}

#[test]
fn heuristic_director_classifies_and_annotates_all_five_niches() {
    let catalog = PlaybookCatalog::load_from_dir(&playbooks_dir()).expect("load playbooks");

    // 1. Terror
    let terror_txt = "A las 3 de la mañana escuché pasos en el sótano oscuro. Dicen que nadie sobrevivió a esa sombra. No mires detrás de la puerta... Algo susurra en la oscuridad.";
    let cls_t = classify_niche_heuristic(terror_txt, Some("Terror a medianoche"), &catalog).unwrap();
    assert_eq!(cls_t.playbook_id, "terror");
    assert!(cls_t.confidence >= 0.7);
    let vs_t = direct_script_heuristic(terror_txt, Some("Terror"), None, None, None, &catalog).unwrap();
    assert!(vs_t.segments.last().unwrap().whisper);
    assert!(vs_t
        .segments
        .iter()
        .any(|s| s.reactions.iter().any(|r| r.kind == ReactionType::Breath)));

    // 2. Animado
    let anim_txt = "¡No vas a creer este truco épico! Jajaja explotó todo en 5 segundos. ¡Es literalmente una locura brutal!";
    let vs_a = direct_script_heuristic(anim_txt, None, None, None, None, &catalog).unwrap();
    assert_eq!(vs_a.niche, "animado");
    assert!(vs_a
        .segments
        .iter()
        .any(|s| s.reactions.iter().any(|r| r.kind == ReactionType::Laugh)));

    // 3. Curiosidad
    let cur_txt = "¿Sabías que tu cerebro consume el 20% de tu energía? Científicos descubrieron cómo funciona en realidad. Resulta que millones de neuronas nunca duermen.";
    let vs_c = direct_script_heuristic(cur_txt, None, None, None, None, &catalog).unwrap();
    assert_eq!(vs_c.niche, "curiosidad");

    // 4. Dilema
    let dil_txt = "Imagina que estás preso en una celda con un botón rojo. Tenés que elegir entre dos opciones con una condición mortal. Durante 10 días cada moneda condena a un inocente. Al final la trampa eras vos.";
    let vs_d = direct_script_heuristic(dil_txt, None, None, None, None, &catalog).unwrap();
    assert_eq!(vs_d.niche, "dilema");
    assert!(vs_d
        .segments
        .iter()
        .any(|s| s.reactions.iter().any(|r| r.kind == ReactionType::Breath)));

    // 5. Historia real
    let hist_txt = "En 1912 ocurrió una tragedia real según los registros oficiales. El barco cruzó el océano durante la guerra. El capitán sobrevivió con una carta secreta.";
    let vs_h = direct_script_heuristic(hist_txt, None, None, None, None, &catalog).unwrap();
    assert_eq!(vs_h.niche, "historia_real");
}

#[test]
fn regression_voxcpm2_and_omnivoice_never_emit_ssml_tags_in_compiled_text() {
    let catalog = PlaybookCatalog::load_from_dir(&playbooks_dir()).expect("load playbooks");
    let terror = catalog.resolve("terror").unwrap();

    let mut script = VoiceScript {
        version: "1.0".into(),
        title: "La casa".into(),
        niche: "terror".into(),
        niche_name: terror.name.clone(),
        niche_confidence: 0.95,
        niche_evidence: vec![],
        niche_reason: String::new(),
        narrative_arc: String::new(),
        delivery_brief: terror.delivery_brief.clone(),
        engine: EngineId::Voxcpm2,
        voice: VoiceSpec {
            profile_id: Some("terror".into()),
            language: "es".into(),
            seed: Some(42),
            ..Default::default()
        },
        target_wpm: terror.target_wpm,
        loudness_lufs: terror.loudness_lufs,
        true_peak_db: terror.true_peak_db,
        segments: vec![
            Segment {
                id: 1,
                text: "Nadie quería mirar hacia la oscuridad...".into(),
                emotion: Emotion::Afraid,
                intensity: 0.92,
                pace: Pace::Slow,
                whisper: true,
                emphasis_words: vec!["Nadie".into(), "oscuridad".into()],
                pause_after_ms: 600,
                reactions: vec![Reaction {
                    kind: ReactionType::Breath,
                    placement: ReactionPlacement::Start,
                }],
                direction: Some("trembling slightly".into()),
                voice_id: None,
                speaker: Some("Narrador".into()),
            },
            Segment {
                id: 2,
                text: "¡Corre ahora mismo!".into(),
                emotion: Emotion::Excited,
                intensity: 0.9,
                pace: Pace::Fast,
                whisper: false,
                emphasis_words: vec!["Corre".into()],
                pause_after_ms: 0,
                reactions: vec![],
                direction: None,
                voice_id: Some("animado".into()),
                speaker: Some("Amigo".into()),
            },
        ],
        warnings: vec![],
        source: ScriptSourceMeta {
            word_count: 9,
            segment_count: 2,
        },
    };
    validate_voice_script(&mut script, terror).unwrap();

    let mut voices = HashMap::new();
    voices.insert(
        "terror".to_string(),
        VoiceLookupEntry {
            id: "terror".into(),
            ref_audio: Some(r"C:\refs\terror.wav".into()),
            ref_text: Some("ref terror".into()),
            ref_sha256: Some("sha_terror_111".into()),
            instruct: None,
            language: Some("es".into()),
            seed: None,
        },
    );
    voices.insert(
        "animado".to_string(),
        VoiceLookupEntry {
            id: "animado".into(),
            ref_audio: Some(r"C:\refs\animado.wav".into()),
            ref_text: Some("ref animado".into()),
            ref_sha256: Some("sha_animado_222".into()),
            instruct: None,
            language: Some("es".into()),
            seed: Some(99),
        },
    );

    // Check VoxCPM2
    let plan_vox = compile_render_plan(&script, terror, Some(EngineId::Voxcpm2), &voices);
    for call in &plan_vox.calls {
        assert!(!call.compiled_text.contains("[emphasis]"));
        assert!(!call.compiled_text.contains("[/emphasis]"));
        assert!(!call.compiled_text.contains("[slow]"));
        assert!(!call.compiled_text.contains("[/slow]"));
        assert!(!call.compiled_text.contains("[fast]"));
        assert!(!call.compiled_text.contains("[/fast]"));
        assert!(!call.compiled_text.contains("[breath]"));
        assert_eq!(call.compiled_text, call.text_plain);
    }
    let c1 = &plan_vox.calls[0];
    let inst1 = c1.instruct.as_deref().expect("instruct present");
    assert!(inst1.len() <= 260);
    assert!(inst1.contains("whispering in a hushed voice"));
    assert!(inst1.contains("speaking slowly with a deliberate pace"));
    assert!(inst1.contains("very fearful and shaky"));
    assert!(inst1.contains("trembling slightly"));
    assert_eq!(c1.meta.emphasis_words, vec!["Nadie", "oscuridad"]);
    assert!(c1
        .compile_warnings
        .iter()
        .any(|w| w.code == "reaction_unsupported"));
    assert_eq!(c1.effective_voice.ref_audio.as_deref(), Some(r"C:\refs\terror.wav"));

    // Segment 2 overrides voice_id -> animado!
    let c2 = &plan_vox.calls[1];
    assert_eq!(c2.effective_voice.ref_audio.as_deref(), Some(r"C:\refs\animado.wav"));
    assert_ne!(c1.cache_key, c2.cache_key);

    // Check OmniVoice: also ZERO SSML markup tags
    let plan_omni = compile_render_plan(&script, terror, Some(EngineId::Omnivoice), &voices);
    for call in &plan_omni.calls {
        assert!(!call.compiled_text.contains("[emphasis]"));
        assert!(!call.compiled_text.contains("[slow]"));
        assert!(!call.compiled_text.contains("[fast]"));
    }

    // Check CosyVoice3: native [breath] allowed, still zero [emphasis]/[slow]
    let plan_cosy = compile_render_plan(&script, terror, Some(EngineId::Cosyvoice3), &voices);
    assert!(plan_cosy.calls[0].compiled_text.starts_with("[breath] "));
    assert!(!plan_cosy.calls[0].compiled_text.contains("[emphasis]"));
    assert!(!plan_cosy.calls[0].compiled_text.contains("[slow]"));

    // Check IndexTTS2: 8-dim emo_vector
    let plan_idx = compile_render_plan(&script, terror, Some(EngineId::Indextts2), &voices);
    let vec1 = plan_idx.calls[0]
        .engine_controls
        .emo_vector
        .expect("afraid maps to 8-dim vector");
    // [happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]
    assert!(vec1[3] > 0.9, "afraid index 3 should be > 0.9");
}

#[test]
fn pure_rust_wav_io_and_reference_and_trailing_silence_trims() {
    let sr = 1000u32; // 1000 Hz for exact millisecond integer math in test
    // 200ms silence (0.0005 < -50dBFS=0.00316), 600ms tone (0.5), 2000ms quiet noise (0.0002)
    let mut samples = vec![0.0005f32; 200];
    samples.extend(vec![0.5f32; 600]);
    samples.extend(vec![0.0002f32; 2000]);

    // Roundtrip f32le WAV
    let bytes_f32 = encode_wav_f32le(&samples, sr);
    let dec_f32 = decode_wav_bytes_mono_f32(&bytes_f32).expect("decode f32 wav");
    assert_eq!(dec_f32.sample_rate, sr);
    assert_eq!(dec_f32.samples.len(), samples.len());
    assert!((dec_f32.samples[300] - 0.5).abs() < 1e-6);

    // Roundtrip s16le WAV
    let bytes_s16 = encode_wav_s16le(&samples, sr);
    let dec_s16 = decode_wav_bytes_mono_f32(&bytes_s16).expect("decode s16 wav");
    assert_eq!(dec_s16.sample_rate, sr);
    assert!((dec_s16.samples[300] - 0.5).abs() < 1e-3);

    // Reference trim (RMS-based): 0.03s = 30 samples pad around [200..800] -> [170..830] = 660 samples, uncapped
    let (trimmed_ref, capped) = trim_reference_samples(&samples, sr);
    assert!(!capped);
    assert_eq!(trimmed_ref.len(), 660);

    // Reference > 30s cap -> returns (30_000 samples, true)
    let long_ref = vec![0.25f32; 35_000];
    let (capped_ref, was_capped) = trim_reference_samples(&long_ref, sr);
    assert!(was_capped);
    assert_eq!(capped_ref.len(), 30_000);

    // Trailing silence trim: peak = 0.5 (-6.02 dBFS), floor = (-6.02 - 45).clamp(-70, -55) = -55 dBFS (~0.001778)
    // Last voiced sample is index 799; keep up to 800 + 0.30*1000 = 1100 samples!
    let tail_trimmed = trim_trailing_silence(&samples, sr);
    assert_eq!(tail_trimmed.len(), 1100);
}

#[test]
fn inline_audio_tags_parse_aliases_stacked_pauses_gain_and_never_leak_brackets() {
    use vs_domain::tags::{
        audio_tag_catalog, parse_tagged_script, resolve_tag, BoundaryKind, ResolvedTag,
    };

    let catalog = PlaybookCatalog::load_from_dir(&playbooks_dir()).expect("load playbooks");
    let terror = catalog.resolve("terror").unwrap();

    // 1. Rich catalog and bilingual alias resolution
    assert!(audio_tag_catalog().len() >= 18);
    assert!(matches!(
        resolve_tag("susurro"),
        Some(ResolvedTag::Acting(def)) if def.canonical == "whisper"
    ));
    assert!(matches!(
        resolve_tag("SUSPIRO"),
        Some(ResolvedTag::Acting(def)) if def.canonical == "sighs"
    ));
    assert!(matches!(
        resolve_tag("risa"),
        Some(ResolvedTag::Acting(def)) if def.canonical == "chuckles"
    ));
    assert!(matches!(
        resolve_tag("pensativo"),
        Some(ResolvedTag::Acting(def)) if def.canonical == "thoughtful"
    ));
    assert_eq!(resolve_tag("pause 600ms"), Some(ResolvedTag::PauseMs(600)));
    assert_eq!(resolve_tag("pausa 500ms"), Some(ResolvedTag::PauseMs(500)));
    assert_eq!(resolve_tag("pause 5000ms"), Some(ResolvedTag::PauseMs(3000)));

    // 2. Full expressive tagged script with inline clause switches, stacked tags,
    //    Spanish aliases, explicit [pause 600ms], unknown tag [custom_ignored], and untagged prose
    let raw = concat!(
        "[thoughtful] Hacer un pacto con el diablo parece un cuento... [suspiro] hasta que reclama lo suyo.\n\n",
        "En Santa Elena todos saben la regla: [tense] [susurro] jamás toques la ceniza. [pause 600ms] [chuckles] «Te lo compro por dos costales de sal.»\n\n",
        "[dramatic] ¡Nadie salió con vida! [unknown_tag] ¿Escuchaste eso?"
    );

    let parsed = parse_tagged_script(raw, terror, Some("warm baritone voice"), None).expect("parse tags");
    assert!(
        parsed.phrases.len() >= 6,
        "expected >= 6 phrases, got {}",
        parsed.phrases.len()
    );

    // CRITICAL INVARIANT: spoken_text MUST NEVER contain '[' or ']'
    for phrase in &parsed.phrases {
        assert!(
            !phrase.spoken_text.contains('[') && !phrase.spoken_text.contains(']'),
            "tag leaked into spoken_text: {:?}",
            phrase.spoken_text
        );
        assert!(
            phrase.compiled_instruct.chars().count() <= 260,
            "instruct must stay <= 260 chars"
        );
        assert!(
            !phrase.compiled_instruct.to_lowercase().contains("exhale sigh"),
            "must never include hallucination-inducing 'exhale sigh': {:?}",
            phrase.compiled_instruct
        );
    }

    // Phrase 0: [thoughtful] ... clause switch before [suspiro]
    let p0 = &parsed.phrases[0];
    assert_eq!(p0.tags, vec!["thoughtful"]);
    assert_eq!(p0.boundary_kind, BoundaryKind::ClauseSwitch);
    assert!(
        (160..=240).contains(&p0.pause_after_ms),
        "clause switch pause before [sighs] must be 160-240ms, got {}",
        p0.pause_after_ms
    );
    assert!(p0.compiled_instruct.contains("calm reflective tone"));
    assert!(p0.compiled_instruct.contains("warm baritone voice"));

    // Phrase 1: [suspiro] -> canonical "sighs", paragraph break after sentence
    let p1 = &parsed.phrases[1];
    assert_eq!(p1.tags, vec!["sighs"]);
    assert_eq!(p1.boundary_kind, BoundaryKind::ParagraphBreak);
    assert!(
        (580..=780).contains(&p1.pause_after_ms),
        "paragraph break pause must be 580-780ms, got {}",
        p1.pause_after_ms
    );
    assert!(p1.compiled_instruct.contains("tired quiet resigned tone"));

    // Find stacked [tense] [susurro] phrase
    let whisper_phrase = parsed
        .phrases
        .iter()
        .find(|p| p.spoken_text.contains("ceniza"))
        .expect("whisper phrase");
    assert_eq!(whisper_phrase.tags, vec!["tense", "whisper"]);
    assert!(whisper_phrase.whisper);
    assert!(whisper_phrase.intimate_eq);
    assert!((whisper_phrase.tempo_factor - 0.95).abs() < 0.005);
    assert!((whisper_phrase.gain_db - (-3.0)).abs() < 0.01);
    assert!(whisper_phrase.compiled_instruct.contains("suspenseful"));
    assert!(whisper_phrase.compiled_instruct.contains("whisper"));
    // Explicit [pause 600ms] added onto its sentence-end pause (additive, clamped 0..3000)
    assert!(
        whisper_phrase.pause_after_ms >= 600 && whisper_phrase.pause_after_ms <= 3000,
        "expected >= 600ms after [pause 600ms], got {}",
        whisper_phrase.pause_after_ms
    );

    // Find [chuckles] phrase
    let chuckle_phrase = parsed
        .phrases
        .iter()
        .find(|p| p.spoken_text.contains("costales"))
        .expect("chuckles phrase");
    assert_eq!(chuckle_phrase.tags, vec!["chuckles"]);
    assert!(chuckle_phrase.compiled_instruct.contains("light amused warm smile"));

    // Find [dramatic] phrase (+1.0 dB gain)
    let dramatic_phrase = parsed
        .phrases
        .iter()
        .find(|p| p.spoken_text.contains("Nadie salió"))
        .expect("dramatic phrase");
    assert_eq!(dramatic_phrase.tags, vec!["dramatic"]);
    assert!((dramatic_phrase.gain_db - 1.0).abs() < 0.01);

    // Last phrase must have pause_after_ms == 0 and smart question inflection
    let last = parsed.phrases.last().unwrap();
    assert_eq!(last.pause_after_ms, 0);
    assert_eq!(last.boundary_kind, BoundaryKind::EndOfScript);
    assert!(last.spoken_text.contains("¿Escuchaste eso?"));
}

#[test]
fn scene_arc_auto_tagger_directs_la_cabina_vacia_and_all_niches_coherently() {
    use vs_domain::tags::auto_tag_script_with_options;

    let catalog = PlaybookCatalog::load_from_dir(&playbooks_dir()).expect("load playbooks");

    let cabina = concat!(
        "A las tres de la mañana nadie llama a una puerta con buenas noticias. O al menos eso repetía Elena cada vez que cerraba el estudio de sonido.\n\n",
        "Aquella madrugada, el medidor de audio se encendió solo con una señal totalmente imposible: alguien estaba respirando al otro lado de la cabina completamente vacía.\n\n",
        "«No apagues la grabación todavía. Escucha bien lo que dejaste abierto.»\n\n",
        "«Qué brillante idea quedarme sola hasta tarde», dijo ella, forzando una risa seca mientras el pulso le subía al cuello.\n\n",
        "Pero al revisar la onda en pantalla, el miedo se volvió puro asombro. La grabación no estaba repitiendo su voz: estaba narrando, palabra por palabra, la historia que ella todavía no se atrevía a escribir."
    );

    let p0 = auto_tag_script_with_options(cabina, Some("auto"), &catalog, true, 0).unwrap();
    assert_eq!(p0.niche, "terror", "La cabina vacía must classify as terror, got {}", p0.niche);
    assert!(p0.tagged_text.starts_with("[thoughtful] "), "got:\n{}", p0.tagged_text);
    assert!(p0.tagged_text.contains("[tense] Aquella madrugada"), "got:\n{}", p0.tagged_text);
    assert!(p0.tagged_text.contains("[whisper] «No apagues"), "got:\n{}", p0.tagged_text);
    assert!(p0.tagged_text.contains("[sarcastic] «Qué brillante idea"), "got:\n{}", p0.tagged_text);
    assert!(p0.tagged_text.contains("[dramatic] Pero al revisar"), "got:\n{}", p0.tagged_text);
    assert!(
        p0.tagged_text.contains("[pause 400ms] [awed] La grabación"),
        "expected closing pause + [awed] twist, got:\n{}",
        p0.tagged_text
    );
    for forbidden in ["[sighs]", "[chuckles]", "[breath]", "[gasp]", "[nervous_laugh]"] {
        assert!(!p0.tagged_text.contains(forbidden), "unexpected {forbidden} in:\n{}", p0.tagged_text);
    }

    // 100% idempotent on same pass_variant
    let p0_again = auto_tag_script_with_options(&p0.tagged_text, Some("auto"), &catalog, true, 0).unwrap();
    assert_eq!(p0_again.tagged_text, p0.tagged_text);

    // Distinct coherent acting passes
    let p1 = auto_tag_script_with_options(&p0.tagged_text, Some("auto"), &catalog, true, 1).unwrap();
    let p2 = auto_tag_script_with_options(&p0.tagged_text, Some("auto"), &catalog, true, 2).unwrap();
    assert_ne!(p1.tagged_text, p0.tagged_text);
    assert_ne!(p2.tagged_text, p0.tagged_text);
    assert_ne!(p2.tagged_text, p1.tagged_text);

    // Curiosidad multi-paragraph script
    let cur = concat!(
        "¿Sabías que tu cerebro consume el 20% de toda tu energía?\n\n",
        "Los científicos descubrieron que incluso dormido, millones de neuronas siguen trabajando sin descanso.\n\n",
        "En realidad, el resultado explica por qué un sueño profundo cambia tu memoria."
    );
    let cur_res = auto_tag_script_with_options(cur, Some("auto"), &catalog, true, 0).unwrap();
    assert_eq!(cur_res.niche, "curiosidad");
    assert!(cur_res.tags_inserted >= 3, "expected full arc tags on curiosity script: {}", cur_res.tagged_text);

    // Animado multi-paragraph script
    let anim = concat!(
        "¡No vas a creer este truco épico que se volvió una locura!\n\n",
        "¡En 5 segundos explotó todo y el reto ganó un premio brutal!\n\n",
        "¡Fue literalmente el experimento más absurdo del año!"
    );
    let anim_res = auto_tag_script_with_options(anim, Some("auto"), &catalog, true, 0).unwrap();
    assert_eq!(anim_res.niche, "animado");
    assert!(anim_res.tags_inserted >= 2, "expected energetic arc tags: {}", anim_res.tagged_text);
    assert!(!anim_res.tagged_text.contains("[whisper]"));
}

#[test]
fn auto_tagger_inserts_tasteful_dramatic_beats_and_is_idempotent() {
    use vs_domain::tags::auto_tag_script;

    let catalog = PlaybookCatalog::load_from_dir(&playbooks_dir()).expect("load playbooks");

    let santa_elena = concat!(
        "Hacer un pacto con el diablo para salir de pobre parece un cuento de viejos... hasta que empieza a reclamar lo suyo.\n\n",
        "En el valle de Santa Elena todos conocen la regla de la ceiba partida por el rayo: si caminas de noche, jamás toques la ceniza de sus raíces.\n\n",
        "Mateo nunca creyó en leyendas. En lo que sí creía era en el hambre.\n\n",
        "Llevaba tres años contra una sequía que había partido su parcela como vidrio seco. Sus vacas eran puro hueso y el maíz moría antes de crecer.\n\n",
        "Del otro lado del alambre, don Germán ya había corrido los postes dos veces para robarle terreno. Cada tarde pasaba riéndose: «Qué bonito tu polvo, Mateo. Te lo compro por dos costales de sal... y todavía salgo perdiendo.»\n\n",
        "Esa noche, al ver a su esposa Lucía hervir agua con sal para engañar el estómago, Mateo agarró su sombrero y salió hacia el lindero."
    );

    let first = auto_tag_script(santa_elena, Some("auto"), &catalog).expect("auto tag");
    assert_eq!(first.niche, "terror");
    assert!(first.tagged_text.starts_with("[thoughtful] "));
    // Macro-scene director NEVER auto-injects static .wav reaction splices!
    for forbidden in ["[sighs]", "[chuckles]", "[breath]", "[gasp]", "[nervous_laugh]"] {
        assert!(
            !first.tagged_text.contains(forbidden),
            "macro auto_tag must NEVER emit static reaction tag {forbidden}: {}",
            first.tagged_text
        );
    }
    assert!(
        first.tagged_text.contains("[sarcastic]") || first.tagged_text.contains("[melancholic]") || first.tagged_text.contains("[whisper]"),
        "expected pure macro acting style tags in: {}",
        first.tagged_text
    );
    assert!(
        first.tags_inserted >= 3 && first.tags_inserted <= 6,
        "expected scene-arc tag density (3..=6 on 6-paragraph Santa Elena), got {} in:\n{}",
        first.tags_inserted,
        first.tagged_text
    );
    let tag_re = regex::Regex::new(r"\[[^\[\]]+\]").unwrap();
    for para in first.tagged_text.split("\n\n") {
        let cnt = tag_re.find_iter(para).count();
        assert!(cnt <= 1, "macro auto_tag must emit at most 1 tag per paragraph ({cnt}): {para}");
    }

    // Idempotency: running auto-tagger again on already-tagged text must NOT duplicate tags!
    let second = auto_tag_script(&first.tagged_text, Some("auto"), &catalog).expect("re-tag");
    assert_eq!(
        second.tagged_text, first.tagged_text,
        "re-running auto_tag_script must be 100% idempotent without duplicating tags"
    );
    assert_eq!(second.tags_inserted, first.tags_inserted);
}

#[test]
fn coalesce_tagged_phrases_merges_consecutive_same_tone_sentences_and_preserves_all_boundaries() {
    use vs_domain::tags::{coalesce_tagged_phrases, parse_tagged_script, BoundaryKind};

    let catalog = PlaybookCatalog::load_from_dir(&playbooks_dir()).expect("load playbooks");
    let terror = catalog.resolve("terror").unwrap();

    // 10-sentence multi-paragraph story with 3 acting tags:
    // Para 1 (3 sents): [thoughtful] S1. S2. S3. -> S1 stays tagged, S2+S3 coalesce into 1! (2 phrases)
    // Para 2 (4 sents): S4. S5. S6. [whisper] S7. -> S4+S5+S6 coalesce into 1, [whisper] S7 stays separate! (2 phrases)
    // Para 3 (3 sents): S8. S9. [dramatic] S10. -> S8+S9 coalesce into 1, [dramatic] S10 stays separate! (2 phrases)
    // Total: 10 sentences -> <= 6 cohesive phrases!
    let story_10 = concat!(
        "[thoughtful] El pueblo dormía bajo la niebla. Las ventanas estaban cerradas. Nadie caminaba por la plaza.\n\n",
        "Mateo revisó el candado del portón. El frío cortaba el aire de la noche. Las hojas crujían bajo sus botas. [whisper] Algo respiraba detrás del muro.\n\n",
        "Tomó la linterna con mano firme. El haz iluminó la tierra mojada. [dramatic] La puerta del sótano estaba abierta."
    );

    let parsed = parse_tagged_script(story_10, terror, None, None).expect("parse 10-sentence story");
    assert!(
        parsed.phrases.len() <= 6,
        "expected 10 sentences to coalesce into <= 6 phrases, got {}: {:#?}",
        parsed.phrases.len(),
        parsed
            .phrases
            .iter()
            .map(|p| (&p.index, &p.tags, &p.spoken_text))
            .collect::<Vec<_>>()
    );

    // Re-numbered 1..=len cleanly and zero bracket leakage
    for (i, p) in parsed.phrases.iter().enumerate() {
        assert_eq!(p.index, i + 1);
        assert!(!p.spoken_text.contains('[') && !p.spoken_text.contains(']'));
        assert!(p.spoken_text.chars().count() <= 260);
    }

    // All 3 acting tag boundaries preserved!
    assert_eq!(parsed.phrases[0].tags, vec!["thoughtful"]);
    assert!(parsed
        .phrases
        .iter()
        .any(|p| p.tags == vec!["whisper"] && p.spoken_text.contains("detrás del muro")));
    assert!(parsed
        .phrases
        .iter()
        .any(|p| p.tags == vec!["dramatic"] && p.spoken_text.contains("sótano estaba abierta")));

    // Explicit [pause 700ms] MUST NEVER be merged across!
    let with_pause = "Primera frase corta. [pause 700ms] Segunda frase corta. Tercera frase corta.";
    let parsed_pause = parse_tagged_script(with_pause, terror, None, None).expect("parse pause script");
    assert_eq!(
        parsed_pause.phrases.len(),
        2,
        "Primera must NOT merge across [pause 700ms], while Segunda+Tercera merge into phrase 2: {:#?}",
        parsed_pause.phrases
    );
    assert!(parsed_pause.phrases[0].has_explicit_pause);
    assert!(parsed_pause.phrases[0].pause_after_ms >= 700);
    assert!(parsed_pause.phrases[1].spoken_text.contains("Segunda"));
    assert!(parsed_pause.phrases[1].spoken_text.contains("Tercera"));

    // Paragraph breaks and ClauseSwitch MUST NEVER be merged across!
    let with_breaks = "Párrafo uno corto.\n\nPárrafo dos corto... [sighs] remate corto.";
    let parsed_breaks = parse_tagged_script(with_breaks, terror, None, None).expect("parse breaks");
    assert_eq!(parsed_breaks.phrases.len(), 3);
    assert_eq!(parsed_breaks.phrases[0].boundary_kind, BoundaryKind::ParagraphBreak);
    assert_eq!(parsed_breaks.phrases[1].boundary_kind, BoundaryKind::ClauseSwitch);

    // Direct call to coalesce_tagged_phrases respects max_chars ceiling
    let re_coalesced = coalesce_tagged_phrases(parsed.phrases.clone(), 120);
    assert_eq!(re_coalesced.len(), parsed.phrases.len());
}

#[test]
fn regional_accents_catalog_and_phrase_instruct_injection() {
    use vs_domain::tags::{accent_catalog, parse_tagged_script, resolve_accent};

    let catalog = PlaybookCatalog::load_from_dir(&playbooks_dir()).expect("load playbooks");
    let terror = catalog.resolve("terror").unwrap();

    // 1. All 6 regional accent presets present
    let accents = accent_catalog();
    assert_eq!(accents.len(), 6);
    let ids: Vec<&str> = accents.iter().map(|a| a.id).collect();
    assert_eq!(ids, vec!["auto", "es-MX", "es-419", "es-CO", "es-AR", "es-ES"]);

    // Case-insensitive resolution
    assert_eq!(resolve_accent(Some("es-mx")).unwrap().id, "es-MX");
    assert_eq!(resolve_accent(Some("ES-AR")).unwrap().id, "es-AR");
    assert_eq!(resolve_accent(Some("auto")).unwrap().id, "auto");
    assert!(resolve_accent(Some("auto")).unwrap().instruct_en.is_empty());

    // 2. Each regional accent prepends its authentic instruct_en to compiled_instruct (<= 260 chars)
    let sample = "[thoughtful] En el valle nadie duerme esta noche.";
    let expected = [
        ("es-MX", "Mexican Spanish accent"),
        ("es-419", "neutral Latin American Spanish"),
        ("es-CO", "Colombian Spanish accent"),
        ("es-AR", "Argentinian Rioplatense Spanish"),
        ("es-ES", "Peninsular Castilian Spanish"),
    ];

    let parsed_auto = parse_tagged_script(sample, terror, None, Some("auto")).expect("auto accent");
    let parsed_none = parse_tagged_script(sample, terror, None, None).expect("none accent");
    assert_eq!(
        parsed_auto.phrases[0].compiled_instruct,
        parsed_none.phrases[0].compiled_instruct
    );

    for (code, needle) in expected {
        let parsed = parse_tagged_script(sample, terror, None, Some(code)).expect("parse accent");
        let inst = &parsed.phrases[0].compiled_instruct;
        assert!(
            inst.starts_with(resolve_accent(Some(code)).unwrap().instruct_en),
            "accent {code} must be prepended cleanly at front of compiled_instruct, got: {inst}"
        );
        assert!(
            inst.contains(needle),
            "accent {code} missing '{needle}' in: {inst}"
        );
        assert!(inst.chars().count() <= 260);
    }
}

#[test]
fn anti_hallucination_instructs_voxcpm2_continuation_lock_and_per_phrase_tempo_eq() {
    use vs_domain::tags::{audio_tag_catalog, parse_tagged_script};

    let catalog = PlaybookCatalog::load_from_dir(&playbooks_dir()).expect("load playbooks");
    let terror = catalog.resolve("terror").unwrap();

    // 1. Every AudioTagDef.instruct_en must be concise (3-6 words) and NEVER mention "exhale sigh"
    for def in audio_tag_catalog() {
        let lower = def.instruct_en.to_lowercase();
        assert!(
            !lower.contains("exhale sigh") && !lower.contains("exhale") && !lower.contains("intake of breath"),
            "tag '{}' has hallucination-prone non-speech cue: {:?}",
            def.canonical,
            def.instruct_en
        );
        if !def.instruct_en.is_empty() {
            let word_count = def.instruct_en.split_whitespace().count();
            assert!(
                (3..=6).contains(&word_count),
                "tag '{}' instruct_en must be 3-6 crisp words, got {} ({:?})",
                def.canonical,
                word_count,
                def.instruct_en
            );
        }
    }

    // 2. Untagged narrative phrases with auto accent MUST have empty compiled_instruct ("")
    //    so VoxCPM2 activates true continuation mode (locking speaker identity without drift!)
    let untagged_story = "Mateo nunca creyó en leyendas.\n\nLlevaba tres años contra una sequía feroz.";
    let parsed_auto = parse_tagged_script(untagged_story, terror, None, Some("auto")).unwrap();
    for p in &parsed_auto.phrases {
        assert!(
            p.compiled_instruct.is_empty(),
            "untagged phrase with auto accent must have empty compiled_instruct for continuation lock, got: {:?}",
            p.compiled_instruct
        );
        assert!((p.tempo_factor - 1.0).abs() < 0.001);
        assert!(!p.intimate_eq);
    }

    // Untagged phrase with explicit es-MX accent still carries Mexican Spanish accent cue
    let parsed_mx = parse_tagged_script(untagged_story, terror, None, Some("es-MX")).unwrap();
    assert!(parsed_mx.phrases[0].compiled_instruct.contains("Mexican Spanish"));

    // 3. Per-phrase tempo_factor & intimate_eq for Qwen3-TTS + FFmpeg expressive dynamics
    let dynamics_script = concat!(
        "[slow] Paso lento en la oscuridad.\n\n",
        "[fast] Corre antes de que cierre la puerta.\n\n",
        "[whisper] No digas una sola palabra.\n\n",
        "[softly] Todo estará bien mañana.\n\n",
        "[urgent] ¡Sal de ahí ahora mismo!\n\n",
        "[excited] ¡Lo logramos al primer intento!\n\n",
        "Narración normal sin etiquetas."
    );
    let dyn_parsed = parse_tagged_script(dynamics_script, terror, None, Some("auto")).unwrap();
    assert_eq!(dyn_parsed.phrases.len(), 7);
    assert!((dyn_parsed.phrases[0].tempo_factor - 0.90).abs() < 0.005);
    assert!(!dyn_parsed.phrases[0].intimate_eq);

    assert!((dyn_parsed.phrases[1].tempo_factor - 1.09).abs() < 0.005);
    assert!(!dyn_parsed.phrases[1].intimate_eq);

    assert!((dyn_parsed.phrases[2].tempo_factor - 0.95).abs() < 0.005);
    assert!(dyn_parsed.phrases[2].intimate_eq);

    assert!((dyn_parsed.phrases[3].tempo_factor - 0.96).abs() < 0.005);
    assert!(dyn_parsed.phrases[3].intimate_eq);

    assert!((dyn_parsed.phrases[4].tempo_factor - 1.07).abs() < 0.005);
    assert!((dyn_parsed.phrases[5].tempo_factor - 1.06).abs() < 0.005);

    assert!((dyn_parsed.phrases[6].tempo_factor - 1.0).abs() < 0.005);
    assert!(!dyn_parsed.phrases[6].intimate_eq);
    assert!(dyn_parsed.phrases[6].compiled_instruct.is_empty());

    // 4. EngineId supports Qwen3Tts alias resolution
    assert_eq!(EngineId::resolve_alias("qwen3_tts"), Some(EngineId::Qwen3Tts));
    assert_eq!(EngineId::resolve_alias("qwen3"), Some(EngineId::Qwen3Tts));
    assert_eq!(EngineId::Qwen3Tts.as_str(), "qwen3_tts");
}

#[test]
fn tagged_phrase_style_bucket_and_reaction_sound_mapping_and_coalesce_guard() {
    use vs_domain::ports::{MasterSegmentInput, VoiceProfileRecord, VoiceStyleClip};
    use vs_domain::tags::{coalesce_tagged_phrases, parse_tagged_script};

    let catalog = PlaybookCatalog::load_from_dir(&playbooks_dir()).expect("load playbooks");
    let terror = catalog.resolve("terror").unwrap();

    let script = concat!(
        "[thoughtful] Apertura reflexiva.\n\n",
        "[sighs] Suspiro resignado.\n\n",
        "[whisper] Secreto al oido.\n\n",
        "[softly] Tono suave.\n\n",
        "[awed] Asombro contenido.\n\n",
        "[chuckles] Risa complice.\n\n",
        "[sarcastic] Ironia mordaz.\n\n",
        "[excited] Energia pura.\n\n",
        "[warm] Calidez cercana.\n\n",
        "[tense] Suspenso creciente.\n\n",
        "[dramatic] Remate epico.\n\n",
        "[menacing] Sombra oscura.\n\n",
        "[urgent] Corre ya.\n\n",
        "[surprised] Que fue eso.\n\n",
        "[breath] Respira hondo antes de abrir.\n\n",
        "[tense] [whisper] Susurro tenso prioritario.\n\n",
        "Narracion base sin etiquetas."
    );

    let parsed = parse_tagged_script(script, terror, None, Some("auto")).unwrap();
    let expected: &[(&str, Option<&str>)] = &[
        ("default", None),         // thoughtful
        ("default", Some("sigh")), // sighs
        ("whisper", None),         // whisper
        ("whisper", None),         // softly
        ("whisper", None),         // awed
        ("amused", Some("chuckle")), // chuckles
        ("amused", None),          // sarcastic
        ("amused", None),          // excited
        ("amused", None),          // warm
        ("dramatic", None),        // tense
        ("dramatic", None),        // dramatic
        ("dramatic", None),        // menacing
        ("dramatic", None),        // urgent
        ("dramatic", None),        // surprised
        ("dramatic", Some("breath")), // breath
        ("whisper", None),            // stacked [tense] [whisper] -> whisper wins
        ("default", None),            // untagged
    ];

    assert_eq!(parsed.phrases.len(), expected.len());
    for (idx, (phrase, (exp_style, exp_react))) in
        parsed.phrases.iter().zip(expected.iter()).enumerate()
    {
        assert_eq!(
            phrase.style_bucket(),
            *exp_style,
            "phrase #{idx} ({:?}) style_bucket mismatch",
            phrase.tags
        );
        assert_eq!(
            phrase.reaction_sound(),
            *exp_react,
            "phrase #{idx} ({:?}) reaction_sound mismatch",
            phrase.tags
        );
    }

    // Coalesce MUST NEVER merge across different style_bucket() or when next has reaction_sound()
    let mut p_sigh_1 = parsed.phrases[1].clone();
    p_sigh_1.boundary_kind = vs_domain::tags::BoundaryKind::SentenceEnd;
    p_sigh_1.has_explicit_pause = false;
    let p_sigh_2 = p_sigh_1.clone();
    let coalesced_sighs = coalesce_tagged_phrases(vec![p_sigh_1, p_sigh_2], 260);
    assert_eq!(
        coalesced_sighs.len(),
        2,
        "must never coalesce when next.reaction_sound().is_some()"
    );

    // Backward-compatible serde defaults on VoiceProfileRecord & MasterSegmentInput
    let legacy_voice_json = r#"{
        "id": "v1",
        "name": "Voz",
        "source": "custom",
        "ref_audio_path": "v1.wav",
        "ref_text": null,
        "description": null,
        "instruct": null,
        "language": "es-MX",
        "seed": null,
        "created_at": "2026-01-01T00:00:00Z"
    }"#;
    let v: VoiceProfileRecord = serde_json::from_str(legacy_voice_json).unwrap();
    assert!(v.styles.is_empty());
    assert!(v.reactions.is_empty());

    let clip = VoiceStyleClip {
        wav_path: "style_whisper.wav".into(),
        ref_text: "Si caminas de noche.".into(),
    };
    assert_eq!(clip.wav_path, "style_whisper.wav");

    let legacy_seg_json = r#"{
        "id": 1,
        "wav_path": "a.wav",
        "text": "Hola",
        "pause_after_ms": 200,
        "emotion": "calm",
        "pace": "normal",
        "whisper": false,
        "emphasis_words": [],
        "speaker": null,
        "voice_id": null
    }"#;
    let seg: MasterSegmentInput = serde_json::from_str(legacy_seg_json).unwrap();
    assert!(seg.pre_reaction_wav.is_none());
}

fn extract_spoken_words_lower(text: &str) -> Vec<String> {
    let tag_re = regex::Regex::new(r"\[[^\[\]]{1,64}\]").unwrap();
    let without_tags = tag_re.replace_all(text, " ");
    let word_re = regex::Regex::new(r"[\p{L}\d]+").unwrap();
    word_re
        .find_iter(&without_tags)
        .map(|m| m.as_str().to_lowercase())
        .collect()
}

#[test]
fn spanish_punctuation_polisher_fixes_all_prosodic_rules_and_never_drops_or_invents_words() {
    use vs_domain::punctuation::polish_spanish_script;

    // 1. Tag preservation & spacing around tags
    let t1 = polish_spanish_script("viejos...[sighs]hasta que [whisper]   si caminas.");
    assert_eq!(
        t1.polished_text,
        "Viejos... [sighs] hasta que [whisper] si caminas."
    );
    assert_eq!(
        extract_spoken_words_lower("viejos...[sighs]hasta que [whisper]   si caminas."),
        extract_spoken_words_lower(&t1.polished_text)
    );

    // 2. Line breaks & whitespace normalization
    let t2 = polish_spanish_script("  hola\t\tmundo. \r\n\r\n\r\n\r\n  segunda   linea  ");
    assert_eq!(t2.polished_text, "Hola mundo.\n\nSegunda linea.");

    // 3. Ellipses normalization (…, .., ...., . . ., glued & spaced)
    let t3 = polish_spanish_script(
        "Cuento de viejos…hasta que llega. Algo paso . . . nadie miro. Silencio....ahora si..listo.",
    );
    assert_eq!(
        t3.polished_text,
        "Cuento de viejos... hasta que llega. Algo paso... nadie miro. Silencio... ahora si... listo."
    );

    // 4. Glued punctuation fixed WITHOUT breaking decimals (3.5, 1.200, 1,5) or times (3:00, 02:30)
    let t4 = polish_spanish_script(
        "A las 3:00 y 02:30 pago 3.5 euros o 1.200 pesos y 1,5 litros.Siguiente frase,Mateo,te digo:si funciona !",
    );
    assert_eq!(
        t4.polished_text,
        "A las 3:00 y 02:30 pago 3.5 euros o 1.200 pesos y 1,5 litros. Siguiente frase, Mateo, te digo: ¡si funciona!"
    );
    let t4_time_q = polish_spanish_script("A las 3:00 llego alguien?");
    assert_eq!(t4_time_q.polished_text, "¿A las 3:00 llego alguien?");

    // 5. Spanish opening ¿ and ¡ restoration (and never duplicating!)
    let t5a = polish_spanish_script("[chuckles] De verdad crees que eso funciona?");
    assert_eq!(
        t5a.polished_text,
        "[chuckles] ¿De verdad crees que eso funciona?"
    );
    let t5b = polish_spanish_script("Corre ahora mismo!");
    assert_eq!(t5b.polished_text, "¡Corre ahora mismo!");
    let t5c = polish_spanish_script("¿Ya tiene apertura? ¡Y esta tambien!");
    assert_eq!(t5c.polished_text, "¿Ya tiene apertura? ¡Y esta tambien!");
    let t5d = polish_spanish_script("El Dr. Perez cobro 3.5 pesos por la puerta?");
    assert_eq!(
        t5d.polished_text,
        "¿El Dr. Perez cobro 3.5 pesos por la puerta?"
    );
    let t5e = polish_spanish_script("Mateo dijo: «Que haces aqui?»");
    assert_eq!(t5e.polished_text, "Mateo dijo: «¿Que haces aqui?»");
    let t5f = polish_spanish_script(
        "Don German paso riendose: «de verdad crees que eso funciona?» corre ahora mismo!",
    );
    assert_eq!(
        t5f.polished_text,
        "Don German paso riendose: «¿de verdad crees que eso funciona?» ¡Corre ahora mismo!"
    );

    // 6. Smart capitalization: capitalize after . ! ? / paragraph start / tag, NOT after ... or :
    let t6 = polish_spanish_script(
        "[thoughtful] hacer un pacto... [sighs] hasta que reclama. por el rayo: [whisper] si caminas de noche. [dramatic] nadie salio",
    );
    assert_eq!(
        t6.polished_text,
        "[thoughtful] Hacer un pacto... [sighs] hasta que reclama. Por el rayo: [whisper] si caminas de noche. [dramatic] Nadie salio."
    );

    // 7. Prosodic breath comma on long (> 20 words) breath-starved sentence before contrast pivot
    let long_raw = "Mateo camino toda la noche por el sendero oscuro del valle buscando alguna senal de agua para su familia pero el viento solo traia ceniza caliente desde el norte.";
    let t7 = polish_spanish_script(long_raw);
    assert!(
        t7.polished_text.contains("familia, pero el viento"),
        "expected breath comma before 'pero', got: {}",
        t7.polished_text
    );
    assert_eq!(
        extract_spoken_words_lower(long_raw),
        extract_spoken_words_lower(&t7.polished_text)
    );

    // Short sentence (< 20 words) must NOT get forced breath comma
    let short_raw = "Mateo busco agua en el valle pero no encontro nada.";
    let t7_short = polish_spanish_script(short_raw);
    assert_eq!(t7_short.polished_text, short_raw);

    // 8. Terminal punctuation added on bare letter/digit, NOT when ending on » or " or !
    let t8 = polish_spanish_script("Primera linea sin punto\n\n«Con comillas»\n\nYa termina en 1998");
    assert_eq!(
        t8.polished_text,
        "Primera linea sin punto.\n\n«Con comillas»\n\nYa termina en 1998."
    );

    // 9. Full messy script: strict word preservation + idempotency + non-empty changes_applied
    let messy = concat!(
        "  hacer un pacto con el diablo para salir de pobre parece un cuento de viejos...hasta que empieza a reclamar lo suyo  \r\n\r\n\r\n",
        "en el valle de Santa Elena a las 3:00 todos saben la regla:si caminas de noche,jamas toques la ceniza\r\n",
        "de verdad crees que eso funciona? corre ahora mismo!  "
    );
    let polished_1 = polish_spanish_script(messy);
    assert!(!polished_1.changes_applied.is_empty());
    assert_eq!(
        extract_spoken_words_lower(messy),
        extract_spoken_words_lower(&polished_1.polished_text),
        "HARD INVARIANT violated: spoken words changed!\nRAW: {messy}\nPOLISHED: {}",
        polished_1.polished_text
    );
    let polished_2 = polish_spanish_script(&polished_1.polished_text);
    assert_eq!(
        polished_2.polished_text, polished_1.polished_text,
        "polish_spanish_script must be 100% idempotent"
    );
    assert!(
        polished_2.changes_applied.is_empty(),
        "second polish pass should report zero changes, got {:?}",
        polished_2.changes_applied
    );
}

#[test]
fn expanded_28_audio_tags_catalog_aliases_buckets_reactions_and_smarter_autotag() {
    use vs_domain::tags::{
        audio_tag_catalog, auto_tag_script_with_options, parse_tagged_script, resolve_tag,
        ResolvedTag, TagCategory,
    };

    let catalog = PlaybookCatalog::load_from_dir(&playbooks_dir()).expect("load playbooks");
    let terror = catalog.resolve("terror").unwrap();

    // 1. Exactly 28+ curated tags across 4 clean categories (14 + 4 + 5 + 5 = 28)
    let tags = audio_tag_catalog();
    assert!(
        tags.len() >= 28,
        "expected >= 28 curated audio tags, got {}",
        tags.len()
    );
    let count_cat = |c: TagCategory| tags.iter().filter(|t| t.category == c).count();
    assert_eq!(count_cat(TagCategory::Acting), 14);
    assert_eq!(count_cat(TagCategory::Intimacy), 4);
    assert_eq!(count_cat(TagCategory::Reaction), 5);
    assert_eq!(count_cat(TagCategory::Pacing), 5);

    for def in tags {
        assert!(!def.label_es.is_empty());
        assert!(!def.description_es.is_empty());
        assert!(!def.example_token.is_empty());
        assert!(
            matches!(def.style_bucket, "default" | "whisper" | "dramatic" | "amused"),
            "invalid style_bucket '{}' on {}",
            def.style_bucket,
            def.canonical
        );
        assert!(
            (0.85..=1.15).contains(&def.tempo_factor),
            "tempo_factor out of bounds on {}",
            def.canonical
        );
    }

    // 2. Bilingual resolution of ALL new tags & pause shortcuts
    assert_eq!(resolve_tag("pause_short"), Some(ResolvedTag::PauseMs(300)));
    assert_eq!(resolve_tag("pausacorta"), Some(ResolvedTag::PauseMs(300)));
    assert_eq!(resolve_tag("beatcorto"), Some(ResolvedTag::PauseMs(300)));
    assert_eq!(resolve_tag("pause"), Some(ResolvedTag::PauseMs(600)));
    assert_eq!(resolve_tag("pause_long"), Some(ResolvedTag::PauseMs(1000)));
    assert_eq!(resolve_tag("pausalarga"), Some(ResolvedTag::PauseMs(1000)));
    assert_eq!(
        resolve_tag("silenciodramatico"),
        Some(ResolvedTag::PauseMs(1000))
    );

    let alias_checks = [
        ("enojado", "angry"),
        ("furioso", "angry"),
        ("triste", "sad"),
        ("afligido", "sad"),
        ("curioso", "curious"),
        ("locutor", "confident"),
        ("comercial", "confident"),
        ("intimo", "intimate"),
        ("confidencial", "intimate"),
        ("risanerviosa", "nervous_laugh"),
        ("jadeo", "gasp"),
        ("sobresalto", "gasp"),
        ("susto", "gasp"),
        ("escalofrio", "menacing"),
        ("cinico", "sarcastic"),
        ("euforico", "excited"),
        ("bajito", "whisper"),
        ("delicado", "softly"),
        ("maravillado", "awed"),
    ];
    for (alias, expected_canonical) in alias_checks {
        assert!(
            matches!(resolve_tag(alias), Some(ResolvedTag::Acting(d)) if d.canonical == expected_canonical),
            "alias '{alias}' should resolve to '{expected_canonical}', got {:?}",
            resolve_tag(alias)
        );
    }

    // 3. New tags map to exact style_bucket & reaction_sound on TaggedPhrase
    let new_tags_script = concat!(
        "[angry] Sal de aqui ahora mismo.\n\n",
        "[sad] Nadie volvio a ver su casa.\n\n",
        "[curious] Sabias lo que ocurre bajo el hielo?\n\n",
        "[confident] Esta es la historia definitiva.\n\n",
        "[intimate] Escuchame muy cerca del oido.\n\n",
        "[nervous_laugh] Seguro que solo fue el viento.\n\n",
        "[gasp] La sombra estaba detras de la puerta."
    );
    let parsed_new = parse_tagged_script(new_tags_script, terror, None, Some("auto")).unwrap();
    let expected_new: &[(&str, Option<&str>, f32, f32)] = &[
        ("dramatic", None, 1.04, 1.2),
        ("default", None, 0.92, -1.4),
        ("default", None, 1.01, 0.2),
        ("dramatic", None, 1.00, 0.6),
        ("whisper", None, 0.94, -1.4),
        ("amused", Some("chuckle"), 1.04, 0.0),
        ("dramatic", Some("breath"), 1.03, 0.8),
    ];
    assert_eq!(parsed_new.phrases.len(), expected_new.len());
    for (p, &(bucket, react, tempo, gain)) in parsed_new.phrases.iter().zip(expected_new.iter()) {
        assert_eq!(p.style_bucket(), bucket, "bucket for {:?}", p.tags);
        assert_eq!(p.reaction_sound(), react, "reaction for {:?}", p.tags);
        assert!((p.tempo_factor - tempo).abs() < 0.005, "tempo for {:?}", p.tags);
        assert!((p.gain_db - gain).abs() < 0.05, "gain for {:?}", p.tags);
    }

    // [amused] and [divertido] must resolve cleanly to canonical "warm" -> style_bucket "amused" (no reaction SFX)
    let amused_parsed = parse_tagged_script(
        "[amused] Qué buena historia.\n\n[divertido] Y nadie lo vio venir.",
        terror,
        None,
        Some("auto"),
    )
    .unwrap();
    assert_eq!(amused_parsed.phrases.len(), 2);
    for p in &amused_parsed.phrases {
        assert_eq!(p.tags, vec!["warm".to_string()]);
        assert_eq!(p.style_bucket(), "amused");
        assert_eq!(p.reaction_sound(), None);
        assert!((p.tempo_factor - 1.0).abs() < 0.001);
    }

    // 4. Smarter macro auto_tag_script polishes raw Spanish punctuation FIRST, skips time 3:00,
    //    inserts pure acting tags with max 1 per paragraph & >=3-sentence cooldown, and NEVER injects static .wav reactions
    let messy_story = concat!(
        "hacer un pacto con el diablo parece un cuento de viejos...hasta que empieza a reclamar lo suyo\n\n",
        "Mateo camino por la parcela seca mirando las nubes grises. Sus vacas apenas se sostenian en pie.\n\n",
        "Si.\n\n",
        "En Santa Elena a las 3:00 todos saben la regla:si caminas de noche,jamas toques la ceniza\n\n",
        "Don German paso riendose: «De verdad crees que eso funciona?»\n\n",
        "Esa noche,el viento azoto la ventana y Mateo escucho pasos detras de la puerta"
    );
    let tagged =
        auto_tag_script_with_options(messy_story, Some("terror"), &catalog, true, 0).unwrap();
    assert!(!tagged.polish_changes.is_empty(), "expected polish_changes to be reported");
    assert!(
        tagged.tagged_text.contains("3:00 todos saben la regla: [whisper] si caminas"),
        "colon detector must skip time 3:00 and tag after 'regla:' once cooldown allows: {}",
        tagged.tagged_text
    );
    assert!(
        tagged.tagged_text.contains("¿De verdad crees que eso funciona?"),
        "expected Spanish opening ¿ restored by auto_tag polish: {}",
        tagged.tagged_text
    );
    for forbidden in ["[sighs]", "[chuckles]", "[breath]", "[gasp]", "[nervous_laugh]"] {
        assert!(
            !tagged.tagged_text.contains(forbidden),
            "macro auto_tag must NEVER emit {forbidden}: {}",
            tagged.tagged_text
        );
    }
    // Anti-spam: 1-word stub "Si." must NOT be tagged, and max 1 tag per paragraph
    let tag_re = regex::Regex::new(r"\[[^\[\]]+\]").unwrap();
    for para in tagged.tagged_text.split("\n\n") {
        let count = tag_re.find_iter(para).count();
        assert!(
            count <= 1,
            "paragraph exceeded max 1 tag ({count}): {para}"
        );
        if para.trim() == "Si." {
            assert_eq!(count, 0, "short stub 'Si.' must never be tagged");
        }
    }

    // polish=false preserves raw punctuation untouched (no ¿ injected)
    let raw_unpolished = auto_tag_script_with_options(
        "De verdad crees que eso funciona?",
        Some("terror"),
        &catalog,
        false,
        0,
    )
    .unwrap();
    assert!(raw_unpolished.polish_changes.is_empty());
    assert!(!raw_unpolished.tagged_text.contains('¿'));
}

#[test]
fn auto_tagger_rereads_and_produces_distinct_coherent_acting_passes_and_coalesce_300() {
    use vs_domain::tags::{auto_tag_script_with_options, parse_tagged_script};

    let catalog = PlaybookCatalog::load_from_dir(&playbooks_dir()).expect("load playbooks");
    let terror = catalog.resolve("terror").unwrap();

    let santa_elena = concat!(
        "Hacer un pacto con el diablo para salir de pobre parece un cuento de viejos... hasta que empieza a reclamar lo suyo.\n\n",
        "En el valle de Santa Elena todos conocen la regla de la ceiba partida por el rayo: si caminas de noche, jamás toques la ceniza de sus raíces.\n\n",
        "Mateo nunca creyó en leyendas. En lo que sí creía era en el hambre.\n\n",
        "Del otro lado del alambre, don Germán ya había corrido los postes dos veces para robarle terreno. Cada tarde pasaba riéndose: «Qué bonito tu polvo, Mateo. Te lo compro por dos costales de sal... y todavía salgo perdiendo.»\n\n",
        "Esa noche, al ver a su esposa Lucía hervir agua con sal para engañar el estómago, Mateo agarró su sombrero y salió hacia el lindero."
    );

    let pass0 =
        auto_tag_script_with_options(santa_elena, Some("terror"), &catalog, true, 0).unwrap();
    assert_eq!(pass0.pass_variant, 0);
    assert_eq!(pass0.pass_label, "Equilibrado");
    assert!(
        pass0
            .tagged_text
            .contains("regla de la ceiba partida por el rayo: [whisper] si caminas de noche"),
        "Pass 0 must ALWAYS guarantee whisper warning after colon: {}",
        pass0.tagged_text
    );
    assert!(
        pass0
            .tagged_text
            .contains("Cada tarde pasaba riéndose: [sarcastic] «Qué bonito tu polvo, Mateo"),
        "Pass 0 must ALWAYS guarantee [sarcastic] right after ':' before mocking quote: {}",
        pass0.tagged_text
    );

    // Unquoted mocking sentence MUST also receive [sarcastic] even after earlier paragraph tags
    let unquoted_mock = concat!(
        "En el archivo municipal de Zacatecas existe un cuaderno negro que nadie se atreve a firmar.\n\n",
        "El velador siempre se reía de esas historias y decía que eran puras mentiras de pueblo."
    );
    let unquoted_res =
        auto_tag_script_with_options(unquoted_mock, Some("terror"), &catalog, true, 0).unwrap();
    assert!(
        unquoted_res
            .tagged_text
            .contains("[sarcastic] El velador siempre se reía"),
        "unquoted mocking cue must ALWAYS get [sarcastic]: {}",
        unquoted_res.tagged_text
    );

    // Pass 1 re-reads Pass 0's ALREADY-TAGGED output, strips old tags, applies Cinematográfico!
    let pass1 =
        auto_tag_script_with_options(&pass0.tagged_text, Some("terror"), &catalog, true, 1)
            .unwrap();
    assert_eq!(pass1.pass_variant, 1);
    assert_eq!(pass1.pass_label, "Cinematográfico");
    assert_ne!(
        pass1.tagged_text, pass0.tagged_text,
        "Pass 1 (Cinematográfico) must produce a distinct acting pass from Pass 0"
    );
    assert!(
        pass1.tagged_text.contains("[pause 600ms]")
            || pass1.tagged_text.contains("[dramatic]")
            || pass1.tagged_text.contains("[menacing]")
            || pass1.tagged_text.contains("[tense]"),
        "Pass 1 must include intense cinematic tags: {}",
        pass1.tagged_text
    );

    // Pass 2 re-reads Pass 1's ALREADY-TAGGED output, strips old tags, applies Íntimo!
    let pass2 =
        auto_tag_script_with_options(&pass1.tagged_text, Some("terror"), &catalog, true, 2)
            .unwrap();
    assert_eq!(pass2.pass_variant, 2);
    assert_eq!(pass2.pass_label, "Íntimo");
    assert_ne!(pass2.tagged_text, pass0.tagged_text);
    assert_ne!(pass2.tagged_text, pass1.tagged_text);
    assert!(
        pass2.tagged_text.contains("[intimate]")
            || pass2.tagged_text.contains("[softly]")
            || pass2.tagged_text.contains("[slow]")
            || pass2.tagged_text.contains("[whisper]"),
        "Pass 2 must include intimate atmospheric tags: {}",
        pass2.tagged_text
    );

    // Cycling back to Pass 0 on Pass 2's output reproduces Pass 0 identically (zero stale/duplicated tags!)
    let pass0_again =
        auto_tag_script_with_options(&pass2.tagged_text, Some("terror"), &catalog, true, 0)
            .unwrap();
    assert_eq!(
        pass0_again.tagged_text, pass0.tagged_text,
        "cycling back to pass 0 must strip all previous pass tags cleanly"
    );

    // Spoken words 100% preserved across all 3 passes, ZERO reaction SFX tags, and <= 1 tag per paragraph
    let base_words = extract_spoken_words_lower(santa_elena);
    let tag_re = regex::Regex::new(r"\[[^\[\]]+\]").unwrap();
    for res in [&pass0, &pass1, &pass2] {
        assert_eq!(
            extract_spoken_words_lower(&res.tagged_text),
            base_words,
            "pass {} altered spoken words!",
            res.pass_label
        );
        for forbidden in ["[sighs]", "[chuckles]", "[breath]", "[gasp]", "[nervous_laugh]"] {
            assert!(
                !res.tagged_text.contains(forbidden),
                "pass {} must never emit static reaction tag {forbidden}: {}",
                res.pass_label,
                res.tagged_text
            );
        }
        for para in res.tagged_text.split("\n\n") {
            let cnt = tag_re.find_iter(para).count();
            assert!(
                cnt <= 1,
                "pass {} exceeded 1 tag in paragraph ({cnt}): {para}",
                res.pass_label
            );
        }
    }

    // Coalesce target max_chars = 300: two ~140-char unmarked narrative sentences (~282 chars) coalesce into 1 block!
    let s1 = "Mateo caminó durante varias horas por el sendero polvoriento del valle observando las nubes grises que se acumulaban sobre la sierra lejana.";
    let s2 = "El viento nocturno arrastraba olor a ceniza tibia mientras los perros del caserío vecino ladraban sin descanso hacia el lindero oscuro.";
    let combined = format!("{s1} {s2}");
    assert!(
        combined.chars().count() > 260 && combined.chars().count() <= 300,
        "test fixture length should be in (260, 300], got {}",
        combined.chars().count()
    );
    let parsed = parse_tagged_script(&combined, terror, None, None).unwrap();
    assert_eq!(
        parsed.phrases.len(),
        1,
        "two same-tone sentences totaling {} chars (<= 300) should coalesce into 1 smooth block",
        combined.chars().count()
    );
}

#[test]
fn trim_speech_edges_rms_trims_lead_and_tail_ignores_clicks_and_ramps_edges() {
    use vs_domain::audio_prep::trim_speech_edges_rms;

    let sr = 24_000u32;
    let lead_n = (0.600 * sr as f32) as usize;
    let speech_n = (0.800 * sr as f32) as usize;
    let tail_n = (0.900 * sr as f32) as usize;

    let mut samples = vec![0.0001f32; lead_n];
    // Inject stray single-sample click (-20 dBFS = 0.10, well above legacy -50 dBFS peak gate!)
    // at 80ms inside dead silence + another stray click in tail silence!
    samples[(0.080 * sr as f32) as usize] = 0.10;
    // Inject 1 isolated weak frame (-46 dBFS RMS, no consecutive neighbor, below floor_db+6)
    let weak_start = (0.200 * sr as f32) as usize;
    for s in &mut samples[weak_start..weak_start + (sr as usize / 50)] {
        *s = 0.005;
    }

    // Speech body: 800ms 300Hz sine at 0.35 amplitude (~ -12 dBFS RMS)
    for i in 0..speech_n {
        let v = 0.35 * (2.0 * std::f32::consts::PI * 300.0 * i as f32 / sr as f32).sin();
        samples.push(v);
    }
    let tail_start = samples.len();
    samples.extend(vec![0.0001f32; tail_n]);
    samples[tail_start + (0.650 * sr as f32) as usize] = -0.09;

    // 1. Speech edges trim (30ms lead, 70ms tail) -> ~0.90s (NOT 2.1s defeated by clicks!)
    let trimmed = trim_speech_edges_rms(&samples, sr, 0.030, 0.070);
    let dur = trimmed.len() as f32 / sr as f32;
    assert!(
        (0.86..=0.95).contains(&dur),
        "expected ~0.90s after RMS lead/tail trim ignoring stray clicks, got {dur:.3}s"
    );
    // 5ms edge ramp guarantees zero click at very first and last samples
    assert!(trimmed[0].abs() < 1e-6, "start sample must ramp from 0");
    assert!(trimmed[trimmed.len() - 1].abs() < 1e-6, "end sample must ramp to 0");

    // 2. trim_reference_samples uses RMS detection with 0.03s pad (immune to stray click!)
    let (ref_trimmed, capped) = trim_reference_samples(&samples, sr);
    assert!(!capped);
    let ref_dur = ref_trimmed.len() as f32 / sr as f32;
    assert!(
        (0.82..=0.90).contains(&ref_dur),
        "expected ~0.86s reference trim ignoring stray click, got {ref_dur:.3}s"
    );

    // 3. Silent clip (peak RMS <= -55 dBFS) returned unchanged
    let silent = vec![0.0003f32; sr as usize]; // ~ -70 dBFS
    let silent_out = trim_speech_edges_rms(&silent, sr, 0.030, 0.070);
    assert_eq!(silent_out.len(), silent.len());
}

#[test]
fn wav_duration_seconds_reads_riff_header_with_metadata_chunks_and_formats() {
    use vs_domain::audio_prep::wav_duration_seconds;

    let tmp = tempfile::TempDir::new().unwrap();

    // 1. Standard s16le mono 48kHz (1.25s = 60_000 samples)
    let p16 = tmp.path().join("mono16.wav");
    let raw16 = encode_wav_s16le(&vec![0.1f32; 60_000], 48_000);
    std::fs::write(&p16, &raw16).unwrap();
    let d16 = wav_duration_seconds(&p16).expect("s16le duration");
    assert!((d16 - 1.25).abs() < 1e-5, "got {d16}");

    // 2. Standard f32le mono 24kHz (0.75s = 18_000 samples)
    let p32 = tmp.path().join("mono32.wav");
    let raw32 = encode_wav_f32le(&vec![0.1f32; 18_000], 24_000);
    std::fs::write(&p32, &raw32).unwrap();
    let d32 = wav_duration_seconds(&p32).expect("f32le duration");
    assert!((d32 - 0.75).abs() < 1e-5, "got {d32}");

    // 3. WAV with injected LIST metadata chunk (odd-sized -> tests RIFF 2-byte pad!) before data
    let mut custom = Vec::new();
    let junk_body = b"metadata_11"; // 11 bytes (odd!)
    let pcm_bytes = vec![0u8; 48_000 * 4]; // 2ch * 16bit * 48kHz = 192000 bytes/s -> 1.0s
    let riff_size = (4 + 8 + 16 + 8 + junk_body.len() + 1 + 8 + pcm_bytes.len()) as u32;
    custom.extend_from_slice(b"RIFF");
    custom.extend_from_slice(&riff_size.to_le_bytes());
    custom.extend_from_slice(b"WAVE");
    custom.extend_from_slice(b"fmt ");
    custom.extend_from_slice(&16u32.to_le_bytes());
    custom.extend_from_slice(&1u16.to_le_bytes()); // PCM
    custom.extend_from_slice(&2u16.to_le_bytes()); // Stereo
    custom.extend_from_slice(&48_000u32.to_le_bytes());
    custom.extend_from_slice(&(48_000u32 * 4).to_le_bytes());
    custom.extend_from_slice(&4u16.to_le_bytes());
    custom.extend_from_slice(&16u16.to_le_bytes());
    custom.extend_from_slice(b"LIST");
    custom.extend_from_slice(&(junk_body.len() as u32).to_le_bytes());
    custom.extend_from_slice(junk_body);
    custom.push(0); // RIFF odd pad
    custom.extend_from_slice(b"data");
    custom.extend_from_slice(&(pcm_bytes.len() as u32).to_le_bytes());
    custom.extend_from_slice(&pcm_bytes);

    let p_stereo = tmp.path().join("stereo_meta.wav");
    std::fs::write(&p_stereo, &custom).unwrap();
    let d_st = wav_duration_seconds(&p_stereo).expect("stereo+meta duration");
    assert!((d_st - 1.0).abs() < 1e-5, "got {d_st}");
}

#[test]
fn punctuation_fixes_ellipsis_questions_vocatives_acronyms_and_domains() {
    use vs_domain::punctuation::polish_spanish_script;

    // Bug A: `...` + `?` / `!` must NOT duplicate `¿` and MUST restore missing `¿`/`¡`!
    assert_eq!(
        polish_spanish_script("¿Espera... qué haces?").polished_text,
        "¿Espera... qué haces?"
    );
    assert_eq!(
        polish_spanish_script("En serio...?").polished_text,
        "¿En serio...?"
    );
    assert_eq!(
        polish_spanish_script("No puede ser...!").polished_text,
        "¡No puede ser...!"
    );
    assert_eq!(
        polish_spanish_script("¿Qué... pasó... al final?").polished_text,
        "¿Qué... pasó... al final?"
    );
    assert_eq!(
        polish_spanish_script("¿Espera... [sighs] qué haces?").polished_text,
        "¿Espera... [sighs] qué haces?"
    );

    // Bug B: Spanish vocatives & comma/semicolon clauses before `?`/`!`
    assert_eq!(
        polish_spanish_script("Mateo, qué haces aquí?").polished_text,
        "Mateo, ¿qué haces aquí?"
    );
    assert_eq!(
        polish_spanish_script("Pero, qué pasó?").polished_text,
        "Pero, ¿qué pasó?"
    );
    assert_eq!(
        polish_spanish_script("Si llegas tarde, quién abre?").polished_text,
        "Si llegas tarde, ¿quién abre?"
    );
    assert_eq!(
        polish_spanish_script("¿Qué haces, Mateo?").polished_text,
        "¿Qué haces, Mateo?"
    );
    assert_eq!(
        polish_spanish_script("No te vayas; qué pasa contigo?").polished_text,
        "No te vayas; ¿qué pasa contigo?"
    );
    assert_eq!(
        polish_spanish_script("Compraste 1,5 litros?").polished_text,
        "¿Compraste 1,5 litros?"
    );

    // Bug C: Double-letter acronyms (`EE.UU.`, `RR.HH.`, `SS.MM.`, `AA.VV.`) & domains/tech exts
    assert_eq!(
        polish_spanish_script("En EE.UU. y RR.HH. revisaron SS.MM. y AA.VV. ayer.").polished_text,
        "En EE.UU. y RR.HH. revisaron SS.MM. y AA.VV. ayer."
    );
    assert_eq!(
        polish_spanish_script("Viajaste a EE.UU. ayer?").polished_text,
        "¿Viajaste a EE.UU. ayer?"
    );
    assert_eq!(
        polish_spanish_script(
            "Abre youtube.com y usa Node.js con vs-studio.exe o report.json y audio.wav."
        )
        .polished_text,
        "Abre youtube.com y usa Node.js con vs-studio.exe o report.json y audio.wav."
    );
    assert_eq!(
        polish_spanish_script("Conoces youtube.com o Node.js?").polished_text,
        "¿Conoces youtube.com o Node.js?"
    );
    // Real glued sentences MUST STILL split cleanly!
    assert_eq!(
        polish_spanish_script("viejos.Hasta que terreno.Cada tarde.Es increíble.").polished_text,
        "Viejos. Hasta que terreno. Cada tarde. Es increíble."
    );

    // Idempotency check across all Bug A/B/C sentences
    for sample in [
        "¿Espera... qué haces?",
        "En serio...?",
        "No puede ser...!",
        "Mateo, qué haces aquí?",
        "Si llegas tarde, quién abre?",
        "En EE.UU. y RR.HH. abren youtube.com con vs-studio.exe.",
    ] {
        let p1 = polish_spanish_script(sample);
        let p2 = polish_spanish_script(&p1.polished_text);
        assert_eq!(p1.polished_text, p2.polished_text, "not idempotent for {sample}");
        assert!(p2.changes_applied.is_empty(), "second pass changed {sample}: {:?}", p2.changes_applied);
    }
}

#[test]
fn captions_to_srt_and_vtt_format_timestamps_clamp_bounds_and_handle_edge_cases() {
    use vs_domain::ports::{CaptionSegment, CaptionsDoc};
    use vs_domain::script::{Emotion, Pace};
    use vs_domain::subtitles::{captions_to_srt, captions_to_vtt};

    let doc = CaptionsDoc {
        title: "Prueba Subtítulos".into(),
        language: "es-MX".into(),
        duration: 3666.0,
        source: "vs-studio-karaoke".into(),
        segments: vec![
            CaptionSegment {
                id: 1,
                start: -0.25,
                end: 3.45,
                duration: 3.45,
                text: "  Primera frase del relato.  ".into(),
                emotion: Emotion::Calm,
                pace: Pace::Normal,
                whisper: false,
                emphasis_words: vec![],
                speaker: None,
                voice_id: None,
                words: vec![],
            },
            CaptionSegment {
                id: 2,
                start: 4.5,
                end: 4.5, // zero duration -> must clamp end > start!
                duration: 0.0,
                text: "Susurro instantáneo.".into(),
                emotion: Emotion::Afraid,
                pace: Pace::Slow,
                whisper: true,
                emphasis_words: vec![],
                speaker: None,
                voice_id: None,
                words: vec![],
            },
            CaptionSegment {
                id: 3,
                start: 5.0,
                end: 6.0,
                duration: 1.0,
                text: "   ".into(), // whitespace-only -> skipped cleanly
                emotion: Emotion::Neutral,
                pace: Pace::Normal,
                whisper: false,
                emphasis_words: vec![],
                speaker: None,
                voice_id: None,
                words: vec![],
            },
            CaptionSegment {
                id: 4,
                start: 3661.5,
                end: 3665.999,
                duration: 4.499,
                text: "Más allá de una hora.".into(),
                emotion: Emotion::Tense,
                pace: Pace::Normal,
                whisper: false,
                emphasis_words: vec![],
                speaker: None,
                voice_id: None,
                words: vec![],
            },
        ],
    };

    let srt = captions_to_srt(&doc);
    let expected_srt = concat!(
        "1\n00:00:00,000 --> 00:00:03,450\nPrimera frase del relato.\n\n",
        "2\n00:00:04,500 --> 00:00:04,501\nSusurro instantáneo.\n\n",
        "3\n01:01:01,500 --> 01:01:05,999\nMás allá de una hora.\n\n",
    );
    assert_eq!(srt, expected_srt);

    let vtt = captions_to_vtt(&doc);
    let expected_vtt = concat!(
        "WEBVTT\n\n",
        "00:00:00.000 --> 00:00:03.450\nPrimera frase del relato.\n\n",
        "00:00:04.500 --> 00:00:04.501\nSusurro instantáneo.\n\n",
        "01:01:01.500 --> 01:01:05.999\nMás allá de una hora.\n\n",
    );
    assert_eq!(vtt, expected_vtt);
}

#[test]
fn synth_request_anchor_and_master_segment_explicit_pause_serde_defaults() {
    use vs_domain::ports::{MasterSegmentInput, SynthRequest};

    // SynthRequest defaults anchor_ref_audio to None and supports backward-compatible JSON
    let def_req = SynthRequest::default();
    assert!(def_req.anchor_ref_audio.is_none());

    let legacy_req_json = r#"{
        "text": "Hola",
        "instruct": null,
        "ref_audio": "style_dramatic.wav",
        "ref_text": null,
        "description": null,
        "language": "es-MX",
        "seed": 42,
        "guidance_scale": null,
        "num_step": null
    }"#;
    let parsed_req: SynthRequest = serde_json::from_str(legacy_req_json).unwrap();
    assert!(parsed_req.anchor_ref_audio.is_none());

    let anchored_json = r#"{
        "text": "Hola",
        "instruct": null,
        "ref_audio": "style_dramatic.wav",
        "ref_text": null,
        "description": null,
        "language": "es-MX",
        "seed": 42,
        "guidance_scale": null,
        "num_step": null,
        "anchor_ref_audio": "style_default.wav"
    }"#;
    let anchored: SynthRequest = serde_json::from_str(anchored_json).unwrap();
    assert_eq!(
        anchored.anchor_ref_audio,
        Some(std::path::PathBuf::from("style_default.wav"))
    );

    // MasterSegmentInput defaults has_explicit_pause to false on legacy JSON
    let legacy_seg_json = r#"{
        "id": 1,
        "wav_path": "a.wav",
        "text": "Hola",
        "pause_after_ms": 600,
        "emotion": "calm",
        "pace": "normal",
        "whisper": false,
        "emphasis_words": [],
        "speaker": null,
        "voice_id": null
    }"#;
    let seg: MasterSegmentInput = serde_json::from_str(legacy_seg_json).unwrap();
    assert!(!seg.has_explicit_pause);
}

#[test]
fn coalesce_for_continuous_take_merges_paragraphs_same_style_splits_whisper_and_explicit_pause() {
    use vs_domain::tags::{
        auto_tag_script_with_options, coalesce_for_continuous_take, parse_tagged_script,
    };

    let catalog = PlaybookCatalog::load_from_dir(&playbooks_dir()).expect("load playbooks");
    let terror = catalog.resolve("terror").unwrap();

    // 1. Same-style multi-sentence within ONE paragraph merges into 1 continuous take,
    //    while distinct \n\n paragraphs stay separate with natural 520..=720 ms pauses!
    let single_para_same = concat!(
        "[thoughtful] En el archivo municipal de Zacatecas existe un cuaderno negro que nadie firma. ",
        "Durante cuarenta inviernos intentaron quemarlo, pero siempre amanecía intacto sobre el escritorio. ",
        "[melancholic] Las páginas seguían frías como el mármol y olían a tierra húmeda."
    );
    let parsed_single_para = parse_tagged_script(single_para_same, terror, None, None).unwrap();
    assert!(
        parsed_single_para.phrases.len() >= 2,
        "standard parse splits sentences/tags inside a paragraph"
    );
    let continuous_single = coalesce_for_continuous_take(parsed_single_para.phrases, 480, false);
    assert_eq!(
        continuous_single.len(),
        1,
        "same style_bucket within 1 paragraph <= 480 chars must merge into 1 take: {:#?}",
        continuous_single
    );
    assert_eq!(continuous_single[0].index, 1);
    assert!(continuous_single[0].spoken_text.contains("Zacatecas"));
    assert!(continuous_single[0].spoken_text.contains("cuarenta inviernos"));
    assert!(continuous_single[0].spoken_text.contains("tierra húmeda"));
    assert_eq!(continuous_single[0].pause_after_ms, 0);

    let multi_para_same = concat!(
        "[thoughtful] En el archivo municipal de Zacatecas existe un cuaderno negro que nadie firma.\n\n",
        "Durante cuarenta inviernos intentaron quemarlo, pero siempre amanecía intacto sobre el escritorio.\n\n",
        "[melancholic] Las páginas seguían frías como el mármol y olían a tierra húmeda."
    );
    let parsed_same = parse_tagged_script(multi_para_same, terror, None, None).unwrap();
    assert_eq!(parsed_same.phrases.len(), 3, "standard parse keeps 3 paragraphs");
    let continuous_same = coalesce_for_continuous_take(parsed_same.phrases, 480, false);
    assert_eq!(
        continuous_same.len(),
        3,
        "distinct paragraphs must NOT merge even when style_bucket matches: {:#?}",
        continuous_same
    );
    for take in &continuous_same[..2] {
        assert!(
            (520..=720).contains(&take.pause_after_ms),
            "paragraph break pause must stay in 520..=720ms, got {}",
            take.pause_after_ms
        );
    }
    assert_eq!(continuous_same[2].pause_after_ms, 0);

    // 2. Preserves \n\n paragraph breaks, splits cleanly on [whisper] / [dramatic] / explicit [pause 600ms],
    //    and preserves explicit pauses untouched!
    let mixed = concat!(
        "[thoughtful] Primer párrafo narrativo corto. Segunda oración del mismo párrafo.\n\n",
        "Segundo párrafo narrativo del mismo tono.\n\n",
        "[whisper] Tercer párrafo en susurro íntimo.\n\n",
        "[softly] Cuarto párrafo suave del mismo estilo susurro. [pause 600ms] [dramatic] Quinto párrafo dramático tras pausa explícita.\n\n",
        "[tense] Sexto párrafo tenso separado por salto de párrafo."
    );
    let parsed_mixed = parse_tagged_script(mixed, terror, None, None).unwrap();
    let takes = coalesce_for_continuous_take(parsed_mixed.phrases, 480, false);
    assert_eq!(
        takes.len(),
        6,
        "expected 6 takes (5 paragraphs, with paragraph 4 split at explicit pause), got {}: {:#?}",
        takes.len(),
        takes
            .iter()
            .map(|t| (&t.index, t.style_bucket(), t.pause_after_ms, &t.spoken_text))
            .collect::<Vec<_>>()
    );
    assert_eq!(takes[0].style_bucket(), "default");
    assert!(
        takes[0].spoken_text.contains("Primer párrafo")
            && takes[0].spoken_text.contains("Segunda oración")
    );
    assert!(
        (520..=720).contains(&takes[0].pause_after_ms),
        "non-explicit paragraph pause must stay in 520..=720ms, got {}",
        takes[0].pause_after_ms
    );
    assert_eq!(takes[1].style_bucket(), "default");
    assert!((520..=720).contains(&takes[1].pause_after_ms));
    assert_eq!(takes[2].style_bucket(), "whisper");
    assert!(takes[2].whisper);
    assert!((520..=720).contains(&takes[2].pause_after_ms));

    // Paragraph 4 split into [softly] (take 3) + [dramatic] (take 4) at explicit [pause 600ms]
    assert_eq!(takes[3].style_bucket(), "whisper");
    assert!(takes[3].has_explicit_pause);
    assert!(
        takes[3].pause_after_ms >= 600,
        "explicit [pause 600ms] must remain untouched, got {}",
        takes[3].pause_after_ms
    );
    assert_eq!(takes[4].style_bucket(), "dramatic");
    assert!((520..=720).contains(&takes[4].pause_after_ms));
    assert_eq!(takes[5].style_bucket(), "dramatic");
    assert_eq!(takes[5].pause_after_ms, 0);

    // 3. Explicit [pause 600ms] between two SAME-style sentences ALWAYS splits!
    let same_with_pause = "Frase uno. [pause 600ms] Frase dos.";
    let parsed_p = parse_tagged_script(same_with_pause, terror, None, None).unwrap();
    let takes_p = coalesce_for_continuous_take(parsed_p.phrases, 480, false);
    assert_eq!(takes_p.len(), 2, "explicit pause must ALWAYS split even within same style_bucket");
    assert!(takes_p[0].pause_after_ms >= 600);

    // 4. Intra-paragraph reaction-tagged phrase handling:
    //    include_reaction_sfx=false merges across [sighs] in default bucket & clears resolved_reaction;
    //    include_reaction_sfx=true splits before [sighs]!
    let with_sigh = "Primera línea normal. [sighs] Segunda línea con suspiro.";
    let parsed_sigh = parse_tagged_script(with_sigh, terror, None, None).unwrap();
    let no_sfx = coalesce_for_continuous_take(parsed_sigh.phrases.clone(), 480, false);
    assert_eq!(no_sfx.len(), 1, "include_reaction_sfx=false must merge across intra-paragraph [sighs] in same bucket");
    assert!(no_sfx[0].resolved_reaction.is_none());

    let with_sfx = coalesce_for_continuous_take(parsed_sigh.phrases, 480, true);
    assert_eq!(with_sfx.len(), 2, "include_reaction_sfx=true must split before [sighs]");

    // 5. Macro auto_tag on 12-sentence story produces zero static reaction SFX tags and macro-level tag count!
    let long_story = concat!(
        "En el archivo municipal de Zacatecas existe un cuaderno negro que nadie firma. Durante cuarenta inviernos intentaron quemarlo. Siempre amanecía intacto sobre el escritorio.\n\n",
        "Los archivistas juran que el libro elige a quién llamarlo. Las hojas se abren solas a medianoche. Nadie sabe cómo ocurre.\n\n",
        "El velador siempre se reía de esas historias. Decía que eran mentiras de pueblo. Cada noche bajaba con su linterna.\n\n",
        "Hasta que escuchó un raspado lento en el sótano. Encontró su propio nombre escrito con tinta fresca. Solo quedaba una fecha: esta misma madrugada."
    );
    for variant in [0u8, 1, 2] {
        let res = auto_tag_script_with_options(long_story, Some("terror"), &catalog, true, variant).unwrap();
        for forbidden in ["[sighs]", "[chuckles]", "[breath]", "[gasp]", "[nervous_laugh]"] {
            assert!(
                !res.tagged_text.contains(forbidden),
                "variant {variant} must never emit {forbidden}"
            );
        }
        assert!(
            res.tags_inserted <= 4,
            "12-sentence story should have <= 4 macro tags (variant {variant}), got {} in:\n{}",
            res.tags_inserted,
            res.tagged_text
        );
    }
}

#[test]
fn polish_and_autotag_unwrap_broken_lines_repair_dangling_dots_and_clean_spaces() {
    use vs_domain::punctuation::polish_spanish_script;
    use vs_domain::tags::{auto_tag_script_with_options, parse_tagged_script, BoundaryKind};

    let catalog = PlaybookCatalog::load_from_dir(&playbooks_dir()).expect("load playbooks");
    let terror = catalog.resolve("terror").unwrap();

    let expected_clean = concat!(
        "En los ranchos de Durango corre una advertencia vieja: si una vaca pare un becerro con ojos de persona, jamás le pongas precio. A Aurelio Méndez se lo dijeron esa misma madrugada. Y aun así lo vendió.\n\n",
        "Aurelio estaba ahogado en deudas. No con el banco, sino con un hombre de la sierra que no cobraba por teléfono."
    );

    // 1. Single-newline wrap mid-sentence (`jamás le\npongas precio.`)
    let durango_single_nl = concat!(
        "En los ranchos de Durango corre una advertencia vieja: si una vaca pare un becerro con ojos de persona, jamás le\n",
        "pongas precio. A Aurelio Méndez se lo dijeron esa misma madrugada. Y aun así lo vendió.\n\n",
        "Aurelio estaba ahogado en deudas. No con el banco, sino con un hombre de la sierra que no cobraba por teléfono."
    );
    let p_single = polish_spanish_script(durango_single_nl);
    assert_eq!(p_single.polished_text, expected_clean);
    let at_single = auto_tag_script_with_options(durango_single_nl, Some("terror"), &catalog, true, 0).unwrap();
    assert!(!at_single.tagged_text.contains("jamás le."));
    assert!(!at_single.tagged_text.contains("Pongas precio"));
    assert!(at_single.tagged_text.contains("jamás le pongas precio. A Aurelio Méndez"));
    assert_eq!(at_single.tagged_text.split("\n\n").count(), 2);

    // 2. Accidental blank line mid-sentence (`jamás le\n\npongas precio.`)
    let durango_blank_nl = concat!(
        "En los ranchos de Durango corre una advertencia vieja: si una vaca pare un becerro con ojos de persona, jamás le\n\n",
        "pongas precio. A Aurelio Méndez se lo dijeron esa misma madrugada. Y aun así lo vendió.\n\n",
        "Aurelio estaba ahogado en deudas. No con el banco, sino con un hombre de la sierra que no cobraba por teléfono."
    );
    assert_eq!(polish_spanish_script(durango_blank_nl).polished_text, expected_clean);
    let at_blank = auto_tag_script_with_options(durango_blank_nl, Some("terror"), &catalog, true, 0).unwrap();
    assert!(at_blank.tagged_text.contains("jamás le pongas precio. A Aurelio Méndez"));
    assert_eq!(at_blank.tagged_text.split("\n\n").count(), 2);

    // 3. Already-corrupted Durango example (`jamás le.\n\nPongas precio.`) is repaired by both polish and auto-tag!
    let durango_corrupted = concat!(
        "[thoughtful] En los ranchos de Durango corre una advertencia vieja: si una vaca pare un becerro con ojos de persona, jamás le.\n\n",
        "Pongas precio. A Aurelio Méndez se lo dijeron esa misma madrugada. Y aun así lo vendió.\n\n",
        "Aurelio estaba ahogado en deudas. No con el banco, sino con un hombre de la sierra que no cobraba por teléfono."
    );
    let p_corr = polish_spanish_script(durango_corrupted);
    assert_eq!(p_corr.polished_text, format!("[thoughtful] {expected_clean}"));
    let at_corr = auto_tag_script_with_options(durango_corrupted, Some("terror"), &catalog, true, 0).unwrap();
    assert!(at_corr.tagged_text.contains("jamás le pongas precio. A Aurelio Méndez"));
    assert!(!at_corr.tagged_text.contains("jamás le."));
    assert!(!at_corr.tagged_text.contains("Pongas precio"));
    assert_eq!(at_corr.tagged_text.split("\n\n").count(), 2);

    // 4. Accented non-dangling Spanish words MUST NEVER be falsely merged
    for pair in [
        "Todo terminó con él.\n\nNadie volvió.",
        "Dijo que no.\n\nSe fue.",
        "Ya lo sé.\n\nNo digas nada.",
    ] {
        assert_eq!(
            polish_spanish_script(pair).polished_text,
            pair,
            "must NOT falsely merge accented/non-dangling pair: {pair}"
        );
    }

    // 5. Unnecessary whitespace (tabs, NBSP, ZWSP, inner quote/paren spaces, 4 blank lines) + idempotency
    let messy_spaces = "  Hola\t\u{00A0}\u{200B}«  mundo  »  ( prueba ). \r\n\r\n\r\n\r\n  Segunda   línea.\u{00A0} ";
    let p_space1 = polish_spanish_script(messy_spaces);
    assert_eq!(p_space1.polished_text, "Hola «mundo» (prueba).\n\nSegunda línea.");
    assert_eq!(
        extract_spoken_words_lower(messy_spaces),
        extract_spoken_words_lower(&p_space1.polished_text)
    );
    let p_space2 = polish_spanish_script(&p_space1.polished_text);
    assert_eq!(p_space2.polished_text, p_space1.polished_text);
    assert!(p_space2.changes_applied.is_empty());

    // 6. Direct parse_tagged_script on wrapped Durango script keeps 2 paragraphs total and NO break inside `jamás le pongas precio.`
    let parsed_direct = parse_tagged_script(durango_single_nl, terror, None, None).unwrap();
    assert_eq!(
        parsed_direct.phrases.len(),
        2,
        "wrapped Durango script must parse as exactly 2 paragraph phrases, got: {:#?}",
        parsed_direct.phrases
    );
    let le_phrase = &parsed_direct.phrases[0];
    assert!(
        le_phrase.spoken_text.contains("jamás le pongas precio.")
            && le_phrase.spoken_text.contains("Y aun así lo vendió."),
        "expected wrapped sentence kept together without paragraph break, got: {:#?}",
        parsed_direct.phrases
    );
    assert_eq!(le_phrase.boundary_kind, BoundaryKind::ParagraphBreak);
    assert_eq!(parsed_direct.phrases[1].boundary_kind, BoundaryKind::EndOfScript);
}

#[test]
fn durango_full_script_cleaning_punctuation_and_no_false_sarcastic_on_corriendole() {
    use vs_domain::punctuation::polish_spanish_script;
    use vs_domain::tags::auto_tag_script_with_options;

    let catalog = PlaybookCatalog::load_from_dir(&playbooks_dir()).expect("load playbooks");

    // 1. User's exact Example 1 (`volvió a.\n\nReír`)
    let ex1 = concat!(
        "Aurelio revisó los billetes dos veces. Cubrían la deuda entera y sobraba. Esa noche cenó en paz con Elena, volvió a.\n\n",
        "Reír después de meses y guardó el fajo bajo su almohada."
    );
    let expected_ex1 = "Aurelio revisó los billetes dos veces. Cubrían la deuda entera y sobraba. Esa noche cenó en paz con Elena, volvió a reír después de meses y guardó el fajo bajo su almohada.";
    assert_eq!(polish_spanish_script(ex1).polished_text, expected_ex1);
    let at_ex1 = auto_tag_script_with_options(ex1, Some("terror"), &catalog, true, 0).unwrap();
    assert!(at_ex1.tagged_text.contains("volvió a reír después de meses"));
    assert_eq!(at_ex1.tagged_text.split("\n\n").count(), 1);

    // 2. User's exact Example 2 (`Ahí había.\n\n[tense] Una sombra pequeña de pie.`)
    let ex2 = "[dramatic] Se asomó por la ventana. Todo el ganado seguía despierto, inmóvil, mirando hacia el rincón más oscuro. Ahí había.\n\n[tense] Una sombra pequeña de pie.";
    assert_eq!(
        polish_spanish_script(ex2).polished_text,
        "[dramatic] Se asomó por la ventana. Todo el ganado seguía despierto, inmóvil, mirando hacia el rincón más oscuro. Ahí había [tense] una sombra pequeña de pie."
    );
    let at_ex2 = auto_tag_script_with_options(ex2, Some("terror"), &catalog, true, 0).unwrap();
    assert!(at_ex2.tagged_text.contains("Ahí había una sombra pequeña de pie."));
    assert_eq!(at_ex2.tagged_text.split("\n\n").count(), 1);

    // 3. Hard-wrapped single newline after a period inside a blank-line-delimited document
    let wrapped_doc = "Aurelio estaba ahogado en deudas. No con el banco, sino con un hombre de la sierra que no cobraba por teléfono.\nMandaba camionetas.\n\nSegundo párrafo aparte.";
    assert_eq!(
        polish_spanish_script(wrapped_doc).polished_text,
        "Aurelio estaba ahogado en deudas. No con el banco, sino con un hombre de la sierra que no cobraba por teléfono. Mandaba camionetas.\n\nSegundo párrafo aparte."
    );

    // 4. All remaining broken fragments from the user's real Durango script (`659c26bf`)
    let cases = [
        ("Al mismo segundo, como si.\n\nAlguien los hubiera mandado callar.", "Al mismo segundo, como si alguien los hubiera mandado callar."),
        ("Ni una hoja se movía en los.\n\nÁrboles.", "Ni una hoja se movía en los árboles."),
        ("Era un.\n\nBecerro.", "Era un becerro."),
        ("El viejo tardó en.\n\nResponder.", "El viejo tardó en responder."),
        ("«Ese animal no te pertenece»,\n\nMurmuró.", "«Ese animal no te pertenece», murmuró."),
        ("«Puras habladurías,\n\nDon Roque.»", "«Puras habladurías, don Roque.»"),
        ("Pensó en el dinero.\n\nDe la cría.", "Pensó en el dinero de la cría."),
        ("Estaba don Roque, el caporal más viejo.\n\nDel rancho.", "Estaba don Roque, el caporal más viejo del rancho."),
        ("«Quince días», soltó uno.\n\nAntes de arrancar.", "«Quince días», soltó uno antes de arrancar."),
        ("La subasta estaba a cuarenta.\n\nKilómetros de brecha.", "La subasta estaba a cuarenta kilómetros de brecha."),
        ("El iris color miel y lágrimas.\n\nCorriéndole por el hocico.", "El iris color miel y lágrimas corriéndole por el hocico."),
        ("Se lo quedó un forastero que bajó de la.\n\nSierra.", "Se lo quedó un forastero que bajó de la sierra."),
        ("«Sé bien lo que.\n\n[dramatic] Trae.»", "«Sé bien lo que [dramatic] trae.»"),
        ("Adentro venían los.\n\nBilletes.", "Adentro venían los billetes."),
        ("A quien.\n\nPreguntaba le respondía.", "A quien preguntaba le respondía."),
        ("La sonrisa se le.\n\nBorró de golpe.", "La sonrisa se le borró de golpe."),
    ];
    for (broken, fixed) in cases {
        assert_eq!(
            polish_spanish_script(broken).polished_text,
            fixed,
            "failed to repair: {broken:?}"
        );
    }

    // 5. Safeguards: must NOT falsely merge or corrupt proper nouns
    assert_eq!(
        polish_spanish_script("No sabía lo que había.\n\nUna sombra pasó.").polished_text,
        "No sabía lo que había.\n\nUna sombra pasó."
    );
    assert_eq!(
        polish_spanish_script("Aurelio gritó.\n\nEn ese instante, adentro de la casa, Elena gritó.").polished_text,
        "Aurelio gritó.\n\nEn ese instante, adentro de la casa, Elena gritó."
    );
    assert_eq!(
        polish_spanish_script("Bajó con.\n\nAurelio.").polished_text,
        "Bajó con Aurelio."
    );
    for pair in [
        "Todo terminó con él.\n\nNadie volvió.",
        "Dijo que no.\n\nSe fue.",
        "Ya lo sé.\n\nNo digas nada.",
    ] {
        assert_eq!(polish_spanish_script(pair).polished_text, pair);
    }

    // 6. Auto-tag MUST NOT fire `[sarcastic]` on `corriéndole`, while MUST still fire on `riéndose`!
    let tears_txt = "Tenían lágrimas corriéndole por el hocico. Eran ojos de persona.";
    let at_tears = auto_tag_script_with_options(tears_txt, Some("terror"), &catalog, true, 0).unwrap();
    assert!(
        !at_tears.tagged_text.contains("[sarcastic]"),
        "corriéndole must NEVER trigger [sarcastic]: {}",
        at_tears.tagged_text
    );

    let mock_txt = "Don Germán vivía al lado.\n\nCada tarde pasaba riéndose: «Qué bonito tu polvo, Mateo.»";
    let at_mock = auto_tag_script_with_options(mock_txt, Some("terror"), &catalog, true, 0).unwrap();
    assert!(
        at_mock.tagged_text.contains("[sarcastic]"),
        "riéndose MUST trigger [sarcastic]: {}",
        at_mock.tagged_text
    );
}

#[test]
fn editorial_cleaner_strips_clutter_converts_vocal_cues_and_diversifies_director_tags() {
    use vs_domain::punctuation::polish_spanish_script;
    use vs_domain::tags::auto_tag_script_with_options;

    let catalog = PlaybookCatalog::load_from_dir(&playbooks_dir()).expect("load playbooks");

    // 1. Full dirty ChatGPT / video-production script -> ALL clutter stripped, vocal cues converted,
    //    gerund+adverb joined, colon+quote joined and directed as [whisper]
    let dirty = concat!(
        "Aquí tienes tu guion de terror:\n\n",
        "---\n",
        "**Escena 1: El corral** 👻🔥\n",
        "00:15 Narrador: (música tensa de fondo) A las tres de la madrugada despertó de golpe. Algo mugía en el corral. Como un niño llorando.\n\n",
        "Bajito para que nadie lo encuentre.\n\n",
        "(corte a plano cerrado)\n",
        "(SFX: viento fuerte) (susurrando) Miró hacia la puerta y no vio nada. https://example.com #terror #shorts\n\n",
        "Aurelio retrocedió un paso. El becerro avanzó otro. Y con una boca que jamás fue hecha para hablar, le susurró:\n\n",
        "«Au... re... lio...»\n\n",
        "---\n",
        "¿Quieres que cambie el final?"
    );
    let cleaned = auto_tag_script_with_options(dirty, Some("terror"), &catalog, true, 0).unwrap();
    let out = &cleaned.tagged_text;
    for forbidden in [
        "Aquí tienes",
        "Escena 1",
        "Narrador:",
        "música tensa",
        "corte a plano",
        "SFX",
        "00:15",
        "👻",
        "https://",
        "#terror",
        "#shorts",
        "¿Quieres que",
        "---",
        "(susurrando)",
    ] {
        assert!(
            !out.contains(forbidden),
            "editorial cleaner failed to strip {forbidden:?} in:\n{out}"
        );
    }
    assert!(
        out.contains("[whisper] Miró hacia la puerta"),
        "explicit (susurrando) must convert to [whisper] without double tagging:\n{out}"
    );
    assert!(
        out.contains("Como un niño llorando bajito para que nadie lo encuentre."),
        "gerund+adverb split must merge cleanly:\n{out}"
    );
    assert!(
        out.contains("le susurró: [whisper] «Aurelio...»"),
        "colon+quote must merge, collapse syllable ellipses, AND get [whisper]:\n{out}"
    );

    // 2. Safeguards: narrative parenthetical, clock times, bare domains, dialogue em-dash preserved
    let safe_in = "Elena (su esposa desde hacía diez años) llegó a las 3:00 y 02:30. Revisa youtube.com y Node.js.\n\n—¿Quién anda ahí?";
    let safe_out = polish_spanish_script(safe_in).polished_text;
    assert!(safe_out.contains("(su esposa desde hacía diez años)"), "lost narrative paren: {safe_out}");
    assert!(safe_out.contains("3:00 y 02:30"), "corrupted clock times: {safe_out}");
    assert!(safe_out.contains("youtube.com y Node.js"), "corrupted bare domains: {safe_out}");
    assert!(safe_out.contains("—¿Quién anda ahí?"), "corrupted dialogue em-dash: {safe_out}");

    // 3. Anti-repetition & serene speech-verb awareness
    let serene_and_dialog = concat!(
        "Aurelio guardó el dinero y cerró la puerta.\n\n",
        "«No hace falta destaparlo», dijo sereno.\n\n",
        "«Todo estará bien», respondió Mateo.\n\n",
        "«Eso ya lo veremos», contestó el forastero.\n\n",
        "Al final le susurró:\n\n",
        "«Au... re... lio...»"
    );
    let directed = auto_tag_script_with_options(serene_and_dialog, Some("terror"), &catalog, true, 0).unwrap();
    assert!(
        directed.tagged_text.contains("[softly] «No hace falta destaparlo»"),
        "dijo sereno must get [softly], got:\n{}",
        directed.tagged_text
    );
    assert!(
        directed.tagged_text.contains("le susurró: [whisper] «Aurelio...»"),
        "le susurró quote must collapse syllable ellipses and get [whisper], got:\n{}",
        directed.tagged_text
    );
    // Standalone Spanish pauses must stay intact!
    let pause_keep = vs_domain::script_cleaner::clean_editorial_script("«No... sé... yo...»", false).cleaned_text;
    assert_eq!(pause_keep, "«No... sé... yo...»");
    assert!(
        !directed.tagged_text.contains("[dramatic]")
            || directed.tagged_text.matches("[dramatic]").count() <= 2,
        "anti-repetition should avoid [dramatic] spam:\n{}",
        directed.tagged_text
    );
    // Zero consecutive duplicate `[dramatic]` tags
    let emitted_tags: Vec<&str> = directed
        .tagged_text
        .split('[')
        .skip(1)
        .filter_map(|s| s.split(']').next())
        .collect();
    for pair in emitted_tags.windows(2) {
        assert!(
            !(pair[0] == "dramatic" && pair[1] == "dramatic"),
            "found consecutive [dramatic] tags in {:?}\n{}",
            emitted_tags,
            directed.tagged_text
        );
    }

    // 4. Re-polish idempotency on cleaned text
    let repolish = polish_spanish_script(&cleaned.tagged_text);
    assert_eq!(repolish.polished_text, cleaned.tagged_text);
    assert!(repolish.changes_applied.is_empty(), "re-polish should have 0 changes: {:?}", repolish.changes_applied);
}

#[test]
fn dialogue_first_person_splits_cleanly_from_third_person_and_preserves_turn_pauses() {
    use vs_domain::tags::{coalesce_for_continuous_take, parse_tagged_script, BoundaryKind};

    let catalog = PlaybookCatalog::load_from_dir(&playbooks_dir()).expect("load playbooks");
    let terror = catalog.resolve("terror").unwrap();

    // 1. Opening quote + substantial trailing attribution splits cleanly into dialogue + narration
    let attr_script = "«Quince días», soltó uno antes de arrancar.";
    let parsed_attr = parse_tagged_script(attr_script, terror, None, None).unwrap();
    assert_eq!(parsed_attr.phrases.len(), 2, "got {:#?}", parsed_attr.phrases);
    assert!(parsed_attr.phrases[0].is_dialogue);
    assert_eq!(parsed_attr.phrases[0].spoken_text, "«Quince días»");
    assert_eq!(parsed_attr.phrases[0].boundary_kind, BoundaryKind::ClauseSwitch);
    assert!((160..=240).contains(&parsed_attr.phrases[0].pause_after_ms));
    assert!(!parsed_attr.phrases[1].is_dialogue);
    assert!(parsed_attr.phrases[1].spoken_text.contains("soltó uno antes de arrancar."));

    // 2. Tiny 1-word attribution stays attached (NO 1-word orphan!)
    let short_attr = "«Ese animal no te pertenece», murmuró.";
    let parsed_short = parse_tagged_script(short_attr, terror, None, None).unwrap();
    assert_eq!(parsed_short.phrases.len(), 1, "must NOT split tiny 1-word attribution: {:#?}", parsed_short.phrases);
    assert!(parsed_short.phrases[0].is_dialogue);

    // 3. Lead-in colon + quoted speech splits cleanly into narration + dialogue
    let colon_script = "Don Roque dijo en silencio: «No lo agarres, muchacho.»";
    let parsed_colon = parse_tagged_script(colon_script, terror, None, None).unwrap();
    assert_eq!(parsed_colon.phrases.len(), 2, "got {:#?}", parsed_colon.phrases);
    assert!(!parsed_colon.phrases[0].is_dialogue);
    assert_eq!(parsed_colon.phrases[0].spoken_text, "Don Roque dijo en silencio:");
    assert!(parsed_colon.phrases[1].is_dialogue);
    assert_eq!(parsed_colon.phrases[1].spoken_text, "«No lo agarres, muchacho.»");

    // 4. Continuous take NEVER merges 1st-person dialogue with 3rd-person narration,
    //    AND NEVER merges two distinct back-to-back character quotes!
    let turn_script = "Don Roque miró a Aurelio en silencio. «Déjalo libre y se marcha solo.» «¿Y si lo vendo?» Aurelio bajó la mirada hacia el suelo.";
    let parsed_turns = parse_tagged_script(turn_script, terror, None, None).unwrap();
    let cont_turns = coalesce_for_continuous_take(parsed_turns.phrases, 480, false);
    assert_eq!(
        cont_turns.len(),
        4,
        "must preserve all 4 role turns (narration, quote1, quote2, narration): {:#?}",
        cont_turns
    );
    assert!(!cont_turns[0].is_dialogue);
    assert!(cont_turns[1].is_dialogue);
    assert!(cont_turns[2].is_dialogue);
    assert!(!cont_turns[3].is_dialogue);
    assert!((150..=220).contains(&cont_turns[0].pause_after_ms));
    assert!((180..=240).contains(&cont_turns[1].pause_after_ms));
    assert!((150..=220).contains(&cont_turns[2].pause_after_ms));
}

#[test]
fn spanish_text_normalizer_handles_numbers_currency_time_ordinals_units_and_tags() {
    use vs_domain::text_norm::{normalize_spanish_for_tts, number_to_spanish};

    assert_eq!(number_to_spanish(0, false, false), "cero");
    assert_eq!(number_to_spanish(21, false, false), "veintiuno");
    assert_eq!(number_to_spanish(21, true, false), "veintiún");
    assert_eq!(number_to_spanish(100, false, false), "cien");
    assert_eq!(number_to_spanish(1994, false, false), "mil novecientos noventa y cuatro");
    assert_eq!(number_to_spanish(2_500_000, false, false), "dos millones quinientos mil");

    let sample = "[whisper] En 1994 el Dr. Ruiz pagó US$300 y $1,500.50 por el 45% de 12,5% a las 3:30 PM, recorriendo 12 km en 1.ª fila (9:15 a.m.).";
    let norm = normalize_spanish_for_tts(sample);
    assert!(norm.starts_with("[whisper] "), "must preserve inline tag: {norm}");
    assert!(norm.contains("mil novecientos noventa y cuatro"), "year: {norm}");
    assert!(norm.contains("Doctor Ruiz"), "abbr: {norm}");
    assert!(norm.contains("trescientos dólares"), "usd: {norm}");
    assert!(norm.contains("mil quinientos pesos con cincuenta centavos"), "pesos: {norm}");
    assert!(norm.contains("cuarenta y cinco por ciento"), "pct1: {norm}");
    assert!(norm.contains("doce coma cinco por ciento"), "pct2: {norm}");
    assert!(norm.contains("tres y media de la tarde"), "time1: {norm}");
    assert!(norm.contains("doce kilómetros"), "unit: {norm}");
    assert!(norm.contains("primera fila"), "ordinal: {norm}");
    assert!(norm.contains("nueve y quince de la mañana"), "time2: {norm}");

    // Preserves tags, URLs, emails, and plain prose verbatim
    let keep = "[pause 400ms] Escribí a hola@ejemplo.com o visitá https://tesitura.app/1234 ahora.";
    assert_eq!(normalize_spanish_for_tts(keep), keep);

    let plain = "Mateo caminó en silencio hasta la puerta de madera.";
    assert_eq!(normalize_spanish_for_tts(plain), plain);
}

#[test]
fn multi_speaker_voz_tags_parse_cleanly_and_block_continuous_merge() {
    use vs_domain::tags::{coalesce_for_continuous_take, parse_tagged_script};
    let pb_cat = PlaybookCatalog::load_from_dir(std::path::Path::new("../../director/playbooks")).unwrap();
    let terror = pb_cat.books.get("terror").unwrap();

    let script = "[voz:David] [thoughtful] Alguien llamó a las tres. [voz:Elena] [whisper] No abras todavía. [voz:default] Y luego silencio.";
    let parsed = parse_tagged_script(script, terror, None, None).unwrap();
    assert_eq!(parsed.phrases.len(), 3, "got {:#?}", parsed.phrases);
    assert_eq!(parsed.phrases[0].speaker.as_deref(), Some("David"));
    assert_eq!(parsed.phrases[1].speaker.as_deref(), Some("Elena"));
    assert_eq!(parsed.phrases[2].speaker, None);
    for p in &parsed.phrases {
        assert!(!p.spoken_text.contains('[') && !p.spoken_text.contains("voz:"), "leak: {}", p.spoken_text);
    }

    // Continuous coalescing MUST NEVER merge two different speakers
    let s2 = "[voz:David] Primera frase. Segunda frase. [voz:Elena] Respuesta aparte.";
    let p2 = parse_tagged_script(s2, terror, None, None).unwrap();
    let cont = coalesce_for_continuous_take(p2.phrases, 480, false);
    assert_eq!(cont.len(), 2, "must keep David and Elena separate: {:#?}", cont);
    assert_eq!(cont[0].speaker.as_deref(), Some("David"));
    assert_eq!(cont[1].speaker.as_deref(), Some("Elena"));
}
