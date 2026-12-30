use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use tempfile::TempDir;
use tower::ServiceExt;

use vs_adapters::config::StudioPaths;
use vs_adapters::ffmpeg_master::FfmpegMaster;
use vs_adapters::sqlite_repo::SqliteProjectRepository;
use vs_adapters::vram_governor::NvidiaVramGovernor;
use vs_domain::error::DomainError;
use vs_domain::playbook::PlaybookCatalog;
use vs_domain::ports::{SynthOutput, SynthRequest, TtsEnginePort};
use vs_domain::script::EngineId;
use vs_studio::api::build_router;
use vs_studio::app::StudioApp;

struct FakeSineTts {
    calls: AtomicUsize,
    last_requests: std::sync::Mutex<Vec<SynthRequest>>,
}

impl FakeSineTts {
    fn new() -> Self {
        Self {
            calls: AtomicUsize::new(0),
            last_requests: std::sync::Mutex::new(Vec::new()),
        }
    }
}

impl TtsEnginePort for FakeSineTts {
    fn engine_id(&self) -> EngineId {
        EngineId::Voxcpm2
    }

    fn is_available(&self) -> bool {
        true
    }

    fn synthesize(&self, req: &SynthRequest) -> Result<SynthOutput, DomainError> {
        assert!(!req.text.contains("[emphasis]"));
        assert!(!req.text.contains("[slow]"));
        assert!(!req.text.contains("[fast]"));
        assert!(!req.text.contains('[') && !req.text.contains(']'));
        if let Ok(mut guard) = self.last_requests.lock() {
            guard.push(req.clone());
        }
        self.calls.fetch_add(1, Ordering::SeqCst);
        let sr = 48_000u32;
        let freq = 420.0 + ((req.seed.unwrap_or(1).rem_euclid(100)) as f32);
        let samples: Vec<f32> = (0..(sr as usize))
            .map(|i| 0.25 * (2.0 * std::f32::consts::PI * freq * i as f32 / sr as f32).sin())
            .collect();
        Ok(SynthOutput {
            samples,
            sample_rate: sr,
            duration_sec: 1.0,
        })
    }

    fn shutdown(&self) -> Result<(), DomainError> {
        Ok(())
    }
}

fn make_test_router() -> (axum::Router, TempDir, Arc<AtomicUsize>, Arc<FakeSineTts>) {
    let tmp = TempDir::new().unwrap();
    let real_root = PathBuf::from(r"C:\Users\josel\Documents\voicestudios");
    let mut paths = StudioPaths::from_root(real_root);
    paths.studio_db_path = tmp.path().join("studio.db");
    paths.projects_dir = tmp.path().join("studio_projects");
    paths.data_dir = tmp.path().join("data");
    // Avoid spawning real CPU Whisper Python processes on synthetic sine-wave test audio.
    paths.whisper_cache_dirs.clear();

    let playbooks = PlaybookCatalog::load_from_dir(&paths.playbooks_dir).unwrap();

    let evictions = Arc::new(AtomicUsize::new(0));
    let ev_clone = Arc::clone(&evictions);
    let vram = Arc::new(NvidiaVramGovernor::with_probe(Arc::new(|| {
        Ok((8188, 600, 7588))
    })));
    vram.register_evictor(Arc::new(move || {
        ev_clone.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }));

    let tts = Arc::new(FakeSineTts::new());
    let tts_ref = Arc::clone(&tts);
    let master = Arc::new(FfmpegMaster::new());
    let repo = Arc::new(
        SqliteProjectRepository::open(
            paths.studio_db_path.clone(),
            paths.refs_dir.clone(),
            paths.legacy_omnivoice_db_path.clone(),
            paths.legacy_voices_dir.clone(),
        )
        .unwrap(),
    );

    let app = StudioApp::with_components(paths, playbooks, vram, tts, master, repo).unwrap();
    (build_router(app), tmp, evictions, tts_ref)
}

#[tokio::test]
async fn full_axum_studio_workflow_ui_doctor_voices_evict_and_audio_security() {
    let (router, _tmp, _evictions, _tts) = make_test_router();

    // 1. Embedded Studio UI
    let res_html = router
        .clone()
        .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(res_html.status(), StatusCode::OK);
    let html_bytes = to_bytes(res_html.into_body(), 1024 * 1024).await.unwrap();
    let html_str = String::from_utf8_lossy(&html_bytes);
    assert!(html_str.contains("Tesitura"));

    // 2. Doctor endpoint (no omnivoice_cpp dead field)
    let res_doc = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/doctor")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_doc.status(), StatusCode::OK);
    let doc_json: serde_json::Value =
        serde_json::from_slice(&to_bytes(res_doc.into_body(), 1024 * 1024).await.unwrap()).unwrap();
    assert_eq!(doc_json["playbooks"]["count"], 5);
    assert!(doc_json["vram"]["safe_for_voxcpm2"].as_bool().unwrap());
    assert!(doc_json["voices"]["count"].as_u64().unwrap() >= 4);
    assert!(doc_json["voxcpm2"]["fast_worker_active"].as_bool().unwrap());
    assert!(
        doc_json["voxcpm2"]["sdpa_kv_slice_patched"].as_bool().unwrap(),
        "doctor must confirm sdpa_kv_slice_patched=true when fast worker includes runtime patch"
    );
    assert!(
        doc_json.get("omnivoice_cpp").is_none(),
        "dead omnivoice_cpp must be removed from /api/doctor"
    );

    // 3. Orphaned /api/projects route must be removed (404)
    let res_dead = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/projects")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_dead.status(), StatusCode::NOT_FOUND);

    // 4. Reject path traversal on /api/audio
    let res_traversal = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/audio/..%2F..%2Fomnivoice.db")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(
        matches!(
            res_traversal.status(),
            StatusCode::FORBIDDEN | StatusCode::BAD_REQUEST | StatusCode::NOT_FOUND
        ),
        "path traversal must be rejected, got {}",
        res_traversal.status()
    );

    // 5. Register custom WAV voice via base64 + preview endpoint + explicit /api/vram/evict
    let custom_wav = vs_domain::audio_prep::encode_wav_s16le(&vec![0.1f32; 4000], 16_000);
    use base64::Engine;
    let b64 = base64::engine::general_purpose::STANDARD.encode(&custom_wav);
    let res_voice = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/voices")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "name": "Narrador Noir",
                        "language": "es",
                        "wav_base64": b64,
                        "instruct": "noir detective tone"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_voice.status(), StatusCode::CREATED);

    let res_preview = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/voices/narrador_noir/preview")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_preview.status(), StatusCode::OK);

    let res_evict = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/vram/evict")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_evict.status(), StatusCode::OK);
}

#[test]
fn double_click_exe_defaults_to_serve_and_discovers_portable_root() {
    use clap::Parser;
    use vs_studio::cli::{Cli, Commands};

    // Double-clicking vs-studio.exe passes zero subcommands -> must parse cleanly as None (Serve 3950 + auto-open)
    let cli = Cli::try_parse_from(["vs-studio"]).expect("zero-arg launch must parse");
    assert!(cli.command.is_none());

    // Explicit serve flags must parse cleanly
    let serve_cli = Cli::try_parse_from(["vs-studio", "serve", "--port", "4010", "--no-open"])
        .expect("serve flags must parse");
    match serve_cli.command {
        Some(Commands::Serve { port, no_open }) => {
            assert_eq!(port, 4010);
            assert!(no_open);
        }
        other => panic!("expected Serve, got {other:?}"),
    }

    // Portable root discovery walks up from target/release/ or root exe dir
    let tmp = tempfile::tempdir().unwrap();
    let fake_root = tmp.path().join("my_portable_studio");
    std::fs::create_dir_all(fake_root.join("data")).unwrap();
    std::fs::create_dir_all(fake_root.join("director").join("playbooks")).unwrap();
    let nested_release = fake_root.join("target").join("release");
    std::fs::create_dir_all(&nested_release).unwrap();

    let resolved = StudioPaths::discover_from_exe_dir(Some(&nested_release));
    assert_eq!(resolved, fake_root);
}

#[tokio::test]
async fn elevenlabs_tts_api_tags_autotag_preview_async_generate_history_and_mp3_voice_upload() {
    use base64::Engine;

    let (router, tmp, evictions, tts_spy) = make_test_router();

    // 1. Embedded Clean Light UI contains ElevenLabs-grade Spanish controls
    let res_html = router
        .clone()
        .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(res_html.status(), StatusCode::OK);
    let html_str = String::from_utf8_lossy(
        &to_bytes(res_html.into_body(), 1024 * 1024).await.unwrap(),
    )
    .into_owned();
    assert!(html_str.contains("De texto a voz"));
    assert!(html_str.contains("Etiquetar automáticamente"));
    assert!(html_str.contains("Generar discurso"));
    assert!(html_str.contains("Configuración"));
    assert!(html_str.contains("Historial"));
    assert!(html_str.contains("Qwen3-TTS 1.7B"));
    assert!(html_str.contains("CUDA Graph"));
    assert!(html_str.contains("Paralelismo GPU (Batch)"));
    assert!(html_str.contains("Expresividad (Temperatura)"));
    assert!(html_str.contains("Mantener motor en VRAM"));
    assert!(html_str.contains("Opciones avanzadas"));
    assert!(html_str.contains("modal-design-voice"));
    assert!(html_str.contains("Qwen3 VoiceDesign") || html_str.contains("VoiceDesign"));
    assert!(html_str.contains("chk-up-denoise"));
    assert!(html_str.contains("chk-normalize-text"));
    assert!(html_str.contains("chk-whisper-karaoke"));
    assert!(html_str.contains("chk-des-style-pack"));
    assert!(
        !html_str.contains("VoxCPM2 48kHz"),
        "removed VoxCPM2 48kHz UI must not appear"
    );
    assert!(
        !html_str.contains("engine-switch-group"),
        "single-engine studio must not show dual-engine switcher"
    );
    assert!(
        !html_str.contains("Rápido (6)"),
        "muddy 6-step fast preset must be removed from UI"
    );
    assert!(
        !html_str.contains("Estudio por bloques"),
        "half-baked Estudio por bloques view must be removed from visible UI"
    );
    assert!(
        !html_str.contains("sld-stability") && !html_str.contains("sld-similarity"),
        "dishonest placebo dual sliders must be removed from UI"
    );

    // 2. GET /api/tags
    let res_tags = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/tags")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_tags.status(), StatusCode::OK);
    let tags_json: serde_json::Value =
        serde_json::from_slice(&to_bytes(res_tags.into_body(), 1024 * 1024).await.unwrap())
            .unwrap();
    assert!(tags_json.as_array().unwrap().len() >= 18);

    // 3. POST /api/auto-tag (macro-scene director: pure acting style tags, zero static .wav reaction splices)
    let raw_story = concat!(
        "Hacer un pacto con el diablo parece un cuento... hasta que reclama lo suyo.\n\n",
        "Mateo caminó durante días por la tierra seca mirando el cielo gris. Nadie creía que volvería a llover.\n\n",
        "En Santa Elena todos saben la regla: si caminas de noche, jamás toques la ceniza.\n\n",
        "Esa noche algo se movió detrás de la puerta del sótano."
    );
    let res_auto = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/auto-tag")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({ "text": raw_story, "niche": "auto" }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_auto.status(), StatusCode::OK);
    let auto_json: serde_json::Value =
        serde_json::from_slice(&to_bytes(res_auto.into_body(), 1024 * 1024).await.unwrap())
            .unwrap();
    let tagged_text = auto_json["tagged_text"].as_str().unwrap().to_string();
    assert!(tagged_text.contains("[thoughtful]"));
    assert!(tagged_text.contains("[whisper]"));
    assert!(!tagged_text.contains("[sighs]"));
    assert!(!tagged_text.contains("[chuckles]"));
    assert!(!tagged_text.contains("[breath]"));
    assert!(!tagged_text.contains("[gasp]"));
    assert!(auto_json["tags_inserted"].as_u64().unwrap() >= 2);

    // 4. POST /api/tts/preview-parse (0 GPU) with continuous_take=false (VoxCPM2 mode)
    let res_parse = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/tts/preview-parse")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({ "text": tagged_text, "niche": "terror", "continuous_take": false }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_parse.status(), StatusCode::OK);
    let parse_json: serde_json::Value =
        serde_json::from_slice(&to_bytes(res_parse.into_body(), 1024 * 1024).await.unwrap())
            .unwrap();
    let phrases = parse_json["phrases"].as_array().unwrap();
    assert!(phrases.len() >= 3);
    for p in phrases {
        let spoken = p["spoken_text"].as_str().unwrap();
        assert!(!spoken.contains('[') && !spoken.contains(']'));
    }

    // 5. POST /api/tts/generate -> 202 Accepted + poll /api/tts/jobs/{job_id}
    let ev_before = evictions.load(Ordering::SeqCst);
    let res_gen = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/tts/generate")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "text": tagged_text,
                        "title": "Pacto Santa Elena Test",
                        "engine": "voxcpm2",
                        "voice_id": "terror",
                        "niche": "terror",
                        "stability": 0.75,
                        "similarity": 0.50,
                        "speed": 1.10,
                        "seed": 42,
                        "master_enabled": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_gen.status(), StatusCode::ACCEPTED);
    let gen_json: serde_json::Value =
        serde_json::from_slice(&to_bytes(res_gen.into_body(), 1024 * 1024).await.unwrap())
            .unwrap();
    let job_id = gen_json["job_id"].as_str().unwrap().to_string();

    // Poll until completed
    let mut final_job = serde_json::Value::Null;
    for _ in 0..80 {
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        let res_job = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/tts/jobs/{job_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res_job.status(), StatusCode::OK);
        let j: serde_json::Value =
            serde_json::from_slice(&to_bytes(res_job.into_body(), 1024 * 1024).await.unwrap())
                .unwrap();
        let status = j["status"].as_str().unwrap_or("");
        if status == "completed" || status == "failed" {
            final_job = j;
            break;
        }
    }

    assert_eq!(
        final_job["status"].as_str(),
        Some("completed"),
        "expected completed job, got: {final_job}"
    );
    // Default keep_warm=true keeps VoxCPM2 warm in VRAM to skip ~45s cold reload!
    assert_eq!(
        evictions.load(Ordering::SeqCst),
        ev_before,
        "default keep_warm=true must keep VoxCPM2 warm in VRAM after completion"
    );
    // Manual /api/vram/evict MUST still evict immediately!
    let res_manual_evict = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/vram/evict")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_manual_evict.status(), StatusCode::OK);
    assert!(
        evictions.load(Ordering::SeqCst) > ev_before,
        "explicit /api/vram/evict must evict VRAM immediately"
    );

    // Check honest QualityMode & slider-to-engine mapping:
    // default quality_mode = "balanced" -> num_step = 8 (never hidden 17!),
    // stability 0.75 + similarity 0.50 -> guidance_scale in [1.4, 3.0]
    {
        let reqs = tts_spy.last_requests.lock().unwrap();
        assert!(reqs.len() >= 3);
        let first = &reqs[0];
        let gs = first.guidance_scale.unwrap();
        assert!(
            (1.4..=3.0).contains(&gs),
            "expected guidance_scale in [1.4, 3.0], got {gs}"
        );
        assert_eq!(first.num_step, Some(10), "default VoxCPM2 quality_mode 'studio' must map to 10 steps");
    }

    // Stream generated audio & captions
    let audio_url = final_job["audio_url"].as_str().unwrap().to_string();
    let res_wav = router
        .clone()
        .oneshot(
            Request::builder()
                .uri(&audio_url)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_wav.status(), StatusCode::OK);
    let wav_bytes = to_bytes(res_wav.into_body(), 10 * 1024 * 1024)
        .await
        .unwrap();
    assert_eq!(&wav_bytes[0..4], b"RIFF");

    // 6. GET /api/speeches, GET /api/speeches/{id}, DELETE /api/speeches/{id}
    let speech_id = final_job["speech"]["id"].as_str().unwrap().to_string();
    let res_list = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/speeches")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_list.status(), StatusCode::OK);
    let list_json: serde_json::Value =
        serde_json::from_slice(&to_bytes(res_list.into_body(), 1024 * 1024).await.unwrap())
            .unwrap();
    assert_eq!(list_json.as_array().unwrap().len(), 1);
    assert_eq!(list_json[0]["id"].as_str(), Some(speech_id.as_str()));

    let res_get = router
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/api/speeches/{speech_id}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_get.status(), StatusCode::OK);

    let res_del = router
        .clone()
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri(format!("/api/speeches/{speech_id}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_del.status(), StatusCode::OK);

    // 7. POST /api/voices/upload with MP3 base64 payload
    let wav_tmp = tmp.path().join("src_upload.wav");
    let tone: Vec<f32> = (0..48_000)
        .map(|i| 0.3 * (2.0 * std::f32::consts::PI * 250.0 * i as f32 / 48_000.0).sin())
        .collect();
    vs_domain::audio_prep::write_wav_s16le(&wav_tmp, &tone, 48_000).unwrap();
    let mp3_tmp = tmp.path().join("locutor_test.mp3");
    let ok = std::process::Command::new("ffmpeg")
        .args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            wav_tmp.to_str().unwrap(),
            "-c:a",
            "libmp3lame",
            "-b:a",
            "128k",
            mp3_tmp.to_str().unwrap(),
        ])
        .status()
        .unwrap()
        .success();
    assert!(ok);
    let mp3_b64 = base64::engine::general_purpose::STANDARD.encode(std::fs::read(&mp3_tmp).unwrap());

    let res_upload = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/voices/upload")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "name": "Locutor Radio MP3",
                        "filename": "locutor_test.mp3",
                        "audio_base64": mp3_b64,
                        "language": "es",
                        "instruct": "warm deep studio voice"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_upload.status(), StatusCode::CREATED);
    let upload_json: serde_json::Value =
        serde_json::from_slice(&to_bytes(res_upload.into_body(), 1024 * 1024).await.unwrap())
            .unwrap();
    assert_eq!(upload_json["voice"]["id"].as_str(), Some("locutor_radio_mp3"));

    let res_prev = router
        .oneshot(
            Request::builder()
                .uri("/api/voices/locutor_radio_mp3/preview")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_prev.status(), StatusCode::OK);
}

#[test]
fn group_indices_for_gpu_batches_balances_chunks_sorts_by_len_and_runs_phrase_zero_first() {
    use vs_studio::app::group_indices_for_gpu_batches;

    // 5 items scrambled by length with batch_size=4 -> balanced [3, 2], sorted ascending inside each batch,
    // and whichever batch holds index 0 runs FIRST for immediate progressive playback!
    let indices = vec![0, 1, 2, 3, 4];
    let char_lens = vec![110, 25, 60, 15, 90]; // sorted: [3(15), 1(25), 2(60), 4(90), 0(110)]
    let batches = group_indices_for_gpu_batches(&indices, &char_lens, 4);
    assert_eq!(batches, vec![vec![4, 0], vec![3, 1, 2]]);

    // 8 items with batch_size=3 -> balanced [3, 3, 2]
    let idx8: Vec<usize> = (0..8).collect();
    let len8 = vec![10, 20, 30, 40, 50, 60, 70, 80];
    let b8 = group_indices_for_gpu_batches(&idx8, &len8, 3);
    let sizes: Vec<usize> = b8.iter().map(Vec::len).collect();
    assert_eq!(sizes, vec![3, 3, 2]);
    assert!(b8[0].contains(&0));

    // Empty input returns empty vec
    assert!(group_indices_for_gpu_batches(&[], &[], 3).is_empty());
}

#[test]
fn quality_mode_presets_map_to_exact_step_counts_and_default_engine_is_qwen3() {
    use vs_studio::app::{GenerateSpeechInput, QualityMode};

    // Muddy 6-step fast preset removed: legacy "fast" maps cleanly to 8 steps!
    assert_eq!(QualityMode::parse("fast").num_step(), 8);
    assert_eq!(QualityMode::parse("balanced").num_step(), 8);
    assert_eq!(QualityMode::parse("studio").num_step(), 10);
    assert_eq!(QualityMode::parse("ultra").num_step(), 14);
    assert_eq!(QualityMode::parse("unknown").num_step(), 10);

    // Default JSON input defaults to engine="qwen3_tts", continuous_take=true, reaction_sfx=false,
    // batch_size=3 (optimal 8GB VRAM with Talker+CP CUDA Graph), temperature=0.62, quality_mode="studio", keep_warm=true
    let input: GenerateSpeechInput =
        serde_json::from_str(r#"{"text": "Hola mundo."}"#).expect("deserialize default input");
    assert_eq!(input.engine, "qwen3_tts");
    assert!(input.continuous_take, "continuous_take must default to true");
    assert!(!input.reaction_sfx, "reaction_sfx must default to false");
    assert_eq!(input.resolved_batch_size(), 3);
    assert!((input.resolved_temperature() - 0.62).abs() < 0.001);
    assert_eq!(input.quality_mode, "studio");
    assert!(!input.force_regenerate);
    assert!(input.keep_warm, "keep_warm must default to true");
    assert_eq!(QualityMode::parse(&input.quality_mode).num_step(), 10);
}

#[tokio::test]
async fn incremental_phrase_cache_reuses_unchanged_phrases_and_skips_gpu_on_full_hit() {
    use vs_domain::ports::{VramGovernorPort, VramLeaseOwner, VramStatus};

    struct SpyVramGovernor {
        acquires: Arc<AtomicUsize>,
        evictions: Arc<AtomicUsize>,
    }

    impl VramGovernorPort for SpyVramGovernor {
        fn status(&self) -> Result<VramStatus, DomainError> {
            Ok(VramStatus {
                total_mb: 8188,
                used_mb: 600,
                free_mb: 7588,
                active_owner: None,
                safe_for_voxcpm2: true,
                warning: None,
                competing_apps: Vec::new(),
            })
        }

        fn acquire(&self, owner: VramLeaseOwner) -> Result<VramStatus, DomainError> {
            self.acquires.fetch_add(1, Ordering::SeqCst);
            Ok(VramStatus {
                total_mb: 8188,
                used_mb: 4800,
                free_mb: 3388,
                active_owner: Some(owner),
                safe_for_voxcpm2: true,
                warning: None,
                competing_apps: Vec::new(),
            })
        }

        fn evict_all(&self) -> Result<usize, DomainError> {
            self.evictions.fetch_add(1, Ordering::SeqCst);
            Ok(1)
        }
    }

    let tmp = TempDir::new().unwrap();
    let real_root = PathBuf::from(r"C:\Users\josel\Documents\voicestudios");
    let mut paths = StudioPaths::from_root(real_root);
    paths.studio_db_path = tmp.path().join("studio.db");
    paths.projects_dir = tmp.path().join("studio_projects");
    paths.data_dir = tmp.path().join("data");
    // Avoid spawning real CPU Whisper Python processes on synthetic sine-wave test audio.
    paths.whisper_cache_dirs.clear();

    let playbooks = PlaybookCatalog::load_from_dir(&paths.playbooks_dir).unwrap();
    let acquires = Arc::new(AtomicUsize::new(0));
    let evictions = Arc::new(AtomicUsize::new(0));
    let vram = Arc::new(SpyVramGovernor {
        acquires: Arc::clone(&acquires),
        evictions: Arc::clone(&evictions),
    });
    let tts = Arc::new(FakeSineTts::new());
    let tts_spy = Arc::clone(&tts);
    let master = Arc::new(FfmpegMaster::new());
    let repo = Arc::new(
        SqliteProjectRepository::open(
            paths.studio_db_path.clone(),
            paths.refs_dir.clone(),
            paths.legacy_omnivoice_db_path.clone(),
            paths.legacy_voices_dir.clone(),
        )
        .unwrap(),
    );
    let app = StudioApp::with_components(paths, playbooks, vram, tts, master, repo).unwrap();
    let router = build_router(app);

    async fn run_tts(router: &axum::Router, payload: serde_json::Value) -> serde_json::Value {
        let res_gen = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/tts/generate")
                    .header("content-type", "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res_gen.status(), StatusCode::ACCEPTED);
        let gen_json: serde_json::Value =
            serde_json::from_slice(&to_bytes(res_gen.into_body(), 1024 * 1024).await.unwrap())
                .unwrap();
        let job_id = gen_json["job_id"].as_str().unwrap().to_string();

        for _ in 0..100 {
            tokio::time::sleep(std::time::Duration::from_millis(40)).await;
            let res_job = router
                .clone()
                .oneshot(
                    Request::builder()
                        .uri(format!("/api/tts/jobs/{job_id}"))
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            let j: serde_json::Value =
                serde_json::from_slice(&to_bytes(res_job.into_body(), 1024 * 1024).await.unwrap())
                    .unwrap();
            let status = j["status"].as_str().unwrap_or("");
            if status == "completed" || status == "failed" {
                return j;
            }
        }
        panic!("job timed out");
    }

    // 4 distinct paragraph phrases (cannot coalesce across paragraphs)
    let script_v1 = concat!(
        "[thoughtful] Primera frase del valle.\n\n",
        "[sighs] Segunda frase de prueba.\n\n",
        "[whisper] Tercera frase secreta.\n\n",
        "[dramatic] Cuarta frase final."
    );

    // Run 1: Cold cache -> 4 synthesized, 0 cache hits, 1 VRAM acquire
    let j1 = run_tts(
        &router,
        serde_json::json!({
            "text": script_v1,
            "engine": "voxcpm2",
            "voice_id": "terror",
            "niche": "terror",
            "quality_mode": "balanced",
            "seed": 42,
            "master_enabled": true
        }),
    )
    .await;
    assert_eq!(j1["status"], "completed");
    assert_eq!(j1["total_phrases"], 4);
    assert_eq!(j1["cache_hits"], 0);
    assert_eq!(j1["synthesized_count"], 4);
    assert_eq!(j1["prompt_cache_hits"], 0);
    assert_eq!(tts_spy.calls.load(Ordering::SeqCst), 4);
    assert_eq!(acquires.load(Ordering::SeqCst), 1);

    // Run 2: Edit ONLY phrase 3 -> 3 cache hits, 1 synthesized (+1 TTS call total = 5)
    let script_v2 = concat!(
        "[thoughtful] Primera frase del valle.\n\n",
        "[sighs] Segunda frase de prueba.\n\n",
        "[whisper] Tercera frase editada y nueva.\n\n",
        "[dramatic] Cuarta frase final."
    );
    let j2 = run_tts(
        &router,
        serde_json::json!({
            "text": script_v2,
            "engine": "voxcpm2",
            "voice_id": "terror",
            "niche": "terror",
            "quality_mode": "balanced",
            "seed": 42,
            "master_enabled": true
        }),
    )
    .await;
    assert_eq!(j2["status"], "completed");
    assert_eq!(j2["cache_hits"], 3);
    assert_eq!(j2["synthesized_count"], 1);
    assert_eq!(tts_spy.calls.load(Ordering::SeqCst), 5);
    assert_eq!(acquires.load(Ordering::SeqCst), 2);

    // Run 3: Zero-GPU fast path! Same script_v2, only tweak speed=1.08 -> 4/4 cache hits, 0 TTS, 0 VRAM acquires!
    let j3 = run_tts(
        &router,
        serde_json::json!({
            "text": script_v2,
            "engine": "voxcpm2",
            "voice_id": "terror",
            "niche": "terror",
            "quality_mode": "balanced",
            "speed": 1.08,
            "seed": 42,
            "master_enabled": true
        }),
    )
    .await;
    assert_eq!(j3["status"], "completed");
    assert_eq!(j3["cache_hits"], 4);
    assert_eq!(j3["synthesized_count"], 0);
    assert_eq!(
        tts_spy.calls.load(Ordering::SeqCst),
        5,
        "all-cached run must trigger 0 new TTS calls"
    );
    assert_eq!(
        acquires.load(Ordering::SeqCst),
        2,
        "all-cached run must trigger 0 new VRAM acquisitions"
    );

    // Run 4: force_regenerate=true bypasses cache and synthesizes all 4 phrases
    let j4 = run_tts(
        &router,
        serde_json::json!({
            "text": script_v2,
            "engine": "voxcpm2",
            "voice_id": "terror",
            "niche": "terror",
            "quality_mode": "studio",
            "seed": 42,
            "force_regenerate": true,
            "master_enabled": false
        }),
    )
    .await;
    assert_eq!(j4["status"], "completed");
    assert_eq!(j4["cache_hits"], 0);
    assert_eq!(j4["synthesized_count"], 4);
    assert_eq!(tts_spy.calls.load(Ordering::SeqCst), 9);
    assert_eq!(acquires.load(Ordering::SeqCst), 3);
    {
        let reqs = tts_spy.last_requests.lock().unwrap();
        assert_eq!(reqs.last().unwrap().num_step, Some(10), "studio mode must use 10 steps");
    }
}

#[tokio::test]
async fn http_206_partial_content_range_requests_on_audio_and_voice_preview() {
    let (router, _tmp, _evictions, _tts) = make_test_router();

    // Generate a speech so we have a real WAV under studio_projects/speeches/...
    let res_gen = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/tts/generate")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "text": "[thoughtful] Prueba de streaming por rangos HTTP.",
                        "voice_id": "terror",
                        "niche": "terror",
                        "seed": 42,
                        "master_enabled": false
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_gen.status(), StatusCode::ACCEPTED);
    let gen_json: serde_json::Value =
        serde_json::from_slice(&to_bytes(res_gen.into_body(), 1024 * 1024).await.unwrap())
            .unwrap();
    let job_id = gen_json["job_id"].as_str().unwrap().to_string();

    let mut audio_url = String::new();
    for _ in 0..80 {
        tokio::time::sleep(std::time::Duration::from_millis(40)).await;
        let r = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/tts/jobs/{job_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let j: serde_json::Value =
            serde_json::from_slice(&to_bytes(r.into_body(), 1024 * 1024).await.unwrap()).unwrap();
        if j["status"] == "completed" {
            audio_url = j["audio_url"].as_str().unwrap().to_string();
            break;
        }
    }
    assert!(!audio_url.is_empty());

    // Check both /api/audio/... and /api/voices/terror/preview
    for uri in [audio_url.as_str(), "/api/voices/terror/preview"] {
        let full = router
            .clone()
            .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(full.status(), StatusCode::OK);
        assert_eq!(
            full.headers()
                .get("accept-ranges")
                .and_then(|v| v.to_str().ok()),
            Some("bytes"),
            "missing Accept-Ranges: bytes on {uri}"
        );
        let full_bytes = to_bytes(full.into_body(), 10 * 1024 * 1024).await.unwrap();
        let total = full_bytes.len();
        assert!(total > 2048);

        // Partial range 0-1023 -> 206 Partial Content, exact 1024 bytes!
        let partial = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri(uri)
                    .header("range", "bytes=0-1023")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(partial.status(), StatusCode::PARTIAL_CONTENT);
        assert_eq!(
            partial
                .headers()
                .get("accept-ranges")
                .and_then(|v| v.to_str().ok()),
            Some("bytes")
        );
        assert_eq!(
            partial
                .headers()
                .get("content-range")
                .and_then(|v| v.to_str().ok()),
            Some(format!("bytes 0-1023/{total}").as_str())
        );
        let chunk = to_bytes(partial.into_body(), 1024 * 1024).await.unwrap();
        assert_eq!(chunk.len(), 1024);
        assert_eq!(&chunk[..], &full_bytes[..1024]);

        // Out-of-bounds range -> 416 Range Not Satisfiable
        let bad = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri(uri)
                    .header("range", "bytes=99999999-")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad.status(), StatusCode::RANGE_NOT_SATISFIABLE);
    }
}

#[tokio::test]
async fn accents_api_honest_cfg_and_keep_warm_false_evicts_immediately() {
    let (router, _tmp, evictions, tts_spy) = make_test_router();

    // 1. GET /api/accents
    let res_acc = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/accents")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_acc.status(), StatusCode::OK);
    let acc_json: serde_json::Value =
        serde_json::from_slice(&to_bytes(res_acc.into_body(), 1024 * 1024).await.unwrap()).unwrap();
    let arr = acc_json.as_array().unwrap();
    assert_eq!(arr.len(), 6);
    assert!(arr.iter().any(|a| a["id"] == "es-MX"));

    // 2. Generate with accent=es-MX, direct guidance_scale=2.35, keep_warm=false -> evicts immediately!
    let ev_before = evictions.load(Ordering::SeqCst);
    let res_gen = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/tts/generate")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "text": "[warm] Bienvenidos a la transmisión nocturna desde México.",
                        "engine": "voxcpm2",
                        "voice_id": "terror",
                        "niche": "curiosidad",
                        "accent": "es-MX",
                        "guidance_scale": 2.35,
                        "quality_mode": "studio",
                        "keep_warm": false,
                        "seed": 77,
                        "master_enabled": false
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_gen.status(), StatusCode::ACCEPTED);
    let gen_json: serde_json::Value =
        serde_json::from_slice(&to_bytes(res_gen.into_body(), 1024 * 1024).await.unwrap())
            .unwrap();
    let job_id = gen_json["job_id"].as_str().unwrap().to_string();

    let mut done = serde_json::Value::Null;
    for _ in 0..80 {
        tokio::time::sleep(std::time::Duration::from_millis(40)).await;
        let r = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/tts/jobs/{job_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let j: serde_json::Value =
            serde_json::from_slice(&to_bytes(r.into_body(), 1024 * 1024).await.unwrap()).unwrap();
        if j["status"] == "completed" || j["status"] == "failed" {
            done = j;
            break;
        }
    }
    assert_eq!(done["status"], "completed", "got {done}");
    assert!(
        evictions.load(Ordering::SeqCst) > ev_before,
        "keep_warm=false must evict VRAM right after synthesis"
    );
    assert_eq!(done["speech"]["accent"], "es-MX");
    assert_eq!(done["speech"]["quality_mode"], "studio");
    assert!((done["speech"]["guidance_scale"].as_f64().unwrap() - 2.35).abs() < 0.02);

    let reqs = tts_spy.last_requests.lock().unwrap();
    let first = reqs.first().unwrap();
    assert!((first.guidance_scale.unwrap() - 2.35).abs() < 0.01);
    assert_eq!(first.num_step, Some(10));
    assert!(
        first
            .instruct
            .as_deref()
            .unwrap_or("")
            .contains("Mexican Spanish accent"),
        "expected Mexican Spanish accent instruct, got {:?}",
        first.instruct
    );
}

#[tokio::test]
async fn voice_vault_crud_duplicate_suffixing_and_ai_voice_design_offline() {
    use base64::Engine;

    let (router, tmp, evictions, tts_spy) = make_test_router();

    // 1. Duplicate uploads auto-suffix cleanly instead of silently colliding
    let wav_bytes = vs_domain::audio_prep::encode_wav_s16le(&vec![0.25f32; 24_000], 48_000);
    let wav_b64 = base64::engine::general_purpose::STANDARD.encode(&wav_bytes);
    let mut uploaded_ids = Vec::new();
    for _ in 0..3 {
        let r = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/voices/upload")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({
                            "name": "Locutor Radio",
                            "filename": "clip.wav",
                            "audio_base64": wav_b64,
                            "language": "es-MX"
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::CREATED);
        let j: serde_json::Value =
            serde_json::from_slice(&to_bytes(r.into_body(), 1024 * 1024).await.unwrap()).unwrap();
        uploaded_ids.push(j["voice"]["id"].as_str().unwrap().to_string());
    }
    assert_eq!(
        uploaded_ids,
        vec!["locutor_radio", "locutor_radio_2", "locutor_radio_3"]
    );

    // 2. PATCH /api/voices/{id} updates metadata; 404 on unknown
    let res_patch = router
        .clone()
        .oneshot(
            Request::builder()
                .method("PATCH")
                .uri("/api/voices/locutor_radio")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "name": "Locutor Radio CDMX",
                        "language": "es-MX",
                        "instruct": "warm deep Mexican broadcaster"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_patch.status(), StatusCode::OK);
    let patched: serde_json::Value =
        serde_json::from_slice(&to_bytes(res_patch.into_body(), 1024 * 1024).await.unwrap())
            .unwrap();
    assert_eq!(patched["name"], "Locutor Radio CDMX");
    assert_eq!(patched["instruct"], "warm deep Mexican broadcaster");

    let res_patch_404 = router
        .clone()
        .oneshot(
            Request::builder()
                .method("PATCH")
                .uri("/api/voices/nonexistent_voice")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::json!({ "name": "X" }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_patch_404.status(), StatusCode::NOT_FOUND);

    // 3. DELETE /api/voices/locutor_radio deletes DB row AND removes owned WAV under voices_custom/
    let owned_wav = tmp
        .path()
        .join("data")
        .join("voices_custom")
        .join("locutor_radio.wav");
    assert!(owned_wav.is_file());
    let res_del = router
        .clone()
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/api/voices/locutor_radio")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_del.status(), StatusCode::OK);
    assert!(!owned_wav.exists(), "custom WAV file should be removed on delete");

    let res_del_404 = router
        .clone()
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/api/voices/locutor_radio")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_del_404.status(), StatusCode::NOT_FOUND);

    // Deleting a director/refs voice MUST NEVER delete the original WAV on disk!
    let director_ref_wav = PathBuf::from(r"C:\Users\josel\Documents\voicestudios\director\refs\terror.wav");
    assert!(director_ref_wav.is_file());
    let res_del_ref = router
        .clone()
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/api/voices/terror")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_del_ref.status(), StatusCode::OK);
    assert!(
        director_ref_wav.is_file(),
        "director/refs original WAV MUST NEVER be deleted on disk!"
    );

    // 4. POST /api/voices/design — offline AI Voice Design via VoxCPM2 (ref_audio=None, description=...)
    let ev_before = evictions.load(Ordering::SeqCst);
    let res_design = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/voices/design")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "name": "Locutor Comercial MX",
                        "accent": "es-MX",
                        "gender": "male",
                        "style": "commercial",
                        "description": "deep warm resonant baritone",
                        "seed": 99,
                        "keep_warm": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_design.status(), StatusCode::CREATED);
    let design_json: serde_json::Value =
        serde_json::from_slice(&to_bytes(res_design.into_body(), 1024 * 1024).await.unwrap())
            .unwrap();
    assert_eq!(design_json["voice"]["id"], "locutor_comercial_mx");
    assert_eq!(design_json["voice"]["source"], "ai_designed");
    assert_eq!(design_json["voice"]["language"], "es-MX");
    let designed_wav = PathBuf::from(design_json["voice"]["ref_audio_path"].as_str().unwrap());
    assert!(designed_wav.is_file());
    assert_eq!(
        evictions.load(Ordering::SeqCst),
        ev_before,
        "voice design with keep_warm=true must keep VoxCPM2 warm"
    );

    let reqs = tts_spy.last_requests.lock().unwrap();
    let design_req = reqs.last().expect("design synth request");
    assert!(design_req.ref_audio.is_none(), "Voice Design must pass ref_audio=None");
    let desc = design_req.description.as_deref().unwrap_or("");
    assert!(desc.contains("Mexican Spanish"), "desc={desc}");
    assert!(desc.contains("deep warm resonant baritone"), "desc={desc}");
    assert!(
        desc.split_whitespace().count() <= 18,
        "Voice Design prompt must stay crisp (<=18 words, no 45-word soup!), got {} words: {desc}",
        desc.split_whitespace().count()
    );
    assert!(!design_req.text.trim().is_empty());
}

#[tokio::test]
async fn job_cancellation_and_jobs_listing_and_idle_vram_reaper() {
    struct SlowFakeTts {
        calls: AtomicUsize,
    }
    impl TtsEnginePort for SlowFakeTts {
        fn engine_id(&self) -> EngineId {
            EngineId::Voxcpm2
        }
        fn is_available(&self) -> bool {
            true
        }
        fn synthesize(&self, _req: &SynthRequest) -> Result<SynthOutput, DomainError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(120));
            let sr = 48_000u32;
            let samples: Vec<f32> = (0..(sr as usize / 2))
                .map(|i| 0.2 * (2.0 * std::f32::consts::PI * 300.0 * i as f32 / sr as f32).sin())
                .collect();
            Ok(SynthOutput {
                samples,
                sample_rate: sr,
                duration_sec: 0.5,
            })
        }
        fn shutdown(&self) -> Result<(), DomainError> {
            Ok(())
        }
    }

    let tmp = TempDir::new().unwrap();
    let real_root = PathBuf::from(r"C:\Users\josel\Documents\voicestudios");
    let mut paths = StudioPaths::from_root(real_root);
    paths.studio_db_path = tmp.path().join("studio.db");
    paths.projects_dir = tmp.path().join("studio_projects");
    paths.data_dir = tmp.path().join("data");
    // Avoid spawning real CPU Whisper Python processes on synthetic sine-wave test audio.
    paths.whisper_cache_dirs.clear();

    let playbooks = PlaybookCatalog::load_from_dir(&paths.playbooks_dir).unwrap();
    let evictions = Arc::new(AtomicUsize::new(0));
    let ev_clone = Arc::clone(&evictions);
    let vram = Arc::new(NvidiaVramGovernor::with_probe(Arc::new(|| {
        Ok((8188, 600, 7588))
    })));
    vram.register_evictor(Arc::new(move || {
        ev_clone.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }));

    let slow_tts = Arc::new(SlowFakeTts {
        calls: AtomicUsize::new(0),
    });
    let tts_ref = Arc::clone(&slow_tts);
    let master = Arc::new(FfmpegMaster::new());
    let repo = Arc::new(
        SqliteProjectRepository::open(
            paths.studio_db_path.clone(),
            paths.refs_dir.clone(),
            paths.legacy_omnivoice_db_path.clone(),
            paths.legacy_voices_dir.clone(),
        )
        .unwrap(),
    );
    let app = StudioApp::with_components(paths, playbooks, vram, slow_tts, master, repo).unwrap();
    let router = build_router(Arc::clone(&app));

    // 1. Start a 4-phrase job, verify GET /api/tts/jobs lists it, then cancel mid-run!
    let script_4 = "Uno.\n\nDos.\n\nTres.\n\nCuatro.";
    let res_gen = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/tts/generate")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "text": script_4,
                        "engine": "voxcpm2",
                        "voice_id": "terror",
                        "niche": "terror",
                        "seed": 55,
                        "master_enabled": false
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_gen.status(), StatusCode::ACCEPTED);
    let gen_json: serde_json::Value =
        serde_json::from_slice(&to_bytes(res_gen.into_body(), 1024 * 1024).await.unwrap())
            .unwrap();
    let job_id = gen_json["job_id"].as_str().unwrap().to_string();

    // GET /api/tts/jobs lists the active job for browser-refresh reattach!
    let res_jobs = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/tts/jobs")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_jobs.status(), StatusCode::OK);
    let jobs_list: serde_json::Value =
        serde_json::from_slice(&to_bytes(res_jobs.into_body(), 1024 * 1024).await.unwrap())
            .unwrap();
    assert!(jobs_list
        .as_array()
        .unwrap()
        .iter()
        .any(|j| j["job_id"] == job_id));

    // Wait briefly so phrase 1 starts, then cancel!
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    let res_cancel = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(format!("/api/tts/jobs/{job_id}/cancel"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_cancel.status(), StatusCode::OK);

    // Wait until worker reaches terminal `cancelled` state
    let mut final_status = String::new();
    for _ in 0..60 {
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
        let r = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/tts/jobs/{job_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let j: serde_json::Value =
            serde_json::from_slice(&to_bytes(r.into_body(), 1024 * 1024).await.unwrap()).unwrap();
        let st = j["status"].as_str().unwrap_or("").to_string();
        if st == "cancelled" || st == "completed" || st == "failed" {
            final_status = st;
            break;
        }
    }
    assert_eq!(final_status, "cancelled");
    assert!(
        tts_ref.calls.load(Ordering::SeqCst) < 4,
        "cancellation must stop before synthesizing all 4 phrases, synthesized={}",
        tts_ref.calls.load(Ordering::SeqCst)
    );

    // 2. Subsequent single-phrase job with keep_warm=true succeeds (tts_lock released cleanly!)
    //    and idle reaper evicts once idle threshold elapses!
    let ev_before = evictions.load(Ordering::SeqCst);
    let res_gen2 = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/tts/generate")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "text": "Una sola frase rápida.",
                        "engine": "voxcpm2",
                        "voice_id": "terror",
                        "niche": "terror",
                        "keep_warm": true,
                        "seed": 56,
                        "master_enabled": false
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let job2_id = serde_json::from_slice::<serde_json::Value>(
        &to_bytes(res_gen2.into_body(), 1024 * 1024).await.unwrap(),
    )
    .unwrap()["job_id"]
        .as_str()
        .unwrap()
        .to_string();

    for _ in 0..80 {
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
        if let Some(j) = app.get_job(&job2_id) {
            if j.status == vs_studio::app::JobStatus::Completed {
                break;
            }
        }
    }
    assert_eq!(evictions.load(Ordering::SeqCst), ev_before, "keep_warm=true keeps VRAM warm");
    assert!(
        !app.evict_if_idle(std::time::Duration::from_secs(300)).unwrap(),
        "must not evict before 5-min idle threshold"
    );
    assert!(
        app.evict_if_idle(std::time::Duration::ZERO).unwrap(),
        "idle reaper must evict once idle duration elapses"
    );
    assert_eq!(evictions.load(Ordering::SeqCst), ev_before + 1);
}

#[tokio::test]
async fn qwen3_tts_batched_api_saves_engine_and_evicts_mutually_on_engine_switch() {
    use vs_domain::ports::{VramGovernorPort, VramLeaseOwner};

    struct FakeQwen3BatchSpy {
        batch_sizes: std::sync::Mutex<Vec<usize>>,
        single_calls: AtomicUsize,
        shutdown_calls: AtomicUsize,
        last_temps: std::sync::Mutex<Vec<f64>>,
    }

    impl FakeQwen3BatchSpy {
        fn new() -> Self {
            Self {
                batch_sizes: std::sync::Mutex::new(Vec::new()),
                single_calls: AtomicUsize::new(0),
                shutdown_calls: AtomicUsize::new(0),
                last_temps: std::sync::Mutex::new(Vec::new()),
            }
        }
    }

    impl TtsEnginePort for FakeQwen3BatchSpy {
        fn engine_id(&self) -> EngineId {
            EngineId::Qwen3Tts
        }
        fn is_available(&self) -> bool {
            true
        }
        fn supports_batch(&self) -> bool {
            true
        }
        fn synthesize(&self, req: &SynthRequest) -> Result<SynthOutput, DomainError> {
            self.single_calls.fetch_add(1, Ordering::SeqCst);
            Ok(self.make_sine(req))
        }
        fn synthesize_batch(&self, reqs: &[SynthRequest]) -> Result<Vec<SynthOutput>, DomainError> {
            if let Ok(mut b) = self.batch_sizes.lock() {
                b.push(reqs.len());
            }
            if let Ok(mut t) = self.last_temps.lock() {
                for r in reqs {
                    if let Some(temp) = r.temperature {
                        t.push(temp);
                    }
                }
            }
            Ok(reqs.iter().map(|r| self.make_sine(r)).collect())
        }
        fn shutdown(&self) -> Result<(), DomainError> {
            self.shutdown_calls.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    impl FakeQwen3BatchSpy {
        fn make_sine(&self, req: &SynthRequest) -> SynthOutput {
            assert!(!req.text.contains('[') && !req.text.contains(']'));
            let sr = 24_000u32;
            let samples: Vec<f32> = (0..(sr as usize / 2))
                .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 360.0 * i as f32 / sr as f32).sin())
                .collect();
            SynthOutput {
                samples,
                sample_rate: sr,
                duration_sec: 0.5,
            }
        }
    }

    let tmp = TempDir::new().unwrap();
    let real_root = PathBuf::from(r"C:\Users\josel\Documents\voicestudios");
    let mut paths = StudioPaths::from_root(real_root);
    paths.studio_db_path = tmp.path().join("studio.db");
    paths.projects_dir = tmp.path().join("studio_projects");
    paths.data_dir = tmp.path().join("data");
    // Avoid spawning real CPU Whisper Python processes on synthetic sine-wave test audio.
    paths.whisper_cache_dirs.clear();

    let playbooks = PlaybookCatalog::load_from_dir(&paths.playbooks_dir).unwrap();
    let vram = Arc::new(NvidiaVramGovernor::with_probe(Arc::new(|| {
        Ok((8188, 650, 7538))
    })));

    let vox_spy = Arc::new(FakeSineTts::new());
    let qwen_spy = Arc::new(FakeQwen3BatchSpy::new());
    let qwen_for_evict = Arc::clone(&qwen_spy);
    let vox_evict_count = Arc::new(AtomicUsize::new(0));
    let vox_ev_clone = Arc::clone(&vox_evict_count);

    vram.register_evictor(Arc::new(move || qwen_for_evict.shutdown()));
    vram.register_evictor(Arc::new(move || {
        vox_ev_clone.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }));

    let master = Arc::new(FfmpegMaster::new());
    let repo = Arc::new(
        SqliteProjectRepository::open(
            paths.studio_db_path.clone(),
            paths.refs_dir.clone(),
            paths.legacy_omnivoice_db_path.clone(),
            paths.legacy_voices_dir.clone(),
        )
        .unwrap(),
    );

    let app = StudioApp::with_engines(
        paths,
        playbooks,
        Arc::clone(&vram) as Arc<dyn vs_domain::ports::VramGovernorPort>,
        Arc::clone(&vox_spy) as Arc<dyn TtsEnginePort>,
        Arc::clone(&qwen_spy) as Arc<dyn TtsEnginePort>,
        master,
        repo,
    )
    .unwrap();
    let router = build_router(Arc::clone(&app));

    // 1. Doctor reports qwen3_tts offline_ready & supports_batch=true
    let res_doc = router
        .clone()
        .oneshot(Request::builder().uri("/api/doctor").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(res_doc.status(), StatusCode::OK);
    let doc: serde_json::Value =
        serde_json::from_slice(&to_bytes(res_doc.into_body(), 1024 * 1024).await.unwrap()).unwrap();
    assert!(doc["qwen3_tts"]["supports_batch"].as_bool().unwrap());
    assert!(doc["qwen3_tts"]["venv_python_exists"].as_bool().unwrap());
    assert!(doc["qwen3_tts"]["snapshot_dir"].as_str().is_some());

    // Default voice preference is flagship multi-style pack narrador_david_mx
    assert_eq!(
        app.pick_default_voice_for_niche("terror", None).unwrap().as_deref(),
        Some("narrador_david_mx")
    );

    // 2. Generate 5-paragraph story with engine="qwen3_tts", continuous_take=false & batch_size=3 -> calls synthesize_batch([3, 2])!
    let story_5 = concat!(
        "[thoughtful] Primera línea del valle de Santa Elena.\n\n",
        "[tense] Segunda línea cargada de suspenso.\n\n",
        "[whisper] Tercera línea susurrada cerca del micrófono.\n\n",
        "[slow] Cuarta línea pausada con peso dramático.\n\n",
        "[dramatic] Quinta línea de remate cinematográfico."
    );
    let res_gen = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/tts/generate")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "text": story_5,
                        "engine": "qwen3_tts",
                        "voice_id": "locutor_mx_jorge",
                        "continuous_take": false,
                        "batch_size": 3,
                        "temperature": 0.75,
                        "seed": 42,
                        "keep_warm": true,
                        "master_enabled": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_gen.status(), StatusCode::ACCEPTED);
    let job_id = serde_json::from_slice::<serde_json::Value>(
        &to_bytes(res_gen.into_body(), 1024 * 1024).await.unwrap(),
    )
    .unwrap()["job_id"]
        .as_str()
        .unwrap()
        .to_string();

    let mut qwen_job = serde_json::Value::Null;
    for _ in 0..100 {
        tokio::time::sleep(std::time::Duration::from_millis(40)).await;
        let r = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/tts/jobs/{job_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let j: serde_json::Value =
            serde_json::from_slice(&to_bytes(r.into_body(), 1024 * 1024).await.unwrap()).unwrap();
        if j["status"] == "completed" || j["status"] == "failed" {
            qwen_job = j;
            break;
        }
    }
    assert_eq!(qwen_job["status"], "completed", "got {qwen_job}");
    assert_eq!(qwen_job["speech"]["engine"], "qwen3_tts");
    assert_eq!(qwen_job["speech"]["voice_id"], "locutor_mx_jorge");
    assert_eq!(*qwen_spy.batch_sizes.lock().unwrap(), vec![3, 2]);
    assert_eq!(qwen_spy.single_calls.load(Ordering::SeqCst), 0);
    assert_eq!(vox_spy.calls.load(Ordering::SeqCst), 0);
    // Dynamic per-phrase sampling grounds 3rd-person default narration at base - 0.03 (0.75 -> 0.72)
    assert!(qwen_spy
        .last_temps
        .lock()
        .unwrap()
        .iter()
        .all(|t| (*t - 0.72).abs() < 0.01));
    assert_eq!(
        vram.status().unwrap().active_owner,
        Some(VramLeaseOwner::Qwen3Sidecar)
    );

    // 3. Switching to engine="voxcpm2" MUST automatically evict Qwen3Sidecar BEFORE VoxCPM2 runs!
    let qwen_shutdowns_before = qwen_spy.shutdown_calls.load(Ordering::SeqCst);
    let res_vox = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/tts/generate")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "text": "Una sola frase de cambio de motor.",
                        "engine": "voxcpm2",
                        "voice_id": "locutor_mx_jorge",
                        "keep_warm": true,
                        "seed": 42,
                        "master_enabled": false
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_vox.status(), StatusCode::ACCEPTED);
    let vox_job_id = serde_json::from_slice::<serde_json::Value>(
        &to_bytes(res_vox.into_body(), 1024 * 1024).await.unwrap(),
    )
    .unwrap()["job_id"]
        .as_str()
        .unwrap()
        .to_string();

    let mut vox_job = serde_json::Value::Null;
    for _ in 0..100 {
        tokio::time::sleep(std::time::Duration::from_millis(40)).await;
        let r = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/tts/jobs/{vox_job_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let j: serde_json::Value =
            serde_json::from_slice(&to_bytes(r.into_body(), 1024 * 1024).await.unwrap()).unwrap();
        if j["status"] == "completed" || j["status"] == "failed" {
            vox_job = j;
            break;
        }
    }
    assert_eq!(vox_job["status"], "completed", "got {vox_job}");
    assert_eq!(vox_job["speech"]["engine"], "voxcpm2");
    assert!(
        qwen_spy.shutdown_calls.load(Ordering::SeqCst) > qwen_shutdowns_before,
        "switching to voxcpm2 must auto-evict qwen3_tts from VRAM first!"
    );
    assert_eq!(
        vram.status().unwrap().active_owner,
        Some(VramLeaseOwner::VoxCpm2Sidecar)
    );
    // Untagged auto-accent phrase on VoxCPM2 must pass instruct=None for continuation lock!
    let vox_reqs = vox_spy.last_requests.lock().unwrap();
    assert_eq!(vox_reqs.len(), 1);
    assert!(
        vox_reqs[0].instruct.is_none(),
        "untagged auto-accent phrase must use VoxCPM2 continuation mode (instruct=None), got {:?}",
        vox_reqs[0].instruct
    );
}

#[tokio::test]
async fn multi_style_voice_pack_endpoints_and_heterogeneous_tts_routing() {
    use base64::Engine;

    struct HeteroQwen3Spy {
        batches: std::sync::Mutex<Vec<Vec<SynthRequest>>>,
    }

    impl HeteroQwen3Spy {
        fn new() -> Self {
            Self {
                batches: std::sync::Mutex::new(Vec::new()),
            }
        }
    }

    impl TtsEnginePort for HeteroQwen3Spy {
        fn engine_id(&self) -> EngineId {
            EngineId::Qwen3Tts
        }
        fn is_available(&self) -> bool {
            true
        }
        fn supports_batch(&self) -> bool {
            true
        }
        fn synthesize(&self, req: &SynthRequest) -> Result<SynthOutput, DomainError> {
            Ok(self.make_tone(req))
        }
        fn synthesize_batch(&self, reqs: &[SynthRequest]) -> Result<Vec<SynthOutput>, DomainError> {
            if let Ok(mut guard) = self.batches.lock() {
                guard.push(reqs.to_vec());
            }
            Ok(reqs.iter().map(|r| self.make_tone(r)).collect())
        }
        fn shutdown(&self) -> Result<(), DomainError> {
            Ok(())
        }
    }

    impl HeteroQwen3Spy {
        fn make_tone(&self, _req: &SynthRequest) -> SynthOutput {
            let sr = 24_000u32;
            let samples: Vec<f32> = (0..(sr as usize / 2))
                .map(|i| 0.28 * (2.0 * std::f32::consts::PI * 340.0 * i as f32 / sr as f32).sin())
                .collect();
            SynthOutput {
                samples,
                sample_rate: sr,
                duration_sec: 0.5,
            }
        }
    }

    let tmp = TempDir::new().unwrap();
    let real_root = PathBuf::from(r"C:\Users\josel\Documents\voicestudios");
    let mut paths = StudioPaths::from_root(real_root);
    paths.studio_db_path = tmp.path().join("studio.db");
    paths.projects_dir = tmp.path().join("studio_projects");
    paths.data_dir = tmp.path().join("data");
    // Avoid spawning real CPU Whisper Python processes on synthetic sine-wave test audio.
    paths.whisper_cache_dirs.clear();

    let playbooks = PlaybookCatalog::load_from_dir(&paths.playbooks_dir).unwrap();
    let vram = Arc::new(NvidiaVramGovernor::with_probe(Arc::new(|| {
        Ok((8188, 600, 7588))
    })));
    let vox_spy = Arc::new(FakeSineTts::new());
    let qwen_spy = Arc::new(HeteroQwen3Spy::new());
    let master = Arc::new(FfmpegMaster::new());
    let repo = Arc::new(
        SqliteProjectRepository::open(
            paths.studio_db_path.clone(),
            paths.refs_dir.clone(),
            paths.legacy_omnivoice_db_path.clone(),
            paths.legacy_voices_dir.clone(),
        )
        .unwrap(),
    );

    let app = StudioApp::with_engines(
        paths,
        playbooks,
        vram,
        vox_spy,
        Arc::clone(&qwen_spy) as Arc<dyn TtsEnginePort>,
        master,
        repo,
    )
    .unwrap();
    let router = build_router(app);

    // 1. UI contains modal-voice-pack, NO top #tag-ribbon, and HAS #btn-autotag-chevron popover with categorized tag palette
    let res_html = router
        .clone()
        .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let html_str = String::from_utf8_lossy(
        &to_bytes(res_html.into_body(), 1024 * 1024).await.unwrap(),
    )
    .into_owned();
    assert!(html_str.contains("modal-voice-pack"));
    assert!(
        !html_str.contains("id=\"tag-ribbon\""),
        "top #tag-ribbon above editor must be removed"
    );
    assert!(
        html_str.contains("id=\"btn-autotag-chevron\""),
        "split-button chevron #btn-autotag-chevron must exist"
    );
    assert!(
        html_str.contains("id=\"autotag-popover\""),
        "upward popover #autotag-popover must exist"
    );
    assert!(
        html_str.contains("id=\"btn-polish-script\""),
        "polish punctuation ghost button #btn-polish-script must exist"
    );
    assert!(html_str.contains("Whisper"));

    // 2. Style & Reaction pack management endpoints on locutor_mx_jorge
    let tone_wav = vs_domain::audio_prep::encode_wav_s16le(
        &(0..24_000)
            .map(|i| 0.3 * (2.0 * std::f32::consts::PI * 300.0 * i as f32 / 24_000.0).sin())
            .collect::<Vec<_>>(),
        24_000,
    );
    let wav_b64 = base64::engine::general_purpose::STANDARD.encode(&tone_wav);

    let res_style = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/voices/locutor_mx_jorge/styles/whisper")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "filename": "jorge_whisper.wav",
                        "audio_base64": wav_b64,
                        "ref_text": "Susurro de prueba para Jorge."
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(res_style.status().is_success(), "style upload failed: {}", res_style.status());
    let style_json: serde_json::Value =
        serde_json::from_slice(&to_bytes(res_style.into_body(), 1024 * 1024).await.unwrap())
            .unwrap();
    assert_eq!(style_json["style_key"], "whisper");
    assert_eq!(style_json["ref_text"], "Susurro de prueba para Jorge.");

    // Preview style clip with HTTP 206 Range!
    let res_style_prev = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/voices/locutor_mx_jorge/styles/whisper/preview")
                .header("range", "bytes=0-255")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_style_prev.status(), StatusCode::PARTIAL_CONTENT);

    // Invalid style key -> 400
    let res_bad_style = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/voices/locutor_mx_jorge/styles/opera")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({ "filename": "x.wav", "audio_base64": wav_b64 }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_bad_style.status(), StatusCode::BAD_REQUEST);

    // Upload reaction clip & preview with HTTP 206 Range
    let res_react = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/voices/locutor_mx_jorge/reactions/sigh")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "filename": "jorge_sigh.wav",
                        "audio_base64": wav_b64
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(res_react.status().is_success());

    let res_react_prev = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/voices/locutor_mx_jorge/reactions/sigh/preview")
                .header("range", "bytes=0-255")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_react_prev.status(), StatusCode::PARTIAL_CONTENT);

    // Delete style & reaction
    let res_del_style = router
        .clone()
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/api/voices/locutor_mx_jorge/styles/whisper")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_del_style.status(), StatusCode::OK);

    let res_del_react = router
        .clone()
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/api/voices/locutor_mx_jorge/reactions/sigh")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_del_react.status(), StatusCode::OK);

    // 3. POST /api/tts/generate with narrador_david_mx routes phrases to distinct style clips + reactions!
    let multi_style_script = concat!(
        "[thoughtful] En el valle nadie duerme.\n\n",
        "[sighs] Todos fingen que no pasa nada.\n\n",
        "[dramatic] Pero la puerta se abrio sola.\n\n",
        "[whisper] No digas su nombre en voz alta.\n\n",
        "[chuckles] Creiste que era solo un cuento."
    );

    let res_gen = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/tts/generate")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "text": multi_style_script,
                        "engine": "qwen3_tts",
                        "voice_id": "narrador_david_mx",
                        "continuous_take": false,
                        "reaction_sfx": true,
                        "batch_size": 3,
                        "temperature": 0.78,
                        "seed": 42,
                        "master_enabled": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_gen.status(), StatusCode::ACCEPTED);
    let job_id = serde_json::from_slice::<serde_json::Value>(
        &to_bytes(res_gen.into_body(), 1024 * 1024).await.unwrap(),
    )
    .unwrap()["job_id"]
        .as_str()
        .unwrap()
        .to_string();

    let mut done = serde_json::Value::Null;
    for _ in 0..100 {
        tokio::time::sleep(std::time::Duration::from_millis(40)).await;
        let r = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/tts/jobs/{job_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let j: serde_json::Value =
            serde_json::from_slice(&to_bytes(r.into_body(), 1024 * 1024).await.unwrap()).unwrap();
        if j["status"] == "completed" || j["status"] == "failed" {
            done = j;
            break;
        }
    }
    assert_eq!(done["status"], "completed", "got {done}");

    // Verify GPU batches use balanced cross-style length-sorted chunking:
    // 5 phrases across 4 styles with batch_size=3 -> 2 batches [3, 2], preserving EVERY item's
    // exact style ref_audio inside the heterogeneous batch!
    let batches = qwen_spy.batches.lock().unwrap();
    assert_eq!(
        batches.len(),
        2,
        "5 phrases across 4 styles with batch_size=3 must run in 2 balanced cross-style batches"
    );
    assert_eq!(batches[0].len(), 3);
    assert_eq!(batches[1].len(), 2);

    let ref_name = |r: &SynthRequest| -> String {
        r.ref_audio
            .as_ref()
            .unwrap()
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned()
    };
    let mut ref_names: Vec<String> = batches.iter().flat_map(|b| b.iter().map(ref_name)).collect();
    ref_names.sort();
    assert_eq!(
        ref_names,
        vec![
            "style_amused.wav",
            "style_default.wav",
            "style_default.wav",
            "style_dramatic.wav",
            "style_whisper.wav",
        ]
    );

    // Verify phrases_json records resolved_style & resolved_reaction for the Acting Breakdown UI!
    let saved_phrases: Vec<serde_json::Value> =
        serde_json::from_str(done["speech"]["phrases_json"].as_str().unwrap()).unwrap();
    assert_eq!(saved_phrases[0]["resolved_style"], "default");
    assert!(saved_phrases[0]["resolved_reaction"].is_null());
    assert_eq!(saved_phrases[1]["resolved_style"], "default");
    assert_eq!(saved_phrases[1]["resolved_reaction"], "sigh");
    assert_eq!(saved_phrases[2]["resolved_style"], "dramatic");
    assert_eq!(saved_phrases[3]["resolved_style"], "whisper");
    assert_eq!(saved_phrases[4]["resolved_style"], "amused");
    assert_eq!(saved_phrases[4]["resolved_reaction"], "chuckle");

    // Mastered audio duration reflects ~5.9s raw * (1 / 0.88) automatic terror-niche pacing => ~6.7s!
    let dur = done["speech"]["duration_seconds"].as_f64().unwrap();
    assert!(
        (6.2..=7.2).contains(&dur),
        "expected ~6.7s mastered terror-paced audio (0.88x niche multiplier), got {dur:.3}s"
    );
}

#[tokio::test]
async fn polish_script_api_expanded_28_tags_api_and_refined_elevenlabs_ui_popover() {
    let (router, _tmp, _evictions, _tts) = make_test_router();

    // 1. GET /api/tags returns >= 28 tags with categories, style_bucket, reaction_sound, example_token
    let res_tags = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/tags")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_tags.status(), StatusCode::OK);
    let tags_json: serde_json::Value =
        serde_json::from_slice(&to_bytes(res_tags.into_body(), 1024 * 1024).await.unwrap())
            .unwrap();
    let arr = tags_json.as_array().unwrap();
    assert!(arr.len() >= 28, "expected >= 28 tags, got {}", arr.len());

    let mut categories = std::collections::HashSet::new();
    for item in arr {
        assert!(item["canonical"].as_str().is_some());
        assert!(item["label_es"].as_str().is_some());
        assert!(item["description_es"].as_str().is_some());
        assert!(item["style_bucket"].as_str().is_some());
        assert!(item["example_token"].as_str().is_some());
        categories.insert(item["category"].as_str().unwrap().to_string());
    }
    for req_cat in ["acting", "intimacy", "reaction", "pacing"] {
        assert!(
            categories.contains(req_cat),
            "missing category '{req_cat}' in /api/tags: {categories:?}"
        );
    }
    let pause_short = arr.iter().find(|t| t["canonical"] == "pause_short").unwrap();
    assert_eq!(pause_short["example_token"], "[pause 300ms]");
    let pause_long = arr.iter().find(|t| t["canonical"] == "pause_long").unwrap();
    assert_eq!(pause_long["example_token"], "[pause 1s]");

    // 2. POST /api/polish-script fixes messy Spanish script without altering words
    let messy = "hacer un pacto...hasta que reclama lo suyo\n\n[chuckles] de verdad crees que eso funciona? corre ahora mismo!";
    let res_polish = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/polish-script")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::json!({ "text": messy }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_polish.status(), StatusCode::OK);
    let polish_json: serde_json::Value =
        serde_json::from_slice(&to_bytes(res_polish.into_body(), 1024 * 1024).await.unwrap())
            .unwrap();
    let polished_text = polish_json["polished_text"].as_str().unwrap();
    assert!(polished_text.contains("Hacer un pacto... hasta que reclama lo suyo."));
    assert!(polished_text.contains("[chuckles] ¿De verdad crees que eso funciona?"));
    assert!(polished_text.contains("¡Corre ahora mismo!"));
    assert!(
        !polish_json["changes_applied"].as_array().unwrap().is_empty(),
        "expected non-empty changes_applied"
    );

    // 3. POST /api/auto-tag polishes punctuation first by default and returns polish_changes (with zero static reaction SFX!)
    let res_auto = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/auto-tag")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "text": "hacer un pacto con el diablo...hasta que reclama lo suyo\n\nMateo camino en silencio. Nadie dijo una palabra.\n\nMateo dijo: «de verdad crees que eso funciona?»",
                        "niche": "terror"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_auto.status(), StatusCode::OK);
    let auto_json: serde_json::Value =
        serde_json::from_slice(&to_bytes(res_auto.into_body(), 1024 * 1024).await.unwrap())
            .unwrap();
    let tagged_text = auto_json["tagged_text"].as_str().unwrap();
    assert!(tagged_text.contains("¿de verdad") || tagged_text.contains("¿De verdad"));
    assert!(!tagged_text.contains("[sighs]"));
    assert!(!auto_json["polish_changes"].as_array().unwrap().is_empty());

    // 4. GET / HTML verifies NO top #tag-ribbon above editor & HAS #btn-autotag-chevron popover with 4 categories
    let res_html = router
        .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(res_html.status(), StatusCode::OK);
    let html_str = String::from_utf8_lossy(
        &to_bytes(res_html.into_body(), 1024 * 1024).await.unwrap(),
    )
    .into_owned();
    assert!(!html_str.contains("id=\"tag-ribbon\""));
    assert!(!html_str.contains("id=\"btn-toggle-ribbon\""));
    assert!(html_str.contains("id=\"btn-autotag-chevron\""));
    assert!(html_str.contains("id=\"autotag-popover\""));
    assert!(html_str.contains("id=\"autotag-palette-slot\""));
    assert!(html_str.contains("id=\"inp-tag-search\""));
    assert!(html_str.contains("id=\"chk-polish-on-autotag\""));
    assert!(html_str.contains("id=\"btn-polish-script\""));
}

#[tokio::test]
async fn popover_portal_no_fake_credit_ring_reread_autotag_passes_and_competing_apps_api() {
    let (router, _tmp, _evictions, _tts) = make_test_router();

    // 1. GET / HTML: NO fake credit ring / 50,000 limit; #autotag-popover is direct child of <body> (outside .editor-bottom-bar)
    let res_html = router
        .clone()
        .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(res_html.status(), StatusCode::OK);
    let html_str = String::from_utf8_lossy(
        &to_bytes(res_html.into_body(), 1024 * 1024).await.unwrap(),
    )
    .into_owned();

    assert!(
        !html_str.contains("char-ring")
            && !html_str.contains("char-ring-progress")
            && !html_str.contains("char-ring-fill")
            && !html_str.contains("/ 50,000")
            && !html_str.contains("/ 50.000"),
        "fake SaaS credit ring & / 50.000 limit must be completely removed from index.html"
    );
    assert!(
        html_str.contains("id=\"studio-metrics\""),
        "honest local studio metrics #studio-metrics must exist"
    );
    assert!(
        html_str.contains("3 (Óptimo 8GB)"),
        "batch size 3 must be clearly marked as 3 (Óptimo 8GB)"
    );

    // Verify #autotag-popover is placed AFTER #studio-root / views (direct child of <body> beside modals, NOT inside .editor-bottom-bar!)
    let editor_bar_pos = html_str
        .find("class=\"editor-bottom-bar\"")
        .expect("editor-bottom-bar present");
    let view_doctor_pos = html_str
        .find("id=\"view-doctor\"")
        .expect("view-doctor present");
    let modal_upload_pos = html_str
        .find("id=\"modal-upload-voice\"")
        .expect("modal-upload-voice present");
    let popover_pos = html_str
        .find("id=\"autotag-popover\"")
        .expect("autotag-popover present");
    assert!(
        popover_pos > editor_bar_pos && popover_pos > view_doctor_pos && popover_pos < modal_upload_pos + 20_000,
        "#autotag-popover must be moved out of .editor-bottom-bar to a direct child of <body> beside modals (bar={editor_bar_pos}, doctor={view_doctor_pos}, popover={popover_pos})"
    );

    // 2. GET /styles.css: fixed z-index 9999 solid white popover, explicit z-index on .editor-bottom-bar, no .char-ring
    let res_css = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/styles.css")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_css.status(), StatusCode::OK);
    let css_str = String::from_utf8_lossy(
        &to_bytes(res_css.into_body(), 1024 * 1024).await.unwrap(),
    )
    .into_owned();
    assert!(!css_str.contains(".char-ring"), ".char-ring CSS must be removed");
    assert!(css_str.contains("#autotag-popover") && css_str.contains("z-index: 9999"));
    assert!(css_str.contains("position: fixed"));

    // 3. POST /api/auto-tag honors pass_variant 0, 1, 2 returning distinct pass_labels & tagged_text
    let raw = concat!(
        "Hacer un pacto con el diablo parece un cuento de viejos... hasta que empieza a reclamar lo suyo.\n\n",
        "En Santa Elena todos saben la regla: si caminas de noche, jamás toques la ceniza.\n\n",
        "Don Germán pasaba riéndose: «Qué bonito tu polvo, Mateo.»\n\n",
        "Esa noche Mateo salió hacia el lindero."
    );
    let mut seen_texts = std::collections::HashSet::new();
    let expected_labels = ["Equilibrado", "Cinematográfico", "Íntimo"];
    let mut prev_text = raw.to_string();
    for (variant, expected_label) in expected_labels.iter().enumerate() {
        let res = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/auto-tag")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({
                            "text": prev_text,
                            "niche": "terror",
                            "polish": true,
                            "pass_variant": variant
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let j: serde_json::Value =
            serde_json::from_slice(&to_bytes(res.into_body(), 1024 * 1024).await.unwrap()).unwrap();
        assert_eq!(j["pass_variant"], variant);
        assert_eq!(j["pass_label"], *expected_label);
        let tt = j["tagged_text"].as_str().unwrap().to_string();
        assert!(seen_texts.insert(tt.clone()), "pass {variant} duplicated prior pass text: {tt}");
        prev_text = tt;
    }

    // 4. GET /api/doctor exposes vram.competing_apps array
    let res_doc = router
        .oneshot(
            Request::builder()
                .uri("/api/doctor")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_doc.status(), StatusCode::OK);
    let doc: serde_json::Value =
        serde_json::from_slice(&to_bytes(res_doc.into_body(), 1024 * 1024).await.unwrap()).unwrap();
    assert!(
        doc["vram"]["competing_apps"].is_array(),
        "GET /api/doctor must expose vram.competing_apps array, got: {}",
        doc["vram"]
    );
}

#[tokio::test]
async fn qwen3_batch_sorts_by_style_and_char_length_preserves_order_and_prunes_cache_and_jobs() {
    use vs_studio::app::{prune_phrase_cache_lru, GenerationJob, JobStatus};

    struct LengthOrderQwen3Spy {
        batches: std::sync::Mutex<Vec<Vec<(String, String)>>>,
    }

    impl TtsEnginePort for LengthOrderQwen3Spy {
        fn engine_id(&self) -> EngineId {
            EngineId::Qwen3Tts
        }
        fn is_available(&self) -> bool {
            true
        }
        fn supports_batch(&self) -> bool {
            true
        }
        fn synthesize(&self, _req: &SynthRequest) -> Result<SynthOutput, DomainError> {
            unreachable!("batch path should be used")
        }
        fn synthesize_batch(&self, reqs: &[SynthRequest]) -> Result<Vec<SynthOutput>, DomainError> {
            let entry: Vec<(String, String)> = reqs
                .iter()
                .map(|r| {
                    let style = r
                        .ref_audio
                        .as_ref()
                        .and_then(|p| p.file_name())
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_string();
                    (style, r.text.clone())
                })
                .collect();
            self.batches.lock().unwrap().push(entry);

            let sr = 24_000u32;
            Ok(reqs
                .iter()
                .map(|r| {
                    // Distinct duration per phrase length so timestamp verification is airtight
                    let secs = 0.30 + (r.text.chars().count() as f32) * 0.005;
                    let n = (sr as f32 * secs) as usize;
                    let samples: Vec<f32> = (0..n)
                        .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 330.0 * i as f32 / sr as f32).sin())
                        .collect();
                    SynthOutput {
                        samples,
                        sample_rate: sr,
                        duration_sec: secs,
                    }
                })
                .collect())
        }
        fn shutdown(&self) -> Result<(), DomainError> {
            Ok(())
        }
    }

    let tmp = TempDir::new().unwrap();
    let real_root = PathBuf::from(r"C:\Users\josel\Documents\voicestudios");
    let mut paths = StudioPaths::from_root(real_root);
    paths.studio_db_path = tmp.path().join("studio.db");
    paths.projects_dir = tmp.path().join("studio_projects");
    paths.data_dir = tmp.path().join("data");
    // Avoid spawning real CPU Whisper Python processes on synthetic sine-wave test audio.
    paths.whisper_cache_dirs.clear();

    let playbooks = PlaybookCatalog::load_from_dir(&paths.playbooks_dir).unwrap();
    let vram = Arc::new(NvidiaVramGovernor::with_probe(Arc::new(|| {
        Ok((8188, 600, 7588))
    })));
    let vox_spy = Arc::new(FakeSineTts::new());
    let qwen_spy = Arc::new(LengthOrderQwen3Spy {
        batches: std::sync::Mutex::new(Vec::new()),
    });
    let master = Arc::new(FfmpegMaster::new());
    let repo = Arc::new(
        SqliteProjectRepository::open(
            paths.studio_db_path.clone(),
            paths.refs_dir.clone(),
            paths.legacy_omnivoice_db_path.clone(),
            paths.legacy_voices_dir.clone(),
        )
        .unwrap(),
    );

    let app = StudioApp::with_engines(
        paths.clone(),
        playbooks,
        vram,
        vox_spy,
        Arc::clone(&qwen_spy) as Arc<dyn TtsEnginePort>,
        master,
        repo,
    )
    .unwrap();
    let router = build_router(Arc::clone(&app));

    // 6 phrases intentionally scrambled by style & length:
    // 1: default LONG (~78 chars)
    // 2: dramatic MEDIUM (~34 chars)
    // 3: default SHORT (~11 chars)
    // 4: dramatic LONG (~74 chars)
    // 5: default MEDIUM (~36 chars)
    // 6: dramatic SHORT (~12 chars)
    let script = concat!(
        "[thoughtful] Esta es la primera frase narrativa bastante larga para probar el ordenamiento.\n\n",
        "[dramatic] Una frase dramatica de largo medio.\n\n",
        "[thoughtful] Corta uno.\n\n",
        "[dramatic] Esta frase dramatica es mucho mas extensa que las otras para verificar L2.\n\n",
        "[thoughtful] Frase narrativa de longitud mediana.\n\n",
        "[dramatic] Fin rapido."
    );

    let res_gen = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/tts/generate")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "text": script,
                        "engine": "qwen3_tts",
                        "voice_id": "narrador_david_mx",
                        "continuous_take": false,
                        "batch_size": 3,
                        "temperature": 0.72,
                        "seed": 42,
                        "master_enabled": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_gen.status(), StatusCode::ACCEPTED);
    let job_id = serde_json::from_slice::<serde_json::Value>(
        &to_bytes(res_gen.into_body(), 1024 * 1024).await.unwrap(),
    )
    .unwrap()["job_id"]
        .as_str()
        .unwrap()
        .to_string();

    let mut done = serde_json::Value::Null;
    for _ in 0..100 {
        tokio::time::sleep(std::time::Duration::from_millis(40)).await;
        let r = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/tts/jobs/{job_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let j: serde_json::Value =
            serde_json::from_slice(&to_bytes(r.into_body(), 1024 * 1024).await.unwrap()).unwrap();
        if j["status"] == "completed" || j["status"] == "failed" {
            done = j;
            break;
        }
    }
    assert_eq!(done["status"], "completed", "got {done}");

    // 1. Cross-style batches MUST be sorted ascending by char length and execute phrase #1's batch FIRST!
    let batches = qwen_spy.batches.lock().unwrap();
    assert_eq!(batches.len(), 2);
    assert_eq!(batches[0].len(), 3);
    assert_eq!(batches[1].len(), 3);

    // Batch 0: contains phrase #1 (longest, index 0) paired with the next-longest phrases across styles (36 < 74 < 78)
    assert!(
        batches[0].iter().any(|(_, t)| t.contains("primera frase narrativa")),
        "batch 0 must include phrase #1 for progressive playback"
    );
    assert!(batches[0][0].1.chars().count() < batches[0][1].1.chars().count());
    assert!(batches[0][1].1.chars().count() < batches[0][2].1.chars().count());
    assert!(
        batches[0].iter().any(|(s, _)| s == "style_default.wav")
            && batches[0].iter().any(|(s, _)| s == "style_dramatic.wav"),
        "batch 0 must pair compatible lengths across styles"
    );

    // Batch 1: shortest phrases across styles sorted short -> medium (10 < 11 < 35)
    assert!(batches[1][0].1.chars().count() < batches[1][1].1.chars().count());
    assert!(batches[1][1].1.chars().count() < batches[1][2].1.chars().count());
    assert!(
        batches[1].iter().any(|(s, _)| s == "style_default.wav")
            && batches[1].iter().any(|(s, _)| s == "style_dramatic.wav"),
        "batch 1 must pair compatible lengths across styles"
    );

    // 2. Final captions & speech phrases MUST remain in EXACT original script order (1..=6) with strictly monotonic timestamps!
    let cap_segs = done["report"]["captions"]["segments"].as_array().unwrap();
    assert_eq!(cap_segs.len(), 6);
    assert!(cap_segs[0]["text"].as_str().unwrap().contains("primera frase narrativa"));
    assert!(cap_segs[1]["text"].as_str().unwrap().contains("dramatica de largo medio"));
    assert!(cap_segs[2]["text"].as_str().unwrap().contains("Corta uno"));
    assert!(cap_segs[3]["text"].as_str().unwrap().contains("mucho mas extensa"));
    assert!(cap_segs[4]["text"].as_str().unwrap().contains("longitud mediana"));
    assert!(cap_segs[5]["text"].as_str().unwrap().contains("Fin rapido"));
    for i in 1..6 {
        assert!(
            cap_segs[i]["start"].as_f64().unwrap() > cap_segs[i - 1]["end"].as_f64().unwrap(),
            "timestamps must stay strictly monotonic in script order"
        );
    }

    // 3. Speech directory cleanup: tmp/ & narration_raw.wav deleted; narration.wav, captions.json, report.json, segments/ kept!
    let speech_id = done["speech"]["id"].as_str().unwrap();
    let speech_dir = paths.projects_dir.join("speeches").join(speech_id);
    assert!(!speech_dir.join("tmp").exists());
    assert!(!speech_dir.join("narration_raw.wav").exists());
    assert!(speech_dir.join("narration.wav").is_file());
    assert!(speech_dir.join("captions.json").is_file());
    assert!(speech_dir.join("report.json").is_file());
    assert!(speech_dir.join("segments").is_dir());

    // 4. Phrase cache LRU pruner removes oldest entries first when exceeding budget
    let lru_dir = tmp.path().join("lru_cache_test");
    std::fs::create_dir_all(&lru_dir).unwrap();
    let f_old = lru_dir.join("old.wav");
    let f_mid = lru_dir.join("mid.wav");
    let f_new = lru_dir.join("new.wav");
    std::fs::write(&f_old, vec![1u8; 4000]).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(30));
    std::fs::write(&f_mid, vec![2u8; 4000]).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(30));
    std::fs::write(&f_new, vec![3u8; 4000]).unwrap();

    let evicted = prune_phrase_cache_lru(&lru_dir, 8500).expect("lru prune");
    assert_eq!(evicted, 1);
    assert!(!f_old.exists(), "oldest entry must be evicted first");
    assert!(f_mid.exists());
    assert!(f_new.exists());

    // 5. StudioApp finished job pruning keeps <= 30 finished jobs + preserves active jobs
    {
        let mut jobs = app.jobs.lock().unwrap();
        for i in 0..40usize {
            let jid = format!("done_job_{i:02}");
            jobs.insert(
                jid.clone(),
                GenerationJob {
                    job_id: jid,
                    status: JobStatus::Completed,
                    phase: "Listo".into(),
                    current_phrase: 1,
                    total_phrases: 1,
                    cache_hits: 0,
                    synthesized_count: 1,
                    prompt_cache_hits: 0,
                    rolling_hits: 0,
                    ready_segments: Vec::new(),
                    current_tag: None,
                    percent: 100,
                    speech: None,
                    audio_url: None,
                    captions_url: None,
                    report: None,
                    error: None,
                    created_at: format!("2026-01-01T00:00:{i:02}Z"),
                },
            );
        }
        jobs.insert(
            "active_running_job".into(),
            GenerationJob {
                job_id: "active_running_job".into(),
                status: JobStatus::Running,
                phase: "Running".into(),
                current_phrase: 0,
                total_phrases: 1,
                cache_hits: 0,
                synthesized_count: 0,
                prompt_cache_hits: 0,
                rolling_hits: 0,
                ready_segments: Vec::new(),
                current_tag: None,
                percent: 10,
                speech: None,
                audio_url: None,
                captions_url: None,
                report: None,
                error: None,
                created_at: "2025-01-01T00:00:00Z".into(),
            },
        );
    }
    app.prune_finished_jobs(30);
    let jobs_after = app.jobs.lock().unwrap();
    let finished_count = jobs_after
        .values()
        .filter(|j| matches!(j.status, JobStatus::Completed | JobStatus::Failed | JobStatus::Cancelled))
        .count();
    assert_eq!(finished_count, 30, "finished jobs must be pruned to at most 30");
    assert!(
        jobs_after.contains_key("active_running_job"),
        "active running job must never be pruned"
    );
    assert!(
        jobs_after.contains_key("done_job_39"),
        "newest finished jobs must be retained"
    );
    assert!(
        !jobs_after.contains_key("done_job_00"),
        "oldest finished jobs must be pruned"
    );
}

#[tokio::test]
async fn wave2_exports_wav_mp3_srt_vtt_json_single_phrase_reroll_and_ui_contracts() {
    let (router, _tmp, _evictions, tts_spy) = make_test_router();

    // 1. Generate a 3-phrase multi-style speech using narrador_david_mx
    let script = concat!(
        "[thoughtful] En el valle nadie hablaba del pacto.\n\n",
        "[whisper] Jamás toques la ceniza de la ceiba.\n\n",
        "[dramatic] Esa noche todo cambió para siempre."
    );
    let res_gen = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/tts/generate")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "title": "Pacto Santa Elena",
                        "text": script,
                        "engine": "qwen3_tts",
                        "voice_id": "narrador_david_mx",
                        "niche": "terror",
                        "batch_size": 2,
                        "temperature": 0.78,
                        "seed": 42,
                        "master_enabled": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_gen.status(), StatusCode::ACCEPTED);
    let job_id = serde_json::from_slice::<serde_json::Value>(
        &to_bytes(res_gen.into_body(), 1024 * 1024).await.unwrap(),
    )
    .unwrap()["job_id"]
        .as_str()
        .unwrap()
        .to_string();

    let mut done = serde_json::Value::Null;
    for _ in 0..100 {
        tokio::time::sleep(std::time::Duration::from_millis(40)).await;
        let r = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/tts/jobs/{job_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let j: serde_json::Value =
            serde_json::from_slice(&to_bytes(r.into_body(), 1024 * 1024).await.unwrap()).unwrap();
        if j["status"] == "completed" || j["status"] == "failed" {
            done = j;
            break;
        }
    }
    assert_eq!(done["status"], "completed", "got {done}");
    let speech_id = done["speech"]["id"].as_str().unwrap().to_string();
    assert_eq!(tts_spy.calls.load(Ordering::SeqCst), 3);

    // 2. Export WAV (full + 206 Range + Content-Disposition attachment)
    let res_wav = router
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/api/speeches/{speech_id}/export/wav"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_wav.status(), StatusCode::OK);
    let cd_wav = res_wav
        .headers()
        .get("content-disposition")
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    assert!(cd_wav.contains("attachment") && cd_wav.contains(".wav"), "got {cd_wav}");
    let wav_bytes = to_bytes(res_wav.into_body(), 10 * 1024 * 1024).await.unwrap();
    assert_eq!(&wav_bytes[0..4], b"RIFF");

    let res_wav_range = router
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/api/speeches/{speech_id}/export/wav"))
                .header("range", "bytes=0-1023")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_wav_range.status(), StatusCode::PARTIAL_CONTENT);
    let partial_bytes = to_bytes(res_wav_range.into_body(), 1024 * 1024).await.unwrap();
    assert_eq!(partial_bytes.len(), 1024);

    // 3. Export MP3 (lazy on-demand encode + cache)
    let res_mp3 = router
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/api/speeches/{speech_id}/export/mp3"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_mp3.status(), StatusCode::OK);
    assert_eq!(
        res_mp3.headers().get("content-type").unwrap().to_str().unwrap(),
        "audio/mpeg"
    );
    let cd_mp3 = res_mp3
        .headers()
        .get("content-disposition")
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    assert!(cd_mp3.contains("attachment") && cd_mp3.contains(".mp3"), "got {cd_mp3}");
    let mp3_bytes = to_bytes(res_mp3.into_body(), 10 * 1024 * 1024).await.unwrap();
    assert!(
        mp3_bytes.starts_with(b"ID3")
            || (mp3_bytes.len() >= 2 && mp3_bytes[0] == 0xFF && (mp3_bytes[1] & 0xE0) == 0xE0),
        "MP3 must start with ID3 or MPEG sync"
    );

    // 4. Export SRT
    let res_srt = router
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/api/speeches/{speech_id}/export/srt"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_srt.status(), StatusCode::OK);
    assert!(res_srt
        .headers()
        .get("content-disposition")
        .unwrap()
        .to_str()
        .unwrap()
        .contains(".srt"));
    let srt_text = String::from_utf8(
        to_bytes(res_srt.into_body(), 1024 * 1024)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(srt_text.starts_with("1\n"));
    assert!(srt_text.contains(" --> "));
    assert!(srt_text.contains(','));
    assert!(srt_text.contains("Jamás toques la ceniza de la ceiba."));

    // 5. Export VTT
    let res_vtt = router
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/api/speeches/{speech_id}/export/vtt"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_vtt.status(), StatusCode::OK);
    assert_eq!(
        res_vtt.headers().get("content-type").unwrap().to_str().unwrap(),
        "text/vtt; charset=utf-8"
    );
    let vtt_text = String::from_utf8(
        to_bytes(res_vtt.into_body(), 1024 * 1024)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(vtt_text.starts_with("WEBVTT\n\n"));
    assert!(vtt_text.contains(" --> "));

    // 6. Export JSON & invalid format rejection
    let res_json = router
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/api/speeches/{speech_id}/export/json"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_json.status(), StatusCode::OK);
    let cap_doc: serde_json::Value =
        serde_json::from_slice(&to_bytes(res_json.into_body(), 1024 * 1024).await.unwrap())
            .unwrap();
    assert_eq!(cap_doc["segments"].as_array().unwrap().len(), 3);

    let res_bad_fmt = router
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/api/speeches/{speech_id}/export/flac"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_bad_fmt.status(), StatusCode::BAD_REQUEST);

    // 7. Single-Phrase Re-Roll on phrase 2 (whisper style!) with new text & auto-fresh seed
    let calls_before = tts_spy.calls.load(Ordering::SeqCst);
    let res_reroll = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(format!("/api/speeches/{speech_id}/phrases/2/reroll"))
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "text": "Nunca mires debajo de la ceiba."
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_reroll.status(), StatusCode::OK);
    let rr: serde_json::Value =
        serde_json::from_slice(&to_bytes(res_reroll.into_body(), 1024 * 1024).await.unwrap())
            .unwrap();

    // Must synthesize ONLY 1 phrase!
    assert_eq!(
        tts_spy.calls.load(Ordering::SeqCst),
        calls_before + 1,
        "reroll must synthesize ONLY the target phrase"
    );
    {
        let reqs = tts_spy.last_requests.lock().unwrap();
        let last_req = reqs.last().unwrap();
        assert_eq!(last_req.text, "Nunca mires debajo de la ceiba.");
        assert_ne!(last_req.seed, Some(42), "random reroll seed must differ from previous seed");
        let ref_name = last_req
            .ref_audio
            .as_ref()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("");
        assert_eq!(
            ref_name, "style_whisper.wav",
            "phrase 2 reroll must preserve its exact whisper style bucket clip"
        );
    }

    assert!(rr["audio_url"].as_str().unwrap().contains("narration.wav"));
    assert_eq!(
        rr["report"]["captions"]["segments"][1]["text"].as_str().unwrap(),
        "Nunca mires debajo de la ceiba."
    );

    // Updated captions reflected immediately in SRT export & DB speech record
    let res_srt_after = router
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/api/speeches/{speech_id}/export/srt"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let srt_after = String::from_utf8(
        to_bytes(res_srt_after.into_body(), 1024 * 1024)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(srt_after.contains("Nunca mires debajo de la ceiba."));

    let res_speech_db = router
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/api/speeches/{speech_id}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let speech_db: serde_json::Value =
        serde_json::from_slice(&to_bytes(res_speech_db.into_body(), 1024 * 1024).await.unwrap())
            .unwrap();
    assert!(speech_db["phrases_json"]
        .as_str()
        .unwrap()
        .contains("Nunca mires debajo de la ceiba."));

    // Out-of-bounds phrase index returns 400
    let res_oob = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(format!("/api/speeches/{speech_id}/phrases/99/reroll"))
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_oob.status(), StatusCode::BAD_REQUEST);

    // 8. UI HTML / CSS / JS Wave 2 contracts
    let html_str = String::from_utf8(
        to_bytes(
            router
                .clone()
                .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
                .await
                .unwrap()
                .into_body(),
            2 * 1024 * 1024,
        )
        .await
        .unwrap()
        .to_vec(),
    )
    .unwrap();
    assert!(html_str.contains("link-dl-mp3"));
    assert!(html_str.contains("link-dl-srt"));
    assert!(html_str.contains("link-dl-vtt"));
    assert!(html_str.contains("inp-history-search"));
    assert!(html_str.contains("btn-clear-editor"));
    assert!(html_str.contains("btn-upload-mic-record"));

    let css_str = String::from_utf8(
        to_bytes(
            router
                .clone()
                .oneshot(
                    Request::builder()
                        .uri("/styles.css")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap()
                .into_body(),
            2 * 1024 * 1024,
        )
        .await
        .unwrap()
        .to_vec(),
    )
    .unwrap();
    assert!(!css_str.contains(".model-card"), "dead .model-card CSS must be removed");
    assert_eq!(
        css_str.matches(".voice-vault-actions {").count(),
        1,
        "duplicate .voice-vault-actions CSS block must be removed"
    );
    assert!(css_str.contains("max-height: 90vh"));
    assert!(css_str.contains("z-index: 10050"));
    assert!(css_str.contains("z-index: 10100"));

    let js_str = String::from_utf8(
        to_bytes(
            router
                .oneshot(
                    Request::builder()
                        .uri("/app.js")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap()
                .into_body(),
            2 * 1024 * 1024,
        )
        .await
        .unwrap()
        .to_vec(),
    )
    .unwrap();
    assert!(js_str.contains("vs_studio_draft_v1"));
    assert!(js_str.contains("/reroll"));
    assert!(js_str.contains("/export/${fmt}"));
    assert!(js_str.contains("link-dl-mp3"));
    assert!(js_str.contains("MediaRecorder"));
    assert!(js_str.contains("scrollIntoView"));
    assert!(!js_str.contains("omnivoice_cpp"), "dead omnivoice_cpp UI card must be removed");
}

#[tokio::test]
async fn qwen3_speaker_identity_anchor_propagates_selectively_and_v4_phrase_cache_invalidates() {
    use sha2::{Digest, Sha256};
    use vs_studio::app::compute_phrase_cache_key;

    struct AnchorSpyQwen3 {
        seen: std::sync::Mutex<Vec<SynthRequest>>,
    }

    impl TtsEnginePort for AnchorSpyQwen3 {
        fn engine_id(&self) -> EngineId {
            EngineId::Qwen3Tts
        }
        fn is_available(&self) -> bool {
            true
        }
        fn supports_batch(&self) -> bool {
            true
        }
        fn synthesize(&self, req: &SynthRequest) -> Result<SynthOutput, DomainError> {
            self.seen.lock().unwrap().push(req.clone());
            let sr = 24_000u32;
            let samples: Vec<f32> = (0..(sr as usize / 2))
                .map(|i| 0.2 * (2.0 * std::f32::consts::PI * 330.0 * i as f32 / sr as f32).sin())
                .collect();
            Ok(SynthOutput {
                samples,
                sample_rate: sr,
                duration_sec: 0.5,
            })
        }
        fn synthesize_batch(&self, reqs: &[SynthRequest]) -> Result<Vec<SynthOutput>, DomainError> {
            let mut out = Vec::with_capacity(reqs.len());
            for r in reqs {
                out.push(self.synthesize(r)?);
            }
            Ok(out)
        }
        fn shutdown(&self) -> Result<(), DomainError> {
            Ok(())
        }
    }

    let tmp = TempDir::new().unwrap();
    let real_root = PathBuf::from(r"C:\Users\josel\Documents\voicestudios");
    let mut paths = StudioPaths::from_root(real_root);
    paths.studio_db_path = tmp.path().join("studio.db");
    paths.projects_dir = tmp.path().join("studio_projects");
    paths.data_dir = tmp.path().join("data");
    // Avoid spawning real CPU Whisper Python processes on synthetic sine-wave test audio.
    paths.whisper_cache_dirs.clear();

    let playbooks = PlaybookCatalog::load_from_dir(&paths.playbooks_dir).unwrap();
    let vram = Arc::new(NvidiaVramGovernor::with_probe(Arc::new(|| {
        Ok((8188, 600, 7588))
    })));
    let vox_spy = Arc::new(FakeSineTts::new());
    let qwen_spy = Arc::new(AnchorSpyQwen3 {
        seen: std::sync::Mutex::new(Vec::new()),
    });
    let master = Arc::new(FfmpegMaster::new());
    let repo = Arc::new(
        SqliteProjectRepository::open(
            paths.studio_db_path.clone(),
            paths.refs_dir.clone(),
            paths.legacy_omnivoice_db_path.clone(),
            paths.legacy_voices_dir.clone(),
        )
        .unwrap(),
    );

    let app = StudioApp::with_engines(
        paths,
        playbooks,
        vram,
        vox_spy,
        Arc::clone(&qwen_spy) as Arc<dyn TtsEnginePort>,
        master,
        repo,
    )
    .unwrap();
    let router = build_router(app);

    let script = concat!(
        "[thoughtful] Apertura en estilo base.\n\n",
        "[dramatic] Remate dramatico intenso.\n\n",
        "[whisper] Susurro autentico sin ancla.\n\n",
        "[sarcastic] Comentario ironico burlon."
    );

    let res_gen = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/tts/generate")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "text": script,
                        "engine": "qwen3_tts",
                        "voice_id": "narrador_david_mx",
                        "batch_size": 2,
                        "temperature": 0.78,
                        "seed": 42,
                        "master_enabled": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_gen.status(), StatusCode::ACCEPTED);
    let job_id = serde_json::from_slice::<serde_json::Value>(
        &to_bytes(res_gen.into_body(), 1024 * 1024).await.unwrap(),
    )
    .unwrap()["job_id"]
        .as_str()
        .unwrap()
        .to_string();

    let mut done = serde_json::Value::Null;
    for _ in 0..100 {
        tokio::time::sleep(std::time::Duration::from_millis(40)).await;
        let r = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/tts/jobs/{job_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let j: serde_json::Value =
            serde_json::from_slice(&to_bytes(r.into_body(), 1024 * 1024).await.unwrap()).unwrap();
        if j["status"] == "completed" || j["status"] == "failed" {
            done = j;
            break;
        }
    }
    assert_eq!(done["status"], "completed", "got {done}");

    let seen = qwen_spy.seen.lock().unwrap();
    assert_eq!(seen.len(), 4);

    let find_req = |needle: &str| -> &SynthRequest {
        seen.iter()
            .find(|r| r.text.contains(needle))
            .unwrap_or_else(|| panic!("missing req containing {needle:?}"))
    };
    let fname = |p: &Option<PathBuf>| -> String {
        p.as_ref()
            .and_then(|x| x.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string()
    };

    // 1. default -> no anchor needed (already identical to default)
    let r_def = find_req("Apertura");
    assert_eq!(fname(&r_def.ref_audio), "style_default.wav");
    assert!(r_def.anchor_ref_audio.is_none());

    // 2. whisper -> gentle 0.30 canonical anchor blend (prevents over-breathy ASMR drift)
    let r_whisp = find_req("Susurro");
    assert_eq!(fname(&r_whisp.ref_audio), "style_whisper.wav");
    assert_eq!(
        fname(&r_whisp.anchor_ref_audio),
        "style_default.wav",
        "whisper must gently anchor to style_default.wav (worker uses 0.30 weight)"
    );

    // 3. dramatic -> MUST anchor to style_default.wav!
    let r_dra = find_req("Remate");
    assert_eq!(fname(&r_dra.ref_audio), "style_dramatic.wav");
    assert_eq!(fname(&r_dra.anchor_ref_audio), "style_default.wav");

    // 4. amused ([sarcastic]) -> MUST anchor to style_default.wav!
    let r_amu = find_req("Comentario");
    assert_eq!(fname(&r_amu.ref_audio), "style_amused.wav");
    assert_eq!(fname(&r_amu.anchor_ref_audio), "style_default.wav");

    // 5. Phrase cache key must be bumped to vs_phrase_v4 (differs from legacy v3 hash) and change with anchor sig
    let k_anchored = compute_phrase_cache_key(
        EngineId::Qwen3Tts,
        "Hola mundo",
        "",
        "sha_dra|dramatic|ref|sha_def",
        780,
        24_000,
        42,
    );
    let k_unanchored = compute_phrase_cache_key(
        EngineId::Qwen3Tts,
        "Hola mundo",
        "",
        "sha_dra|dramatic|ref|",
        780,
        24_000,
        42,
    );
    assert_ne!(
        k_anchored, k_unanchored,
        "anchor signature must alter phrase cache key"
    );

    // Compute legacy v4 hash for identical inputs -> v5 key MUST NOT collide!
    let mut h_v4 = Sha256::new();
    for part in [
        "vs_phrase_v4",
        "qwen3_tts",
        "Hola mundo",
        "",
        "sha_dra|dramatic|ref|",
        "780",
        "24000",
        "42",
    ] {
        h_v4.update((part.len() as u64).to_be_bytes());
        h_v4.update(part.as_bytes());
    }
    let legacy_v4: String = h_v4.finalize().iter().map(|b| format!("{b:02x}")).collect();
    assert_ne!(
        k_unanchored, legacy_v4,
        "v5 phrase cache key must never collide with old v4 cache"
    );

    // 6. Changing anchor weight in format_qwen3_ref_cache_sig must invalidate cached WAVs
    let sig_amused =
        vs_studio::app::format_qwen3_ref_cache_sig("sha_amu", "amused", "ref", "sha_def");
    let sig_amused_no_anchor =
        vs_studio::app::format_qwen3_ref_cache_sig("sha_amu", "amused", "ref", "");
    assert_eq!(sig_amused, "sha_amu|amused|ref|sha_def@250");
    assert_eq!(sig_amused_no_anchor, "sha_amu|amused|ref|");
    assert_ne!(
        compute_phrase_cache_key(EngineId::Qwen3Tts, "Hola", "", &sig_amused, 760, 24_000, 42),
        compute_phrase_cache_key(
            EngineId::Qwen3Tts,
            "Hola",
            "",
            "sha_amu|amused|ref|sha_def@720",
            760,
            24_000,
            42
        ),
        "anchor weight change must produce a distinct phrase cache key"
    );
}

#[tokio::test]
async fn continuous_take_mode_coalesces_rolls_context_caches_deterministically_and_exposes_ui_toggles() {
    struct ContinuousSpyQwen3 {
        batch_calls: std::sync::Mutex<Vec<Vec<SynthRequest>>>,
        continuous_calls: AtomicUsize,
        rolling_hits_total: AtomicUsize,
    }

    impl TtsEnginePort for ContinuousSpyQwen3 {
        fn engine_id(&self) -> EngineId {
            EngineId::Qwen3Tts
        }
        fn is_available(&self) -> bool {
            true
        }
        fn supports_batch(&self) -> bool {
            true
        }
        fn rolling_hits(&self) -> usize {
            self.rolling_hits_total.load(Ordering::SeqCst)
        }
        fn synthesize(&self, _req: &SynthRequest) -> Result<SynthOutput, DomainError> {
            unreachable!("continuous mode must use synthesize_batch")
        }
        fn synthesize_continuous(&self, _reqs: &[SynthRequest]) -> Result<Vec<SynthOutput>, DomainError> {
            self.continuous_calls.fetch_add(1, Ordering::SeqCst);
            unreachable!("continuous mode with allow_rolling=false must use parallel synthesize_batch")
        }
        fn synthesize_batch(&self, reqs: &[SynthRequest]) -> Result<Vec<SynthOutput>, DomainError> {
            self.batch_calls.lock().unwrap().push(reqs.to_vec());
            let sr = 24_000u32;
            Ok(reqs
                .iter()
                .map(|_| {
                    let samples: Vec<f32> = (0..(sr as usize / 2))
                        .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 330.0 * i as f32 / sr as f32).sin())
                        .collect();
                    SynthOutput {
                        samples,
                        sample_rate: sr,
                        duration_sec: 0.5,
                    }
                })
                .collect())
        }
        fn shutdown(&self) -> Result<(), DomainError> {
            Ok(())
        }
    }

    let tmp = TempDir::new().unwrap();
    let real_root = PathBuf::from(r"C:\Users\josel\Documents\voicestudios");
    let mut paths = StudioPaths::from_root(real_root);
    paths.studio_db_path = tmp.path().join("studio.db");
    paths.projects_dir = tmp.path().join("studio_projects");
    paths.data_dir = tmp.path().join("data");
    // Avoid spawning real CPU Whisper Python processes on synthetic sine-wave test audio.
    paths.whisper_cache_dirs.clear();

    let playbooks = PlaybookCatalog::load_from_dir(&paths.playbooks_dir).unwrap();
    let vram = Arc::new(NvidiaVramGovernor::with_probe(Arc::new(|| {
        Ok((8188, 600, 7588))
    })));
    let vox_spy = Arc::new(FakeSineTts::new());
    let qwen_spy = Arc::new(ContinuousSpyQwen3 {
        batch_calls: std::sync::Mutex::new(Vec::new()),
        continuous_calls: AtomicUsize::new(0),
        rolling_hits_total: AtomicUsize::new(0),
    });
    let master = Arc::new(FfmpegMaster::new());
    let repo = Arc::new(
        SqliteProjectRepository::open(
            paths.studio_db_path.clone(),
            paths.refs_dir.clone(),
            paths.legacy_omnivoice_db_path.clone(),
            paths.legacy_voices_dir.clone(),
        )
        .unwrap(),
    );

    let app = StudioApp::with_engines(
        paths,
        playbooks,
        vram,
        vox_spy,
        Arc::clone(&qwen_spy) as Arc<dyn TtsEnginePort>,
        master,
        repo,
    )
    .unwrap();
    let router = build_router(app);

    // Rich story: Para 1 (264 chars default) + Para 2 (276 chars default) -> 2 consecutive default takes (Rolling Context!)
    // + Para 3 ([sighs] short default -> merges into Take 2 or becomes Take 3 with ZERO reaction SFX)
    // + Para 4 ([whisper]) + Para 5 ([dramatic])
    let story = concat!(
        "En el archivo municipal de Zacatecas existe un cuaderno negro que nadie se atreve a firmar. Durante cuarenta inviernos intentaron quemarlo, pero siempre amanecía intacto sobre el escritorio, con las páginas frías como el mármol y un olor ligero a tierra húmeda.\n\n",
        "Los archivistas más viejos juran que el libro elige a quién llamarlo. Cuando el reloj de la parroquia marca las tres de la madrugada, las hojas se abren solas justo en la fecha del día siguiente, como si alguien invisible estuviera pasando lista desde el fondo del sótano.\n\n",
        "[sighs] Nadie dijo nada más.\n\n",
        "[whisper] Si alguna noche escuchas pasos detrás de los estantes, jamás vuelvas la mirada hacia el pasillo.\n\n",
        "[dramatic] Y debajo de su firma solo quedaba una fecha: esta misma madrugada."
    );

    // 1. /api/tts/preview-parse with default continuous_take=true preserves all 5 paragraph breaks
    //    (Take1 default, Take2 default, Take3 default+[sighs] with no SFX, Take4 whisper, Take5 dramatic)
    let res_preview = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/tts/preview-parse")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "text": story,
                        "niche": "terror",
                        "engine": "qwen3_tts",
                        "continuous_take": true,
                        "reaction_sfx": false
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_preview.status(), StatusCode::OK);
    let preview_json: serde_json::Value =
        serde_json::from_slice(&to_bytes(res_preview.into_body(), 1024 * 1024).await.unwrap())
            .unwrap();
    let preview_phrases = preview_json["phrases"].as_array().unwrap();
    assert_eq!(preview_phrases.len(), 5, "expected 5 paragraph-preserving takes: {preview_json}");

    // 2. Run 1: POST /api/tts/generate with defaults (continuous_take=true, reaction_sfx=false)
    let run_job = |router: axum::Router, body_val: serde_json::Value| async move {
        let res = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/tts/generate")
                    .header("content-type", "application/json")
                    .body(Body::from(body_val.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::ACCEPTED);
        let jid = serde_json::from_slice::<serde_json::Value>(
            &to_bytes(res.into_body(), 1024 * 1024).await.unwrap(),
        )
        .unwrap()["job_id"]
            .as_str()
            .unwrap()
            .to_string();
        for _ in 0..100 {
            tokio::time::sleep(std::time::Duration::from_millis(35)).await;
            let r = router
                .clone()
                .oneshot(
                    Request::builder()
                        .uri(format!("/api/tts/jobs/{jid}"))
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            let j: serde_json::Value =
                serde_json::from_slice(&to_bytes(r.into_body(), 1024 * 1024).await.unwrap())
                    .unwrap();
            if j["status"] == "completed" || j["status"] == "failed" {
                return j;
            }
        }
        panic!("job timed out")
    };

    let j1 = run_job(
        router.clone(),
        serde_json::json!({
            "text": story,
            "engine": "qwen3_tts",
            "voice_id": "narrador_david_mx",
            "niche": "terror",
            "temperature": 0.76,
            "seed": 42,
            "master_enabled": true
        }),
    )
    .await;
    assert_eq!(j1["status"], "completed", "got {j1}");
    assert_eq!(j1["total_phrases"], 5);
    assert_eq!(
        j1["rolling_hits"], 0,
        "continuous takes must anchor to studio master (no recursive rolling codec drift)"
    );
    assert_eq!(qwen_spy.continuous_calls.load(Ordering::SeqCst), 0);

    // Check no reaction SFX was attached (reaction_sfx defaults to false!)
    let saved_phrases: Vec<serde_json::Value> =
        serde_json::from_str(j1["speech"]["phrases_json"].as_str().unwrap()).unwrap();
    assert_eq!(saved_phrases.len(), 5);
    for p in &saved_phrases {
        assert!(
            p["resolved_reaction"].is_null(),
            "reaction_sfx=false must NEVER attach static .wav reaction: {p}"
        );
    }

    // Verify parallel synthesize_batch uses default batch_size=3 balanced cross-style chunking:
    // 5 takes -> [3, 2] (2 batches total instead of 4 style-pure batches!)
    {
        let calls = qwen_spy.batch_calls.lock().unwrap();
        assert_eq!(
            calls.len(),
            2,
            "5 takes with default batch_size=3 must run in 2 balanced cross-style batches ([3, 2])"
        );
        let mut batch_sizes: Vec<usize> = calls.iter().map(Vec::len).collect();
        batch_sizes.sort();
        assert_eq!(batch_sizes, vec![2, 3]);
        let all_reqs: Vec<&SynthRequest> = calls.iter().flat_map(|c| c.iter()).collect();
        assert_eq!(all_reqs.len(), 5);
        let mut styles: Vec<&str> = all_reqs
            .iter()
            .filter_map(|r| r.style_key.as_deref())
            .collect();
        styles.sort();
        assert_eq!(styles, vec!["default", "default", "default", "dramatic", "whisper"]);
        for r in &all_reqs {
            assert!(!r.allow_rolling);
            assert!(r.ref_audio.is_some());
            assert!(r.temperature.is_some());
            assert!(r.top_p.is_some());
        }
    }

    // 3. Run 2: Identical request -> 100% cache hit (5/5), 0 new synthesize_batch calls!
    let calls_before_run2 = qwen_spy.batch_calls.lock().unwrap().len();
    let j2 = run_job(
        router.clone(),
        serde_json::json!({
            "text": story,
            "engine": "qwen3_tts",
            "voice_id": "narrador_david_mx",
            "niche": "terror",
            "temperature": 0.76,
            "seed": 42,
            "master_enabled": true
        }),
    )
    .await;
    assert_eq!(j2["status"], "completed");
    assert_eq!(j2["cache_hits"], 5);
    assert_eq!(j2["synthesized_count"], 0);
    assert_eq!(qwen_spy.batch_calls.lock().unwrap().len(), calls_before_run2);

    // 4. UI HTML & JS contain #chk-continuous-take, #chk-reaction-sfx, and "tomas continuas"
    let html_str = String::from_utf8(
        to_bytes(
            router
                .clone()
                .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
                .await
                .unwrap()
                .into_body(),
            2 * 1024 * 1024,
        )
        .await
        .unwrap()
        .to_vec(),
    )
    .unwrap();
    assert!(html_str.contains("id=\"chk-continuous-take\""));
    assert!(html_str.contains("id=\"chk-reaction-sfx\""));
    assert!(html_str.contains("Toma continua (sin cortes)"));
    assert!(html_str.contains("Reacciones SFX (.wav)"));

    let js_str = String::from_utf8(
        to_bytes(
            router
                .oneshot(Request::builder().uri("/app.js").body(Body::empty()).unwrap())
                .await
                .unwrap()
                .into_body(),
            2 * 1024 * 1024,
        )
        .await
        .unwrap()
        .to_vec(),
    )
    .unwrap();
    assert!(js_str.contains("continuous_take"));
    assert!(js_str.contains("reaction_sfx"));
    assert!(js_str.contains("tomas continuas"));
}

#[test]
fn qwen3_skips_automatic_rubberband_and_uses_context_aware_temperature_presets() {
    use vs_domain::tags::parse_tagged_script;
    use vs_studio::app::{effective_qwen3_tempo_factor, GenerateSpeechInput};

    let paths = StudioPaths::from_root(PathBuf::from(r"C:\Users\josel\Documents\voicestudios"));
    let playbooks = PlaybookCatalog::load_from_dir(&paths.playbooks_dir).unwrap();
    let terror = playbooks.resolve("terror").unwrap();

    let script = concat!(
        "[dramatic] La puerta se abrió sola.\n\n",
        "[whisper] No mires atrás.\n\n",
        "[thoughtful] Siempre fue así.\n\n",
        "[excited] Increíble giro final.\n\n",
        "[slow] Paso a paso.\n\n",
        "[fast] Corre ahora mismo."
    );
    let parsed = parse_tagged_script(script, terror, None, Some("auto")).unwrap();
    assert_eq!(parsed.phrases.len(), 6);

    // Acting tags skip rubberband (1.0) on Qwen3-TTS; explicit [slow]/[fast] keep their tempo
    assert!((effective_qwen3_tempo_factor(&parsed.phrases[0]) - 1.0).abs() < 0.001);
    assert!((effective_qwen3_tempo_factor(&parsed.phrases[1]) - 1.0).abs() < 0.001);
    assert!((effective_qwen3_tempo_factor(&parsed.phrases[2]) - 1.0).abs() < 0.001);
    assert!((effective_qwen3_tempo_factor(&parsed.phrases[3]) - 1.0).abs() < 0.001);
    assert!((effective_qwen3_tempo_factor(&parsed.phrases[4]) - 0.90).abs() < 0.005);
    assert!((effective_qwen3_tempo_factor(&parsed.phrases[5]) - 1.09).abs() < 0.005);

    let default_input: GenerateSpeechInput =
        serde_json::from_str(r#"{"text": "Prueba."}"#).unwrap();
    assert!((default_input.resolved_temperature_for("curiosidad", "narrador_david_mx") - 0.72).abs() < 0.001);
    assert!((default_input.resolved_temperature_for("animado", "narrador_david_mx") - 0.72).abs() < 0.001);
    assert!((default_input.resolved_temperature_for("terror", "narrador_curiosidades_mx") - 0.72).abs() < 0.001);
    assert!((default_input.resolved_temperature_for("terror", "narrador_david_mx") - 0.62).abs() < 0.001);

    let explicit_input: GenerateSpeechInput =
        serde_json::from_str(r#"{"text": "Prueba.", "temperature": 0.85}"#).unwrap();
    assert!((explicit_input.resolved_temperature_for("terror", "narrador_david_mx") - 0.85).abs() < 0.001);
}

#[tokio::test]
async fn dynamic_phrase_sampling_boosts_dialogue_and_keeps_narration_grounded() {
    use vs_studio::app::compute_phrase_sampling;

    let (t_narr, p_narr) = compute_phrase_sampling(0.62, "default", false);
    let (t_dial, p_dial) = compute_phrase_sampling(0.62, "default", true);
    let (t_dram_n, _) = compute_phrase_sampling(0.62, "dramatic", false);
    let (t_dram_d, _) = compute_phrase_sampling(0.62, "dramatic", true);
    let (t_amus_d, p_amus) = compute_phrase_sampling(0.62, "amused", true);
    let (t_whis, p_whis) = compute_phrase_sampling(0.62, "whisper", true);

    assert!((t_narr - 0.59).abs() < 0.001 && (p_narr - 0.87).abs() < 0.001);
    assert!((t_dial - 0.72).abs() < 0.001 && (p_dial - 0.92).abs() < 0.001);
    assert!((t_dram_n - 0.69).abs() < 0.001);
    assert!((t_dram_d - 0.73).abs() < 0.001);
    assert!((t_amus_d - 0.76).abs() < 0.001 && (p_amus - 0.93).abs() < 0.001);
    assert!((t_whis - 0.60).abs() < 0.001 && (p_whis - 0.86).abs() < 0.001);

    // End-to-end spy check: 3rd-person narration & 1st-person dialogue run in separate
    // style@temp batches with distinct dynamic temperatures!
    struct TempSpyQwen3 {
        calls: std::sync::Mutex<Vec<Vec<SynthRequest>>>,
    }
    impl TtsEnginePort for TempSpyQwen3 {
        fn engine_id(&self) -> vs_domain::script::EngineId {
            vs_domain::script::EngineId::Qwen3Tts
        }
        fn is_available(&self) -> bool {
            true
        }
        fn supports_batch(&self) -> bool {
            true
        }
        fn synthesize(&self, req: &SynthRequest) -> Result<SynthOutput, vs_domain::error::DomainError> {
            self.calls.lock().unwrap().push(vec![req.clone()]);
            let sr = 24_000u32;
            let samples = (0..(sr / 2))
                .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 260.0 * i as f32 / sr as f32).sin())
                .collect();
            Ok(SynthOutput { samples, sample_rate: sr, duration_sec: 0.5 })
        }
        fn synthesize_batch(&self, reqs: &[SynthRequest]) -> Result<Vec<SynthOutput>, vs_domain::error::DomainError> {
            self.calls.lock().unwrap().push(reqs.to_vec());
            let sr = 24_000u32;
            Ok(reqs
                .iter()
                .map(|_| SynthOutput {
                    samples: (0..(sr / 2))
                        .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 260.0 * i as f32 / sr as f32).sin())
                        .collect(),
                    sample_rate: sr,
                    duration_sec: 0.5,
                })
                .collect())
        }
        fn shutdown(&self) -> Result<(), vs_domain::error::DomainError> {
            Ok(())
        }
    }

    let tmp = TempDir::new().unwrap();
    let real_root = PathBuf::from(r"C:\Users\josel\Documents\voicestudios");
    let mut paths = StudioPaths::from_root(real_root);
    paths.studio_db_path = tmp.path().join("studio.db");
    paths.projects_dir = tmp.path().join("studio_projects");
    paths.data_dir = tmp.path().join("data");
    // Avoid spawning real CPU Whisper Python processes on synthetic sine-wave test audio.
    paths.whisper_cache_dirs.clear();
    std::fs::create_dir_all(&paths.projects_dir).unwrap();

    let playbooks = PlaybookCatalog::load_from_dir(&paths.playbooks_dir).unwrap();
    let vram = Arc::new(NvidiaVramGovernor::with_probe(Arc::new(|| Ok((8188, 600, 7588)))));
    let qwen_spy = Arc::new(TempSpyQwen3 { calls: std::sync::Mutex::new(Vec::new()) });
    let repo = Arc::new(
        SqliteProjectRepository::open(
            paths.studio_db_path.clone(),
            paths.refs_dir.clone(),
            paths.legacy_omnivoice_db_path.clone(),
            paths.legacy_voices_dir.clone(),
        )
        .unwrap(),
    );
    let app = StudioApp::with_engines(
        paths,
        playbooks,
        vram,
        Arc::new(FakeSineTts::new()),
        Arc::clone(&qwen_spy) as Arc<dyn TtsEnginePort>,
        Arc::new(FfmpegMaster::new()),
        repo,
    )
    .unwrap();
    let router = build_router(app);

    let res = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/tts/generate")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "text": "Don Roque dijo en silencio: «No lo agarres, muchacho.»",
                        "engine": "qwen3_tts",
                        "voice_id": "locutor_mx_jorge",
                        "niche": "terror",
                        "temperature": 0.62,
                        "seed": 42,
                        "master_enabled": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::ACCEPTED);
    let jid = serde_json::from_slice::<serde_json::Value>(
        &to_bytes(res.into_body(), 1024 * 1024).await.unwrap(),
    )
    .unwrap()["job_id"]
        .as_str()
        .unwrap()
        .to_string();
    let mut done = serde_json::Value::Null;
    for _ in 0..100 {
        tokio::time::sleep(std::time::Duration::from_millis(35)).await;
        let r = router
            .clone()
            .oneshot(Request::builder().uri(format!("/api/tts/jobs/{jid}")).body(Body::empty()).unwrap())
            .await
            .unwrap();
        let j: serde_json::Value =
            serde_json::from_slice(&to_bytes(r.into_body(), 1024 * 1024).await.unwrap()).unwrap();
        if j["status"] == "completed" || j["status"] == "failed" {
            done = j;
            break;
        }
    }
    assert_eq!(done["status"], "completed", "got {done}");
    let batches = qwen_spy.calls.lock().unwrap();
    assert_eq!(batches.len(), 1, "narration (0.59) and dialogue (0.72) must share one style-pure GPU batch with per-item temperatures");
    let mut temps: Vec<f64> = batches
        .iter()
        .flat_map(|b| b.iter().filter_map(|r| r.temperature))
        .collect();
    temps.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert!((temps[0] - 0.59).abs() < 0.001, "expected 0.59 narration temp, got {temps:?}");
    assert!((temps[1] - 0.72).abs() < 0.001, "expected 0.72 dialogue temp, got {temps:?}");
}

#[tokio::test]
async fn qwen3_lora_fingerprint_propagation_and_api_endpoints() {
    use std::fs;
    use std::path::Path;
    use std::sync::Mutex;
    use vs_domain::audio_prep::write_wav_s16le;
    use vs_studio::app::{
        format_qwen3_ref_cache_sig, format_qwen3_ref_cache_sig_with_lora,
        qwen3_lora_cache_fingerprint,
    };

    struct LoraSpyQwen3 {
        lora_paths: Arc<Mutex<Vec<Option<PathBuf>>>>,
    }
    impl TtsEnginePort for LoraSpyQwen3 {
        fn engine_id(&self) -> EngineId {
            EngineId::Qwen3Tts
        }
        fn is_available(&self) -> bool {
            true
        }
        fn supports_batch(&self) -> bool {
            true
        }
        fn synthesize(&self, req: &SynthRequest) -> Result<SynthOutput, vs_domain::error::DomainError> {
            self.lora_paths.lock().unwrap().push(req.lora_adapter_path.clone());
            Ok(SynthOutput {
                samples: vec![0.05; 12_000],
                sample_rate: 24_000,
                duration_sec: 0.5,
            })
        }
        fn synthesize_batch(
            &self,
            reqs: &[SynthRequest],
        ) -> Result<Vec<SynthOutput>, vs_domain::error::DomainError> {
            reqs.iter().map(|r| self.synthesize(r)).collect()
        }
        fn shutdown(&self) -> Result<(), vs_domain::error::DomainError> {
            Ok(())
        }
    }

    let tmp = TempDir::new().unwrap();
    let base = tmp.path();
    let pack_dir = base.join("data").join("voices_packs").join("narrador_david_mx");
    let lora_dir = pack_dir.join("lora_adapter");
    fs::create_dir_all(&lora_dir).unwrap();
    write_wav_s16le(&pack_dir.join("style_default.wav"), &vec![0.05f32; 24_000], 24_000).unwrap();
    fs::write(pack_dir.join("style_default_ref.txt"), "Hola prueba.").unwrap();
    let sf_path = lora_dir.join("adapter_model.safetensors");
    fs::write(&sf_path, vec![1u8; 4096]).unwrap();
    fs::write(lora_dir.join("adapter_config.json"), r#"{"r":16,"lora_alpha":32}"#).unwrap();

    // Fingerprint changes when adapter weights change and stays clean when None
    let fp1 = qwen3_lora_cache_fingerprint(Some(&lora_dir));
    assert_eq!(fp1.len(), 16);
    assert_eq!(qwen3_lora_cache_fingerprint(None), "");
    let base_sig = format_qwen3_ref_cache_sig("sha", "default", "txt", "");
    assert_eq!(
        format_qwen3_ref_cache_sig_with_lora("sha", "default", "txt", "", ""),
        base_sig
    );
    let lora_sig1 = format_qwen3_ref_cache_sig_with_lora("sha", "default", "txt", "", &fp1);
    assert_ne!(lora_sig1, base_sig);
    assert!(lora_sig1.ends_with(&format!("|lora:{fp1}")));

    fs::write(&sf_path, vec![2u8; 4096]).unwrap();
    let fp2 = qwen3_lora_cache_fingerprint(Some(&lora_dir));
    assert_ne!(fp1, fp2);

    // Wire StudioApp with David pack containing LoRA
    let paths = StudioPaths::from_root(base.to_path_buf());
    let playbooks = PlaybookCatalog::load_from_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../director/playbooks")).unwrap();
    let repo = Arc::new(
        SqliteProjectRepository::open(
            paths.studio_db_path.clone(),
            paths.refs_dir.clone(),
            paths.legacy_omnivoice_db_path.clone(),
            paths.legacy_voices_dir.clone(),
        )
        .unwrap(),
    );
    let qwen_spy = Arc::new(LoraSpyQwen3 {
        lora_paths: Arc::new(Mutex::new(Vec::new())),
    });
    let vram = Arc::new(NvidiaVramGovernor::with_probe(Arc::new(|| Ok((8188, 600, 7588)))));
    let app = StudioApp::with_engines(
        paths,
        playbooks,
        vram,
        Arc::new(FakeSineTts::new()),
        Arc::clone(&qwen_spy) as Arc<dyn TtsEnginePort>,
        Arc::new(FfmpegMaster::new()),
        repo,
    )
    .unwrap();
    let router = build_router(Arc::clone(&app));

    // Missing job returns 404
    let r404 = router
        .clone()
        .oneshot(Request::builder().uri("/api/lora/jobs/missing-id").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(r404.status(), StatusCode::NOT_FOUND);

    // Generate speech propagates David's LoRA path
    let res = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/tts/generate")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "text": "Una prueba rápida con LoRA activo.",
                        "engine": "qwen3_tts",
                        "voice_id": "narrador_david_mx",
                        "niche": "terror",
                        "seed": 42,
                        "master_enabled": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::ACCEPTED);
    let jid = serde_json::from_slice::<serde_json::Value>(
        &to_bytes(res.into_body(), 1024 * 1024).await.unwrap(),
    )
    .unwrap()["job_id"]
        .as_str()
        .unwrap()
        .to_string();
    let mut done = serde_json::Value::Null;
    for _ in 0..100 {
        tokio::time::sleep(std::time::Duration::from_millis(35)).await;
        let r = router
            .clone()
            .oneshot(Request::builder().uri(format!("/api/tts/jobs/{jid}")).body(Body::empty()).unwrap())
            .await
            .unwrap();
        let j: serde_json::Value =
            serde_json::from_slice(&to_bytes(r.into_body(), 1024 * 1024).await.unwrap()).unwrap();
        if j["status"] == "completed" || j["status"] == "failed" {
            done = j;
            break;
        }
    }
    assert_eq!(done["status"], "completed", "got {done}");
    let seen = qwen_spy.lora_paths.lock().unwrap().clone();
    assert_eq!(seen, vec![Some(lora_dir.clone())]);

    // Reroll also propagates LoRA path
    let speech_id = done["speech"]["id"].as_str().unwrap();
    let rr = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(format!("/api/speeches/{speech_id}/phrases/1/reroll"))
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(rr.status(), StatusCode::OK);
    let seen_after = qwen_spy.lora_paths.lock().unwrap().clone();
    assert_eq!(seen_after.len(), 2);
    assert_eq!(seen_after[1], Some(lora_dir.clone()));

    // DELETE /api/voices/{id}/lora clears DB reference WITHOUT deleting voices_packs files!
    let del = router
        .clone()
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/api/voices/narrador_david_mx/lora")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(del.status(), StatusCode::OK);
    let del_json: serde_json::Value =
        serde_json::from_slice(&to_bytes(del.into_body(), 1024 * 1024).await.unwrap()).unwrap();
    assert!(del_json["voice"]["lora_adapter_path"].is_null());
    assert!(sf_path.is_file(), "voices_packs safetensors MUST never be deleted");
}

#[tokio::test]
async fn streaming_upload_accepts_mp4_video_for_voice_style_and_reaction() {
    use std::fs;
    use std::path::Path;
    use std::process::Command;

    let tmp = TempDir::new().unwrap();
    let base = tmp.path();
    let mp4_path = base.join("clip_voz.mp4");
    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x64:d=2:r=10",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            "-shortest",
        ])
        .arg(&mp4_path)
        .status()
        .expect("ffmpeg must create mp4");
    assert!(status.success());
    let mp4_bytes = fs::read(&mp4_path).unwrap();

    let paths = StudioPaths::from_root(base.to_path_buf());
    let playbooks = PlaybookCatalog::load_from_dir(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../director/playbooks"),
    )
    .unwrap();
    let repo = Arc::new(
        SqliteProjectRepository::open(
            paths.studio_db_path.clone(),
            paths.refs_dir.clone(),
            paths.legacy_omnivoice_db_path.clone(),
            paths.legacy_voices_dir.clone(),
        )
        .unwrap(),
    );
    let vram = Arc::new(NvidiaVramGovernor::with_probe(Arc::new(|| Ok((8188, 600, 7588)))));
    let app = StudioApp::with_engines(
        paths,
        playbooks,
        vram,
        Arc::new(FakeSineTts::new()),
        Arc::new(FakeSineTts::new()),
        Arc::new(FfmpegMaster::new()),
        repo,
    )
    .unwrap();
    let router = build_router(app);

    // 1. Streaming voice upload from MP4
    let r_up = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/voices/upload-file?name=Voz%20Video&filename=clip_voz.mp4&language=es-MX&ref_text=Hola%20desde%20MP4")
                .header("content-type", "video/mp4")
                .body(Body::from(mp4_bytes.clone()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_up.status(), StatusCode::CREATED);
    let up_json: serde_json::Value =
        serde_json::from_slice(&to_bytes(r_up.into_body(), 1024 * 1024).await.unwrap()).unwrap();
    let vid = up_json["voice"]["id"].as_str().unwrap().to_string();
    let ref_wav = up_json["voice"]["ref_audio_path"].as_str().unwrap();
    assert!(Path::new(ref_wav).is_file());
    assert!(up_json["duration_sec"].as_f64().unwrap() > 1.5);

    // 2. Streaming style upload from MP4
    let r_st = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(format!("/api/voices/{vid}/styles/whisper/upload-file?filename=susurro.mp4&ref_text=Susurro%20video"))
                .header("content-type", "video/mp4")
                .body(Body::from(mp4_bytes.clone()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_st.status(), StatusCode::OK);
    let st_json: serde_json::Value =
        serde_json::from_slice(&to_bytes(r_st.into_body(), 1024 * 1024).await.unwrap()).unwrap();
    assert!(Path::new(st_json["clip"]["wav_path"].as_str().unwrap()).is_file());

    // 3. Streaming reaction upload from MP4
    let r_rx = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(format!("/api/voices/{vid}/reactions/sigh/upload-file?filename=suspiro.mp4"))
                .header("content-type", "video/mp4")
                .body(Body::from(mp4_bytes))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_rx.status(), StatusCode::OK);
    let rx_json: serde_json::Value =
        serde_json::from_slice(&to_bytes(r_rx.into_body(), 1024 * 1024).await.unwrap()).unwrap();
    assert!(Path::new(rx_json["wav_path"].as_str().unwrap()).is_file());
}

#[tokio::test]
async fn mcp_backend_protocol_tools_generate_audio_srt_and_guards() {
    use std::fs;
    use std::path::Path;
    use vs_domain::audio_prep::write_wav_s16le;
    use vs_studio::mcp::McpBackend;

    let tmp = TempDir::new().unwrap();
    let base = tmp.path();
    let pack_dir = base.join("data").join("voices_packs").join("narrador_david_mx");
    fs::create_dir_all(&pack_dir).unwrap();
    write_wav_s16le(&pack_dir.join("style_default.wav"), &vec![0.05f32; 24_000], 24_000).unwrap();
    fs::write(pack_dir.join("style_default_ref.txt"), "Hola MCP.").unwrap();

    let paths = StudioPaths::from_root(base.to_path_buf());
    let playbooks = PlaybookCatalog::load_from_dir(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../director/playbooks"),
    )
    .unwrap();
    let repo = Arc::new(
        SqliteProjectRepository::open(
            paths.studio_db_path.clone(),
            paths.refs_dir.clone(),
            paths.legacy_omnivoice_db_path.clone(),
            paths.legacy_voices_dir.clone(),
        )
        .unwrap(),
    );
    let vram = Arc::new(NvidiaVramGovernor::with_probe(Arc::new(|| Ok((8188, 600, 7588)))));
    let app = StudioApp::with_engines(
        paths,
        playbooks,
        vram,
        Arc::new(FakeSineTts::new()),
        Arc::new(FakeSineTts::new()),
        Arc::new(FfmpegMaster::new()),
        repo,
    )
    .unwrap();
    let mcp = McpBackend::with_app(app);

    // 1. initialize
    let init = mcp
        .handle_rpc_value(serde_json::json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {}
        }))
        .await
        .expect("initialize response");
    assert_eq!(init["result"]["protocolVersion"], "2024-11-05");
    assert_eq!(init["result"]["serverInfo"]["name"], "tesitura");

    // 2. notification returns None
    let notif = mcp
        .handle_rpc_value(serde_json::json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }))
        .await;
    assert!(notif.is_none());

    // 3. ping
    let ping = mcp
        .handle_rpc_value(serde_json::json!({"jsonrpc": "2.0", "id": 2, "method": "ping"}))
        .await
        .unwrap();
    assert_eq!(ping["id"], 2);
    assert!(ping["result"].is_object());

    // 4. tools/list has all 5 tools
    let tools_resp = mcp
        .handle_rpc_value(serde_json::json!({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}))
        .await
        .unwrap();
    let tool_names: Vec<&str> = tools_resp["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    assert_eq!(
        tool_names,
        vec![
            "tesitura_status",
            "tesitura_list_voices",
            "tesitura_auto_tag",
            "tesitura_generate_audio",
            "tesitura_evict_vram"
        ]
    );

    // 5. tesitura_list_voices
    let voices_resp = mcp
        .handle_rpc_value(serde_json::json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": { "name": "tesitura_list_voices", "arguments": {} }
        }))
        .await
        .unwrap();
    let voices_txt = voices_resp["result"]["content"][0]["text"].as_str().unwrap();
    let voices_json: serde_json::Value = serde_json::from_str(voices_txt).unwrap();
    assert_eq!(voices_json["count"], 1);
    assert_eq!(voices_json["voices"][0]["id"], "narrador_david_mx");

    // 6. tesitura_auto_tag
    let tag_resp = mcp
        .handle_rpc_value(serde_json::json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "tesitura_auto_tag",
                "arguments": { "text": "Alguien respiraba al otro lado de la cabina vacía.", "niche": "terror" }
            }
        }))
        .await
        .unwrap();
    let tag_json: serde_json::Value =
        serde_json::from_str(tag_resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert!(tag_json["tagged_text"].as_str().unwrap().contains('['));

    // 7. tesitura_generate_audio writes WAV + SRT to requested output_path
    let out_wav = base.join("mcp_out").join("demo.wav");
    let gen_resp = mcp
        .handle_rpc_value(serde_json::json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "tesitura_generate_audio",
                "arguments": {
                    "text": "[thoughtful] Hola desde el servidor MCP de Tesitura.",
                    "voice_id": "narrador_david_mx",
                    "format": "wav",
                    "output_path": out_wav.to_string_lossy(),
                    "write_srt": true
                }
            }
        }))
        .await
        .unwrap();
    assert_ne!(gen_resp["result"]["isError"], true, "got {gen_resp}");
    assert!(out_wav.is_file(), "MCP output WAV must exist");
    assert!(out_wav.with_extension("srt").is_file(), "MCP output SRT must exist");

    // 8. Oversized text (> 8000 chars) rejected cleanly
    let huge = "a".repeat(8001);
    let err_resp = mcp
        .handle_rpc_value(serde_json::json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": { "name": "tesitura_generate_audio", "arguments": { "text": huge } }
        }))
        .await
        .unwrap();
    assert_eq!(err_resp["result"]["isError"], true);

    // 9. tesitura_evict_vram
    let ev_resp = mcp
        .handle_rpc_value(serde_json::json!({
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": { "name": "tesitura_evict_vram", "arguments": {} }
        }))
        .await
        .unwrap();
    assert_ne!(ev_resp["result"]["isError"], true);

    // 10. Unknown method -> -32601
    let unk = mcp
        .handle_rpc_value(serde_json::json!({"jsonrpc": "2.0", "id": 9, "method": "nope/method"}))
        .await
        .unwrap();
    assert_eq!(unk["error"]["code"], -32601);
}

#[tokio::test]
async fn voxcpm2_ultimate_mode_and_denoise_forward_and_emit_ready_segments() {
    let (router, _tmp, _evictions, tts_spy) = make_test_router();

    let res = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/tts/generate")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "text": "[whisper] Alguien tocó la puerta.\n\n[dramatic] Nadie respondió.",
                        "engine": "voxcpm2",
                        "voice_id": "narrador_david_mx",
                        "voxcpm_mode": "ultimate",
                        "denoise": true,
                        "guidance_scale": 2.2,
                        "quality_mode": "studio",
                        "keep_warm": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::ACCEPTED);
    let body: serde_json::Value =
        serde_json::from_slice(&to_bytes(res.into_body(), 1024 * 1024).await.unwrap()).unwrap();
    let job_id = body["job_id"].as_str().unwrap().to_string();

    let mut final_job = serde_json::Value::Null;
    for _ in 0..80 {
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        let jr = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/tts/jobs/{job_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let j: serde_json::Value =
            serde_json::from_slice(&to_bytes(jr.into_body(), 1024 * 1024).await.unwrap()).unwrap();
        if matches!(j["status"].as_str(), Some("completed" | "failed" | "cancelled")) {
            final_job = j;
            break;
        }
    }
    assert_eq!(final_job["status"].as_str(), Some("completed"), "job: {final_job}");

    let ready_segs = final_job["ready_segments"].as_array().expect("ready_segments array");
    assert!(
        ready_segs.len() >= 2,
        "expected VoxCPM2 job to publish ready_segments for live playback, got {ready_segs:?}"
    );

    let reqs = tts_spy.last_requests.lock().unwrap();
    assert!(reqs.len() >= 2, "expected >=2 VoxCPM2 requests, got {}", reqs.len());
    for req in reqs.iter() {
        assert_eq!(req.voxcpm_mode.as_deref(), Some("ultimate"));
        assert!(req.denoise, "denoise flag must forward to SynthRequest");
        assert!(
            req.instruct.is_none(),
            "ultimate continuation mode must clear instruct, got {:?}",
            req.instruct
        );
    }
}

#[tokio::test]
async fn multi_speaker_routing_and_voice_design_four_style_pack() {
    let (router, _tmp, _evictions, tts_spy) = make_test_router();

    // 1. VoiceDesign with generate_style_pack=true creates base + all 4 style clips
    let res_vd = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/voices/design")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "name": "ElenaTest",
                        "accent": "es-MX",
                        "gender": "female",
                        "description": "warm clear female narrator",
                        "generate_style_pack": true,
                        "seed": 55,
                        "keep_warm": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_vd.status(), StatusCode::CREATED);
    let vd_json: serde_json::Value =
        serde_json::from_slice(&to_bytes(res_vd.into_body(), 1024 * 1024).await.unwrap()).unwrap();
    let styles = vd_json["voice"]["styles"].as_object().expect("styles map");
    assert_eq!(styles.len(), 4, "expected 4 generated styles, got {styles:?}");
    for k in ["default", "whisper", "dramatic", "amused"] {
        assert!(styles.contains_key(k), "missing style {k}");
    }

    // 2. Multi-speaker script routes [voz:David] and [voz:ElenaTest] to distinct ref_audios
    tts_spy.last_requests.lock().unwrap().clear();
    let res_gen = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/tts/generate")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "text": "[voz:David] [thoughtful] Alguien llamó a la puerta. [voz:ElenaTest] [whisper] No abras todavía.",
                        "engine": "qwen3_tts",
                        "voice_id": "narrador_david_mx",
                        "continuous_take": true,
                        "whisper_karaoke": false,
                        "batch_size": 3,
                        "keep_warm": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res_gen.status(), StatusCode::ACCEPTED);
    let gen_body: serde_json::Value =
        serde_json::from_slice(&to_bytes(res_gen.into_body(), 1024 * 1024).await.unwrap()).unwrap();
    let job_id = gen_body["job_id"].as_str().unwrap().to_string();

    let mut final_job = serde_json::Value::Null;
    for _ in 0..80 {
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        let jr = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/tts/jobs/{job_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let j: serde_json::Value =
            serde_json::from_slice(&to_bytes(jr.into_body(), 1024 * 1024).await.unwrap()).unwrap();
        if matches!(j["status"].as_str(), Some("completed" | "failed" | "cancelled")) {
            final_job = j;
            break;
        }
    }
    assert_eq!(final_job["status"].as_str(), Some("completed"), "job: {final_job}");

    let reqs = tts_spy.last_requests.lock().unwrap();
    assert_eq!(reqs.len(), 2, "expected 2 distinct speaker requests, got {}", reqs.len());
    let ref_paths: Vec<String> = reqs
        .iter()
        .filter_map(|r| r.ref_audio.as_ref().map(|p| p.to_string_lossy().into_owned()))
        .collect();
    assert_ne!(ref_paths[0], ref_paths[1], "David and ElenaTest must use distinct ref_audio clips: {ref_paths:?}");
}



