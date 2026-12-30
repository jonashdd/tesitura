use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use tempfile::TempDir;
use vs_adapters::config::StudioPaths;
use vs_adapters::ffmpeg_master::FfmpegMaster;
use vs_adapters::sqlite_repo::SqliteProjectRepository;
use vs_adapters::voxcpm2_sidecar::VoxCpm2Sidecar;
use vs_adapters::vram_governor::NvidiaVramGovernor;
use vs_adapters::whisper_aligner::WhisperAligner;
use vs_domain::audio_prep::write_wav_s16le;
use vs_domain::ports::{
    AudioMasterPort, MasterRequest, MasterSegmentInput, ProjectRepositoryPort, SpeechRecord,
    SynthRequest, TtsEnginePort, VramGovernorPort, VramLeaseOwner,
};
use vs_domain::script::{Emotion, EngineId, Pace};

#[test]
fn studio_paths_discovers_real_voxcpm2_snapshot_and_whisper_caches() {
    let paths = StudioPaths::from_root(PathBuf::from(r"C:\Users\josel\Documents\voicestudios"));
    assert!(paths.playbooks_dir.is_dir());
    assert!(paths.refs_dir.is_dir());
    assert!(paths.qwen3_python.is_file(), "active Qwen3-TTS venv must remain intact");
    assert!(
        paths.qwen3_snapshot_dir.is_some(),
        "Qwen3-TTS local snapshot should be auto-discovered"
    );
    assert!(paths.voxcpm2_sidecar_script.is_file());
    assert!(
        paths.voxcpm2_fast_worker_active,
        "real studio root should activate workers/voxcpm2_fast_worker.py"
    );
    assert!(paths
        .voxcpm2_sidecar_script
        .ends_with("voxcpm2_fast_worker.py"));
    let whisper_models = paths.discover_faster_whisper_models();
    assert!(
        whisper_models.iter().any(|(size, _)| size == "small"),
        "Should discover active faster-whisper-small model, got {whisper_models:?}"
    );
}

#[test]
fn voxcpm2_binary_frame_ipc_mock_lifecycle_ready_ping_progress_audio_shutdown() {
    let tmp = TempDir::new().unwrap();
    let mock_script = tmp.path().join("mock_voxcpm2_sidecar.py");
    let py_code = r#"import base64, json, math, os, struct, sys

_frame_fd = os.dup(1)
os.dup2(2, 1)
stdout = os.fdopen(_frame_fd, "wb")
stdin = sys.stdin.buffer

def send(obj):
    body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    stdout.write(struct.pack("!I", len(body)))
    stdout.write(body)
    stdout.flush()

def recv():
    hdr = stdin.read(4)
    if len(hdr) < 4:
        return None
    (n,) = struct.unpack("!I", hdr)
    data = bytearray()
    while len(data) < n:
        chunk = stdin.read(n - len(data))
        if not chunk:
            return None
        data.extend(chunk)
    return json.loads(bytes(data).decode("utf-8"))

print("noisy library print redirected to stderr", flush=True)
send({"op": "ready", "engine": "voxcpm2", "sample_rate": 48000})

while True:
    msg = recv()
    if msg is None:
        break
    op = msg.get("op")
    if op == "ping":
        send({"op": "pong", "vram_mb": 4980.5})
    elif op == "synthesize":
        assert "[emphasis]" not in msg["text"]
        assert "[slow]" not in msg["text"]
        # If ref_audio was >30s, caller must have dropped ref_text!
        if msg.get("instruct") == "check_capped_ref":
            assert not msg.get("ref_text"), f"expected dropped ref_text, got {msg.get('ref_text')}"
        for pct in (10, 55, 95):
            send({"op": "progress", "stage": "generating", "percent": pct})
        sr = 48000
        # 0.4s leading silence + 0.4s of 440Hz sine at 0.5 amp + 1.2s of near-zero silence
        lead_n = int(0.4 * sr)
        voiced_n = int(0.4 * sr)
        tail_n = int(1.2 * sr)
        samples = [0.00001] * lead_n
        samples.extend(0.5 * math.sin(2.0 * math.pi * 440.0 * i / sr) for i in range(voiced_n))
        samples.extend([0.00001] * tail_n)
        pcm = struct.pack(f"<{len(samples)}f", *samples)
        send({
            "op": "audio",
            "audio_pcm_b64": base64.b64encode(pcm).decode("ascii"),
            "audio_format": "f32le",
            "sample_rate": sr,
            "n_samples": len(samples),
        })
    elif op == "shutdown":
        break
"#;
    fs::write(&mock_script, py_code).unwrap();

    // Create a 32-second reference WAV to test >30s capping & ref_text dropping
    let ref_wav = tmp.path().join("long_ref.wav");
    write_wav_s16le(&ref_wav, &vec![0.25f32; 32 * 8000], 8000).unwrap();

    let paths = StudioPaths::from_root(PathBuf::from(r"C:\Users\josel\Documents\voicestudios"));
    let python = if paths.voxcpm2_python.is_file() {
        paths.voxcpm2_python.clone()
    } else {
        paths.runtime_python.clone()
    };

    let sidecar = VoxCpm2Sidecar::new(python, mock_script, tmp.path().to_path_buf(), None);
    assert!(sidecar.is_available());

    let vram_mb = sidecar.ping().expect("ping mock sidecar");
    assert!((vram_mb - 4980.5).abs() < 0.1);
    assert!(sidecar.is_running());

    let out = sidecar
        .synthesize(&SynthRequest {
            text: "Nadie sobrevivió esa noche.".into(),
            instruct: Some("check_capped_ref".into()),
            ref_audio: Some(ref_wav),
            ref_text: Some("este ref_text debe descartarse al recortar a 30s".into()),
            language: "es".into(),
            seed: Some(42),
            ..Default::default()
        })
        .expect("synthesize via binary frame mock");

    assert_eq!(out.sample_rate, 48_000);
    // 0.03s lead pad + 0.4s voiced + 0.07s tail pad = ~0.50s (trimmed from 2.00s raw output!)
    assert!(
        out.duration_sec >= 0.44 && out.duration_sec <= 0.56,
        "expected ~0.50s after RMS lead+tail silence trim, got {}s",
        out.duration_sec
    );

    sidecar.shutdown().expect("clean shutdown");
    assert!(!sidecar.is_running());
}

#[test]
fn vram_governor_enforces_5100mb_budget_and_evicts_on_owner_switch() {
    let evictions = Arc::new(AtomicUsize::new(0));
    let ev_clone = Arc::clone(&evictions);

    // 1. Low VRAM probe (< 5100 MB free)
    let low_gov = NvidiaVramGovernor::with_probe(Arc::new(|| Ok((8188, 4000, 4188))));
    low_gov.register_evictor(Arc::new(move || {
        ev_clone.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }));
    let st_low = low_gov.status().unwrap();
    assert!(!st_low.safe_for_voxcpm2);
    assert!(st_low
        .warning
        .as_deref()
        .unwrap_or("")
        .contains("RTX 4060"));

    // Acquire TTS, then switch to AsrAligner -> must auto-evict TTS sidecar!
    low_gov.acquire(VramLeaseOwner::TtsSidecar).unwrap();
    assert_eq!(evictions.load(Ordering::SeqCst), 0);
    let st_asr = low_gov.acquire(VramLeaseOwner::AsrAligner).unwrap();
    assert_eq!(st_asr.active_owner, Some(VramLeaseOwner::AsrAligner));
    assert_eq!(evictions.load(Ordering::SeqCst), 1);

    // 2. Real nvidia-smi probe on host machine
    let real_gov = NvidiaVramGovernor::new();
    let real_st = real_gov.status().expect("real nvidia-smi probe");
    assert!(real_st.total_mb >= 4000);
}

#[test]
fn ffmpeg_master_assembles_silences_fits_tempo_and_runs_two_pass_loudnorm() {
    let tmp = TempDir::new().unwrap();
    let seg1 = tmp.path().join("seg1.wav");
    let seg2 = tmp.path().join("seg2.wav");

    let sr = 48_000u32;
    let tone1: Vec<f32> = (0..(sr as usize))
        .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin())
        .collect();
    let tone2: Vec<f32> = (0..(sr as usize))
        .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 554.37 * i as f32 / sr as f32).sin())
        .collect();
    write_wav_s16le(&seg1, &tone1, sr).unwrap();
    write_wav_s16le(&seg2, &tone2, sr).unwrap();

    let master = FfmpegMaster::new();
    assert!(master.ffmpeg_available());
    assert!(master.has_rubberband());

    let aligner = WhisperAligner::proportional();
    let out_dir = tmp.path().join("master_out");

    let report = master
        .master(
            &MasterRequest {
                title: "Prueba Master".into(),
                language: "es".into(),
                segments: vec![
                    MasterSegmentInput {
                        id: 1,
                        wav_path: seg1,
                        text: "Todo empezó una noche oscura.".into(),
                        pause_after_ms: 400,
                        emotion: Emotion::Calm,
                        pace: Pace::Normal,
                        whisper: false,
                        emphasis_words: vec!["oscura".into()],
                        speaker: Some("Narrador".into()),
                        voice_id: Some("terror".into()),
                        gain_db: 0.0,
                        fade_ms: 12,
                        tempo_factor: 1.0,
                        intimate_eq: false,
                        pre_reaction_wav: None,
                        has_explicit_pause: false,
                        dialogue_eq: false,
                    },
                    MasterSegmentInput {
                        id: 2,
                        wav_path: seg2,
                        text: "Nadie miró hacia atrás.".into(),
                        pause_after_ms: 0,
                        emotion: Emotion::Afraid,
                        pace: Pace::Slow,
                        whisper: true,
                        emphasis_words: vec!["Nadie".into()],
                        speaker: Some("Sombra".into()),
                        voice_id: Some("terror".into()),
                        gain_db: 0.0,
                        fade_ms: 12,
                        tempo_factor: 1.0,
                        intimate_eq: false,
                        pre_reaction_wav: None,
                        has_explicit_pause: false,
                        dialogue_eq: false,
                    },
                ],
                out_dir: out_dir.clone(),
                target_wpm: [135.0, 155.0],
                target_lufs: -14.4,
                target_true_peak_db: -1.0,
                fit_wpm: true,
                tempo_override: None,
                master_enabled: true,
            },
            &aligner,
        )
        .expect("ffmpeg 2-pass master");

    assert!(report.narration_path.is_file());
    assert!(report.captions_path.is_file());
    assert!(report.report_path.is_file());
    assert!(
        (report.loudness.measured_lufs - (-14.4)).abs() <= 0.8,
        "expected ~-14.4 LUFS, got {}",
        report.loudness.measured_lufs
    );
    assert!(report.loudness.measured_true_peak_db <= -0.8);
    assert_eq!(report.captions.segments.len(), 2);
    assert_eq!(report.captions.segments[0].words.len(), 5);
    assert!(report.captions.segments[0]
        .words
        .iter()
        .any(|w| w.emphasis && w.word.contains("oscura")));
    assert!(
        report.captions.segments[1].start > report.captions.segments[0].end,
        "400ms silence gap must separate segment 1 and segment 2"
    );
}

#[test]
fn sqlite_repo_bootstraps_voices_and_updates_speeches() {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("studio.db");
    let paths = StudioPaths::from_root(PathBuf::from(r"C:\Users\josel\Documents\voicestudios"));

    let repo = SqliteProjectRepository::open(
        db_path,
        paths.refs_dir.clone(),
        paths.legacy_omnivoice_db_path.clone(),
        paths.legacy_voices_dir.clone(),
    )
    .expect("open studio.db");

    let imported = repo.bootstrap_voices().expect("bootstrap voices");
    assert!(imported >= 4, "expected terror, animado, curiosidad + demo0001");

    // Idempotent second run
    let second = repo.bootstrap_voices().unwrap();
    assert_eq!(second, 0);

    let voices = repo.list_voices().unwrap();
    let ids: Vec<&str> = voices.iter().map(|v| v.id.as_str()).collect();
    assert!(ids.contains(&"terror"));
    assert!(ids.contains(&"animado"));
    assert!(ids.contains(&"curiosidad"));
    assert!(ids.contains(&"demo0001"));

    // Speech CRUD + update_speech for single-phrase reroll
    let saved = repo
        .save_speech(&SpeechRecord {
            id: "sp_test_1".into(),
            title: "Sótano".into(),
            raw_tagged_text: "[thoughtful] A las tres.".into(),
            voice_id: "terror".into(),
            engine: "qwen3_tts".into(),
            niche: "terror".into(),
            accent: "auto".into(),
            quality_mode: "batch_2".into(),
            guidance_scale: 0.78,
            stability: 0.5,
            similarity: 0.75,
            speed: 1.0,
            seed: Some(42),
            master_enabled: true,
            audio_path: "speeches/sp_test_1/narration.wav".into(),
            captions_path: "speeches/sp_test_1/captions.json".into(),
            duration_seconds: 2.5,
            wpm: 140.0,
            lufs: -14.4,
            phrases_json: "[]".into(),
            created_at: String::new(),
        })
        .expect("save speech");
    assert_eq!(saved.id, "sp_test_1");

    let mut modified = saved.clone();
    modified.duration_seconds = 3.1;
    modified.wpm = 148.5;
    modified.lufs = -14.2;
    modified.phrases_json = "[{\"index\":1}]".into();

    let updated = repo.update_speech(&modified).expect("update speech");
    assert!((updated.duration_seconds - 3.1).abs() < 0.001);
    assert!((updated.wpm - 148.5).abs() < 0.01);
    assert!((updated.lufs - (-14.2)).abs() < 0.01);
    assert_eq!(updated.phrases_json, "[{\"index\":1}]");

    let reloaded = repo.get_speech("sp_test_1").unwrap().unwrap();
    assert!((reloaded.duration_seconds - 3.1).abs() < 0.001);
    assert_eq!(reloaded.phrases_json, "[{\"index\":1}]");
}

#[test]
fn voxcpm2_sidecar_forwards_clamped_guidance_scale_and_num_step_in_ipc() {
    let tmp = TempDir::new().unwrap();
    let mock_script = tmp.path().join("mock_controls_sidecar.py");
    let py_code = r#"import base64, json, math, os, struct, sys

_frame_fd = os.dup(1)
os.dup2(2, 1)
stdout = os.fdopen(_frame_fd, "wb")
stdin = sys.stdin.buffer

def send(obj):
    body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    stdout.write(struct.pack("!I", len(body)))
    stdout.write(body)
    stdout.flush()

def recv():
    hdr = stdin.read(4)
    if len(hdr) < 4:
        return None
    (n,) = struct.unpack("!I", hdr)
    data = bytearray()
    while len(data) < n:
        chunk = stdin.read(n - len(data))
        if not chunk:
            return None
        data.extend(chunk)
    return json.loads(bytes(data).decode("utf-8"))

send({"op": "ready", "engine": "voxcpm2", "sample_rate": 48000})

while True:
    msg = recv()
    if msg is None:
        break
    op = msg.get("op")
    if op == "synthesize":
        gs = float(msg["guidance_scale"])
        ns = int(msg["num_step"])
        # Verify clamping bounds [1.0, 4.0] and [4, 32]
        assert 1.0 <= gs <= 4.0, f"guidance_scale out of bounds: {gs}"
        assert 4 <= ns <= 32, f"num_step out of bounds: {ns}"
        if msg["text"] == "clamp_high":
            assert abs(gs - 4.0) < 1e-6, f"expected 4.0, got {gs}"
            assert ns == 32, f"expected 32, got {ns}"
        elif msg["text"] == "clamp_low":
            assert abs(gs - 1.0) < 1e-6, f"expected 1.0, got {gs}"
            assert ns == 4, f"expected 4, got {ns}"
        else:
            assert abs(gs - 2.6) < 1e-6, f"expected 2.6, got {gs}"
            assert ns == 17, f"expected 17, got {ns}"

        sr = 48000
        samples = [0.3 * math.sin(2.0 * math.pi * 440.0 * i / sr) for i in range(int(0.25 * sr))]
        pcm = struct.pack(f"<{len(samples)}f", *samples)
        send({
            "op": "audio",
            "audio_pcm_b64": base64.b64encode(pcm).decode("ascii"),
            "audio_format": "f32le",
            "sample_rate": sr,
            "n_samples": len(samples),
        })
    elif op == "shutdown":
        break
"#;
    fs::write(&mock_script, py_code).unwrap();

    let paths = StudioPaths::from_root(PathBuf::from(r"C:\Users\josel\Documents\voicestudios"));
    let python = if paths.voxcpm2_python.is_file() {
        paths.voxcpm2_python.clone()
    } else {
        paths.runtime_python.clone()
    };

    let sidecar = VoxCpm2Sidecar::new(python, mock_script, tmp.path().to_path_buf(), None);

    sidecar
        .synthesize(&SynthRequest {
            text: "normal_controls".into(),
            guidance_scale: Some(2.6),
            num_step: Some(17),
            ..Default::default()
        })
        .expect("normal controls forwarded");

    sidecar
        .synthesize(&SynthRequest {
            text: "clamp_high".into(),
            guidance_scale: Some(9.5),
            num_step: Some(99),
            ..Default::default()
        })
        .expect("high controls clamped");

    sidecar
        .synthesize(&SynthRequest {
            text: "clamp_low".into(),
            guidance_scale: Some(0.2),
            num_step: Some(1),
            ..Default::default()
        })
        .expect("low controls clamped");

    sidecar.shutdown().unwrap();
}

#[test]
fn ffmpeg_master_applies_micro_fade_gain_contrast_highpass_tempo_override_and_voice_upload() {
    use vs_domain::audio_prep::read_wav_mono_f32;

    let tmp = TempDir::new().unwrap();
    let seg_normal = tmp.path().join("seg_normal.wav");
    let seg_whisper = tmp.path().join("seg_whisper.wav");
    let sr = 48_000u32;

    // Identical raw amplitude (0.30) on both segments: whisper gets -3.0 dB contrast, normal gets +1.0 dB
    let tone_a: Vec<f32> = (0..(sr as usize))
        .map(|i| 0.30 * (2.0 * std::f32::consts::PI * 300.0 * i as f32 / sr as f32).sin())
        .collect();
    let tone_b: Vec<f32> = (0..(sr as usize))
        .map(|i| 0.30 * (2.0 * std::f32::consts::PI * 300.0 * i as f32 / sr as f32).sin())
        .collect();
    write_wav_s16le(&seg_normal, &tone_a, sr).unwrap();
    write_wav_s16le(&seg_whisper, &tone_b, sr).unwrap();

    let master = FfmpegMaster::new();
    let aligner = WhisperAligner::proportional();
    let out_dir = tmp.path().join("expressive_master");

    let report = master
        .master(
            &MasterRequest {
                title: "Contraste Actoral".into(),
                language: "es".into(),
                segments: vec![
                    MasterSegmentInput {
                        id: 1,
                        wav_path: seg_normal,
                        text: "Nadie creyó la advertencia del valle.".into(),
                        pause_after_ms: 200,
                        emotion: Emotion::Tense,
                        pace: Pace::Normal,
                        whisper: false,
                        emphasis_words: vec!["Nadie".into()],
                        speaker: None,
                        voice_id: Some("terror".into()),
                        gain_db: 1.0,
                        fade_ms: 12,
                        tempo_factor: 1.0,
                        intimate_eq: false,
                        pre_reaction_wav: None,
                        has_explicit_pause: false,
                        dialogue_eq: false,
                    },
                    MasterSegmentInput {
                        id: 2,
                        wav_path: seg_whisper,
                        text: "Jamás toques la ceniza.".into(),
                        pause_after_ms: 0,
                        emotion: Emotion::Mysterious,
                        pace: Pace::Slow,
                        whisper: true,
                        emphasis_words: vec!["ceniza".into()],
                        speaker: None,
                        voice_id: Some("terror".into()),
                        gain_db: -3.0,
                        fade_ms: 12,
                        tempo_factor: 1.0,
                        intimate_eq: true,
                        pre_reaction_wav: None,
                        has_explicit_pause: false,
                        dialogue_eq: false,
                    },
                ],
                out_dir,
                target_wpm: [135.0, 155.0],
                target_lufs: -14.4,
                target_true_peak_db: -1.0,
                fit_wpm: false,
                tempo_override: Some(1.15),
                master_enabled: true,
            },
            &aligner,
        )
        .expect("expressive ffmpeg master");

    // 2.2s raw stretched at 1.15x -> ~1.91s
    assert!(
        report.duration_seconds >= 1.75 && report.duration_seconds <= 2.08,
        "expected ~1.91s after tempo_override=1.15, got {:.3}s",
        report.duration_seconds
    );
    assert!((report.wpm.fit_ratio - 1.15).abs() < 0.02);
    assert_eq!(
        report.wpm.fit_filter.as_deref(),
        Some("atempo"),
        "expected WSOLA atempo instead of bare rubberband"
    );

    // Also verify widened slow tempo range (0.80x) works cleanly with atempo!
    let seg_slow_src = tmp.path().join("seg_slow.wav");
    write_wav_s16le(&seg_slow_src, &tone_a, sr).unwrap();
    let slow_report = master
        .master(
            &MasterRequest {
                title: "Lento WSOLA".into(),
                language: "es".into(),
                segments: vec![MasterSegmentInput {
                    id: 1,
                    wav_path: seg_slow_src,
                    text: "Prueba lenta.".into(),
                    pause_after_ms: 0,
                    emotion: Emotion::Calm,
                    pace: Pace::Normal,
                    whisper: false,
                    emphasis_words: vec![],
                    speaker: None,
                    voice_id: Some("terror".into()),
                    gain_db: 0.0,
                    fade_ms: 12,
                    tempo_factor: 1.0,
                    intimate_eq: false,
                    pre_reaction_wav: None,
                    has_explicit_pause: false,
                    dialogue_eq: false,
                }],
                out_dir: tmp.path().join("slow_master"),
                target_wpm: [135.0, 155.0],
                target_lufs: -14.4,
                target_true_peak_db: -1.0,
                fit_wpm: false,
                tempo_override: Some(0.80),
                master_enabled: false,
            },
            &aligner,
        )
        .expect("slow tempo_override=0.80 master");
    assert_eq!(slow_report.wpm.fit_filter.as_deref(), Some("atempo"));
    assert!((slow_report.wpm.fit_ratio - 0.80).abs() < 0.02);
    assert!(
        slow_report.duration_seconds >= 1.18 && slow_report.duration_seconds <= 1.32,
        "expected ~1.25s after 0.80x stretch of 1.0s clip, got {:.3}s",
        slow_report.duration_seconds
    );
    assert!(
        (report.loudness.measured_lufs - (-14.4)).abs() <= 0.8,
        "expected ~-14.4 LUFS, got {}",
        report.loudness.measured_lufs
    );

    // Check dynamic gain contrast survived 2-pass linear loudnorm!
    // Segment 1 (+1.0 dB) RMS should be noticeably louder than Segment 2 (-3.0 dB) RMS (~4 dB diff)
    let mastered = read_wav_mono_f32(&report.narration_path).unwrap();
    let n = mastered.samples.len();
    let rms = |slice: &[f32]| -> f32 {
        let sum: f32 = slice.iter().map(|x| x * x).sum();
        (sum / slice.len().max(1) as f32).sqrt()
    };
    // Middle of first half vs middle of second half
    let rms_seg1 = rms(&mastered.samples[(n / 10)..(n * 35 / 100)]);
    let rms_seg2 = rms(&mastered.samples[(n * 65 / 100)..(n * 90 / 100)]);
    let diff_db = 20.0 * (rms_seg1 / rms_seg2.max(1e-6)).log10();
    assert!(
        diff_db >= 2.5,
        "expected >= 2.5 dB dynamic contrast preserved between dramatic (+1 dB) and whisper (-3 dB), got {diff_db:.2} dB"
    );

    // Verify micro fade-in at the very start (first 2ms near zero)
    let head_peak = mastered.samples[0..60]
        .iter()
        .map(|s| s.abs())
        .fold(0.0f32, f32::max);
    assert!(
        head_peak < rms_seg1 * 0.5,
        "expected smooth 12ms fade-in at start, head_peak={head_peak:.4}, rms_seg1={rms_seg1:.4}"
    );

    // Verify universal uploaded voice normalization (MP3 -> 48kHz mono PCM16 WAV trimmed with -50 dBFS gate)
    let src_wav_for_mp3 = tmp.path().join("upload_src.wav");
    let mut upload_samples = vec![0.0001f32; 48_000 / 2]; // 0.5s silence
    upload_samples.extend((0..48_000).map(|i| {
        0.35 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 48_000.0).sin()
    })); // 1.0s voice
    upload_samples.extend(vec![0.0001f32; 48_000 / 2]); // 0.5s silence
    write_wav_s16le(&src_wav_for_mp3, &upload_samples, 48_000).unwrap();

    let mp3_path = tmp.path().join("sample_voice.mp3");
    let status = std::process::Command::new("ffmpeg")
        .args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            src_wav_for_mp3.to_str().unwrap(),
            "-c:a",
            "libmp3lame",
            "-b:a",
            "128k",
            mp3_path.to_str().unwrap(),
        ])
        .status()
        .expect("encode test mp3");
    assert!(status.success());

    let mp3_bytes = fs::read(&mp3_path).unwrap();
    let normalized_out = tmp.path().join("normalized_voice.wav");
    let dur = FfmpegMaster::normalize_uploaded_voice(&mp3_bytes, "mp3", &normalized_out)
        .expect("normalize uploaded mp3 voice");
    assert!(normalized_out.is_file());
    // 1.0s voiced + 2*0.05s trim pad = ~1.1s (silence trimmed from 2.0s!)
    assert!(
        dur >= 0.9 && dur <= 1.35,
        "expected trimmed ~1.1s voice sample, got {dur:.3}s"
    );
    let norm_decoded = read_wav_mono_f32(&normalized_out).unwrap();
    assert_eq!(norm_decoded.sample_rate, 48_000);
}

#[test]
fn sqlite_repo_persists_lists_and_deletes_speech_history_records() {
    use vs_domain::ports::SpeechRecord;

    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("studio.db");
    let paths = StudioPaths::from_root(PathBuf::from(r"C:\Users\josel\Documents\voicestudios"));

    let repo = SqliteProjectRepository::open(
        db_path,
        paths.refs_dir.clone(),
        paths.legacy_omnivoice_db_path.clone(),
        paths.legacy_voices_dir.clone(),
    )
    .expect("open studio.db");

    let s1 = repo
        .save_speech(&SpeechRecord {
            id: "sp_001".into(),
            title: "Pacto en Santa Elena".into(),
            raw_tagged_text: "[thoughtful] Hacer un pacto... [whisper] jamás toques la ceniza."
                .into(),
            voice_id: "terror".into(),
            engine: "voxcpm2".into(),
            niche: "terror".into(),
            accent: "es-MX".into(),
            quality_mode: "balanced".into(),
            guidance_scale: 2.1,
            stability: 0.5,
            similarity: 0.75,
            speed: 1.0,
            seed: Some(42),
            master_enabled: true,
            audio_path: "speeches/sp_001/narration.wav".into(),
            captions_path: "speeches/sp_001/captions.json".into(),
            duration_seconds: 8.4,
            wpm: 145.2,
            lufs: -14.4,
            phrases_json: "[]".into(),
            created_at: "2026-01-01T10:00:00Z".into(),
        })
        .expect("save speech 1");
    assert_eq!(s1.id, "sp_001");
    assert_eq!(s1.accent, "es-MX");

    let _s2 = repo
        .save_speech(&SpeechRecord {
            id: "sp_002".into(),
            title: "Segundo Relato".into(),
            raw_tagged_text: "[dramatic] Nadie volvió.".into(),
            voice_id: "terror".into(),
            engine: "voxcpm2".into(),
            niche: "terror".into(),
            accent: "es-AR".into(),
            quality_mode: "studio".into(),
            guidance_scale: 2.5,
            stability: 0.65,
            similarity: 0.85,
            speed: 1.05,
            seed: None,
            master_enabled: false,
            audio_path: "speeches/sp_002/narration.wav".into(),
            captions_path: "speeches/sp_002/captions.json".into(),
            duration_seconds: 2.1,
            wpm: 150.0,
            lufs: -16.0,
            phrases_json: "[]".into(),
            created_at: "2026-01-01T10:05:00Z".into(),
        })
        .expect("save speech 2");

    let list = repo.list_speeches().expect("list speeches");
    assert_eq!(list.len(), 2);
    assert_eq!(list[0].id, "sp_002", "newest speech first");
    assert_eq!(list[1].id, "sp_001");

    let fetched = repo.get_speech("sp_001").unwrap().expect("get speech");
    assert_eq!(fetched.title, "Pacto en Santa Elena");
    assert!(fetched.master_enabled);

    assert!(repo.delete_speech("sp_001").unwrap());
    assert!(!repo.delete_speech("sp_001").unwrap());
    assert_eq!(repo.list_speeches().unwrap().len(), 1);
}

#[test]
fn studio_paths_prefers_fast_prompt_cache_worker_when_present_and_falls_back_cleanly() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path().join("portable_studio");
    let legacy = root
        .join("runtime")
        .join("project")
        .join("backend")
        .join("engines")
        .join("voxcpm2_subprocess")
        .join("main.py");
    fs::create_dir_all(legacy.parent().unwrap()).unwrap();
    fs::write(&legacy, "# legacy").unwrap();

    // Without workers/voxcpm2_fast_worker.py -> falls back to legacy script
    let paths_legacy = StudioPaths::from_root(root.clone());
    assert!(!paths_legacy.voxcpm2_fast_worker_active);
    assert_eq!(paths_legacy.voxcpm2_sidecar_script, legacy);

    // With workers/voxcpm2_fast_worker.py -> prefers fast worker!
    let fast = root.join("workers").join("voxcpm2_fast_worker.py");
    fs::create_dir_all(fast.parent().unwrap()).unwrap();
    fs::write(&fast, "# fast worker").unwrap();

    let paths_fast = StudioPaths::from_root(root);
    assert!(paths_fast.voxcpm2_fast_worker_active);
    assert_eq!(paths_fast.voxcpm2_sidecar_script, fast);
}

#[test]
fn voxcpm2_sidecar_reuses_prepared_ref_wav_and_tracks_prompt_cache_hit() {
    let tmp = TempDir::new().unwrap();
    let mock_script = tmp.path().join("mock_prompt_cache_worker.py");
    let py_code = r#"import base64, json, math, os, struct, sys

_frame_fd = os.dup(1)
os.dup2(2, 1)
stdout = os.fdopen(_frame_fd, "wb")
stdin = sys.stdin.buffer

def send(obj):
    body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    stdout.write(struct.pack("!I", len(body)))
    stdout.write(body)
    stdout.flush()

def recv():
    hdr = stdin.read(4)
    if len(hdr) < 4:
        return None
    (n,) = struct.unpack("!I", hdr)
    data = bytearray()
    while len(data) < n:
        chunk = stdin.read(n - len(data))
        if not chunk:
            return None
        data.extend(chunk)
    return json.loads(bytes(data).decode("utf-8"))

send({"op": "ready", "engine": "voxcpm2", "worker": "fast_prompt_cache", "sample_rate": 48000, "sdpa_kv_slice_patched": True})

seen_keys = set()
while True:
    msg = recv()
    if msg is None:
        break
    op = msg.get("op")
    if op == "synthesize":
        ref_path = msg.get("ref_audio")
        assert ref_path and os.path.isfile(ref_path), f"missing ref_audio: {ref_path}"
        st = os.stat(ref_path)
        key = (ref_path, st.st_mtime_ns, st.st_size)
        hit = key in seen_keys
        seen_keys.add(key)

        sr = 48000
        samples = [0.3 * math.sin(2.0 * math.pi * 440.0 * i / sr) for i in range(int(0.2 * sr))]
        pcm = struct.pack(f"<{len(samples)}f", *samples)
        send({
            "op": "audio",
            "audio_pcm_b64": base64.b64encode(pcm).decode("ascii"),
            "audio_format": "f32le",
            "sample_rate": sr,
            "n_samples": len(samples),
            "prompt_cache_hit": hit,
        })
    elif op == "shutdown":
        break
"#;
    fs::write(&mock_script, py_code).unwrap();

    let ref_wav = tmp.path().join("voice_ref.wav");
    write_wav_s16le(&ref_wav, &vec![0.2f32; 16_000], 16_000).unwrap();

    let paths = StudioPaths::from_root(PathBuf::from(r"C:\Users\josel\Documents\voicestudios"));
    let python = if paths.voxcpm2_python.is_file() {
        paths.voxcpm2_python.clone()
    } else {
        paths.runtime_python.clone()
    };

    let sidecar = VoxCpm2Sidecar::new(python, mock_script, tmp.path().to_path_buf(), None);

    // Call 1: cache miss (populates prepared ref cache + worker prompt_cache)
    sidecar
        .synthesize(&SynthRequest {
            text: "Primera frase de prueba.".into(),
            ref_audio: Some(ref_wav.clone()),
            instruct: Some("calm broadcaster".into()),
            ..Default::default()
        })
        .expect("first synth");
    assert_eq!(sidecar.prepared_ref_cache_len(), 1);
    assert_eq!(sidecar.last_prompt_cache_hit(), Some(false));
    assert_eq!(sidecar.prompt_cache_hits(), 0);
    assert!(sidecar.sdpa_kv_slice_patched(), "sidecar must record sdpa_kv_slice_patched from ready frame");

    // Call 2: MUST reuse the exact same prepared ref WAV path -> prompt_cache_hit == true!
    sidecar
        .synthesize(&SynthRequest {
            text: "Segunda frase con misma voz.".into(),
            ref_audio: Some(ref_wav.clone()),
            instruct: Some("dramatic broadcaster".into()),
            ..Default::default()
        })
        .expect("second synth");
    assert_eq!(sidecar.prepared_ref_cache_len(), 1);
    assert_eq!(sidecar.last_prompt_cache_hit(), Some(true));
    assert_eq!(sidecar.prompt_cache_hits(), 1);

    // Shutdown MUST clear prepared ref cache cleanly
    sidecar.shutdown().unwrap();
    assert_eq!(sidecar.prepared_ref_cache_len(), 0);
}

#[test]
fn ffmpeg_master_parallel_normalization_preserves_order_and_durations() {
    let tmp = TempDir::new().unwrap();
    let sr = 48_000u32;
    let mut segs = Vec::new();
    for i in 0..6usize {
        let wav = tmp.path().join(format!("seg_{i}.wav"));
        let dur_samples = (sr as usize) / 2 + i * 2400; // distinct durations 0.50s..0.75s
        let freq = 280.0 + (i as f32) * 40.0;
        let samples: Vec<f32> = (0..dur_samples)
            .map(|k| 0.28 * (2.0 * std::f32::consts::PI * freq * k as f32 / sr as f32).sin())
            .collect();
        write_wav_s16le(&wav, &samples, sr).unwrap();
        segs.push(MasterSegmentInput {
            id: i + 1,
            wav_path: wav,
            text: format!("Frase paralela numero {}.", i + 1),
            pause_after_ms: if i == 5 { 0 } else { 200 },
            emotion: Emotion::Calm,
            pace: Pace::Normal,
            whisper: i == 2,
            emphasis_words: vec![],
            speaker: None,
            voice_id: Some("terror".into()),
            gain_db: if i == 2 { -3.0 } else { 0.0 },
            fade_ms: 12,
            tempo_factor: 1.0,
            intimate_eq: i == 2,
            pre_reaction_wav: None,
            has_explicit_pause: false,
            dialogue_eq: false,
        });
    }

    let master = FfmpegMaster::new();
    let aligner = WhisperAligner::proportional();
    let out_dir = tmp.path().join("parallel_out");

    let report = master
        .master(
            &MasterRequest {
                title: "Paralelo 6 Segs".into(),
                language: "es".into(),
                segments: segs,
                out_dir,
                target_wpm: [130.0, 160.0],
                target_lufs: -14.4,
                target_true_peak_db: -1.0,
                fit_wpm: false,
                tempo_override: None,
                master_enabled: true,
            },
            &aligner,
        )
        .expect("parallel ffmpeg master");

    assert_eq!(report.segments_count, 6);
    assert_eq!(report.captions.segments.len(), 6);
    for i in 0..6 {
        assert_eq!(report.captions.segments[i].id, i + 1);
        assert!(report.captions.segments[i].text.contains(&(i + 1).to_string()));
        if i > 0 {
            assert!(
                report.captions.segments[i].start > report.captions.segments[i - 1].end,
                "segment {} must start strictly after segment {}",
                i + 1,
                i
            );
        }
    }
    assert!(report.loudness.pass);
}

#[test]
fn sqlite_repo_voice_crud_and_additive_speeches_migration() {
    use rusqlite::Connection;
    use vs_domain::ports::{SpeechRecord, VoicePatch, VoiceProfileRecord};

    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("legacy_studio.db");
    let paths = StudioPaths::from_root(PathBuf::from(r"C:\Users\josel\Documents\voicestudios"));

    // 1. Seed a legacy `speeches` table WITHOUT accent / quality_mode / guidance_scale
    {
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            r#"
            CREATE TABLE speeches (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                raw_tagged_text TEXT NOT NULL,
                voice_id TEXT NOT NULL,
                niche TEXT NOT NULL,
                stability REAL NOT NULL,
                similarity REAL NOT NULL,
                speed REAL NOT NULL,
                seed INTEGER,
                master_enabled INTEGER NOT NULL DEFAULT 1,
                audio_path TEXT NOT NULL,
                captions_path TEXT NOT NULL,
                duration_seconds REAL NOT NULL,
                wpm REAL NOT NULL,
                lufs REAL NOT NULL,
                phrases_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL
            );
            INSERT INTO speeches VALUES (
                'legacy_1', 'Viejo Relato', 'Hola', 'terror', 'terror',
                0.5, 0.75, 1.0, 42, 1, 'speeches/legacy_1/narration.wav',
                'speeches/legacy_1/captions.json', 4.0, 140.0, -14.4, '[]', '2026-01-01T00:00:00Z'
            );
            "#,
        )
        .unwrap();
    }

    // 2. Open repo -> additive migration adds columns cleanly without losing legacy rows!
    let repo = SqliteProjectRepository::open(
        db_path,
        paths.refs_dir.clone(),
        paths.legacy_omnivoice_db_path.clone(),
        paths.legacy_voices_dir.clone(),
    )
    .expect("open and migrate legacy studio.db");

    let legacy = repo.get_speech("legacy_1").unwrap().expect("legacy row preserved");
    assert_eq!(legacy.accent, "auto");
    assert_eq!(legacy.quality_mode, "balanced");
    assert_eq!(legacy.engine, "voxcpm2");
    assert!((legacy.guidance_scale - 2.1).abs() < 0.05);

    // Save new speech with qwen3_tts + es-MX + studio + CFG 2.45
    let modern = repo
        .save_speech(&SpeechRecord {
            id: "modern_1".into(),
            title: "Comercial MX".into(),
            raw_tagged_text: "Bienvenidos a México.".into(),
            voice_id: "locutor_mx_jorge".into(),
            engine: "qwen3_tts".into(),
            niche: "curiosidad".into(),
            accent: "es-MX".into(),
            quality_mode: "studio".into(),
            guidance_scale: 2.45,
            stability: 0.68,
            similarity: 0.68,
            speed: 1.0,
            seed: Some(77),
            master_enabled: true,
            audio_path: "speeches/modern_1/narration.wav".into(),
            captions_path: "speeches/modern_1/captions.json".into(),
            duration_seconds: 3.5,
            wpm: 152.0,
            lufs: -14.2,
            phrases_json: "[]".into(),
            created_at: "2026-02-01T00:00:00Z".into(),
        })
        .expect("save modern speech");
    assert_eq!(modern.engine, "qwen3_tts");
    assert_eq!(modern.accent, "es-MX");
    assert_eq!(modern.quality_mode, "studio");
    assert!((modern.guidance_scale - 2.45).abs() < 0.01);

    // 3. Voice CRUD: upsert -> update_voice -> delete_voice
    repo.upsert_voice(&VoiceProfileRecord {
        id: "locutor_mx".into(),
        name: "Locutor MX".into(),
        source: "ai_designed".into(),
        ref_audio_path: tmp.path().join("locutor_mx.wav").to_string_lossy().into_owned(),
        ref_text: Some("Hola México".into()),
        description: Some("Mexican male commercial voice".into()),
        instruct: Some("warm Mexican Spanish".into()),
        language: "es-MX".into(),
        seed: Some(123),
        created_at: String::new(),
        styles: Default::default(),
        reactions: Default::default(),
        lora_adapter_path: None,
    })
    .unwrap();

    let updated = repo
        .update_voice(
            "locutor_mx",
            &VoicePatch {
                name: Some("Locutor Comercial CDMX".into()),
                language: Some("es-MX".into()),
                instruct: Some(Some("deep confident Mexico City announcer".into())),
                ..Default::default()
            },
        )
        .unwrap()
        .expect("updated voice");
    assert_eq!(updated.name, "Locutor Comercial CDMX");
    assert_eq!(
        updated.instruct.as_deref(),
        Some("deep confident Mexico City announcer")
    );

    assert!(repo
        .update_voice("does_not_exist", &VoicePatch::default())
        .unwrap()
        .is_none());

    let deleted = repo.delete_voice("locutor_mx").unwrap().expect("deleted voice");
    assert_eq!(deleted.id, "locutor_mx");
    assert!(repo.get_voice("locutor_mx").unwrap().is_none());
    assert!(repo.delete_voice("locutor_mx").unwrap().is_none());
}

#[test]
fn qwen3_sidecar_binary_framed_batch_mock_prompt_cache_and_shutdown() {
    use vs_adapters::qwen3_sidecar::Qwen3Sidecar;

    let tmp = TempDir::new().unwrap();
    let mock_script = tmp.path().join("mock_qwen3_worker.py");
    let py_code = r#"import base64, json, math, os, struct, sys

_frame_fd = os.dup(1)
os.dup2(2, 1)
stdout = os.fdopen(_frame_fd, "wb")
stdin = sys.stdin.buffer

def send(obj):
    body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    stdout.write(struct.pack("!I", len(body)))
    stdout.write(body)
    stdout.flush()

def recv():
    hdr = stdin.read(4)
    if len(hdr) < 4:
        return None
    (n,) = struct.unpack("!I", hdr)
    data = bytearray()
    while len(data) < n:
        chunk = stdin.read(n - len(data))
        if not chunk:
            return None
        data.extend(chunk)
    return json.loads(bytes(data).decode("utf-8"))

print("sox warning redirected to stderr", flush=True)
send({"op": "ready", "engine": "qwen3_tts", "sample_rate": 24000, "supports_batch": True})

seen_keys = set()
while True:
    msg = recv()
    if msg is None:
        break
    op = msg.get("op")
    if op == "ping":
        assert os.environ.get("PYTORCH_CUDA_ALLOC_CONF") == "expandable_segments:True", (
            f"missing PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, got {os.environ.get('PYTORCH_CUDA_ALLOC_CONF')!r}"
        )
        assert os.environ.get("QWEN3_PROMPT_CACHE_DIR"), "missing QWEN3_PROMPT_CACHE_DIR env var"
        send({"op": "pong", "vram_mb": 4120.0})
    elif op == "synthesize_batch":
        texts = msg.get("texts") or []
        assert len(texts) == 3, f"expected 3 texts, got {len(texts)}"
        assert msg.get("language") == "Spanish", f"expected Spanish, got {msg.get('language')}"
        ref_path = msg.get("ref_audio")
        assert ref_path and os.path.isfile(ref_path)
        st = os.stat(ref_path)
        key = (ref_path, st.st_mtime_ns, st.st_size, msg.get("ref_text") or "")
        hit = key in seen_keys
        seen_keys.add(key)

        send({"op": "progress", "stage": "generating", "percent": 50})
        sr = 24000
        items = []
        for idx, _t in enumerate(texts):
            lead_n = int(0.30 * sr)
            voiced_n = int((0.35 + idx * 0.05) * sr)
            tail_n = int(1.0 * sr)
            samples = [0.00001] * lead_n
            samples.extend(0.45 * math.sin(2.0 * math.pi * (330.0 + idx * 60.0) * i / sr) for i in range(voiced_n))
            samples.extend([0.00001] * tail_n)
            pcm = struct.pack(f"<{len(samples)}f", *samples)
            items.append({
                "audio_pcm_b64": base64.b64encode(pcm).decode("ascii"),
                "n_samples": len(samples),
            })
        send({
            "op": "audio_batch",
            "sample_rate": sr,
            "audio_format": "f32le",
            "prompt_cache_hit": hit,
            "items": items,
        })
    elif op == "shutdown":
        break
"#;
    fs::write(&mock_script, py_code).unwrap();

    let ref_wav = tmp.path().join("mx_jorge_ref.wav");
    write_wav_s16le(&ref_wav, &vec![0.25f32; 24_000], 24_000).unwrap();

    let paths = StudioPaths::from_root(PathBuf::from(r"C:\Users\josel\Documents\voicestudios"));
    let python = if paths.qwen3_python.is_file() {
        paths.qwen3_python.clone()
    } else {
        paths.runtime_python.clone()
    };

    let prompt_cache_dir = tmp.path().join("prompt_cache");
    let sidecar = Qwen3Sidecar::new(python, mock_script, tmp.path().to_path_buf(), None)
        .with_prompt_cache_dir(prompt_cache_dir.clone());
    assert!(sidecar.is_available());
    assert_eq!(sidecar.engine_id(), EngineId::Qwen3Tts);
    assert!(sidecar.supports_batch());

    let vram_mb = sidecar.ping().expect("ping mock qwen3");
    assert!((vram_mb - 4120.0).abs() < 0.1);
    assert!(sidecar.is_running());

    let make_batch = || -> Vec<SynthRequest> {
        ["Frase uno.", "Frase dos.", "Frase tres."]
            .into_iter()
            .map(|t| SynthRequest {
                text: t.to_string(),
                ref_audio: Some(ref_wav.clone()),
                ref_text: Some("Transcripción mexicana.".into()),
                language: "es-MX".into(),
                temperature: Some(0.72),
                top_p: Some(0.9),
                seed: Some(42),
                ..Default::default()
            })
            .collect()
    };

    // Batch 1: populates prepared ref cache + worker voice_clone_prompt cache (hit = false)
    let outs1 = sidecar.synthesize_batch(&make_batch()).expect("batch 1");
    assert_eq!(outs1.len(), 3);
    assert_eq!(outs1[0].sample_rate, 24_000);
    // 0.03s lead pad + 0.35s voiced + 0.07s tail pad = ~0.45s (trimmed from 1.65s!)
    assert!(
        outs1[0].duration_sec >= 0.39 && outs1[0].duration_sec <= 0.52,
        "expected ~0.45s RMS-trimmed audio, got {}s",
        outs1[0].duration_sec
    );
    assert_eq!(sidecar.last_prompt_cache_hit(), Some(false));
    assert_eq!(sidecar.prompt_cache_hits(), 0);

    // Batch 2: reuses exact same ref WAV -> prompt_cache_hit == true!
    let outs2 = sidecar.synthesize_batch(&make_batch()).expect("batch 2");
    assert_eq!(outs2.len(), 3);
    assert_eq!(sidecar.last_prompt_cache_hit(), Some(true));
    assert_eq!(sidecar.prompt_cache_hits(), 1);

    sidecar.shutdown().expect("clean shutdown");
    assert!(!sidecar.is_running());
}

#[test]
fn vram_governor_mutual_exclusion_evicts_qwen3_and_voxcpm2_automatically() {
    let qwen3_evictions = Arc::new(AtomicUsize::new(0));
    let voxcpm2_evictions = Arc::new(AtomicUsize::new(0));

    let q_clone = Arc::clone(&qwen3_evictions);
    let v_clone = Arc::clone(&voxcpm2_evictions);

    let gov = NvidiaVramGovernor::with_probe(Arc::new(|| Ok((8188, 700, 7488))));
    gov.register_evictor(Arc::new(move || {
        q_clone.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }));
    gov.register_evictor(Arc::new(move || {
        v_clone.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }));

    // 1. Acquire Qwen3Sidecar -> 0 evictions
    let st1 = gov.acquire(VramLeaseOwner::Qwen3Sidecar).unwrap();
    assert_eq!(st1.active_owner, Some(VramLeaseOwner::Qwen3Sidecar));
    assert_eq!(qwen3_evictions.load(Ordering::SeqCst), 0);

    // 2. Re-acquire Qwen3Sidecar -> stays warm, still 0 evictions
    gov.acquire(VramLeaseOwner::Qwen3Sidecar).unwrap();
    assert_eq!(qwen3_evictions.load(Ordering::SeqCst), 0);

    // 3. Switch to VoxCpm2Sidecar -> MUST auto-evict Qwen3Sidecar!
    let st2 = gov.acquire(VramLeaseOwner::VoxCpm2Sidecar).unwrap();
    assert_eq!(st2.active_owner, Some(VramLeaseOwner::VoxCpm2Sidecar));
    assert_eq!(qwen3_evictions.load(Ordering::SeqCst), 1);

    // 4. Switch back to Qwen3Sidecar -> MUST auto-evict VoxCpm2Sidecar!
    let st3 = gov.acquire(VramLeaseOwner::Qwen3Sidecar).unwrap();
    assert_eq!(st3.active_owner, Some(VramLeaseOwner::Qwen3Sidecar));
    assert_eq!(voxcpm2_evictions.load(Ordering::SeqCst), 2);
}

#[test]
fn ffmpeg_master_applies_per_phrase_tempo_factor_and_intimate_eq() {
    let tmp = TempDir::new().unwrap();
    let sr = 24_000u32;
    let tone: Vec<f32> = (0..(sr as usize))
        .map(|i| 0.30 * (2.0 * std::f32::consts::PI * 320.0 * i as f32 / sr as f32).sin())
        .collect();

    let slow_wav = tmp.path().join("slow.wav");
    let fast_wav = tmp.path().join("fast.wav");
    let whisper_wav = tmp.path().join("whisper.wav");
    write_wav_s16le(&slow_wav, &tone, sr).unwrap();
    write_wav_s16le(&fast_wav, &tone, sr).unwrap();
    write_wav_s16le(&whisper_wav, &tone, sr).unwrap();

    let master = FfmpegMaster::new();
    let aligner = WhisperAligner::proportional();
    let report = master
        .master(
            &MasterRequest {
                title: "Per-Phrase Dynamics".into(),
                language: "es-MX".into(),
                segments: vec![
                    MasterSegmentInput {
                        id: 1,
                        wav_path: slow_wav,
                        text: "Hablando con calma lenta.".into(),
                        pause_after_ms: 150,
                        emotion: Emotion::Calm,
                        pace: Pace::Slow,
                        whisper: false,
                        emphasis_words: vec![],
                        speaker: None,
                        voice_id: Some("locutor_mx_jorge".into()),
                        gain_db: 0.0,
                        fade_ms: 12,
                        tempo_factor: 0.91,
                        intimate_eq: false,
                        pre_reaction_wav: None,
                        has_explicit_pause: false,
                        dialogue_eq: false,
                    },
                    MasterSegmentInput {
                        id: 2,
                        wav_path: fast_wav,
                        text: "Hablando rápido ahora.".into(),
                        pause_after_ms: 150,
                        emotion: Emotion::Excited,
                        pace: Pace::Fast,
                        whisper: false,
                        emphasis_words: vec![],
                        speaker: None,
                        voice_id: Some("locutor_mx_jorge".into()),
                        gain_db: 0.5,
                        fade_ms: 12,
                        tempo_factor: 1.08,
                        intimate_eq: false,
                        pre_reaction_wav: None,
                        has_explicit_pause: false,
                        dialogue_eq: false,
                    },
                    MasterSegmentInput {
                        id: 3,
                        wav_path: whisper_wav,
                        text: "Susurrando muy cerca del micrófono.".into(),
                        pause_after_ms: 0,
                        emotion: Emotion::Mysterious,
                        pace: Pace::Slow,
                        whisper: true,
                        emphasis_words: vec![],
                        speaker: None,
                        voice_id: Some("locutor_mx_jorge".into()),
                        gain_db: -3.0,
                        fade_ms: 12,
                        tempo_factor: 0.95,
                        intimate_eq: true,
                        pre_reaction_wav: None,
                        has_explicit_pause: false,
                        dialogue_eq: false,
                    },
                ],
                out_dir: tmp.path().join("dyn_out"),
                target_wpm: [135.0, 155.0],
                target_lufs: -14.4,
                target_true_peak_db: -1.0,
                fit_wpm: false,
                tempo_override: None,
                master_enabled: true,
            },
            &aligner,
        )
        .expect("per-phrase tempo and intimate EQ master");

    let s_slow = &report.captions.segments[0];
    let s_fast = &report.captions.segments[1];
    let s_whisp = &report.captions.segments[2];
    // 1.0s at 0.91x -> ~1.10s; 1.0s at 1.08x -> ~0.926s; slow MUST be clearly longer than fast!
    assert!(
        s_slow.duration > 1.04 && s_fast.duration < 0.97 && s_slow.duration > s_fast.duration + 0.12,
        "expected slow ({:.3}s) > fast ({:.3}s) via per-phrase tempo_factor",
        s_slow.duration,
        s_fast.duration
    );
    assert!(s_whisp.duration > 1.01, "whisper 0.95x should lengthen slightly, got {:.3}s", s_whisp.duration);
    assert!(report.loudness.pass);
}

#[test]
fn studio_paths_discovers_qwen3_and_sqlite_bootstraps_latam_starter_voices() {
    let paths = StudioPaths::from_root(PathBuf::from(r"C:\Users\josel\Documents\voicestudios"));
    assert!(paths.qwen3_python.is_file(), "qwen3 venv python must exist");
    assert!(
        paths.qwen3_snapshot_dir.is_some(),
        "Qwen3-TTS 1.7B local HF snapshot must be auto-discovered"
    );
    assert!(paths.voices_starter_dir.is_dir(), "data/voices_starter must exist");

    let tmp = TempDir::new().unwrap();
    let repo = SqliteProjectRepository::open(
        tmp.path().join("studio.db"),
        paths.refs_dir.clone(),
        paths.legacy_omnivoice_db_path.clone(),
        paths.legacy_voices_dir.clone(),
    )
    .unwrap();
    let inserted = repo.bootstrap_voices().unwrap();
    assert!(inserted >= 9, "expected 5 LatAm starters + 3 refs + demo0001, got {inserted}");

    let voices = repo.list_voices().unwrap();
    assert_eq!(
        voices[0].id, "narrador_david_mx",
        "Multi-style pack narrador_david_mx must sort first as flagship default!"
    );
    assert_eq!(
        voices[1].id, "narrador_curiosidades_mx",
        "Multi-style pack narrador_curiosidades_mx must sort second right after David!"
    );
    let first_non_pack = voices
        .iter()
        .find(|v| v.source != "voice_pack")
        .expect("starter voice after packs");
    assert_eq!(
        first_non_pack.id, "locutor_mx_jorge",
        "Mexican narrator Jorge must sort right after multi-style packs!"
    );
    for (id, expected_lang) in [
        ("locutor_mx_jorge", "es-MX"),
        ("locutora_mx_dalia", "es-MX"),
        ("locutor_latam_alonso", "es-419"),
        ("locutor_co_gonzalo", "es-CO"),
        ("locutor_ar_tomas", "es-AR"),
    ] {
        let v = repo.get_voice(id).unwrap().unwrap_or_else(|| panic!("missing starter {id}"));
        assert_eq!(v.language, expected_lang);
        assert!(v.ref_text.as_deref().is_some_and(|t| !t.trim().is_empty()));
    }
    let terror = repo.get_voice("terror").unwrap().unwrap();
    assert!(terror.name.contains("España"), "legacy Spanish ref should clearly note (España): {}", terror.name);
}

#[test]
fn qwen3_sidecar_heterogeneous_multi_style_batch_and_prompt_cache_hits() {
    use vs_adapters::qwen3_sidecar::Qwen3Sidecar;

    let tmp = TempDir::new().unwrap();
    let mock_script = tmp.path().join("mock_qwen3_hetero_worker.py");
    let py_code = r#"import base64, json, math, os, struct, sys

_frame_fd = os.dup(1)
os.dup2(2, 1)
stdout = os.fdopen(_frame_fd, "wb")
stdin = sys.stdin.buffer

def send(obj):
    body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    stdout.write(struct.pack("!I", len(body)))
    stdout.write(body)
    stdout.flush()

def recv():
    hdr = stdin.read(4)
    if len(hdr) < 4:
        return None
    (n,) = struct.unpack("!I", hdr)
    data = bytearray()
    while len(data) < n:
        chunk = stdin.read(n - len(data))
        if not chunk:
            return None
        data.extend(chunk)
    return json.loads(bytes(data).decode("utf-8"))

send({"op": "ready", "engine": "qwen3_tts", "sample_rate": 24000, "supports_batch": True})

seen_keys = set()
batch_calls = 0
while True:
    msg = recv()
    if msg is None:
        break
    op = msg.get("op")
    if op == "synthesize_batch":
        batch_calls += 1
        req_items = msg.get("items")
        assert isinstance(req_items, list) and len(req_items) == 3, f"expected heterogeneous 3-item list, got {msg}"
        ref_paths = [it.get("ref_audio") for it in req_items]
        assert len(set(ref_paths)) == 3, f"expected 3 distinct style ref_audio paths in ONE batch, got {ref_paths}"
        hits = 0
        for it in req_items:
            rp = it["ref_audio"]
            assert os.path.isfile(rp), f"missing prepared ref_audio: {rp}"
            rt = it.get("ref_text") or ""
            assert rt, f"expected non-empty ref_text for ICL style item: {it}"
            st = os.stat(rp)
            k = (rp, st.st_mtime_ns, st.st_size, rt)
            if k in seen_keys:
                hits += 1
            else:
                seen_keys.add(k)

        sr = 24000
        out_items = []
        for idx, _it in enumerate(req_items):
            n = int((0.30 + idx * 0.05) * sr)
            samples = [0.4 * math.sin(2.0 * math.pi * (300.0 + idx * 90.0) * i / sr) for i in range(n)]
            pcm = struct.pack(f"<{len(samples)}f", *samples)
            out_items.append({"audio_pcm_b64": base64.b64encode(pcm).decode("ascii"), "n_samples": len(samples)})
        send({
            "op": "audio_batch",
            "sample_rate": sr,
            "audio_format": "f32le",
            "prompt_cache_hit": hits > 0,
            "prompt_cache_hits": hits,
            "items": out_items,
        })
    elif op == "shutdown":
        break
"#;
    fs::write(&mock_script, py_code).unwrap();

    let ref_default = tmp.path().join("style_default.wav");
    let ref_dramatic = tmp.path().join("style_dramatic.wav");
    let ref_whisper = tmp.path().join("style_whisper.wav");
    write_wav_s16le(&ref_default, &vec![0.25f32; 24_000], 24_000).unwrap();
    write_wav_s16le(&ref_dramatic, &vec![0.35f32; 24_000], 24_000).unwrap();
    write_wav_s16le(&ref_whisper, &vec![0.15f32; 24_000], 24_000).unwrap();

    let paths = StudioPaths::from_root(PathBuf::from(r"C:\Users\josel\Documents\voicestudios"));
    let python = if paths.qwen3_python.is_file() {
        paths.qwen3_python.clone()
    } else {
        paths.runtime_python.clone()
    };

    let sidecar = Qwen3Sidecar::new(python, mock_script, tmp.path().to_path_buf(), None);

    let batch_reqs = vec![
        SynthRequest {
            text: "Apertura tranquila.".into(),
            ref_audio: Some(ref_default),
            ref_text: Some("Ref default.".into()),
            language: "es-MX".into(),
            temperature: Some(0.75),
            top_p: Some(0.92),
            seed: Some(42),
            ..Default::default()
        },
        SynthRequest {
            text: "Remate dramatico.".into(),
            ref_audio: Some(ref_dramatic),
            ref_text: Some("Ref dramatic.".into()),
            language: "es-MX".into(),
            temperature: Some(0.75),
            top_p: Some(0.92),
            seed: Some(42),
            ..Default::default()
        },
        SynthRequest {
            text: "Susurro secreto.".into(),
            ref_audio: Some(ref_whisper),
            ref_text: Some("Ref whisper.".into()),
            language: "es-MX".into(),
            temperature: Some(0.75),
            top_p: Some(0.92),
            seed: Some(42),
            ..Default::default()
        },
    ];

    // Batch 1 (cold): 3 distinct styles -> 0 prompt cache hits
    let out1 = sidecar.synthesize_batch(&batch_reqs).expect("hetero batch 1");
    assert_eq!(out1.len(), 3);
    assert_eq!(sidecar.prepared_ref_cache_len(), 3);
    assert_eq!(sidecar.prompt_cache_hits(), 0);

    // Batch 2 (warm): exact same 3 distinct styles -> 3 prompt cache hits!
    let out2 = sidecar.synthesize_batch(&batch_reqs).expect("hetero batch 2");
    assert_eq!(out2.len(), 3);
    assert_eq!(sidecar.prompt_cache_hits(), 3);

    sidecar.shutdown().unwrap();
}

#[test]
fn ffmpeg_master_stitches_pre_reaction_wav_with_room_tone_bridge_and_cleans_tmp() {
    let tmp = TempDir::new().unwrap();
    let sr = 48_000u32;

    let make_tone = |secs: f32, freq: f32, amp: f32| -> Vec<f32> {
        let n = (sr as f32 * secs) as usize;
        (0..n)
            .map(|i| amp * (2.0 * std::f32::consts::PI * freq * i as f32 / sr as f32).sin())
            .collect()
    };

    let seg1_wav = tmp.path().join("seg1.wav");
    let seg2_wav = tmp.path().join("seg2.wav");
    let react_sigh_wav = tmp.path().join("react_sigh.wav");
    write_wav_s16le(&seg1_wav, &make_tone(1.0, 300.0, 0.30), sr).unwrap();
    write_wav_s16le(&seg2_wav, &make_tone(1.0, 420.0, 0.30), sr).unwrap();
    // Already near -14 dBFS peak (amp=0.20 => -14.0 dBFS)
    write_wav_s16le(&react_sigh_wav, &make_tone(0.5, 220.0, 0.20), sr).unwrap();

    let master = FfmpegMaster::new();
    let aligner = WhisperAligner::proportional();
    let out_dir = tmp.path().join("stitch_out");

    let report = master
        .master(
            &MasterRequest {
                title: "Reaction Room Tone Bridge".into(),
                language: "es-MX".into(),
                segments: vec![
                    MasterSegmentInput {
                        id: 1,
                        wav_path: seg1_wav,
                        text: "Primera frase normal.".into(),
                        pause_after_ms: 200,
                        emotion: Emotion::Calm,
                        pace: Pace::Normal,
                        whisper: false,
                        emphasis_words: vec![],
                        speaker: None,
                        voice_id: Some("narrador_david_mx".into()),
                        gain_db: 0.0,
                        fade_ms: 12,
                        tempo_factor: 1.0,
                        intimate_eq: false,
                        pre_reaction_wav: None,
                        has_explicit_pause: false,
                        dialogue_eq: false,
                    },
                    MasterSegmentInput {
                        id: 2,
                        wav_path: seg2_wav,
                        text: "Hasta que reclama lo suyo.".into(),
                        pause_after_ms: 0,
                        emotion: Emotion::Melancholic,
                        pace: Pace::Slow,
                        whisper: false,
                        emphasis_words: vec![],
                        speaker: None,
                        voice_id: Some("narrador_david_mx".into()),
                        gain_db: -0.5,
                        fade_ms: 12,
                        tempo_factor: 1.0,
                        intimate_eq: false,
                        pre_reaction_wav: Some(react_sigh_wav),
                        has_explicit_pause: false,
                        dialogue_eq: false,
                    },
                ],
                out_dir: out_dir.clone(),
                target_wpm: [135.0, 155.0],
                target_lufs: -14.4,
                target_true_peak_db: -1.0,
                fit_wpm: false,
                tempo_override: None,
                master_enabled: true,
            },
            &aligner,
        )
        .expect("master with pre_reaction_wav room-tone bridge");

    // Expected total duration: 1.0s (seg1) + 0.2s (pause) + 0.5s (sigh) + 0.11s (sigh room-tone bridge) + 1.0s (seg2) = 2.81s
    assert!(
        report.duration_seconds >= 2.75 && report.duration_seconds <= 2.87,
        "expected ~2.81s total with 110ms sigh room-tone bridge, got {:.4}s",
        report.duration_seconds
    );

    let c1 = &report.captions.segments[0];
    let c2 = &report.captions.segments[1];
    // c2 MUST start at ~1.81s (1.0 + 0.2 + 0.5 + 0.11)!
    assert!(
        c2.start >= 1.76 && c2.start <= 1.86,
        "caption segment 2 start must align to reaction_end + 110ms bridge (~1.81s), got {:.4}s (c1.end={:.4}s)",
        c2.start,
        c1.end
    );
    assert!(
        c2.words[0].start >= 1.76,
        "first word timestamp must align with post-reaction speech start, got {:.4}s",
        c2.words[0].start
    );

    // P1.2: tmp/ and narration_raw.wav must be cleaned up automatically after mastering!
    assert!(!out_dir.join("tmp").exists(), "tmp/ should be deleted after mastering");
    assert!(
        !out_dir.join("narration_raw.wav").exists(),
        "narration_raw.wav should be deleted after mastering"
    );
    assert!(report.narration_path.is_file());
    assert!(report.captions_path.is_file());
    assert!(report.report_path.is_file());
}

#[test]
fn sqlite_repo_voice_styles_reactions_crud_and_narrador_david_mx_bootstrap() {
    use vs_domain::ports::VoiceStyleClip;

    let tmp = TempDir::new().unwrap();
    let paths = StudioPaths::from_root(PathBuf::from(r"C:\Users\josel\Documents\voicestudios"));
    assert!(paths.voices_packs_dir.is_dir());

    let repo = SqliteProjectRepository::open(
        tmp.path().join("studio.db"),
        paths.refs_dir.clone(),
        paths.legacy_omnivoice_db_path.clone(),
        paths.legacy_voices_dir.clone(),
    )
    .unwrap();

    let first_inserted = repo.bootstrap_voices().unwrap();
    assert!(first_inserted >= 10);
    // Idempotent second bootstrap
    assert_eq!(repo.bootstrap_voices().unwrap(), 0);

    let david = repo
        .get_voice("narrador_david_mx")
        .unwrap()
        .expect("narrador_david_mx must be bootstrapped");
    assert_eq!(david.name, "David — Narrador Misterio (Multi-Estilo)");
    assert_eq!(david.language, "es-MX");
    assert_eq!(david.styles.len(), 4);
    for k in ["default", "whisper", "dramatic", "amused"] {
        let clip = david.styles.get(k).unwrap_or_else(|| panic!("missing style {k}"));
        assert!(PathBuf::from(&clip.wav_path).is_file());
        assert!(!clip.ref_text.trim().is_empty());
    }
    assert_eq!(david.reactions.len(), 3);
    for k in ["sigh", "breath", "chuckle"] {
        let rp = david.reactions.get(k).unwrap_or_else(|| panic!("missing reaction {k}"));
        assert!(PathBuf::from(rp).is_file());
    }

    // list_voices must also hydrate styles & reactions on returned records
    let all = repo.list_voices().unwrap();
    assert_eq!(all[0].id, "narrador_david_mx");
    assert_eq!(all[0].styles.len(), 4);
    assert_eq!(all[0].reactions.len(), 3);

    // CRUD on voice_styles & voice_reactions
    let custom_clip = VoiceStyleClip {
        wav_path: tmp.path().join("custom_whisper.wav").to_string_lossy().into_owned(),
        ref_text: "Susurro nuevo de prueba.".into(),
    };
    repo.upsert_voice_style("locutor_mx_jorge", "whisper", &custom_clip)
        .unwrap();
    repo.upsert_voice_reaction(
        "locutor_mx_jorge",
        "sigh",
        &tmp.path().join("custom_sigh.wav").to_string_lossy(),
    )
    .unwrap();

    let jorge = repo.get_voice("locutor_mx_jorge").unwrap().unwrap();
    assert_eq!(jorge.styles.get("whisper"), Some(&custom_clip));
    assert!(jorge.reactions.contains_key("sigh"));

    repo.delete_voice_style("locutor_mx_jorge", "whisper").unwrap();
    repo.delete_voice_reaction("locutor_mx_jorge", "sigh").unwrap();
    let jorge_after = repo.get_voice("locutor_mx_jorge").unwrap().unwrap();
    assert!(!jorge_after.styles.contains_key("whisper"));
    assert!(!jorge_after.reactions.contains_key("sigh"));
}

#[test]
fn whisper_aligner_transcribe_reference_wav_and_graceful_fallback() {
    use vs_adapters::whisper_aligner::transcribe_reference_wav;

    let tmp = TempDir::new().unwrap();
    // 1. Missing python/model -> graceful Ok("") fallback without error
    let fallback = transcribe_reference_wav(
        &tmp.path().join("no_python.exe"),
        &tmp.path().join("no_model"),
        &tmp.path().join("no.wav"),
        "es-MX",
    )
    .expect("graceful fallback should not fail");
    assert!(fallback.is_empty());

    // 2. Real faster-whisper CPU int8 transcription on verified David whisper clip (0 VRAM)
    let paths = StudioPaths::from_root(PathBuf::from(r"C:\Users\josel\Documents\voicestudios"));
    if let Some(model_dir) = paths.preferred_faster_whisper_for_icl() {
        let wav = paths
            .voices_packs_dir
            .join("narrador_david_mx")
            .join("style_whisper.wav");
        let transcript =
            transcribe_reference_wav(&paths.runtime_python, &model_dir, &wav, "es-MX")
                .expect("transcribe real whisper clip");
        let lower = transcript.to_lowercase();
        assert!(
            lower.contains("noche") && lower.contains("ceniza"),
            "expected accurate Spanish transcript of whisper clip, got: {transcript:?}"
        );
    }
}

#[test]
fn vram_governor_detects_competing_gpu_apps_and_ignores_voicestudio_workers() {
    use vs_adapters::vram_governor::parse_competing_gpu_apps;

    let sample_csv = concat!(
        "19464, C:\\Program Files\\BraveSoftware\\Brave-Browser\\Application\\brave.exe\n",
        "20832, C:\\Program Files\\BraveSoftware\\Brave-Browser\\Application\\brave.exe\n",
        "1544, [Insufficient Permissions]\n",
        "19108, C:\\Users\\josel\\Documents\\voicestudios\\runtime\\.python\\cpython-3.11.16-windows-x86_64-none\\python.exe\n",
        "21400, C:\\Users\\josel\\Documents\\voicestudios\\data\\engines\\qwen3_tts\\.venv\\Scripts\\python.exe\n",
        "19740, C:\\Users\\josel\\AppData\\Local\\Programs\\LM Studio\\LM Studio.exe\n",
        "5068, C:\\Users\\josel\\Documents\\video-ai\\rust-studio\\runtime\\sdcpp\\sd-cli.exe\n",
        "5099, C:\\Users\\josel\\Documents\\video-ai\\rust-studio\\runtime\\sdcpp\\sd-cli.exe\n",
        "8812, C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe\n",
        "9001, C:\\Users\\josel\\Documents\\other_ai\\python.exe\n",
        "440, C:\\Windows\\System32\\dwm.exe\n"
    );

    let apps = parse_competing_gpu_apps(sample_csv);
    assert_eq!(
        apps,
        vec!["LM Studio.exe", "sd-cli.exe", "blender.exe", "python.exe"],
        "must detect foreign GPU hogs, dedupe, and ignore browsers/compositor/VoiceStudio's own workers"
    );

    // Governor warning names exact competing apps when active_owner is None
    let gov = NvidiaVramGovernor::with_probes(
        Arc::new(|| Ok((8188, 6100, 1857))),
        Arc::new(|| vec!["sd-cli.exe".to_string(), "LM Studio.exe".to_string()]),
    );
    let st = gov.status().unwrap();
    assert_eq!(st.competing_apps, vec!["sd-cli.exe", "LM Studio.exe"]);
    let warn = st.warning.as_deref().expect("warning expected when competing apps occupy GPU");
    assert!(
        warn.contains("sd-cli.exe") && warn.contains("LM Studio.exe") && warn.contains("swap VRAM"),
        "warning must name competing apps and explain swap VRAM slowdown, got: {warn}"
    );
}

#[test]
fn ffmpeg_master_normalizes_reaction_levels_and_parses_pass2_loudnorm_output() {
    use vs_domain::audio_prep::read_wav_mono_f32;

    let tmp = TempDir::new().unwrap();
    let sr = 48_000u32;

    // 1. Very quiet breath (-43.1 dBFS peak = 0.0070 amp!) -> normalized near -16 dBFS peak
    let quiet_breath: Vec<f32> = (0..(sr as usize / 2))
        .map(|i| 0.0070 * (2.0 * std::f32::consts::PI * 380.0 * i as f32 / sr as f32).sin())
        .collect();
    let breath_in = tmp.path().join("raw_breath.wav");
    let breath_out = tmp.path().join("react_breath.wav");
    write_wav_s16le(&breath_in, &quiet_breath, sr).unwrap();
    FfmpegMaster::normalize_reaction_to_target(&breath_in, &breath_out, "breath")
        .expect("normalize quiet breath");
    let dec_b = read_wav_mono_f32(&breath_out).unwrap();
    let peak_b_db = 20.0 * dec_b.samples.iter().map(|s| s.abs()).fold(0.0f32, f32::max).max(1e-9).log10();
    assert!(
        (-19.5..=-14.5).contains(&peak_b_db),
        "normalized breath peak should be near -16 dBFS, got {peak_b_db:.2} dBFS"
    );

    // 2. Quiet sigh (-24 dBFS peak) -> normalized near -14 dBFS peak
    let quiet_sigh: Vec<f32> = (0..(sr as usize / 2))
        .map(|i| 0.063 * (2.0 * std::f32::consts::PI * 260.0 * i as f32 / sr as f32).sin())
        .collect();
    let sigh_in = tmp.path().join("raw_sigh.wav");
    let sigh_out = tmp.path().join("react_sigh.wav");
    write_wav_s16le(&sigh_in, &quiet_sigh, sr).unwrap();
    FfmpegMaster::normalize_reaction_to_target(&sigh_in, &sigh_out, "sigh")
        .expect("normalize sigh");
    let dec_s = read_wav_mono_f32(&sigh_out).unwrap();
    let peak_s_db = 20.0 * dec_s.samples.iter().map(|s| s.abs()).fold(0.0f32, f32::max).max(1e-9).log10();
    assert!(
        (-17.5..=-12.5).contains(&peak_s_db),
        "normalized sigh peak should be near -14 dBFS, got {peak_s_db:.2} dBFS"
    );

    // 3. Hot chuckle (-4 dBFS peak = 0.63 amp) -> attenuated/limited near -12 dBFS peak
    let hot_chuckle: Vec<f32> = (0..(sr as usize / 2))
        .map(|i| 0.63 * (2.0 * std::f32::consts::PI * 340.0 * i as f32 / sr as f32).sin())
        .collect();
    let chuckle_in = tmp.path().join("raw_chuckle.wav");
    let chuckle_out = tmp.path().join("react_chuckle.wav");
    write_wav_s16le(&chuckle_in, &hot_chuckle, sr).unwrap();
    FfmpegMaster::normalize_reaction_to_target(&chuckle_in, &chuckle_out, "chuckle")
        .expect("normalize chuckle");
    let dec_c = read_wav_mono_f32(&chuckle_out).unwrap();
    let peak_c_db = 20.0 * dec_c.samples.iter().map(|s| s.abs()).fold(0.0f32, f32::max).max(1e-9).log10();
    assert!(
        (-15.5..=-10.5).contains(&peak_c_db),
        "normalized chuckle peak should be near -12 dBFS, got {peak_c_db:.2} dBFS"
    );

    // 4. Pass 2 loudnorm output JSON parser avoids redundant Pass 3 ffmpeg decode!
    let sample_stderr = r#"[Parsed_loudnorm_1 @ 0x1234]
{
	"input_i" : "-18.42",
	"input_tp" : "-3.10",
	"input_lra" : "6.20",
	"input_thresh" : "-28.80",
	"output_i" : "-14.38",
	"output_tp" : "-1.12",
	"output_lra" : "5.90",
	"output_thresh" : "-24.75",
	"normalization_type" : "linear",
	"target_offset" : "0.02"
}"#;
    let parsed = FfmpegMaster::parse_loudnorm_pass2_output(sample_stderr)
        .expect("parse pass2 output_i/output_tp/output_lra");
    assert!((parsed.0 - (-14.38)).abs() < 0.01);
    assert!((parsed.1 - (-1.12)).abs() < 0.01);
    assert!((parsed.2 - 5.90).abs() < 0.01);
}

#[test]
fn studio_paths_runtime_python_prefers_qwen3_venv_and_falls_back_to_runtime_venv() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path().join("portable_root");
    let legacy_py = root
        .join("runtime")
        .join("project")
        .join(".venv")
        .join("Scripts")
        .join("python.exe");
    fs::create_dir_all(legacy_py.parent().unwrap()).unwrap();
    fs::write(&legacy_py, b"").unwrap();

    // Without qwen3_tts venv -> falls back to runtime\project\.venv\Scripts\python.exe
    let p_fallback = StudioPaths::from_root(root.clone());
    assert_eq!(p_fallback.runtime_python, legacy_py);

    // With qwen3_tts venv -> runtime_python prefers qwen3_python!
    let qwen_py = root
        .join("data")
        .join("engines")
        .join("qwen3_tts")
        .join(".venv")
        .join("Scripts")
        .join("python.exe");
    fs::create_dir_all(qwen_py.parent().unwrap()).unwrap();
    fs::write(&qwen_py, b"").unwrap();

    let p_qwen = StudioPaths::from_root(root);
    assert_eq!(p_qwen.runtime_python, qwen_py);
}

#[test]
fn ffmpeg_master_encodes_valid_mp3_from_wav() {
    let tmp = TempDir::new().unwrap();
    let wav_path = tmp.path().join("source.wav");
    let mp3_path = tmp.path().join("encoded.mp3");

    let sr = 48_000u32;
    let tone: Vec<f32> = (0..(sr as usize))
        .map(|i| 0.3 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin())
        .collect();
    write_wav_s16le(&wav_path, &tone, sr).unwrap();

    FfmpegMaster::encode_mp3(&wav_path, &mp3_path, 192).expect("encode_mp3 192kbps");
    assert!(mp3_path.is_file());
    let bytes = fs::read(&mp3_path).unwrap();
    assert!(bytes.len() > 2000, "expected non-trivial MP3, got {} bytes", bytes.len());
    let valid_hdr = bytes.starts_with(b"ID3")
        || (bytes.len() >= 2 && bytes[0] == 0xFF && (bytes[1] & 0xE0) == 0xE0);
    assert!(valid_hdr, "MP3 must start with ID3 tag or MPEG frame sync");
}

#[test]
fn qwen3_sidecar_forwards_anchor_ref_audio_in_synthesize_and_batch() {
    use vs_adapters::qwen3_sidecar::Qwen3Sidecar;

    let tmp = TempDir::new().unwrap();
    let mock_script = tmp.path().join("mock_qwen3_anchor_worker.py");
    let py_code = r#"import base64, json, math, os, struct, sys

_frame_fd = os.dup(1)
os.dup2(2, 1)
stdout = os.fdopen(_frame_fd, "wb")
stdin = sys.stdin.buffer

def send(obj):
    body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    stdout.write(struct.pack("!I", len(body)))
    stdout.write(body)
    stdout.flush()

def recv():
    hdr = stdin.read(4)
    if len(hdr) < 4:
        return None
    (n,) = struct.unpack("!I", hdr)
    data = bytearray()
    while len(data) < n:
        chunk = stdin.read(n - len(data))
        if not chunk:
            return None
        data.extend(chunk)
    return json.loads(bytes(data).decode("utf-8"))

send({"op": "ready", "engine": "qwen3_tts", "sample_rate": 24000, "supports_batch": True})

while True:
    msg = recv()
    if msg is None:
        break
    op = msg.get("op")
    if op == "synthesize":
        anchor = msg.get("anchor_ref_audio")
        assert anchor and os.path.isfile(anchor), f"expected prepared anchor_ref_audio in single synthesize, got {msg}"
        assert anchor != msg.get("ref_audio"), "anchor_ref_audio must differ from style ref_audio"
        sr = 24000
        samples = [0.3 * math.sin(2.0 * math.pi * 340.0 * i / sr) for i in range(int(0.30 * sr))]
        pcm = struct.pack(f"<{len(samples)}f", *samples)
        send({
            "op": "audio",
            "audio_pcm_b64": base64.b64encode(pcm).decode("ascii"),
            "audio_format": "f32le",
            "sample_rate": sr,
            "n_samples": len(samples),
            "prompt_cache_hit": False,
        })
    elif op == "synthesize_batch":
        req_items = msg.get("items") or []
        assert len(req_items) == 3, f"expected 3 items, got {req_items}"
        # Item 0: dramatic -> MUST have anchor_ref_audio
        assert req_items[0].get("anchor_ref_audio") and os.path.isfile(req_items[0]["anchor_ref_audio"])
        # Item 1: whisper -> MUST NOT have anchor_ref_audio
        assert not req_items[1].get("anchor_ref_audio"), f"whisper must omit anchor_ref_audio, got {req_items[1]}"
        # Item 2: amused -> MUST have same prepared anchor_ref_audio as Item 0
        assert req_items[2].get("anchor_ref_audio") == req_items[0].get("anchor_ref_audio")

        sr = 24000
        out_items = []
        for idx in range(len(req_items)):
            samples = [0.3 * math.sin(2.0 * math.pi * (300.0 + idx * 50.0) * i / sr) for i in range(int(0.30 * sr))]
            pcm = struct.pack(f"<{len(samples)}f", *samples)
            out_items.append({"audio_pcm_b64": base64.b64encode(pcm).decode("ascii"), "n_samples": len(samples)})
        send({
            "op": "audio_batch",
            "sample_rate": sr,
            "audio_format": "f32le",
            "prompt_cache_hit": False,
            "prompt_cache_hits": 0,
            "items": out_items,
        })
    elif op == "shutdown":
        break
"#;
    fs::write(&mock_script, py_code).unwrap();

    let ref_default = tmp.path().join("style_default.wav");
    let ref_dramatic = tmp.path().join("style_dramatic.wav");
    let ref_whisper = tmp.path().join("style_whisper.wav");
    let ref_amused = tmp.path().join("style_amused.wav");
    write_wav_s16le(&ref_default, &vec![0.25f32; 24_000], 24_000).unwrap();
    write_wav_s16le(&ref_dramatic, &vec![0.35f32; 24_000], 24_000).unwrap();
    write_wav_s16le(&ref_whisper, &vec![0.15f32; 24_000], 24_000).unwrap();
    write_wav_s16le(&ref_amused, &vec![0.30f32; 24_000], 24_000).unwrap();

    let paths = StudioPaths::from_root(PathBuf::from(r"C:\Users\josel\Documents\voicestudios"));
    let python = if paths.qwen3_python.is_file() {
        paths.qwen3_python.clone()
    } else {
        paths.runtime_python.clone()
    };

    let sidecar = Qwen3Sidecar::new(python, mock_script, tmp.path().to_path_buf(), None);

    let single = sidecar
        .synthesize(&SynthRequest {
            text: "Frase dramatica anclada.".into(),
            ref_audio: Some(ref_dramatic.clone()),
            ref_text: Some("Ref dramatic.".into()),
            anchor_ref_audio: Some(ref_default.clone()),
            language: "es-MX".into(),
            temperature: Some(0.75),
            top_p: Some(0.92),
            seed: Some(42),
            ..Default::default()
        })
        .expect("single synthesize with anchor_ref_audio");
    assert_eq!(single.sample_rate, 24_000);

    let batch = sidecar
        .synthesize_batch(&[
            SynthRequest {
                text: "Dramatico uno.".into(),
                ref_audio: Some(ref_dramatic),
                ref_text: Some("Ref dramatic.".into()),
                anchor_ref_audio: Some(ref_default.clone()),
                language: "es-MX".into(),
                temperature: Some(0.75),
                top_p: Some(0.92),
                seed: Some(42),
                ..Default::default()
            },
            SynthRequest {
                text: "Susurro puro.".into(),
                ref_audio: Some(ref_whisper),
                ref_text: Some("Ref whisper.".into()),
                anchor_ref_audio: None,
                language: "es-MX".into(),
                temperature: Some(0.75),
                top_p: Some(0.92),
                seed: Some(42),
                ..Default::default()
            },
            SynthRequest {
                text: "Sarcastico dos.".into(),
                ref_audio: Some(ref_amused),
                ref_text: Some("Ref amused.".into()),
                anchor_ref_audio: Some(ref_default),
                language: "es-MX".into(),
                temperature: Some(0.75),
                top_p: Some(0.92),
                seed: Some(42),
                ..Default::default()
            },
        ])
        .expect("batch synthesize with selective anchor_ref_audio");
    assert_eq!(batch.len(), 3);
    sidecar.shutdown().unwrap();
}

#[test]
fn ffmpeg_master_room_tone_has_natural_floor_and_no_digital_mute_cliffs() {
    use vs_domain::audio_prep::read_wav_mono_f32;

    let tmp = TempDir::new().unwrap();
    let gap_wav = tmp.path().join("room_tone_500ms.wav");
    FfmpegMaster::write_room_tone_48k(&gap_wav, 500, 12345).expect("write natural room-tone");

    let dec = read_wav_mono_f32(&gap_wav).unwrap();
    assert_eq!(dec.sample_rate, 48_000);
    assert!(
        (dec.samples.len() as i64 - 24_000).abs() <= 16,
        "expected ~24000 samples for 500ms at 48kHz, got {}",
        dec.samples.len()
    );
    let rms = (dec.samples.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>()
        / dec.samples.len() as f64)
        .sqrt() as f32;
    let rms_db = 20.0 * rms.max(1e-12).log10();
    let peak = dec.samples.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
    let peak_db = 20.0 * peak.max(1e-12).log10();
    assert!(
        (-96.0..=-88.0).contains(&rms_db),
        "studio-black room-tone RMS must sit in [-96, -88] dBFS (pre-master target -92 dBFS), got {rms_db:.2} dBFS"
    );
    assert!(
        peak_db < -70.0,
        "studio-black room-tone peak must stay below -70 dBFS, got {peak_db:.2} dBFS"
    );

    // Verify full master() gap between two phrases has NO -120 dB digital silence cliff!
    let sr = 48_000u32;
    let tone: Vec<f32> = (0..(sr as usize))
        .map(|i| 0.14 * (2.0 * std::f32::consts::PI * 300.0 * i as f32 / sr as f32).sin())
        .collect();
    let s1 = tmp.path().join("s1.wav");
    let s2 = tmp.path().join("s2.wav");
    write_wav_s16le(&s1, &tone, sr).unwrap();
    write_wav_s16le(&s2, &tone, sr).unwrap();

    let master = FfmpegMaster::new();
    let aligner = WhisperAligner::proportional();
    let report = master
        .master(
            &MasterRequest {
                title: "Room Tone Continuity".into(),
                language: "es-MX".into(),
                segments: vec![
                    MasterSegmentInput {
                        id: 1,
                        wav_path: s1,
                        text: "Primera frase del cuarto.".into(),
                        pause_after_ms: 500,
                        emotion: Emotion::Calm,
                        pace: Pace::Normal,
                        whisper: false,
                        emphasis_words: vec![],
                        speaker: None,
                        voice_id: None,
                        gain_db: 0.0,
                        fade_ms: 12,
                        tempo_factor: 1.0,
                        intimate_eq: false,
                        pre_reaction_wav: None,
                        has_explicit_pause: false,
                        dialogue_eq: false,
                    },
                    MasterSegmentInput {
                        id: 2,
                        wav_path: s2,
                        text: "Segunda frase continua.".into(),
                        pause_after_ms: 0,
                        emotion: Emotion::Calm,
                        pace: Pace::Normal,
                        whisper: false,
                        emphasis_words: vec![],
                        speaker: None,
                        voice_id: None,
                        gain_db: 0.0,
                        fade_ms: 12,
                        tempo_factor: 1.0,
                        intimate_eq: false,
                        pre_reaction_wav: None,
                        has_explicit_pause: false,
                        dialogue_eq: false,
                    },
                ],
                out_dir: tmp.path().join("rt_out"),
                target_wpm: [130.0, 160.0],
                target_lufs: -14.4,
                target_true_peak_db: -1.0,
                fit_wpm: false,
                tempo_override: None,
                master_enabled: true,
            },
            &aligner,
        )
        .expect("master with room tone");

    let mastered = read_wav_mono_f32(&report.narration_path).unwrap();
    // Inspect every 40ms window strictly inside the 500ms gap [1.06s .. 1.44s]
    let win = (sr as usize * 40) / 1000;
    let i0 = (1.06 * sr as f64) as usize;
    let i1 = (1.44 * sr as f64) as usize;
    let mut max_win_db = -240.0f32;
    for chunk in mastered.samples[i0..i1].chunks(win) {
        if chunk.len() < win / 2 {
            continue;
        }
        let r = (chunk.iter().map(|&x| x * x).sum::<f32>() / chunk.len() as f32).sqrt();
        let db = 20.0 * r.max(1e-12).log10();
        if db > max_win_db {
            max_win_db = db;
        }
    }
    assert!(
        max_win_db <= -75.0,
        "inter-phrase gap must stay studio-black (<= -75 dBFS matching real masters!), max 40ms window={max_win_db:.2} dBFS"
    );
}

#[test]
fn ffmpeg_master_reaction_room_tone_bridge_and_conversational_pause_tightening() {
    use vs_domain::audio_prep::read_wav_mono_f32;

    let tmp = TempDir::new().unwrap();
    let sr = 48_000u32;
    let make_tone = |secs: f32, freq: f32, amp: f32| -> Vec<f32> {
        (0..(sr as f32 * secs) as usize)
            .map(|i| amp * (2.0 * std::f32::consts::PI * freq * i as f32 / sr as f32).sin())
            .collect()
    };

    let speech_wav = tmp.path().join("speech.wav");
    write_wav_s16le(&speech_wav, &make_tone(1.0, 360.0, 0.14), sr).unwrap();

    // 1. Direct unit check of join_reaction_with_segment across all 3 reaction kinds
    for (kind, react_file, expected_bridge_sec) in [
        ("breath", "react_breath.wav", 0.040f64),
        ("chuckle", "react_chuckle.wav", 0.095f64),
        ("sigh", "react_sigh.wav", 0.110f64),
    ] {
        let react_wav = tmp.path().join(react_file);
        write_wav_s16le(&react_wav, &make_tone(0.50, 220.0, 0.16), sr).unwrap();
        let joined_wav = tmp.path().join(format!("joined_{kind}.wav"));

        let (joined_dur, speech_offset) = FfmpegMaster::join_reaction_with_segment(
            &react_wav,
            &speech_wav,
            &joined_wav,
            kind,
            777,
        )
        .expect("join_reaction_with_segment");

        let expected_dur = 0.50 + expected_bridge_sec + 1.00;
        assert!(
            (joined_dur - expected_dur).abs() <= 0.010,
            "kind={kind}: expected joined_dur ~ {expected_dur:.3}s (react + bridge + speech), got {joined_dur:.4}s"
        );
        assert!(
            (speech_offset - (0.50 + expected_bridge_sec)).abs() <= 0.008,
            "kind={kind}: expected speech_offset ~ {:.3}s, got {speech_offset:.4}s",
            0.50 + expected_bridge_sec
        );

        let dec = read_wav_mono_f32(&joined_wav).unwrap();
        // Inside the bridge [0.505s .. 0.50 + bridge - 0.005s], floor must be warm room-tone (NOT -120 dB mute & NOT overlapping loud speech!)
        let b0 = ((0.50 + 0.004) * sr as f64) as usize;
        let b1 = ((0.50 + expected_bridge_sec - 0.004) * sr as f64) as usize;
        let bridge_slice = &dec.samples[b0..b1];
        let bridge_rms = (bridge_slice.iter().map(|&x| x * x).sum::<f32>()
            / bridge_slice.len().max(1) as f32)
            .sqrt();
        let bridge_db = 20.0 * bridge_rms.max(1e-12).log10();
        assert!(
            (-96.0..=-87.0).contains(&bridge_db),
            "kind={kind}: bridge must be studio-black silence in [-96, -87] dBFS, got {bridge_db:.2} dBFS"
        );
        // No clipping anywhere at seam
        let max_peak = dec.samples.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(max_peak <= 0.98, "kind={kind}: unexpected clipping peak={max_peak}");
    }

    // 2. Conversational pre-reaction pause tightening:
    //    - Non-explicit 650ms pause before reaction MUST tighten to 180..=240ms!
    //    - User-explicit 650ms pause (`has_explicit_pause: true`) MUST be preserved!
    let react_sigh = tmp.path().join("react_sigh_master.wav");
    write_wav_s16le(&react_sigh, &make_tone(0.50, 220.0, 0.18), sr).unwrap();
    let seg1 = tmp.path().join("p1.wav");
    let seg2 = tmp.path().join("p2.wav");
    write_wav_s16le(&seg1, &make_tone(1.0, 300.0, 0.14), sr).unwrap();
    write_wav_s16le(&seg2, &make_tone(1.0, 420.0, 0.14), sr).unwrap();

    let master = FfmpegMaster::new();
    let aligner = WhisperAligner::proportional();

    let report_auto = master
        .master(
            &MasterRequest {
                title: "Auto Tightened Pause".into(),
                language: "es-MX".into(),
                segments: vec![
                    MasterSegmentInput {
                        id: 1,
                        wav_path: seg1.clone(),
                        text: "Primera frase larga.".into(),
                        pause_after_ms: 650,
                        emotion: Emotion::Calm,
                        pace: Pace::Normal,
                        whisper: false,
                        emphasis_words: vec![],
                        speaker: None,
                        voice_id: None,
                        gain_db: 0.0,
                        fade_ms: 12,
                        tempo_factor: 1.0,
                        intimate_eq: false,
                        pre_reaction_wav: None,
                        has_explicit_pause: false,
                        dialogue_eq: false,
                    },
                    MasterSegmentInput {
                        id: 2,
                        wav_path: seg2.clone(),
                        text: "Segunda con suspiro.".into(),
                        pause_after_ms: 0,
                        emotion: Emotion::Melancholic,
                        pace: Pace::Normal,
                        whisper: false,
                        emphasis_words: vec![],
                        speaker: None,
                        voice_id: None,
                        gain_db: 0.0,
                        fade_ms: 12,
                        tempo_factor: 1.0,
                        intimate_eq: false,
                        pre_reaction_wav: Some(react_sigh.clone()),
                        has_explicit_pause: false,
                        dialogue_eq: false,
                    },
                ],
                out_dir: tmp.path().join("tight_auto"),
                target_wpm: [130.0, 160.0],
                target_lufs: -14.4,
                target_true_peak_db: -1.0,
                fit_wpm: false,
                tempo_override: None,
                master_enabled: true,
            },
            &aligner,
        )
        .expect("master auto pause tighten");

    // seg1(1.0) + tightened(0.22) + sigh(0.50) + bridge(0.11) + seg2(1.0) = ~2.83s
    let c2_auto_start = report_auto.captions.segments[1].start;
    let tightened_gap = c2_auto_start - (1.0 + 0.50 + 0.11);
    assert!(
        (0.17..=0.25).contains(&tightened_gap),
        "non-explicit 650ms pause before reaction must tighten to ~0.18-0.24s, got {tightened_gap:.3}s (c2.start={c2_auto_start:.3}s)"
    );

    let report_explicit = master
        .master(
            &MasterRequest {
                title: "Explicit Pause Preserved".into(),
                language: "es-MX".into(),
                segments: vec![
                    MasterSegmentInput {
                        id: 1,
                        wav_path: seg1,
                        text: "Primera con pausa explicita.".into(),
                        pause_after_ms: 650,
                        emotion: Emotion::Calm,
                        pace: Pace::Normal,
                        whisper: false,
                        emphasis_words: vec![],
                        speaker: None,
                        voice_id: None,
                        gain_db: 0.0,
                        fade_ms: 12,
                        tempo_factor: 1.0,
                        intimate_eq: false,
                        pre_reaction_wav: None,
                        has_explicit_pause: true,
                        dialogue_eq: false,
                    },
                    MasterSegmentInput {
                        id: 2,
                        wav_path: seg2,
                        text: "Segunda con suspiro.".into(),
                        pause_after_ms: 0,
                        emotion: Emotion::Melancholic,
                        pace: Pace::Normal,
                        whisper: false,
                        emphasis_words: vec![],
                        speaker: None,
                        voice_id: None,
                        gain_db: 0.0,
                        fade_ms: 12,
                        tempo_factor: 1.0,
                        intimate_eq: false,
                        pre_reaction_wav: Some(react_sigh),
                        has_explicit_pause: false,
                        dialogue_eq: false,
                    },
                ],
                out_dir: tmp.path().join("tight_explicit"),
                target_wpm: [130.0, 160.0],
                target_lufs: -14.4,
                target_true_peak_db: -1.0,
                fit_wpm: false,
                tempo_override: None,
                master_enabled: true,
            },
            &aligner,
        )
        .expect("master explicit pause preserved");

    let c2_exp_start = report_explicit.captions.segments[1].start;
    let preserved_gap = c2_exp_start - (1.0 + 0.50 + 0.11);
    assert!(
        (0.60..=0.70).contains(&preserved_gap),
        "user-explicit 650ms pause before reaction must be preserved, got {preserved_gap:.3}s"
    );
}

#[test]
fn ffmpeg_master_pre_levels_segment_active_rms_and_hits_loudnorm_with_bus_glue() {
    use vs_domain::audio_prep::read_wav_mono_f32;

    let tmp = TempDir::new().unwrap();
    let sr = 48_000u32;
    // Seg 1 is very quiet (-28 dBFS RMS => amp ~0.056), Seg 2 is loud (-13 dBFS RMS => amp ~0.316): 15 dB raw gap!
    let quiet: Vec<f32> = (0..(sr as usize))
        .map(|i| 0.056 * (2.0 * std::f32::consts::PI * 300.0 * i as f32 / sr as f32).sin())
        .collect();
    let loud: Vec<f32> = (0..(sr as usize))
        .map(|i| 0.316 * (2.0 * std::f32::consts::PI * 300.0 * i as f32 / sr as f32).sin())
        .collect();
    let w_quiet = tmp.path().join("quiet.wav");
    let w_loud = tmp.path().join("loud.wav");
    write_wav_s16le(&w_quiet, &quiet, sr).unwrap();
    write_wav_s16le(&w_loud, &loud, sr).unwrap();

    let master = FfmpegMaster::new();
    let aligner = WhisperAligner::proportional();
    let report = master
        .master(
            &MasterRequest {
                title: "Pre Leveling + Bus Glue".into(),
                language: "es-MX".into(),
                segments: vec![
                    MasterSegmentInput {
                        id: 1,
                        wav_path: w_quiet,
                        text: "Segmento originalmente bajo.".into(),
                        pause_after_ms: 250,
                        emotion: Emotion::Calm,
                        pace: Pace::Normal,
                        whisper: false,
                        emphasis_words: vec![],
                        speaker: None,
                        voice_id: None,
                        gain_db: 0.0,
                        fade_ms: 12,
                        tempo_factor: 1.0,
                        intimate_eq: false,
                        pre_reaction_wav: None,
                        has_explicit_pause: false,
                        dialogue_eq: false,
                    },
                    MasterSegmentInput {
                        id: 2,
                        wav_path: w_loud,
                        text: "Segmento originalmente fuerte.".into(),
                        pause_after_ms: 0,
                        emotion: Emotion::Calm,
                        pace: Pace::Normal,
                        whisper: false,
                        emphasis_words: vec![],
                        speaker: None,
                        voice_id: None,
                        gain_db: 0.0,
                        fade_ms: 12,
                        tempo_factor: 1.0,
                        intimate_eq: false,
                        pre_reaction_wav: None,
                        has_explicit_pause: false,
                        dialogue_eq: false,
                    },
                ],
                out_dir: tmp.path().join("level_out"),
                target_wpm: [130.0, 160.0],
                target_lufs: -14.4,
                target_true_peak_db: -1.0,
                fit_wpm: false,
                tempo_override: None,
                master_enabled: true,
            },
            &aligner,
        )
        .expect("master pre-leveling + bus glue");

    assert!(
        report.loudness.pass,
        "2-pass loudnorm with bus glue must pass target LUFS/TP: {:?}",
        report.loudness
    );
    assert!((report.loudness.measured_lufs - (-14.4)).abs() <= 0.65);
    assert!(report.loudness.measured_true_peak_db <= -0.80);

    let mastered = read_wav_mono_f32(&report.narration_path).unwrap();
    let rms = |slice: &[f32]| -> f32 {
        (slice.iter().map(|&x| x * x).sum::<f32>() / slice.len().max(1) as f32).sqrt()
    };
    let r1 = rms(&mastered.samples[(sr as usize / 5)..(sr as usize * 4 / 5)]);
    let r2 = rms(&mastered.samples[(sr as usize * 145 / 100)..(sr as usize * 205 / 100)]);
    let diff_db = (20.0 * (r2 / r1.max(1e-6)).log10()).abs();
    assert!(
        diff_db <= 7.0,
        "pre-leveling (+-4.5 dB clamp) + bus glue must shrink 15 dB raw jump to <= 7 dB, got {diff_db:.2} dB"
    );
}

#[test]
fn qwen3_sidecar_synthesize_continuous_forwards_style_key_allow_rolling_and_tracks_rolling_hits() {
    use vs_adapters::qwen3_sidecar::Qwen3Sidecar;

    let tmp = TempDir::new().unwrap();
    let mock_script = tmp.path().join("mock_qwen3_continuous_worker.py");
    let py_code = r#"import base64, json, math, os, struct, sys

_frame_fd = os.dup(1)
os.dup2(2, 1)
stdout = os.fdopen(_frame_fd, "wb")
stdin = sys.stdin.buffer

def send(obj):
    body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    stdout.write(struct.pack("!I", len(body)))
    stdout.write(body)
    stdout.flush()

def recv():
    hdr = stdin.read(4)
    if len(hdr) < 4:
        return None
    (n,) = struct.unpack("!I", hdr)
    data = bytearray()
    while len(data) < n:
        chunk = stdin.read(n - len(data))
        if not chunk:
            return None
        data.extend(chunk)
    return json.loads(bytes(data).decode("utf-8"))

send({"op": "ready", "engine": "qwen3_tts", "sample_rate": 24000, "supports_batch": True, "supports_continuous": True})

while True:
    msg = recv()
    if msg is None:
        break
    op = msg.get("op")
    if op == "synthesize_continuous":
        req_items = msg.get("items") or []
        assert len(req_items) == 3, f"expected 3 items, got {req_items}"
        assert req_items[0]["style_key"] == "default"
        assert req_items[0]["allow_rolling"] is False
        assert req_items[1]["style_key"] == "default"
        assert req_items[1]["allow_rolling"] is True
        assert req_items[2]["style_key"] == "dramatic"
        assert req_items[2]["allow_rolling"] is False
        assert req_items[2].get("anchor_ref_audio") and os.path.isfile(req_items[2]["anchor_ref_audio"])

        sr = 24000
        out_items = []
        rolling_hits = 0
        for idx, it in enumerate(req_items):
            used_rolling = bool(it.get("allow_rolling")) and idx > 0 and req_items[idx - 1]["style_key"] == it["style_key"]
            if used_rolling:
                rolling_hits += 1
            send({
                "op": "progress",
                "stage": "generating",
                "item_index": idx + 1,
                "total_items": len(req_items),
                "rolling_used": used_rolling,
                "percent": int(((idx + 1) / len(req_items)) * 100),
            })
            samples = [0.28 * math.sin(2.0 * math.pi * (320.0 + idx * 40.0) * i / sr) for i in range(int(0.35 * sr))]
            pcm = struct.pack(f"<{len(samples)}f", *samples)
            out_items.append({
                "audio_pcm_b64": base64.b64encode(pcm).decode("ascii"),
                "n_samples": len(samples),
                "rolling_used": used_rolling,
            })
        send({
            "op": "audio_batch",
            "sample_rate": sr,
            "audio_format": "f32le",
            "prompt_cache_hit": True,
            "prompt_cache_hits": 1,
            "rolling_hits": rolling_hits,
            "items": out_items,
        })
    elif op == "shutdown":
        break
"#;
    fs::write(&mock_script, py_code).unwrap();

    let ref_default = tmp.path().join("style_default.wav");
    let ref_dramatic = tmp.path().join("style_dramatic.wav");
    write_wav_s16le(&ref_default, &vec![0.25f32; 24_000], 24_000).unwrap();
    write_wav_s16le(&ref_dramatic, &vec![0.35f32; 24_000], 24_000).unwrap();

    let paths = StudioPaths::from_root(PathBuf::from(r"C:\Users\josel\Documents\voicestudios"));
    let python = if paths.qwen3_python.is_file() {
        paths.qwen3_python.clone()
    } else {
        paths.runtime_python.clone()
    };

    let sidecar = Qwen3Sidecar::new(python, mock_script, tmp.path().to_path_buf(), None);
    let outs = sidecar
        .synthesize_continuous(&[
            SynthRequest {
                text: "Primera toma larga en tono base.".into(),
                ref_audio: Some(ref_default.clone()),
                ref_text: Some("Ref base.".into()),
                style_key: Some("default".into()),
                allow_rolling: false,
                language: "es-MX".into(),
                temperature: Some(0.76),
                top_p: Some(0.92),
                seed: Some(42),
                ..Default::default()
            },
            SynthRequest {
                text: "Segunda toma continua encadenada por rolling context.".into(),
                ref_audio: Some(ref_default.clone()),
                ref_text: Some("Ref base.".into()),
                style_key: Some("default".into()),
                allow_rolling: true,
                language: "es-MX".into(),
                temperature: Some(0.76),
                top_p: Some(0.92),
                seed: Some(42),
                ..Default::default()
            },
            SynthRequest {
                text: "Tercera toma dramatica con ancla.".into(),
                ref_audio: Some(ref_dramatic),
                ref_text: Some("Ref dramatic.".into()),
                anchor_ref_audio: Some(ref_default),
                style_key: Some("dramatic".into()),
                allow_rolling: false,
                language: "es-MX".into(),
                temperature: Some(0.76),
                top_p: Some(0.92),
                seed: Some(42),
                ..Default::default()
            },
        ])
        .expect("synthesize_continuous IPC");

    assert_eq!(outs.len(), 3);
    assert_eq!(sidecar.rolling_hits(), 1);
    assert_eq!(sidecar.prompt_cache_hits(), 1);
    sidecar.shutdown().unwrap();
}

#[test]
fn sqlite_repo_bootstraps_and_syncs_both_multi_style_voice_packs() {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("studio.db");
    let fake_data = tmp.path().join("data");
    let fake_packs = fake_data.join("voices_packs");
    let fake_legacy_voices = fake_data.join("voices");
    fs::create_dir_all(&fake_legacy_voices).unwrap();

    for (pack_id, default_ref) in [
        ("narrador_david_mx", "Texto inicial David."),
        ("narrador_curiosidades_mx", "Texto inicial Carlos."),
    ] {
        let pdir = fake_packs.join(pack_id);
        fs::create_dir_all(&pdir).unwrap();
        for style in ["default", "dramatic", "amused", "whisper"] {
            write_wav_s16le(&pdir.join(format!("style_{style}.wav")), &vec![0.1f32; 4800], 48_000)
                .unwrap();
            let txt = if style == "default" {
                default_ref
            } else {
                "Ref estilo."
            };
            fs::write(pdir.join(format!("style_{style}_ref.txt")), txt).unwrap();
        }
    }

    let repo = SqliteProjectRepository::open(
        db_path,
        tmp.path().join("refs"),
        tmp.path().join("no_legacy.db"),
        fake_legacy_voices,
    )
    .expect("open repo");

    let first_inserted = repo.bootstrap_voices().expect("first bootstrap");
    assert_eq!(first_inserted, 2);

    let david = repo.get_voice("narrador_david_mx").unwrap().unwrap();
    let carlos = repo.get_voice("narrador_curiosidades_mx").unwrap().unwrap();
    assert_eq!(david.styles.len(), 4);
    assert_eq!(carlos.styles.len(), 4);
    assert!(carlos.name.contains("Carlos"));
    assert_eq!(david.ref_text.as_deref(), Some("Texto inicial David."));

    // Update style_default_ref.txt on disk and re-run bootstrap_voices -> must sync while inserted == 0
    let updated_ref = "Texto actualizado de 15 segundos desde el master limpio.";
    fs::write(
        fake_packs.join("narrador_david_mx").join("style_default_ref.txt"),
        updated_ref,
    )
    .unwrap();

    let second_inserted = repo.bootstrap_voices().expect("second bootstrap");
    assert_eq!(second_inserted, 0, "second bootstrap must not insert duplicate rows");

    let david_synced = repo.get_voice("narrador_david_mx").unwrap().unwrap();
    assert_eq!(david_synced.ref_text.as_deref(), Some(updated_ref));
    assert_eq!(
        david_synced.styles.get("default").map(|c| c.ref_text.as_str()),
        Some(updated_ref)
    );
}

#[test]
fn sqlite_migrates_legacy_voices_table_discovers_pack_lora_and_persists_set_voice_lora() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let db_path = tmp.path().join("legacy_voices.db");
    let fake_legacy_voices = tmp.path().join("data").join("voices");
    let fake_packs = tmp.path().join("data").join("voices_packs");
    let david_dir = fake_packs.join("narrador_david_mx");
    let david_lora = david_dir.join("lora_adapter");
    fs::create_dir_all(&fake_legacy_voices).unwrap();
    fs::create_dir_all(&david_lora).unwrap();

    // Seed an older schema WITHOUT `lora_adapter_path`
    {
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        conn.execute_batch(
            r#"
            CREATE TABLE voices (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                source TEXT NOT NULL,
                ref_audio_path TEXT NOT NULL,
                ref_text TEXT,
                description TEXT,
                instruct TEXT,
                language TEXT NOT NULL DEFAULT 'es',
                seed INTEGER,
                created_at TEXT NOT NULL
            );
            "#,
        )
        .unwrap();
    }

    write_wav_s16le(&david_dir.join("style_default.wav"), &vec![0.1f32; 4800], 48_000).unwrap();
    fs::write(david_dir.join("style_default_ref.txt"), "Ref David.").unwrap();
    fs::write(david_lora.join("adapter_model.safetensors"), b"fake_safetensors_bytes").unwrap();

    let repo = SqliteProjectRepository::open(
        db_path,
        tmp.path().join("refs"),
        tmp.path().join("no_legacy.db"),
        fake_legacy_voices,
    )
    .expect("open repo with legacy voices table");

    repo.bootstrap_voices().expect("bootstrap voices");
    let david = repo.get_voice("narrador_david_mx").unwrap().unwrap();
    assert_eq!(
        david.lora_adapter_path.as_deref(),
        Some(david_lora.to_string_lossy().as_ref())
    );

    repo.set_voice_lora("narrador_david_mx", None).unwrap();
    assert!(repo.get_voice("narrador_david_mx").unwrap().unwrap().lora_adapter_path.is_none());

    let custom_lora = tmp.path().join("custom_lora");
    repo.set_voice_lora("narrador_david_mx", Some(&custom_lora.to_string_lossy()))
        .unwrap();
    assert_eq!(
        repo.get_voice("narrador_david_mx").unwrap().unwrap().lora_adapter_path.as_deref(),
        Some(custom_lora.to_string_lossy().as_ref())
    );
}

#[test]
fn ffmpeg_extracts_audio_from_mp4_video_and_rejects_silent_video() {
    use std::process::Command;

    let tmp = tempfile::tempdir().expect("tempdir");
    let mp4_av = tmp.path().join("voice_sample.mp4");
    let status_av = Command::new("ffmpeg")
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
        .arg(&mp4_av)
        .status()
        .expect("run ffmpeg to generate test mp4 with audio");
    assert!(status_av.success(), "failed to generate test mp4 with audio");

    let out_wav = tmp.path().join("extracted.wav");
    let dur = FfmpegMaster::normalize_uploaded_voice_file(&mp4_av, &out_wav)
        .expect("extract audio from mp4");
    assert!(dur > 1.5 && dur < 2.5, "expected ~2s duration, got {dur}");
    let wav = vs_domain::audio_prep::read_wav_mono_f32(&out_wav).expect("read extracted wav");
    assert_eq!(wav.sample_rate, 48_000);
    assert!(!wav.samples.is_empty());

    // Video-only MP4 (no audio track) must return clear Validation error
    let mp4_silent = tmp.path().join("silent.mp4");
    let status_s = Command::new("ffmpeg")
        .args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x64:d=1:r=10",
            "-c:v",
            "mpeg4",
            "-an",
        ])
        .arg(&mp4_silent)
        .status()
        .expect("run ffmpeg to generate silent mp4");
    assert!(status_s.success());

    let out_silent = tmp.path().join("silent.wav");
    let err = FfmpegMaster::normalize_uploaded_voice_file(&mp4_silent, &out_silent)
        .expect_err("silent video must fail cleanly");
    assert!(
        err.to_string().contains("pista de audio"),
        "expected Spanish no-audio-track message, got: {err}"
    );
}

#[test]
fn studio_paths_discovers_sibling_voxcpm_venv_and_sidecar_forwards_mode_and_denoise() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let studio_root = tmp.path().join("voicestudios");
    fs::create_dir_all(studio_root.join("data")).unwrap();
    let sibling_py = tmp
        .path()
        .join("VoxCPM")
        .join(".venv")
        .join("Scripts")
        .join("python.exe");
    fs::create_dir_all(sibling_py.parent().unwrap()).unwrap();
    fs::write(&sibling_py, b"").unwrap();

    // Ensure VOXCPM2_PYTHON doesn't shadow sibling discovery in this test
    let paths = StudioPaths::from_root(studio_root);
    if std::env::var("VOXCPM2_PYTHON").is_err() {
        assert_eq!(paths.voxcpm2_python, sibling_py);
    }

    // Verify VoxCpm2Sidecar forwards voxcpm_mode and denoise in IPC JSON
    let mock_script = tmp.path().join("mock_vox_mode.py");
    let py_code = r#"
import base64, json, struct, sys

def send(obj):
    body = json.dumps(obj).encode("utf-8")
    sys.stdout.buffer.write(struct.pack("!I", len(body)) + body)
    sys.stdout.buffer.flush()

def recv():
    hdr = sys.stdin.buffer.read(4)
    if len(hdr) < 4:
        return None
    (n,) = struct.unpack("!I", hdr)
    return json.loads(sys.stdin.buffer.read(n).decode("utf-8"))

send({"op": "ready", "engine": "voxcpm2", "sdpa_kv_slice_patched": True})
while True:
    msg = recv()
    if msg is None:
        break
    op = msg.get("op")
    if op == "synthesize":
        assert msg.get("voxcpm_mode") == "ultimate", f"bad mode: {msg}"
        assert msg.get("denoise") is True, f"bad denoise: {msg}"
        sr = 48000
        pcm = struct.pack("<480f", *([0.1] * 480))
        send({
            "op": "audio",
            "audio_pcm_b64": base64.b64encode(pcm).decode("ascii"),
            "audio_format": "f32le",
            "sample_rate": sr,
            "n_samples": 480,
        })
    elif op == "shutdown":
        break
"#;
    fs::write(&mock_script, py_code).unwrap();

    let host_paths = StudioPaths::from_root(PathBuf::from(r"C:\Users\josel\Documents\voicestudios"));
    let python = if host_paths.voxcpm2_python.is_file() {
        host_paths.voxcpm2_python
    } else {
        host_paths.runtime_python
    };
    let sidecar = VoxCpm2Sidecar::new(python, mock_script, tmp.path().to_path_buf(), None);
    let out = sidecar
        .synthesize(&SynthRequest {
            text: "Prueba de modo ultimate.".into(),
            voxcpm_mode: Some("ultimate".into()),
            denoise: true,
            ..Default::default()
        })
        .expect("sidecar should forward voxcpm_mode and denoise");
    assert_eq!(out.sample_rate, 48_000);
    sidecar.shutdown().expect("shutdown");
}

#[test]
fn ffmpeg_denoise_option_produces_valid_48k_wav_with_lower_noise_floor() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let noisy = tmp.path().join("noisy.wav");
    // 1.5s of quiet white noise + soft 220Hz tone in the middle so broadband floor drops cleanly
    let status = std::process::Command::new("ffmpeg")
        .args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "anoisesrc=color=white:amplitude=0.06:duration=1.5:sample_rate=48000",
            "-c:a",
            "pcm_s16le",
        ])
        .arg(&noisy)
        .status()
        .expect("generate noisy wav");
    assert!(status.success());

    let raw_out = tmp.path().join("raw.wav");
    let dn_out = tmp.path().join("denoised.wav");
    FfmpegMaster::normalize_uploaded_voice_file_with_options(&noisy, &raw_out, false)
        .expect("raw normalize");
    FfmpegMaster::normalize_uploaded_voice_file_with_options(&noisy, &dn_out, true)
        .expect("denoised normalize");

    let raw_wav = vs_domain::audio_prep::read_wav_mono_f32(&raw_out).unwrap();
    let dn_wav = vs_domain::audio_prep::read_wav_mono_f32(&dn_out).unwrap();
    assert_eq!(dn_wav.sample_rate, 48_000);
    assert!(!dn_wav.samples.is_empty());

    let rms = |xs: &[f32]| -> f32 {
        (xs.iter().map(|s| s * s).sum::<f32>() / xs.len().max(1) as f32).sqrt()
    };
    assert!(
        rms(&dn_wav.samples) < rms(&raw_wav.samples),
        "expected afftdn+highpass to reduce broadband noise RMS: dn={} vs raw={}",
        rms(&dn_wav.samples),
        rms(&raw_wav.samples)
    );
}

#[test]
fn whisper_karaoke_alignment_maps_words_monotonically_and_preserves_display_tokens() {
    use vs_adapters::whisper_aligner::apply_whisper_words_to_segments;
    use vs_domain::ports::{CaptionSegment, WordTimestamp};

    let mut segs = vec![CaptionSegment {
        id: 1,
        speaker: Some("David".into()),
        voice_id: None,
        emotion: vs_domain::script::Emotion::Neutral,
        pace: vs_domain::script::Pace::Normal,
        whisper: false,
        emphasis_words: vec!["Ruiz".into()],
        text: "El Dr. Ruiz pagó $2,500 hoy.".into(),
        start: 0.0,
        end: 3.0,
        duration: 3.0,
        words: vec![WordTimestamp {
            word: "Ruiz".into(),
            start: 0.5,
            end: 0.8,
            emphasis: true,
        }],
    }];
    let whisper_words = vec![
        ("El".into(), 0.05, 0.22),
        ("doctor".into(), 0.24, 0.58),
        ("Ruiz".into(), 0.60, 0.92),
        ("pago".into(), 0.95, 1.25),
        ("dos".into(), 1.28, 1.48),
        ("mil".into(), 1.50, 1.72),
        ("quinientos".into(), 1.74, 2.22),
        ("pesos".into(), 2.25, 2.55),
        ("hoy".into(), 2.58, 2.95),
    ];

    assert!(apply_whisper_words_to_segments(&mut segs, &whisper_words));
    let w = &segs[0].words;
    assert_eq!(w.len(), 6, "display tokens preserved: {w:?}");
    assert_eq!(w[1].word, "Dr.");
    assert_eq!(w[4].word, "$2,500");
    assert!(w[2].emphasis, "emphasis flag preserved on Ruiz");
    assert!((w[2].start - 0.60).abs() < 0.01, "Ruiz start anchored to Whisper: {:?}", w[2]);
    assert!((w[5].end - 3.0).abs() < 0.05, "final word closes cleanly at seg end");
    for pair in w.windows(2) {
        assert!(pair[0].start <= pair[1].start && pair[0].end <= pair[1].end + 0.001, "monotonic: {pair:?}");
    }

    assert!(!apply_whisper_words_to_segments(&mut segs, &[]));
}
