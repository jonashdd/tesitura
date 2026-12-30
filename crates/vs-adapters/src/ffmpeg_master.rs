use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;

use serde::Deserialize;
use tempfile::Builder as TempBuilder;
use vs_domain::audio_prep::{
    read_wav_mono_f32, trim_reference_samples, trim_speech_edges_rms, wav_duration_seconds,
    write_wav_s16le,
};
use vs_domain::error::DomainError;
use vs_domain::ports::{
    AudioMasterPort, CaptionSegment, CaptionsDoc, LoudnessMetrics, MasterReport, MasterRequest,
    WordAlignerPort, WpmMetrics,
};
use vs_domain::text::count_words;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Pre-master studio silence floor target (`-92 dBFS` pre-master stays in the `-85..-92 dBFS`
/// studio-black range post-`loudnorm`, matching real ElevenLabs masters with zero hiss and zero
/// speaker-embedding degradation).
const ROOM_TONE_RMS_DB: f32 = -92.0;

pub struct FfmpegMaster {
    ffmpeg_ok: bool,
    rubberband_ok: bool,
}

#[derive(Debug, Deserialize)]
struct LoudnormJson {
    input_i: String,
    input_tp: String,
    input_lra: String,
    input_thresh: String,
    target_offset: String,
    #[serde(default)]
    output_i: Option<String>,
    #[serde(default)]
    output_tp: Option<String>,
    #[serde(default)]
    output_lra: Option<String>,
}

#[derive(Debug, Clone, Copy)]
struct LoudnormPass {
    input_i: f32,
    input_tp: f32,
    input_lra: f32,
    input_thresh: f32,
    target_offset: f32,
}

fn run_cmd(bin: &str, args: &[String]) -> Result<(String, String), DomainError> {
    let mut cmd = Command::new(bin);
    cmd.args(args);
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let out = cmd
        .output()
        .map_err(|e| DomainError::Adapter(format!("No se pudo ejecutar '{bin}': {e}")))?;
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    if !out.status.success() {
        let tail: String = stderr
            .chars()
            .rev()
            .take(600)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        return Err(DomainError::Adapter(format!(
            "{bin} falló ({}): {tail}",
            out.status
        )));
    }
    Ok((stdout, stderr))
}

impl Default for FfmpegMaster {
    fn default() -> Self {
        Self::new()
    }
}

impl FfmpegMaster {
    pub fn new() -> Self {
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-hide_banner", "-filters"]);
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        match cmd.output() {
            Ok(out) if out.status.success() => {
                let filters = String::from_utf8_lossy(&out.stdout);
                let has_rb = filters.lines().any(|line| line.contains(" rubberband "));
                Self {
                    ffmpeg_ok: true,
                    rubberband_ok: has_rb,
                }
            }
            _ => Self {
                ffmpeg_ok: false,
                rubberband_ok: false,
            },
        }
    }

    pub fn ffmpeg_available(&self) -> bool {
        self.ffmpeg_ok
    }

    /// Encodes a WAV file into MP3 via `libmp3lame` at the requested bitrate (clamped to 64..=320 kbps).
    pub fn encode_mp3(
        wav_path: &Path,
        mp3_path: &Path,
        bitrate_kbps: u32,
    ) -> Result<(), DomainError> {
        if !wav_path.is_file() {
            return Err(DomainError::Validation(format!(
                "No existe el archivo WAV para exportar a MP3: {}",
                wav_path.display()
            )));
        }
        if let Some(parent) = mp3_path.parent() {
            fs::create_dir_all(parent).map_err(|e| DomainError::Io(e.to_string()))?;
        }
        let kbps = bitrate_kbps.clamp(64, 320);
        let tmp_name = format!(
            ".{}.tmp.mp3",
            mp3_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("narration")
        );
        let tmp_mp3 = mp3_path
            .parent()
            .map(|p| p.join(&tmp_name))
            .unwrap_or_else(|| PathBuf::from(&tmp_name));

        let args = vec![
            "-y".into(),
            "-hide_banner".into(),
            "-loglevel".into(),
            "error".into(),
            "-i".into(),
            wav_path.to_string_lossy().into_owned(),
            "-c:a".into(),
            "libmp3lame".into(),
            "-b:a".into(),
            format!("{kbps}k"),
            tmp_mp3.to_string_lossy().into_owned(),
        ];
        if let Err(err) = run_cmd("ffmpeg", &args) {
            let _ = fs::remove_file(&tmp_mp3);
            return Err(err);
        }
        if fs::rename(&tmp_mp3, mp3_path).is_err() {
            fs::copy(&tmp_mp3, mp3_path).map_err(|e| DomainError::Io(e.to_string()))?;
            let _ = fs::remove_file(&tmp_mp3);
        }
        Ok(())
    }

    fn probe_duration(path: &Path) -> Result<f64, DomainError> {
        if let Ok(dur) = wav_duration_seconds(path) {
            if dur.is_finite() && dur > 0.0 {
                return Ok(dur);
            }
        }
        let args = vec![
            "-v".into(),
            "error".into(),
            "-show_entries".into(),
            "format=duration".into(),
            "-of".into(),
            "default=nw=1:nk=1".into(),
            path.to_string_lossy().into_owned(),
        ];
        let (stdout, _) = run_cmd("ffprobe", &args)?;
        let line = stdout
            .lines()
            .find(|l| !l.trim().is_empty())
            .ok_or_else(|| DomainError::Adapter("ffprobe no devolvió duración".into()))?;
        line.trim()
            .parse::<f64>()
            .map_err(|e| DomainError::Adapter(format!("Duración ffprobe inválida '{line}': {e}")))
    }

    fn build_segment_filters(
        raw_dur: f64,
        gain_db: f32,
        fade_ms: u32,
        tempo_factor: f32,
        intimate_eq: bool,
        dialogue_eq: bool,
        _use_rubberband: bool,
    ) -> Vec<String> {
        let mut filters: Vec<String> = Vec::new();
        let clamped_tempo = if tempo_factor.is_finite() {
            tempo_factor.clamp(0.75, 1.35)
        } else {
            1.0
        };
        let has_tempo = (clamped_tempo - 1.0).abs() >= 0.015;

        if has_tempo {
            // Use FFmpeg WSOLA `atempo` directly for speech (zero phase-vocoder metallic grain).
            filters.push(format!("atempo={clamped_tempo:.4}"));
        }

        if intimate_eq {
            // Close-mic intimacy EQ + dynamic attenuation (-3.0 dB default unless explicit gain_db set)
            filters.push("highpass=f=120,lowshelf=g=2:f=180,highshelf=g=-2.5:f=5500".into());
            let eff_gain = if gain_db.abs() >= 0.05 {
                gain_db.clamp(-12.0, 8.0)
            } else {
                -3.0
            };
            filters.push(format!("volume={eff_gain:.2}dB"));
        } else if dialogue_eq {
            // Very gentle presence lift (no volume jump) so 1st-person quotes separate subtly without snapping timbre.
            filters.push("highpass=f=85:poles=2,equalizer=f=2800:t=q:w=1.4:g=0.5".into());
            let eff_gain = gain_db.clamp(-12.0, 8.0);
            filters.push(format!("volume={eff_gain:.2}dB"));
        } else if gain_db.abs() >= 0.05 {
            let clamped = gain_db.clamp(-12.0, 8.0);
            filters.push(format!("volume={clamped:.2}dB"));
        }

        if fade_ms > 0 && raw_dur > 0.01 {
            let est_dur = (raw_dur / clamped_tempo as f64).max(0.01);
            let fade_sec = ((fade_ms as f64) / 1000.0).min(est_dur * 0.4);
            if has_tempo {
                // Reverse-fade guarantees exact tail micro-fade even after tempo stretching
                filters.push(format!(
                    "afade=t=in:st=0:d={fade_sec:.4},areverse,afade=t=in:st=0:d={fade_sec:.4},areverse"
                ));
            } else {
                let fade_out_start = (raw_dur - fade_sec).max(0.0);
                filters.push(format!("afade=t=in:st=0:d={fade_sec:.4}"));
                filters.push(format!(
                    "afade=t=out:st={fade_out_start:.4}:d={fade_sec:.4}"
                ));
            }
        }

        filters
    }

    pub fn compute_segment_leveling_offset_db(active_rms_db: f32, target_rms_db: f32) -> f32 {
        if !active_rms_db.is_finite() || active_rms_db <= -70.0 {
            return 0.0;
        }
        (target_rms_db - active_rms_db).clamp(-4.5, 4.5)
    }

    pub fn effective_pause_after_ms(
        seg_pause_ms: u32,
        seg_has_explicit_pause: bool,
        next_has_pre_reaction: bool,
    ) -> u32 {
        if next_has_pre_reaction && !seg_has_explicit_pause && seg_pause_ms > 0 {
            seg_pause_ms.clamp(160, 220)
        } else {
            seg_pause_ms
        }
    }

    /// Reaction-specific `(fade_in_ms, fade_out_ms, room_tone_bridge_ms)` timing parameters.
    pub fn reaction_bridge_params(reaction_kind: &str) -> (u32, u32, u32) {
        match reaction_kind.trim().to_ascii_lowercase().as_str() {
            "breath" | "gasp" => (15, 50, 40),
            "chuckle" | "laugh" | "nervous_laugh" => (15, 75, 95),
            _ => (15, 85, 110),
        }
    }

    /// Pure-Rust deterministic band-limited warm studio room-tone (`-62 dBFS` default, peak `< -46 dBFS`).
    pub fn generate_room_tone_samples(
        num_samples: usize,
        sample_rate: u32,
        seed: u64,
        target_rms_db: f32,
    ) -> Vec<f32> {
        let n = num_samples.max(1);
        let sr = sample_rate.max(8_000) as f32;
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        if state == 0 {
            state = 0xD1B5_4A32_D192_ED03;
        }

        // Paul Kellet pink-noise approximation + gentle studio-booth bandpass (70 Hz .. 2200 Hz)
        let mut b0 = 0.0f32;
        let mut b1 = 0.0f32;
        let mut b2 = 0.0f32;
        let mut b3 = 0.0f32;
        let mut b4 = 0.0f32;
        let mut b5 = 0.0f32;
        let mut b6 = 0.0f32;

        let lp_rc = 1.0 / (2.0 * std::f32::consts::PI * 2200.0);
        let dt = 1.0 / sr;
        let lp_alpha = dt / (lp_rc + dt);
        let hp_rc = 1.0 / (2.0 * std::f32::consts::PI * 70.0);
        let hp_alpha = hp_rc / (hp_rc + dt);
        let mut lp_y = 0.0f32;
        let mut hp_y = 0.0f32;
        let mut hp_prev_x = 0.0f32;

        // Warm up filters for 256 samples so start has no filter transient
        let mut raw = Vec::with_capacity(n);
        for i in 0..(n + 256) {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let rnd = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
            let white = ((rnd >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;

            b0 = 0.99886 * b0 + white * 0.0555179;
            b1 = 0.99332 * b1 + white * 0.0750759;
            b2 = 0.96900 * b2 + white * 0.1538520;
            b3 = 0.86650 * b3 + white * 0.3104856;
            b4 = 0.55000 * b4 + white * 0.5329522;
            b5 = -0.7616 * b5 - white * 0.0168980;
            let pink = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362) * 0.11;
            b6 = white * 0.115926;

            lp_y += lp_alpha * (pink - lp_y);
            hp_y = hp_alpha * (hp_y + lp_y - hp_prev_x);
            hp_prev_x = lp_y;

            if i >= 256 {
                raw.push(hp_y);
            }
        }

        let sum_sq: f64 = raw.iter().map(|&s| (s as f64) * (s as f64)).sum();
        let cur_rms = (sum_sq / n as f64).sqrt() as f32;
        let target_rms = 10.0_f32.powf(target_rms_db / 20.0);
        let scale = if cur_rms > 1e-12 {
            target_rms / cur_rms
        } else {
            0.0
        };
        let peak_cap = (target_rms * 4.5).min(0.0045);

        for s in &mut raw {
            *s = (*s * scale).clamp(-peak_cap, peak_cap);
        }
        raw
    }

    /// Writes a pure-Rust studio-black room-tone WAV (`48 kHz mono PCM16`, ~`-92 dBFS` RMS).
    pub fn write_room_tone_48k(dst: &Path, ms: u32, seed: u64) -> Result<(), DomainError> {
        let n = ((ms as f64 / 1000.0) * 48_000.0).round() as usize;
        let samples = Self::generate_room_tone_samples(n.max(1), 48_000, seed, ROOM_TONE_RMS_DB);
        write_wav_s16le(dst, &samples, 48_000)
    }

    fn apply_raised_cosine_fades(
        samples: &mut [f32],
        sample_rate: u32,
        fade_in_ms: u32,
        fade_out_ms: u32,
        out_power: f32,
    ) {
        let len = samples.len();
        if len < 4 {
            return;
        }
        let fi = (((fade_in_ms as f64 / 1000.0) * sample_rate as f64).round() as usize)
            .min(len / 3);
        let fo = (((fade_out_ms as f64 / 1000.0) * sample_rate as f64).round() as usize)
            .min(len / 2);
        if fi > 0 {
            for (i, sample) in samples[..fi].iter_mut().enumerate() {
                let t = i as f32 / fi as f32;
                let g = 0.5 * (1.0 - (std::f32::consts::PI * t).cos());
                *sample *= g;
            }
        }
        if fo > 0 {
            let start = len - fo;
            for (i, sample) in samples[start..].iter_mut().enumerate() {
                let t = i as f32 / fo as f32;
                let base = 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
                *sample *= base.powf(out_power);
            }
        }
    }

    /// Parses a WAV file's RIFF chunks to locate `(sample_rate, channels, bits_per_sample, audio_format, data_offset, data_len)`.
    fn inspect_wav_data_chunk(path: &Path) -> Result<(u32, u16, u16, u16, u64, u64), DomainError> {
        let mut f = File::open(path).map_err(|e| DomainError::Io(e.to_string()))?;
        let file_len = f.metadata().map_err(|e| DomainError::Io(e.to_string()))?.len();
        let mut riff = [0u8; 12];
        f.read_exact(&mut riff)
            .map_err(|e| DomainError::Wav(format!("Cabecera RIFF inválida: {e}")))?;
        if &riff[0..4] != b"RIFF" || &riff[8..12] != b"WAVE" {
            return Err(DomainError::Wav("El archivo no es un WAV RIFF válido".into()));
        }

        let mut pos: u64 = 12;
        let mut fmt: Option<(u32, u16, u16, u16)> = None;
        let mut data_loc: Option<(u64, u64)> = None;
        while pos + 8 <= file_len {
            f.seek(SeekFrom::Start(pos))
                .map_err(|e| DomainError::Io(e.to_string()))?;
            let mut hdr = [0u8; 8];
            f.read_exact(&mut hdr)
                .map_err(|e| DomainError::Io(e.to_string()))?;
            let id = &hdr[0..4];
            let sz = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as u64;
            let body_pos = pos + 8;
            if id == b"fmt " && sz >= 16 {
                let mut fb = [0u8; 16];
                f.read_exact(&mut fb)
                    .map_err(|e| DomainError::Io(e.to_string()))?;
                let audio_fmt = u16::from_le_bytes([fb[0], fb[1]]);
                let channels = u16::from_le_bytes([fb[2], fb[3]]);
                let sr = u32::from_le_bytes([fb[4], fb[5], fb[6], fb[7]]);
                let bits = u16::from_le_bytes([fb[14], fb[15]]);
                fmt = Some((sr, channels, bits, audio_fmt));
            } else if id == b"data" {
                let clamped = sz.min(file_len.saturating_sub(body_pos));
                data_loc = Some((body_pos, clamped));
            }
            pos = body_pos.saturating_add(sz).saturating_add(sz & 1);
            if fmt.is_some() && data_loc.is_some() {
                break;
            }
        }
        let (sr, ch, bits, af) = fmt.ok_or_else(|| DomainError::Wav("WAV sin chunk fmt".into()))?;
        let (d_off, d_len) =
            data_loc.ok_or_else(|| DomainError::Wav("WAV sin chunk data".into()))?;
        Ok((sr, ch, bits, af, d_off, d_len))
    }

    fn write_wav_s16le_header<W: Write>(
        writer: &mut W,
        sample_rate: u32,
        data_bytes: u32,
    ) -> Result<(), DomainError> {
        let mut h = [0u8; 44];
        h[0..4].copy_from_slice(b"RIFF");
        h[4..8].copy_from_slice(&(36u32.saturating_add(data_bytes)).to_le_bytes());
        h[8..12].copy_from_slice(b"WAVE");
        h[12..16].copy_from_slice(b"fmt ");
        h[16..20].copy_from_slice(&16u32.to_le_bytes());
        h[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM
        h[22..24].copy_from_slice(&1u16.to_le_bytes()); // mono
        h[24..28].copy_from_slice(&sample_rate.to_le_bytes());
        h[28..32].copy_from_slice(&(sample_rate.saturating_mul(2)).to_le_bytes());
        h[32..34].copy_from_slice(&2u16.to_le_bytes()); // block align
        h[34..36].copy_from_slice(&16u16.to_le_bytes()); // bits per sample
        h[36..40].copy_from_slice(b"data");
        h[40..44].copy_from_slice(&data_bytes.to_le_bytes());
        writer.write_all(&h).map_err(|e| DomainError::Io(e.to_string()))
    }

    /// Patches raised-cosine fade-in/fade-out directly on the head and tail PCM frames
    /// of a mono `pcm_s16le` WAV in-place without reading or rewriting the full file.
    fn apply_edge_fades_in_place(
        path: &Path,
        fade_in_ms: u32,
        fade_out_ms: u32,
    ) -> Result<f64, DomainError> {
        let (sr, ch, bits, af, data_off, data_len) = Self::inspect_wav_data_chunk(path)?;
        if ch != 1 || bits != 16 || af != 1 {
            // Fallback for unexpected format
            let mut norm = read_wav_mono_f32(path)?;
            Self::apply_raised_cosine_fades(
                &mut norm.samples,
                norm.sample_rate,
                fade_in_ms,
                fade_out_ms,
                1.0,
            );
            write_wav_s16le(path, &norm.samples, norm.sample_rate)?;
            return Ok(norm.samples.len() as f64 / norm.sample_rate.max(1) as f64);
        }

        let total_samples = (data_len / 2) as usize;
        if total_samples == 0 || sr == 0 {
            return Ok(0.0);
        }

        let mut in_n = ((fade_in_ms as f64 / 1000.0) * sr as f64).round() as usize;
        let mut out_n = ((fade_out_ms as f64 / 1000.0) * sr as f64).round() as usize;
        if in_n + out_n > total_samples {
            let scale = total_samples as f64 / (in_n + out_n).max(1) as f64;
            in_n = ((in_n as f64) * scale).floor() as usize;
            out_n = total_samples.saturating_sub(in_n);
        }

        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .map_err(|e| DomainError::Io(e.to_string()))?;

        if in_n > 1 {
            let mut buf = vec![0u8; in_n * 2];
            f.seek(SeekFrom::Start(data_off))
                .map_err(|e| DomainError::Io(e.to_string()))?;
            f.read_exact(&mut buf)
                .map_err(|e| DomainError::Io(e.to_string()))?;
            let denom = (in_n - 1).max(1) as f32;
            for i in 0..in_n {
                let s = i16::from_le_bytes([buf[i * 2], buf[i * 2 + 1]]) as f32;
                let g = 0.5 * (1.0 - (std::f32::consts::PI * (i as f32 / denom)).cos());
                let q = (s * g).round().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
                let b = q.to_le_bytes();
                buf[i * 2] = b[0];
                buf[i * 2 + 1] = b[1];
            }
            f.seek(SeekFrom::Start(data_off))
                .map_err(|e| DomainError::Io(e.to_string()))?;
            f.write_all(&buf)
                .map_err(|e| DomainError::Io(e.to_string()))?;
        }

        if out_n > 1 {
            let start_sample = total_samples - out_n;
            let tail_off = data_off + (start_sample as u64) * 2;
            let mut buf = vec![0u8; out_n * 2];
            f.seek(SeekFrom::Start(tail_off))
                .map_err(|e| DomainError::Io(e.to_string()))?;
            f.read_exact(&mut buf)
                .map_err(|e| DomainError::Io(e.to_string()))?;
            let denom = (out_n - 1).max(1) as f32;
            for i in 0..out_n {
                let s = i16::from_le_bytes([buf[i * 2], buf[i * 2 + 1]]) as f32;
                let g = 0.5 * (1.0 + (std::f32::consts::PI * (i as f32 / denom)).cos());
                let q = (s * g).round().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
                let b = q.to_le_bytes();
                buf[i * 2] = b[0];
                buf[i * 2 + 1] = b[1];
            }
            f.seek(SeekFrom::Start(tail_off))
                .map_err(|e| DomainError::Io(e.to_string()))?;
            f.write_all(&buf)
                .map_err(|e| DomainError::Io(e.to_string()))?;
        }

        Ok(total_samples as f64 / sr as f64)
    }

    /// Joins a 48 kHz mono reaction clip and 48 kHz mono speech segment in pure Rust with:
    /// - smooth reaction fade-in (`15 ms`) and exponential/cosine tail decay (`50–85 ms`),
    /// - natural reaction-specific room-tone transition bridge (`40 / 95 / 110 ms`) — zero overlapping speech!
    /// - continuous studio room-tone floor underneath reaction, bridge, and speech (streamed in 32 KB chunks).
    /// Returns `(total_duration_sec, speech_offset_sec)`.
    pub fn join_reaction_with_segment(
        react_wav: &Path,
        seg_wav: &Path,
        dst: &Path,
        reaction_kind: &str,
        seed: u64,
    ) -> Result<(f64, f64), DomainError> {
        let mut react = read_wav_mono_f32(react_wav)?;
        let mut speech = read_wav_mono_f32(seg_wav)?;
        let sr = speech.sample_rate.max(1);
        if react.sample_rate != sr {
            return Err(DomainError::Adapter(format!(
                "Sample rate mismatch en join_reaction_with_segment: react={}Hz vs speech={}Hz",
                react.sample_rate, sr
            )));
        }

        let (fade_in_ms, fade_out_ms, bridge_ms) = Self::reaction_bridge_params(reaction_kind);
        Self::apply_raised_cosine_fades(&mut react.samples, sr, fade_in_ms, fade_out_ms, 1.8);
        Self::apply_raised_cosine_fades(&mut speech.samples, sr, 15, 0, 1.0);

        let react_len = react.samples.len();
        let bridge_len = ((bridge_ms as f64 / 1000.0) * sr as f64).round() as usize;
        let speech_offset_samples = react_len + bridge_len;
        let total_len = speech_offset_samples + speech.samples.len();
        let total_bytes = (total_len as u64)
            .checked_mul(2)
            .and_then(|b| u32::try_from(b).ok())
            .ok_or_else(|| DomainError::Wav("Segmento WAV excede límite RIFF de 4 GB".into()))?;

        // Reuse the deterministic room-tone generator in small chunks to avoid a full-length duplicate Vec<f32>.
        let rt_tile_len = (sr as usize).min(total_len.max(1));
        let rt_tile = Self::generate_room_tone_samples(rt_tile_len, sr, seed, ROOM_TONE_RMS_DB);
        let file = File::create(dst).map_err(|e| DomainError::Io(e.to_string()))?;
        let mut w = BufWriter::with_capacity(64 * 1024, file);
        Self::write_wav_s16le_header(&mut w, sr, total_bytes)?;

        let mut pcm_buf = Vec::with_capacity(16 * 1024 * 2);
        let mut written = 0usize;
        let flush_chunk = |w: &mut BufWriter<File>, buf: &mut Vec<u8>| -> Result<(), DomainError> {
            if !buf.is_empty() {
                w.write_all(buf).map_err(|e| DomainError::Io(e.to_string()))?;
                buf.clear();
            }
            Ok(())
        };

        for &s in &react.samples {
            let rt = rt_tile[written % rt_tile.len()];
            let q = ((s + rt).clamp(-0.9999, 0.9999) * 32767.0).round() as i16;
            pcm_buf.extend_from_slice(&q.to_le_bytes());
            written += 1;
            if pcm_buf.len() >= 32 * 1024 {
                flush_chunk(&mut w, &mut pcm_buf)?;
            }
        }
        for _ in 0..bridge_len {
            let rt = rt_tile[written % rt_tile.len()];
            let q = (rt.clamp(-0.9999, 0.9999) * 32767.0).round() as i16;
            pcm_buf.extend_from_slice(&q.to_le_bytes());
            written += 1;
            if pcm_buf.len() >= 32 * 1024 {
                flush_chunk(&mut w, &mut pcm_buf)?;
            }
        }
        for &s in &speech.samples {
            let rt = rt_tile[written % rt_tile.len()];
            let q = ((s + rt).clamp(-0.9999, 0.9999) * 32767.0).round() as i16;
            pcm_buf.extend_from_slice(&q.to_le_bytes());
            written += 1;
            if pcm_buf.len() >= 32 * 1024 {
                flush_chunk(&mut w, &mut pcm_buf)?;
            }
        }
        flush_chunk(&mut w, &mut pcm_buf)?;
        w.flush().map_err(|e| DomainError::Io(e.to_string()))?;

        let total_dur = total_len as f64 / sr as f64;
        let speech_offset_sec = speech_offset_samples as f64 / sr as f64;
        Ok((total_dur, speech_offset_sec))
    }

    fn normalize_segment_48k(
        &self,
        src: &Path,
        dst: &Path,
        gain_db: f32,
        fade_ms: u32,
        tempo_factor: f32,
        intimate_eq: bool,
        dialogue_eq: bool,
    ) -> Result<f64, DomainError> {
        let raw_dur = Self::probe_duration(src)?;
        // Gentle per-segment active-RMS pre-leveling toward -20.5 dBFS (clamped +-4.5 dB)
        // plus intentional per-tag acting dynamics (`gain_db` / `intimate_eq`).
        let leveling_offset = read_wav_mono_f32(src)
            .ok()
            .filter(|w| !w.samples.is_empty())
            .map(|w| {
                let (_, active_rms_db) =
                    Self::measure_peak_and_active_rms_db(&w.samples, w.sample_rate);
                Self::compute_segment_leveling_offset_db(active_rms_db, -20.5)
            })
            .unwrap_or(0.0);
        let intentional_gain = if intimate_eq && gain_db.abs() < 0.05 {
            -3.0
        } else {
            gain_db
        };
        let effective_gain_db = (intentional_gain + leveling_offset).clamp(-12.0, 8.0);

        let filters = Self::build_segment_filters(
            raw_dur,
            effective_gain_db,
            0,
            tempo_factor,
            intimate_eq,
            dialogue_eq,
            self.rubberband_ok,
        );

        let build_args = |flt: &[String]| -> Vec<String> {
            let mut args = vec![
                "-y".into(),
                "-hide_banner".into(),
                "-loglevel".into(),
                "error".into(),
                "-i".into(),
                src.to_string_lossy().into_owned(),
            ];
            if !flt.is_empty() {
                args.push("-af".into());
                args.push(flt.join(","));
            }
            args.extend([
                "-ar".into(),
                "48000".into(),
                "-ac".into(),
                "1".into(),
                "-c:a".into(),
                "pcm_s16le".into(),
                dst.to_string_lossy().into_owned(),
            ]);
            args
        };

        if run_cmd("ffmpeg", &build_args(&filters)).is_err() && self.rubberband_ok {
            // Automatic fallback to `atempo` if `librubberband` rejects an edge clip
            let fallback_filters = Self::build_segment_filters(
                raw_dur,
                effective_gain_db,
                0,
                tempo_factor,
                intimate_eq,
                dialogue_eq,
                false,
            );
            run_cmd("ffmpeg", &build_args(&fallback_filters))?;
        }

        // Apply exact smooth raised-cosine edge fades in-place (15 ms in / 25 ms out)
        // touching only ~3.8 KB of head/tail PCM instead of rewriting the full 48 kHz file.
        let fade_in_ms = if fade_ms > 0 { fade_ms.max(15) } else { 15 };
        let fade_out_ms = if fade_ms > 0 { fade_ms.max(25) } else { 25 };
        Self::apply_edge_fades_in_place(dst, fade_in_ms, fade_out_ms)
    }

    /// Decodes any FFmpeg-supported uploaded audio (`.mp3`, `.wav`, `.m4a`, `.ogg`, `.flac`, `.webm`)
    /// into a clean `48 kHz mono pcm_s16le` WAV trimmed with `-50 dBFS` noise gate and `<= 30s` cap.
    pub fn normalize_uploaded_voice_file(
        input_path: &Path,
        out_wav_path: &Path,
    ) -> Result<f64, DomainError> {
        Self::normalize_uploaded_voice_file_with_options(input_path, out_wav_path, false)
    }

    pub fn normalize_uploaded_voice_file_with_options(
        input_path: &Path,
        out_wav_path: &Path,
        denoise: bool,
    ) -> Result<f64, DomainError> {
        let meta = fs::metadata(input_path).map_err(|e| {
            DomainError::Validation(format!("No se pudo leer el archivo subido: {e}"))
        })?;
        if !meta.is_file() || meta.len() == 0 {
            return Err(DomainError::Validation(
                "El archivo de audio o video subido está vacío.".into(),
            ));
        }

        let tmp_48k = TempBuilder::new()
            .prefix("vs_upload_48k_")
            .suffix(".wav")
            .tempfile()
            .map_err(|e| DomainError::Io(format!("No se pudo crear WAV temporal: {e}")))?;

        let mut args = vec![
            "-y".into(),
            "-hide_banner".into(),
            "-loglevel".into(),
            "error".into(),
            "-i".into(),
            input_path.to_string_lossy().into_owned(),
            "-vn".into(),
            "-sn".into(),
            "-dn".into(),
            "-map".into(),
            "0:a:0".into(),
            "-t".into(),
            "90".into(),
        ];
        if denoise {
            args.push("-af".into());
            args.push("highpass=f=80,afftdn=nf=-25:tn=1".into());
        }
        args.extend([
            "-ar".into(),
            "48000".into(),
            "-ac".into(),
            "1".into(),
            "-c:a".into(),
            "pcm_s16le".into(),
            tmp_48k.path().to_string_lossy().into_owned(),
        ]);
        if let Err(err) = run_cmd("ffmpeg", &args) {
            let msg = err.to_string();
            if msg.contains("matches no streams")
                || msg.contains("does not contain any stream")
                || msg.contains("Stream map")
            {
                return Err(DomainError::Validation(
                    "El archivo no contiene pista de audio válida (verificá que el video tenga sonido).".into(),
                ));
            }
            return Err(err);
        }

        let decoded = read_wav_mono_f32(tmp_48k.path())?;
        if decoded.samples.is_empty() {
            return Err(DomainError::Validation(
                "El audio subido no contiene muestras válidas.".into(),
            ));
        }
        let (trimmed, _was_capped) =
            trim_reference_samples(&decoded.samples, decoded.sample_rate);
        write_wav_s16le(out_wav_path, &trimmed, decoded.sample_rate)?;

        Ok(trimmed.len() as f64 / decoded.sample_rate.max(1) as f64)
    }

    pub fn normalize_uploaded_voice(
        input_bytes: &[u8],
        ext_hint: &str,
        out_wav_path: &Path,
    ) -> Result<f64, DomainError> {
        Self::normalize_uploaded_voice_with_options(input_bytes, ext_hint, out_wav_path, false)
    }

    pub fn normalize_uploaded_voice_with_options(
        input_bytes: &[u8],
        ext_hint: &str,
        out_wav_path: &Path,
        denoise: bool,
    ) -> Result<f64, DomainError> {
        if input_bytes.is_empty() {
            return Err(DomainError::Validation(
                "El archivo de audio subido está vacío.".into(),
            ));
        }

        let safe_ext: String = ext_hint
            .trim()
            .trim_start_matches('.')
            .to_ascii_lowercase()
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .take(8)
            .collect();
        let suffix = if safe_ext.is_empty() {
            ".bin".to_string()
        } else {
            format!(".{safe_ext}")
        };

        let tmp_in = TempBuilder::new()
            .prefix("vs_upload_in_")
            .suffix(&suffix)
            .tempfile()
            .map_err(|e| DomainError::Io(format!("No se pudo crear archivo temporal: {e}")))?;
        fs::write(tmp_in.path(), input_bytes).map_err(|e| DomainError::Io(e.to_string()))?;

        Self::normalize_uploaded_voice_file_with_options(tmp_in.path(), out_wav_path, denoise)
    }

    pub fn infer_reaction_kind(path: &Path) -> &'static str {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if name.contains("breath") || name.contains("gasp") {
            "breath"
        } else if name.contains("chuckle") || name.contains("laugh") {
            "chuckle"
        } else {
            "sigh"
        }
    }

    pub fn reaction_target_levels(reaction_kind: &str) -> (f32, f32) {
        match reaction_kind.trim().to_ascii_lowercase().as_str() {
            "breath" | "gasp" => (-16.0, -26.0),
            "chuckle" | "laugh" | "nervous_laugh" => (-12.0, -22.0),
            _ => (-14.0, -24.0),
        }
    }

    fn measure_peak_and_active_rms_db(samples: &[f32], sample_rate: u32) -> (f32, f32) {
        let peak = samples
            .iter()
            .copied()
            .filter(|s| s.is_finite())
            .map(f32::abs)
            .fold(0.0f32, f32::max);
        let peak_db = if peak > 1e-12 {
            20.0 * peak.log10()
        } else {
            -240.0
        };

        let win = ((sample_rate as usize) / 50).max(1);
        let mut frame_rms: Vec<f32> = Vec::with_capacity(samples.len().div_ceil(win));
        let mut max_frame_rms = 0.0f32;
        for chunk in samples.chunks(win) {
            let sum_sq: f64 = chunk
                .iter()
                .map(|&s| {
                    let v = if s.is_finite() { s as f64 } else { 0.0 };
                    v * v
                })
                .sum();
            let r = (sum_sq / chunk.len().max(1) as f64).sqrt() as f32;
            if r > max_frame_rms {
                max_frame_rms = r;
            }
            frame_rms.push(r);
        }

        if max_frame_rms <= 1e-12 {
            return (peak_db, -240.0);
        }

        let gate = max_frame_rms * 10.0_f32.powf(-28.0 / 20.0);
        let mut active_sum_sq = 0.0f64;
        let mut active_cnt = 0usize;
        for &r in &frame_rms {
            if r >= gate {
                active_sum_sq += (r as f64) * (r as f64);
                active_cnt += 1;
            }
        }
        let active_rms = if active_cnt > 0 {
            (active_sum_sq / active_cnt as f64).sqrt() as f32
        } else {
            max_frame_rms
        };
        let active_rms_db = if active_rms > 1e-12 {
            20.0 * active_rms.log10()
        } else {
            -240.0
        };
        (peak_db, active_rms_db)
    }

    /// Normalizes a reaction WAV/audio file (`breath`, `sigh`, `chuckle`) to consistent peak/RMS
    /// targets with 80 Hz highpass, safe `alimiter` ceiling (`level=false`), RMS edge trim, and smooth fades.
    pub fn normalize_reaction_to_target(
        input_path: &Path,
        out_path: &Path,
        reaction_kind: &str,
    ) -> Result<f64, DomainError> {
        let (target_peak_db, target_rms_db) = Self::reaction_target_levels(reaction_kind);

        // Decode input to measure current peak & active RMS (via pure Rust for WAV, FFmpeg fallback otherwise)
        let (_decoded_tmp, decoded_src_path, decoded) = match read_wav_mono_f32(input_path) {
            Ok(wav) if !wav.samples.is_empty() => (None, input_path.to_path_buf(), wav),
            _ => {
                let tmp_dec = TempBuilder::new()
                    .prefix("vs_react_dec_")
                    .suffix(".wav")
                    .tempfile()
                    .map_err(|e| DomainError::Io(format!("No se pudo crear WAV temporal: {e}")))?;
                let args = vec![
                    "-y".into(),
                    "-hide_banner".into(),
                    "-loglevel".into(),
                    "error".into(),
                    "-i".into(),
                    input_path.to_string_lossy().into_owned(),
                    "-vn".into(),
                    "-sn".into(),
                    "-dn".into(),
                    "-map".into(),
                    "0:a:0".into(),
                    "-t".into(),
                    "30".into(),
                    "-ar".into(),
                    "48000".into(),
                    "-ac".into(),
                    "1".into(),
                    "-c:a".into(),
                    "pcm_s16le".into(),
                    tmp_dec.path().to_string_lossy().into_owned(),
                ];
                if let Err(err) = run_cmd("ffmpeg", &args) {
                    let msg = err.to_string();
                    if msg.contains("matches no streams")
                        || msg.contains("does not contain any stream")
                        || msg.contains("Stream map")
                    {
                        return Err(DomainError::Validation(
                            "El archivo no contiene pista de audio válida (verificá que el video tenga sonido).".into(),
                        ));
                    }
                    return Err(err);
                }
                let wav = read_wav_mono_f32(tmp_dec.path())?;
                if wav.samples.is_empty() {
                    return Err(DomainError::Validation(
                        "El clip de reacción no contiene muestras válidas.".into(),
                    ));
                }
                let p = tmp_dec.path().to_path_buf();
                (Some(tmp_dec), p, wav)
            }
        };

        let (peak_db, active_rms_db) =
            Self::measure_peak_and_active_rms_db(&decoded.samples, decoded.sample_rate);
        let gain_db = if peak_db <= -90.0 {
            0.0f32
        } else {
            let peak_gain = target_peak_db - peak_db;
            let rms_gain = target_rms_db - active_rms_db;
            rms_gain
                .max(peak_gain - 3.0)
                .min(peak_gain + 4.0)
                .clamp(-24.0, 36.0)
        };
        let limit_lin = 10.0_f32.powf(target_peak_db / 20.0).clamp(0.0625, 0.99);

        let tmp_limited = TempBuilder::new()
            .prefix("vs_react_lim_")
            .suffix(".wav")
            .tempfile()
            .map_err(|e| {
                DomainError::Io(format!("No se pudo crear WAV temporal de reacción: {e}"))
            })?;

        let af = format!(
            "highpass=f=80:poles=2,volume={gain_db:.2}dB,alimiter=limit={limit_lin:.5}:attack=3:release=40:level=false"
        );
        let args = vec![
            "-y".into(),
            "-hide_banner".into(),
            "-loglevel".into(),
            "error".into(),
            "-i".into(),
            decoded_src_path.to_string_lossy().into_owned(),
            "-vn".into(),
            "-af".into(),
            af,
            "-ar".into(),
            "48000".into(),
            "-ac".into(),
            "1".into(),
            "-c:a".into(),
            "pcm_s16le".into(),
            tmp_limited.path().to_string_lossy().into_owned(),
        ];
        run_cmd("ffmpeg", &args)?;

        let limited = read_wav_mono_f32(tmp_limited.path())?;
        let mut trimmed = trim_speech_edges_rms(&limited.samples, limited.sample_rate, 0.020, 0.025);
        if trimmed.is_empty() {
            trimmed = limited.samples;
        }

        // Smooth 12 ms edge fades for seamless transitions
        let sr = limited.sample_rate.max(1);
        let fade_samples = ((0.012 * sr as f32).round() as usize).min(trimmed.len() / 3);
        if fade_samples > 0 {
            let len = trimmed.len();
            for i in 0..fade_samples {
                let g = (i as f32) / (fade_samples as f32);
                trimmed[i] *= g;
                trimmed[len - 1 - i] *= g;
            }
        }

        write_wav_s16le(out_path, &trimmed, sr)?;
        Ok(trimmed.len() as f64 / sr as f64)
    }

    /// Decodes any FFmpeg-supported reaction clip (`.mp3`, `.wav`, `.m4a`, `.ogg`, `.flac`)
    /// into a clean `48 kHz mono pcm_s16le` WAV normalized to target reaction peak/RMS loudness.
    pub fn normalize_uploaded_reaction(
        input_bytes: &[u8],
        ext_hint: &str,
        out_wav_path: &Path,
    ) -> Result<f64, DomainError> {
        if input_bytes.is_empty() {
            return Err(DomainError::Validation(
                "El archivo de audio subido está vacío.".into(),
            ));
        }

        let safe_ext: String = ext_hint
            .trim()
            .trim_start_matches('.')
            .to_ascii_lowercase()
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .take(8)
            .collect();
        let suffix = if safe_ext.is_empty() {
            ".bin".to_string()
        } else {
            format!(".{safe_ext}")
        };

        let tmp_in = TempBuilder::new()
            .prefix("vs_react_in_")
            .suffix(&suffix)
            .tempfile()
            .map_err(|e| DomainError::Io(format!("No se pudo crear archivo temporal: {e}")))?;
        fs::write(tmp_in.path(), input_bytes).map_err(|e| DomainError::Io(e.to_string()))?;

        let kind = Self::infer_reaction_kind(out_wav_path);
        Self::normalize_reaction_to_target(tmp_in.path(), out_wav_path, kind)
    }

    fn concat_wavs(pieces: &[PathBuf], list_path: &Path, dst: &Path) -> Result<(), DomainError> {
        // Fast path: pure-Rust streaming concat for uniform mono pcm_s16le WAVs (zero ffmpeg spawn, 64 KB RAM).
        let mut infos = Vec::with_capacity(pieces.len());
        let mut uniform_sr: Option<u32> = None;
        let mut total_data_bytes: u64 = 0;
        let mut can_stream = !pieces.is_empty();

        for p in pieces {
            match Self::inspect_wav_data_chunk(p) {
                Ok((sr, ch, bits, af, d_off, d_len)) if ch == 1 && bits == 16 && af == 1 => {
                    match uniform_sr {
                        None => uniform_sr = Some(sr),
                        Some(prev) if prev != sr => {
                            can_stream = false;
                            break;
                        }
                        _ => {}
                    }
                    total_data_bytes = total_data_bytes.saturating_add(d_len);
                    infos.push((p, d_off, d_len));
                }
                _ => {
                    can_stream = false;
                    break;
                }
            }
        }

        if can_stream {
            if let (Some(sr), Ok(data_u32)) = (uniform_sr, u32::try_from(total_data_bytes)) {
                let out_file = File::create(dst).map_err(|e| DomainError::Io(e.to_string()))?;
                let mut w = BufWriter::with_capacity(64 * 1024, out_file);
                Self::write_wav_s16le_header(&mut w, sr, data_u32)?;
                let mut buf = vec![0u8; 64 * 1024];
                for (p, d_off, d_len) in infos {
                    let mut src = File::open(p).map_err(|e| DomainError::Io(e.to_string()))?;
                    src.seek(SeekFrom::Start(d_off))
                        .map_err(|e| DomainError::Io(e.to_string()))?;
                    let mut remaining = d_len;
                    while remaining > 0 {
                        let to_read = (remaining as usize).min(buf.len());
                        let n = src
                            .read(&mut buf[..to_read])
                            .map_err(|e| DomainError::Io(e.to_string()))?;
                        if n == 0 {
                            break;
                        }
                        w.write_all(&buf[..n])
                            .map_err(|e| DomainError::Io(e.to_string()))?;
                        remaining -= n as u64;
                    }
                }
                w.flush().map_err(|e| DomainError::Io(e.to_string()))?;
                return Ok(());
            }
        }

        // Fallback to ffmpeg concat demuxer for heterogeneous inputs
        let mut content = String::new();
        for p in pieces {
            let abs = fs::canonicalize(p).unwrap_or_else(|_| p.clone());
            // Strip Windows `\\?\` extended prefix for ffmpeg concat demuxer compatibility
            let raw_str = abs.to_string_lossy();
            let stripped = raw_str.strip_prefix(r"\\?\").unwrap_or(&raw_str);
            let posix = stripped.replace('\\', "/").replace('\'', "'\\''");
            content.push_str(&format!("file '{posix}'\n"));
        }
        fs::write(list_path, content).map_err(|e| DomainError::Io(e.to_string()))?;

        let args = vec![
            "-y".into(),
            "-hide_banner".into(),
            "-loglevel".into(),
            "error".into(),
            "-f".into(),
            "concat".into(),
            "-safe".into(),
            "0".into(),
            "-i".into(),
            list_path.to_string_lossy().into_owned(),
            "-c:a".into(),
            "pcm_s16le".into(),
            dst.to_string_lossy().into_owned(),
        ];
        run_cmd("ffmpeg", &args)?;
        Ok(())
    }

    fn parse_loudnorm_stderr(stderr: &str) -> Result<LoudnormPass, DomainError> {
        let end = stderr
            .rfind('}')
            .ok_or_else(|| DomainError::Adapter(format!("Sin JSON loudnorm en: {stderr}")))?;
        let start = stderr[..=end]
            .rfind('{')
            .ok_or_else(|| DomainError::Adapter("JSON loudnorm malformado".into()))?;
        let block = &stderr[start..=end];
        let parsed: LoudnormJson = serde_json::from_str(block).map_err(|e| {
            DomainError::Adapter(format!("Error parseando loudnorm JSON: {e} ({block})"))
        })?;
        let parse_f = |s: &str, name: &str| -> Result<f32, DomainError> {
            s.trim()
                .parse::<f32>()
                .map_err(|e| DomainError::Adapter(format!("Campo loudnorm '{name}'='{s}': {e}")))
        };
        Ok(LoudnormPass {
            input_i: parse_f(&parsed.input_i, "input_i")?,
            input_tp: parse_f(&parsed.input_tp, "input_tp")?,
            input_lra: parse_f(&parsed.input_lra, "input_lra")?,
            input_thresh: parse_f(&parsed.input_thresh, "input_thresh")?,
            target_offset: parse_f(&parsed.target_offset, "target_offset")?,
        })
    }

    /// Parses `(output_i, output_tp, output_lra)` directly from Pass 2 `loudnorm` JSON stderr,
    /// eliminating the redundant Pass 3 full decode & re-measure (-33% mastering time).
    pub fn parse_loudnorm_pass2_output(stderr: &str) -> Result<(f32, f32, f32), DomainError> {
        let end = stderr
            .rfind('}')
            .ok_or_else(|| DomainError::Adapter("Sin JSON loudnorm en Pass 2".into()))?;
        let start = stderr[..=end]
            .rfind('{')
            .ok_or_else(|| DomainError::Adapter("JSON loudnorm Pass 2 malformado".into()))?;
        let block = &stderr[start..=end];
        let parsed: LoudnormJson = serde_json::from_str(block).map_err(|e| {
            DomainError::Adapter(format!("Error parseando loudnorm Pass 2 JSON: {e}"))
        })?;
        let parse_opt = |opt: &Option<String>, name: &str| -> Result<f32, DomainError> {
            let raw = opt
                .as_deref()
                .ok_or_else(|| DomainError::Adapter(format!("Falta '{name}' en Pass 2")))?;
            let val = raw.trim().parse::<f32>().map_err(|e| {
                DomainError::Adapter(format!("Campo Pass 2 '{name}'='{raw}': {e}"))
            })?;
            if !val.is_finite() {
                return Err(DomainError::Adapter(format!(
                    "Campo Pass 2 '{name}' no finito: {raw}"
                )));
            }
            Ok(val)
        };
        let out_i = parse_opt(&parsed.output_i, "output_i")?;
        let out_tp = parse_opt(&parsed.output_tp, "output_tp")?;
        let out_lra = parse_opt(&parsed.output_lra, "output_lra")?;
        Ok((out_i, out_tp, out_lra))
    }

    fn measure_loudness(
        path: &Path,
        target_i: f32,
        target_tp: f32,
        pre_filter: Option<&str>,
    ) -> Result<LoudnormPass, DomainError> {
        let loudnorm = format!("loudnorm=I={target_i:.2}:TP={target_tp:.2}:LRA=9.0:print_format=json");
        let af = match pre_filter {
            Some(pre) if !pre.is_empty() => format!("{pre},{loudnorm}"),
            _ => loudnorm,
        };
        let args = vec![
            "-hide_banner".into(),
            "-nostats".into(),
            "-i".into(),
            path.to_string_lossy().into_owned(),
            "-af".into(),
            af,
            "-f".into(),
            "null".into(),
            "-".into(),
        ];
        let (_, stderr) = run_cmd("ffmpeg", &args)?;
        Self::parse_loudnorm_stderr(&stderr)
    }

    fn apply_tempo_stretch(
        &self,
        src: &Path,
        dst: &Path,
        ratio: f32,
    ) -> Result<String, DomainError> {
        // Use FFmpeg WSOLA time-domain `atempo` for solo speech & whisper (clean, zero phase-vocoder
        // metallic/hollow artifacts introduced by bare `rubberband=tempo=...`).
        let args = vec![
            "-y".into(),
            "-hide_banner".into(),
            "-loglevel".into(),
            "error".into(),
            "-i".into(),
            src.to_string_lossy().into_owned(),
            "-filter:a".into(),
            format!("atempo={ratio:.5}"),
            "-ar".into(),
            "48000".into(),
            "-ac".into(),
            "1".into(),
            "-c:a".into(),
            "pcm_s16le".into(),
            dst.to_string_lossy().into_owned(),
        ];
        run_cmd("ffmpeg", &args)?;
        Ok("atempo".to_string())
    }
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

fn round2_f32(v: f32) -> f32 {
    (v * 100.0).round() / 100.0
}

fn round1_f32(v: f32) -> f32 {
    (v * 10.0).round() / 10.0
}

impl AudioMasterPort for FfmpegMaster {
    fn has_rubberband(&self) -> bool {
        self.rubberband_ok
    }

    fn master(
        &self,
        req: &MasterRequest,
        aligner: &dyn WordAlignerPort,
    ) -> Result<MasterReport, DomainError> {
        if req.segments.is_empty() {
            return Err(DomainError::Validation(
                "MasterRequest sin segmentos.".into(),
            ));
        }

        let tmp_dir = req.out_dir.join("tmp");
        fs::create_dir_all(&tmp_dir).map_err(|e| DomainError::Io(e.to_string()))?;

        let mut concat_pieces = Vec::new();
        let mut caption_segments = Vec::with_capacity(req.segments.len());
        let mut cursor_sec = 0.0f64;
        let mut speech_seconds = 0.0f64;
        let mut total_words = 0usize;
        let n = req.segments.len();

        // Parallel per-phrase FFmpeg normalization (12ms micro-fades + gain_db + 48kHz mono PCM16)
        // using bounded std::thread::scope (up to 4 concurrent ffmpeg workers).
        let norm_paths: Vec<PathBuf> = (0..n)
            .map(|idx| tmp_dir.join(format!("seg_{:03}_48k.wav", idx + 1)))
            .collect();
        let results: Vec<Mutex<Option<Result<f64, DomainError>>>> =
            (0..n).map(|_| Mutex::new(None)).collect();
        let next_idx = AtomicUsize::new(0);
        let worker_count = n.clamp(1, 4);

        thread::scope(|s| {
            for _ in 0..worker_count {
                let segments = &req.segments;
                let norm_paths_ref = &norm_paths;
                let results_ref = &results;
                let counter = &next_idx;
                s.spawn(move || loop {
                    let idx = counter.fetch_add(1, Ordering::Relaxed);
                    if idx >= segments.len() {
                        break;
                    }
                    let seg = &segments[idx];
                    let res = self.normalize_segment_48k(
                        &seg.wav_path,
                        &norm_paths_ref[idx],
                        seg.gain_db,
                        seg.fade_ms,
                        seg.tempo_factor,
                        seg.intimate_eq,
                        seg.dialogue_eq,
                    );
                    if let Ok(mut slot) = results_ref[idx].lock() {
                        *slot = Some(res);
                    }
                });
            }
        });

        let mut durations = Vec::with_capacity(n);
        for (idx, slot_lock) in results.into_iter().enumerate() {
            let slot = slot_lock
                .into_inner()
                .map_err(|_| DomainError::Adapter("Mutex de normalización envenenado".into()))?;
            let dur = slot.ok_or_else(|| {
                DomainError::Adapter(format!("Faltó resultado de normalización para seg {}", idx + 1))
            })??;
            durations.push(dur);
        }

        for (idx, (seg, norm_path)) in req.segments.iter().zip(norm_paths.into_iter()).enumerate() {
            let dur = durations[idx];
            let seg_seed = 0x517C_C1B7_2722_0A95u64.wrapping_add((idx as u64 + 1) * 7919);

            let (speech_start_sec, piece_path, piece_dur) =
                if let Some(react_src) = seg.pre_reaction_wav.as_deref().filter(|p| p.is_file()) {
                    let kind = Self::infer_reaction_kind(react_src);
                    let (target_peak_db, _) = Self::reaction_target_levels(kind);

                    // Use reaction directly if already 48kHz mono and within ±3 dB of target peak;
                    // otherwise normalize cleanly to target loudness first.
                    let already_ready = read_wav_mono_f32(react_src)
                        .ok()
                        .filter(|w| w.sample_rate == 48_000 && !w.samples.is_empty())
                        .map(|w| {
                            let (pk, _) = Self::measure_peak_and_active_rms_db(
                                &w.samples,
                                w.sample_rate,
                            );
                            (pk - target_peak_db).abs() <= 3.0
                        })
                        .unwrap_or(false);

                    let effective_react = if already_ready {
                        react_src.to_path_buf()
                    } else {
                        let react_norm = tmp_dir.join(format!("react_{:03}_48k.wav", idx + 1));
                        Self::normalize_reaction_to_target(react_src, &react_norm, kind)?;
                        react_norm
                    };

                    let joined_path =
                        tmp_dir.join(format!("seg_{:03}_with_react.wav", idx + 1));
                    let (joined_dur, speech_offset) = Self::join_reaction_with_segment(
                        &effective_react,
                        &norm_path,
                        &joined_path,
                        kind,
                        seg_seed,
                    )?;
                    let speech_start = cursor_sec + speech_offset;
                    (speech_start, joined_path, joined_dur)
                } else {
                    (cursor_sec, norm_path.clone(), dur)
                };

            let words_ts = aligner.align_segment(
                &norm_path,
                &seg.text,
                &seg.emphasis_words,
                speech_start_sec,
            )?;

            total_words += count_words(&seg.text);
            speech_seconds += dur;

            caption_segments.push(CaptionSegment {
                id: seg.id,
                start: round4(speech_start_sec),
                end: round4(speech_start_sec + dur),
                duration: round4(dur),
                text: seg.text.clone(),
                emotion: seg.emotion,
                pace: seg.pace,
                whisper: seg.whisper,
                emphasis_words: seg.emphasis_words.clone(),
                speaker: seg.speaker.clone(),
                voice_id: seg.voice_id.clone(),
                words: words_ts,
            });

            concat_pieces.push(piece_path);
            cursor_sec += piece_dur;

            if idx + 1 < n {
                let next_has_react = req.segments[idx + 1]
                    .pre_reaction_wav
                    .as_deref()
                    .is_some_and(|p| p.is_file());
                let eff_pause_ms = Self::effective_pause_after_ms(
                    seg.pause_after_ms,
                    seg.has_explicit_pause,
                    next_has_react,
                );
                if eff_pause_ms > 0 {
                    let gap_path = tmp_dir.join(format!("gap_{:03}_{}ms.wav", idx + 1, eff_pause_ms));
                    let gap_seed = 0xA24B_AED4_963E_E407u64.wrapping_add((idx as u64 + 1) * 104_729);
                    Self::write_room_tone_48k(&gap_path, eff_pause_ms, gap_seed)?;
                    concat_pieces.push(gap_path);
                    cursor_sec += (eff_pause_ms as f64) / 1000.0;
                }
            }
        }

        let raw_path = req.out_dir.join("narration_raw.wav");
        let list_file = tmp_dir.join("concat_list.txt");
        Self::concat_wavs(&concat_pieces, &list_file, &raw_path)?;

        let mut total_seconds = Self::probe_duration(&raw_path)?;
        if total_seconds <= 0.0 {
            return Err(DomainError::Adapter(
                "El audio concatenado tiene duración 0s".into(),
            ));
        }

        let lo = req.target_wpm[0].min(req.target_wpm[1]);
        let hi = req.target_wpm[0].max(req.target_wpm[1]);
        let calc_wpm = |secs: f64| -> f32 {
            if secs > 0.0 {
                round1_f32((total_words as f64 / (secs / 60.0)) as f32)
            } else {
                0.0
            }
        };

        let initial_total_wpm = calc_wpm(total_seconds);
        let initial_in_range = initial_total_wpm >= lo && initial_total_wpm <= hi;

        let mut source_for_loudnorm = raw_path.clone();
        let mut fit_ratio = 1.0f32;
        let mut fit_filter = None;
        let mut fit_note = None;

        if let Some(explicit_tempo) = req.tempo_override {
            let clamped = (explicit_tempo as f32).clamp(0.75, 1.25);
            if (clamped - 1.0).abs() >= 0.01 {
                let fitted_path = req.out_dir.join("narration_fitted.wav");
                let used_filter = self.apply_tempo_stretch(&raw_path, &fitted_path, clamped)?;
                source_for_loudnorm = fitted_path.clone();
                fit_ratio = round2_f32(clamped);
                total_seconds = Self::probe_duration(&fitted_path)?;
                speech_seconds /= clamped as f64;
                let time_scale = 1.0 / (clamped as f64);

                for cseg in &mut caption_segments {
                    cseg.start = round4(cseg.start * time_scale);
                    cseg.end = round4(cseg.end * time_scale);
                    cseg.duration = round4(cseg.duration * time_scale);
                    for w in &mut cseg.words {
                        w.start = round4(w.start * time_scale);
                        w.end = round4(w.end * time_scale);
                    }
                }
                fit_note = Some(format!(
                    "{used_filter} tempo={clamped:.2}x aplicado por control de velocidad"
                ));
                fit_filter = Some(used_filter);
            }
        } else if req.fit_wpm && !initial_in_range && total_words > 0 {
            let target_mid = ((lo + hi) / 2.0) as f64;
            let desired_total = (total_words as f64) / (target_mid / 60.0);
            let raw_ratio = if desired_total > 0.0 {
                (total_seconds / desired_total) as f32
            } else {
                1.0
            };
            let clamped = raw_ratio.clamp(0.90, 1.12);
            if (clamped - 1.0).abs() >= 0.015 {
                let fitted_path = req.out_dir.join("narration_fitted.wav");
                let used_filter = self.apply_tempo_stretch(&raw_path, &fitted_path, clamped)?;
                source_for_loudnorm = fitted_path.clone();
                fit_ratio = round2_f32(clamped);
                total_seconds = Self::probe_duration(&fitted_path)?;
                speech_seconds /= clamped as f64;
                let time_scale = 1.0 / (clamped as f64);

                for cseg in &mut caption_segments {
                    cseg.start = round4(cseg.start * time_scale);
                    cseg.end = round4(cseg.end * time_scale);
                    cseg.duration = round4(cseg.duration * time_scale);
                    for w in &mut cseg.words {
                        w.start = round4(w.start * time_scale);
                        w.end = round4(w.end * time_scale);
                    }
                }
                fit_note = Some(format!(
                    "{used_filter} tempo={clamped:.3} aplicado hacia objetivo {:.0} WPM",
                    target_mid
                ));
                fit_filter = Some(used_filter);
            }
        }

        let narration_path = req.out_dir.join("narration.wav");
        let (before_lufs, pass3) = if req.master_enabled {
            // Clean studio-master voice polish (85 Hz highpass removes sub-bass mud + gentle
            // presence/air lift matching 44.1 kHz studio masters) followed by 2-Pass Linear EBU R128
            // Loudnorm with LRA=9.0 to preserve natural storytelling dynamics (no bus crushing).
            const VOICE_POLISH_PRE: &str = "highpass=f=85:poles=2,equalizer=f=3200:t=q:w=1.2:g=1.2,highshelf=f=7000:g=1.5";
            let pass1 = Self::measure_loudness(
                &source_for_loudnorm,
                req.target_lufs,
                req.target_true_peak_db,
                Some(VOICE_POLISH_PRE),
            )?;
            if !pass1.input_i.is_finite() || pass1.input_i <= -70.0 {
                return Err(DomainError::Adapter(
                    "El audio de entrada es silencioso (<= -70 LUFS); no se puede masterizar."
                        .into(),
                ));
            }

            let pass2_filter = format!(
                "{VOICE_POLISH_PRE},loudnorm=I={:.2}:TP={:.2}:LRA=9.0:measured_I={:.3}:measured_TP={:.3}:measured_LRA={:.3}:measured_thresh={:.3}:offset={:.3}:linear=true:print_format=json",
                req.target_lufs,
                req.target_true_peak_db,
                pass1.input_i,
                pass1.input_tp,
                pass1.input_lra,
                pass1.input_thresh,
                pass1.target_offset
            );
            let pass2_args = vec![
                "-y".into(),
                "-hide_banner".into(),
                "-nostats".into(),
                "-i".into(),
                source_for_loudnorm.to_string_lossy().into_owned(),
                "-af".into(),
                pass2_filter,
                "-ar".into(),
                "48000".into(),
                "-ac".into(),
                "1".into(),
                "-c:a".into(),
                "pcm_s16le".into(),
                narration_path.to_string_lossy().into_owned(),
            ];
            let (_, pass2_stderr) = run_cmd("ffmpeg", &pass2_args)?;

            let verified = match Self::parse_loudnorm_pass2_output(&pass2_stderr) {
                Ok((out_i, out_tp, out_lra)) => LoudnormPass {
                    input_i: out_i,
                    input_tp: out_tp,
                    input_lra: out_lra,
                    input_thresh: 0.0,
                    target_offset: 0.0,
                },
                Err(_) => Self::measure_loudness(
                    &narration_path,
                    req.target_lufs,
                    req.target_true_peak_db,
                    None,
                )?,
            };
            (pass1.input_i, verified)
        } else {
            fs::copy(&source_for_loudnorm, &narration_path)
                .map_err(|e| DomainError::Io(e.to_string()))?;
            let measured = Self::measure_loudness(
                &narration_path,
                req.target_lufs,
                req.target_true_peak_db,
                None,
            )?;
            (measured.input_i, measured)
        };

        let loudness_pass = if req.master_enabled {
            (pass3.input_i - req.target_lufs).abs() <= 0.65
                && pass3.input_tp <= req.target_true_peak_db + 0.20
        } else {
            true
        };

        let final_total_wpm = calc_wpm(total_seconds);
        let final_speech_wpm = calc_wpm(speech_seconds);

        let wpm = WpmMetrics {
            total: final_total_wpm,
            speech: final_speech_wpm,
            initial_total: initial_total_wpm,
            target: [lo, hi],
            in_range: final_total_wpm >= lo && final_total_wpm <= hi,
            speech_in_range: final_speech_wpm >= lo && final_speech_wpm <= hi,
            fit_ratio,
            fit_filter,
            fit_note,
        };

        let loudness = LoudnessMetrics {
            target_lufs: req.target_lufs,
            target_true_peak_db: req.target_true_peak_db,
            before_lufs: round2_f32(before_lufs),
            measured_lufs: round2_f32(pass3.input_i),
            measured_true_peak_db: round2_f32(pass3.input_tp),
            measured_lra: round2_f32(pass3.input_lra),
            pass: loudness_pass,
        };

        let captions = CaptionsDoc {
            title: req.title.clone(),
            language: req.language.clone(),
            duration: round4(total_seconds),
            source: "vs-studio-karaoke".to_string(),
            segments: caption_segments,
        };

        let captions_path = req.out_dir.join("captions.json");
        let captions_json = serde_json::to_string_pretty(&captions)
            .map_err(|e| DomainError::Adapter(e.to_string()))?;
        fs::write(&captions_path, format!("{captions_json}\n"))
            .map_err(|e| DomainError::Io(e.to_string()))?;

        let report_path = req.out_dir.join("report.json");
        let report = MasterReport {
            title: req.title.clone(),
            language: req.language.clone(),
            words: total_words,
            segments_count: n,
            duration_seconds: round4(total_seconds),
            speech_seconds: round4(speech_seconds),
            wpm,
            loudness,
            narration_path,
            raw_path,
            captions_path,
            report_path: report_path.clone(),
            captions,
        };

        let report_json = serde_json::to_string_pretty(&report)
            .map_err(|e| DomainError::Adapter(e.to_string()))?;
        fs::write(&report_path, format!("{report_json}\n"))
            .map_err(|e| DomainError::Io(e.to_string()))?;

        // Clean temporary intermediate files after mastering succeeds (preserves narration.wav,
        // captions.json, report.json, and segments/ for re-roll while eliminating ~2x disk bloat)
        let _ = fs::remove_dir_all(&tmp_dir);
        let _ = fs::remove_file(&report.raw_path);
        let fitted_cleanup = req.out_dir.join("narration_fitted.wav");
        if fitted_cleanup.is_file() {
            let _ = fs::remove_file(&fitted_cleanup);
        }

        Ok(report)
    }
}
