use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crate::error::DomainError;

/// -50 dBFS linear amplitude threshold (`10^(-50 / 20) ≈ 0.0031622776`).
pub const SILENCE_GATE_50DBFS: f32 = 0.003_162_277_6;

#[derive(Debug, Clone, PartialEq)]
pub struct DecodedWav {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

pub fn read_wav_mono_f32(path: &Path) -> Result<DecodedWav, DomainError> {
    let bytes = fs::read(path)
        .map_err(|e| DomainError::Io(format!("No se pudo leer WAV {}: {e}", path.display())))?;
    decode_wav_bytes_mono_f32(&bytes)
}

/// Fast pure-Rust RIFF/WAVE header duration reader (reads only header chunks, zero external spawns).
pub fn wav_duration_seconds(path: &Path) -> Result<f64, DomainError> {
    let mut f = File::open(path)
        .map_err(|e| DomainError::Io(format!("No se pudo abrir WAV {}: {e}", path.display())))?;
    let file_len = f
        .metadata()
        .map_err(|e| DomainError::Io(format!("No se pudo leer metadata WAV {}: {e}", path.display())))?
        .len();
    if file_len < 44 {
        return Err(DomainError::Wav(
            "Encabezado RIFF/WAVE inválido o truncado".into(),
        ));
    }

    let mut riff_hdr = [0u8; 12];
    f.read_exact(&mut riff_hdr)
        .map_err(|e| DomainError::Wav(format!("Error leyendo header RIFF: {e}")))?;
    if &riff_hdr[0..4] != b"RIFF" || &riff_hdr[8..12] != b"WAVE" {
        return Err(DomainError::Wav(
            "Encabezado RIFF/WAVE inválido o truncado".into(),
        ));
    }

    let mut pos: u64 = 12;
    let mut channels: u16 = 0;
    let mut sample_rate: u32 = 0;
    let mut byte_rate: u32 = 0;
    let mut block_align: u16 = 0;
    let mut got_fmt = false;
    let mut data_bytes: Option<u64> = None;

    while pos + 8 <= file_len {
        let mut chdr = [0u8; 8];
        if f.read_exact(&mut chdr).is_err() {
            break;
        }
        let chunk_id = &chdr[0..4];
        let chunk_size = u32::from_le_bytes([chdr[4], chdr[5], chdr[6], chdr[7]]) as u64;
        let body_start = pos + 8;

        if chunk_id == b"fmt " {
            if chunk_size < 16 {
                return Err(DomainError::Wav("Chunk fmt truncado".into()));
            }
            let mut fmt_buf = [0u8; 16];
            f.read_exact(&mut fmt_buf)
                .map_err(|e| DomainError::Wav(format!("Error leyendo chunk fmt: {e}")))?;
            channels = u16::from_le_bytes([fmt_buf[2], fmt_buf[3]]);
            sample_rate = u32::from_le_bytes([fmt_buf[4], fmt_buf[5], fmt_buf[6], fmt_buf[7]]);
            byte_rate = u32::from_le_bytes([fmt_buf[8], fmt_buf[9], fmt_buf[10], fmt_buf[11]]);
            block_align = u16::from_le_bytes([fmt_buf[12], fmt_buf[13]]);
            got_fmt = true;

            let padded = chunk_size + (chunk_size % 2);
            pos = body_start.saturating_add(padded);
            if data_bytes.is_some() {
                break;
            }
            if pos < file_len {
                f.seek(SeekFrom::Start(pos))
                    .map_err(|e| DomainError::Wav(format!("Error buscando chunk WAV: {e}")))?;
            }
        } else if chunk_id == b"data" {
            let remaining = file_len.saturating_sub(body_start);
            let actual_data = if chunk_size == 0xFFFF_FFFF || chunk_size > remaining {
                remaining
            } else {
                chunk_size
            };
            data_bytes = Some(actual_data);
            if got_fmt {
                break;
            }
            let padded = chunk_size + (chunk_size % 2);
            pos = body_start.saturating_add(padded);
            if pos < file_len {
                f.seek(SeekFrom::Start(pos))
                    .map_err(|e| DomainError::Wav(format!("Error buscando chunk WAV: {e}")))?;
            }
        } else {
            let padded = chunk_size + (chunk_size % 2);
            pos = body_start.saturating_add(padded);
            if pos < file_len {
                f.seek(SeekFrom::Start(pos))
                    .map_err(|e| DomainError::Wav(format!("Error buscando chunk WAV: {e}")))?;
            }
        }
    }

    if !got_fmt {
        return Err(DomainError::Wav("Falta chunk fmt".into()));
    }
    let data_len = data_bytes.ok_or_else(|| DomainError::Wav("Falta chunk data".into()))?;
    if channels == 0 || sample_rate == 0 {
        return Err(DomainError::Wav("Canales o sample_rate en 0".into()));
    }

    let bytes_per_sec = if block_align > 0 {
        (sample_rate as u64).saturating_mul(block_align as u64)
    } else {
        byte_rate as u64
    };
    if bytes_per_sec == 0 {
        return Err(DomainError::Wav("byte_rate/block_align en 0".into()));
    }

    Ok((data_len as f64) / (bytes_per_sec as f64))
}

pub fn decode_wav_bytes_mono_f32(bytes: &[u8]) -> Result<DecodedWav, DomainError> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(DomainError::Wav(
            "Encabezado RIFF/WAVE inválido o truncado".into(),
        ));
    }

    let mut cursor = 12usize;
    let mut format_tag: Option<u16> = None;
    let mut channels: u16 = 0;
    let mut sample_rate: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut data_slice: Option<&[u8]> = None;

    while cursor + 8 <= bytes.len() {
        let chunk_id = &bytes[cursor..cursor + 4];
        let chunk_size = u32::from_le_bytes(
            bytes[cursor + 4..cursor + 8]
                .try_into()
                .map_err(|_| DomainError::Wav("Chunk size inválido".into()))?,
        ) as usize;
        let body_start = cursor + 8;
        let body_end = body_start.saturating_add(chunk_size).min(bytes.len());
        let body = &bytes[body_start..body_end];

        if chunk_id == b"fmt " {
            if body.len() < 16 {
                return Err(DomainError::Wav("Chunk fmt truncado".into()));
            }
            let mut tag = u16::from_le_bytes([body[0], body[1]]);
            channels = u16::from_le_bytes([body[2], body[3]]);
            sample_rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
            bits_per_sample = u16::from_le_bytes([body[14], body[15]]);
            if tag == 0xFFFE && body.len() >= 26 {
                tag = u16::from_le_bytes([body[24], body[25]]);
            }
            format_tag = Some(tag);
        } else if chunk_id == b"data" {
            data_slice = Some(body);
            if format_tag.is_some() {
                break;
            }
        }

        let padded = chunk_size + (chunk_size % 2);
        cursor = body_start.saturating_add(padded);
    }

    let tag = format_tag.ok_or_else(|| DomainError::Wav("Falta chunk fmt".into()))?;
    let data = data_slice.ok_or_else(|| DomainError::Wav("Falta chunk data".into()))?;
    if channels == 0 || sample_rate == 0 {
        return Err(DomainError::Wav("Canales o sample_rate en 0".into()));
    }

    let ch = channels as usize;
    let samples = match (tag, bits_per_sample) {
        (1, 16) => {
            let frame_bytes = 2 * ch;
            let frames = data.len() / frame_bytes;
            let mut out = Vec::with_capacity(frames);
            for f in 0..frames {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let off = f * frame_bytes + c * 2;
                    let s = i16::from_le_bytes([data[off], data[off + 1]]);
                    acc += (s as f32) / 32768.0;
                }
                out.push((acc / ch as f32).clamp(-1.0, 1.0));
            }
            out
        }
        (1, 24) => {
            let frame_bytes = 3 * ch;
            let frames = data.len() / frame_bytes;
            let mut out = Vec::with_capacity(frames);
            for f in 0..frames {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let off = f * frame_bytes + c * 3;
                    let raw = ((data[off + 2] as i32) << 24
                        | (data[off + 1] as i32) << 16
                        | (data[off] as i32) << 8)
                        >> 8;
                    acc += (raw as f32) / 8_388_608.0;
                }
                out.push((acc / ch as f32).clamp(-1.0, 1.0));
            }
            out
        }
        (3, 32) => {
            let frame_bytes = 4 * ch;
            let frames = data.len() / frame_bytes;
            let mut out = Vec::with_capacity(frames);
            for f in 0..frames {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let off = f * frame_bytes + c * 4;
                    let v = f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
                    acc += if v.is_finite() { v } else { 0.0 };
                }
                out.push((acc / ch as f32).clamp(-1.0, 1.0));
            }
            out
        }
        _ => {
            return Err(DomainError::Wav(format!(
                "Formato WAV no soportado (tag={tag}, bits={bits_per_sample}); se espera pcm_s16le o pcm_f32le"
            )));
        }
    };

    Ok(DecodedWav {
        samples,
        sample_rate,
    })
}

pub fn encode_wav_s16le(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let byte_rate = sample_rate * 2;
    let mut buf = Vec::with_capacity(44 + samples.len() * 2);

    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&1u16.to_le_bytes()); // Mono
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes()); // block_align
    buf.extend_from_slice(&16u16.to_le_bytes()); // bits_per_sample
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());

    for &s in samples {
        let clean = if s.is_finite() {
            s.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let pcm = (clean * 32767.0).round() as i16;
        buf.extend_from_slice(&pcm.to_le_bytes());
    }
    buf
}

pub fn encode_wav_f32le(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let data_bytes = (samples.len() * 4) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let byte_rate = sample_rate * 4;
    let mut buf = Vec::with_capacity(44 + samples.len() * 4);

    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&3u16.to_le_bytes()); // IEEE float
    buf.extend_from_slice(&1u16.to_le_bytes()); // Mono
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&4u16.to_le_bytes()); // block_align
    buf.extend_from_slice(&32u16.to_le_bytes()); // bits_per_sample
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());

    for &s in samples {
        let clean = if s.is_finite() {
            s.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        buf.extend_from_slice(&clean.to_le_bytes());
    }
    buf
}

pub fn write_wav_s16le(path: &Path, samples: &[f32], sample_rate: u32) -> Result<(), DomainError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| DomainError::Io(e.to_string()))?;
    }
    fs::write(path, encode_wav_s16le(samples, sample_rate))
        .map_err(|e| DomainError::Io(format!("No se pudo escribir {}: {e}", path.display())))
}

pub fn write_wav_f32le(path: &Path, samples: &[f32], sample_rate: u32) -> Result<(), DomainError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| DomainError::Io(e.to_string()))?;
    }
    fs::write(path, encode_wav_f32le(samples, sample_rate))
        .map_err(|e| DomainError::Io(format!("No se pudo escribir {}: {e}", path.display())))
}

/// Trims leading & trailing silence using 20 ms RMS frames with dynamic floor:
/// - `peak_rms_db <= -55 dBFS` -> silent clip, returned unchanged.
/// - `floor_db = (peak_rms_db - 38.0).clamp(-48.0, -32.0)` (immune to single-sample `-50 dB` clicks!).
/// - Anchors `first_voiced` & `last_voiced` only on 2 consecutive voiced frames or 1 strong frame (`>= floor_db + 6.0 dB`).
/// - Applies a 5 ms linear fade ramp at the very start & end to guarantee zero clicks.
pub fn trim_speech_edges_rms(
    samples: &[f32],
    sample_rate: u32,
    lead_pad_s: f32,
    tail_pad_s: f32,
) -> Vec<f32> {
    if samples.is_empty() || sample_rate == 0 {
        return samples.to_vec();
    }

    let win = ((sample_rate as usize) / 50).max(1); // 20 ms RMS window
    let mut frame_dbs: Vec<f32> = Vec::with_capacity(samples.len().div_ceil(win));
    let mut peak_rms_db = -240.0f32;

    for chunk in samples.chunks(win) {
        let mut sum_sq = 0.0f64;
        for &s in chunk {
            let clean = if s.is_finite() { s as f64 } else { 0.0 };
            sum_sq += clean * clean;
        }
        let rms = (sum_sq / (chunk.len().max(1) as f64)).sqrt() as f32;
        let db = if rms > 1e-12 {
            20.0 * rms.log10()
        } else {
            -240.0
        };
        if db > peak_rms_db {
            peak_rms_db = db;
        }
        frame_dbs.push(db);
    }

    if peak_rms_db <= -55.0 || frame_dbs.is_empty() {
        return samples.to_vec();
    }

    let floor_db = (peak_rms_db - 38.0).clamp(-48.0, -32.0);
    let strong_db = floor_db + 6.0;
    let n_frames = frame_dbs.len();

    let is_voiced = |idx: usize| frame_dbs[idx] >= floor_db;
    let is_strong = |idx: usize| frame_dbs[idx] >= strong_db;

    let first_voiced = (0..n_frames)
        .find(|&f| is_strong(f) || (is_voiced(f) && f + 1 < n_frames && is_voiced(f + 1)));
    let last_voiced = (0..n_frames)
        .rev()
        .find(|&f| is_strong(f) || (is_voiced(f) && f > 0 && is_voiced(f - 1)));

    let (Some(first_f), Some(last_f)) = (first_voiced, last_voiced) else {
        return samples.to_vec();
    };
    if first_f > last_f {
        return samples.to_vec();
    }

    let first_voiced_sample = first_f.saturating_mul(win);
    let last_voiced_end = (last_f + 1).saturating_mul(win).min(samples.len());
    let lead_pad_samples = (lead_pad_s.max(0.0) * sample_rate as f32).round() as usize;
    let tail_pad_samples = (tail_pad_s.max(0.0) * sample_rate as f32).round() as usize;

    let start = first_voiced_sample.saturating_sub(lead_pad_samples);
    let end = last_voiced_end
        .saturating_add(tail_pad_samples)
        .min(samples.len());

    let mut out = samples[start..end].to_vec();

    // 5 ms linear ramp at both edges to guarantee zero clicks
    let ramp = ((0.005 * sample_rate as f32).round() as usize).min(out.len() / 2);
    if ramp > 0 {
        let len = out.len();
        for i in 0..ramp {
            let g = (i as f32) / (ramp as f32);
            out[i] *= g;
            out[len - 1 - i] *= g;
        }
    }

    out
}

/// Trims leading & trailing silence using 20 ms RMS detection with `0.03s` edge pad
/// and caps at `30.0s`. Returns `(trimmed_samples, was_capped_at_30s)`.
pub fn trim_reference_samples(samples: &[f32], sample_rate: u32) -> (Vec<f32>, bool) {
    if samples.is_empty() || sample_rate == 0 {
        return (Vec::new(), false);
    }
    let max_30s = (30usize).saturating_mul(sample_rate as usize);
    let trimmed = trim_speech_edges_rms(samples, sample_rate, 0.030, 0.030);

    if trimmed.len() > max_30s {
        (trimmed[..max_30s].to_vec(), true)
    } else {
        (trimmed, false)
    }
}

/// Trims trailing silence using clip-relative speech floor:
/// `floor_db = (peak_db - 45.0).clamp(-70.0, -55.0)`, keeping `last_voiced + 0.30s`.
pub fn trim_trailing_silence(samples: &[f32], sample_rate: u32) -> Vec<f32> {
    if samples.is_empty() || sample_rate == 0 {
        return Vec::new();
    }
    let peak = samples
        .iter()
        .copied()
        .filter(|s| s.is_finite())
        .map(f32::abs)
        .fold(0.0f32, f32::max);

    if peak <= SILENCE_GATE_50DBFS {
        return samples.to_vec();
    }

    let peak_db = 20.0 * peak.log10();
    let floor_db = (peak_db - 45.0).clamp(-70.0, -55.0);
    let floor_amp = 10.0_f32.powf(floor_db / 20.0);

    let Some(last_voiced) = samples
        .iter()
        .rposition(|s| s.is_finite() && s.abs() > floor_amp)
    else {
        return samples.to_vec();
    };

    let tail_pad = (0.30 * sample_rate as f32).round() as usize;
    let keep_end = (last_voiced + 1 + tail_pad).min(samples.len());
    samples[..keep_end].to_vec()
}
