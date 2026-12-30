use std::env;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct StudioPaths {
    pub studio_root: PathBuf,
    pub playbooks_dir: PathBuf,
    pub refs_dir: PathBuf,
    pub data_dir: PathBuf,
    pub models_dir: PathBuf,
    pub studio_db_path: PathBuf,
    pub projects_dir: PathBuf,
    pub legacy_omnivoice_db_path: PathBuf,
    pub legacy_voices_dir: PathBuf,
    pub voices_starter_dir: PathBuf,
    pub voices_packs_dir: PathBuf,
    pub qwen3_python: PathBuf,
    pub qwen3_worker_script: PathBuf,
    pub qwen3_lora_trainer_script: PathBuf,
    pub qwen3_voice_design_script: PathBuf,
    pub qwen3_snapshot_dir: Option<PathBuf>,
    pub qwen3_voice_design_snapshot_dir: Option<PathBuf>,
    pub voxcpm2_python: PathBuf,
    pub voxcpm2_sidecar_script: PathBuf,
    pub voxcpm2_fast_worker_active: bool,
    pub voxcpm2_snapshot_dir: Option<PathBuf>,
    pub runtime_python: PathBuf,
    pub whisper_cache_dirs: Vec<PathBuf>,
}

fn find_qwen3_snapshot(models_dir: &Path) -> Option<PathBuf> {
    if let Ok(explicit) = env::var("QWEN3_TTS_MODEL") {
        let p = PathBuf::from(explicit);
        if p.is_dir() {
            return Some(p);
        }
    }

    let mut search_roots = vec![models_dir.to_path_buf()];
    if let Ok(user_profile) = env::var("USERPROFILE").or_else(|_| env::var("HOME")) {
        let hf_hub = PathBuf::from(user_profile)
            .join(".cache")
            .join("huggingface")
            .join("hub");
        if !search_roots.contains(&hf_hub) {
            search_roots.push(hf_hub);
        }
    }

    for root in search_roots {
        let snaps_root = root
            .join("models--Qwen--Qwen3-TTS-12Hz-1.7B-Base")
            .join("snapshots");
        let Ok(entries) = fs::read_dir(snaps_root) else {
            continue;
        };
        let mut dirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        dirs.sort();
        for dir in dirs {
            if !dir.is_dir() {
                continue;
            }
            let has_cfg = dir.join("config.json").is_file();
            let has_weights =
                dir.join("model.safetensors").is_file() || dir.join("pytorch_model.bin").is_file();
            if has_cfg && has_weights {
                return Some(dir);
            }
        }
    }
    None
}

fn find_qwen3_voice_design_snapshot(models_dir: &Path) -> Option<PathBuf> {
    if let Ok(explicit) = env::var("QWEN3_VOICE_DESIGN_MODEL") {
        let p = PathBuf::from(explicit);
        if p.is_dir() {
            return Some(p);
        }
    }

    let mut search_roots = vec![models_dir.to_path_buf()];
    if let Ok(user_profile) = env::var("USERPROFILE").or_else(|_| env::var("HOME")) {
        let hf_hub = PathBuf::from(user_profile)
            .join(".cache")
            .join("huggingface")
            .join("hub");
        if !search_roots.contains(&hf_hub) {
            search_roots.push(hf_hub);
        }
    }

    for root in search_roots {
        let snaps_root = root
            .join("models--Qwen--Qwen3-TTS-12Hz-1.7B-VoiceDesign")
            .join("snapshots");
        let Ok(entries) = fs::read_dir(snaps_root) else {
            continue;
        };
        let mut dirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        dirs.sort();
        for dir in dirs {
            if !dir.is_dir() {
                continue;
            }
            let has_cfg = dir.join("config.json").is_file();
            let has_weights =
                dir.join("model.safetensors").is_file() || dir.join("pytorch_model.bin").is_file();
            if has_cfg && has_weights {
                return Some(dir);
            }
        }
    }
    None
}

fn find_voxcpm2_snapshot(models_dir: &Path) -> Option<PathBuf> {
    if let Ok(explicit) = env::var("OMNIVOICE_VOXCPM_MODEL") {
        let p = PathBuf::from(explicit);
        if p.is_dir() {
            return Some(p);
        }
    }

    let mut search_roots = vec![models_dir.to_path_buf()];
    if let Ok(user_profile) = env::var("USERPROFILE").or_else(|_| env::var("HOME")) {
        let hf_hub = PathBuf::from(user_profile)
            .join(".cache")
            .join("huggingface")
            .join("hub");
        if !search_roots.contains(&hf_hub) {
            search_roots.push(hf_hub);
        }
    }

    for root in search_roots {
        let snaps_root = root
            .join("models--openbmb--VoxCPM2")
            .join("snapshots");
        let Ok(entries) = fs::read_dir(snaps_root) else {
            continue;
        };
        let mut dirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        dirs.sort();
        for dir in dirs {
            if !dir.is_dir() {
                continue;
            }
            let has_cfg = dir.join("config.json").is_file();
            let has_tok =
                dir.join("tokenizer.json").is_file() || dir.join("tokenizer.model").is_file();
            let has_weights =
                dir.join("model.safetensors").is_file() || dir.join("pytorch_model.bin").is_file();
            let has_vae =
                dir.join("audiovae.safetensors").is_file() || dir.join("audiovae.pth").is_file();
            if has_cfg && has_tok && has_weights && has_vae {
                return Some(dir);
            }
        }
    }
    None
}

fn find_voxcpm2_python(studio_root: &Path, data_dir: &Path) -> PathBuf {
    if let Ok(explicit) = env::var("VOXCPM2_PYTHON") {
        let p = PathBuf::from(explicit);
        if !p.as_os_str().is_empty() && p.is_file() {
            return p;
        }
    }

    let canonical = data_dir
        .join("engines")
        .join("voxcpm2")
        .join("voxcpm2")
        .join(".venv")
        .join("Scripts")
        .join("python.exe");
    if canonical.is_file() {
        return canonical;
    }

    let alt_local = data_dir
        .join("engines")
        .join("voxcpm2")
        .join(".venv")
        .join("Scripts")
        .join("python.exe");
    if alt_local.is_file() {
        return alt_local;
    }

    if let Some(parent) = studio_root.parent() {
        let sibling = parent
            .join("VoxCPM")
            .join(".venv")
            .join("Scripts")
            .join("python.exe");
        if sibling.is_file() {
            return sibling;
        }
    }

    canonical
}

impl StudioPaths {
    pub fn discover_from_exe_dir(exe_dir: Option<&Path>) -> PathBuf {
        if let Ok(explicit) = env::var("VOICESTUDIOS_ROOT") {
            let p = PathBuf::from(explicit);
            if !p.as_os_str().is_empty() {
                return p;
            }
        }
        if let Some(start) = exe_dir {
            for ancestor in start.ancestors().take(4) {
                if ancestor.join("data").is_dir()
                    && ancestor.join("director").join("playbooks").is_dir()
                {
                    return ancestor.to_path_buf();
                }
            }
        }
        env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
    }

    pub fn discover() -> Self {
        let exe_dir = env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf));
        let root = Self::discover_from_exe_dir(exe_dir.as_deref());
        Self::from_root(root)
    }

    pub fn from_root(studio_root: PathBuf) -> Self {
        let playbooks_dir = studio_root.join("director").join("playbooks");
        let refs_dir = studio_root.join("director").join("refs");
        let data_dir = studio_root.join("data");
        let models_dir = studio_root.join("models");
        let studio_db_path = data_dir.join("studio.db");
        let projects_dir = data_dir.join("studio_projects");
        let legacy_omnivoice_db_path = data_dir.join("omnivoice.db");
        let legacy_voices_dir = data_dir.join("voices");
        let voices_starter_dir = data_dir.join("voices_starter");
        let voices_packs_dir = data_dir.join("voices_packs");

        let qwen3_python = data_dir
            .join("engines")
            .join("qwen3_tts")
            .join(".venv")
            .join("Scripts")
            .join("python.exe");
        let qwen3_worker_script = studio_root.join("workers").join("qwen3_tts_worker.py");
        let qwen3_lora_trainer_script = studio_root.join("workers").join("qwen3_lora_trainer.py");
        let qwen3_voice_design_script = studio_root.join("workers").join("qwen3_voice_design.py");
        let qwen3_snapshot_dir = find_qwen3_snapshot(&models_dir);
        let qwen3_voice_design_snapshot_dir = find_qwen3_voice_design_snapshot(&models_dir);

        let voxcpm2_python = find_voxcpm2_python(&studio_root, &data_dir);
        let fast_worker_script = studio_root
            .join("workers")
            .join("voxcpm2_fast_worker.py");
        let legacy_sidecar_script = studio_root
            .join("runtime")
            .join("project")
            .join("backend")
            .join("engines")
            .join("voxcpm2_subprocess")
            .join("main.py");
        let (voxcpm2_sidecar_script, voxcpm2_fast_worker_active) =
            if fast_worker_script.is_file() {
                (fast_worker_script, true)
            } else {
                (legacy_sidecar_script, false)
            };
        let voxcpm2_snapshot_dir = find_voxcpm2_snapshot(&models_dir);
        let legacy_runtime_python = studio_root
            .join("runtime")
            .join("project")
            .join(".venv")
            .join("Scripts")
            .join("python.exe");
        let runtime_python = if qwen3_python.is_file() {
            qwen3_python.clone()
        } else {
            legacy_runtime_python
        };

        let mut whisper_cache_dirs = vec![models_dir.clone()];
        if let Ok(user_profile) = env::var("USERPROFILE").or_else(|_| env::var("HOME")) {
            let hf_hub = PathBuf::from(user_profile)
                .join(".cache")
                .join("huggingface")
                .join("hub");
            if !whisper_cache_dirs.contains(&hf_hub) {
                whisper_cache_dirs.push(hf_hub);
            }
        }

        Self {
            studio_root,
            playbooks_dir,
            refs_dir,
            data_dir,
            models_dir,
            studio_db_path,
            projects_dir,
            legacy_omnivoice_db_path,
            legacy_voices_dir,
            voices_starter_dir,
            voices_packs_dir,
            qwen3_python,
            qwen3_worker_script,
            qwen3_lora_trainer_script,
            qwen3_voice_design_script,
            qwen3_snapshot_dir,
            qwen3_voice_design_snapshot_dir,
            voxcpm2_python,
            voxcpm2_sidecar_script,
            voxcpm2_fast_worker_active,
            voxcpm2_snapshot_dir,
            runtime_python,
            whisper_cache_dirs,
        }
    }

    /// Searches BOTH `<root>\models` AND `%USERPROFILE%\.cache\huggingface\hub`
    /// for `models--Systran--faster-whisper-{small,base,medium}` snapshots.
    pub fn discover_faster_whisper_models(&self) -> Vec<(String, PathBuf)> {
        let mut found = Vec::new();
        for size in ["medium", "small", "base"] {
            let folder_name = format!("models--Systran--faster-whisper-{size}");
            for cache_root in &self.whisper_cache_dirs {
                let snaps = cache_root.join(&folder_name).join("snapshots");
                let Ok(entries) = fs::read_dir(snaps) else {
                    continue;
                };
                for entry in entries.flatten() {
                    let dir = entry.path();
                    if dir.join("model.bin").is_file() {
                        found.push((size.to_string(), dir));
                        break;
                    }
                }
                if found.iter().any(|(s, _)| s == size) {
                    break;
                }
            }
        }
        found
    }

    /// Picks the best CPU int8 Faster-Whisper model for fast automatic ICL reference transcription
    /// (`small` preferred for speed/accuracy balance, falling back to `base`, then `medium`).
    pub fn preferred_faster_whisper_for_icl(&self) -> Option<PathBuf> {
        let discovered = self.discover_faster_whisper_models();
        for pref in ["small", "base", "medium"] {
            if let Some((_, path)) = discovered.iter().find(|(s, _)| s == pref) {
                return Some(path.clone());
            }
        }
        discovered.into_iter().next().map(|(_, p)| p)
    }
}
