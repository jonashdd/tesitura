use std::collections::HashSet;
use std::process::Command;
use std::sync::{Arc, Mutex};

use vs_domain::error::DomainError;
use vs_domain::ports::{VramGovernorPort, VramLeaseOwner, VramStatus};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

pub const VOXCPM2_SAFE_FREE_VRAM_MB: u64 = 5100;
pub const LOW_FREE_VRAM_WARNING_MB: u64 = 3500;

pub type EvictCallback = Arc<dyn Fn() -> Result<(), DomainError> + Send + Sync>;
pub type ProbeFn = Arc<dyn Fn() -> Result<(u64, u64, u64), DomainError> + Send + Sync>;
pub type ComputeAppsProbeFn = Arc<dyn Fn() -> Vec<String> + Send + Sync>;

pub struct NvidiaVramGovernor {
    probe: ProbeFn,
    apps_probe: ComputeAppsProbeFn,
    active_owner: Mutex<Option<VramLeaseOwner>>,
    evictors: Mutex<Vec<EvictCallback>>,
}

const IGNORED_DESKTOP_GPU_PROCS: &[&str] = &[
    "dwm.exe",
    "csrss.exe",
    "explorer.exe",
    "shellexperiencehost.exe",
    "startmenuexperiencehost.exe",
    "textinputhost.exe",
    "searchhost.exe",
    "lockapp.exe",
    "applicationframehost.exe",
    "widgets.exe",
    "widgetservice.exe",
    "nvidia overlay.exe",
    "nvcontainer.exe",
    "brave.exe",
    "chrome.exe",
    "msedge.exe",
    "firefox.exe",
    "opera.exe",
    "vivaldi.exe",
    "arc.exe",
    "code.exe",
    "windowsterminal.exe",
    "discord.exe",
    "spotify.exe",
    "vs-studio.exe",
];

/// Parses `nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader`
/// and returns deduplicated basenames of foreign GPU-heavy applications while ignoring
/// VoiceStudio's own Python workers and lightweight desktop compositor/browser processes.
pub fn parse_competing_gpu_apps(csv_output: &str) -> Vec<String> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut apps: Vec<String> = Vec::new();

    for raw_line in csv_output.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let Some((_pid_str, proc_raw)) = line.split_once(',') else {
            continue;
        };
        let proc_path = proc_raw.trim();
        if proc_path.is_empty()
            || proc_path.starts_with('[')
            || proc_path.eq_ignore_ascii_case("n/a")
        {
            continue;
        }

        let norm_path = proc_path.replace('/', "\\").to_ascii_lowercase();
        // Exclude VoiceStudio's own managed sidecars/workers
        if norm_path.contains("voicestudios\\runtime")
            || norm_path.contains("voicestudios\\data\\engines")
            || norm_path.contains("voicestudios\\workers")
        {
            continue;
        }

        let basename = proc_path
            .rsplit(['\\', '/'])
            .next()
            .unwrap_or(proc_path)
            .trim();
        if basename.is_empty() {
            continue;
        }
        let base_lower = basename.to_ascii_lowercase();
        if IGNORED_DESKTOP_GPU_PROCS.contains(&base_lower.as_str()) {
            continue;
        }

        if seen.insert(base_lower) {
            apps.push(basename.to_string());
        }
    }

    apps
}

fn default_competing_apps_probe() -> Vec<String> {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-compute-apps=pid,process_name",
        "--format=csv,noheader",
    ]);

    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let Ok(out) = cmd.output() else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    parse_competing_gpu_apps(&stdout)
}

fn default_nvidia_smi_probe() -> Result<(u64, u64, u64), DomainError> {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=memory.total,memory.used,memory.free",
        "--format=csv,noheader,nounits",
    ]);

    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let out = cmd
        .output()
        .map_err(|e| DomainError::Adapter(format!("No se pudo ejecutar nvidia-smi: {e}")))?;
    if !out.status.success() {
        return Err(DomainError::Adapter(format!(
            "nvidia-smi devolvió {}: {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }

    let stdout = String::from_utf8_lossy(&out.stdout);
    let first_line = stdout
        .lines()
        .find(|l| !l.trim().is_empty())
        .ok_or_else(|| DomainError::Adapter("Salida vacía de nvidia-smi".into()))?;
    let parts: Vec<&str> = first_line.split(',').map(str::trim).collect();
    if parts.len() < 3 {
        return Err(DomainError::Adapter(format!(
            "Formato inesperado de nvidia-smi: {first_line}"
        )));
    }
    let total = parts[0]
        .parse::<u64>()
        .map_err(|e| DomainError::Adapter(format!("total_mb inválido: {e}")))?;
    let used = parts[1]
        .parse::<u64>()
        .map_err(|e| DomainError::Adapter(format!("used_mb inválido: {e}")))?;
    let free = parts[2]
        .parse::<u64>()
        .map_err(|e| DomainError::Adapter(format!("free_mb inválido: {e}")))?;
    Ok((total, used, free))
}

impl Default for NvidiaVramGovernor {
    fn default() -> Self {
        Self::new()
    }
}

impl NvidiaVramGovernor {
    pub fn new() -> Self {
        Self::with_probes(
            Arc::new(default_nvidia_smi_probe),
            Arc::new(default_competing_apps_probe),
        )
    }

    pub fn with_probe(probe: ProbeFn) -> Self {
        Self::with_probes(probe, Arc::new(Vec::new))
    }

    pub fn with_probes(probe: ProbeFn, apps_probe: ComputeAppsProbeFn) -> Self {
        Self {
            probe,
            apps_probe,
            active_owner: Mutex::new(None),
            evictors: Mutex::new(Vec::new()),
        }
    }

    pub fn register_evictor(&self, cb: EvictCallback) {
        if let Ok(mut list) = self.evictors.lock() {
            list.push(cb);
        }
    }

    fn run_evictors(&self) -> Result<usize, DomainError> {
        let callbacks: Vec<EvictCallback> = self
            .evictors
            .lock()
            .map_err(|_| DomainError::Adapter("Mutex de evictors envenenado".into()))?
            .clone();
        let mut count = 0usize;
        for cb in callbacks {
            cb()?;
            count += 1;
        }
        Ok(count)
    }
}

impl VramGovernorPort for NvidiaVramGovernor {
    fn status(&self) -> Result<VramStatus, DomainError> {
        let (total_mb, used_mb, free_mb) = (self.probe)()?;
        let competing_apps = (self.apps_probe)();
        let active_owner = *self
            .active_owner
            .lock()
            .map_err(|_| DomainError::Adapter("Mutex active_owner envenenado".into()))?;
        let owns_tts = matches!(
            active_owner,
            Some(
                VramLeaseOwner::TtsSidecar
                    | VramLeaseOwner::VoxCpm2Sidecar
                    | VramLeaseOwner::Qwen3Sidecar
            )
        );
        let safe_for_voxcpm2 = free_mb >= VOXCPM2_SAFE_FREE_VRAM_MB || owns_tts;

        let warning = if !competing_apps.is_empty() && active_owner.is_none() {
            let app_list = competing_apps.join(", ");
            Some(format!(
                "Otra app usando GPU: {app_list} — cerralas para evitar lentitud por swap VRAM ({free_mb} MB libres)"
            ))
        } else if free_mb < LOW_FREE_VRAM_WARNING_MB && active_owner.is_none() {
            Some(format!(
                "VRAM libre baja ({free_mb} MB libres) — cerrá otras apps GPU para evitar lentitud por swap VRAM"
            ))
        } else if free_mb < VOXCPM2_SAFE_FREE_VRAM_MB && !owns_tts {
            Some(format!(
                "VRAM libre bajo presupuesto RTX 4060 8 GB: {free_mb} MB libres < {VOXCPM2_SAFE_FREE_VRAM_MB} MB requeridos para cargar VoxCPM2 sin paginación WDDM. Liberá VRAM o cerrá apps GPU antes de sintetizar."
            ))
        } else {
            None
        };

        Ok(VramStatus {
            total_mb,
            used_mb,
            free_mb,
            active_owner,
            safe_for_voxcpm2,
            warning,
            competing_apps,
        })
    }

    fn acquire(&self, owner: VramLeaseOwner) -> Result<VramStatus, DomainError> {
        let prev = *self
            .active_owner
            .lock()
            .map_err(|_| DomainError::Adapter("Mutex active_owner envenenado".into()))?;

        if let Some(current) = prev {
            if current != owner {
                self.run_evictors()?;
            }
        }

        {
            let mut guard = self
                .active_owner
                .lock()
                .map_err(|_| DomainError::Adapter("Mutex active_owner envenenado".into()))?;
            *guard = Some(owner);
        }
        self.status()
    }

    fn evict_all(&self) -> Result<usize, DomainError> {
        let count = self.run_evictors()?;
        let mut guard = self
            .active_owner
            .lock()
            .map_err(|_| DomainError::Adapter("Mutex active_owner envenenado".into()))?;
        *guard = None;
        Ok(count)
    }
}
