use std::fs;
use std::path::PathBuf;

use clap::{Parser, Subcommand};

use vs_domain::compiler::compile_render_plan;
use vs_domain::director::direct_script_heuristic;
use vs_domain::error::DomainError;
use vs_domain::script::{validate_voice_script, EngineId, VoiceScript};

use crate::api::build_router;
use crate::app::StudioApp;

#[derive(Debug, Parser)]
#[command(
    name = "vs-studio",
    version,
    about = "VoiceStudio Rust — Direct VoxCPM2 48kHz Sidecar, Director & EBU R128 Mastering"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Prints GPU VRAM budget, Qwen3-TTS, VoxCPM2 sidecar, FFmpeg+rubberband, Whisper caches & Voice Vault status
    Doctor,

    /// Lists all 5 Shorts playbooks (WPM, LUFS, pauses, whisper capability)
    Niches,

    /// Auto-directs a raw Spanish script into a validated VoiceScript JSON
    Direct {
        /// Path to raw .txt script
        input: PathBuf,
        #[arg(long)]
        title: Option<String>,
        #[arg(long, default_value = "auto")]
        niche: String,
        #[arg(long)]
        out: Option<PathBuf>,
    },

    /// Compiles a VoiceScript JSON into a tag-free RenderPlan JSON
    Compile {
        /// Path to voice_script.json
        script: PathBuf,
        #[arg(long, default_value = "voxcpm2")]
        engine: String,
        #[arg(long)]
        out: Option<PathBuf>,
    },

    /// Full pipeline: direct -> compile -> VoxCPM2 IPC render -> VRAM evict -> word karaoke -> 2-pass loudnorm master
    Run {
        /// Path to raw .txt script
        input: PathBuf,
        #[arg(long)]
        title: Option<String>,
        #[arg(long, default_value = "auto")]
        niche: String,
        #[arg(long)]
        voice: Option<String>,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        skip_render: bool,
        #[arg(long)]
        fit_wpm: bool,
        #[arg(long)]
        seed: Option<i64>,
        #[arg(long)]
        whisper_align: bool,
    },

    /// Starts the Axum Studio HTTP API + embedded ElevenLabs-style Web Studio UI
    Serve {
        #[arg(long, default_value_t = 3950)]
        port: u16,
        /// Do not auto-open the web studio URL in the default browser
        #[arg(long)]
        no_open: bool,
    },

    /// Runs Tesitura as an MCP (Model Context Protocol) JSON-RPC 2.0 stdio server for AI agents
    Mcp {
        /// Port of a running Tesitura desktop/serve instance to proxy to (falls back to standalone if offline)
        #[arg(long, default_value_t = 3950)]
        port: u16,
    },
}

fn open_in_browser(url: &str) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let _ = std::process::Command::new("cmd")
            .args(["/C", "start", "", url])
            .creation_flags(CREATE_NO_WINDOW)
            .spawn();
    }
    #[cfg(not(windows))]
    {
        let _ = std::process::Command::new("xdg-open").arg(url).spawn();
    }
}

pub fn run_entry() -> Result<(), DomainError> {
    let cli = Cli::parse();
    #[cfg(windows)]
    if cli.command.is_none() {
        return crate::desktop::run_desktop(3950);
    }
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| DomainError::Io(format!("No se pudo iniciar Tokio: {e}")))?;
    rt.block_on(run_parsed_cli(cli))
}

pub async fn run_cli() -> Result<(), DomainError> {
    let cli = Cli::parse();
    run_parsed_cli(cli).await
}

async fn run_parsed_cli(cli: Cli) -> Result<(), DomainError> {
    if let Some(Commands::Mcp { port }) = cli.command {
        return crate::mcp::run_stdio_server(port).await;
    }

    let app = StudioApp::bootstrap_default()?;

    let command = cli.command.unwrap_or(Commands::Serve {
        port: 3950,
        no_open: false,
    });

    match command {
        Commands::Mcp { .. } => unreachable!("handled before bootstrapping StudioApp"),
        Commands::Doctor => {
            let doc = app.doctor()?;
            println!("========================================================================");
            println!(" VOICESTUDIO RUST — SYSTEM DOCTOR");
            println!("========================================================================");
            println!(" Studio Root       : {}", doc.studio_root);
            println!(" Studio SQLite DB  : {}", doc.studio_db_path);
            println!("------------------------------------------------------------------------");
            println!(
                " GPU VRAM (RTX)    : {} MB free / {} MB total ({} MB used) -> {}",
                doc.vram.free_mb,
                doc.vram.total_mb,
                doc.vram.used_mb,
                if doc.vram.safe_for_voxcpm2 {
                    "OK (>= 5100 MB VoxCPM2 budget)"
                } else {
                    "WARN (< 5100 MB free!)"
                }
            );
            if let Some(w) = &doc.vram.warning {
                println!("   ! {w}");
            }
            println!(
                " Qwen3-TTS 1.7B    : {} (batch={}, venv={}, worker={}, snapshot={})",
                if doc.qwen3_tts.offline_ready {
                    "READY (100% Offline Batched GPU)"
                } else if doc.qwen3_tts.available {
                    "AVAILABLE (Hub Fallback)"
                } else {
                    "MISSING"
                },
                doc.qwen3_tts.supports_batch,
                doc.qwen3_tts.venv_python_exists,
                doc.qwen3_tts.worker_script_exists,
                doc.qwen3_tts.snapshot_dir.as_deref().unwrap_or("none")
            );
            println!(
                " VoxCPM2 Sidecar   : {} (worker={}, sdpa_kv_slice={}, venv={}, script={}, offline_snapshot={})",
                if doc.voxcpm2.offline_ready {
                    "READY (100% Offline IPC)"
                } else if doc.voxcpm2.available {
                    "AVAILABLE (Hub Fallback)"
                } else {
                    "MISSING"
                },
                if doc.voxcpm2.fast_worker_active {
                    "fast_prompt_cache+TF32"
                } else {
                    "legacy_subprocess"
                },
                doc.voxcpm2.sdpa_kv_slice_patched,
                doc.voxcpm2.venv_python_exists,
                doc.voxcpm2.sidecar_script_exists,
                doc.voxcpm2.snapshot_dir.as_deref().unwrap_or("none")
            );
            println!(
                " FFmpeg Mastering  : available={} | librubberband={}",
                doc.ffmpeg.available, doc.ffmpeg.rubberband
            );
            if doc.faster_whisper.discovered_models.is_empty() {
                println!(" Faster-Whisper    : 0 cached snapshots (proportional 0-VRAM aligner active)");
            } else {
                let names: Vec<String> = doc
                    .faster_whisper
                    .discovered_models
                    .iter()
                    .map(|m| format!("{} ({})", m.size, m.path))
                    .collect();
                println!(" Faster-Whisper    : {} cached -> {}", names.len(), names.join(" | "));
            }
            println!(
                " Playbooks ({})     : {}",
                doc.playbooks.count,
                doc.playbooks.ids.join(", ")
            );
            println!(
                " Voices Vault ({})  : {}",
                doc.voices.count,
                doc.voices.ids.join(", ")
            );
            println!("========================================================================");
        }

        Commands::Niches => {
            println!(
                "{:<15} {:<28} {:<12} {:<10} {:<13} {:<8}",
                "ID", "NOMBRE", "WPM", "LUFS", "PAUSA (ms)", "SUSURRO"
            );
            println!("{}", "-".repeat(90));
            for pb in app.playbooks.ordered() {
                println!(
                    "{:<15} {:<28} {:>3.0}-{:<8.0} {:<10.1} {:>3}-{:<9} {:<8}",
                    pb.id,
                    pb.name,
                    pb.target_wpm[0],
                    pb.target_wpm[1],
                    pb.loudness_lufs,
                    pb.min_pause_ms,
                    pb.max_pause_ms,
                    if pb.allows_whisper { "sí" } else { "no" }
                );
            }
        }

        Commands::Direct {
            input,
            title,
            niche,
            out,
        } => {
            let raw = fs::read_to_string(&input).map_err(|e| {
                DomainError::Io(format!("No se pudo leer {}: {e}", input.display()))
            })?;
            let mut script = direct_script_heuristic(
                &raw,
                title.as_deref(),
                Some(&niche),
                Some(EngineId::Voxcpm2),
                None,
                &app.playbooks,
            )?;
            script.voice.profile_id = app.pick_default_voice_for_niche(&script.niche, None)?;
            let json = serde_json::to_string_pretty(&script)
                .map_err(|e| DomainError::Adapter(e.to_string()))?;
            if let Some(out_path) = out {
                if let Some(parent) = out_path.parent() {
                    fs::create_dir_all(parent).map_err(|e| DomainError::Io(e.to_string()))?;
                }
                fs::write(&out_path, format!("{json}\n"))
                    .map_err(|e| DomainError::Io(e.to_string()))?;
                println!(
                    "VoiceScript guardado en {} (nicho={}, {} segmentos)",
                    out_path.display(),
                    script.niche,
                    script.segments.len()
                );
            } else {
                println!("{json}");
            }
        }

        Commands::Compile {
            script: script_path,
            engine,
            out,
        } => {
            let raw = fs::read_to_string(&script_path).map_err(|e| {
                DomainError::Io(format!("No se pudo leer {}: {e}", script_path.display()))
            })?;
            let mut script: VoiceScript = serde_json::from_str(&raw)
                .map_err(|e| DomainError::Validation(format!("VoiceScript inválido: {e}")))?;
            let pb = app
                .playbooks
                .resolve(&script.niche)
                .ok_or_else(|| DomainError::UnknownNiche(script.niche.clone()))?;
            validate_voice_script(&mut script, pb)?;

            let eng = EngineId::resolve_alias(&engine)
                .ok_or_else(|| DomainError::UnknownEngine(engine.clone()))?;
            let lookup = app.voices_lookup()?;
            let plan = compile_render_plan(&script, pb, Some(eng), &lookup);
            let json = serde_json::to_string_pretty(&plan)
                .map_err(|e| DomainError::Adapter(e.to_string()))?;

            if let Some(out_path) = out {
                if let Some(parent) = out_path.parent() {
                    fs::create_dir_all(parent).map_err(|e| DomainError::Io(e.to_string()))?;
                }
                fs::write(&out_path, format!("{json}\n"))
                    .map_err(|e| DomainError::Io(e.to_string()))?;
                println!(
                    "RenderPlan guardado en {} (engine={}, {} calls, 0 tags SSML)",
                    out_path.display(),
                    plan.engine.as_str(),
                    plan.calls.len()
                );
            } else {
                println!("{json}");
            }
        }

        Commands::Run {
            input,
            title,
            niche,
            voice,
            out,
            skip_render,
            fit_wpm,
            seed,
            whisper_align,
        } => {
            let raw = fs::read_to_string(&input).map_err(|e| {
                DomainError::Io(format!("No se pudo leer {}: {e}", input.display()))
            })?;
            let outcome = app.run_cli_pipeline(
                &raw,
                title.as_deref(),
                Some(&niche),
                voice.as_deref(),
                &out,
                skip_render,
                fit_wpm,
                seed,
                whisper_align,
            )?;

            println!(
                "Planificado: nicho={} | voz={} | {} segmentos",
                outcome.plan.niche,
                outcome
                    .plan
                    .voice
                    .profile_id
                    .as_deref()
                    .unwrap_or("default"),
                outcome.plan.calls.len()
            );
            println!("  -> {}", outcome.script_path.display());
            println!("  -> {}", outcome.plan_path.display());

            if let Some(rep) = outcome.master_report {
                println!(
                    "Masterizado: {:.2}s | WPM={:.1} (target {:.0}-{:.0}) | LUFS={:.2} | TP={:.2} dBTP",
                    rep.duration_seconds,
                    rep.wpm.total,
                    rep.wpm.target[0],
                    rep.wpm.target[1],
                    rep.loudness.measured_lufs,
                    rep.loudness.measured_true_peak_db
                );
                println!("  -> {}", rep.narration_path.display());
                println!("  -> {}", rep.captions_path.display());
                println!("  -> {}", rep.report_path.display());
            } else {
                println!("Modo --skip-render completado sin invocar GPU.");
            }
        }

        Commands::Serve { port, no_open } => {
            let addr = format!("127.0.0.1:{port}");
            let url = format!("http://{addr}");
            let listener = match tokio::net::TcpListener::bind(&addr).await {
                Ok(l) => l,
                Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => {
                    println!("VoiceStudio ya está corriendo en {url}.");
                    if !no_open {
                        open_in_browser(&url);
                    }
                    return Ok(());
                }
                Err(e) => {
                    return Err(DomainError::Io(format!("No se pudo abrir {addr}: {e}")));
                }
            };
            println!("========================================================================");
            println!(" VoiceStudio Rust Workstation -> {url}");
            println!(" Cerrá esta ventana o presioná Ctrl+C para detener y liberar la VRAM.");
            println!("========================================================================");
            if !no_open {
                open_in_browser(&url);
            }
            // Background idle VRAM reaper: auto-evict warm VoxCPM2 after 5 minutes of inactivity
            let reaper_app = app.clone();
            tokio::spawn(async move {
                let mut interval = tokio::time::interval(std::time::Duration::from_secs(30));
                interval.tick().await;
                loop {
                    interval.tick().await;
                    let app_ref = reaper_app.clone();
                    let _ = tokio::task::spawn_blocking(move || {
                        let _ = app_ref.evict_if_idle(std::time::Duration::from_secs(300));
                    })
                    .await;
                }
            });

            let shutdown_app = app.clone();
            let router = build_router(app);
            axum::serve(listener, router)
                .with_graceful_shutdown(async move {
                    let _ = tokio::signal::ctrl_c().await;
                    println!("\nCerrando VoiceStudio y liberando VRAM...");
                    let _ = shutdown_app.evict_vram_now();
                })
                .await
                .map_err(|e| DomainError::Io(format!("Error en servidor HTTP: {e}")))?;
        }
    }

    Ok(())
}
