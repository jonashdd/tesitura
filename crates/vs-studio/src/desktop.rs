#[cfg(windows)]
mod win {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::Duration;

    use tao::dpi::LogicalSize;
    use tao::event::{Event, WindowEvent};
    use tao::event_loop::{ControlFlow, EventLoop};
    use tao::window::{Icon, WindowBuilder};
    use tokio::sync::{oneshot, watch};
    use wry::{PermissionKind, PermissionResponse, WebContext, WebViewBuilder};

    use vs_domain::error::DomainError;

    use crate::api::build_router;
    use crate::app::StudioApp;

    const WINDOW_TITLE: &str = "VoiceStudio";
    const SINGLE_INSTANCE_MUTEX: &str = "Local\\VoiceStudioDesktopSingleInstance";
    const ERROR_ALREADY_EXISTS: u32 = 183;
    const SW_RESTORE: i32 = 9;

    extern "system" {
        fn CreateMutexW(
            lp_mutex_attributes: *mut core::ffi::c_void,
            b_initial_owner: i32,
            lp_name: *const u16,
        ) -> isize;
        fn GetLastError() -> u32;
        fn CloseHandle(h_object: isize) -> i32;
        fn FindWindowW(lp_class_name: *const u16, lp_window_name: *const u16) -> isize;
        fn ShowWindow(h_wnd: isize, n_cmd_show: i32) -> i32;
        fn SetForegroundWindow(h_wnd: isize) -> i32;
    }

    struct MutexGuard(isize);

    impl Drop for MutexGuard {
        fn drop(&mut self) {
            if self.0 != 0 {
                unsafe {
                    CloseHandle(self.0);
                }
            }
        }
    }

    fn to_wide_null(s: &str) -> Vec<u16> {
        OsStr::new(s).encode_wide().chain(Some(0)).collect()
    }

    fn try_focus_existing_window() -> bool {
        let title = to_wide_null(WINDOW_TITLE);
        unsafe {
            let hwnd = FindWindowW(core::ptr::null(), title.as_ptr());
            if hwnd != 0 {
                ShowWindow(hwnd, SW_RESTORE);
                SetForegroundWindow(hwnd);
                return true;
            }
        }
        false
    }

    fn acquire_single_instance() -> Option<MutexGuard> {
        let name = to_wide_null(SINGLE_INSTANCE_MUTEX);
        unsafe {
            let handle = CreateMutexW(core::ptr::null_mut(), 1, name.as_ptr());
            if handle == 0 {
                return Some(MutexGuard(0));
            }
            if GetLastError() == ERROR_ALREADY_EXISTS {
                CloseHandle(handle);
                return None;
            }
            Some(MutexGuard(handle))
        }
    }

    fn user_downloads_dir() -> PathBuf {
        if let Ok(profile) = std::env::var("USERPROFILE") {
            let candidate = PathBuf::from(profile).join("Downloads");
            if candidate.is_dir() {
                return candidate;
            }
        }
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
    }

    fn unique_download_path(dir: &Path, suggested: &Path) -> PathBuf {
        let filename = suggested
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("voicestudio_export.wav");
        let target = dir.join(filename);
        if !target.exists() {
            return target;
        }
        let stem = Path::new(filename)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("voicestudio_export");
        let ext = Path::new(filename)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("");
        for idx in 1..1000 {
            let candidate = if ext.is_empty() {
                dir.join(format!("{stem} ({idx})"))
            } else {
                dir.join(format!("{stem} ({idx}).{ext}"))
            };
            if !candidate.exists() {
                return candidate;
            }
        }
        target
    }

    enum ServerBoot {
        Ready(String),
        Failed(String),
    }

    pub fn run_desktop(port: u16) -> Result<(), DomainError> {
        let _instance_guard = match acquire_single_instance() {
            Some(g) => g,
            None => {
                let _ = try_focus_existing_window();
                return Ok(());
            }
        };

        let app = StudioApp::bootstrap_default()?;
        let webview_data_dir = app.paths.data_dir.join("webview2");
        let _ = std::fs::create_dir_all(&webview_data_dir);

        let (shutdown_tx, mut shutdown_rx) = watch::channel(false);
        let (boot_tx, boot_rx) = oneshot::channel::<ServerBoot>();
        let server_app = Arc::clone(&app);

        let server_thread = std::thread::Builder::new()
            .name("vs-studio-http".into())
            .spawn(move || {
                let rt = match tokio::runtime::Builder::new_multi_thread()
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt,
                    Err(e) => {
                        let _ = boot_tx.send(ServerBoot::Failed(format!(
                            "No se pudo iniciar Tokio: {e}"
                        )));
                        return;
                    }
                };

                rt.block_on(async move {
                    let preferred = format!("127.0.0.1:{port}");
                    let listener = match tokio::net::TcpListener::bind(&preferred).await {
                        Ok(l) => l,
                        Err(_) => {
                            // If a CLI `serve` already holds `port`, pick an ephemeral localhost port
                            // so this standalone window still owns its own isolated lifecycle.
                            match tokio::net::TcpListener::bind("127.0.0.1:0").await {
                                Ok(l) => l,
                                Err(e) => {
                                    let _ = boot_tx.send(ServerBoot::Failed(format!(
                                        "No se pudo abrir puerto local: {e}"
                                    )));
                                    return;
                                }
                            }
                        }
                    };
                    let bound = match listener.local_addr() {
                        Ok(a) => a,
                        Err(e) => {
                            let _ = boot_tx.send(ServerBoot::Failed(format!(
                                "No se pudo leer dirección local: {e}"
                            )));
                            return;
                        }
                    };
                    let url = format!("http://{bound}");
                    let _ = boot_tx.send(ServerBoot::Ready(url));

                    // Background idle VRAM reaper (same 5-minute policy as CLI serve)
                    let reaper_app = Arc::clone(&server_app);
                    let mut reaper_stop = shutdown_rx.clone();
                    tokio::spawn(async move {
                        let mut interval = tokio::time::interval(Duration::from_secs(30));
                        interval.tick().await;
                        loop {
                            tokio::select! {
                                _ = interval.tick() => {
                                    let app_ref = Arc::clone(&reaper_app);
                                    let _ = tokio::task::spawn_blocking(move || {
                                        let _ = app_ref.evict_if_idle(Duration::from_secs(300));
                                    }).await;
                                }
                                _ = reaper_stop.changed() => {
                                    if *reaper_stop.borrow() {
                                        break;
                                    }
                                }
                            }
                        }
                    });

                    let router = build_router(Arc::clone(&server_app));
                    let _ = axum::serve(listener, router)
                        .with_graceful_shutdown(async move {
                            while !*shutdown_rx.borrow() {
                                if shutdown_rx.changed().await.is_err() {
                                    break;
                                }
                            }
                        })
                        .await;
                });
            })
            .map_err(|e| DomainError::Io(format!("No se pudo crear hilo del servidor: {e}")))?;

        let url = match boot_rx.blocking_recv() {
            Ok(ServerBoot::Ready(url)) => url,
            Ok(ServerBoot::Failed(msg)) => {
                let _ = shutdown_tx.send(true);
                let _ = server_thread.join();
                return Err(DomainError::Io(msg));
            }
            Err(_) => {
                let _ = shutdown_tx.send(true);
                let _ = server_thread.join();
                return Err(DomainError::Io(
                    "El servidor local terminó antes de inicializar.".into(),
                ));
            }
        };

        let event_loop = EventLoop::new();
        let window_icon = Icon::from_rgba(
            include_bytes!("../../../assets/icon_64.rgba").to_vec(),
            64,
            64,
        )
        .ok();
        let window = WindowBuilder::new()
            .with_title(WINDOW_TITLE)
            .with_window_icon(window_icon)
            .with_inner_size(LogicalSize::new(1440.0, 900.0))
            .with_min_inner_size(LogicalSize::new(1024.0, 680.0))
            .build(&event_loop)
            .map_err(|e| DomainError::Io(format!("No se pudo crear la ventana: {e}")))?;

        let downloads_dir = user_downloads_dir();
        let mut web_context = WebContext::new(Some(webview_data_dir));
        let webview = WebViewBuilder::new_with_web_context(&mut web_context)
            .with_url(&url)
            .with_background_color((14, 15, 17, 255))
            .with_permission_handler(|kind| match kind {
                PermissionKind::Microphone => PermissionResponse::Allow,
                _ => PermissionResponse::Default,
            })
            .with_download_started_handler(move |_dl_url, path| {
                *path = unique_download_path(&downloads_dir, path);
                true
            })
            .build(&window)
            .map_err(|e| {
                DomainError::Io(format!(
                    "No se pudo inicializar WebView2 (verificá Microsoft Edge WebView2 Runtime): {e}"
                ))
            })?;

        let shutdown_tx = Some(shutdown_tx);
        let server_thread = Some(server_thread);
        let shutdown_app = Some(app);
        let mut webview_opt = Some(webview);

        let mut shutdown_tx_cell = shutdown_tx;
        let mut server_thread_cell = server_thread;
        let mut shutdown_app_cell = shutdown_app;

        event_loop.run(move |event, _, control_flow| {
            *control_flow = ControlFlow::Wait;
            if let Event::WindowEvent {
                event: WindowEvent::CloseRequested,
                ..
            } = event
            {
                window.set_visible(false);
                // Drop WebView cleanly before shutting down the local HTTP server.
                drop(webview_opt.take());
                if let Some(tx) = shutdown_tx_cell.take() {
                    let _ = tx.send(true);
                }
                if let Some(app_arc) = shutdown_app_cell.take() {
                    let evict_handle = std::thread::spawn(move || {
                        let _ = app_arc.evict_vram_now();
                    });
                    // Wait briefly so VRAM releases cleanly without risking hanging forever on a stuck driver.
                    let start = std::time::Instant::now();
                    while !evict_handle.is_finished() && start.elapsed() < Duration::from_secs(6) {
                        std::thread::sleep(Duration::from_millis(50));
                    }
                }
                if let Some(t) = server_thread_cell.take() {
                    let _ = t.join();
                }
                *control_flow = ControlFlow::Exit;
            }
        });
    }
}

#[cfg(windows)]
pub use win::run_desktop;

#[cfg(not(windows))]
pub fn run_desktop(_port: u16) -> Result<(), vs_domain::error::DomainError> {
    Err(vs_domain::error::DomainError::Io(
        "El modo ventana nativa está soportado en Windows (WebView2). Usá 'vs-studio serve'.".into(),
    ))
}
