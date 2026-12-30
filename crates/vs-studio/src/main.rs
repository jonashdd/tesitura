#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

#[cfg(windows)]
fn attach_parent_console_if_cli() {
    let args: Vec<std::ffi::OsString> = std::env::args_os().collect();
    if args.len() <= 1 {
        return;
    }
    // Preserve inherited stdin/stdout pipes verbatim for MCP JSON-RPC stdio mode.
    if args.get(1).and_then(|s| s.to_str()) == Some("mcp") {
        return;
    }
    const ATTACH_PARENT_PROCESS: u32 = u32::MAX;
    extern "system" {
        fn AttachConsole(dw_process_id: u32) -> i32;
    }
    unsafe {
        let _ = AttachConsole(ATTACH_PARENT_PROCESS);
    }
}

fn main() {
    #[cfg(windows)]
    attach_parent_console_if_cli();

    if let Err(err) = vs_studio::cli::run_entry() {
        eprintln!("Error: {err}");
        #[cfg(all(windows, not(debug_assertions)))]
        if std::env::args_os().len() <= 1 {
            show_error_dialog(&err.to_string());
        }
        std::process::exit(1);
    }
}

#[cfg(all(windows, not(debug_assertions)))]
fn show_error_dialog(message: &str) {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    extern "system" {
        fn MessageBoxW(
            h_wnd: isize,
            lp_text: *const u16,
            lp_caption: *const u16,
            u_type: u32,
        ) -> i32;
    }
    const MB_ICONERROR: u32 = 0x0000_0010;
    let text: Vec<u16> = OsStr::new(message).encode_wide().chain(Some(0)).collect();
    let title: Vec<u16> = OsStr::new("Tesitura").encode_wide().chain(Some(0)).collect();
    unsafe {
        MessageBoxW(0, text.as_ptr(), title.as_ptr(), MB_ICONERROR);
    }
}
