//! The RePixel desktop app. Thin: it builds the engine's services and hands over to the interface crate.

#![forbid(unsafe_code)]
// A release build on Windows opens only its window, without a console window behind it.
#![cfg_attr(all(target_os = "windows", not(debug_assertions)), windows_subsystem = "windows")]
// No panic path in production code: malformed input reports an error (Craft house rules).
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

use std::path::PathBuf;
use std::process::ExitCode;

/// `repixel [FILE|FOLDER]...`: the window opens with these images in its queue.
fn main() -> ExitCode {
    repixel_ui_egui::start_log();
    let open: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    // The shared AI client is optional: without it `models.status` reports why, and images still open.
    let inference = match repixel_inference::Inference::standard() {
        Ok(i) => {
            // Routes an earlier version registered under another model's id are carried over to their own. The old
            // ones still run, so a failure only leaves the request log naming the other model.
            if let Err(e) = i.carry_over_model_ids() {
                log::warn!("{e}");
            }
            Some(i)
        }
        Err(e) => {
            log::error!("{e}");
            None
        }
    };
    let services = repixel_engine::Services::standard(inference);
    match repixel_ui_egui::run(services, open) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            log::error!("{error}");
            ExitCode::FAILURE
        }
    }
}
