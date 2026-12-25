//! RePixel's log file: `logs/repixel.log` in the settings folder (`%APPDATA%\repixel\logs\` on Windows), written by
//! the framework's logger, with the two runs before it kept beside it.
//!
//! A start from a menu shows nobody what is written to standard error, and a crash inside a graphics driver writes
//! nothing at all, so each step of the start is logged before it is taken: the last line of the log is the step that
//! ended the app (issue 31). Panics are logged too. The file stays on the computer.

use crate::settings::Prefs;
use craft::platform::logs::{self, LogNames, crash};
use craft::settings::{Location, Portable, Probe, Settings, paths};
use std::path::PathBuf;

/// Starts the log, before anything that can fail. Without a folder to write in (`REPIXEL_CONFIG_DIR` set and empty),
/// it goes to standard error only.
pub fn start_log() {
    let version = env!("CARGO_PKG_VERSION");
    let Some(logger) = logs::install(LogNames::new("repixel")) else { return };
    // No crash file of its own: a computer without a usable graphics card panics inside Burn, which RePixel catches.
    crash::install("RePixel", version, None);
    log::info!("RePixel {version} on {} {}", std::env::consts::OS, std::env::consts::ARCH);
    match folder() {
        Some(dir) => {
            if let Err(e) = logger.attach_dir(&dir) {
                log::warn!("there is no log file: {e}");
            }
        }
        None => logger.stderr_only(),
    }
}

/// The `logs` folder in the folder the settings are kept in; `None` when they are kept in memory only.
fn folder() -> Option<PathBuf> {
    let portable = Portable { markers: Prefs::PORTABLE_MARKERS, dir: Prefs::PORTABLE_DIR };
    paths::resolve_named(Prefs::APP_ID, Prefs::FOLDER_NAME, &portable, &Location::Auto, &Probe::default()).dir.map(|dir| dir.join("logs"))
}
