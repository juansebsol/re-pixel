//! RePixel's desktop interface (L5) on the shared Craft framework.
//!
//! The window is a framework [`AppShell`](craft::ui::shell::AppShell): the viewport with a view bar and the image
//! list under it, the settings column at the end edge, and a status bar. Every control that changes application state dispatches
//! an engine [`Command`](repixel_engine::Command); nothing here writes the engine's state directly, decodes
//! images or runs inference.
//!
//! Images are decoded on the framework's job queue (`loader`) and shown on the framework's canvas (`viewport`);
//! the queue, the Open dialogs and drag-and-drop dispatch `file.open`, `file.open_folder` and `image.select`.
//!
//! What the interface cannot do yet it says so, using the engine's own reason (`Engine::check`), instead of
//! showing a control that does nothing.

#![forbid(unsafe_code)]
// No panic path in production code: malformed input reports an error (Craft house rules).
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

mod app;
pub mod commands;
mod crop;
mod download_failed;
mod loader;
mod log_file;
mod menus;
mod panels;
mod preferences;
pub mod settings;
mod shape_cards;
mod start;
mod title_bar;
mod tr;
mod viewport;

pub use app::{APP_ID, RePixelApp, run};
pub use log_file::start_log;
pub use tr::Tr;
