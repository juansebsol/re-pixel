//! RePixel's application engine (L4).
//!
//! The [`Engine`] owns the authoritative session state. Every state change goes through a registered
//! [`Command`]: the desktop interface dispatches them from menus and panels, the CLI from its arguments, and
//! automation from JSON. All three get the same validation, the same [`Outcome`] and the same [`Event`]s, so
//! a behaviour the desktop app has is a behaviour a script has.
//!
//! The engine has no UI and no decoder of its own. Services it needs from lower layers (reading an image's
//! header, running the model) are installed when the engine is built; a command whose service is missing reports
//! itself unavailable instead of pretending to work. Enhancement and export run on a background worker:
//! `enhance.run` and `export.run` return a job at once, and [`Engine::poll`] takes in the worker's progress and
//! results (a [`Waker`] tells a window when to call it).

#![forbid(unsafe_code)]
// No panic path in production code: malformed input reports an error (Craft house rules).
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

pub mod commands;
pub mod engine;
pub mod error;
pub mod events;
mod jobs;
pub mod services;
pub mod state;

pub use commands::{
    Availability, COMMANDS, ColorizeEstimate, Command, CommandInfo, CommandKind, DownloadModel, DustEstimate, FileTerms, ModelElsewhere, ModelFacts, ModelPart,
    Needs, Outcome, SaveTo, Skipped, UnreadCard,
};
pub use engine::{DEFAULT_RESULT_BUDGET, Engine};
pub use error::EngineError;
pub use events::Event;
pub use jobs::Waker;
pub use services::{CodecProbe, ImageProbe, ProbeError, ProbedImage, Services};
pub use state::{ImageEntry, ImageSummary, JobEntry, JobKind, ResultInfo, State};
