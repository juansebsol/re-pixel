//! RePixel's L0 data contracts.
//!
//! Every type here is plain data with validated constructors: no I/O, no UI, no inference. Higher layers
//! (image I/O, inference, enhancement, the engine, the desktop UI and the CLI) exchange these values, so the
//! desktop app and headless callers agree on what a request means.
//!
//! Types the Craft libraries already standardise (image buffers, colour, AI models and jobs, GPU devices) are
//! not redefined here; RePixel refers to them through the crates that own them.

#![forbid(unsafe_code)]
// No panic path in production code: malformed input reports an error (Craft house rules).
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

pub mod colorize;
pub mod comparison;
pub mod detail;
pub mod dimensions;
pub mod download;
pub mod dust;
pub mod error;
pub mod export;
pub mod faces;
pub mod ids;
pub mod job;
pub mod model;
pub mod orientation;
pub mod region;
pub mod scale;
pub mod settings;
pub mod straighten;

pub use colorize::{Colorize, DEFAULT_COLOR_STRENGTH};
pub use comparison::ComparisonMode;
pub use detail::{MAX_SHRINK, SourceDetail};
pub use dimensions::{Dimensions, MAX_EDGE, MAX_PIXELS};
pub use download::{DownloadProblem, DownloadReason, WantedFile};
pub use dust::DustRemoval;
pub use error::CoreError;
pub use export::{ExportFormat, ExportSpec, JpegQuality, PhotoInfo};
pub use faces::FaceRestore;
pub use ids::{ImageId, JobId};
pub use job::JobState;
pub use model::{DEFAULT_CREATIVITY, MAX_CREATIVITY, PhotoVersion, UpscaleModel};
pub use orientation::Orientation;
pub use region::{CropRatio, MAX_RATIO_SIDE, Region};
pub use scale::{NativeScale, Resample, ScalePlan, ScaleRequest};
pub use settings::EnhanceSettings;
pub use straighten::{MAX_STRAIGHTEN, Straighten};
