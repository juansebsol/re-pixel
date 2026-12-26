//! RePixel's image import and export (L1), over the shared Craft codecs.
//!
//! This crate implements no file format. It orchestrates `craft-image-codecs` (detection, header probes,
//! decoding with EXIF orientation applied, encoding), `craft-cms` (embedded ICC profiles to sRGB for display),
//! `craft-metadata` and `craft-tiff` (a photo's EXIF) and `craft-atomic` (crash-safe writes that never replace an
//! existing file), and adds what RePixel needs on top: bounded reads, import limits checked before any pixel is allocated, display buffers, thumbnails and
//! export naming that can never pick the source's own path.
//!
//! Supported for import: PNG, JPEG, WebP and TIFF (first page; further pages are reported). Other formats the
//! codecs recognise are refused with their name until they are validated here.

#![forbid(unsafe_code)]
// No panic path in production code: malformed input reports an error (Craft house rules).
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

mod color;
mod dates;
mod error;
mod export;
mod import;
mod limits;
mod photo_info;
mod thumbnail;

pub use color::ColorHandling;
pub use error::{ExportError, ImportError};
pub use export::{ExportedFile, export_name, write_export};
pub use import::{DisplayImage, SourceFormat, SourceInfo, load_display, probe};
pub use limits::ImportLimits;
pub use thumbnail::thumbnail;
