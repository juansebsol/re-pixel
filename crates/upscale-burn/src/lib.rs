//! Real-ESRGAN's compact general-purpose upscaler (`realesr-general-x4v3`, SRVGGNetCompact, 4×) as a Craft AI
//! engine runner on Burn's GPU backend: wgpu, with native Metal shaders on macOS, kernels chosen by measurement
//! (autotune) and element-wise passes fused.
//!
//! - [`SrvggBurnRunner`] implements `craft_ai_engine::ModelRunner` (engine `burn`, model `realesr-general-x4v3`,
//!   capability `image.upscale`, one `Source` image in as a PNG, one PNG out), like the Candle runner, and reads the
//!   same safetensors file. A request is one tile.
//! - [`PlksrBurnRunner`] runs RealPLKSR models (the web-photo model) the same way.
//! - [`DatBurnRunner`] runs DAT, a transformer (Philip Hofmann's `4xBHI_dat2_real`, the photo model), the same way.
//! - [`RrdbBurnRunner`] runs Real-ESRGAN's larger RRDBNet (`RealESRGAN_x4plus`, the photo model's faster version) the
//!   same way.
//! - [`GfpganBurnRunner`] restores faces (engine `burn`, model `gfpgan-v1.4`, capability `image.restore-face`): one
//!   aligned 512 × 512 face in as a PNG, the restored face out. Finding, aligning and pasting faces back is the
//!   caller's.
//! - Every call into Burn is guarded: the GPU layer panics on conditions no caller can foresee (a card that goes
//!   away), and a guarded call turns that into an error a person can read.
//!
//! Written to the shared engine contract so it can move into craft-ai-integrations as is.

#![forbid(unsafe_code)]
// No panic path in production code: malformed input reports an error (Craft house rules).
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

mod blend;
mod dat;
mod gfpgan;
mod net;
mod plksr;
mod rrdb;
mod runner;

pub use blend::{GENERAL_WEIGHTS, WEAK_DENOISE_WEIGHTS, blend_weights, denoise_compatible};
pub use dat::PhotoLayout;
pub use gfpgan::FACE_SIDE;
pub use net::NetError;
pub use runner::{
    DatBurnRunner, GfpganBurnRunner, Kind, LoadedBurn, MAX_INPUT_PIXELS, PlksrBurnRunner, RrdbBurnRunner, SrvggBurnRunner, graphics_card_answers,
};

use std::sync::Arc;

/// The engine name, as the catalogue's `NativeRoute.provider` writes it (the shared Burn engine's name).
pub const ENGINE: &str = "burn";
/// The model id, the same as the Candle runner's: one model, two engines.
pub const MODEL_ID: &str = "realesr-general-x4v3";
/// The model's name for people.
pub const MODEL_LABEL: &str = "Real-ESRGAN General v3 (4\u{d7})";
/// The art model's id, the same as the Candle runner's: Real-ESRGAN's anime video model v3, the same network as the
/// General model with weights of its own. A runner of its own answers for it, so the shared request log names the
/// model that ran.
pub const ART_MODEL_ID: &str = "realesr-animevideov3";
/// The art model's name for people.
pub const ART_LABEL: &str = "Real-ESRGAN Anime v3 (4\u{d7})";
/// The web-photo model's id: Philip Hofmann's 4xNomosWebPhoto_RealPLKSR (CC-BY-4.0).
pub const WEB_PHOTO_MODEL_ID: &str = "4xnomoswebphoto-realplksr";
/// The web-photo model's name for people.
pub const WEB_PHOTO_LABEL: &str = "4xNomosWebPhoto RealPLKSR (4\u{d7}), by Philip Hofmann";
/// The largest tile the web-photo model takes, in pixels: its activations are about four times the first model's
/// per pixel, and a picture that fits runs whole (no blended seams).
pub const WEB_PHOTO_MAX_PIXELS: u64 = 768 * 768;
// The published models have a 128-channel mixer. Imports can be wider.
const PLKSR_BYTES_PER_PIXEL: u64 = 128 * 4;

/// Largest tile for RealPLKSR. No file means the published layout. An unreadable header allows no tiles.
pub fn plksr_max_pixels(weights: Option<&std::path::Path>) -> u64 {
    let Some(stride) = weights.map_or(Some(PLKSR_BYTES_PER_PIXEL), |path| plksr::activation_bytes(path, Some(4))) else { return 0 };
    pixels_for_buffer(WEB_PHOTO_MAX_PIXELS, stride, repixel_gpu::linux_buffer_bytes())
}

/// The overlap its blended tiles fade across, in source pixels.
pub const WEB_PHOTO_OVERLAP: u32 = 32;
/// The text model's id: asterixcool's 2x_Text2HD v1, the same network as the web-photo model (RealPLKSR) with weights
/// of its own. A runner of its own answers for it, so the shared request log names the model that ran.
pub const TEXT_MODEL_ID: &str = "2x-text2hd-v1-realplksr";
/// The text model's name for people.
pub const TEXT_LABEL: &str = "2x Text2HD RealPLKSR (2\u{d7}), by asterixcool";
/// The compression-repair model's id: Philip Hofmann's 1xDeJPG_realplksr_otf, RealPLKSR too, with a runner of its own.
pub const REPAIR_MODEL_ID: &str = "1xdejpg-realplksr-otf";
/// The repair model's name for people.
pub const REPAIR_LABEL: &str = "1xDeJPG RealPLKSR, by Philip Hofmann";

/// The photo model's id: Philip Hofmann's 4xBHI_dat2_real (DAT, CC-BY-4.0).
pub const PHOTO_MODEL_ID: &str = "4xbhi-dat2-real";
/// The photo model's name for people.
pub const PHOTO_LABEL: &str = "4xBHI DAT2 real (4\u{d7}), by Philip Hofmann";
/// The largest tile the photo model takes, in pixels: each window branch's attention holds 256 × 256 weights per
/// head and window, about 200 MB at this size.
pub const PHOTO_MAX_PIXELS: u64 = 256 * 256;
/// The overlap its blended tiles fade across, in source pixels.
pub const PHOTO_OVERLAP: u32 = 32;

/// The faster photo model's id: Real-ESRGAN's `RealESRGAN_x4plus` (RRDBNet, BSD-3-Clause).
pub const RRDB_MODEL_ID: &str = "realesrgan-x4plus";
/// Its name for people.
pub const RRDB_LABEL: &str = "Real-ESRGAN x4plus (4\u{d7})";
/// The largest tile it takes, in pixels: at four times the size its last layers hold 64 features for each of sixteen
/// output pixels per input pixel, three such tensors alive at once (about 1.8 GB at this size).
pub const RRDB_MAX_PIXELS: u64 = 384 * 384;

// The last 4× layer needs 64 floats at each output pixel, or 576 MiB for a full tile.
const RRDB_BYTES_PER_PIXEL: u64 = 4 * 4 * 64 * 4;

fn pixels_for_buffer(max: u64, bytes_per_pixel: u64, limit: Option<u64>) -> u64 {
    limit.map_or(max, |bytes| max.min(bytes / bytes_per_pixel))
}

/// General and Art can use a different feature width when imported.
pub fn srvgg_max_pixels(weights: &std::path::Path) -> u64 {
    let Some(stride) = net::activation_bytes(weights, Some(4)) else { return 0 };
    pixels_for_buffer(MAX_INPUT_PIXELS, stride, repixel_gpu::linux_buffer_bytes())
}

/// Largest Photo Fast tile that fits the selected device.
pub fn rrdb_max_pixels() -> u64 {
    pixels_for_buffer(RRDB_MAX_PIXELS, RRDB_BYTES_PER_PIXEL, repixel_gpu::linux_buffer_bytes())
}

#[test]
fn photo_fast_rounds_down_to_whole_pixels_and_caps_the_tile() {
    let rrdb_pixels_for_buffer = |bytes| pixels_for_buffer(RRDB_MAX_PIXELS, RRDB_BYTES_PER_PIXEL, Some(bytes));
    let bytes = 512 << 20;
    let pixels = bytes / (16 * 64 * 4);
    assert_eq!(rrdb_pixels_for_buffer(bytes - 1), pixels - 1);
    assert_eq!(rrdb_pixels_for_buffer(bytes), pixels);
    assert_eq!(rrdb_pixels_for_buffer(bytes + 1), pixels);
    assert_eq!(rrdb_pixels_for_buffer(u64::MAX), RRDB_MAX_PIXELS);
}

#[test]
fn fallback_tiles_fit_the_opengl_buffer() {
    for (max, stride) in [(MAX_INPUT_PIXELS, 64 * 4), (WEB_PHOTO_MAX_PIXELS, PLKSR_BYTES_PER_PIXEL), (RRDB_MAX_PIXELS, RRDB_BYTES_PER_PIXEL)] {
        let limit = 128 << 20;
        let pixels = pixels_for_buffer(max, stride, Some(limit));
        assert!(pixels * stride <= limit && (pixels + 1) * stride > limit);
        assert_eq!(pixels_for_buffer(max, stride, None), max);
    }
}

/// The face restorer's id: TencentARC's GFPGAN v1.4.
pub const FACE_MODEL_ID: &str = "gfpgan-v1.4";
/// The face restorer's name for people.
pub const FACE_LABEL: &str = "GFPGAN v1.4, by TencentARC";
/// The capability the face restorer answers: one aligned 512 × 512 face in, restored out.
pub const FACE_CAPABILITY: &str = "image.restore-face";
/// The request option that sets the General model's denoise strength (a number from 0 to 1; 1 as published).
pub const DENOISE_PARAM: &str = "denoise";

/// The runners this crate offers, for an `EngineRegistry`.
pub fn runners() -> Vec<Arc<dyn craft_ai_engine::ModelRunner>> {
    let mut runners: Vec<Arc<dyn craft_ai_engine::ModelRunner>> = Vec::new();
    if let Ok(r) = SrvggBurnRunner::new() {
        runners.push(Arc::new(r));
    }
    if let Ok(r) = SrvggBurnRunner::named(ART_MODEL_ID, ART_LABEL) {
        runners.push(Arc::new(r));
    }
    if let Ok(r) = PlksrBurnRunner::new() {
        runners.push(Arc::new(r));
    }
    for (id, label) in [(TEXT_MODEL_ID, TEXT_LABEL), (REPAIR_MODEL_ID, REPAIR_LABEL)] {
        if let Ok(r) = PlksrBurnRunner::named(id, label) {
            runners.push(Arc::new(r));
        }
    }
    if let Ok(r) = RrdbBurnRunner::new() {
        runners.push(Arc::new(r));
    }
    if let Ok(r) = DatBurnRunner::new() {
        runners.push(Arc::new(r));
    }
    if let Ok(r) = GfpganBurnRunner::new() {
        runners.push(Arc::new(r));
    }
    runners
}
