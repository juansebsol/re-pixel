//! Real-ESRGAN's compact general-purpose upscaler (`realesr-general-x4v3`, SRVGGNetCompact, 4×) as a Craft AI
//! engine runner on Candle: the Metal GPU and the processor together on macOS (each tile shared between them by
//! their measured speed), the processor elsewhere.
//!
//! - [`SrvggRunner`] implements `craft_ai_engine::ModelRunner` (engine `candle`, model `realesr-general-x4v3`,
//!   capability `image.upscale`, one `Source` image in, a PNG out), so the shared AI client plans, starts, cancels
//!   and reports its jobs like any built-in model. A request is one tile; callers tile with `repixel-tiling`, using
//!   [`RECEPTIVE_RADIUS`] as the context.
//! - [`pth_to_safetensors`] turns the publisher's checkpoint into the safetensors file the runner loads, without
//!   executing the checkpoint's pickle; [`face_pth_to_safetensors`] does the same for the face restorer's checkpoint
//!   (GFPGAN, in PyTorch's older file layout), which the Burn runner loads.
//!
//! Written to the shared engine contract so it can move into craft-ai-integrations as is.

#![forbid(unsafe_code)]
// No panic path in production code: malformed input reports an error (Craft house rules).
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

mod convert;
mod net;
mod runner;

pub use convert::{ConvertError, Converted, face_pth_to_safetensors, pth_to_safetensors};
pub use net::ShapeError;
pub use runner::{LoadedSrvgg, MAX_INPUT_PIXELS, SrvggLayout, SrvggRunner, check_weights, device, device_label, devices, devices_label};

pub use candle_core::Device;
use std::sync::Arc;

/// The engine name, as the catalogue's `NativeRoute.provider` writes it.
pub const ENGINE: &str = "candle";
/// The model id, as the catalogue's `NativeRoute.model` writes it.
pub const MODEL_ID: &str = "realesr-general-x4v3";
/// The model's name for people.
pub const MODEL_LABEL: &str = "Real-ESRGAN General v3 (4\u{d7})";
/// The art model's id: Real-ESRGAN's anime video model v3, the same network as the General model with weights of its
/// own. A runner of its own answers for it, so the shared request log names the model that ran.
pub const ART_MODEL_ID: &str = "realesr-animevideov3";
/// The art model's name for people.
pub const ART_LABEL: &str = "Real-ESRGAN Anime v3 (4\u{d7})";
/// How far an output pixel sees into the input: 34 stacked 3×3 convolutions reach 34 pixels.
pub const RECEPTIVE_RADIUS: u32 = 34;
/// The General model's file in the models folder, and its weak-denoise sibling's beside it (the denoise strength
/// blends the two).
pub const GENERAL_WEIGHTS: &str = "realesr-general-x4v3.safetensors";
/// The weak-denoise sibling's file.
pub const WEAK_DENOISE_WEIGHTS: &str = "realesr-general-wdn-x4v3.safetensors";
/// The request option that sets the General model's denoise strength (a number from 0 to 1; 1 as published).
pub const DENOISE_PARAM: &str = "denoise";

/// The runners this crate offers, for an `EngineRegistry`.
pub fn runners() -> Vec<Arc<dyn craft_ai_engine::ModelRunner>> {
    [SrvggRunner::new(), SrvggRunner::named(ART_MODEL_ID, ART_LABEL)]
        .into_iter()
        .flatten()
        .map(|r| Arc::new(r) as Arc<dyn craft_ai_engine::ModelRunner>)
        .collect()
}
