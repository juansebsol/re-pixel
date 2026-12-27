//! Kandinsky ImageSR 2.0 (kandinskylab, MIT; its VAE is FLUX.1-schnell's, Apache-2.0) as a Craft AI engine runner:
//! a one-step diffusion upscaler that draws plausible detail a picture never had, at 1×, 2× or 4×.
//!
//! - A request is one square tile: the model's 1024-px output tile divided by the scale (256 px for 4×, 512 for 2×,
//!   1024 for 1×), as an inline PNG, and an optional strength (`creativity`, 0 to 8, default 4). The answer is the
//!   1024-px tile as a PNG. The tile's size says the scale.
//! - One step and no noise: the tile is enlarged by bicubic to 1024 px, encoded by the VAE, moved once along the
//!   transformer's velocity at the strength's timestep, and decoded. The same tile and strength always give the same
//!   result.
//! - The transformer runs on Candle's Metal kernels with its blocks in 8 bits: read from RePixel's converted file
//!   ([`quantize_transformer`], 4.2 GB) or quantized as the publisher's BF16 file (7.9 GB) is read. The VAE runs on
//!   Burn (native Metal shaders), the encoder in f32 and the decoder in f16. Graphics card only, on a Mac.
//! - Off the Mac the transformer runs on Burn instead ([`TransformerEngine::Burn`]), from the same 8-bit weights, for
//!   graphics cards Candle cannot use; Macs keep Candle, which is a little faster there. Off the Mac the transformer
//!   takes turns with the VAE on the card ([`Turns`]): it goes to the card a block at a time, and the VAE makes its
//!   large layers in strips, so a card with 4 GB of its own is enough. Its activations are f32 there, since WGSL has no
//!   bf16 ([`LoadedDiffusion::computes_in_bf16`]). RePixel checks dedicated VRAM on Windows and Linux, and system RAM on shared Linux GPUs
//!   (repixel-inference). `REPIXEL_FINE_DETAIL_ENGINE=burn` or `candle` picks an engine, for comparing them.
//! - The publisher's lighter version of the model ([`Version::Light`]) runs the same way from its own transformer file
//!   and the same VAE, with half the weights in memory.
//! - Every call into Burn and Candle is guarded: a GPU failure is an error a person can read, not a crash. Cancel is
//!   checked between the transformer's blocks and the VAE's stages.
//! - The network is RePixel's own, written from the published architecture and the weight files' names and shapes;
//!   it uses none of the publisher's code. The design and measurements are in docs/design/kandinsky-imagesr.md.
//!
//! The crate also runs FLUX.2 \[klein\] 4B ([`KleinRunner`]), which draws a picture again without its dust and scratches,
//! or in colour: docs/design/dust-and-scratches.md and docs/design/colorize.md.
//!
//! Written to the shared engine contract so it can move into craft-ai-integrations as is.

#![forbid(unsafe_code)]
// No panic path in production code: malformed input reports an error (Craft house rules).
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

mod config;
mod gguf;
#[cfg(test)]
#[path = "../tests/it/gpu.rs"]
mod gpu;
mod klein;
mod neighborhood;
mod pieces;
mod quantize;
mod resize;
mod runner;
mod transformer;
mod transformer_burn;
mod vae;
mod version;
mod weights;

pub use config::{DEFAULT_CREATIVITY, MAX_CREATIVITY, SCALES, timestep};
pub use klein::{
    EDIT_PARAM, Edit, Instruction, Instructions, KLEIN_CAPABILITY, KLEIN_FILE, KLEIN_MODEL_ID, KLEIN_MODEL_LABEL, KLEIN_TILE, KLEIN_VAE_FILE, KleinRunner,
    LoadedKlein,
};
pub use quantize::{Q8_FORMAT, quantize_transformer};
pub use resize::bicubic;
pub use runner::{
    DiffusionRunner, GpuBuffer, GraphicsCard, LoadedDiffusion, TransformerEngine, Turns, apple_vulkan, graphics_card, graphics_card_answers, linux_adapter,
    linux_buffer, linux_shared_gpu,
};
pub use version::Version;
pub use weights::WeightsError;

use std::sync::Arc;
use thiserror::Error;

/// The engine name, as the catalogue's `NativeRoute.provider` writes it: this runner uses both Candle and Burn.
pub const ENGINE: &str = "candle-burn";
/// The model id.
pub const MODEL_ID: &str = "kandinsky-imagesr-2.0";
/// The model's name for people (the credit line, not an interface label).
pub const MODEL_LABEL: &str = "Kandinsky ImageSR 2.0, by Kandinsky Lab";
/// The request option that sets the strength: a whole number from 0 to [`MAX_CREATIVITY`].
pub const CREATIVITY_PARAM: &str = "creativity";

/// The publisher's transformer file (BF16, 7.9 GB), renamed; its siblings sit beside it.
pub const TRANSFORMER_FILE: &str = "kandinsky-imagesr-2.0-transformer.safetensors";
/// RePixel's 8-bit transformer file ([`quantize_transformer`]), the one an install keeps and the store names.
pub const QUANTIZED_FILE: &str = "kandinsky-imagesr-2.0-transformer-q8.safetensors";
/// The VAE's file (the publisher's `vae/diffusion_pytorch_model.safetensors`).
pub const VAE_FILE: &str = "kandinsky-imagesr-2.0-vae.safetensors";
/// The transformer's configuration (the publisher's `transformer/config.json`).
pub const CONFIG_FILE: &str = "kandinsky-imagesr-2.0-transformer.json";

/// The VAE latent's scale (its configuration's `scaling_factor`); the pipeline applies no shift.
pub(crate) const SCALING: f32 = 0.3611;

/// Why loading stopped.
#[derive(Debug, Error)]
pub enum LoadError {
    #[error(transparent)]
    Weights(#[from] WeightsError),
    #[error("{0}")]
    Card(String),
}

impl From<candle_core::Error> for LoadError {
    fn from(e: candle_core::Error) -> Self {
        LoadError::Card(e.to_string())
    }
}

/// Why a tile stopped.
#[derive(Debug)]
pub(crate) enum Fault {
    Cancelled,
    Load(LoadError),
    Failed(String),
}

impl From<candle_core::Error> for Fault {
    fn from(e: candle_core::Error) -> Self {
        Fault::Failed(e.to_string())
    }
}

/// The runners this crate offers, for an `EngineRegistry`.
pub fn runners() -> Vec<Arc<dyn craft_ai_engine::ModelRunner>> {
    let fine_detail =
        Version::ALL.into_iter().filter_map(|v| DiffusionRunner::for_version(v).ok()).map(|r| Arc::new(r) as Arc<dyn craft_ai_engine::ModelRunner>);
    let klein = KleinRunner::new().ok().map(|r| Arc::new(r) as Arc<dyn craft_ai_engine::ModelRunner>);
    fine_detail.chain(klein).collect()
}
