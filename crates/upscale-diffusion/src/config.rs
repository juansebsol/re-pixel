//! The transformer's published configuration (`transformer/config.json`), checked, and the strength table.

use crate::weights::WeightsError;
use serde::Deserialize;
use std::path::Path;

/// The scales the model runs at.
pub const SCALES: [u32; 3] = [1, 2, 4];
/// The strength levels a request may ask for, 0 (closest to the picture) to 8 (most new detail).
pub const MAX_CREATIVITY: u32 = 8;
/// The strength used when a request names none: the publisher's default.
pub const DEFAULT_CREATIVITY: u32 = 4;

/// The timestep each strength level runs at, per scale. These are the publisher's calibrated presets (its pipeline's
/// creativity table, kandinsky-image-sr 1.1.3, MIT); each must be one of the transformer's baked timesteps.
const TIMESTEPS: [(u32, [f64; 9]); 3] = [
    (1, [0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118]),
    (2, [0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30]),
    (4, [0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38]),
];

/// The timestep for `scale` at strength `creativity`; `None` for a scale or level the model does not have.
pub fn timestep(scale: u32, creativity: u32) -> Option<f64> {
    TIMESTEPS.iter().find(|(s, _)| *s == scale).and_then(|(_, t)| t.get(creativity as usize).copied())
}

/// The fields of the published configuration the network needs.
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct Config {
    pub(crate) model_dim: usize,
    pub(crate) ff_dim: usize,
    pub(crate) num_visual_blocks: usize,
    pub(crate) in_visual_dim: usize,
    pub(crate) out_visual_dim: usize,
    pub(crate) time_dim: usize,
    pub(crate) patch_size: [usize; 3],
    /// Head width split across the rotary axes (time, height, width).
    pub(crate) axes_dims: [usize; 3],
    pub(crate) baked_timesteps: Vec<f64>,
    pub(crate) baked_latent_size: usize,
    #[serde(default)]
    pub(crate) baked_visual_modulation: bool,
    #[serde(default)]
    pub(crate) visual_cond: bool,
    /// The light version only: each block's attention heads and feed-forward width, which differ from block to block.
    #[serde(default)]
    pub(crate) flash_layout: Option<Vec<[usize; 2]>>,
}

/// The block before which the light version's bridge layer runs: where the publisher took blocks out.
pub(crate) const BRIDGE_BLOCK: usize = 35;

/// The latent channels of the VAE this transformer was trained with.
pub(crate) const LATENT_CHANNELS: usize = 16;
/// The VAE's spatial factor: a 1024-px tile is a 128 × 128 latent.
pub(crate) const VAE_FACTOR: usize = 8;
/// The largest latent the runner accepts (a 1024-px tile).
const MAX_LATENT: usize = 128;

impl Config {
    /// Reads and checks the configuration at `path`.
    pub(crate) fn read(path: &Path) -> Result<Config, WeightsError> {
        let name = path.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
        let text = std::fs::read(path).map_err(|_| WeightsError::Unreadable(name.clone()))?;
        let config: Config = serde_json::from_slice(&text).map_err(|e| WeightsError::Config(format!("{name} is not this model's configuration: {e}")))?;
        config.check().map_err(|why| WeightsError::Config(format!("{name}: {why}")))?;
        Ok(config)
    }

    fn check(&self) -> Result<(), String> {
        if self.patch_size != [1, 2, 2] {
            return Err("only 2 × 2 patches are supported".to_owned());
        }
        if self.in_visual_dim != LATENT_CHANNELS || self.out_visual_dim != LATENT_CHANNELS {
            return Err(format!("the latent must have {LATENT_CHANNELS} channels"));
        }
        if !self.baked_visual_modulation || self.visual_cond {
            return Err("only the baked form without a visual condition is supported".to_owned());
        }
        if self.axes_dims.iter().any(|d| *d == 0 || d % 2 != 0) {
            return Err("each rotary axis needs an even, non-zero width".to_owned());
        }
        let head = self.axes_dims.into_iter().try_fold(0usize, usize::checked_add).ok_or("the rotary axes are too wide")?;
        if self.model_dim == 0 || !self.model_dim.is_multiple_of(head) || self.ff_dim == 0 || self.num_visual_blocks == 0 || self.time_dim == 0 {
            return Err("the widths do not fit together".to_owned());
        }
        // Modulation is six model widths. Light's joined projections use at most three.
        if self.model_dim.checked_mul(6).is_none() {
            return Err("the model is too wide for its modulation table".to_owned());
        }
        if self.baked_latent_size < 2 || !self.baked_latent_size.is_multiple_of(2) || self.baked_latent_size > MAX_LATENT {
            return Err(format!("the latent side must be even and at most {MAX_LATENT}"));
        }
        if self.baked_timesteps.is_empty() || self.baked_timesteps.iter().any(|t| !(0.0..1.0).contains(t)) {
            return Err("the baked timesteps must lie between 0 and 1".to_owned());
        }
        let Some(layout) = &self.flash_layout else { return Ok(()) };
        if layout.len() != self.num_visual_blocks || layout.len() <= BRIDGE_BLOCK {
            return Err("the layout does not list this model's blocks".to_owned());
        }
        if layout.iter().any(|&[heads, ff]| heads == 0 || heads > self.model_dim / head || ff == 0 || ff > self.ff_dim) {
            return Err("a block of the layout is wider than the model".to_owned());
        }
        Ok(())
    }

    /// Whether this is the light version: blocks of different widths, neighbourhood attention and a bridge layer.
    pub(crate) fn is_light(&self) -> bool {
        self.flash_layout.is_some()
    }

    /// Block `i`'s attention heads and feed-forward width.
    pub(crate) fn block(&self, i: usize) -> (usize, usize) {
        match self.flash_layout.as_ref().and_then(|l| l.get(i)) {
            Some(&[heads, ff]) => (heads, ff),
            None => (self.model_dim / self.head_dim(), self.ff_dim),
        }
    }

    /// The head width (the sum of the rotary axes).
    pub(crate) fn head_dim(&self) -> usize {
        self.axes_dims.iter().sum()
    }

    /// The output tile side in pixels.
    pub(crate) fn tile(&self) -> usize {
        self.baked_latent_size * VAE_FACTOR
    }

    /// The row of the baked tables for timestep `t`.
    pub(crate) fn row(&self, t: f64) -> Option<usize> {
        self.baked_timesteps.iter().position(|b| (b - t).abs() <= 1e-6)
    }
}
