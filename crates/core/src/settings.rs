//! The settings an enhancement runs with: size, real detail, model, faces and sharpening. Each open image keeps its
//! own, so one batch can mix models and sizes; an image opened later starts with the last settings chosen.

use crate::{
    Colorize, CoreError, DEFAULT_COLOR_STRENGTH, DEFAULT_CREATIVITY, Dimensions, DustRemoval, FaceRestore, MAX_CREATIVITY, ScaleRequest, SourceDetail,
    UpscaleModel,
};
use serde::{Deserialize, Serialize};

/// One image's enhancement settings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EnhanceSettings {
    /// The output size asked for.
    pub scale: ScaleRequest,
    /// What the enhancement treats as the picture's real detail.
    pub detail: SourceDetail,
    /// The model that enlarges it.
    pub model: UpscaleModel,
    /// Whether faces are restored after enlarging, and how strongly.
    pub faces: FaceRestore,
    /// How much the enlarged picture is sharpened, in percent (0: not at all).
    pub sharpen: u8,
    /// How strongly the General model removes noise, in percent: 100 is the model as published, lower keeps more of
    /// the picture's grain (its weights blended with its weak-denoise sibling's). Other models ignore it.
    pub denoise: u8,
    /// How strongly JPEG artefacts are repaired before enlarging, in percent (0: not at all; needs the repair model).
    pub compression: u8,
    /// Whether dust and scratches are removed (needs the dust model), and whether anything else is done.
    pub dust: DustRemoval,
    /// Whether a black and white picture is colorized (needs the dust model, which does both), and whether anything else is
    /// done.
    pub colorize: Colorize,
    /// How strong its colours are, in percent of what the model draws.
    pub color_strength: u8,
    /// How much new detail the fine-detail model draws, 0 (closest to the picture) to [`MAX_CREATIVITY`]. Other
    /// models ignore it.
    pub creativity: u8,
}

impl Default for EnhanceSettings {
    fn default() -> Self {
        EnhanceSettings {
            scale: ScaleRequest::default(),
            detail: SourceDetail::default(),
            model: UpscaleModel::default(),
            faces: FaceRestore::default(),
            sharpen: 0,
            denoise: 100,
            compression: 0,
            dust: DustRemoval::default(),
            colorize: Colorize::default(),
            color_strength: DEFAULT_COLOR_STRENGTH,
            creativity: DEFAULT_CREATIVITY,
        }
    }
}

impl EnhanceSettings {
    /// Checks values that came from outside (JSON).
    pub fn validate(&self) -> Result<(), CoreError> {
        self.scale.validate()?;
        self.detail.validate()?;
        self.faces.validate()?;
        if self.sharpen > 100 {
            return Err(CoreError::InvalidSharpen(self.sharpen));
        }
        if self.denoise > 100 {
            return Err(CoreError::InvalidDenoise(self.denoise));
        }
        if self.compression > 100 {
            return Err(CoreError::InvalidCompression(self.compression));
        }
        if self.color_strength > 100 {
            return Err(CoreError::InvalidColorStrength(self.color_strength));
        }
        if self.creativity > MAX_CREATIVITY {
            return Err(CoreError::InvalidCreativity(self.creativity));
        }
        Ok(())
    }

    /// Whether the picture is enlarged: not when removing dust and scratches or colorizing is all that is to be done.
    pub fn enlarges(&self) -> bool {
        self.dust != DustRemoval::Only && self.colorize != Colorize::Only
    }

    /// The size of the result for a picture of `source`'s size: what `scale` asks for, or `source` itself when the picture
    /// is not enlarged.
    pub fn target_for(&self, source: Dimensions) -> Result<Dimensions, CoreError> {
        if self.enlarges() { self.scale.target_for(source) } else { Ok(source) }
    }

    /// How strong the colours are (0 to 1) when the picture is colorized, or `None` when it is not.
    pub fn color_fraction(&self) -> Option<f32> {
        (self.colorize != Colorize::Off).then(|| f32::from(self.color_strength.min(100)) / 100.0)
    }

    /// The compression repair's strength (0 to 1), or `None` when it is off.
    pub fn compression_fraction(&self) -> Option<f32> {
        (self.compression > 0).then(|| f32::from(self.compression.min(100)) / 100.0)
    }

    /// The denoise strength the General model runs at (0 to 1), or `None` for a model that takes none.
    pub fn denoise_fraction(&self) -> Option<f32> {
        (self.model == UpscaleModel::General).then(|| f32::from(self.denoise.min(100)) / 100.0)
    }

    /// The strength the fine-detail model runs at, or `None` for a model that takes none.
    pub fn creativity_level(&self) -> Option<u32> {
        (self.model == UpscaleModel::FineDetail).then(|| u32::from(self.creativity.min(MAX_CREATIVITY)))
    }

    /// The sharpening as a fraction, 0 to 1.
    pub fn sharpen_fraction(&self) -> f32 {
        f32::from(self.sharpen.min(100)) / 100.0
    }
}
