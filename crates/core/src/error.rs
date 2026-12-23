//! Errors of the L0 contracts. Each names the rule the value broke, so callers can report it as it is.

use thiserror::Error;

/// A value that breaks one of the contracts' rules.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum CoreError {
    /// A width or height of zero.
    #[error("an image needs a width and a height of at least one pixel (got {width} x {height})")]
    EmptyDimensions { width: u32, height: u32 },
    /// One edge above [`crate::MAX_EDGE`].
    #[error("an image edge may be at most {max} pixels (got {width} x {height})")]
    EdgeTooLong { width: u32, height: u32, max: u32 },
    /// More pixels than [`crate::MAX_PIXELS`].
    #[error("an image may have at most {max} pixels (got {pixels})")]
    TooManyPixels { pixels: u64, max: u64 },
    /// A scale factor that is not finite or not above zero.
    #[error("a scale factor must be a finite number above zero (got {0})")]
    InvalidScaleFactor(String),
    /// A model scale RePixel does not run.
    #[error("a native model scale must be 1, 2 or 4 (got {0})")]
    UnsupportedNativeScale(u32),
    /// A source-detail shrink outside 2 to 4.
    #[error("a source-detail shrink must be 2, 3 or 4 (got {0})")]
    InvalidShrink(u32),
    /// A face restoration strength above 100 percent.
    #[error("face restoration strength must be between 0 and 100 percent (got {0})")]
    InvalidFaceStrength(u8),
    /// A sharpening amount above 100 percent.
    #[error("sharpening must be between 0 and 100 percent (got {0})")]
    InvalidSharpen(u8),
    /// A denoise strength above 100 percent.
    #[error("denoise must be between 0 and 100 percent (got {0})")]
    InvalidDenoise(u8),
    /// A compression repair strength above 100 percent.
    #[error("compression repair must be between 0 and 100 percent (got {0})")]
    InvalidCompression(u8),
    /// A color strength above 100 percent.
    #[error("color strength must be between 0 and 100 percent (got {0})")]
    InvalidColorStrength(u8),

    #[error("the fine-detail strength must be a whole number from 0 to 8 (got {0})")]
    InvalidCreativity(u8),
    /// A JPEG quality outside 1 to 100.
    #[error("JPEG quality must be between 1 and 100 (got {0})")]
    InvalidJpegQuality(u8),
    /// A crop that reaches past the picture's edges.
    #[error("the crop ({crop}) reaches past the picture ({picture})")]
    CropOutside { crop: String, picture: String },
    /// A crop ratio with a side of zero or above [`crate::MAX_RATIO_SIDE`].
    #[error("a crop ratio needs two whole numbers from 1 to {max}, as in 16:9 (got {width}:{height})")]
    InvalidRatio { width: u32, height: u32, max: u32 },
    /// More than three quarter turns.
    #[error("an orientation turns 0 to 3 quarters clockwise (got {0})")]
    InvalidTurns(u8),
    /// A fine turn that is not a number from −45 to 45 degrees.
    #[error("a straightening turn must be between -45 and 45 degrees (got {0})")]
    InvalidStraighten(String),
}
