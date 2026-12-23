//! Whether a black and white picture is colorized.

use serde::{Deserialize, Serialize};

/// Whether a picture is colorized, and what else is done to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Colorize {
    /// It keeps the colours it has.
    #[default]
    Off,
    /// It is colorized first, then enlarged.
    First,
    /// It is colorized and nothing else is done: it keeps its size and its light.
    Only,
}

/// How strong the colours are at first, in percent of what the model draws. The model's own are too strong for skin; at
/// this strength skin came closest to the colours photographs really had without the rest growing dull
/// (docs/design/colorize.md).
pub const DEFAULT_COLOR_STRENGTH: u8 = 75;
