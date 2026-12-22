//! What is done about dust and scratches, as on a scan of film.

use serde::{Deserialize, Serialize};

/// Whether dust and scratches are removed, and what else is done to the picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DustRemoval {
    /// They are left as they are.
    #[default]
    Off,
    /// They are removed first, then the picture is enlarged.
    First,
    /// They are removed and nothing else is done: the picture keeps its size, and every other pixel stays as it was.
    Only,
}
