//! The session state the engine owns.

use repixel_core::{ComparisonMode, Dimensions, EnhanceSettings, ImageId, JobId, JobState, Orientation, PhotoVersion, Region, Straighten};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// One image in the queue.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageEntry {
    /// Its id in this session.
    pub id: ImageId,
    /// Where it was opened from. Never reported to automation (see [`ImageSummary`]).
    pub path: PathBuf,
    /// Its size.
    pub dimensions: Dimensions,
    /// Its detected format.
    pub format: String,
    /// The file's size in bytes.
    pub file_bytes: u64,
    /// Bits per sample, when known.
    pub bits_per_sample: Option<u8>,
    /// The colour model, when known.
    pub color_model: Option<String>,
    /// Whether it has alpha, when known.
    pub has_alpha: Option<bool>,
    /// Its enhanced result, when one was made (the pixels are held by the engine: [`crate::Engine::result`]).
    pub result: Option<ResultInfo>,
    /// The settings it is enhanced with.
    pub settings: EnhanceSettings,
    /// The part of it that is enhanced, in the pixels of the picture as it is turned (`orientation`); the whole
    /// image when `None`. Its own, never shared with other images.
    pub crop: Option<Region>,
    /// How the picture is turned and mirrored before it is cropped and enhanced. Its own, never shared.
    pub orientation: Orientation,
    /// The fine turn that levels the picture, after `orientation` and before the crop. Its own, never shared.
    pub straighten: Straighten,
}

impl ImageEntry {
    /// The picture's size as it is turned: `dimensions`, with width and height swapped after a quarter turn.
    pub fn picture(&self) -> Dimensions {
        self.orientation.size(self.dimensions)
    }

    /// The size of the picture that is enhanced: the crop's, or the whole turned picture's.
    pub fn input(&self) -> Dimensions {
        self.crop.map_or(self.picture(), Region::size)
    }

    /// The file name, for display and reports.
    pub fn file_name(&self) -> String {
        self.path.file_name().map_or_else(|| self.id.to_string(), |n| n.to_string_lossy().into_owned())
    }

    /// What reports about this image say.
    pub fn summary(&self) -> ImageSummary {
        ImageSummary {
            id: self.id,
            name: self.file_name(),
            width: self.dimensions.width(),
            height: self.dimensions.height(),
            format: self.format.clone(),
            file_bytes: self.file_bytes,
            bits_per_sample: self.bits_per_sample,
            color_model: self.color_model.clone(),
            has_alpha: self.has_alpha,
            result: self.result.clone(),
            settings: self.settings,
            crop: self.crop,
            orientation: self.orientation,
            straighten: self.straighten,
        }
    }
}

/// An image as reports describe it: the file name, not the path.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageSummary {
    /// Its id.
    pub id: ImageId,
    /// The file name.
    pub name: String,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Detected format.
    pub format: String,
    /// File size in bytes.
    pub file_bytes: u64,
    /// Bits per sample, when known.
    pub bits_per_sample: Option<u8>,
    /// Colour model, when known.
    pub color_model: Option<String>,
    /// Whether it has alpha, when known.
    pub has_alpha: Option<bool>,
    /// Its enhanced result, when one was made.
    pub result: Option<ResultInfo>,
    /// The settings it is enhanced with.
    #[serde(default)]
    pub settings: EnhanceSettings,
    /// The part of it that is enhanced; the whole image when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crop: Option<Region>,
    /// How it is turned and mirrored before it is cropped; as it is when absent.
    #[serde(default, skip_serializing_if = "Orientation::is_identity")]
    pub orientation: Orientation,
    /// The fine turn that levels it, in degrees clockwise; level when absent.
    #[serde(default, skip_serializing_if = "Straighten::is_level")]
    pub straighten: Straighten,
}

/// An enhanced result, as reports describe it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResultInfo {
    /// The job that made it.
    pub job: JobId,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// The model's name.
    pub model: String,
    /// The native scale the model ran at (1, 2 or 4).
    #[serde(default)]
    pub scale: u32,
    /// The fine-detail model's strength, 0 to 8; absent for a model that takes none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub creativity: Option<u8>,
    /// How long the job took, decoding included, in seconds.
    pub seconds: f32,
    /// How many times the picture was shrunk to its real detail first (1: not shrunk).
    pub detail: u32,
    /// How many model passes ran.
    pub passes: u32,
    /// How many faces were restored (0 when face restoration was off).
    #[serde(default)]
    pub faces: u32,
    /// How many pixels removing dust and scratches changed (0: it found none); absent when it was off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dust_pixels: Option<u64>,
    /// How strong its colours are, in percent of what the model drew, when it was colorized: they are a guess, not the ones
    /// that were there. Absent when it was not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_strength: Option<u8>,
    /// The part of the image it was made from; the whole image when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crop: Option<Region>,
    /// How the image was turned and mirrored before it was cropped; as it is when absent.
    #[serde(default, skip_serializing_if = "Orientation::is_identity")]
    pub orientation: Orientation,
    /// The fine turn that levelled it, in degrees clockwise; level when absent.
    #[serde(default, skip_serializing_if = "Straighten::is_level")]
    pub straighten: Straighten,
    /// The file it was last saved as (the name, never the folder).
    pub saved_as: Option<String>,
    /// Whether its pixels are still held. A saved result may be released to make room for newer ones.
    pub in_memory: bool,
}

/// What a job does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobKind {
    /// Enlarges an image.
    Enhance,
    /// Writes an image's result to a file.
    Export,
    /// Downloads a model from its publisher and installs it.
    Download,
}

/// One job, as the queue and reports describe it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobEntry {
    /// Its id.
    pub id: JobId,
    /// What it does.
    pub kind: JobKind,
    /// The image it works on (none for a model download).
    pub image: Option<ImageId>,
    /// That image's file name, or the model's name for a download.
    pub name: String,
    /// Where it stands.
    pub state: JobState,
    /// Whether stopping it was asked for (it stops at the next tile, or as soon as the model lets go).
    pub cancel_requested: bool,
    /// What it made, for a finished export: the file's name (never its folder).
    pub output: Option<String>,
    /// That file's size in bytes.
    pub output_bytes: Option<u64>,
    /// What a finished export's format could not keep.
    pub warnings: Vec<String>,
    /// About how many seconds a running enhancement has left, where its tiles' time is known (measured in this
    /// session, or typical for the fine-detail model).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seconds_left: Option<f32>,
    /// Why a failed download's files did not all arrive, and which are still to come, where they can be downloaded
    /// in a browser and installed from there (`models.install_files`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub problem: Option<repixel_core::DownloadProblem>,
}

/// The engine's state. Read it through [`crate::Engine::state`]; change it only with commands.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct State {
    /// The queue, in the order images were opened.
    pub images: Vec<ImageEntry>,
    /// The selected image, if any: the one the viewport shows and the panel edits (the lead of `selection`).
    pub selected: Option<ImageId>,
    /// Every selected image, in the queue's order: what Enhance and Export run on, and what setting changes apply to.
    /// Holds `selected` whenever there is one.
    pub selection: Vec<ImageId>,
    /// The settings an image opened next starts with: the last ones chosen.
    pub settings: EnhanceSettings,
    /// How the viewport compares the source with the result.
    pub comparison: ComparisonMode,
    /// Which model "Photo" runs, for every image: chosen in Preferences (`models.set_photo_version`).
    pub photo_version: PhotoVersion,
    /// Every job of the session, oldest first.
    pub jobs: Vec<JobEntry>,
}

impl State {
    /// The image with this id.
    pub fn image(&self, id: ImageId) -> Option<&ImageEntry> {
        self.images.iter().find(|i| i.id == id)
    }

    /// The selected image.
    pub fn selected_image(&self) -> Option<&ImageEntry> {
        self.selected.and_then(|id| self.image(id))
    }

    /// The settings the panel shows and the setting commands change: the selected image's, or with none selected,
    /// the ones the next image opened starts with.
    pub fn current(&self) -> EnhanceSettings {
        self.selected_image().map_or(self.settings, |i| i.settings)
    }

    /// The job with this id.
    pub fn job(&self, id: JobId) -> Option<&JobEntry> {
        self.jobs.iter().find(|j| j.id == id)
    }

    /// The unfinished job of `kind` for `image`, if any.
    pub fn active_job(&self, image: ImageId, kind: JobKind) -> Option<&JobEntry> {
        self.jobs.iter().find(|j| j.image == Some(image) && j.kind == kind && !j.state.is_final())
    }
}
