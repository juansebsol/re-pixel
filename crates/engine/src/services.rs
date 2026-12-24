//! Services the engine uses from lower layers, as traits. The image I/O layer implements [`ImageProbe`] over
//! the shared Craft codecs; tests implement it with fixtures.

use repixel_core::{Dimensions, UpscaleModel};
use repixel_enhancement::{FaceRestorer, TileRunner};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use thiserror::Error;

/// What reading an image's header tells the engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbedImage {
    /// The image's size, after its orientation is applied.
    pub dimensions: Dimensions,
    /// The detected format, lower case (`"png"`, `"jpeg"`), from the file's signature, not its extension.
    pub format: String,
    /// The file's size in bytes.
    pub file_bytes: u64,
    /// Bits per sample, when the header says.
    pub bits_per_sample: Option<u8>,
    /// The colour model (`"RGB"`, `"Gray"`, `"CMYK"` …), when the header says.
    pub color_model: Option<String>,
    /// Whether the image has an alpha channel, when the header says.
    pub has_alpha: Option<bool>,
}

impl ProbedImage {
    /// An image of `dimensions` in `format`, with nothing else known.
    pub fn new(dimensions: Dimensions, format: impl Into<String>) -> Self {
        ProbedImage { dimensions, format: format.into(), file_bytes: 0, bits_per_sample: None, color_model: None, has_alpha: None }
    }
}

/// Why an image could not be probed.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{0}")]
pub struct ProbeError(pub String);

/// Reads an image's header without decoding its pixels.
pub trait ImageProbe: Send + Sync {
    /// Identifies the file at `path` by its signature and reads its size. Must not panic on malformed files.
    fn probe(&self, path: &Path) -> Result<ProbedImage, ProbeError>;
}

/// The image probe over the shared Craft codecs (`repixel-image-io`): signature detection, header-only size
/// with EXIF orientation applied, and the import limits.
#[derive(Debug, Clone, Default)]
pub struct CodecProbe {
    /// The import limits.
    pub limits: repixel_image_io::ImportLimits,
}

impl ImageProbe for CodecProbe {
    fn probe(&self, path: &Path) -> Result<ProbedImage, ProbeError> {
        let info = repixel_image_io::probe(path, &self.limits).map_err(|e| ProbeError(e.to_string()))?;
        Ok(ProbedImage {
            dimensions: info.dimensions,
            format: info.format.name().to_owned(),
            file_bytes: info.file_bytes,
            bits_per_sample: info.bits_per_sample,
            color_model: info.color_model.map(str::to_owned),
            has_alpha: info.has_alpha,
        })
    }
}

/// The services installed in an engine. Each is optional: a command whose service is missing reports
/// [`crate::EngineError::Unavailable`].
#[derive(Default)]
pub struct Services {
    /// Reads image headers for `file.open`.
    pub probe: Option<Box<dyn ImageProbe>>,
    /// The shared Craft AI client, for `models.status` and `models.install`.
    pub inference: Option<Arc<repixel_inference::Inference>>,
    /// What runs each model's tiles for `enhance.run`: the shared client in the app, stand-ins in tests.
    pub upscalers: BTreeMap<UpscaleModel, Arc<dyn TileRunner>>,
    /// What finds and restores faces when face restoration is on: the shared client in the app, a stand-in in tests.
    pub faces: Option<Arc<dyn FaceRestorer>>,
    /// What repairs compression (a 1× model) before enlarging, when that is on.
    pub repair: Option<Arc<dyn TileRunner>>,
    /// What redraws tiles without dust and scratches, when they are to be removed.
    pub dust: Option<Arc<dyn TileRunner>>,
    /// What draws a black and white picture in colour, when it is to be colorized.
    pub colorize: Option<Arc<dyn TileRunner>>,
}

impl Services {
    /// No services: the commands that only change settings work, the rest report themselves unavailable.
    pub fn none() -> Self {
        Services::default()
    }

    /// The services this build has: the shared codecs for images, and the shared AI client when it could be set
    /// up (its absence is reported by `models.status`, not an error).
    pub fn standard(inference: Option<repixel_inference::Inference>) -> Self {
        let services = Services { probe: Some(Box::new(CodecProbe::default())), ..Services::default() };
        match inference {
            Some(inference) => services.with_inference(inference),
            None => services,
        }
    }

    /// With the shared AI client, which also runs the upscaler's tiles.
    pub fn with_inference(mut self, inference: repixel_inference::Inference) -> Self {
        let inference = Arc::new(inference);
        for model in UpscaleModel::EVERY {
            self.upscalers.insert(model, Arc::new(repixel_enhancement::ModelTiles::new(inference.clone(), model)));
        }
        self.faces = Some(Arc::new(repixel_enhancement::ModelFaces::new(inference.clone())));
        self.repair = Some(Arc::new(repixel_enhancement::RepairTiles::new(inference.clone())));
        self.dust = Some(Arc::new(repixel_enhancement::DustTiles::new(inference.clone())));
        self.colorize = Some(Arc::new(repixel_enhancement::ColorTiles::new(inference.clone())));
        self.inference = Some(inference);
        self
    }

    /// With `runner` for the General model (tests use a stand-in).
    pub fn with_upscaler(self, runner: Arc<dyn TileRunner>) -> Self {
        self.with_upscaler_for(UpscaleModel::General, runner)
    }

    /// With `runner` for `model`.
    pub fn with_upscaler_for(mut self, model: UpscaleModel, runner: Arc<dyn TileRunner>) -> Self {
        self.upscalers.insert(model, runner);
        self
    }

    /// With `runner` for removing dust and scratches.
    pub fn with_dust(mut self, runner: Arc<dyn TileRunner>) -> Self {
        self.dust = Some(runner);
        self
    }

    /// With `runner` for colorizing.
    pub fn with_colorize(mut self, runner: Arc<dyn TileRunner>) -> Self {
        self.colorize = Some(runner);
        self
    }

    /// With `restorer` for faces.
    pub fn with_faces(mut self, restorer: Arc<dyn FaceRestorer>) -> Self {
        self.faces = Some(restorer);
        self
    }

    /// With `probe` for `file.open`.
    pub fn with_probe(mut self, probe: impl ImageProbe + 'static) -> Self {
        self.probe = Some(Box::new(probe));
        self
    }
}
