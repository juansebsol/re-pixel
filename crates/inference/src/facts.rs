//! What a model is, for the person choosing it: its name and maker, how large it is, the precision RePixel keeps it in,
//! how it works and what its publisher says of its training. Written from the publishers' pages and RePixel's own
//! measurements (`docs/model-support.md`, `docs/design/kandinsky-imagesr.md`); shown beside the model's download.

use crate::download::Downloadable;
use repixel_core::UpscaleModel;

/// A second network a model runs with, such as the decoder that turns its result back into a picture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelPart {
    /// What it is ("FLUX.1-schnell VAE").
    pub name: String,
    /// Who made it.
    pub maker: String,
    /// How many parameters it has.
    pub parameters: u64,
}

/// What a model is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelFacts {
    /// Its name as its publisher gives it ("Kandinsky ImageSR 2.0").
    pub name: String,
    /// Who made it.
    pub maker: String,
    /// How many parameters its main network has, where the publisher or RePixel's measurement says.
    pub parameters: Option<u64>,
    /// The second network it runs with, where it has one.
    pub decoder: Option<ModelPart>,
    /// The precision of the publisher's file, where RePixel converts it to another when installing ("BF16").
    pub published_precision: Option<String>,
    /// The precision RePixel keeps its weights in ("8-bit").
    pub precision: Option<String>,
    /// How it works, in a sentence.
    pub method: Option<String>,
    /// The scales it enlarges by; empty for a model that does not enlarge.
    pub scales: Vec<u32>,
    /// What its publisher says of its training data.
    pub training: Option<String>,
}

/// The facts of `what`, which its download window shows before anything is fetched. The parameters are the count of the
/// published weights.
pub fn model_facts(what: Downloadable) -> ModelFacts {
    match what {
        Downloadable::Upscaler(UpscaleModel::General) => ModelFacts {
            scales: vec![4],
            training: Some(REAL_ESRGAN_TRAINING.to_owned()),
            ..network(
                "Real-ESRGAN General v3",
                "Xintao Wang and others",
                1_213_296,
                "A small convolutional network (SRVGGNetCompact). Its second file keeps more of the grain; Denoise sets how much of each is used.",
            )
        },
        Downloadable::Upscaler(UpscaleModel::Photo) => ModelFacts {
            scales: vec![4],
            training: Some("The maker's own BHI dataset: 390,035 image tiles, with noise, blur, and JPEG and WebP compression added.".to_owned()),
            ..network("4xBHI DAT2 real", "Philip Hofmann", 11_227_575, "A transformer network (DAT2).")
        },
        Downloadable::Upscaler(UpscaleModel::PhotoFast) => ModelFacts {
            scales: vec![4],
            training: Some(REAL_ESRGAN_TRAINING.to_owned()),
            ..network("Real-ESRGAN x4plus", "Xintao Wang and others", 16_697_987, "A large convolutional network (RRDBNet, 23 blocks).")
        },
        Downloadable::Upscaler(UpscaleModel::WebPhoto) => ModelFacts {
            scales: vec![4],
            training: Some("The Nomos-v2 dataset: 6,000 images, with noise, lens blur, and JPEG and WebP compression added.".to_owned()),
            ..network("4xNomosWebPhoto RealPLKSR", "Philip Hofmann", 7_389_680, REAL_PLKSR)
        },
        Downloadable::Upscaler(UpscaleModel::Art) => ModelFacts {
            scales: vec![4],
            training: Some(NOT_DESCRIBED.to_owned()),
            ..network("Real-ESRGAN Anime v3", "Xintao Wang and others", 621_424, "A very small convolutional network (SRVGGNetCompact), made for anime video.")
        },
        Downloadable::Upscaler(UpscaleModel::Text) => ModelFacts {
            scales: vec![2],
            training: Some("8,000 images; the publisher does not say which.".to_owned()),
            ..network("2x Text2HD RealPLKSR", "asterixcool", 7_368_908, REAL_PLKSR)
        },
        Downloadable::Repair => ModelFacts {
            training: Some("The Nomos-v2 dataset: 6,000 images, with JPEG compression added.".to_owned()),
            ..network("1xDeJPG RealPLKSR", "Philip Hofmann", 7_363_715, REAL_PLKSR)
        },
        Downloadable::Upscaler(UpscaleModel::FineDetail) => ModelFacts {
            name: "Kandinsky ImageSR 2.0".to_owned(),
            maker: "Kandinsky Lab".to_owned(),
            parameters: Some(3_960_000_000),
            decoder: Some(ModelPart { name: "FLUX.1-schnell VAE".to_owned(), maker: "Black Forest Labs".to_owned(), parameters: 84_000_000 }),
            published_precision: Some("BF16".to_owned()),
            precision: Some("8-bit".to_owned()),
            method: Some("One-step diffusion: the same picture always gives the same result.".to_owned()),
            scales: vec![1, 2, 4],
            training: Some(NOT_DESCRIBED.to_owned()),
        },
        Downloadable::Faces => ModelFacts {
            name: "GFPGAN v1.4".to_owned(),
            maker: "TencentARC".to_owned(),
            parameters: None,
            decoder: None,
            published_precision: None,
            precision: Some("32-bit float".to_owned()),
            method: Some("Rebuilds each face from what it learned of faces (a StyleGAN2 prior); features can change a little.".to_owned()),
            scales: Vec::new(),
            training: None,
        },
        Downloadable::Dust => ModelFacts {
            name: "FLUX.2 [klein] 4B".to_owned(),
            maker: "Black Forest Labs".to_owned(),
            parameters: Some(3_880_000_000),
            decoder: Some(ModelPart { name: "FLUX.2 VAE".to_owned(), maker: "Black Forest Labs".to_owned(), parameters: 84_000_000 }),
            published_precision: None,
            precision: Some("4-bit".to_owned()),
            method: Some(
                "Diffusion in two steps, told to remove dust and scratches. Only the places it cleaned are kept; every other pixel stays as it was.".to_owned(),
            ),
            scales: Vec::new(),
            training: Some(NOT_DESCRIBED.to_owned()),
        },
    }
}

/// What Real-ESRGAN's authors say they trained its photo models on.
const REAL_ESRGAN_TRAINING: &str = "DF2K and OST, photo collections published for research.";
const NOT_DESCRIBED: &str = "Not described by the publisher.";
const REAL_PLKSR: &str = "A convolutional network with large kernels (RealPLKSR).";

/// A model of one network, kept in the 32-bit weights it is published in.
fn network(name: &str, maker: &str, parameters: u64, method: &str) -> ModelFacts {
    ModelFacts {
        name: name.to_owned(),
        maker: maker.to_owned(),
        parameters: Some(parameters),
        decoder: None,
        published_precision: None,
        precision: Some("32-bit float".to_owned()),
        method: Some(method.to_owned()),
        scales: Vec::new(),
        training: None,
    }
}
