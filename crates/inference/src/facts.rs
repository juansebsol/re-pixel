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

/// The facts of `what`, for the models whose download window shows them first: the fine-detail model, the dust
/// model and the face model. The others download in one click and have none.
pub fn model_facts(what: Downloadable) -> Option<ModelFacts> {
    match what {
        Downloadable::Upscaler(UpscaleModel::FineDetail) => Some(ModelFacts {
            name: "Kandinsky ImageSR 2.0".to_owned(),
            maker: "Kandinsky Lab".to_owned(),
            parameters: Some(3_960_000_000),
            decoder: Some(ModelPart { name: "FLUX.1-schnell VAE".to_owned(), maker: "Black Forest Labs".to_owned(), parameters: 84_000_000 }),
            published_precision: Some("BF16".to_owned()),
            precision: Some("8-bit".to_owned()),
            method: Some("One-step diffusion: the same picture always gives the same result.".to_owned()),
            scales: vec![1, 2, 4],
            training: Some("Not described by the publisher.".to_owned()),
        }),
        Downloadable::Faces => Some(ModelFacts {
            name: "GFPGAN v1.4".to_owned(),
            maker: "TencentARC".to_owned(),
            parameters: None,
            decoder: None,
            published_precision: None,
            precision: Some("32-bit float".to_owned()),
            method: Some("Rebuilds each face from what it learned of faces (a StyleGAN2 prior); features can change a little.".to_owned()),
            scales: Vec::new(),
            training: None,
        }),
        Downloadable::Dust => Some(ModelFacts {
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
            training: Some("Not described by the publisher.".to_owned()),
        }),
        Downloadable::Upscaler(_) | Downloadable::Repair => None,
    }
}
