//! The upscale tool as the shared catalogue describes tools: which capability it needs, what it sends, and the
//! built-in routes that run it (Burn on the graphics card, `repixel-upscale-burn`; Candle on the processor,
//! `repixel-upscale-candle`).
//!
//! The shared client registers a model for a tool from this description (`ToolDesk::enable_native_with`), so
//! RePixel never writes connections or bindings itself.

use crate::{UPSCALE_CAPABILITY, UPSCALE_ROLE};
use craft_ai_core::{CapabilityId, InputRole};
use craft_ai_features::{AppStatus, AppUse, Feature, Licence, LocalRecipe, ModelFile, NativeRoute, Source};
use repixel_core::FineDetailVersion;
use repixel_upscale_candle::{MODEL_ID, MODEL_LABEL};

/// The publisher's checkpoint this route is converted from: Real-ESRGAN release v0.2.5.0.
pub const SOURCE_FILE: &str = "realesr-general-x4v3.pth";
/// Its size in bytes.
pub const SOURCE_BYTES: u64 = 4_885_111;
/// Its SHA-256.
pub const SOURCE_SHA256: &str = "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292";
/// The file the runner loads, converted from the checkpoint on install.
pub const WEIGHTS_FILE: &str = "realesr-general-x4v3.safetensors";
/// The General model's weak-denoise sibling (Real-ESRGAN release v0.2.5.0): the same network trained to keep more
/// noise. Blended with the General model's weights it sets the denoise strength.
pub const WEAK_DENOISE_FILE: &str = "realesr-general-wdn-x4v3.pth";
/// Its size in bytes.
pub const WEAK_DENOISE_BYTES: u64 = 4_885_111;
/// Its SHA-256, taken from the release file (GitHub publishes none).
pub const WEAK_DENOISE_SHA256: &str = "1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca";
/// The folder under the models directory that holds it.
pub const WEIGHTS_FOLDER: &str = "upscale_models";

/// The upscale tool: capability `image.upscale`, one source picture, run on this computer by Candle.
pub fn upscale_feature() -> Result<Feature, String> {
    let capability = CapabilityId::parse(UPSCALE_CAPABILITY).map_err(|e| e.to_string())?;
    let source = ModelFile {
        folder: WEIGHTS_FOLDER.to_owned(),
        filename: SOURCE_FILE.to_owned(),
        size_bytes: SOURCE_BYTES,
        sha256: SOURCE_SHA256.to_owned(),
        source: Source::Url { url: "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth".to_owned() },
        licence: Licence {
            name: "BSD-3-Clause (code); weights' terms not separately stated".to_owned(),
            url: Some("https://github.com/xinntao/Real-ESRGAN/blob/master/LICENSE".to_owned()),
            accept_required: false,
            note: Some(
                "By Xintao Wang and others (Real-ESRGAN). The weights come with no terms of their own; they were trained on DF2K and OST, \
                 collections published for research."
                    .to_owned(),
            ),
        },
    };
    let weak = ModelFile {
        filename: WEAK_DENOISE_FILE.to_owned(),
        size_bytes: WEAK_DENOISE_BYTES,
        sha256: WEAK_DENOISE_SHA256.to_owned(),
        source: Source::Url { url: "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth".to_owned() },
        ..source.clone()
    };
    Ok(Feature {
        id: UPSCALE_ROLE.to_owned(),
        title: "Upscale image".to_owned(),
        summary: "Enlarges a picture with an AI model, adding plausible detail.".to_owned(),
        capability,
        inputs: vec![InputRole::Source],
        uses: vec![AppUse { app: crate::APP_ID.to_owned(), tool: UPSCALE_ROLE.to_owned(), status: AppStatus::Shipped }],
        locals: vec![LocalRecipe {
            label: MODEL_LABEL.to_owned(),
            usable: true,
            workflow: "realesrgan-upscale".to_owned(),
            comfyui: false,
            models: vec![source, weak],
            packs: Vec::new(),
            min_vram_mb: None,
            // Two engines for the same file: Burn on the graphics card first, Candle on the processor (and the GPU
            // through Candle's own kernels) where no card answers.
            native: vec![
                NativeRoute {
                    provider: repixel_upscale_burn::ENGINE.to_owned(),
                    model: MODEL_ID.to_owned(),
                    label: format!("{MODEL_LABEL}, graphics card"),
                    models: Vec::new(),
                    note: Some("The checkpoint is converted to safetensors when it is installed.".to_owned()),
                    fast_on_processor: false,
                },
                NativeRoute {
                    provider: repixel_upscale_candle::ENGINE.to_owned(),
                    model: MODEL_ID.to_owned(),
                    label: format!("{MODEL_LABEL}, processor"),
                    models: Vec::new(),
                    note: Some("The checkpoint is converted to safetensors when it is installed.".to_owned()),
                    fast_on_processor: true,
                },
            ],
            components: Vec::new(),
        }],
        cloud: Vec::new(),
    })
}

/// The web-photo model's file, as published: Philip Hofmann's 4xNomosWebPhoto_RealPLKSR.
pub const WEB_PHOTO_FILE: &str = "4xNomosWebPhoto_RealPLKSR.safetensors";
/// Its size in bytes.
pub const WEB_PHOTO_BYTES: u64 = 29_590_440;
/// Its SHA-256.
pub const WEB_PHOTO_SHA256: &str = "9be0228f98156a100d6636d99b373ed2785b999723f9adc4cca504329ab157f2";

/// The web-photo tool: capability `image.upscale`, one source picture, run on the graphics card by Burn.
pub fn web_photo_feature() -> Result<Feature, String> {
    let capability = CapabilityId::parse(UPSCALE_CAPABILITY).map_err(|e| e.to_string())?;
    let file = ModelFile {
        folder: WEIGHTS_FOLDER.to_owned(),
        filename: WEB_PHOTO_FILE.to_owned(),
        size_bytes: WEB_PHOTO_BYTES,
        sha256: WEB_PHOTO_SHA256.to_owned(),
        source: Source::HuggingFace {
            repo: "Phips/4xNomosWebPhoto_RealPLKSR".to_owned(),
            file: WEB_PHOTO_FILE.to_owned(),
            revision: Some("49d5da19489e645e870eb076ea84815471f27ef4".to_owned()),
        },
        licence: Licence {
            name: "CC-BY-4.0".to_owned(),
            url: Some("https://creativecommons.org/licenses/by/4.0/".to_owned()),
            accept_required: false,
            note: Some("By Philip Hofmann (github.com/Phhofm/models); credit him where results are shown.".to_owned()),
        },
    };
    Ok(Feature {
        id: crate::WEB_PHOTO_ROLE.to_owned(),
        title: "Upscale web photo".to_owned(),
        summary: "Enlarges and cleans up downscaled, recompressed photos (JPEG and WebP artefacts, blur, noise).".to_owned(),
        capability,
        inputs: vec![InputRole::Source],
        uses: vec![AppUse { app: crate::APP_ID.to_owned(), tool: crate::WEB_PHOTO_ROLE.to_owned(), status: AppStatus::Shipped }],
        locals: vec![LocalRecipe {
            label: repixel_upscale_burn::WEB_PHOTO_LABEL.to_owned(),
            usable: true,
            workflow: "realplksr-upscale".to_owned(),
            comfyui: false,
            models: vec![file],
            packs: Vec::new(),
            min_vram_mb: None,
            native: vec![NativeRoute {
                provider: repixel_upscale_burn::ENGINE.to_owned(),
                model: repixel_upscale_burn::WEB_PHOTO_MODEL_ID.to_owned(),
                label: format!("{}, graphics card", repixel_upscale_burn::WEB_PHOTO_LABEL),
                models: Vec::new(),
                note: Some("Needs a graphics card.".to_owned()),
                fast_on_processor: false,
            }],
            components: Vec::new(),
        }],
        cloud: Vec::new(),
    })
}

/// The art model's checkpoint: Real-ESRGAN's anime video model v3 (release v0.2.5.0), the same compact network as the
/// General model with 16 layers.
pub const ART_FILE: &str = "realesr-animevideov3.pth";
/// Its size in bytes.
pub const ART_BYTES: u64 = 2_504_012;
/// Its SHA-256, taken from the release file (GitHub publishes none).
pub const ART_SHA256: &str = "b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d";
/// The file the runners load, converted from the checkpoint on install.
pub const ART_WEIGHTS_FILE: &str = "realesr-animevideov3.safetensors";
/// The art model's name for people.
pub const ART_LABEL: &str = repixel_upscale_candle::ART_LABEL;

/// The photo model's file: Philip Hofmann's 4xBHI_dat2_real (DAT, a transformer), GitHub release `4xBHI_dat2_real` of
/// Phhofm/models.
pub const PHOTO_FILE: &str = "4xBHI_dat2_real.safetensors";
/// Its size in bytes.
pub const PHOTO_BYTES: u64 = 139_792_588;
/// Its SHA-256, taken from the release file.
pub const PHOTO_SHA256: &str = "1f651fe8e2b7ad978eee0db9c8de89b7bbfd9d2d671ffababb9baf6e2d5b38f6";

/// The photo model's faster version: Real-ESRGAN's `RealESRGAN_x4plus` (RRDBNet, 4×), GitHub release v0.1.0.
pub const PHOTO_FAST_FILE: &str = "RealESRGAN_x4plus.pth";
/// Its size in bytes.
pub const PHOTO_FAST_BYTES: u64 = 67_040_989;
/// Its SHA-256, taken from the release file (GitHub publishes none).
pub const PHOTO_FAST_SHA256: &str = "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1";
/// The file the runner loads, converted from the checkpoint on install.
pub const PHOTO_FAST_WEIGHTS_FILE: &str = "RealESRGAN_x4plus.safetensors";

/// The text model's checkpoint: asterixcool's 2x_Text2HD v1 (RealPLKSR, 2×).
pub const TEXT_FILE: &str = "2x_Text2HD_v.1-RealPLKSR.pth";
/// Its size in bytes.
pub const TEXT_BYTES: u64 = 29_580_290;
/// Its SHA-256, taken from the release file.
pub const TEXT_SHA256: &str = "1aeb4f5816fa2fd302a2c8aef49c3252cc14a5e22c4d9359f5c266a823ceb269";
/// The file the runner loads, converted from the checkpoint on install.
pub const TEXT_WEIGHTS_FILE: &str = "2x_Text2HD_v1_RealPLKSR.safetensors";
/// The text model's name for people.
pub const TEXT_LABEL: &str = repixel_upscale_burn::TEXT_LABEL;

/// An upscale tool of RePixel's: capability `image.upscale`, one source picture, `file` run by `routes`.
fn upscale_tool(id: &str, title: &str, summary: &str, label: &str, workflow: &str, file: ModelFile, routes: Vec<NativeRoute>) -> Result<Feature, String> {
    Ok(Feature {
        id: id.to_owned(),
        title: title.to_owned(),
        summary: summary.to_owned(),
        capability: CapabilityId::parse(UPSCALE_CAPABILITY).map_err(|e| e.to_string())?,
        inputs: vec![InputRole::Source],
        uses: vec![AppUse { app: crate::APP_ID.to_owned(), tool: id.to_owned(), status: AppStatus::Shipped }],
        locals: vec![LocalRecipe {
            label: label.to_owned(),
            usable: true,
            workflow: workflow.to_owned(),
            comfyui: false,
            models: vec![file],
            packs: Vec::new(),
            min_vram_mb: None,
            native: routes,
            components: Vec::new(),
        }],
        cloud: Vec::new(),
    })
}

/// A route of `engine` running `model` (a runner's model id), shown as `label` with where it runs.
fn route(engine: &str, model: &str, label: &str, processor: bool, note: &str) -> NativeRoute {
    let place = if processor { "processor" } else { "graphics card" };
    NativeRoute {
        provider: engine.to_owned(),
        model: model.to_owned(),
        label: format!("{label}, {place}"),
        models: Vec::new(),
        note: Some(note.to_owned()),
        fast_on_processor: processor,
    }
}

/// The art tool: drawings, anime and cartoons, on the graphics card through Burn or the processor through Candle (runners
/// of the General model's network under the art model's own id, which read the network's size from the file).
pub fn art_feature() -> Result<Feature, String> {
    let file = ModelFile {
        folder: WEIGHTS_FOLDER.to_owned(),
        filename: ART_FILE.to_owned(),
        size_bytes: ART_BYTES,
        sha256: ART_SHA256.to_owned(),
        source: Source::Url { url: "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth".to_owned() },
        licence: Licence {
            name: "BSD-3-Clause (code); weights' terms not separately stated".to_owned(),
            url: Some("https://github.com/xinntao/Real-ESRGAN/blob/master/LICENSE".to_owned()),
            accept_required: false,
            note: Some("By Xintao Wang and others (Real-ESRGAN). The weights come with no terms of their own; their training data is not stated.".to_owned()),
        },
    };
    let note = "The checkpoint is converted to safetensors when it is installed.";
    upscale_tool(
        crate::ART_ROLE,
        "Upscale art",
        "Enlarges drawings, anime and cartoons, keeping flat colours and clean lines.",
        ART_LABEL,
        "realesrgan-upscale",
        file,
        vec![
            route(repixel_upscale_burn::ENGINE, repixel_upscale_candle::ART_MODEL_ID, ART_LABEL, false, note),
            route(repixel_upscale_candle::ENGINE, repixel_upscale_candle::ART_MODEL_ID, ART_LABEL, true, note),
        ],
    )
}

/// The photo tool: photos with fine natural texture, also noisy or compressed, with a transformer (DAT), on the
/// graphics card through Burn.
pub fn photo_feature() -> Result<Feature, String> {
    let file = ModelFile {
        folder: WEIGHTS_FOLDER.to_owned(),
        filename: PHOTO_FILE.to_owned(),
        size_bytes: PHOTO_BYTES,
        sha256: PHOTO_SHA256.to_owned(),
        source: Source::Url { url: "https://github.com/Phhofm/models/releases/download/4xBHI_dat2_real/4xBHI_dat2_real.safetensors".to_owned() },
        licence: Licence {
            name: "CC-BY-4.0".to_owned(),
            url: Some("https://github.com/Phhofm/models/releases/tag/4xBHI_dat2_real".to_owned()),
            accept_required: false,
            note: Some("By Philip Hofmann (github.com/Phhofm/models); credit him where results are shown.".to_owned()),
        },
    };
    upscale_tool(
        crate::PHOTO_ROLE,
        "Upscale photo",
        "Enlarges photos with fine natural texture (fur, foliage, landscapes), also noisy or compressed, with a transformer: the most detail, slower.",
        repixel_upscale_burn::PHOTO_LABEL,
        "dat-upscale",
        file,
        vec![route(repixel_upscale_burn::ENGINE, repixel_upscale_burn::PHOTO_MODEL_ID, repixel_upscale_burn::PHOTO_LABEL, false, "Needs a graphics card.")],
    )
}

/// The photo tool's faster version: Real-ESRGAN's larger network, on the graphics card through Burn.
pub fn photo_fast_feature() -> Result<Feature, String> {
    let file = ModelFile {
        folder: WEIGHTS_FOLDER.to_owned(),
        filename: PHOTO_FAST_FILE.to_owned(),
        size_bytes: PHOTO_FAST_BYTES,
        sha256: PHOTO_FAST_SHA256.to_owned(),
        source: Source::Url { url: "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth".to_owned() },
        licence: Licence {
            name: "BSD-3-Clause (code); weights' terms not separately stated".to_owned(),
            url: Some("https://github.com/xinntao/Real-ESRGAN/blob/master/LICENSE".to_owned()),
            accept_required: false,
            note: Some(
                "By Xintao Wang and others (Real-ESRGAN). The weights come with no terms of their own; they were trained on DF2K and OST, \
                 which are published for research."
                    .to_owned(),
            ),
        },
    };
    upscale_tool(
        crate::PHOTO_FAST_ROLE,
        "Upscale photo (faster)",
        "Enlarges photos with Real-ESRGAN's larger network: about twice as fast as the photo model, softer.",
        repixel_upscale_burn::RRDB_LABEL,
        "realesrgan-upscale",
        file,
        vec![route(
            repixel_upscale_burn::ENGINE,
            repixel_upscale_burn::RRDB_MODEL_ID,
            repixel_upscale_burn::RRDB_LABEL,
            false,
            "Needs a graphics card. The checkpoint is converted to safetensors when it is installed.",
        )],
    )
}

/// The text tool: screenshots, scans and graphics with text, at 2×, on the graphics card through Burn.
pub fn text_feature() -> Result<Feature, String> {
    let file = ModelFile {
        folder: WEIGHTS_FOLDER.to_owned(),
        filename: TEXT_FILE.to_owned(),
        size_bytes: TEXT_BYTES,
        sha256: TEXT_SHA256.to_owned(),
        source: Source::Url { url: "https://github.com/starinspace/StarinspaceUpscale/releases/download/Models/2x_Text2HD_v.1-RealPLKSR.pth".to_owned() },
        licence: Licence {
            name: "CC-BY-SA-4.0".to_owned(),
            url: Some("https://github.com/starinspace/StarinspaceUpscale#readme".to_owned()),
            accept_required: false,
            note: Some("By asterixcool (github.com/starinspace); credit them where results are shown. Weights made from it must keep the licence.".to_owned()),
        },
    };
    upscale_tool(
        crate::TEXT_ROLE,
        "Upscale text",
        "Enlarges screenshots, scans and graphics so text stays legible.",
        TEXT_LABEL,
        "realplksr-upscale",
        file,
        vec![route(
            repixel_upscale_burn::ENGINE,
            repixel_upscale_burn::TEXT_MODEL_ID,
            TEXT_LABEL,
            false,
            "Needs a graphics card. The checkpoint is converted to safetensors when it is installed.",
        )],
    )
}

/// The compression-repair model: Philip Hofmann's 1xDeJPG_realplksr_otf (RealPLKSR at 1×), which removes JPEG blocking
/// and ringing without changing the size.
pub const REPAIR_FILE: &str = "1xDeJPG_realplksr_otf.safetensors";
/// Its size in bytes.
pub const REPAIR_BYTES: u64 = 29_486_580;
/// Its SHA-256, taken from the release file.
pub const REPAIR_SHA256: &str = "bfc0b9a1163bf20eb18479e1f4faa0ece1b4d5ce59759be8b843d6ef32d1890f";
/// The repair model's name for people.
pub const REPAIR_LABEL: &str = repixel_upscale_burn::REPAIR_LABEL;

/// The compression-repair tool: one picture in, the same size out, JPEG artefacts removed; on the graphics card
/// through Burn.
pub fn repair_feature() -> Result<Feature, String> {
    let file = ModelFile {
        folder: WEIGHTS_FOLDER.to_owned(),
        filename: REPAIR_FILE.to_owned(),
        size_bytes: REPAIR_BYTES,
        sha256: REPAIR_SHA256.to_owned(),
        source: Source::Url { url: "https://github.com/Phhofm/models/releases/download/1xDeJPG_realplksr_otf/1xDeJPG_realplksr_otf.safetensors".to_owned() },
        licence: Licence {
            name: "CC-BY-4.0".to_owned(),
            url: Some("https://github.com/Phhofm/models/releases/tag/1xDeJPG_realplksr_otf".to_owned()),
            accept_required: false,
            note: Some(
                "By Philip Hofmann (github.com/Phhofm/models); credit him where results are shown. The release notes write the licence as \
                 \"CC-BY-0.4\", read here as CC-BY-4.0, which his other releases state."
                    .to_owned(),
            ),
        },
    };
    upscale_tool(
        crate::REPAIR_ROLE,
        "Repair compression",
        "Removes JPEG blocking and ringing before a picture is enlarged.",
        REPAIR_LABEL,
        "realplksr-upscale",
        file,
        vec![route(repixel_upscale_burn::ENGINE, repixel_upscale_burn::REPAIR_MODEL_ID, REPAIR_LABEL, false, "Needs a graphics card.")],
    )
}

/// Kandinsky ImageSR 2.0, the fine-detail model, at the revision RePixel pins on Hugging Face.
pub const FINE_DETAIL_REVISION: &str = "44f95143faaac940723baba66e82ad01e8f0cba7";
/// The publisher's transformer (BF16): its size in bytes and SHA-256 (Hugging Face's own fingerprint of the file).
pub const FINE_DETAIL_TRANSFORMER_BYTES: u64 = 7_929_931_224;
pub const FINE_DETAIL_TRANSFORMER_SHA256: &str = "ec04f8d456b197bb0281d0ea7bb263f096d4ba3899233fa5c2ff8aceea8796af";
/// The transformer's configuration.
pub const FINE_DETAIL_CONFIG_BYTES: u64 = 737;
pub const FINE_DETAIL_CONFIG_SHA256: &str = "6ea93df1a9e2279ca858862bbe1b03b1c3fa4568c1c26961022005b0b550bf9f";
/// The VAE (FLUX.1-schnell's, as the publisher bundles it).
pub const FINE_DETAIL_VAE_BYTES: u64 = 167_666_902;
pub const FINE_DETAIL_VAE_SHA256: &str = "f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3";
/// RePixel's 8-bit transformer file as an install writes it from the pinned transformer. Converting is deterministic,
/// so the file it makes is known in advance and checked like a download.
pub const FINE_DETAIL_Q8_BYTES: u64 = 4_243_530_488;
pub const FINE_DETAIL_Q8_SHA256: &str = "563df6aec8b7e305f469a7bc57197b2e29cf0b5afa514cdab69ce0463a90e708";
/// The model's name for people (the credit line).
pub const FINE_DETAIL_LABEL: &str = repixel_upscale_diffusion::MODEL_LABEL;

/// Kandinsky ImageSR 2.0 Flash, the fine-detail model's light version, at the revision RePixel pins on Hugging Face, with its
/// files' sizes and SHA-256 as above. Its VAE is the same file.
pub const FINE_DETAIL_LIGHT_REVISION: &str = "18fa6a871d88c80bc02c92cfe36e8d8eaf98bff6";
pub const FINE_DETAIL_LIGHT_TRANSFORMER_BYTES: u64 = 4_072_936_632;
pub const FINE_DETAIL_LIGHT_TRANSFORMER_SHA256: &str = "c58b7ff67398e69290cf7a99c0eb0b2955d84a8af682067e45e2045579739b06";
pub const FINE_DETAIL_LIGHT_CONFIG_BYTES: u64 = 2_346;
pub const FINE_DETAIL_LIGHT_CONFIG_SHA256: &str = "4e42214c8fc8bf9e7f6a394a28148d3a375089e03c7c1810d1b72ee8713e1837";
pub const FINE_DETAIL_LIGHT_Q8_BYTES: u64 = 2_199_016_160;
pub const FINE_DETAIL_LIGHT_Q8_SHA256: &str = "2d1d0e8407c549010e8c6a05f368b16b449b64627c5ad0ad9f170d5b0d419a83";

/// The files of the model that runs for a version of Fine detail.
pub(crate) fn fine_detail_files(version: FineDetailVersion) -> repixel_upscale_diffusion::Version {
    match version {
        FineDetailVersion::Full => repixel_upscale_diffusion::Version::Full,
        FineDetailVersion::Light => repixel_upscale_diffusion::Version::Light,
    }
}

/// `version`'s 8-bit transformer file, as an install checks it (it is made, not downloaded).
pub(crate) fn fine_detail_q8_file(version: FineDetailVersion) -> ModelFile {
    let (size_bytes, sha256) = match version {
        FineDetailVersion::Full => (FINE_DETAIL_Q8_BYTES, FINE_DETAIL_Q8_SHA256),
        FineDetailVersion::Light => (FINE_DETAIL_LIGHT_Q8_BYTES, FINE_DETAIL_LIGHT_Q8_SHA256),
    };
    ModelFile {
        folder: WEIGHTS_FOLDER.to_owned(),
        filename: fine_detail_files(version).quantized_file().to_owned(),
        size_bytes,
        sha256: sha256.to_owned(),
        source: Source::Url { url: String::new() },
        licence: Licence { name: "MIT".to_owned(), url: None, accept_required: false, note: None },
    }
}

fn large_requirements(version: FineDetailVersion) -> &'static str {
    match version {
        _ if cfg!(target_os = "macos") => "Needs a Mac with Apple silicon and at least 16 GB of memory.",
        FineDetailVersion::Full if cfg!(target_os = "linux") => "Needs 15 GiB of reported system memory. Dedicated GPUs need 4 GB of VRAM.",
        FineDetailVersion::Light if cfg!(target_os = "linux") => {
            "Needs 15 GiB of reported memory on shared GPUs, or 7 GiB with a dedicated 4 GB graphics card."
        }
        FineDetailVersion::Full => "Needs a graphics card with at least 4 GB of its own memory and a PC with at least 16 GB of memory.",
        FineDetailVersion::Light => "Needs a graphics card with at least 4 GB of its own memory and a PC with at least 8 GB of memory.",
    }
}

/// The tool that runs `version` of Fine detail: capability `image.upscale`, one source tile in, run on the graphics card by
/// Candle and Burn. Its three files come from the publisher when the person asks; the transformer is converted to RePixel's
/// 8-bit file when it is installed, then deleted. Both versions run with the same VAE, whose one file they share.
pub fn fine_detail_feature(version: FineDetailVersion) -> Result<Feature, String> {
    let files = fine_detail_files(version);
    let (page, revision) = match version {
        FineDetailVersion::Full => ("https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0", FINE_DETAIL_REVISION),
        FineDetailVersion::Light => ("https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash", FINE_DETAIL_LIGHT_REVISION),
    };
    let (transformer, config, kept) = match version {
        FineDetailVersion::Full => {
            ((FINE_DETAIL_TRANSFORMER_BYTES, FINE_DETAIL_TRANSFORMER_SHA256), (FINE_DETAIL_CONFIG_BYTES, FINE_DETAIL_CONFIG_SHA256), "4.2 GB")
        }
        FineDetailVersion::Light => (
            (FINE_DETAIL_LIGHT_TRANSFORMER_BYTES, FINE_DETAIL_LIGHT_TRANSFORMER_SHA256),
            (FINE_DETAIL_LIGHT_CONFIG_BYTES, FINE_DETAIL_LIGHT_CONFIG_SHA256),
            "2.2 GB",
        ),
    };
    let mit = |note: String| Licence { name: "MIT".to_owned(), url: Some(page.to_owned()), accept_required: false, note: Some(note) };
    let file = |filename: &str, path: &str, (size_bytes, sha256): (u64, &str), licence: Licence| ModelFile {
        folder: WEIGHTS_FOLDER.to_owned(),
        filename: filename.to_owned(),
        size_bytes,
        sha256: sha256.to_owned(),
        source: Source::Url { url: format!("{page}/resolve/{revision}/{path}") },
        licence,
    };
    let models = vec![
        file(
            files.transformer_file(),
            "transformer/diffusion_pytorch_model.safetensors",
            transformer,
            mit(format!("By Kandinsky Lab; its training data is not described. Converted to 8 bits when it is installed ({kept} kept), then deleted.")),
        ),
        file(files.config_file(), "transformer/config.json", config, mit("The transformer's configuration.".to_owned())),
        file(
            repixel_upscale_diffusion::VAE_FILE,
            "vae/diffusion_pytorch_model.safetensors",
            (FINE_DETAIL_VAE_BYTES, FINE_DETAIL_VAE_SHA256),
            Licence {
                name: "Apache-2.0".to_owned(),
                url: Some("https://huggingface.co/black-forest-labs/FLUX.1-schnell".to_owned()),
                accept_required: false,
                note: Some("FLUX.1-schnell's VAE, by Black Forest Labs, as Kandinsky Lab bundles it.".to_owned()),
            },
        ),
    ];
    let role = crate::fine_detail_role_id(version);
    let (title, summary) = match version {
        FineDetailVersion::Full => (
            "Upscale with fine detail",
            "Enlarges 1×, 2× or 4× with a generative model that draws plausible new detail: the most detail and the slowest. It can add \
             features the picture never had.",
        ),
        FineDetailVersion::Light => (
            "Upscale with fine detail (light)",
            "Enlarges 1×, 2× or 4× with a lighter generative model that draws plausible new detail, for computers with less memory. It can add \
             features the picture never had.",
        ),
    };
    let needs = large_requirements(version);
    let needs = format!("{needs} The transformer is converted to 8 bits when it is installed.");
    Ok(Feature {
        id: role.to_owned(),
        title: title.to_owned(),
        summary: summary.to_owned(),
        capability: CapabilityId::parse(UPSCALE_CAPABILITY).map_err(|e| e.to_string())?,
        inputs: vec![InputRole::Source],
        uses: vec![AppUse { app: crate::APP_ID.to_owned(), tool: role.to_owned(), status: AppStatus::Shipped }],
        locals: vec![LocalRecipe {
            label: files.label().to_owned(),
            usable: true,
            workflow: "kandinsky-imagesr".to_owned(),
            comfyui: false,
            models,
            packs: Vec::new(),
            min_vram_mb: None,
            native: vec![route(repixel_upscale_diffusion::ENGINE, files.model_id(), files.label(), false, &needs)],
            components: Vec::new(),
        }],
        cloud: Vec::new(),
    })
}

/// FLUX.2 [klein] 4B in 4 bits, the dust model: Unsloth's conversion of Black Forest Labs' model, at the revision RePixel
/// pins on Hugging Face.
pub const DUST_REVISION: &str = "a09d5bb51ac4000ccd9643d10e9db3ed14200508";
/// Its size in bytes and SHA-256 (Hugging Face's own fingerprint of the file).
pub const DUST_TRANSFORMER_BYTES: u64 = 2_460_394_048;
pub const DUST_TRANSFORMER_SHA256: &str = "d7d4c306c1ad9568a26d33cfd32a35aefdb180ca134e76e40d7acdf04b7e62f5";
/// The model's own VAE, from Black Forest Labs' repository at the revision RePixel pins.
pub const DUST_VAE_REVISION: &str = "e7b7dc27f91deacad38e78976d1f2b499d76a294";
pub const DUST_VAE_BYTES: u64 = 168_120_878;
pub const DUST_VAE_SHA256: &str = "ca70d2202afe6415bdbcb8793ba8cd99fd159cfe6192381504d6c4d3036e0f04";
/// The model's name for people (the credit line).
pub const DUST_LABEL: &str = repixel_upscale_diffusion::KLEIN_MODEL_LABEL;

/// The dust tool: capability `image.edit`, one source tile in, the same tile redrawn without dust and scratches; on the
/// graphics card through Burn. Both files are used as they are published.
pub fn dust_feature() -> Result<Feature, String> {
    let file = |filename: &str, (size_bytes, sha256): (u64, &str), address: String, page: &str, note: &str| ModelFile {
        folder: WEIGHTS_FOLDER.to_owned(),
        filename: filename.to_owned(),
        size_bytes,
        sha256: sha256.to_owned(),
        source: Source::Url { url: format!("https://huggingface.co/{address}") },
        licence: Licence {
            name: "Apache-2.0".to_owned(),
            url: Some(format!("https://huggingface.co/{page}")),
            accept_required: false,
            note: Some(note.to_owned()),
        },
    };
    let transformer = file(
        repixel_upscale_diffusion::KLEIN_FILE,
        (DUST_TRANSFORMER_BYTES, DUST_TRANSFORMER_SHA256),
        format!("unsloth/FLUX.2-klein-4B-GGUF/resolve/{DUST_REVISION}/flux-2-klein-4b-Q4_0.gguf"),
        "unsloth/FLUX.2-klein-4B-GGUF",
        "By Black Forest Labs, converted to 4 bits by Unsloth; its training data is not described.",
    );
    let vae = file(
        repixel_upscale_diffusion::KLEIN_VAE_FILE,
        (DUST_VAE_BYTES, DUST_VAE_SHA256),
        format!("black-forest-labs/FLUX.2-klein-4B/resolve/{DUST_VAE_REVISION}/vae/diffusion_pytorch_model.safetensors"),
        "black-forest-labs/FLUX.2-klein-4B",
        "The model's own VAE, by Black Forest Labs.",
    );
    let needs = large_requirements(FineDetailVersion::Full);
    let mut feature = upscale_tool(
        crate::DUST_ROLE,
        "Remove dust and scratches",
        "Finds dust spots, hairs and scratches, as on a scan of film, and redraws only those places.",
        DUST_LABEL,
        "flux2-klein-edit",
        transformer,
        vec![route(repixel_upscale_diffusion::ENGINE, repixel_upscale_diffusion::KLEIN_MODEL_ID, DUST_LABEL, false, needs)],
    )?;
    feature.capability = CapabilityId::parse(repixel_upscale_diffusion::KLEIN_CAPABILITY).map_err(|e| e.to_string())?;
    feature.locals.iter_mut().for_each(|recipe| recipe.models.push(vae.clone()));
    Ok(feature)
}

/// GFPGAN v1.4 as TencentARC publishes it (GitHub release v1.3.4): PyTorch's older checkpoint layout.
pub const FACE_FILE: &str = "GFPGANv1.4.pth";
/// Its size in bytes.
pub const FACE_BYTES: u64 = 348_632_874;
/// Its SHA-256, taken from the release file (TencentARC publishes none).
pub const FACE_SHA256: &str = "e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad";
/// The file the runner loads, converted from the checkpoint on install.
pub const FACE_WEIGHTS_FILE: &str = "GFPGANv1.4.safetensors";
/// The face finder: YuNet 2023mar from the OpenCV Zoo, pinned to a commit (the file LightCraft offers).
pub const FACE_DETECTOR_FILE: &str = "face_detection_yunet_2023mar.onnx";
/// Its size in bytes.
pub const FACE_DETECTOR_BYTES: u64 = 232_589;
/// Its SHA-256.
pub const FACE_DETECTOR_SHA256: &str = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4";
/// The folder under the models directory that holds both.
pub const FACE_FOLDER: &str = "face_models";

/// The face tool: capability `image.restore-face`, one aligned face in, run on the graphics card by Burn. Its two files
/// are downloaded from their publishers when the person asks and accepts GFPGAN's terms; RePixel ships neither.
pub fn face_feature() -> Result<Feature, String> {
    let capability = CapabilityId::parse(repixel_upscale_burn::FACE_CAPABILITY).map_err(|e| e.to_string())?;
    let restorer = ModelFile {
        folder: FACE_FOLDER.to_owned(),
        filename: FACE_FILE.to_owned(),
        size_bytes: FACE_BYTES,
        sha256: FACE_SHA256.to_owned(),
        source: Source::Url { url: "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth".to_owned() },
        licence: Licence {
            name: "No licence stated for the weights (GFPGAN's code is Apache-2.0)".to_owned(),
            url: Some("https://github.com/TencentARC/GFPGAN".to_owned()),
            accept_required: true,
            note: Some(
                "TencentARC publishes these weights without terms of their own. They were trained on FFHQ, a collection \
                 NVIDIA licenses for non-commercial use only (CC BY-NC-SA 4.0). The file comes from TencentARC's own \
                 release, for your own use; RePixel does not supply it. Using restored faces commercially is your call."
                    .to_owned(),
            ),
        },
    };
    let finder = ModelFile {
        folder: FACE_FOLDER.to_owned(),
        filename: FACE_DETECTOR_FILE.to_owned(),
        size_bytes: FACE_DETECTOR_BYTES,
        sha256: FACE_DETECTOR_SHA256.to_owned(),
        source: Source::Url {
            url: "https://github.com/opencv/opencv_zoo/raw/25f423d0e04c31a17254620e58febd7386da523b/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
                .to_owned(),
        },
        licence: Licence {
            name: "MIT".to_owned(),
            url: Some("https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE".to_owned()),
            accept_required: false,
            note: Some("YuNet, by Shiqi Yu (OpenCV Zoo). It finds faces; it does not recognise anyone.".to_owned()),
        },
    };
    Ok(Feature {
        id: crate::FACE_ROLE.to_owned(),
        title: "Restore faces".to_owned(),
        summary: "Rebuilds blurry or small faces after a picture is enlarged.".to_owned(),
        capability,
        inputs: vec![InputRole::Source],
        uses: vec![AppUse { app: crate::APP_ID.to_owned(), tool: crate::FACE_ROLE.to_owned(), status: AppStatus::Shipped }],
        locals: vec![LocalRecipe {
            label: repixel_upscale_burn::FACE_LABEL.to_owned(),
            usable: true,
            workflow: "gfpgan-restore-face".to_owned(),
            comfyui: false,
            models: vec![restorer, finder],
            packs: Vec::new(),
            min_vram_mb: None,
            native: vec![NativeRoute {
                provider: repixel_upscale_burn::ENGINE.to_owned(),
                model: repixel_upscale_burn::FACE_MODEL_ID.to_owned(),
                label: format!("{}, graphics card", repixel_upscale_burn::FACE_LABEL),
                models: Vec::new(),
                note: Some("The checkpoint is converted to safetensors when it is installed; the face finder sits beside it.".to_owned()),
                fast_on_processor: false,
            }],
            components: Vec::new(),
        }],
        cloud: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_feature_is_the_role_repixel_asks_for() {
        let feature = upscale_feature().unwrap();
        assert_eq!(feature.role(), crate::upscale_role().ok());
        assert!(feature.engine_recipe(repixel_upscale_candle::ENGINE).is_some(), "the Candle route is usable");
        assert!(feature.engine_recipe(repixel_upscale_burn::ENGINE).is_some(), "the Burn route is usable");
        let web = web_photo_feature().unwrap();
        assert_eq!(web.role(), crate::web_photo_role().ok());
        assert_ne!(web.id, feature.id, "each model is its own tool, installed and bound on its own");
        let faces = face_feature().unwrap();
        assert_eq!(faces.role(), crate::face_role().ok());
        let files = &faces.locals[0].models;
        assert!(files.iter().any(|f| f.licence.accept_required), "GFPGAN's terms must be accepted before it is downloaded");
    }
}
