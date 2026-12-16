//! The diffusion runner against the shared engine contract (a small synthetic model of the same architecture), against
//! PyTorch's bicubic enlargement, and against the publisher's own pipeline with the real model when its files are in
//! `models/cache/kandinsky-imagesr-2.0/` (or `$REPIXEL_MODELS_DIR/kandinsky-imagesr-2.0/`). Tests that need a graphics
//! card say so and pass on a computer without one; `REPIXEL_MODELS_REQUIRED=1` makes missing model files a failure.

use candle_core::{DType, Device, Tensor};
use craft::image_codecs::{ChannelLayout, EncodeOptions, Format, Image, decode, encode};
use craft_ai_core::{CapabilityId, ErrorKind, InputRole, Payload, Request};
use craft_ai_engine::LoadedModel;
use craft_ai_engine::RunContext;
use craft_ai_engine::testing::check_runner_paced;
use repixel_upscale_diffusion::{
    CONFIG_FILE, CREATIVITY_PARAM, DiffusionRunner, LoadedDiffusion, QUANTIZED_FILE, TRANSFORMER_FILE, TransformerEngine, Turns, VAE_FILE, bicubic,
    graphics_card, graphics_card_answers, quantize_transformer,
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Whether a graphics card Fine detail runs on answers: a hardware one. A software card, which runs on the processor
/// (GitHub's Linux and Windows runners have one), is skipped: the app does not run Fine detail on it either (on a PC it
/// is refused as "no graphics card answered"), and on GitHub's Windows runner it failed under these tests' kernels.
fn gpu() -> bool {
    let answers = graphics_card().is_some() && graphics_card_answers();
    if !answers {
        eprintln!("skipped: no hardware graphics card answered");
    }
    answers
}

/// Whether Candle reaches the graphics card: through Metal, on a Mac only.
fn candle() -> bool {
    let mac = cfg!(target_os = "macos");
    if !mac {
        eprintln!("skipped: Candle reaches a graphics card only on a Mac");
    }
    mac
}

/// The test picture, from integer arithmetic only, so the reference script draws the same pixels: a gradient with
/// grain, a ring, stripes along the bottom and a fine checkerboard in the top-left corner.
fn scene(side: u32) -> Vec<u8> {
    let s = i64::from(side);
    let mut rgb = Vec::with_capacity((side * side * 3) as usize);
    for y in 0..s {
        for x in 0..s {
            let i = (y * s + x) as u64;
            let grain = ((i.wrapping_mul(2_654_435_761) & 0xFFFF_FFFF) >> 27) as i64;
            let (cx, cy) = (x - s / 2, y - s / 2);
            let d2 = cx * cx + cy * cy;
            let (r, inner) = (s / 3, (s / 3) * 3 / 4);
            let ring = d2 < r * r && d2 > inner * inner;
            let stripes = (x / (s / 32).max(1)) % 2 == 0 && y > s * 3 / 4;
            let cell = (s / 128).max(1);
            let checker = ((x / cell) + (y / cell)) % 2 == 0 && x < s / 4 && y < s / 4;
            let blue = if ring {
                220
            } else if stripes {
                200
            } else if checker {
                230
            } else {
                50
            };
            rgb.extend([40 + x * 150 / s + grain, 60 + y * 120 / s + grain, blue + grain].map(|v| v.clamp(0, 255) as u8));
        }
    }
    rgb
}

fn png(rgb: Vec<u8>, w: u32, h: u32) -> Vec<u8> {
    encode(&Image::from_u8(w, h, ChannelLayout::Rgb, rgb).unwrap(), Format::Png, &EncodeOptions::default()).unwrap()
}

/// Peak signal-to-noise ratio of two 8-bit pictures, in dB.
fn psnr(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mse = a.iter().zip(b).map(|(x, y)| (f64::from(*x) - f64::from(*y)).powi(2)).sum::<f64>() / a.len() as f64;
    10.0 * (255.0f64 * 255.0 / mse.max(1e-12)).log10()
}

// ------------------------------------------------------------------------------------------------ a synthetic model

/// Deterministic values in -1..1.
struct Values(u64);

impl Values {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }
}

struct Synth {
    map: HashMap<String, Tensor>,
    values: Values,
}

impl Synth {
    fn new() -> Self {
        Synth { map: HashMap::new(), values: Values(7) }
    }
    fn random(&mut self, name: &str, shape: &[usize], scale: f32, dtype: DType) {
        let n = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| self.values.next() * scale).collect();
        self.map.insert(name.into(), Tensor::from_vec(v, shape, &Device::Cpu).unwrap().to_dtype(dtype).unwrap());
    }
    fn fill(&mut self, name: &str, shape: &[usize], value: f32, dtype: DType) {
        self.map.insert(name.into(), Tensor::full(value, shape, &Device::Cpu).unwrap().to_dtype(dtype).unwrap());
    }
    fn linear(&mut self, p: &str, input: usize, output: usize, bias: bool, dtype: DType) {
        self.random(&format!("{p}.weight"), &[output, input], 1.0 / (input as f32).sqrt(), dtype);
        if bias {
            self.random(&format!("{p}.bias"), &[output], 0.01, dtype);
        }
    }
    fn conv(&mut self, p: &str, input: usize, output: usize, k: usize) {
        self.random(&format!("{p}.weight"), &[output, input, k, k], 1.0 / ((input * k * k) as f32).sqrt(), DType::BF16);
        self.random(&format!("{p}.bias"), &[output], 0.01, DType::BF16);
    }
    fn norm(&mut self, p: &str, c: usize) {
        self.fill(&format!("{p}.weight"), &[c], 1.0, DType::BF16);
        self.fill(&format!("{p}.bias"), &[c], 0.0, DType::BF16);
    }
    fn resnet(&mut self, p: &str, input: usize, output: usize) {
        self.norm(&format!("{p}.norm1"), input);
        self.conv(&format!("{p}.conv1"), input, output, 3);
        self.norm(&format!("{p}.norm2"), output);
        self.conv(&format!("{p}.conv2"), output, output, 3);
        if input != output {
            self.conv(&format!("{p}.conv_shortcut"), input, output, 1);
        }
    }
    fn middle(&mut self, p: &str, c: usize) {
        self.resnet(&format!("{p}.resnets.0"), c, c);
        self.norm(&format!("{p}.attentions.0.group_norm"), c);
        for l in ["to_q", "to_k", "to_v", "to_out.0"] {
            self.linear(&format!("{p}.attentions.0.{l}"), c, c, true, DType::BF16);
        }
        self.resnet(&format!("{p}.resnets.1"), c, c);
    }
    fn save(self, path: &Path) {
        candle_core::safetensors::save(&self.map, path).unwrap();
    }
}

/// The publisher's 26 baked timesteps.
const BAKED: [f64; 26] = [
    0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118, 0.134, 0.15, 0.17, 0.18, 0.1885, 0.207, 0.21, 0.2255, 0.244, 0.27, 0.278, 0.3,
    0.312, 0.346, 0.38,
];

/// A model of the published architecture at toy widths: 2 blocks of width 64 (2 heads of 32), an 8 × 8 latent (64-px
/// tiles), and a VAE of widths 32 and 64. Returns the transformer file's path, its siblings beside it.
fn synthetic(dir: &Path) -> PathBuf {
    let (width, ff, blocks, time) = (64, 128, 2, 32);
    let mut t = Synth::new();
    for i in 0..blocks {
        let p = format!("visual_transformer_blocks.{i}");
        for l in ["to_query", "to_key", "to_value", "out_layer"] {
            t.linear(&format!("{p}.self_attention.{l}"), width, width, true, DType::BF16);
        }
        t.fill(&format!("{p}.self_attention.query_norm.weight"), &[32], 1.0, DType::BF16);
        t.fill(&format!("{p}.self_attention.key_norm.weight"), &[32], 1.0, DType::BF16);
        t.linear(&format!("{p}.feed_forward.in_layer"), width, ff, false, DType::BF16);
        t.linear(&format!("{p}.feed_forward.out_layer"), ff, width, false, DType::BF16);
        t.random(&format!("{p}.visual_modulation_table"), &[BAKED.len(), 6 * width], 0.1, DType::BF16);
        t.random(&format!("{p}.xattn_bias_table"), &[BAKED.len(), width], 0.01, DType::F32);
    }
    t.linear("visual_embeddings.in_layer", 64, width, true, DType::BF16);
    t.random("time_embed_table", &[BAKED.len(), time], 1.0, DType::F32);
    t.linear("out_layer.modulation.out_layer", time, 2 * width, true, DType::F32);
    t.linear("out_layer.out_layer", width, 64, true, DType::BF16);
    let transformer = dir.join(TRANSFORMER_FILE);
    t.save(&transformer);

    let mut v = Synth::new();
    let widths = [32, 64, 64, 64];
    v.conv("encoder.conv_in", 3, 32, 3);
    let mut c = 32;
    for (i, w) in widths.iter().enumerate() {
        for j in 0..2 {
            v.resnet(&format!("encoder.down_blocks.{i}.resnets.{j}"), if j == 0 { c } else { *w }, *w);
        }
        c = *w;
        if i < 3 {
            v.conv(&format!("encoder.down_blocks.{i}.downsamplers.0.conv"), c, c, 3);
        }
    }
    v.middle("encoder.mid_block", c);
    v.norm("encoder.conv_norm_out", c);
    v.conv("encoder.conv_out", c, 32, 3);
    v.conv("decoder.conv_in", 16, 64, 3);
    v.middle("decoder.mid_block", 64);
    let mut c = 64;
    for (i, w) in widths.iter().rev().enumerate() {
        for j in 0..3 {
            v.resnet(&format!("decoder.up_blocks.{i}.resnets.{j}"), if j == 0 { c } else { *w }, *w);
        }
        c = *w;
        if i < 3 {
            v.conv(&format!("decoder.up_blocks.{i}.upsamplers.0.conv"), c, c, 3);
        }
    }
    v.norm("decoder.conv_norm_out", c);
    v.conv("decoder.conv_out", c, 3, 3);
    v.save(&dir.join(VAE_FILE));

    let config = serde_json::json!({
        "model_dim": width, "ff_dim": ff, "num_visual_blocks": blocks, "in_visual_dim": 16, "out_visual_dim": 16,
        "time_dim": time, "patch_size": [1, 2, 2], "axes_dims": [8, 12, 12], "baked_timesteps": BAKED,
        "baked_latent_size": 8, "baked_visual_modulation": true, "visual_cond": false
    });
    std::fs::write(dir.join(CONFIG_FILE), serde_json::to_vec(&config).unwrap()).unwrap();
    transformer
}

fn request(side: u32, creativity: Option<serde_json::Value>) -> Request {
    let capability = CapabilityId::parse("image.upscale").unwrap();
    let r = Request::new(capability).with_input(InputRole::Source, Payload::inline("image/png", png(scene(side), side, side)).unwrap());
    match creativity {
        Some(c) => r.with_param(CREATIVITY_PARAM, c),
        None => r,
    }
}

// ------------------------------------------------------------------------------------------------ the contract

#[test]
fn the_runner_passes_the_shared_engine_conformance_suite() {
    if !gpu() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let weights = synthetic(dir.path());
    let bad = Request::new(CapabilityId::parse("image.upscale").unwrap());
    // The first run measures kernels (autotune) and compiles shaders: 50 ms between the suite's polls allows 50 s.
    check_runner_paced(
        Arc::new(DiffusionRunner::new().unwrap()),
        &weights,
        &request(16, None),
        &bad,
        ErrorKind::InvalidRequest,
        std::time::Duration::from_millis(50),
    )
    .unwrap();
}

#[test]
fn the_tile_size_sets_the_scale_and_other_tiles_and_strengths_are_refused() {
    if !gpu() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let mut model = LoadedDiffusion::load(&synthetic(dir.path())).unwrap();
    let ctx = RunContext::detached();
    for side in [16, 32, 64] {
        let out = model.run(&request(side, None), &ctx).unwrap();
        let Payload::Inline { data, .. } = &out[0].payload else { panic!("an inline picture") };
        assert_eq!(decode(data).unwrap().dimensions(), (64, 64), "a {side}-px tile comes back at the model's tile");
    }
    let mut refused = |r: Request| model.run(&r, &RunContext::detached()).map(|_| ()).unwrap_err().kind;
    let capability = CapabilityId::parse("image.upscale").unwrap();
    let oblong = Request::new(capability).with_input(InputRole::Source, Payload::inline("image/png", png(scene(32)[..16 * 32 * 3].to_vec(), 32, 16)).unwrap());
    assert_eq!(refused(oblong), ErrorKind::InvalidRequest, "not square");
    assert_eq!(refused(request(24, None)), ErrorKind::InvalidRequest, "64 is not a whole multiple of 24");
    assert_eq!(refused(request(8, None)), ErrorKind::InvalidRequest, "8× is not a scale of this model");
    assert_eq!(refused(request(16, Some(9.into()))), ErrorKind::InvalidRequest, "past the strongest level");
    assert_eq!(refused(request(16, Some("high".into()))), ErrorKind::InvalidRequest, "not a number");
}

#[test]
fn a_tile_and_strength_always_give_the_same_result_and_the_strength_changes_it() {
    if !gpu() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let model = LoadedDiffusion::load(&synthetic(dir.path())).unwrap();
    let tile = scene(16);
    let first = model.upscale_rgb(&tile, 16, 4).unwrap();
    assert_eq!(first, model.upscale_rgb(&tile, 16, 4).unwrap(), "one step and no noise");
    assert_ne!(first, model.upscale_rgb(&tile, 16, 8).unwrap(), "a stronger level moves further along the velocity");
}

#[test]
fn burn_and_candle_draw_the_same_tile() {
    if !gpu() || !candle() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let publisher = synthetic(dir.path());
    let q8 = dir.path().join(QUANTIZED_FILE);
    quantize_transformer(&publisher, &q8).unwrap();
    // The publisher's file read into 8 bits, kept in BF16, and RePixel's 8-bit file.
    for (file, quantize) in [(&publisher, true), (&publisher, false), (&q8, true)] {
        let candle = LoadedDiffusion::load_on(file, quantize, TransformerEngine::Candle).unwrap();
        let burn = LoadedDiffusion::load_on(file, quantize, TransformerEngine::Burn).unwrap();
        assert_eq!(burn.engine(), TransformerEngine::Burn);
        for (side, level) in [(16, 8), (16, 4), (32, 8)] {
            let tile = scene(side);
            let reference = candle.upscale_rgb(&tile, side, level).unwrap();
            let engines = psnr(&burn.upscale_rgb(&tile, side, level).unwrap(), &reference);
            // Against the step to the neighbouring strength: on an M4 the engines are about 33 dB closer than that,
            // and a rotation turned the wrong way or a norm over the wrong axis only 14–17 dB.
            let strengths = psnr(&candle.upscale_rgb(&tile, side, level - 1).unwrap(), &reference);
            eprintln!("{side}-px tile at strength {level} (quantize {quantize}): engines {engines:.1} dB apart, strengths {strengths:.1} dB");
            assert!(engines > strengths + 25.0, "{side}-px tile at strength {level}: the engines are {engines:.1} dB apart");
        }
    }
}

#[test]
fn taking_turns_with_the_vae_draws_the_same_tiles() {
    if !gpu() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let weights = synthetic(dir.path());
    let stays = LoadedDiffusion::load_taking_turns(&weights, true, TransformerEngine::Burn, Turns::Off).unwrap();
    let turns = LoadedDiffusion::load_taking_turns(&weights, true, TransformerEngine::Burn, Turns::On).unwrap();
    assert_eq!((stays.turns(), turns.turns()), (Turns::Off, Turns::On));
    // Taking turns, the card never holds the transformer and the VAE's working memory together.
    assert!(turns.memory_bytes() < stays.memory_bytes(), "taking turns reports less of the card held");
    // Tile after tile, the waiting weights go to the card again for each step.
    for (side, level) in [(16, 4), (32, 8), (16, 4)] {
        let tile = scene(side);
        assert_eq!(turns.upscale_rgb(&tile, side, level).unwrap(), stays.upscale_rgb(&tile, side, level).unwrap(), "{side}-px tile at strength {level}");
    }
}

#[test]
fn files_that_are_not_this_model_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let weights = synthetic(dir.path());
    let config: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.path().join(CONFIG_FILE)).unwrap()).unwrap();
    let refused = |why: &str| {
        let e = LoadedDiffusion::load(&weights).err().unwrap_or_else(|| panic!("{why}: refused"));
        assert_eq!(e.kind, ErrorKind::Unsupported, "{why}: {e}");
    };

    let mut patches = config.clone();
    patches["patch_size"] = serde_json::json!([1, 4, 4]);
    std::fs::write(dir.path().join(CONFIG_FILE), serde_json::to_vec(&patches).unwrap()).unwrap();
    refused("another patch size");
    std::fs::write(dir.path().join(CONFIG_FILE), b"{}").unwrap();
    refused("a configuration without the model's fields");
    std::fs::remove_file(dir.path().join(CONFIG_FILE)).unwrap();
    refused("no configuration beside it");
    std::fs::write(dir.path().join(CONFIG_FILE), serde_json::to_vec(&config).unwrap()).unwrap();

    std::fs::rename(dir.path().join(VAE_FILE), dir.path().join("elsewhere")).unwrap();
    refused("no VAE beside it");
    std::fs::rename(dir.path().join("elsewhere"), dir.path().join(VAE_FILE)).unwrap();

    if gpu() {
        // A block narrower than the configuration says.
        let mut wide = config.clone();
        wide["ff_dim"] = 256.into();
        std::fs::write(dir.path().join(CONFIG_FILE), serde_json::to_vec(&wide).unwrap()).unwrap();
        let e = LoadedDiffusion::load(&weights).err().expect("refused");
        assert!(e.to_string().contains("feed_forward"), "the message names the layer: {e}");
    }
}

/// A safetensors header followed by `data` bytes.
fn file_with(header: &str, data: usize) -> Vec<u8> {
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header.as_bytes());
    bytes.extend(vec![0u8; data]);
    bytes
}

#[test]
fn damaged_and_hostile_weight_files_are_errors_not_panics() {
    let dir = tempfile::tempdir().unwrap();
    let weights = synthetic(dir.path());
    let mut huge_header = u64::MAX.to_le_bytes().to_vec();
    huge_header.extend(b"{}");
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("empty", vec![]),
        ("shorter than the header length", vec![1, 2, 3]),
        ("a header longer than the file", file_with("{}", 0)[..9].to_vec()),
        ("a header length past any file", huge_header),
        ("a header that is not JSON", file_with("not json", 0)),
        ("a header that is a list", file_with("[1, 2]", 0)),
        ("data past the end", file_with(r#"{"a":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]}}"#, 4)),
        ("offsets backwards", file_with(r#"{"a":{"dtype":"BF16","shape":[2],"data_offsets":[4,0]}}"#, 4)),
        ("a shape that does not fill its bytes", file_with(r#"{"a":{"dtype":"BF16","shape":[3],"data_offsets":[0,4]}}"#, 4)),
        ("a shape that overflows", file_with(r#"{"a":{"dtype":"F32","shape":[4294967296,4294967296,16],"data_offsets":[0,4]}}"#, 4)),
        ("a negative dimension", file_with(r#"{"a":{"dtype":"F32","shape":[-1],"data_offsets":[0,4]}}"#, 4)),
        ("an integer type", file_with(r#"{"a":{"dtype":"I64","shape":[1],"data_offsets":[0,8]}}"#, 8)),
        ("a valid file of another model", file_with(r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#, 4)),
    ];
    for (why, bytes) in cases {
        std::fs::write(&weights, bytes).unwrap();
        assert!(LoadedDiffusion::load(&weights).is_err(), "{why}");
    }
}

#[test]
fn the_enlargement_is_pytorchs_bicubic() {
    // PyTorch's `interpolate(mode="bicubic", align_corners=False)` of the 16-px scene to 64 px, clamped to 0..1
    // (tests/it/reference/README.md says how it was made).
    let reference: Vec<f32> = include_bytes!("reference/bicubic-x4.f32").as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    let rgb = scene(16);
    for c in 0..3 {
        let plane: Vec<f32> = rgb.iter().skip(c).step_by(3).map(|v| f32::from(*v) / 255.0).collect();
        let ours = bicubic(&plane, 16, 16, 64, 64);
        let theirs = &reference[c * 64 * 64..(c + 1) * 64 * 64];
        let worst = ours.iter().zip(theirs).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst < 1e-5, "channel {c}: off by {worst}");
    }
}

#[test]
fn the_8_bit_file_gives_what_quantizing_as_it_is_read_gives() {
    let dir = tempfile::tempdir().unwrap();
    let publisher = synthetic(dir.path());
    let q8 = dir.path().join(QUANTIZED_FILE);
    quantize_transformer(&publisher, &q8).unwrap();
    assert!(std::fs::metadata(&q8).unwrap().len() < std::fs::metadata(&publisher).unwrap().len(), "8 bits take less room");
    assert!(quantize_transformer(&q8, &dir.path().join("again.safetensors")).is_err(), "an 8-bit file is not converted again");
    if !gpu() {
        return;
    }
    let tile = scene(16);
    let from_publisher = LoadedDiffusion::load(&publisher).unwrap().upscale_rgb(&tile, 16, 4).unwrap();
    let from_q8 = LoadedDiffusion::load(&q8).unwrap().upscale_rgb(&tile, 16, 4).unwrap();
    assert_eq!(from_q8, from_publisher, "the same 8-bit weights either way");
}

#[test]
fn converting_refuses_what_is_not_the_publishers_transformer() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out.safetensors");
    let junk = dir.path().join("junk.safetensors");
    std::fs::write(&junk, b"not safetensors").unwrap();
    assert!(quantize_transformer(&junk, &out).is_err());
    // A valid file with nothing to quantize: the VAE.
    synthetic(dir.path());
    assert!(quantize_transformer(&dir.path().join(VAE_FILE), &out).is_err());
}

// ------------------------------------------------------------------------------------------------ the real model

/// The real model's files, when they are there: RePixel's 8-bit transformer file (what an install keeps), or else the
/// publisher's.
fn real_model() -> Option<PathBuf> {
    let dir = std::env::var_os("REPIXEL_MODELS_DIR").map_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/cache"), PathBuf::from);
    let folder = dir.join("kandinsky-imagesr-2.0");
    let weights = [QUANTIZED_FILE, TRANSFORMER_FILE].map(|f| folder.join(f)).into_iter().find(|p| p.is_file()).unwrap_or_else(|| folder.join(QUANTIZED_FILE));
    if !weights.is_file() {
        assert_ne!(std::env::var("REPIXEL_MODELS_REQUIRED").as_deref(), Ok("1"), "{} is required but missing", weights.display());
        eprintln!("skipped: {} is not there", weights.display());
        return None;
    }
    Some(weights)
}

/// The square at (`left`, `top`) of side `side` from a 1024-px RGB tile.
fn crop(rgb: &[u8], left: usize, top: usize, side: usize) -> Vec<u8> {
    (top..top + side).flat_map(|y| rgb[(y * 1024 + left) * 3..(y * 1024 + left + side) * 3].to_vec()).collect()
}

/// The least PSNR against the publisher's pipeline (BF16 transformer, f32 VAE) this runner may give, in dB, where the
/// transformer rounds to BF16 as the publisher's does (Candle, and Burn on a Mac). On an M4 the crops measure
/// 47–50 dB; the publisher's own two precisions (f32 or BF16 VAE) are 41–46 dB apart on whole tiles, and an encoder in
/// f16 alone falls to about 36 dB, so a layer done wrong cannot pass.
const MIN_PSNR: f64 = 42.0;

/// The least PSNR where the transformer computes in f32 because the card has no bf16 (Burn's WGSL shaders, off the
/// Mac). A separate bar for a different route, not [`MIN_PSNR`] lowered: the publisher's pipeline rounds to BF16 and
/// this route cannot, so its tiles land about as far from the publisher's as the publisher's own two precision
/// settings are from each other, 40.7–46.1 dB (docs/design/kandinsky-imagesr.md). An RTX 3070 measures 40.7–43.8 dB
/// on the crops; an encoder in f16 alone, at about 36 dB, still fails.
const MIN_PSNR_F32: f64 = 40.0;

#[test]
fn the_real_model_matches_the_publishers_pipeline() {
    let Some(weights) = real_model() else { return };
    if !gpu() {
        return;
    }
    let reference = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/it/reference");
    // One engine at a time: each holds about 9 GB. Candle reaches a graphics card only on a Mac.
    let engines: &[TransformerEngine] =
        if cfg!(target_os = "macos") { &[TransformerEngine::Candle, TransformerEngine::Burn] } else { &[TransformerEngine::Burn] };
    for &engine in engines {
        let model = LoadedDiffusion::load_on(&weights, true, engine).unwrap();
        let bar = if model.computes_in_bf16() { MIN_PSNR } else { MIN_PSNR_F32 };
        for (scale, level) in [(4, 4), (2, 4), (1, 4), (4, 8)] {
            let side = 1024 / scale;
            let ours = crop(&model.upscale_rgb(&scene(side), side, level).unwrap(), 128, 128, 256);
            let theirs = decode(&std::fs::read(reference.join(format!("x{scale}-c{level}.png"))).unwrap()).unwrap();
            let theirs = theirs.convert(ChannelLayout::Rgb, craft::image_codecs::SampleType::U8).into_data();
            let db = psnr(&ours, &theirs);
            eprintln!("{engine:?}: x{scale} at strength {level}: {db:.2} dB from the publisher's pipeline (at least {bar} dB)");
            assert!(db >= bar, "{engine:?}: x{scale} at strength {level}: {db:.2} dB");
        }
    }
}

/// DIAGNOSTIC BRANCH ONLY, never merged: which way of sending the blocks draws the same tiles as staying on the card,
/// run after run, on this machine. Fails on purpose so that its report shows in the log.
#[test]
fn zz_diagnose_taking_turns_on_this_machine() {
    use repixel_upscale_diffusion::DIAG_TURNS_VARIANT;
    use std::sync::atomic::Ordering;
    if !gpu() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let weights = synthetic(dir.path());
    let stays = LoadedDiffusion::load_taking_turns(&weights, true, TransformerEngine::Burn, Turns::Off).unwrap();
    let turns = LoadedDiffusion::load_taking_turns(&weights, true, TransformerEngine::Burn, Turns::On).unwrap();
    let tiles = [(16u32, 4u32), (32, 8), (16, 4)];
    let compare = |a: &[u8], b: &[u8]| {
        let n = a.iter().zip(b).filter(|(x, y)| x != y).count();
        let max = a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).max().unwrap_or(0);
        if n == 0 { "same".to_owned() } else { format!("{n}/{} off, max {max}", a.len()) }
    };
    let reference: Vec<Vec<u8>> = tiles.iter().map(|&(s, l)| stays.upscale_rgb(&scene(s), s, l).unwrap()).collect();
    let mut report = format!("card {:?}; bf16 {}\n", graphics_card().map(|c| c.name), turns.computes_in_bf16());
    for round in 0..3 {
        let mut line = format!("round {round}: stays again [");
        for (i, &(s, l)) in tiles.iter().enumerate() {
            line += &format!(" {};", compare(&stays.upscale_rgb(&scene(s), s, l).unwrap(), &reference[i]));
        }
        line += " ]";
        for variant in 0..4u8 {
            DIAG_TURNS_VARIANT.store(variant, Ordering::Relaxed);
            line += &format!(" variant {variant} [");
            for (i, &(s, l)) in tiles.iter().enumerate() {
                line += &format!(" {};", compare(&turns.upscale_rgb(&scene(s), s, l).unwrap(), &reference[i]));
            }
            line += " ]";
        }
        DIAG_TURNS_VARIANT.store(0, Ordering::Relaxed);
        report += &line;
        report.push('\n');
    }
    panic!("DIAGNOSIS\n{report}");
}
