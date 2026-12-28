//! The diffusion runner against the shared engine contract (a small synthetic model of the same architecture), against
//! PyTorch's bicubic enlargement, and against the publisher's own pipeline with the real model when its files are in
//! `models/cache/kandinsky-imagesr-2.0/` and `models/cache/flux.2-klein-4b/` (or those folders in `$REPIXEL_MODELS_DIR`).
//! Tests that need a graphics card say so and pass on a computer without one; `REPIXEL_MODELS_REQUIRED=1` makes missing model files a failure.

use candle_core::{DType, Device, Tensor};
use craft::image_codecs::{ChannelLayout, EncodeOptions, Format, Image, decode, encode};
use craft_ai_core::{CapabilityId, ErrorKind, InputRole, Payload, Request};
use craft_ai_engine::LoadedModel;
use craft_ai_engine::RunContext;
use craft_ai_engine::testing::check_runner_paced;
use repixel_upscale_diffusion::{
    CONFIG_FILE, CREATIVITY_PARAM, DiffusionRunner, LoadedDiffusion, QUANTIZED_FILE, TRANSFORMER_FILE, TransformerEngine, Turns, VAE_FILE, Version,
    apple_vulkan, bicubic, graphics_card, graphics_card_answers, linux_adapter, quantize_transformer,
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

mod gpu;
mod klein;
mod lost;

/// Whether a graphics card Fine detail runs on answers: a hardware one. A software card, which runs on the processor
/// (GitHub's Linux and Windows runners have one), is skipped: the app does not run Fine detail on it either (on a PC it
/// is refused as "no graphics card answered"), and on GitHub's Windows runner it failed under these tests' kernels.
fn gpu() -> bool {
    gpu::available(false)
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
    synthetic_for(dir, 8)
}

/// [`synthetic`] for a latent of `latent` × `latent`: tiles of eight times that many pixels.
fn synthetic_for(dir: &Path, latent: usize) -> PathBuf {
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

    synthetic_vae(16).save(&dir.join(VAE_FILE));

    let config = serde_json::json!({
        "model_dim": width, "ff_dim": ff, "num_visual_blocks": blocks, "in_visual_dim": 16, "out_visual_dim": 16,
        "time_dim": time, "patch_size": [1, 2, 2], "axes_dims": [8, 12, 12], "baked_timesteps": BAKED,
        "baked_latent_size": latent, "baked_visual_modulation": true, "visual_cond": false
    });
    std::fs::write(dir.join(CONFIG_FILE), serde_json::to_vec(&config).unwrap()).unwrap();
    transformer
}

/// The light version at toy widths: 37 blocks of width 64, so that the bridge has a block after it, their heads and
/// feed-forward widths differing, for a `latent` × `latent` latent. Returns the transformer file's path, its siblings
/// beside it.
fn synthetic_light(dir: &Path, latent: usize) -> PathBuf {
    let (width, time) = (64, 32);
    let layout: Vec<[usize; 2]> = (0..37).map(|i| [1 + i % 2, 32 * (1 + i % 4)]).collect();
    let mut t = Synth::new();
    for (i, &[heads, ff]) in layout.iter().enumerate() {
        let p = format!("visual_transformer_blocks.{i}");
        t.linear(&format!("{p}.self_attention.qkv"), width, 3 * 32 * heads, true, DType::BF16);
        t.linear(&format!("{p}.self_attention.out_layer"), 32 * heads, width, true, DType::BF16);
        t.fill(&format!("{p}.self_attention.query_norm.weight"), &[32], 1.0, DType::F32);
        t.fill(&format!("{p}.self_attention.key_norm.weight"), &[32], 1.0, DType::F32);
        t.linear(&format!("{p}.feed_forward.in_layer"), width, ff, false, DType::BF16);
        t.linear(&format!("{p}.feed_forward.out_layer"), ff, width, false, DType::BF16);
        t.random(&format!("{p}.visual_modulation_table"), &[BAKED.len(), 6 * width], 0.1, DType::BF16);
        t.random(&format!("{p}.xattn_bias_table"), &[BAKED.len(), width], 0.01, DType::F32);
    }
    t.random("bridge.weight", &[width, width], 0.1, DType::BF16);
    t.random("bridge_bias", &[width], 0.1, DType::F32);
    t.linear("visual_embeddings.in_layer", 64, width, true, DType::BF16);
    t.random("time_embed_table", &[BAKED.len(), time], 1.0, DType::F32);
    t.linear("out_layer.modulation.out_layer", time, 2 * width, true, DType::F32);
    t.linear("out_layer.out_layer", width, 64, true, DType::BF16);
    let transformer = dir.join(Version::Light.transformer_file());
    t.save(&transformer);

    synthetic_vae(16).save(&dir.join(VAE_FILE));

    let config = serde_json::json!({
        "model_dim": width, "ff_dim": 128, "num_visual_blocks": layout.len(), "in_visual_dim": 16, "out_visual_dim": 16,
        "time_dim": time, "patch_size": [1, 2, 2], "axes_dims": [8, 12, 12], "baked_timesteps": BAKED,
        "baked_latent_size": latent, "baked_visual_modulation": true, "visual_cond": false, "flash_layout": layout
    });
    std::fs::write(dir.join(Version::Light.config_file()), serde_json::to_vec(&config).unwrap()).unwrap();
    transformer
}

/// A VAE of widths 32 and 64 for a latent of `latent` channels.
fn synthetic_vae(latent: usize) -> Synth {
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
    v.conv("encoder.conv_out", c, 2 * latent, 3);
    v.conv("decoder.conv_in", latent, 64, 3);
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
    v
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
    assert_eq!(model.upscale_rgb(&[], u32::MAX, 4).unwrap_err().kind, ErrorKind::InvalidRequest);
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

/// The two engines take the light version's windows, masks and bridge apart in their own ways, and agree.
#[test]
fn burn_and_candle_draw_the_same_tile_of_the_light_version() {
    if !gpu() || !candle() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    // 320-px tiles, whose 20 × 20 tokens take more than one chunk of the neighbourhood attention.
    let publisher = synthetic_light(dir.path(), 40);
    let q8 = dir.path().join(Version::Light.quantized_file());
    quantize_transformer(&publisher, &q8).unwrap();
    let candle = LoadedDiffusion::load_on(&q8, true, TransformerEngine::Candle).unwrap();
    let burn = LoadedDiffusion::load_on(&q8, true, TransformerEngine::Burn).unwrap();
    let tile = scene(80);
    let reference = candle.upscale_rgb(&tile, 80, 8).unwrap();
    let engines = psnr(&burn.upscale_rgb(&tile, 80, 8).unwrap(), &reference);
    let strengths = psnr(&candle.upscale_rgb(&tile, 80, 7).unwrap(), &reference);
    eprintln!("engines {engines:.1} dB apart, strengths {strengths:.1} dB");
    assert!(engines > strengths + 25.0, "the engines are {engines:.1} dB apart, a step of strength {strengths:.1} dB");
}

#[test]
fn taking_turns_with_the_vae_draws_the_same_tiles() {
    taking_turns_draws_the_same(synthetic);
}

#[test]
fn taking_turns_draws_the_same_tiles_of_the_light_version() {
    taking_turns_draws_the_same(|dir| synthetic_light(dir, 8));
}

/// On 64-px tiles, small enough for the VAE to make every layer whole either way: its strips round differently.
fn taking_turns_draws_the_same(model: fn(&Path) -> PathBuf) {
    if !gpu() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let weights = model(dir.path());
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
fn a_tile_of_more_tokens_than_one_piece_is_drawn_the_same_taking_turns() {
    pieces_draw_the_same(|dir| synthetic_for(dir, 72));
}

#[test]
fn a_tile_of_more_tokens_than_one_piece_is_drawn_the_same_by_the_light_version() {
    pieces_draw_the_same(|dir| synthetic_light(dir, 72));
}

/// Taking turns, the transformer's layers go over the tokens in pieces, which a tile of the toy models above is too small
/// for: `model` has 36 × 36 tokens, one piece and a shorter one.
fn pieces_draw_the_same(model: fn(&Path) -> PathBuf) {
    if !gpu() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let weights = model(dir.path());
    let draw = |turns: Turns| {
        let loaded = LoadedDiffusion::load_taking_turns(&weights, true, TransformerEngine::Burn, turns).unwrap();
        loaded.upscale_rgb(&scene(144), 144, 4).unwrap()
    };
    let db = psnr(&draw(Turns::On), &draw(Turns::Off));
    eprintln!("in pieces: {db:.1} dB from every token at once");
    assert!(db > 45.0, "only rounding may differ: {db:.1} dB");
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

/// A layout that does not describe the file's blocks, or asks for more than the model's width, is refused before anything
/// is allocated for it, and so is one version's configuration beside the other's weights.
#[test]
fn a_light_layout_that_does_not_fit_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let weights = synthetic_light(dir.path(), 8);
    let file = dir.path().join(Version::Light.config_file());
    let config: serde_json::Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
    let layout = |change: &dyn Fn(&mut Vec<serde_json::Value>)| {
        let mut blocks = config["flash_layout"].as_array().unwrap().clone();
        change(&mut blocks);
        serde_json::json!(blocks)
    };
    let cases = [
        ("a block too few", layout(&|b| drop(b.pop()))),
        ("no heads", layout(&|b| b[3] = serde_json::json!([0, 32]))),
        ("more heads than the width holds", layout(&|b| b[3] = serde_json::json!([u32::MAX, 32]))),
        ("a feed-forward of any size", layout(&|b| b[3] = serde_json::json!([1, u32::MAX]))),
        ("the full version's configuration", serde_json::Value::Null),
    ];
    for (why, layout) in cases {
        let mut wrong = config.clone();
        wrong["flash_layout"] = layout;
        std::fs::write(&file, serde_json::to_vec(&wrong).unwrap()).unwrap();
        assert_eq!(LoadedDiffusion::load(&weights).err().unwrap_or_else(|| panic!("{why}: refused")).kind, ErrorKind::Unsupported, "{why}");
    }
    let mut oversized = config.clone();
    let heads = usize::MAX / 3 / 32 + 1;
    oversized["model_dim"] = (heads * 32).into();
    oversized["flash_layout"][0][0] = heads.into();
    std::fs::write(&file, oversized.to_string()).unwrap();
    let packed = dir.path().join(Version::Light.quantized_file());
    quantize_transformer(&weights, &packed).unwrap();
    let error = LoadedDiffusion::load_taking_turns(&packed, true, TransformerEngine::Burn, Turns::On).err().expect("joined projections overflow");
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert!(error.to_string().contains("too wide for its modulation table"));
    let full = DiffusionRunner::new().unwrap();
    assert!(craft_ai_engine::ModelRunner::load(&full, &weights).is_err(), "each version's runner takes its own files");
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
    let config = dir.path().join(CONFIG_FILE);
    let original = std::fs::read(&config).unwrap();
    let mut dimensions: serde_json::Value = serde_json::from_slice(&original).unwrap();
    let blocks = dimensions["num_visual_blocks"].as_u64().unwrap();
    for count in [blocks - 1, blocks + 1, u64::MAX] {
        dimensions["num_visual_blocks"] = count.into();
        std::fs::write(&config, dimensions.to_string()).unwrap();
        for engine in [TransformerEngine::Burn, TransformerEngine::Candle] {
            let error = LoadedDiffusion::load_taking_turns(&weights, true, engine, Turns::Off).err().unwrap();
            assert_eq!(error.kind, ErrorKind::Unsupported);
            assert!(error.to_string().contains("block count"));
        }
    }
    std::fs::write(&config, original).unwrap();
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
        ("an integer type", file_with(r#"{"a":{"dtype":"I32","shape":[1],"data_offsets":[0,4]}}"#, 4)),
        ("a valid file of another model", file_with(r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#, 4)),
    ];
    for (why, bytes) in cases {
        std::fs::write(&weights, bytes).unwrap();
        assert!(LoadedDiffusion::load(&weights).is_err(), "{why}");
    }

    let config = dir.path().join(CONFIG_FILE);
    let mut dimensions: serde_json::Value = serde_json::from_slice(&std::fs::read(&config).unwrap()).unwrap();
    let tensor = r#"{"visual_transformer_blocks.0.self_attention.to_query.weight":{"dtype":"U8","shape":[1,1],"data_offsets":[0,1]}}"#;
    std::fs::write(&weights, file_with(tensor, 1)).unwrap();
    dimensions["model_dim"] = (usize::MAX - 31).into();
    std::fs::write(&config, dimensions.to_string()).unwrap();
    let load = || LoadedDiffusion::load_taking_turns(&weights, true, TransformerEngine::Burn, Turns::On);
    let error = load().err().expect("model width overflows the modulation table");
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert!(error.to_string().contains("too wide for its modulation table"));

    dimensions["axes_dims"] = serde_json::json!([usize::MAX - 1, 2, 2]);
    std::fs::write(&config, dimensions.to_string()).unwrap();
    assert!(load().err().unwrap().to_string().contains("rotary axes"));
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
    let model = LoadedDiffusion::load(&q8).unwrap();
    let from_q8 = model.upscale_rgb(&tile, 16, 4).unwrap();
    if repixel_upscale_diffusion::linux_shared_gpu() {
        assert_eq!(model.upscale_rgb(&tile, 16, 4).unwrap(), from_q8, "a second tile must reread the same packed blocks");
    }
    assert_eq!(from_q8, from_publisher, "the same 8-bit weights either way");
}

#[test]
fn packed_blocks_are_checked_before_use_and_read_on_demand() {
    check_packed_blocks(Version::Full, synthetic);
    check_packed_blocks(Version::Light, |dir| synthetic_light(dir, 8));
}

fn check_packed_blocks(version: Version, make: fn(&Path) -> PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let q8 = dir.path().join(version.quantized_file());
    quantize_transformer(&make(dir.path()), &q8).unwrap();
    let load = || LoadedDiffusion::load_taking_turns(&q8, true, TransformerEngine::Burn, Turns::On);
    let mut file = std::fs::read(&q8).unwrap();
    let key = b"visual_transformer_blocks.1.self_attention.key_norm.weight";
    let offset = file.windows(key.len()).position(|bytes| bytes == key).unwrap();
    file[offset] = b'x';
    std::fs::write(&q8, &file).unwrap();
    let error = load().err().expect("missing tensor in the second block");
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert!(error.to_string().contains("key_norm.weight"));

    if !gpu() || !repixel_upscale_diffusion::linux_shared_gpu() {
        return;
    }
    file[offset] = key[0];
    std::fs::write(&q8, file).unwrap();
    let model = load().unwrap();
    let resident = LoadedDiffusion::load_taking_turns(&q8, true, TransformerEngine::Burn, Turns::Off).unwrap();
    let tile = scene(16);
    assert_eq!(model.upscale_rgb(&tile, 16, 4).unwrap(), resident.upscale_rgb(&tile, 16, 4).unwrap());
    drop(resident);
    // A cached model would still finish the tile after its file was truncated.
    std::fs::File::create(&q8).unwrap();
    let error = model.upscale_rgb(&scene(16), 16, 4).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert!(error.to_string().contains("could not be read"));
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

/// Where the real models' files are, when a computer has them.
fn models_dir() -> PathBuf {
    std::env::var_os("REPIXEL_MODELS_DIR").map_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/cache"), PathBuf::from)
}

/// The files of the real model's `version`, when they are there: RePixel's 8-bit transformer file (what an install
/// keeps), or else the publisher's.
fn real_model(version: Version) -> Option<PathBuf> {
    let folder = models_dir().join("kandinsky-imagesr-2.0");
    let files = [version.quantized_file(), version.transformer_file()].map(|f| folder.join(f));
    let weights = files.into_iter().find(|p| p.is_file()).unwrap_or_else(|| folder.join(version.quantized_file()));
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
    matches_the_publishers_pipeline(Version::Full, "");
}

#[test]
fn the_real_light_version_matches_the_publishers_pipeline() {
    matches_the_publishers_pipeline(Version::Light, "light-");
}

/// Compares `version`'s tiles with the reference tiles whose names begin with `prefix`.
fn matches_the_publishers_pipeline(version: Version, prefix: &str) {
    let Some(weights) = real_model(version) else { return };
    if !gpu() {
        return;
    }
    let reference = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/it/reference");
    // One engine at a time: each holds up to about 9 GB. Candle reaches a graphics card only on a Mac.
    let engines: &[TransformerEngine] =
        if cfg!(target_os = "macos") { &[TransformerEngine::Candle, TransformerEngine::Burn] } else { &[TransformerEngine::Burn] };
    for &engine in engines {
        let model = LoadedDiffusion::load_on(&weights, true, engine).unwrap();
        let bar = if model.computes_in_bf16() { MIN_PSNR } else { MIN_PSNR_F32 };
        for (scale, level) in [(4, 4), (2, 4), (1, 4), (4, 8)] {
            let side = 1024 / scale;
            let input = scene(side);
            let start = std::time::Instant::now();
            let output = model.upscale_rgb(&input, side, level).unwrap();
            let elapsed = start.elapsed();
            let ours = crop(&output, 128, 128, 256);
            let theirs = decode(&std::fs::read(reference.join(format!("{prefix}x{scale}-c{level}.png"))).unwrap()).unwrap();
            let theirs = theirs.convert(ChannelLayout::Rgb, craft::image_codecs::SampleType::U8).into_data();
            let db = psnr(&ours, &theirs);
            eprintln!("{version:?}, {engine:?}: x{scale} at strength {level} in {elapsed:?}, {db:.2} dB from the publisher's pipeline (at least {bar} dB)");
            assert!(db >= bar, "{version:?}, {engine:?}: x{scale} at strength {level}: {db:.2} dB");
        }
    }
}

/// Exercise the same loader and retry path the desktop app uses.
#[test]
fn the_installed_runner_matches_the_publisher_on_a_real_tile() {
    use craft_ai_engine::ModelRunner;
    let Some(weights) = real_model(Version::Full) else { return };
    if !gpu() {
        return;
    }
    let start = std::time::Instant::now();
    let mut model = DiffusionRunner::new().unwrap().load(&weights).unwrap();
    let loaded = start.elapsed();
    let out = model.run(&request(256, Some(4.into())), &RunContext::detached()).unwrap();
    let elapsed = start.elapsed();
    let Payload::Inline { data, .. } = &out[0].payload else { panic!("an inline picture") };
    let image = decode(data).unwrap();
    assert_eq!(image.dimensions(), (1024, 1024));
    let ours = image.convert(ChannelLayout::Rgb, craft::image_codecs::SampleType::U8).into_data();
    let reference = decode(include_bytes!("reference/x4-c4.png")).unwrap();
    let theirs = reference.convert(ChannelLayout::Rgb, craft::image_codecs::SampleType::U8).into_data();
    let db = psnr(&crop(&ours, 128, 128, 256), &theirs);
    eprintln!("Load {loaded:?}, tile {:?}, {db:.2} dB from the publisher", elapsed - loaded);
    assert!(db >= MIN_PSNR_F32);
}
