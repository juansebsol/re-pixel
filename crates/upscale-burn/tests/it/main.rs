//! The Burn runner against the shared engine contract (synthetic weights) and against the Candle runner — itself
//! checked against an independent ONNX runtime — with the real model when its checkpoint is in `models/cache/`.
//! Tests that need a graphics card say so and pass on a computer without one; `REPIXEL_MODELS_REQUIRED=1` makes a
//! missing model file a failure.

use candle_core::{Device, Tensor};
use craft::image_codecs::{ChannelLayout, EncodeOptions, Format, Image, encode};
use craft_ai_core::{CapabilityId, ErrorKind, InputRole, Payload, Request};
use craft_ai_engine::testing::check_runner_paced;
use repixel_upscale_burn::{Kind, LoadedBurn, SrvggBurnRunner, graphics_card_answers};
use rten_tensor::prelude::*;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The card tests take turns: the memory tests read the card memory Burn holds for the whole process, which another
/// test's tiles would add to while they run.
static CARD: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The graphics card, held until the test ends, or `None` (with a reason) on a computer where no card answers.
fn gpu() -> Option<std::sync::MutexGuard<'static, ()>> {
    // A card test that fails leaves the lock poisoned; the next one still runs.
    let card = CARD.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let answers = graphics_card_answers();
    if std::env::var("REPIXEL_GPU_REQUIRED").as_deref() == Ok("1") {
        assert!(answers && repixel_gpu::device().identity().is_some_and(|id| id.physical.is_some()), "hardware GPU required for this test");
        if std::env::var("REPIXEL_APPLE_VULKAN").as_deref() == Ok("1") {
            assert!(repixel_gpu::apple_vulkan(), "Apple Vulkan initialization fell back to the default device");
        }
    }
    if answers {
        return Some(card);
    }
    eprintln!("skipped: no graphics card answers on this computer");
    None
}

/// A small network of the right shape: 4 features, 1 hidden convolution, scale 4.
fn synthetic_weights(dir: &Path) -> PathBuf {
    let d = Device::Cpu;
    let mut map: HashMap<String, Tensor> = HashMap::new();
    let conv = |map: &mut HashMap<String, Tensor>, i: usize, out: usize, input: usize| {
        map.insert(format!("body.{i}.weight"), Tensor::full(0.05f32, (out, input, 3, 3), &d).unwrap());
        map.insert(format!("body.{i}.bias"), Tensor::full(0.01f32, out, &d).unwrap());
    };
    conv(&mut map, 0, 4, 3);
    map.insert("body.1.weight".into(), Tensor::full(0.25f32, 4, &d).unwrap());
    conv(&mut map, 2, 4, 4);
    map.insert("body.3.weight".into(), Tensor::full(0.25f32, 4, &d).unwrap());
    conv(&mut map, 4, 48, 4);
    let path = dir.join("synthetic.safetensors");
    candle_core::safetensors::save(&map, &path).unwrap();
    path
}

#[test]
fn nonfinite_primary_tensors_are_rejected_before_inference() {
    let Some(_card) = gpu() else { return };
    let dir = tempfile::tempdir().unwrap();
    let path = synthetic_weights(dir.path());
    let original = candle_core::safetensors::load(&path, &Device::Cpu).unwrap();
    for name in ["body.0.weight", "body.1.weight", "body.4.bias"] {
        let mut tensors = original.clone();
        tensors.insert(name.into(), Tensor::full(f32::NAN, original[name].shape(), &Device::Cpu).unwrap());
        candle_core::safetensors::save(&tensors, &path).unwrap();
        assert!(repixel_upscale_candle::check_weights(&path).is_err(), "{name}");
        assert!(LoadedBurn::load(&path).is_err(), "{name}");
    }
}

fn picture(w: u32, h: u32) -> Vec<u8> {
    (0..w * h * 3).map(|i| ((i.wrapping_mul(2_654_435_761) >> 24) as u8 / 2).wrapping_add(((i / 3) % w) as u8)).collect()
}

/// A photo-like picture: smooth shading, a hard-edged disc and a little grain.
fn scene(w: u32, h: u32) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (f64::from(x), f64::from(y));
            let grain = f64::from(((y * w + x).wrapping_mul(2_654_435_761) >> 28) as u8);
            let disc = (fx - f64::from(w) / 2.0).hypot(fy - f64::from(h) / 2.0) < f64::from(w.min(h)) / 3.0;
            let r = 128.0 + 90.0 * (fx / 17.0).sin() * (fy / 23.0).cos();
            let g = fx * 200.0 / f64::from(w) + 20.0;
            let b = if disc { 210.0 } else { 45.0 };
            rgb.extend([r + grain, g + grain, b + grain].map(|v| v.clamp(0.0, 255.0) as u8));
        }
    }
    rgb
}

fn png(rgb: Vec<u8>, w: u32, h: u32) -> Vec<u8> {
    encode(&Image::from_u8(w, h, ChannelLayout::Rgb, rgb).unwrap(), Format::Png, &EncodeOptions::default()).unwrap()
}

fn max_diff(a: &[u8], b: &[u8]) -> u8 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).max().unwrap_or(0)
}

#[test]
fn the_runner_passes_the_shared_engine_conformance_suite() {
    let Some(_card) = gpu() else { return };
    let dir = tempfile::tempdir().unwrap();
    let weights = synthetic_weights(dir.path());
    let capability = CapabilityId::parse("image.upscale").unwrap();
    let good = Request::new(capability.clone()).with_input(InputRole::Source, Payload::inline("image/png", png(picture(8, 6), 8, 6)).unwrap());
    let bad = Request::new(capability);
    // The first run measures kernels (autotune) and compiles shaders: 50 ms between the suite's polls allows 50 s.
    check_runner_paced(Arc::new(SrvggBurnRunner::new().unwrap()), &weights, &good, &bad, ErrorKind::InvalidRequest, std::time::Duration::from_millis(50))
        .unwrap();
}

#[test]
fn synthetic_weights_give_what_candle_gives() {
    let Some(_card) = gpu() else { return };
    let dir = tempfile::tempdir().unwrap();
    let weights = synthetic_weights(dir.path());
    let (w, h) = (20, 14);
    let rgb = picture(w, h);
    let ours = LoadedBurn::load(&weights).unwrap().upscale_rgb(&rgb, w, h).unwrap();
    let candle = repixel_upscale_candle::LoadedSrvgg::load(&weights, Device::Cpu).unwrap().upscale_rgb(&rgb, w, h).unwrap();
    assert!(max_diff(&ours, &candle) <= 1, "the same network on two engines");
}

/// The shared engine runs each request (a tile) on a new thread. Tiles of one size, each on a thread of its own, must
/// reuse the card memory the first tiles took: with a cubecl stream per thread, every tile kept its own pool, and an
/// 8 GB card ran out after a dozen tiles. Needs a card; CI's runners have none, so it is checked where one answers.
#[test]
fn tiles_on_new_threads_reuse_the_cards_memory() {
    let Some(_card) = gpu() else { return };
    let dir = tempfile::tempdir().unwrap();
    let weights = synthetic_weights(dir.path());
    let model = Arc::new(std::sync::Mutex::new(LoadedBurn::load(&weights).unwrap()));
    let (w, h) = (192, 160);
    let rgb = Arc::new(picture(w, h));
    let tiles_on_new_threads = |count: usize| {
        for _ in 0..count {
            let (model, rgb) = (model.clone(), rgb.clone());
            std::thread::spawn(move || model.lock().unwrap().upscale_rgb(&rgb, w, h).unwrap()).join().unwrap();
        }
    };
    let reserved = || repixel_gpu::device().memory_pool_usage().expect("Burn's GPU backend reports its pools").bytes_reserved;
    // The first tiles choose kernels (autotune) and fill the pool.
    tiles_on_new_threads(2);
    let warm = reserved();
    tiles_on_new_threads(6);
    let after = reserved();
    eprintln!("card memory Burn holds: {warm} bytes after 2 tiles, {after} after 8");
    assert!(after <= warm, "each tile on a new thread took more card memory: {warm} bytes after 2 tiles, {after} after 8");
}

/// The shared engine unloads a model (idle, or to make room) and loads it again when a job needs it. Each model works
/// on a stream of its own, and a stream keeps its memory pool after the model is gone, so a model loaded again must
/// reuse a dropped model's stream rather than add one. Needs a card, as above.
#[test]
fn a_model_loaded_again_reuses_the_cards_memory() {
    let Some(_card) = gpu() else { return };
    let dir = tempfile::tempdir().unwrap();
    let weights = Arc::new(synthetic_weights(dir.path()));
    let (w, h) = (192, 160);
    let rgb = Arc::new(picture(w, h));
    let loads_on_new_threads = |count: usize| {
        for _ in 0..count {
            let (weights, rgb) = (weights.clone(), rgb.clone());
            std::thread::spawn(move || LoadedBurn::load(&weights).unwrap().upscale_rgb(&rgb, w, h).unwrap()).join().unwrap();
        }
    };
    let reserved = || repixel_gpu::device().memory_pool_usage().expect("Burn's GPU backend reports its pools").bytes_reserved;
    loads_on_new_threads(2);
    let warm = reserved();
    loads_on_new_threads(4);
    let after = reserved();
    eprintln!("card memory Burn holds: {warm} bytes after 2 loads, {after} after 6");
    assert!(after <= warm, "each load took more card memory: {warm} bytes after 2 loads, {after} after 6");
}

#[test]
fn files_that_are_not_this_network_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let junk = dir.path().join("junk.safetensors");
    std::fs::write(&junk, b"not safetensors").unwrap();
    assert!(LoadedBurn::load(&junk).is_err());
    let Some(_card) = gpu() else { return };
    let mut map: HashMap<String, Tensor> = HashMap::new();
    map.insert("body.0.weight".into(), Tensor::zeros((4, 1, 3, 3), candle_core::DType::F32, &Device::Cpu).unwrap());
    map.insert("body.0.bias".into(), Tensor::zeros(4, candle_core::DType::F32, &Device::Cpu).unwrap());
    let wrong = dir.path().join("wrong.safetensors");
    candle_core::safetensors::save(&map, &wrong).unwrap();
    let error = LoadedBurn::load(&wrong).err().expect("a network of another shape is refused");
    assert!(error.to_string().contains("not Real-ESRGAN"), "{error}");
}

/// The real model's safetensors, converted from the checkpoint in `models/cache/` by the Candle crate's converter.
fn real_weights() -> Option<(tempfile::TempDir, PathBuf)> {
    let dir = std::env::var_os("REPIXEL_MODELS_DIR").map_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/cache"), PathBuf::from);
    let pth = dir.join("realesr-general-x4v3-pth/realesr-general-x4v3.pth");
    if !pth.is_file() {
        assert_ne!(std::env::var("REPIXEL_MODELS_REQUIRED").as_deref(), Ok("1"), "{} is required but missing", pth.display());
        eprintln!("skipped: {} is not there", pth.display());
        return None;
    }
    let out = tempfile::tempdir().unwrap();
    let weights = out.path().join("realesr-general-x4v3.safetensors");
    repixel_upscale_candle::pth_to_safetensors(&pth, &weights).unwrap();
    Some((out, weights))
}

#[test]
fn the_real_model_matches_the_candle_runner() {
    let Some((_dir, weights)) = real_weights() else { return };
    let Some(_card) = gpu() else { return };
    let (w, h) = (64, 48);
    let rgb = picture(w, h);
    let ours = LoadedBurn::load(&weights).unwrap().upscale_rgb(&rgb, w, h).unwrap();
    let candle = repixel_upscale_candle::LoadedSrvgg::load(&weights, Device::Cpu).unwrap().upscale_rgb(&rgb, w, h).unwrap();
    let diff = max_diff(&ours, &candle);
    eprintln!("largest difference Burn (GPU) vs Candle (CPU): {diff}/255");
    assert!(diff <= 1);
}

#[test]
fn real_tiles_reproduce_the_whole_picture() {
    let Some((_dir, weights)) = real_weights() else { return };
    let Some(_card) = gpu() else { return };
    let model = LoadedBurn::load(&weights).unwrap();
    let (w, h) = (100, 70);
    let rgb = picture(w, h);
    let whole = model.upscale_rgb(&rgb, w, h).unwrap();
    let mut tiled = vec![0u8; whole.len()];
    for tile in repixel_tiling::plan(w, h, 40, 34).unwrap() {
        let input = repixel_tiling::extract(&rgb, w, h, 3, tile.input).unwrap();
        let output = model.upscale_rgb(&input, tile.input.w, tile.input.h).unwrap();
        repixel_tiling::place(&mut tiled, w, h, 3, 4, &tile, &output).unwrap();
    }
    let diff = max_diff(&whole, &tiled);
    eprintln!("largest difference tiled vs whole: {diff}/255");
    assert!(diff <= 1, "seams: {diff}/255");
}

/// A file from `models/cache/`, or `None` (with a reason) when it is not there.
fn cached(name: &str) -> Option<PathBuf> {
    let dir = std::env::var_os("REPIXEL_MODELS_DIR").map_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/cache"), PathBuf::from);
    let path = dir.join(name);
    if path.is_file() {
        return Some(path);
    }
    assert_ne!(std::env::var("REPIXEL_MODELS_REQUIRED").as_deref(), Ok("1"), "{} is required but missing", path.display());
    eprintln!("skipped: {} is not there", path.display());
    None
}

/// darktable's RealPLKSR checkpoint as safetensors, read with Candle's pickle reader (no code is executed).
fn darktable_weights(dir: &Path) -> Option<PathBuf> {
    let pth = cached("darktable-realplksr/4x_realplksr_mssim_pretrain.pth")?;
    let tensors = ["params_ema", "params"]
        .into_iter()
        .find_map(|key| candle_core::pickle::read_all_with_key(&pth, Some(key)).ok().filter(|t| !t.is_empty()))
        .or_else(|| candle_core::pickle::read_all_with_key(&pth, None).ok())
        .unwrap();
    let map: HashMap<String, Tensor> = tensors.into_iter().collect();
    let out = dir.join("darktable-realplksr.safetensors");
    candle_core::safetensors::save(&map, &out).unwrap();
    Some(out)
}

#[test]
fn real_plksr_matches_an_independent_onnx_runtime() {
    let dir = tempfile::tempdir().unwrap();
    let Some(weights) = darktable_weights(dir.path()) else { return };
    let Some(onnx) = cached("darktable-realplksr/model_x4.onnx") else { return };
    let Some(_card) = gpu() else { return };
    assert_eq!(Kind::of_file(&weights), Some(Kind::RealPlksr));
    // The export's input is fixed at 256 × 256. A photo-like picture: on pure noise this deep, normalised network
    // amplifies float rounding (GPU against processor) to a few levels in a few pixels, which says nothing about the
    // network being the same.
    let (w, h) = (256u32, 256u32);
    let rgb = scene(w, h);
    let ours = LoadedBurn::load_as(&weights, Kind::RealPlksr).unwrap().upscale_rgb(&rgb, w, h).unwrap();
    let model = rten::Model::load_file(&onnx).unwrap();
    let planar: Vec<f32> = (0..3).flat_map(|c| rgb.iter().skip(c).step_by(3).map(|v| f32::from(*v) / 255.0).collect::<Vec<_>>()).collect();
    let input = rten_tensor::NdTensor::from_data([1, 3, h as usize, w as usize], planar);
    let output: rten_tensor::NdTensor<f32, 4> = model.run_one(input.view().into(), None).unwrap().try_into().unwrap();
    let (ow, oh) = (w as usize * 4, h as usize * 4);
    assert_eq!(output.shape(), [1, 3, oh, ow]);
    let mut theirs = vec![0u8; ow * oh * 3];
    for c in 0..3 {
        for y in 0..oh {
            for x in 0..ow {
                theirs[(y * ow + x) * 3 + c] = (output[[0, c, y, x]].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        }
    }
    let diff = max_diff(&ours, &theirs);
    eprintln!("largest difference RealPLKSR (Burn, GPU) vs the ONNX export (rten): {diff}/255");
    assert!(diff <= 1, "{diff}/255");
}

#[test]
fn photo_fast_output_features_fit_the_selected_vulkan_device() {
    let Some(_card) = gpu() else { return };
    if let Some((_, limit)) = repixel_gpu::apple_adapter() {
        let pixels = repixel_upscale_burn::rrdb_max_pixels();
        assert!(pixels > 0 && pixels * 16 * 64 * 4 <= limit);
    }
}

#[test]
fn compression_repair_handles_a_tile_above_the_m1_opengl_buffer_limit() {
    if std::env::var("REPIXEL_APPLE_VULKAN").as_deref() != Ok("1") {
        return;
    }
    let Some(weights) = cached("1xDeJPG_realplksr_otf/1xDeJPG_realplksr_otf.safetensors") else { return };
    let Some(_card) = gpu() else { return };
    let model = LoadedBurn::load_as(&weights, Kind::RealPlksr).unwrap();
    let (w, h) = (736, 669);
    let rgb = scene(w, h);
    let repaired = model.upscale_rgb(&rgb, w, h).unwrap();
    assert_eq!(repaired.len(), rgb.len());
    assert!(repaired != rgb && repaired.windows(2).any(|pair| pair[0] != pair[1]));
}

#[test]
fn the_web_photo_model_loads_and_enlarges() {
    let Some(weights) = cached("4xNomosWebPhoto_RealPLKSR/4xNomosWebPhoto_RealPLKSR.safetensors") else { return };
    let Some(_card) = gpu() else { return };
    assert_eq!(Kind::of_file(&weights), Some(Kind::RealPlksr));
    let model = LoadedBurn::load(&weights).unwrap();
    assert_eq!(model.scale(), 4);
    let rgb = picture(24, 20);
    assert_eq!(model.upscale_rgb(&rgb, 24, 20).unwrap().len(), 96 * 80 * 3);
    // The first model's runner refuses this file rather than running it as the wrong network.
    assert!(LoadedBurn::load_as(&weights, Kind::Srvgg).is_err());
}

#[test]
fn dat_matches_an_independent_onnx_runtime() {
    let Some(weights) = cached("4xRealWebPhoto_v4_dat2/4xRealWebPhoto_v4_dat2.safetensors") else { return };
    let Some(onnx) = cached("4xRealWebPhoto_v4_dat2/4xRealWebPhoto_v4_dat2_fp32_opset17.onnx") else { return };
    let Some(_card) = gpu() else { return };
    assert_eq!(Kind::of_file(&weights), Some(Kind::Dat));
    // Not a multiple of the windows' 32 pixels either way, so the padding and the shifted windows' mask are exercised.
    let (w, h) = (72u32, 56u32);
    let rgb = scene(w, h);
    let ours = LoadedBurn::load_as(&weights, Kind::Dat).unwrap().upscale_rgb(&rgb, w, h).unwrap();
    let model = rten::Model::load_file(&onnx).unwrap();
    let planar: Vec<f32> = (0..3).flat_map(|c| rgb.iter().skip(c).step_by(3).map(|v| f32::from(*v) / 255.0).collect::<Vec<_>>()).collect();
    let input = rten_tensor::NdTensor::from_data([1, 3, h as usize, w as usize], planar);
    let output: rten_tensor::NdTensor<f32, 4> = model.run_one(input.view().into(), None).unwrap().try_into().unwrap();
    let (ow, oh) = (w as usize * 4, h as usize * 4);
    assert_eq!(output.shape(), [1, 3, oh, ow]);
    let mut theirs = vec![0u8; ow * oh * 3];
    for c in 0..3 {
        for y in 0..oh {
            for x in 0..ow {
                theirs[(y * ow + x) * 3 + c] = (output[[0, c, y, x]].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        }
    }
    let diff = max_diff(&ours, &theirs);
    let mean = ours.iter().zip(&theirs).map(|(a, b)| f64::from(a.abs_diff(*b))).sum::<f64>() / ours.len() as f64;
    eprintln!("largest difference DAT (Burn, GPU) vs the ONNX export (rten): {diff}/255, mean {mean:.4}");
    assert!(diff <= 1, "{diff}/255");
}

#[test]
fn real_esrgan_x4plus_loads_and_enlarges_and_is_not_taken_for_another_network() {
    let Some(pth) = cached("RealESRGAN_x4plus-pth/RealESRGAN_x4plus.pth") else { return };
    let Some(_card) = gpu() else { return };
    let dir = tempfile::tempdir().unwrap();
    let weights = dir.path().join("RealESRGAN_x4plus.safetensors");
    repixel_upscale_candle::face_pth_to_safetensors(&pth, &weights).unwrap();
    assert_eq!(Kind::of_file(&weights), Some(Kind::Rrdb));
    let model = LoadedBurn::load(&weights).unwrap();
    assert_eq!(model.scale(), 4);
    let (w, h) = (40, 32);
    let side = repixel_upscale_burn::rrdb_max_pixels().isqrt() as u32 + 1;
    let error = model.upscale_rgb(&vec![0; (side * side * 3) as usize], side, side).unwrap_err();
    assert_eq!(error.kind, ErrorKind::InvalidRequest);
    let out = model.upscale_rgb(&scene(w, h), w, h).unwrap();
    assert_eq!(out.len(), (w * 4 * h * 4 * 3) as usize);
    // The disc in the middle stays blue and the corners stay dark blue: the network keeps the picture.
    let at = |x: u32, y: u32| out[((y * w * 4 + x) * 3 + 2) as usize];
    assert!(at(w * 2, h * 2) > at(4, 4), "the bright disc stays brighter than the background");
    assert!(LoadedBurn::load_as(&weights, Kind::RealPlksr).is_err());
}

/// GFPGAN v1.4's checkpoint (PyTorch's older layout) as safetensors, through RePixel's converter (no code is executed).
fn gfpgan_weights(dir: &Path) -> Option<PathBuf> {
    let pth = cached("gfpgan-v1.4-pth/GFPGANv1.4.pth")?;
    let out = dir.join("GFPGANv1.4.safetensors");
    repixel_upscale_candle::face_pth_to_safetensors(&pth, &out).unwrap();
    Some(out)
}

/// The noise each of the export's 15 style convolutions adds, in layer order. The export baked in one random draw
/// (the publisher's code draws fresh noise unless told not to), not the noise stored with the weights. The ninth is
/// the export's `onnx::Add_1399`, an identity of `onnx::Add_1397` that the runtime folds away, so it is read from there.
const GFPGAN_EXPORT_NOISE: [&str; 15] = [
    "onnx::Add_1341",
    "onnx::Add_1349",
    "onnx::Add_1351",
    "onnx::Add_1365",
    "onnx::Add_1367",
    "onnx::Add_1381",
    "onnx::Add_1383",
    "onnx::Add_1397",
    "onnx::Add_1397",
    "onnx::Add_1413",
    "onnx::Add_1415",
    "onnx::Add_1424",
    "onnx::Add_1426",
    "onnx::Add_1435",
    "onnx::Add_1437",
];

#[test]
fn gfpgan_matches_an_independent_onnx_runtime() {
    let dir = tempfile::tempdir().unwrap();
    let Some(weights) = gfpgan_weights(dir.path()) else { return };
    let Some(onnx) = cached("gfpgan-v1.4-onnx/GFPGANv1.4.onnx") else { return };
    let Some(_card) = gpu() else { return };
    assert_eq!(Kind::of_file(&weights), Some(Kind::Gfpgan));
    let side = repixel_upscale_burn::FACE_SIDE;
    let rgb = scene(side as u32, side as u32);
    let planar: Vec<f32> = (0..3).flat_map(|c| rgb.iter().skip(c).step_by(3).map(|v| f32::from(*v) / 127.5 - 1.0).collect::<Vec<_>>()).collect();
    let reference = rten::Model::load_file(&onnx).unwrap();
    let input = rten_tensor::NdTensor::from_data([1, 3, side, side], planar.clone());
    let mut names: Vec<&str> = GFPGAN_EXPORT_NOISE.to_vec();
    names.dedup();
    let mut wanted: Vec<_> = names.iter().map(|n| reference.node_id(n).unwrap()).collect();
    wanted.push(reference.output_ids()[0]);
    let mut values = reference.run(vec![(reference.input_ids()[0], input.view().into())], &wanted, None).unwrap();
    let output: rten_tensor::NdTensor<f32, 4> = values.pop().unwrap().try_into().unwrap();
    assert_eq!(output.shape(), [1, 3, side, side]);
    let noises: HashMap<&str, rten_tensor::NdTensor<f32, 4>> = names.into_iter().zip(values).map(|(n, v)| (n, v.try_into().unwrap())).collect();
    // The same network with the export's noise in place of the stored noise (strength 1, the term as the noise).
    let mut map = candle_core::safetensors::load(&weights, &Device::Cpu).unwrap();
    for (k, name) in GFPGAN_EXPORT_NOISE.iter().enumerate() {
        let noise = &noises[name];
        let n = noise.shape()[2];
        let conv = if k == 0 { "stylegan_decoder.style_conv1".to_owned() } else { format!("stylegan_decoder.style_convs.{}", k - 1) };
        map.insert(format!("{conv}.weight"), Tensor::new(&[1.0f32], &Device::Cpu).unwrap());
        map.insert(
            format!("stylegan_decoder.noises.noise{k}"),
            Tensor::from_vec(noise.iter().copied().collect::<Vec<f32>>(), (1, 1, n, n), &Device::Cpu).unwrap(),
        );
    }
    // The export also has no bias for the seventh style convolution (`style_convs.6`): it adds the eighth's there.
    // The published weights have a bias of their own for each, and this network uses them; for the comparison it is
    // given the export's choice, so what is checked is the operations, not that export's defect.
    let eighth = map["stylegan_decoder.style_convs.7.bias"].clone();
    map.insert("stylegan_decoder.style_convs.6.bias".to_owned(), eighth);
    let with_export_noise = dir.path().join("gfpgan-export-noise.safetensors");
    candle_core::safetensors::save(&map, &with_export_noise).unwrap();
    let model = LoadedBurn::load_as(&with_export_noise, Kind::Gfpgan).unwrap();
    let ours = model.face_forward_planar(planar).unwrap();
    let theirs: Vec<f32> = output.iter().copied().collect();
    // In 8-bit levels: the output's -1..1 is 255 levels.
    let levels: Vec<f32> = ours.iter().zip(&theirs).map(|(a, b)| (a - b).abs() * 127.5).collect();
    let worst = levels.iter().copied().fold(0.0f32, f32::max);
    let mean = levels.iter().sum::<f32>() / levels.len() as f32;
    eprintln!("GFPGAN (Burn, GPU) vs the ONNX export (rten): largest {worst:.3} levels, mean {mean:.4} levels");
    assert!(worst <= 1.0, "largest difference {worst} levels");
    // The restorer's own entry point takes and gives 8-bit faces.
    let restored = LoadedBurn::load_as(&weights, Kind::Gfpgan).unwrap().restore_face(&rgb).unwrap();
    assert_eq!(restored.len(), side * side * 3);
}
