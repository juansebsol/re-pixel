//! The adapter end to end with the real model, when its checkpoint is in `models/cache/` (or `REPIXEL_MODELS_DIR`):
//! installing it through the shared tool desk makes the role ready, and a tile run as a job of the shared client
//! gives what the runner gives directly. Skips with a reason when the file is missing; `REPIXEL_MODELS_REQUIRED=1`
//! makes that a failure.

use repixel_inference::{Downloadable, Inference, TilePoll, UpscaleModel, UpscaleStatus};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

fn checkpoint() -> Option<PathBuf> {
    cached("realesr-general-x4v3-pth/realesr-general-x4v3.pth")
}

fn cached(name: &str) -> Option<PathBuf> {
    let dir = std::env::var_os("REPIXEL_MODELS_DIR").map_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/cache"), PathBuf::from);
    let path = dir.join(name);
    if path.is_file() {
        return Some(path);
    }
    assert_ne!(std::env::var("REPIXEL_MODELS_REQUIRED").as_deref(), Ok("1"), "{} is required but missing", path.display());
    eprintln!("skipped: {} is not there (see docs/model-integration.md)", path.display());
    None
}

fn wait(mut job: repixel_inference::TileJob) -> TilePoll {
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        match job.poll() {
            TilePoll::Running(_) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(5)),
            other => return other,
        }
    }
}

#[test]
fn an_installed_checkpoint_makes_the_role_ready_and_runs_tiles() {
    let Some(pth) = checkpoint() else { return };
    let dir = tempfile::tempdir().unwrap();
    let inference = Inference::with_store(dir.path().join("connections.json")).unwrap();
    let installed = inference.install_upscaler(&pth).unwrap();
    assert!(installed.bound, "an empty store binds the role to the new model");
    assert!(installed.weights.starts_with(dir.path()), "weights go beside the store given");
    let UpscaleStatus::Ready { model, .. } = inference.upscale_status() else { panic!("{:?}", inference.upscale_status()) };
    assert!(model.contains("Real-ESRGAN"), "{model}");

    let (w, h) = (24u32, 16u32);
    let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i * 37 % 251) as u8).collect();
    let TilePoll::Done { rgb: out, width, height } = wait(inference.start_tile(rgb.clone(), w, h).unwrap()) else { panic!("the tile did not finish") };
    assert_eq!((width, height), (w * 4, h * 4));
    let direct = repixel_upscale_candle::LoadedSrvgg::load(&installed.weights, candle_cpu()).unwrap().upscale_rgb(&rgb, w, h).unwrap();
    let worst = out.iter().zip(&direct).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
    assert!(worst <= 1, "the client's job and a direct run agree (largest difference {worst})");

    // Installing again keeps the binding and the file.
    let again = inference.install_upscaler(&pth).unwrap();
    assert!(!again.bound, "a role already bound is left as it is");
}

/// A download goes into the models folder chosen in the shared store, and the model runs from there. The General
/// model's two published checkpoints are put in the chosen folder first, so the download finds them and fetches
/// nothing; its cancel flag is set, so a fetch from anywhere else would stop before connecting.
#[test]
fn a_download_lands_in_the_chosen_folder_and_runs_from_there() {
    let (Some(pth), Some(weak)) = (checkpoint(), cached("realesr-general-wdn-x4v3-pth/realesr-general-wdn-x4v3.pth")) else { return };
    let dir = tempfile::tempdir().unwrap();
    let inference = Inference::with_store(dir.path().join("ai").join("connections.json")).unwrap();
    let chosen = dir.path().join("big disk").join("AI models");
    inference.set_models_folder(&chosen).unwrap();
    let published = chosen.join(repixel_inference::WEIGHTS_FOLDER);
    std::fs::create_dir_all(&published).unwrap();
    for file in [&pth, &weak] {
        std::fs::copy(file, published.join(file.file_name().unwrap())).unwrap();
    }
    let cancel = AtomicBool::new(true);
    inference.download(Downloadable::Upscaler(UpscaleModel::General), false, &cancel, &mut |_, _| {}).unwrap();
    assert!(published.join(repixel_inference::WEIGHTS_FILE).is_file(), "converted into the chosen folder");
    let default = inference.models_folder().unwrap().default;
    assert!(!default.join(repixel_inference::WEIGHTS_FOLDER).join(repixel_inference::WEIGHTS_FILE).exists(), "nothing in the default folder");
    assert!(inference.denoise_available(), "the weak-denoise weights were converted beside it");
    assert!(inference.installed_elsewhere().unwrap().is_empty(), "it runs from the folder models go into");
    let (w, h) = (24u32, 16u32);
    let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i * 37 % 251) as u8).collect();
    let TilePoll::Done { width, .. } = wait(inference.start_tile(rgb, w, h).unwrap()) else { panic!("the tile did not finish") };
    assert_eq!(width, w * 4, "it runs from the chosen folder");
}

/// A model installed before the folder changed stays where it is and keeps working, is listed as used from another
/// folder, and is not downloaded or installed a second time into the new folder.
#[test]
fn a_model_in_the_earlier_folder_keeps_working_and_is_not_kept_twice() {
    let Some(pth) = checkpoint() else { return };
    let dir = tempfile::tempdir().unwrap();
    let inference = Inference::with_store(dir.path().join("ai").join("connections.json")).unwrap();
    let first = inference.install_upscaler(&pth).unwrap();
    let chosen = dir.path().join("big disk");
    inference.set_models_folder(&chosen).unwrap();
    assert!(matches!(inference.upscale_status(), UpscaleStatus::Ready { .. }), "still ready: {:?}", inference.upscale_status());
    let elsewhere = inference.installed_elsewhere().unwrap();
    assert!(
        elsewhere.iter().any(|m| m.what == Downloadable::Upscaler(UpscaleModel::General) && m.file == first.weights && m.bytes > 0),
        "listed where it is: {elsewhere:?}"
    );
    let general = Downloadable::Upscaler(UpscaleModel::General);
    assert!(inference.check_download(general).is_err_and(|e| e.to_string().contains("another models folder")));
    let cancel = AtomicBool::new(true);
    assert!(inference.download(general, false, &cancel, &mut |_, _| {}).is_err_and(|e| e.to_string().contains("another models folder")));
    assert!(inference.install_upscaler(&pth).is_err_and(|e| e.to_string().contains("another models folder")));
    assert!(!chosen.join(repixel_inference::WEIGHTS_FOLDER).join(repixel_inference::WEIGHTS_FILE).exists(), "no second copy");
    assert!(first.weights.is_file(), "the first copy is untouched");
    // Back in the folder it is in, it is in its place again.
    inference.use_default_models_folder().unwrap();
    assert!(inference.installed_elsewhere().unwrap().is_empty());
    assert!(inference.check_download(general).is_ok());
}

/// The web-photo file installs as its own tool: that tool is ready and runs tiles through the shared client, and
/// the General tool is left as it was.
#[test]
fn the_web_photo_model_installs_as_its_own_tool() {
    let Some(file) = cached("4xNomosWebPhoto_RealPLKSR/4xNomosWebPhoto_RealPLKSR.safetensors") else { return };
    if !repixel_upscale_burn::graphics_card_answers() {
        eprintln!("skipped: no graphics card answers here");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let inference = Inference::with_store(dir.path().join("connections.json")).unwrap();
    let installed = inference.install_upscaler(&file).unwrap();
    assert_eq!(installed.which, UpscaleModel::WebPhoto);
    assert!(installed.bound);
    assert!(matches!(inference.status(UpscaleModel::WebPhoto), UpscaleStatus::Ready { .. }), "{:?}", inference.status(UpscaleModel::WebPhoto));
    assert!(matches!(inference.status(UpscaleModel::General), UpscaleStatus::Unavailable { .. }), "the other tool is untouched");
    let (w, h) = (24u32, 16u32);
    let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i * 37 % 251) as u8).collect();
    let TilePoll::Done { width, height, .. } = wait(inference.start_tile_for(UpscaleModel::WebPhoto, rgb, w, h).unwrap()) else {
        panic!("the tile did not finish")
    };
    assert_eq!((width, height), (w * 4, h * 4));
}

fn candle_cpu() -> repixel_upscale_candle::Device {
    repixel_upscale_candle::Device::Cpu
}

fn write_weights(path: &Path, tensors: impl IntoIterator<Item = (String, Vec<usize>)>) {
    let mut header = serde_json::Map::new();
    let mut end = 0;
    for (layer, shape) in tensors {
        let start = end;
        end += shape.iter().product::<usize>() * 4;
        header.insert(layer, serde_json::json!({"dtype":"F32","shape":shape,"data_offsets":[start,end]}));
    }
    let header = serde_json::to_vec(&header).unwrap();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.resize(bytes.len() + end, 0);
    std::fs::write(path, bytes).unwrap();
}

fn srvgg_weights(path: &Path, features: usize) {
    srvgg_at_scale(path, features, 4);
}

fn srvgg_at_scale(path: &Path, features: usize, scale: usize) {
    let output = 3 * scale * scale;
    write_weights(
        path,
        [
            ("0.weight", vec![features, 3, 3, 3]),
            ("0.bias", vec![features]),
            ("1.weight", vec![features]),
            ("2.weight", vec![output, features, 3, 3]),
            ("2.bias", vec![output]),
        ]
        .map(|(name, shape)| (format!("body.{name}"), shape)),
    );
}

fn gpu_available() -> bool {
    let available = repixel_upscale_burn::graphics_card_answers();
    if std::env::var("REPIXEL_GPU_REQUIRED").as_deref() == Ok("1") {
        if std::env::var("REPIXEL_APPLE_VULKAN").as_deref() == Ok("1") {
            assert!(repixel_upscale_diffusion::apple_vulkan(), "Apple Vulkan requested but initialization fell back to the default GPU");
        }
        assert!(available, "the upscaler needs a working GPU");
        if cfg!(target_os = "linux") {
            assert!(repixel_upscale_diffusion::linux_adapter().is_some(), "missing Linux hardware adapter");
        }
    }
    available
}

/// An install from before the graphics-card route left the tool on the processor route; installing again moves
/// RePixel's choice to the card where the GPU is preferred, and the devices readout follows.
#[test]
fn installing_again_moves_an_earlier_processor_choice_to_the_graphics_card() {
    let gpu = if cfg!(target_os = "macos") { "Metal GPU" } else { "graphics card" };
    let shared = cfg!(target_os = "macos") || repixel_upscale_diffusion::linux_shared_gpu();
    let available = gpu_available();
    let fallback = repixel_upscale_candle::devices_label(&repixel_upscale_candle::devices());
    let expected = if shared && available { gpu } else { fallback.as_str() };
    let dir = tempfile::tempdir().unwrap();
    // A tiny 4x SRVGG network keeps the binding test independent of downloaded checkpoints.
    let pth = dir.path().join("general.safetensors");
    srvgg_weights(&pth, 4);
    let store = dir.path().join("connections.json");
    let inference = Inference::with_store(&store).unwrap();
    let first = inference.install_upscaler(&pth).unwrap();
    assert_eq!(inference.devices_label().as_deref(), Some(expected), "a fresh install chooses the preferred device");
    // What an earlier version did, in another store: the processor route alone, as the tool's choice.
    let feature = repixel_inference::upscale_feature().unwrap();
    let old = tempfile::tempdir().unwrap();
    let old_store = old.path().join("connections.json");
    let old_desk = craft_ai_client::ToolDesk::new(
        craft_ai_client::AiClient::new(
            craft_ai_core::AppId::new("repixel").unwrap(),
            craft_ai_native::shared::SharedStore::new(&old_store),
            std::sync::Arc::new(craft_ai_native::secrets::EnvStore::new()),
        ),
        craft_ai_native::shared::SharedStore::new(&old_store),
        None,
    );
    old_desk.enable_native_with(&feature, "candle", &first.weights).unwrap();
    let earlier = Inference::with_store(&old_store).unwrap();
    assert_eq!(earlier.devices_label().as_deref(), Some(fallback.as_str()), "the earlier install uses Candle");
    assert_eq!(earlier.tiling(UpscaleModel::General).max_pixels, repixel_inference::MAX_TILE_PIXELS);
    earlier.install_upscaler(&pth).unwrap();
    assert_eq!(earlier.devices_label().as_deref(), Some(expected), "installing again selects the preferred device");
}

/// Version 0.2.1 and earlier registered the art, text and repair routes under the id of the model whose network they
/// share, so the shared request log named that model. The carry-over gives each route its own id with the same file,
/// and the tool's choices (the launcher's and RePixel's own) follow it, so the tool stays ready.
#[test]
fn routes_registered_under_another_models_id_are_carried_over_to_their_own() {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("connections.json");
    let shared = || craft_ai_native::shared::SharedStore::new(&store);
    let app = craft_ai_core::AppId::new("repixel").unwrap();
    let client = || craft_ai_client::AiClient::new(app.clone(), shared(), std::sync::Arc::new(craft_ai_native::secrets::EnvStore::new()));
    let weights = dir.path().join("weights.safetensors");
    srvgg_weights(&weights, 4);
    let inference = Inference::with_store(&store).unwrap();
    // As 0.2.1 left it: the text route under the web-photo model's id, the art routes under the General model's, and
    // RePixel's own choice of the art tool's graphics-card route (made on a Mac).
    let desk = craft_ai_client::ToolDesk::new(client(), shared(), None);
    let mut text = repixel_inference::text_feature().unwrap();
    text.locals[0].native[0].model = repixel_upscale_burn::WEB_PHOTO_MODEL_ID.to_owned();
    desk.enable_native_with(&text, "burn", &weights).unwrap();
    let mut art = repixel_inference::art_feature().unwrap();
    for route in &mut art.locals[0].native {
        route.model = repixel_upscale_burn::MODEL_ID.to_owned();
    }
    desk.enable_native_with(&art, "candle", &weights).unwrap();
    let card = desk.enable_native_with(&art, "burn", &weights).unwrap();
    let mut engines = craft_ai_client::EngineRegistry::new();
    for runner in repixel_upscale_burn::runners() {
        engines.register_arc(runner);
    }
    let mut factory = craft_ai_client::ProviderFactory::standard();
    factory.register_engines(engines);
    client().with_factory(factory).bind(inference.role(UpscaleModel::Art), &card.connection, &card.model).unwrap();
    let model_of = |which| shared().load().unwrap().resolve(&app, inference.role(which)).unwrap().model.id.to_string();
    assert_eq!(model_of(UpscaleModel::Text), repixel_upscale_burn::WEB_PHOTO_MODEL_ID, "set up as 0.2.1 left it");
    assert_eq!(model_of(UpscaleModel::Art), repixel_upscale_burn::MODEL_ID, "set up as 0.2.1 left it");

    inference.carry_over_model_ids().unwrap();
    assert_eq!(model_of(UpscaleModel::Text), repixel_upscale_burn::TEXT_MODEL_ID);
    assert_eq!(model_of(UpscaleModel::Art), repixel_upscale_candle::ART_MODEL_ID);
    let launcher = shared().load().unwrap().defaults.into_iter().find(|b| b.role == inference.role(UpscaleModel::Art).id).unwrap();
    assert_eq!(launcher.model.to_string(), repixel_upscale_candle::ART_MODEL_ID, "the launcher's choice follows too");
    for which in [UpscaleModel::Text, UpscaleModel::Art] {
        assert!(matches!(inference.status(which), UpscaleStatus::Ready { .. }), "{which:?}: {:?}", inference.status(which));
    }
    let carried = std::fs::read(&store).unwrap();
    inference.carry_over_model_ids().unwrap();
    assert_eq!(std::fs::read(&store).unwrap(), carried, "nothing is left to carry over, so nothing is written");
}

#[test]
fn a_cancelled_tile_reports_cancelled_or_finishes_first() {
    let Some(pth) = checkpoint() else { return };
    let dir = tempfile::tempdir().unwrap();
    let inference = Inference::with_store(dir.path().join("connections.json")).unwrap();
    inference.install_upscaler(&pth).unwrap();
    let job = inference.start_tile(vec![128; 512 * 512 * 3], 512, 512).unwrap();
    job.cancel();
    assert!(matches!(wait(job), TilePoll::Cancelled | TilePoll::Done { .. }));
}

#[test]
fn tiles_over_the_limit_are_refused_before_they_start() {
    let dir = tempfile::tempdir().unwrap();
    let inference = Inference::with_store(dir.path().join("connections.json")).unwrap();
    assert!(inference.start_tile(vec![0; 3], 2048, 2048).is_err());
}

/// The published face model and its face finder, installed from a folder holding both, become the face tool; a file
/// that is not the published one is refused before anything is registered.
#[test]
fn the_face_model_installs_from_its_published_files_and_a_wrong_file_is_refused() {
    let (Some(pth), Some(finder)) = (cached("gfpgan-v1.4-pth/GFPGANv1.4.pth"), cached("yunet-2023mar/face_detection_yunet_2023mar.onnx")) else {
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let inference = Inference::with_store(dir.path().join("connections.json")).unwrap();
    // A wrong file under the published name.
    let fake = dir.path().join("fake");
    std::fs::create_dir(&fake).unwrap();
    std::fs::write(fake.join(repixel_inference::FACE_FILE), b"not the checkpoint").unwrap();
    std::fs::copy(&finder, fake.join(repixel_inference::FACE_DETECTOR_FILE)).unwrap();
    assert!(inference.install_faces_from(&fake.join(repixel_inference::FACE_FILE)).is_err());
    assert!(matches!(inference.face_status(), UpscaleStatus::Unavailable { .. }), "nothing was registered");
    // The download refuses before fetching anything when the terms are not accepted.
    let cancel = std::sync::atomic::AtomicBool::new(false);
    assert!(inference.download(repixel_inference::Downloadable::Faces, false, &cancel, &mut |_, _| {}).is_err());
    if !repixel_upscale_burn::graphics_card_answers() {
        eprintln!("skipped: no graphics card answers here");
        return;
    }
    let real = dir.path().join("real");
    std::fs::create_dir(&real).unwrap();
    std::fs::copy(&pth, real.join(repixel_inference::FACE_FILE)).unwrap();
    std::fs::copy(&finder, real.join(repixel_inference::FACE_DETECTOR_FILE)).unwrap();
    let installed = inference.install_faces_from(&real.join(repixel_inference::FACE_FILE)).unwrap();
    assert!(installed.bound);
    assert!(matches!(inference.face_status(), UpscaleStatus::Ready { .. }), "{:?}", inference.face_status());
    assert!(inference.face_detector().is_ok_and(|d| d.is_file()), "the face finder sits beside the model");
    assert!(matches!(inference.status(UpscaleModel::General), UpscaleStatus::Unavailable { .. }), "the upscale tools are untouched");
}

#[test]
fn files_that_are_not_the_fine_detail_model_are_not_installed() {
    use repixel_upscale_diffusion::{CONFIG_FILE, QUANTIZED_FILE, TRANSFORMER_FILE, VAE_FILE};
    let dir = tempfile::tempdir().unwrap();
    let inference = Inference::with_store(dir.path().join("connections.json")).unwrap();
    let source = dir.path().join("source");
    std::fs::create_dir_all(&source).unwrap();
    for file in [TRANSFORMER_FILE, CONFIG_FILE, VAE_FILE] {
        std::fs::write(source.join(file), b"not the model").unwrap();
    }
    assert!(inference.install_fine_detail(&source.join(TRANSFORMER_FILE)).is_err());
    assert!(matches!(inference.fine_detail_status(), UpscaleStatus::Unavailable { .. }), "nothing was registered");
    assert!(!dir.path().join("models").join(repixel_inference::WEIGHTS_FOLDER).join(QUANTIZED_FILE).exists(), "nothing was converted");
}

/// Where this computer does not meet Fine detail's requirements (a PC whose card or memory is too small), the
/// model does not run either, for the reason its download gives.
#[test]
fn where_fine_detail_is_refused_it_does_not_run_for_the_reason_its_download_gives() {
    let room = repixel_inference::download_room(repixel_inference::Downloadable::Upscaler(UpscaleModel::FineDetail)).unwrap();
    let Some((room, refusal)) = room.and_then(|r| r.refusal.clone().map(|refusal| (r, refusal))) else {
        eprintln!("skipped: this computer meets Fine detail's requirements");
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let inference = Inference::with_store(dir.path().join("connections.json")).unwrap();
    // The runner itself loads wherever Burn finds a card, so the app asks before a run as before a download. Only
    // what the install needs refuses the download alone: the free disk, and a Mac's memory (GitHub's Mac runners
    // have 7 GB); the model cannot be installed there, so a run is not asked about them.
    let status = inference.status(UpscaleModel::FineDetail);
    if status != (UpscaleStatus::Unavailable { reason: refusal.clone() }) {
        let short_of_disk = room.disk_free.is_some_and(|free| free < room.disk);
        let a_small_mac = cfg!(target_os = "macos") && room.memory_here.is_some_and(|m| m < room.memory);
        assert!(short_of_disk || a_small_mac, "the download is refused ({refusal}) for a reason a run is refused for too, yet: {status:?}");
        return;
    }
    let started = inference.start_tile_for(UpscaleModel::FineDetail, vec![0; 256 * 256 * 3], 256, 256);
    assert_eq!(started.err().map(|e| e.to_string()), Some(refusal));
}

#[test]
fn a_graphics_card_is_accepted_at_the_persons_risk_only_where_its_memory_cannot_be_read() {
    use repixel_inference::UnreadCard;
    let dir = tempfile::tempdir().unwrap();
    let inference = Inference::with_store(dir.path().join("connections.json")).unwrap();
    let fine_detail = repixel_inference::Downloadable::Upscaler(UpscaleModel::FineDetail);
    let Some(before) = inference.download_room(fine_detail).unwrap() else { panic!("Fine detail always says what it needs") };
    let accepted = inference.accept_unread_card();
    let after = inference.download_room(fine_detail).unwrap();
    if before.unread_card == Some(UnreadCard::MayAccept) {
        assert!(accepted.is_ok(), "{accepted:?}");
        let after = after.unwrap_or_else(|| panic!("Fine detail always says what it needs"));
        assert!(after.unread_card == Some(UnreadCard::Accepted) && after.refusal.is_none(), "{after:?}");
        assert!(inference.status(UpscaleModel::FineDetail) != UpscaleStatus::Unavailable { reason: before.refusal.unwrap_or_default() });
    } else {
        // Shared memory, known VRAM or another failed requirement leaves nothing to confirm.
        // The free disk is read live, and other tests write files meanwhile, so it alone is left out.
        assert!(accepted.is_err(), "nothing to accept here, yet it was accepted");
        let without_free_disk = |room: repixel_inference::Room| repixel_inference::Room { disk_free: None, ..room };
        assert_eq!(after.map(without_free_disk), Some(without_free_disk(before)));
    }
}

#[test]
fn the_fine_detail_model_installs_in_8_bits_and_only_its_own_original_goes() {
    installs_in_8_bits_and_only_its_own_original_goes(repixel_core::FineDetailVersion::Full, repixel_upscale_diffusion::Version::Full);
}

#[test]
fn the_light_fine_detail_model_installs_in_8_bits_and_only_its_own_original_goes() {
    installs_in_8_bits_and_only_its_own_original_goes(repixel_core::FineDetailVersion::Light, repixel_upscale_diffusion::Version::Light);
}

fn installs_in_8_bits_and_only_its_own_original_goes(version: repixel_core::FineDetailVersion, files: repixel_upscale_diffusion::Version) {
    let Some(source) = cached(&format!("kandinsky-imagesr-2.0/{}", files.transformer_file())) else { return };
    let room = repixel_inference::download_room(repixel_inference::Downloadable::Upscaler(version.model())).unwrap();
    if let Some(refusal) = room.and_then(|r| r.refusal) {
        eprintln!("skipped: {refusal}");
        return;
    }
    if !repixel_upscale_diffusion::graphics_card_answers() {
        eprintln!("skipped: no graphics card this model runs on");
        return;
    }
    let found = source.clone();
    let source = std::fs::canonicalize(source).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let inference = Inference::with_store(dir.path().join("connections.json")).unwrap();
    // The publisher's files where a download puts them; the transformer of several GB linked, not copied.
    let folder = dir.path().join("models").join(repixel_inference::WEIGHTS_FOLDER);
    std::fs::create_dir_all(&folder).unwrap();
    let own = folder.join(files.transformer_file());
    std::fs::hard_link(&source, &own).unwrap();
    for file in [files.config_file(), repixel_upscale_diffusion::VAE_FILE] {
        std::fs::copy(found.with_file_name(file), folder.join(file)).unwrap();
    }
    let installed = inference.install_fine_detail(&own).unwrap();
    assert!(installed.bound, "nothing else was chosen for the tool");
    for each in repixel_core::FineDetailVersion::ALL {
        assert_eq!(matches!(inference.status(each.model()), UpscaleStatus::Ready { .. }), each == version, "only {version:?} runs: {each:?}");
    }
    assert_eq!(inference.fine_detail_version(), version, "the one installed is the one used");
    let q8 = folder.join(files.quantized_file());
    assert!(std::fs::metadata(&q8).unwrap().len() < std::fs::metadata(&source).unwrap().len() * 3 / 5, "the 8-bit file is the one kept");
    assert!(!own.exists(), "RePixel's own copy of the original goes once converted");
    assert!(source.is_file(), "a file the person keeps elsewhere stays");
    // Installing again needs only the 8-bit file.
    assert!(inference.install_fine_detail(&own).is_ok());
}

/// Files chosen by hand install a model without the network: one that is not the model's is refused with the files it
/// needs, and once one of two is found only the other is asked for.
#[test]
fn files_chosen_by_hand_are_checked_and_only_those_still_missing_are_asked_for() {
    use repixel_core::DownloadReason;
    let dir = tempfile::tempdir().unwrap();
    let inference = Inference::with_store(dir.path().join("connections.json")).unwrap();
    let general = Downloadable::Upscaler(UpscaleModel::General);
    let install = |files: &[PathBuf]| inference.install_files(general, files, false, &AtomicBool::new(false), &mut |_, _| {});
    let problem = |files: &[PathBuf]| match install(files) {
        Err(repixel_inference::InferenceError::Files(problem)) => problem,
        other => panic!("{other:?}"),
    };
    let other = dir.path().join("holiday.jpg");
    std::fs::write(&other, b"not a model").unwrap();
    let wrong = problem(&[other]);
    assert_eq!((wrong.reason, wrong.files.len()), (DownloadReason::WrongFile, 2));

    let (Some(pth), Some(weak)) = (checkpoint(), cached("realesr-general-wdn-x4v3-pth/realesr-general-wdn-x4v3.pth")) else { return };
    let renamed = dir.path().join("download (3)");
    std::fs::copy(&pth, &renamed).unwrap();
    let one = problem(&[renamed]);
    assert_eq!(one.reason, DownloadReason::FileMissing);
    assert_eq!(one.files.iter().map(|f| f.file.as_str()).collect::<Vec<_>>(), ["realesr-general-wdn-x4v3.pth"]);

    install(&[weak]).unwrap();
    assert!(matches!(inference.upscale_status(), UpscaleStatus::Ready { .. }));
    assert!(inference.denoise_available(), "both files were taken");
}

#[test]
fn linux_tiles_fit_the_active_graphics_buffer() {
    if !cfg!(target_os = "linux") || !gpu_available() {
        return;
    }
    let Some(buffer) = repixel_upscale_diffusion::linux_buffer() else {
        eprintln!("skipped: no Linux hardware adapter");
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let inference = Inference::with_store(dir.path().join("connections.json")).unwrap();
    let store = || craft_ai_native::shared::SharedStore::new(dir.path().join("connections.json"));
    let client =
        craft_ai_client::AiClient::new(craft_ai_core::AppId::new("repixel").unwrap(), store(), std::sync::Arc::new(craft_ai_native::secrets::EnvStore::new()));
    let desk = craft_ai_client::ToolDesk::new(client, store(), None);
    let weights = dir.path().join("model.safetensors");
    srvgg_weights(&weights, 64);
    for (model, feature) in [(UpscaleModel::General, repixel_inference::upscale_feature()), (UpscaleModel::Art, repixel_inference::art_feature())] {
        desk.enable_native_with(&feature.unwrap(), "burn", &weights).unwrap();
        let pixels = inference.tiling(model).max_pixels;
        assert_eq!(pixels, repixel_inference::MAX_TILE_PIXELS.min(buffer.bytes / (64 * 4)));
    }
    srvgg_weights(&weights, 128);
    let pixels = inference.tiling(UpscaleModel::General).max_pixels;
    assert_eq!(pixels, repixel_inference::MAX_TILE_PIXELS.min(buffer.bytes / (128 * 4)));
    let net = repixel_upscale_burn::LoadedBurn::load(&weights).unwrap();
    let side = pixels.isqrt() as u32 + 1;
    let err = net.upscale_rgb(&vec![0; (side * side * 3) as usize], side, side).unwrap_err();
    assert_eq!(err.kind, craft_ai_core::ErrorKind::InvalidRequest);
    let photo = inference.tiling(UpscaleModel::Photo).max_pixels;
    let padded = photo.isqrt().next_multiple_of(32);
    assert!(photo > 0 && photo * 16 * 64 * 4 <= buffer.bytes && padded * padded * 3 * 256 * 4 <= buffer.bytes);
    let repair = inference.repair_tiling().max_pixels;
    assert!(repair > 0 && repair * 128 * 4 <= buffer.bytes);
    for model in [UpscaleModel::WebPhoto, UpscaleModel::Text] {
        assert_eq!(inference.tiling(model).max_pixels, repair);
    }
    let fast = inference.tiling(UpscaleModel::PhotoFast).max_pixels;
    assert!(fast > 0 && fast * 16 * 64 * 4 <= buffer.bytes);
}

fn web_photo_weights(weights: &Path, hidden: usize, scale: usize) {
    // One synthetic RealPLKSR block. Only its mixer needs a wide layer.
    let layers = [
        ("0", 4, 3, 3),
        ("1.channel_mixer.0", hidden, 4, 3),
        ("1.channel_mixer.2", 4, hidden, 3),
        ("1.lk.conv", 2, 2, 3),
        ("1.attn.f.0", 4, 4, 3),
        ("1.refine", 4, 4, 1),
        ("3", 3 * scale * scale, 4, 3), // Dropout leaves a gap.
        ("99", 8192, 1, 1),             // Unused weights must not change the tile size.
    ];
    let convs = layers
        .into_iter()
        .flat_map(|(name, out, input, k)| [(format!("feats.{name}.weight"), vec![out, input, k, k]), (format!("feats.{name}.bias"), vec![out])]);
    write_weights(weights, convs.chain(["weight", "bias"].map(|part| (format!("feats.1.norm.{part}"), vec![4]))));
}

#[test]
fn imported_web_photo_uses_its_own_mixer_width() {
    if !gpu_available() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let weights = dir.path().join("wide.safetensors");
    let hidden = 160;
    web_photo_weights(&weights, hidden, 4);
    let inference = Inference::with_store(dir.path().join("connections.json")).unwrap();
    let installed = inference.install_upscaler(&weights).unwrap();
    assert_eq!(installed.which, UpscaleModel::WebPhoto);
    let cap = inference.tiling(UpscaleModel::WebPhoto).max_pixels;
    let max = repixel_upscale_burn::WEB_PHOTO_MAX_PIXELS;
    let expected = repixel_upscale_diffusion::linux_buffer().map_or(max, |buffer| max.min(buffer.bytes / (hidden as u64 * 4)));
    assert_eq!(cap, expected);
    let side = cap.isqrt() as u32 + 1;
    let net = repixel_upscale_burn::LoadedBurn::load(&installed.weights).unwrap();
    let error = net.upscale_rgb(&vec![0; (side * side * 3) as usize], side, side).unwrap_err();
    assert_eq!(error.kind, craft_ai_core::ErrorKind::InvalidRequest);
    assert_eq!(net.upscale_rgb(&[128; 12 * 12 * 3], 12, 12).unwrap().len(), 48 * 48 * 3);

    if let Some(buffer) = repixel_upscale_diffusion::linux_buffer() {
        web_photo_weights(&installed.weights, 512, 4);
        let replaced = inference.tiling(UpscaleModel::WebPhoto).max_pixels;
        assert_eq!(replaced, max.min(buffer.bytes / (512 * 4)));
        let meta = installed.weights.metadata().unwrap();
        let replacement = installed.weights.with_extension("new");
        let file = std::fs::File::create(&replacement).unwrap();
        file.set_len(meta.len()).unwrap();
        file.set_modified(meta.modified().unwrap()).unwrap();
        drop(file);
        std::fs::rename(replacement, &installed.weights).unwrap();
        assert!(matches!(inference.status(UpscaleModel::WebPhoto), UpscaleStatus::Unavailable { .. }));
        assert_eq!(inference.tiling(UpscaleModel::WebPhoto).max_pixels, 0);
        web_photo_weights(&installed.weights, hidden, 4);
        assert!(matches!(inference.status(UpscaleModel::WebPhoto), UpscaleStatus::Ready { .. }));
    }
    std::fs::write(&installed.weights, b"truncated").unwrap();
    assert!(matches!(inference.status(UpscaleModel::WebPhoto), UpscaleStatus::Unavailable { .. }));
    assert_eq!(inference.tiling(UpscaleModel::WebPhoto).max_pixels, 0);
}

fn replace_output_bias(weights: &Path, outputs: usize) -> Vec<u8> {
    let mut bytes = std::fs::read(weights).unwrap();
    let start = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..start]).unwrap();
    let offset = start + header["feats.3.bias"]["data_offsets"][0].as_u64().unwrap() as usize;
    bytes[offset..offset + outputs * 4].copy_from_slice(&0.5f32.to_le_bytes().repeat(outputs));
    std::fs::write(weights, &bytes).unwrap();
    bytes
}

#[test]
fn fine_detail_checks_the_decoder_and_config_during_a_run() {
    use repixel_core::FineDetailVersion;
    use repixel_upscale_diffusion::{VAE_FILE, Version};
    for (version, files) in [(FineDetailVersion::Full, Version::Full), (FineDetailVersion::Light, Version::Light)] {
        let dir = tempfile::tempdir().unwrap();
        let store = dir.path().join("connections.json");
        let inference = Inference::with_store(&store).unwrap();
        let transformer = dir.path().join(files.transformer_file());
        let terms = repixel_inference::download_terms(Downloadable::Upscaler(version.model())).unwrap();
        for file in &terms.files {
            std::fs::File::create(dir.path().join(&file.file)).unwrap().set_len(file.bytes).unwrap();
        }
        let feature = repixel_inference::fine_detail_feature(version).unwrap();
        tool_desk(&store).enable_native_with(&feature, repixel_upscale_diffusion::ENGINE, &transformer).unwrap();
        for file in [dir.path().join(VAE_FILE), dir.path().join(files.config_file()), transformer] {
            let run = inference.begin_run(version.model()).unwrap();
            run.check().unwrap();
            let size = file.metadata().unwrap().len();
            std::fs::write(&file, b"replacement").unwrap();
            assert!(run.check().is_err());
            std::fs::File::create(&file).unwrap().set_len(size).unwrap();
        }
    }
}

#[test]
fn text_reloads_replaced_weights_between_images() {
    if !gpu_available() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("connections.json");
    let weights = dir.path().join("text.safetensors");
    web_photo_weights(&weights, 8, 2);
    tool_desk(&store).enable_native_with(&repixel_inference::text_feature().unwrap(), "burn", &weights).unwrap();
    let inference = Inference::with_store(&store).unwrap();
    let render = |client: &Inference| {
        let run = client.begin_run(UpscaleModel::Text).unwrap();
        let job = run.start_tile_with(vec![60; 16 * 16 * 3], 16, 16, None, None).unwrap();
        let TilePoll::Done { rgb, .. } = wait(job) else { panic!("Text failed") };
        run.check().unwrap();
        rgb
    };
    let original = render(&inference);
    replace_output_bias(&weights, 12);
    let updated = render(&inference);
    assert!(updated != original);
    assert!(updated == render(&Inference::with_store(&store).unwrap()));
}

#[test]
fn replacing_web_photo_changes_the_next_result_and_refuses_the_wrong_scale() {
    if !gpu_available() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let weights = dir.path().join("model.safetensors");
    let inference = Inference::with_store(dir.path().join("connections.json")).unwrap();
    let model = UpscaleModel::WebPhoto;
    let run = || {
        let job = inference.start_tile_for(model, vec![80; 16 * 16 * 3], 16, 16).unwrap();
        let TilePoll::Done { rgb, .. } = wait(job) else { panic!("Web Photo failed") };
        rgb
    };
    web_photo_weights(&weights, 8, 4);
    let installed = inference.install_upscaler(&weights).unwrap();
    let original = run();
    // Change only the last bias so both valid files have the same length.
    let bytes = replace_output_bias(&weights, 48);
    inference.install_upscaler(&weights).unwrap();
    let replaced = run();
    assert_ne!(original, replaced);
    web_photo_weights(&weights, 8, 2);
    assert!(inference.install_upscaler(&weights).is_err());
    assert_eq!(std::fs::read(&installed.weights).unwrap(), bytes);
    assert_eq!(run(), replaced);
    let mut broken = bytes;
    let index = broken.windows(12).position(|w| w == b"feats.0.bias").unwrap();
    broken[index] = b'x';
    std::fs::write(&installed.weights, broken).unwrap();
    assert!(matches!(inference.status(model), UpscaleStatus::Unavailable { .. }));
}

#[test]
fn imported_depth_controls_tile_context_and_minimum_tile_size() {
    let dir = tempfile::tempdir().unwrap();
    let inference = Inference::with_store(dir.path().join("connections.json")).unwrap();
    let path = dir.path().join("deep.safetensors");
    let write = |depth: usize| {
        let mut tensors = Vec::new();
        for layer in 0..depth {
            let i = layer * 2;
            let input = if layer == 0 { 3 } else { 1 };
            let out = if layer + 1 == depth { 48 } else { 1 };
            tensors.push((format!("body.{i}.weight"), vec![out, input, 3, 3]));
            tensors.push((format!("body.{i}.bias"), vec![out]));
            if layer + 1 < depth {
                tensors.push((format!("body.{}.weight", i + 1), vec![out]));
            }
        }
        write_weights(&path, tensors);
    };
    write(35);
    inference.install_upscaler(&path).unwrap();
    assert!(inference.tile_context() >= 35);
    let max_depth = (repixel_inference::MAX_TILE_PIXELS.isqrt() as usize - 16) / 2;
    write(max_depth);
    // A small graphics buffer may require the CPU route at this depth.
    inference.install_upscaler(&path).unwrap();
    assert!(inference.tiling(UpscaleModel::General).usable_edge().is_some());
    write(max_depth + 1);
    assert!(inference.tiling(UpscaleModel::General).usable_edge().is_none());
    assert!(inference.install_upscaler(&path).is_err());
}

#[test]
fn denoise_requires_the_same_network_as_the_selected_general_weights() {
    let dir = tempfile::tempdir().unwrap();
    let inference = Inference::with_store(dir.path().join("connections.json")).unwrap();
    let primary = dir.path().join(repixel_upscale_candle::GENERAL_WEIGHTS);
    let weak = dir.path().join(repixel_upscale_candle::WEAK_DENOISE_WEIGHTS);
    srvgg_weights(&primary, 8);
    srvgg_weights(&weak, 4);
    inference.install_upscaler(&primary).unwrap();
    assert!(!inference.denoise_available());
    assert!(inference.start_tile_with(UpscaleModel::General, vec![80; 16 * 16 * 3], 16, 16, Some(0.5), None).is_err());
    srvgg_weights(&weak, 8);
    assert!(inference.denoise_available());
}

fn tool_desk(store: &Path) -> craft_ai_client::ToolDesk {
    let shared = || craft_ai_native::shared::SharedStore::new(store);
    let client =
        craft_ai_client::AiClient::new(craft_ai_core::AppId::new("repixel").unwrap(), shared(), std::sync::Arc::new(craft_ai_native::secrets::EnvStore::new()));
    craft_ai_client::ToolDesk::new(client, shared(), None)
}

#[test]
fn failed_validation_on_another_device_does_not_reuse_old_weights() {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("connections.json");
    let weights = dir.path().join("general.safetensors");
    srvgg_weights(&weights, 4);
    let mut replacement = std::fs::read(&weights).unwrap();
    // The fixture ends with the 48 output biases. Keep the file length unchanged.
    replacement.last_chunk_mut::<192>().unwrap().copy_from_slice(&0.5f32.to_le_bytes().repeat(48));

    let inference = Inference::with_store(&store).unwrap();
    let desk = tool_desk(&store);
    let feature = repixel_inference::upscale_feature().unwrap();
    let cpu = desk.enable_native_with(&feature, "candle", &weights).unwrap();
    let gpu = desk.enable_native_with(&feature, "burn", &weights).unwrap();
    let (active, other) = if gpu_available() { (gpu, cpu) } else { (cpu, gpu) };
    let model = UpscaleModel::General;
    let run = |client: &Inference| {
        let job = client.start_tile(vec![80; 16 * 16 * 3], 16, 16).unwrap();
        let TilePoll::Done { rgb, .. } = wait(job) else { panic!("General failed") };
        rgb
    };
    desk.choose(inference.role(model), &active.connection, &active.model).unwrap();
    let original = run(&inference);
    desk.choose(inference.role(model), &other.connection, &other.model).unwrap();
    std::fs::write(&weights, b"incomplete").unwrap();
    assert!(matches!(inference.status(model), UpscaleStatus::Unavailable { .. }));

    std::fs::write(&weights, replacement).unwrap();
    desk.choose(inference.role(model), &active.connection, &active.model).unwrap();
    let replaced = run(&inference);
    assert!(original != replaced);
    assert!(replaced == run(&Inference::with_store(&store).unwrap()));
}

#[test]
fn switching_devices_or_weights_before_tile_submission_invalidates_the_run() {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("connections.json");
    let inference = Inference::with_store(&store).unwrap();
    let desk = tool_desk(&store);
    let model = UpscaleModel::General;
    let feature = repixel_inference::upscale_feature().unwrap();
    let weights = dir.path().join("general.safetensors");
    srvgg_weights(&weights, 4);
    let cpu = desk.enable_native_with(&feature, "candle", &weights).unwrap();
    let gpu = desk.enable_native_with(&feature, "burn", &weights).unwrap();
    desk.choose(inference.role(model), &cpu.connection, &cpu.model).unwrap();
    let run = inference.begin_run(model).unwrap();
    run.check().unwrap();
    desk.choose(inference.role(model), &gpu.connection, &gpu.model).unwrap();
    assert!(run.check().is_err());
    // Restore the original choice before the next check, as a brief switch between tiles would.
    let tile = run.start_tile_with(vec![80; 16 * 16 * 3], 16, 16, None, None);
    desk.choose(inference.role(model), &cpu.connection, &cpu.model).unwrap();
    run.check().unwrap();
    assert!(matches!(tile, Err(repixel_inference::InferenceError::Run(reason)) if reason.contains("model changed")));

    let alternate = dir.path().join("alternate.safetensors");
    srvgg_weights(&alternate, 4);
    let changed = desk.enable_native_with(&feature, "candle", &alternate).unwrap();
    assert_eq!(changed.connection, cpu.connection);
    assert_eq!(changed.model, cpu.model);
    assert!(run.check().is_err());
    let tile = run.start_tile_with(vec![80; 16 * 16 * 3], 16, 16, None, None);
    desk.enable_native_with(&feature, "candle", &weights).unwrap();
    run.check().unwrap();
    assert!(matches!(tile, Err(repixel_inference::InferenceError::Run(reason)) if reason.contains("model changed")));
    drop(run);
    desk.choose(inference.role(model), &gpu.connection, &gpu.model).unwrap();
    inference.begin_run(model).unwrap().check().unwrap();
}

#[test]
fn general_rejects_wrong_scales_and_cannot_be_replaced_during_a_run() {
    let dir = tempfile::tempdir().unwrap();
    let inference = Inference::with_store(dir.path().join("connections.json")).unwrap();
    let model = UpscaleModel::General;
    let weights = dir.path().join("general.safetensors");
    let other = dir.path().join("other.safetensors");
    srvgg_weights(&weights, 8);
    inference.install_upscaler(&weights).unwrap();
    for scale in [2, 8] {
        srvgg_at_scale(&other, 8, scale);
        assert!(inference.install_upscaler(&other).is_err());
        assert!(matches!(inference.status(model), UpscaleStatus::Ready { .. }));
    }
    let run = inference.begin_run(model).unwrap();
    assert!(inference.install_upscaler(&weights).is_err());
    if gpu_available() {
        let web = dir.path().join("web.safetensors");
        web_photo_weights(&web, 8, 4);
        assert_eq!(inference.install_upscaler(&web).unwrap().which, UpscaleModel::WebPhoto);
    }
    run.check().unwrap();
    std::fs::copy(&other, &weights).unwrap();
    assert!(run.check().is_err());
    drop(run);
    assert!(matches!(inference.status(model), UpscaleStatus::Unavailable { .. }));
    srvgg_weights(&weights, 8);
    inference.install_upscaler(&weights).unwrap();
}

#[test]
fn web_photo_requires_room_for_the_overlap_before_replacing_weights() {
    if !cfg!(target_os = "linux") || !gpu_available() {
        return;
    }
    let Some(buffer) = repixel_upscale_diffusion::linux_buffer() else { return };
    let dir = tempfile::tempdir().unwrap();
    let inference = Inference::with_store(dir.path().join("connections.json")).unwrap();
    let file = dir.path().join("wide.safetensors");
    let model = UpscaleModel::WebPhoto;
    web_photo_weights(&file, 8, 4);
    let installed = inference.install_upscaler(&file).unwrap();
    let original = std::fs::read(&installed.weights).unwrap();
    for side in [79u64, 80, 81] {
        let hidden = buffer.bytes / (side * side * 4);
        if hidden > 65536 {
            return;
        }
        web_photo_weights(&file, hidden as usize, 4);
        assert_eq!(repixel_upscale_burn::plksr_max_pixels(Some(&file)).isqrt(), side);
        let result = inference.install_upscaler(&file);
        if side == 81 {
            result.unwrap();
            assert!(matches!(inference.status(model), UpscaleStatus::Ready { .. }));
        } else {
            assert!(result.is_err());
            assert_eq!(std::fs::read(&installed.weights).unwrap(), original);
            std::fs::copy(&file, &installed.weights).unwrap();
            assert!(matches!(inference.status(model), UpscaleStatus::Unavailable { .. }));
            std::fs::write(&installed.weights, &original).unwrap();
        }
    }
}
