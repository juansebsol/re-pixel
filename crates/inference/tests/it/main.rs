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

/// An install from before the graphics-card route left the tool on the processor route; installing again moves
/// RePixel's choice to the card where the GPU is preferred, and the devices readout follows.
#[test]
fn installing_again_moves_an_earlier_processor_choice_to_the_graphics_card() {
    let gpu = if cfg!(target_os = "macos") { "Metal GPU" } else { "graphics card" };
    let shared = cfg!(target_os = "macos") || repixel_upscale_diffusion::linux_shared_gpu();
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
    let fallback = repixel_upscale_candle::devices_label(&repixel_upscale_candle::devices());
    let expected = if shared && available { gpu } else { fallback.as_str() };
    let dir = tempfile::tempdir().unwrap();
    // A tiny 4x SRVGG network keeps the binding test independent of downloaded checkpoints.
    let pth = dir.path().join("general.safetensors");
    let mut header = serde_json::Map::new();
    let mut end = 0;
    for (layer, shape) in [("0.weight", vec![4, 3, 3, 3]), ("0.bias", vec![4]), ("1.weight", vec![4]), ("2.weight", vec![48, 4, 3, 3]), ("2.bias", vec![48])] {
        let start = end;
        end += shape.iter().product::<usize>() * 4;
        header.insert(format!("body.{layer}"), serde_json::json!({"dtype":"F32","shape":shape,"data_offsets":[start,end]}));
    }
    let header = serde_json::to_vec(&header).unwrap();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.resize(bytes.len() + end, 0);
    std::fs::write(&pth, bytes).unwrap();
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
    std::fs::write(&weights, b"weights").unwrap();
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
