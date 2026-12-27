//! End-to-end tests of the CLI binary: exit codes, JSON output and parity with the engine's registry.

use std::process::Command;

fn cli(args: &[&str]) -> (i32, String, String) {
    let store = tempfile::tempdir().unwrap();
    cli_in(store.path(), args)
}

/// The CLI over the shared AI store in `store` (kept between calls).
fn cli_in(store: &std::path::Path, args: &[&str]) -> (i32, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_repixel-cli")).arg("--ai-store").arg(store.join("connections.json")).args(args).output().unwrap();
    (out.status.code().unwrap_or(-1), String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned())
}

#[test]
fn commands_lists_exactly_the_engine_registry() {
    let (code, out, _) = cli(&["--json", "commands"]);
    assert_eq!(code, 0);
    let listed: Vec<serde_json::Value> = serde_json::from_str(&out).unwrap();
    let ids: Vec<&str> = listed.iter().filter_map(|c| c["id"].as_str()).collect();
    let registry: Vec<&str> = repixel_engine::COMMANDS.iter().map(|c| c.id).collect();
    assert_eq!(ids, registry);
}

#[test]
fn a_session_runs_commands_in_order() {
    let (code, out, err) =
        cli(&["--json", "run", r#"{"command":"enhance.set_scale","args":{"request":{"kind":"factor","factor":2}}}"#, r#"{"command":"image.list"}"#]);
    assert_eq!(code, 0, "{err}");
    let lines: Vec<serde_json::Value> = out.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(lines[0]["result"], "done");
    assert_eq!(lines[1]["result"], "images");
}

#[test]
fn a_refused_command_fails_the_process() {
    // A missing file: file.open must fail, never report success, and name only the file.
    let (code, out, err) = cli(&["--json", "run", r#"{"command":"file.open","args":{"paths":["/no/such/dir/photo.jpg"]}}"#]);
    assert_eq!(code, 1);
    assert!(err.contains("photo.jpg could not be opened"), "{err}");
    assert!(!err.contains("/no/such/dir"), "{err}");
    assert!(out.contains(r#""result":"error""#), "{out}");
}

/// A real `w × h` PNG written through the shared encoder.
fn real_png(dir: &std::path::Path, w: u32, h: u32) -> std::path::PathBuf {
    let pixels = repixel_image_io::DisplayImage::from_rgba(repixel_core::Dimensions::new(w, h).unwrap(), vec![200; (w * h * 4) as usize]).unwrap();
    let spec = repixel_core::ExportSpec { suffix: "-t".into(), ..Default::default() };
    repixel_image_io::write_export(&pixels, &spec, &dir.join("photo.png"), dir).unwrap().path
}

#[test]
fn inspect_reads_real_files() {
    let dir = tempfile::tempdir().unwrap();
    let path = real_png(dir.path(), 12, 5);
    let (code, out, err) = cli(&["--json", "inspect", path.to_str().unwrap()]);
    assert_eq!(code, 0, "{err}");
    let v: serde_json::Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["images"][0]["width"], 12);
    assert_eq!(v["images"][0]["format"], "png");
    assert!(!out.contains(&*dir.path().to_string_lossy()), "no paths in reports");
}

#[test]
fn malformed_json_and_unknown_commands_fail() {
    assert_eq!(cli(&["run", "{"]).0, 1);
    assert_eq!(cli(&["run", r#"{"command":"enhance.run"}"#]).0, 1);
}

#[test]
fn models_status_reports_upscaling_unavailable_with_a_reason() {
    let (code, out, _) = cli(&["--json", "models", "status"]);
    assert_eq!(code, 0);
    let v: serde_json::Value = serde_json::from_str(out.trim()).unwrap();
    // Every model is reported under its own name.
    for model in ["general", "web_photo", "art", "text"] {
        assert_eq!(v["models"][model]["status"], "unavailable", "{model}: {v}");
        assert!(!v["models"][model]["reason"].as_str().unwrap_or("").is_empty(), "{model}");
    }
}

#[test]
fn bad_arguments_exit_with_two() {
    assert_eq!(cli(&["no-such-subcommand"]).0, 2);
    assert_eq!(cli(&["upscale", "--crop", "1,2,3", "x.png"]).0, 2, "a crop needs four numbers");
    assert_eq!(cli(&["upscale", "--crop", "0,0,0,10", "x.png"]).0, 2, "an empty crop is refused");
    assert_eq!(cli(&["upscale", "--crop-ratio", "16:0", "x.png"]).0, 2, "a ratio needs two sides");
    assert_eq!(cli(&["upscale", "--crop", "0,0,8,8", "--crop-ratio", "1:1", "x.png"]).0, 2, "a crop and a ratio are not both taken");
    assert_eq!(cli(&["upscale", "--rotate", "45", "x.png"]).0, 2, "only quarter turns");
    assert_eq!(cli(&["upscale", "--straighten", "-46", "x.png"]).0, 2, "a fine turn is at most 45 degrees");
    assert_eq!(cli(&["upscale", "--model", "fine-detail", "--creativity", "9", "x.png"]).0, 2, "the strength goes up to 8");
}

#[test]
fn the_fine_detail_download_names_its_three_files_and_their_terms() {
    for version in ["fine-detail", "fine-detail-light"] {
        let (code, out, err) = cli(&["models", "terms", version]);
        assert_eq!(code, 0, "{err}");
        assert_eq!(out.matches(", huggingface.co)").count(), 3, "the transformer, its configuration and the VAE: {out}");
        assert!(out.contains("GiB of reported memory"), "{out}");
        assert!(out.contains("MIT") && out.contains("Apache-2.0"), "{out}");
    }
}

#[test]
fn upscale_without_a_model_fails_and_writes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let path = real_png(dir.path(), 8, 6);
    let (code, _, err) = cli(&["upscale", path.to_str().unwrap()]);
    assert_eq!(code, 1, "{err}");
    assert!(!err.trim().is_empty());
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1, "only the source is there");
}

/// With the real checkpoint in `models/cache/` (skipped with a reason when it is not there): install, then upscale
/// at 2× into another folder, never next to an existing name.
#[test]
fn an_installed_model_upscales_and_exports() {
    let pth = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/cache/realesr-general-x4v3-pth/realesr-general-x4v3.pth");
    if !pth.is_file() {
        assert_ne!(std::env::var("REPIXEL_MODELS_REQUIRED").as_deref(), Ok("1"), "{} is required but missing", pth.display());
        eprintln!("skipped: {} is not there", pth.display());
        return;
    }
    let store = tempfile::tempdir().unwrap();
    let (code, out, err) = cli_in(store.path(), &["models", "install", pth.to_str().unwrap()]);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("upscaling uses it"), "{out}");
    let dir = tempfile::tempdir().unwrap();
    let out_dir = tempfile::tempdir().unwrap();
    let path = real_png(dir.path(), 12, 5);
    for _ in 0..2 {
        let (code, _, err) = cli_in(store.path(), &["upscale", "--scale", "2", "--out", out_dir.path().to_str().unwrap(), path.to_str().unwrap()]);
        assert_eq!(code, 0, "{err}");
    }
    let mut written: Vec<_> = std::fs::read_dir(out_dir.path()).unwrap().map(|e| e.unwrap().path()).collect();
    written.sort();
    assert_eq!(written.len(), 2, "the second run took a new name: {written:?}");
    let info = repixel_image_io::probe(&written[0], &repixel_image_io::ImportLimits::default()).unwrap();
    assert_eq!((info.dimensions.width(), info.dimensions.height()), (24, 10));
}

/// With the real checkpoint: a batch in one session, each result saved as it is made, every job waited for.
#[test]
fn a_batch_enhances_and_saves_every_image() {
    let pth = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/cache/realesr-general-x4v3-pth/realesr-general-x4v3.pth");
    if !pth.is_file() {
        assert_ne!(std::env::var("REPIXEL_MODELS_REQUIRED").as_deref(), Ok("1"), "{} is required but missing", pth.display());
        eprintln!("skipped: {} is not there", pth.display());
        return;
    }
    let store = tempfile::tempdir().unwrap();
    assert_eq!(cli_in(store.path(), &["models", "install", pth.to_str().unwrap()]).0, 0);
    let dir = tempfile::tempdir().unwrap();
    let out_dir = tempfile::tempdir().unwrap();
    let a = real_png(dir.path(), 10, 6);
    let b_dir = tempfile::tempdir().unwrap();
    let b = real_png(b_dir.path(), 6, 4);
    let open = serde_json::json!({"command": "file.open", "args": {"paths": [a, b]}}).to_string();
    let batch = serde_json::json!({"command": "enhance.run_all", "args": {"save": {"folder": out_dir.path()}}}).to_string();
    let (code, out, err) = cli_in(store.path(), &["--json", "run", &open, &batch]);
    assert_eq!(code, 0, "{err}");
    let last: serde_json::Value = serde_json::from_str(out.lines().last().unwrap()).unwrap();
    let jobs = last["jobs"].as_array().unwrap();
    assert_eq!(jobs.len(), 4, "two enhancements and the two saves they queued: {last}");
    assert!(jobs.iter().all(|j| j["state"]["state"] == "finished"), "{last}");
    assert_eq!(std::fs::read_dir(out_dir.path()).unwrap().count(), 2);
}

/// The models folder is chosen from the command line, kept in the shared store for the next run (and every Craft app),
/// and set back to the default.
/// A model that did not arrive is told with what to do and where each file is, to people and to scripts.
#[test]
fn a_model_that_cannot_be_installed_from_the_files_given_says_where_its_own_are() {
    let dir = tempfile::tempdir().unwrap();
    let wrong = real_png(dir.path(), 4, 4);
    let args = ["models", "install-files", "compression", wrong.to_str().unwrap()];
    let (code, _, err) = cli(&args);
    assert_eq!(code, 1);
    assert!(err.contains("None of the chosen files") && err.contains("https://github.com/Phhofm/models/releases/download/"), "{err}");
    let (_, out, _) = cli(&[&["--json"], &args[..]].concat());
    let v: serde_json::Value = serde_json::from_str(out.trim()).unwrap();
    let problem = &v["jobs"][0]["problem"];
    assert_eq!(problem["reason"], "wrong_file", "{v}");
    assert!(problem["files"][0]["address"].as_str().is_some_and(|a| a.starts_with("https://")), "{v}");
}

#[test]
fn the_models_folder_is_chosen_kept_for_the_next_run_and_set_back() {
    let store = tempfile::tempdir().unwrap();
    let json = |out: &str| serde_json::from_str::<serde_json::Value>(out.trim()).unwrap();
    let (code, out, err) = cli_in(store.path(), &["--json", "models", "folder"]);
    assert_eq!(code, 0, "{err}");
    let default = json(&out)["default"].as_str().unwrap().to_owned();
    assert_eq!(json(&out)["folder"], default.as_str(), "nothing chosen: the default");
    let big = store.path().join("big disk").join("AI models");
    let (code, _, err) = cli_in(store.path(), &["models", "folder", big.to_str().unwrap()]);
    assert_eq!(code, 0, "{err}");
    let (_, out, _) = cli_in(store.path(), &["--json", "models", "folder"]);
    let now = json(&out);
    assert_eq!(now["chosen"], true, "{now}");
    assert!(now["folder"].as_str().is_some_and(|f| f.ends_with("AI models")), "the next run reads it back: {now}");
    let (code, out, _) = cli_in(store.path(), &["--json", "models", "folder", "--default"]);
    assert_eq!(code, 0);
    assert_eq!(json(&out)["folder"], default.as_str());
    assert!(big.is_dir(), "the folder chosen before is left as it is");
}
