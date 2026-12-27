//! `repixel-cli`: RePixel without a window.
//!
//! It builds the same [`Engine`] as the desktop app, with the same services, and runs registered commands on
//! it, so a script gets exactly the desktop app's behaviour. It never initialises the interface and needs no
//! graphical session. Only implemented commands are offered; `repixel-cli commands` lists them.
//!
//! Exit codes: 0 success, 1 a command was refused or failed, 2 the arguments were invalid.

#![forbid(unsafe_code)]
// No panic path in production code: malformed input reports an error (Craft house rules).
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

use clap::{Parser, Subcommand, ValueEnum};
use repixel_core::{
    Colorize, CropRatio, DEFAULT_COLOR_STRENGTH, DustRemoval, EnhanceSettings, ExportFormat, ExportSpec, FaceRestore, FineDetailVersion, JobId, JobState,
    JpegQuality, MAX_RATIO_SIDE, Orientation, PhotoInfo, PhotoVersion, Region, ScaleRequest, SourceDetail, Straighten, UpscaleModel,
};
use repixel_engine::{COMMANDS, Command, DownloadModel, Engine, JobEntry, JobKind, Outcome, Services, UnreadCard};
use repixel_inference::Inference;
use std::io::Write as _;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

#[derive(Parser)]
#[command(name = "repixel-cli", version, about = "RePixel without a window: the desktop app's engine and commands from the command line")]
struct Cli {
    /// Print results as JSON (one object per command) instead of text.
    #[arg(long, global = true)]
    json: bool,
    /// Use this shared AI store file instead of the standard one (an isolated session, a test).
    #[arg(long, global = true, value_name = "FILE")]
    ai_store: Option<PathBuf>,
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// List the registered commands, their kind and their arguments.
    Commands,
    /// AI model state.
    Models {
        #[command(subcommand)]
        command: ModelsCmd,
    },
    /// Open image files and report what their headers say (size, format, depth, colour model, file size).
    Inspect {
        #[arg(required = true, value_name = "FILE")]
        files: Vec<PathBuf>,
    },
    /// Enlarge images with the AI model and write each result beside its source (or into --out). Never replaces
    /// a file: an existing name gets a number.
    Upscale {
        #[arg(required = true, value_name = "FILE")]
        files: Vec<PathBuf>,
        /// Enlarge by this factor (the default is 4).
        #[arg(long, conflicts_with_all = ["width", "height"])]
        scale: Option<f64>,
        /// Make the result this wide, keeping the proportions.
        #[arg(long, conflicts_with = "height")]
        width: Option<u32>,
        /// Make the result this tall, keeping the proportions.
        #[arg(long)]
        height: Option<u32>,
        /// Write the results into this folder instead of beside their sources.
        #[arg(long, value_name = "DIR")]
        out: Option<PathBuf>,
        /// The file format.
        #[arg(long, value_enum, default_value_t = Format::Png)]
        format: Format,
        /// JPEG quality, 1 to 100.
        #[arg(long, default_value_t = 92)]
        quality: u8,
        /// Added to each source's name.
        #[arg(long, default_value = "-repixel", allow_hyphen_values = true)]
        suffix: String,
        /// Give each result its original's modified date, and its created date on Windows and macOS, instead of the
        /// date it is written.
        #[arg(long)]
        keep_file_date: bool,
        /// Keep each photo's own information (EXIF) in its result: when it was taken, the camera, lens and exposure,
        /// the description, author and copyright. Where it was taken is left out.
        #[arg(long)]
        keep_photo_info: bool,
        /// With --keep-photo-info, keep where the photo was taken (GPS) as well.
        #[arg(long, requires = "keep_photo_info")]
        keep_location: bool,
        /// The model: general (small and fast, for slightly soft photos), photo (fur, foliage and landscapes, also
        /// noisy or compressed; needs a graphics card), web-photo (downscaled, recompressed web photos; needs a
        /// graphics card), art (drawings, anime, cartoons), text (screenshots and scans, 2× per pass; needs a
        /// graphics card) or fine-detail (a generative model that draws new detail at 1×, 2× or 4×; the slowest by
        /// far). Check GPU and memory requirements with `models terms fine-detail` or `models terms fine-detail-light`.
        #[arg(long, value_enum, default_value_t = ModelArg::General)]
        model: ModelArg,
        /// How much new detail fine-detail draws: 0 (closest to the picture; for text and faces) to 8. Without it, 4 with
        /// the full version and 6 with the light one. Other models ignore it.
        #[arg(long, value_parser = clap::value_parser!(u8).range(0..=8))]
        creativity: Option<u8>,
        /// Which model photo runs: detailed (a transformer, the most detail; recommended) or faster (Real-ESRGAN
        /// x4plus, about twice as fast, softer; `models download photo-faster` fetches it).
        #[arg(long, value_enum, default_value_t = PhotoVersionArg::Detailed)]
        photo_version: PhotoVersionArg,
        /// Which model fine-detail runs: full (the most detail) or light (half the size, for a PC with 8 GB of memory).
        /// Without it, the one that is installed; the full one where both are.
        #[arg(long, value_enum)]
        fine_detail_version: Option<FineDetailVersionArg>,
        /// The picture's real detail: auto (shrink a picture that was enlarged before; fine-detail takes it as it
        /// is), full (as it is), or 2, 3, 4 (shrink by that much first).
        #[arg(long, default_value = "auto", value_parser = parse_detail)]
        detail: SourceDetail,
        /// Restore faces after enlarging (needs the face model: `repixel-cli models download faces`).
        #[arg(long)]
        faces: bool,
        /// How much of each restored face to use, in percent.
        #[arg(long, default_value_t = 80, value_parser = clap::value_parser!(u8).range(0..=100))]
        face_strength: u8,
        /// Sharpen the enlarged picture by this much, in percent (0: not at all).
        #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u8).range(0..=100))]
        sharpen: u8,
        /// How strongly the General model removes noise, in percent (100: as published; lower keeps grain; needs its
        /// denoise weights, which `models download general` fetches).
        #[arg(long, default_value_t = 100, value_parser = clap::value_parser!(u8).range(0..=100))]
        denoise: u8,
        /// Repair JPEG artefacts before enlarging by this much, in percent (0: off; needs the repair model, which
        /// `models download compression` fetches).
        #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u8).range(0..=100))]
        repair_compression: u8,
        /// Remove dust spots, hairs and scratches, as on a scan of film (slow; needs the dust model, which
        /// `models download dust` fetches): off; first, then enlarge the picture; or only, which does nothing else, so
        /// the picture keeps its size and every other pixel, and the size, model, face and sharpening options do nothing.
        #[arg(long, value_enum, default_value_t = StepArg::Off)]
        dust: StepArg,
        /// Colorize a black and white picture (needs the dust model, which does both: `models download dust` fetches it): off;
        /// first, then enlarge the picture; or only, which does nothing else, so the picture keeps its size. The colors are a
        /// guess, not the ones that were there; colors the picture has are replaced. Its light stays as it is.
        #[arg(long, value_enum, default_value_t = StepArg::Off)]
        colorize: StepArg,
        /// How strong the colors of a colorized picture are, in percent (0: none; 100: as the model draws them).
        #[arg(long, default_value_t = DEFAULT_COLOR_STRENGTH, value_parser = clap::value_parser!(u8).range(0..=100))]
        color_strength: u8,
        /// Enlarge only this part of each image: its left and top edges and its width and height, in the picture's
        /// pixels once it is turned (`--rotate`, `--flip`).
        #[arg(long, value_name = "X,Y,WIDTH,HEIGHT", value_parser = parse_crop)]
        crop: Option<Region>,
        /// Enlarge only the largest centred part of each image with these proportions, width to height (16:9, 1:1).
        #[arg(long, value_name = "WIDTH:HEIGHT", value_parser = parse_ratio, conflicts_with = "crop")]
        crop_ratio: Option<CropRatio>,
        /// Turn each image clockwise by this many degrees first; `--crop` is then in the turned picture's pixels.
        #[arg(long, value_name = "DEGREES", value_parser = parse_turn)]
        rotate: Option<u8>,
        /// Mirror each image first, before any turn: horizontal swaps left and right, vertical top and bottom.
        #[arg(long, value_enum)]
        flip: Option<FlipArg>,
        /// Level each image by a fine turn after any `--rotate`: degrees clockwise, -45 to 45 (negative turns it
        /// anticlockwise). It keeps its size, enlarged just enough to fill its frame.
        #[arg(long, value_name = "DEGREES", allow_hyphen_values = true, value_parser = parse_straighten)]
        straighten: Option<Straighten>,
    },
    /// Run engine commands, given in their JSON form, in order in one session. A command that starts a background
    /// job (enhance.run, export.run) is waited for before the next one runs.
    Run {
        /// Commands such as '{"command":"enhance.set_scale","args":{"request":{"kind":"factor","factor":2}}}'.
        #[arg(required = true, value_name = "JSON")]
        commands: Vec<String>,
    },
}

#[derive(Subcommand)]
enum ModelsCmd {
    /// Whether AI upscaling can run, and why not when it cannot.
    Status,
    /// Make a weights file the upscale model: the publisher's .pth checkpoint (converted to safetensors in the
    /// shared models folder, never executed) or a converted .safetensors. GFPGANv1.4.pth, with the face finder's file
    /// beside it, installs the face model.
    Install {
        #[arg(value_name = "FILE")]
        file: PathBuf,
    },
    /// Download a model from its publisher and install it. Shows the model's terms and stops unless --accept-terms
    /// is given.
    Download {
        #[arg(value_enum)]
        model: DownloadArg,
        /// Accept the model's terms (shown by `repixel-cli models terms`).
        #[arg(long)]
        accept_terms: bool,
        /// Fine detail or the dust and color model on a Windows or Linux PC whose dedicated graphics memory cannot be read: you say the card
        /// has at least 4 GB of its own, and install and run them on it at your own risk. Remembered for that card.
        #[arg(long)]
        accept_unread_card: bool,
    },
    /// Install a model from files you downloaded in a browser, for when RePixel cannot download it: a failed download
    /// lists the files and their addresses. The files are recognised by content, whatever they are called, and copied.
    InstallFiles {
        #[arg(value_enum)]
        model: DownloadArg,
        #[arg(required = true, value_name = "FILE")]
        files: Vec<PathBuf>,
        /// Accept the model's terms (shown by `repixel-cli models terms`).
        #[arg(long)]
        accept_terms: bool,
    },
    /// What downloading a model fetches (files, sizes, sites) and on what terms.
    Terms {
        #[arg(value_enum)]
        model: DownloadArg,
    },
    /// The folder models download and install into. With a folder, models go there from now on (it is made when it
    /// is not there); with --default, they go to the default folder again. The choice is shared with the other Craft
    /// apps. Models already installed stay where they are and keep working from there.
    Folder {
        /// The folder to download and install models into.
        #[arg(value_name = "DIR", conflicts_with = "default")]
        folder: Option<PathBuf>,
        /// Go back to the default folder.
        #[arg(long)]
        default: bool,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum DownloadArg {
    /// The General upscale model (Real-ESRGAN General v3, BSD-3-Clause).
    General,
    /// The photo upscale model (4xBHI DAT2 real by Philip Hofmann, CC-BY-4.0; needs a graphics card).
    Photo,
    /// The photo model's faster version (Real-ESRGAN x4plus, BSD-3-Clause; needs a graphics card).
    PhotoFaster,
    /// The web-photo upscale model (4xNomosWebPhoto RealPLKSR by Philip Hofmann, CC-BY-4.0).
    WebPhoto,
    /// The art upscale model (Real-ESRGAN Anime v3, BSD-3-Clause).
    Art,
    /// The text upscale model (2x Text2HD RealPLKSR by asterixcool, CC-BY-SA-4.0; needs a graphics card).
    Text,
    /// The compression-repair model (1xDeJPG RealPLKSR by Philip Hofmann, CC-BY-4.0; needs a graphics card).
    Compression,
    /// The model that removes dust and scratches, and colorizes (FLUX.2 [klein] 4B in 4 bits by Black Forest Labs,
    /// Apache-2.0): about 2.6 GB. Check requirements with `models terms dust`. `colorize` names the same download.
    #[value(alias = "colorize")]
    Dust,
    /// The face restorer (GFPGAN v1.4) and its face finder (YuNet).
    Faces,
    /// The fine-detail model (Kandinsky ImageSR 2.0 by Kandinsky Lab, MIT; its VAE Apache-2.0): about 8.1 GB fetched,
    /// converted to 4.2 GB kept. Check requirements with `models terms fine-detail`.
    FineDetail,
    /// The fine-detail model's light version (Kandinsky ImageSR 2.0 Flash by Kandinsky Lab, MIT; its VAE Apache-2.0): about
    /// 4.2 GB fetched, converted to 2.2 GB kept. Check requirements with `models terms fine-detail-light`.
    FineDetailLight,
}

impl From<DownloadArg> for DownloadModel {
    fn from(m: DownloadArg) -> Self {
        match m {
            DownloadArg::General => DownloadModel::General,
            DownloadArg::Photo => DownloadModel::Photo,
            DownloadArg::PhotoFaster => DownloadModel::PhotoFast,
            DownloadArg::WebPhoto => DownloadModel::WebPhoto,
            DownloadArg::Art => DownloadModel::Art,
            DownloadArg::Text => DownloadModel::Text,
            DownloadArg::Compression => DownloadModel::Compression,
            DownloadArg::Dust => DownloadModel::Dust,
            DownloadArg::Faces => DownloadModel::Faces,
            DownloadArg::FineDetail => DownloadModel::FineDetail,
            DownloadArg::FineDetailLight => DownloadModel::FineDetailLight,
        }
    }
}

/// A step before enlarging: not done, done first, or the only thing done.
#[derive(Clone, Copy, ValueEnum)]
enum StepArg {
    Off,
    First,
    Only,
}

impl From<StepArg> for DustRemoval {
    fn from(d: StepArg) -> Self {
        match d {
            StepArg::Off => DustRemoval::Off,
            StepArg::First => DustRemoval::First,
            StepArg::Only => DustRemoval::Only,
        }
    }
}

impl From<StepArg> for Colorize {
    fn from(c: StepArg) -> Self {
        match c {
            StepArg::Off => Colorize::Off,
            StepArg::First => Colorize::First,
            StepArg::Only => Colorize::Only,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum ModelArg {
    General,
    Photo,
    WebPhoto,
    Art,
    Text,
    FineDetail,
}

impl From<ModelArg> for UpscaleModel {
    fn from(m: ModelArg) -> Self {
        match m {
            ModelArg::General => UpscaleModel::General,
            ModelArg::Photo => UpscaleModel::Photo,
            ModelArg::WebPhoto => UpscaleModel::WebPhoto,
            ModelArg::Art => UpscaleModel::Art,
            ModelArg::Text => UpscaleModel::Text,
            ModelArg::FineDetail => UpscaleModel::FineDetail,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum PhotoVersionArg {
    Detailed,
    Faster,
}

impl From<PhotoVersionArg> for PhotoVersion {
    fn from(v: PhotoVersionArg) -> Self {
        match v {
            PhotoVersionArg::Detailed => PhotoVersion::Detailed,
            PhotoVersionArg::Faster => PhotoVersion::Faster,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum FineDetailVersionArg {
    Full,
    Light,
}

impl From<FineDetailVersionArg> for FineDetailVersion {
    fn from(v: FineDetailVersionArg) -> Self {
        match v {
            FineDetailVersionArg::Full => FineDetailVersion::Full,
            FineDetailVersionArg::Light => FineDetailVersion::Light,
        }
    }
}

fn parse_crop(text: &str) -> Result<Region, String> {
    let numbers: Vec<u32> =
        text.split(',').map(|n| n.trim().parse::<u32>()).collect::<Result<_, _>>().map_err(|_| "use X,Y,WIDTH,HEIGHT in pixels".to_owned())?;
    match numbers[..] {
        [x, y, width, height] => Region::new(x, y, width, height).map_err(|e| e.to_string()),
        _ => Err("use X,Y,WIDTH,HEIGHT in pixels".to_owned()),
    }
}

fn parse_straighten(text: &str) -> Result<Straighten, String> {
    text.trim().parse::<f64>().ok().and_then(|d| Straighten::new(d).ok()).ok_or_else(|| "use degrees from -45 to 45, as in -2.5".to_owned())
}

/// Clockwise degrees as quarter turns: 90, 180 or 270.
fn parse_turn(text: &str) -> Result<u8, String> {
    match text.trim() {
        "90" => Ok(1),
        "180" => Ok(2),
        "270" => Ok(3),
        _ => Err("use 90, 180 or 270 (degrees clockwise)".to_owned()),
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum FlipArg {
    Horizontal,
    Vertical,
}

fn parse_ratio(text: &str) -> Result<CropRatio, String> {
    text.parse::<CropRatio>().map_err(|_| format!("use WIDTH:HEIGHT, two whole numbers from 1 to {MAX_RATIO_SIDE}, as in 16:9"))
}

fn parse_detail(text: &str) -> Result<SourceDetail, String> {
    match text {
        "auto" => Ok(SourceDetail::Auto),
        "full" => Ok(SourceDetail::Full),
        n => n.parse::<u32>().ok().and_then(|k| SourceDetail::shrink(k).ok()).ok_or_else(|| "use auto, full, 2, 3 or 4".to_owned()),
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum Format {
    Png,
    Jpeg,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let services = match services(cli.ai_store.as_deref()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("repixel-cli: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut engine = Engine::new(services);
    let commands = match cli.command {
        Cmd::Commands => {
            print_commands(cli.json);
            return ExitCode::SUCCESS;
        }
        Cmd::Models { command: ModelsCmd::Status } => vec![Ok(Command::ModelsStatus)],
        Cmd::Models { command: ModelsCmd::Install { file } } => vec![Ok(Command::ModelsInstall { path: file })],
        Cmd::Models { command: ModelsCmd::InstallFiles { model, files, accept_terms } } => {
            vec![Ok(Command::ModelsInstallFiles { model: model.into(), paths: files, accept_terms })]
        }
        Cmd::Models { command: ModelsCmd::Terms { model } } => vec![Ok(Command::ModelsTerms { model: model.into() })],
        Cmd::Models { command: ModelsCmd::Folder { folder: None, default: false } } => vec![Ok(Command::ModelsFolder)],
        Cmd::Models { command: ModelsCmd::Folder { default: true, .. } } => vec![Ok(Command::ModelsResetFolder)],
        Cmd::Models { command: ModelsCmd::Folder { folder: Some(folder), .. } } => match std::path::absolute(&folder) {
            // A folder given from here is taken from the current folder.
            Ok(path) => vec![Ok(Command::ModelsSetFolder { path })],
            Err(e) => {
                eprintln!("repixel-cli: {}: {e}", folder.display());
                return ExitCode::from(2);
            }
        },
        Cmd::Models { command: ModelsCmd::Download { model, accept_terms: false, accept_unread_card } } => {
            // The terms first, then the refusal that says how to accept them.
            vec![Ok(Command::ModelsTerms { model: model.into() }), Ok(Command::ModelsDownload { model: model.into(), accept_terms: false, accept_unread_card })]
        }
        Cmd::Models { command: ModelsCmd::Download { model, accept_terms: true, accept_unread_card } } => {
            vec![Ok(Command::ModelsDownload { model: model.into(), accept_terms: true, accept_unread_card })]
        }
        Cmd::Inspect { files } => vec![Ok(Command::FileOpen { paths: files })],
        Cmd::Upscale {
            files,
            scale,
            width,
            height,
            out,
            format,
            quality,
            suffix,
            keep_file_date,
            keep_photo_info,
            keep_location,
            model,
            creativity,
            photo_version,
            fine_detail_version,
            detail,
            faces,
            face_strength,
            sharpen,
            denoise,
            repair_compression,
            dust,
            colorize,
            color_strength,
            crop,
            crop_ratio,
            rotate,
            flip,
            straighten,
        } => {
            let request = match (scale, width, height) {
                (_, Some(width), _) => ScaleRequest::Width { width },
                (_, _, Some(height)) => ScaleRequest::Height { height },
                (Some(factor), ..) => ScaleRequest::Factor { factor },
                _ => ScaleRequest::default(),
            };
            let format = match format {
                Format::Png => ExportFormat::Png,
                Format::Jpeg => match JpegQuality::new(quality) {
                    Ok(quality) => ExportFormat::Jpeg { quality },
                    Err(e) => {
                        eprintln!("repixel-cli: {e}");
                        return ExitCode::from(2);
                    }
                },
            };
            let mut setup = vec![
                Command::EnhanceSetScale { request },
                Command::ModelsSetPhotoVersion { version: photo_version.into() },
                Command::EnhanceSetModel { model: model.into() },
                Command::EnhanceSetDetail { detail },
                Command::EnhanceSetFaces { faces: FaceRestore { restore: faces, strength: face_strength } },
                Command::EnhanceSetSharpen { amount: sharpen },
                Command::EnhanceSetDenoise { amount: denoise },
                Command::EnhanceSetCompression { amount: repair_compression },
                Command::EnhanceSetDust { dust: dust.into() },
                Command::EnhanceSetColorize { colorize: colorize.into() },
                Command::EnhanceSetColorStrength { amount: color_strength },
            ];
            setup.extend(creativity.map(|level| Command::EnhanceSetCreativity { level }));
            setup.extend(fine_detail_version.map(|v| Command::ModelsSetFineDetailVersion { version: v.into() }));
            let crop = match (crop, crop_ratio) {
                (_, Some(ratio)) => Some(Crop::Ratio(ratio)),
                (Some(region), None) => Some(Crop::Region(region)),
                (None, None) => None,
            };
            // The mirror first, then the turn.
            let mirror = match flip {
                Some(FlipArg::Horizontal) => Orientation::FLIP_HORIZONTAL,
                Some(FlipArg::Vertical) => Orientation::FLIP_VERTICAL,
                None => Orientation::default(),
            };
            let turn = rotate.and_then(|t| Orientation::new(t, false).ok()).unwrap_or_default();
            let crop = Prepare { orientation: mirror.then(turn), straighten: straighten.unwrap_or_default(), crop };
            let photo_info = match (keep_photo_info, keep_location) {
                (false, _) => PhotoInfo::None,
                (true, false) => PhotoInfo::WithoutLocation,
                (true, true) => PhotoInfo::WithLocation,
            };
            return upscale(&mut engine, files, setup, crop, ExportSpec { format, suffix, keep_file_date, photo_info }, out, cli.json);
        }
        Cmd::Run { commands } => commands.iter().map(|c| Command::from_json(c)).collect(),
    };
    run_all(&mut engine, commands, cli.json)
}

/// How `upscale` turns each image and which part of it is enlarged.
struct Prepare {
    orientation: Orientation,
    straighten: Straighten,
    crop: Option<Crop>,
}

/// What `upscale --crop` or `--crop-ratio` asked to enlarge of each image.
#[derive(Clone, Copy)]
enum Crop {
    Region(Region),
    Ratio(CropRatio),
}

/// Opens `files`, then turns each as `prepare` says, enlarges it (only its crop, when given) and exports it, in
/// turn, stopping at the first failure.
fn upscale(engine: &mut Engine, files: Vec<PathBuf>, setup: Vec<Command>, prepare: Prepare, spec: ExportSpec, out: Option<PathBuf>, json: bool) -> ExitCode {
    // The settings first, with nothing selected: every image opened after starts with them.
    let mut commands: Vec<Result<Command, repixel_engine::EngineError>> = setup.into_iter().map(Ok).collect();
    commands.push(Ok(Command::FileOpen { paths: files }));
    let status = run_all(engine, std::mem::take(&mut commands), json);
    if status != ExitCode::SUCCESS {
        return status;
    }
    let ids: Vec<_> = engine.state().images.iter().map(|i| i.id).collect();
    for id in ids {
        let mut commands = Vec::new();
        if !prepare.orientation.is_identity() {
            commands.push(Ok(Command::ImageOrient { id: Some(id), by: prepare.orientation }));
        }
        if !prepare.straighten.is_level() {
            commands.push(Ok(Command::ImageStraighten { id: Some(id), degrees: prepare.straighten }));
        }
        match prepare.crop {
            Some(Crop::Region(region)) => commands.push(Ok(Command::ImageSetCrop { id: Some(id), region: Some(region) })),
            Some(Crop::Ratio(ratio)) => commands.push(Ok(Command::ImageFitCrop { id: Some(id), ratio })),
            None => {}
        }
        let status = run_all(engine, commands, json);
        if status != ExitCode::SUCCESS {
            return status;
        }
        // Before a slow model's run, what it will take, once the image is turned and cropped.
        let slow = |s: &EnhanceSettings| s.model == UpscaleModel::FineDetail || s.dust != DustRemoval::Off || s.colorize != Colorize::Off;
        if engine.state().images.iter().any(|i| i.id == id && slow(&i.settings))
            && engine.execute(Command::ImageSelect { id }).is_ok()
            && let Ok(estimate) = engine.execute(Command::EnhanceEstimate)
        {
            print(&estimate, json);
        }
        let run = vec![Ok(Command::EnhanceRun { id: Some(id), save: None }), Ok(Command::ExportRun { id: Some(id), spec: spec.clone(), folder: out.clone() })];
        let status = run_all(engine, run, json);
        if status != ExitCode::SUCCESS {
            return status;
        }
    }
    ExitCode::SUCCESS
}

/// Prints `outcome` as text, or as one line of JSON with `--json`.
fn print(outcome: &Outcome, json: bool) {
    if json {
        println!("{}", serde_json::to_string(outcome).unwrap_or_else(|e| format!(r#"{{"result":"error","message":"{e}"}}"#)));
    } else {
        println!("{}", text(outcome));
    }
}

/// The services this build has: the shared codecs and the shared AI client, as the desktop app has them.
fn services(ai_store: Option<&std::path::Path>) -> Result<Services, String> {
    let inference = match ai_store {
        Some(path) => Inference::with_store(path),
        None => Inference::standard(),
    }
    .map_err(|e| e.to_string())?;
    // As the desktop app does: routes an earlier version registered under another model's id get their own.
    if let Err(e) = inference.carry_over_model_ids() {
        eprintln!("repixel-cli: {e}");
    }
    Ok(Services::standard(Some(inference)))
}

/// Runs each command in order and stops at the first that fails. A job a command starts is waited for, with its
/// progress on standard error, and reported when it ends.
fn run_all(engine: &mut Engine, commands: Vec<Result<Command, repixel_engine::EngineError>>, json: bool) -> ExitCode {
    for command in commands {
        let before = engine.state().jobs.len();
        let result = command.and_then(|c| engine.execute(c));
        // Every job the command caused (an enhancement, a batch, the saves they queue as they finish) is waited for
        // and reported, so the process never ends with work still running.
        let result = match result {
            Ok(outcome @ (Outcome::Started { .. } | Outcome::Jobs { .. })) if engine.state().jobs.len() > before => {
                let jobs = finish_jobs(engine, before, json);
                if jobs.iter().any(|j| j.state != JobState::Finished) {
                    let ended = Outcome::Jobs { jobs };
                    if json {
                        println!("{}", serde_json::to_string(&ended).unwrap_or_default());
                    }
                    eprintln!("repixel-cli: {}", text(&ended));
                    return ExitCode::FAILURE;
                }
                let _ = outcome;
                Ok(Outcome::Jobs { jobs })
            }
            other => other,
        };
        match result {
            Ok(outcome) => print(&outcome, json),
            Err(e) => {
                if json {
                    println!("{}", serde_json::json!({ "result": "error", "message": e.to_string() }));
                }
                eprintln!("repixel-cli: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    ExitCode::SUCCESS
}

/// Waits until every job from index `from` on has ended (jobs queued meanwhile included) and returns them.
fn finish_jobs(engine: &mut Engine, from: usize, json: bool) -> Vec<JobEntry> {
    loop {
        engine.poll();
        let next = engine.state().jobs.iter().skip(from).find(|j| !j.state.is_final()).map(|j| j.id);
        match next {
            Some(id) => {
                let _ = follow(engine, id, json);
            }
            None => return engine.state().jobs.iter().skip(from).cloned().collect(),
        }
    }
}

/// Waits for `job` to end, showing its progress on standard error (not with `--json`).
fn follow(engine: &mut Engine, job: JobId, json: bool) -> Option<JobEntry> {
    let mut shown = None;
    loop {
        engine.poll();
        let entry = engine.state().job(job)?.clone();
        if entry.state.is_final() {
            if shown.is_some() && !json {
                eprintln!();
            }
            return Some(entry);
        }
        if let JobState::Running { done, total } = entry.state
            && total > 0
            && shown != Some(done)
            && !json
        {
            match entry.kind {
                // Downloads count KiB.
                JobKind::Download => eprint!("\r{} {}: {} of {}", entry.id, entry.name, size(u64::from(done) * 1024), size(u64::from(total) * 1024)),
                _ => eprint!("\r{} {}: step {done} of {total}", entry.id, entry.name),
            }
            let _ = std::io::stderr().flush();
            shown = Some(done);
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn print_commands(json: bool) {
    if json {
        println!("{}", serde_json::to_string_pretty(COMMANDS).unwrap_or_default());
        return;
    }
    for c in COMMANDS {
        let kind = match c.kind {
            repixel_engine::CommandKind::Query => "query",
            repixel_engine::CommandKind::Change => "change",
        };
        println!("{:<22} {:<7} {}", c.id, kind, c.summary);
        if let Some(args) = c.args {
            println!("{:<30} args: {args}", "");
        }
    }
}

/// One line about an image: id, name, size, format, depth, colour model, alpha, file size.
fn describe(i: &repixel_engine::ImageSummary) -> String {
    let mut parts = vec![format!("{} {} {}x{} {}", i.id, i.name, i.width, i.height, i.format)];
    if let Some(bits) = i.bits_per_sample {
        parts.push(format!("{bits}-bit"));
    }
    if let Some(model) = &i.color_model {
        parts.push(model.clone());
    }
    if i.has_alpha == Some(true) {
        parts.push("alpha".to_owned());
    }
    parts.push(format!("{} bytes", i.file_bytes));
    if let Some(crop) = i.crop {
        parts.push(format!("cropped to {crop}"));
    }
    parts.join(" ")
}

/// Seconds as a person reads them: "40 s", "about 6 min", "1 h 10 min".
fn duration(seconds: f32) -> String {
    let s = seconds.max(0.0).round() as u64;
    match s {
        0..90 => format!("{s} s"),
        90..5400 => format!("{} min", (s + 30) / 60),
        _ => format!("{} h {} min", s / 3600, (s % 3600 + 30) / 60),
    }
}

fn text(outcome: &repixel_engine::Outcome) -> String {
    use repixel_engine::Outcome;
    match outcome {
        Outcome::Done => "ok".to_owned(),
        Outcome::Opened { images, skipped } => {
            images.iter().map(describe).chain(skipped.iter().map(|s| format!("skipped {}: {}", s.name, s.reason))).collect::<Vec<_>>().join("\n")
        }
        Outcome::Image { image } => describe(image),
        Outcome::Images { images, selected, .. } => {
            if images.is_empty() {
                return "no images".to_owned();
            }
            images
                .iter()
                .map(|i| format!("{} {} {} {}x{} {}", if Some(i.id) == *selected { "*" } else { " " }, i.id, i.name, i.width, i.height, i.format))
                .collect::<Vec<_>>()
                .join("\n")
        }
        Outcome::OutputSize { source, target } => format!("{source} -> {target}"),
        Outcome::Estimate { model, scale, passes, tiles, seconds_per_tile, measured, setup_seconds, seconds, dust, colorize } => {
            let plural = |n: u32, one: &str| if n == 1 { format!("1 {one}") } else { format!("{n} {one}s") };
            let dust = dust.map(|d| {
                let time = d.seconds_per_tile.map(|t| format!("; about {} (measured on this computer)", duration(t * d.tiles as f32)));
                format!("removing dust and scratches: {}{}", plural(d.tiles, "tile"), time.unwrap_or_default())
            });
            let colorize = colorize.map(|c| {
                let time = c.seconds.map(|t| format!(": about {} (measured on this computer)", duration(t)));
                format!("colorizing{}", time.unwrap_or_default())
            });
            let mut lines: Vec<String> = dust.into_iter().chain(colorize).collect();
            if *tiles == 0 && !lines.is_empty() {
                return lines.join("\n");
            }
            let mut line = format!("{}: {} at {scale}x in {}", model.label().to_lowercase(), plural(*tiles, "tile"), plural(*passes, "pass"));
            if let (Some(total), Some(tile)) = (seconds, seconds_per_tile) {
                let how = match (*measured, cfg!(target_os = "macos")) {
                    (true, _) => "measured on this computer",
                    (false, true) => "typical on an Apple M4; measured after the first run",
                    (false, false) => "typical on an RTX 3070; measured after the first run",
                };
                line.push_str(&format!("; about {} ({} a tile, {how}", duration(*total), duration(*tile)));
                if *setup_seconds > 0.0 {
                    line.push_str(&format!(", and about {} to prepare the model first", duration(*setup_seconds)));
                }
                line.push(')');
            }
            lines.push(line);
            lines.join("\n")
        }
        Outcome::ModelsStatus { models, faces, denoise, compression, dust } => {
            let mut lines: Vec<String> = models.iter().map(|(model, a)| format!("{}: {}", model.label().to_lowercase(), availability(a))).collect();
            lines.push(format!("faces: {}", availability(faces)));
            lines.push(format!("compression repair: {}", availability(compression)));
            lines.push(format!("dust and scratches, colorize: {}", availability(dust)));
            lines.push(format!("denoise strength: {}", if *denoise { "available" } else { "needs the General model's denoise weights" }));
            lines.join("\n")
        }
        Outcome::Started { job } => describe_job(job),
        Outcome::Jobs { jobs } if jobs.is_empty() => "no jobs".to_owned(),
        Outcome::Jobs { jobs } => jobs.iter().map(describe_job).collect::<Vec<_>>().join("\n"),
        Outcome::Installed { model, bound: true, .. } => format!("installed {model}; upscaling uses it"),
        Outcome::Installed { model, bound: false, .. } => format!("installed {model}; upscaling keeps the model already chosen"),
        Outcome::FacesInstalled { model, bound: true } => format!("installed {model}; face restoration uses it"),
        Outcome::FacesInstalled { model, bound: false } => format!("installed {model}; face restoration keeps the model already chosen"),
        Outcome::ModelsFolder { folder, default, chosen, missing, elsewhere } => {
            let mut lines = vec![match (chosen, missing) {
                (true, false) => format!("models go into {} (chosen; the other Craft apps use it too)", folder.display()),
                (true, true) => {
                    format!("models go into {}, which is not there now: downloads and installs wait until its drive is connected", folder.display())
                }
                (false, _) => format!("models go into {} (the default)", folder.display()),
            }];
            if *chosen {
                lines.push(format!("the default is {}", default.display()));
            }
            if !elsewhere.is_empty() {
                lines.push("used from another folder, where they stay:".to_owned());
                lines.extend(elsewhere.iter().map(|m| format!("  {} ({}): {}", m.model.to_lowercase(), size(m.bytes), m.folder.display())));
            }
            lines.join("\n")
        }
        Outcome::Terms { files, bytes, needs, facts } => {
            let mut lines = describe_facts(facts);
            lines.push(format!("downloads {} from its publishers:", size(*bytes)));
            for f in files {
                let accept = if f.accept_required { " (must be accepted)" } else { "" };
                lines.push(format!("  {} ({}, {}): {}{accept}", f.file, size(f.bytes), f.host, f.licence));
                if let Some(note) = &f.note {
                    lines.push(format!("    {note}"));
                }
                if let Some(url) = &f.url {
                    lines.push(format!("    {url}"));
                }
            }
            if let Some(needs) = needs {
                lines.extend(describe_needs(needs));
            }
            lines.join("\n")
        }
    }
}

/// What a model is, in lines: its name and maker, then its size, precision, method, scales and training data where
/// they are known.
fn describe_facts(facts: &repixel_engine::ModelFacts) -> Vec<String> {
    let mut lines = vec![format!("{}, by {}", facts.name, facts.maker)];
    let mut size = facts.parameters.map(|n| format!("{} parameters ({})", about_count(n), short_count(n))).unwrap_or_default();
    if let Some(decoder) = &facts.decoder {
        let with = format!("{} by {} ({})", decoder.name, decoder.maker, short_count(decoder.parameters));
        size = if size.is_empty() { with } else { format!("{size}, with {with}") };
    }
    if !size.is_empty() {
        lines.push(format!("  {size}"));
    }
    match (&facts.precision, &facts.published_precision) {
        (Some(kept), Some(published)) => lines.push(format!("  {kept} weights, converted from {published} when installed")),
        (Some(kept), None) => lines.push(format!("  {kept} weights")),
        (None, _) => {}
    }
    if let Some(method) = &facts.method {
        lines.push(format!("  {method}"));
    }
    if !facts.scales.is_empty() {
        let scales: Vec<String> = facts.scales.iter().map(|s| format!("{s}\u{d7}")).collect();
        lines.push(format!("  scales: {}", scales.join(", ")));
    }
    if let Some(training) = &facts.training {
        lines.push(format!("  training data: {training}"));
    }
    lines
}

/// A parameter count in words, rounded: "about 4 billion", "about 84 million", "about 1.2 million", "about 621 thousand".
fn about_count(n: u64) -> String {
    match n {
        1_000_000_000.. => format!("about {:.0} billion", n as f64 / 1e9),
        10_000_000.. => format!("about {:.0} million", n as f64 / 1e6),
        1_000_000.. => format!("about {:.1} million", n as f64 / 1e6),
        _ => format!("about {:.0} thousand", n as f64 / 1e3),
    }
}

/// A parameter count to two or three figures: "3.96 B", "84 M", "1.2 M", "621 K".
fn short_count(n: u64) -> String {
    match n {
        1_000_000_000.. => format!("{:.2} B", n as f64 / 1e9),
        10_000_000.. => format!("{:.0} M", n as f64 / 1e6),
        1_000_000.. => format!("{:.1} M", n as f64 / 1e6),
        _ => format!("{:.0} K", n as f64 / 1e3),
    }
}

/// A size in decimal units: "8.1 GB", "349 MB", "233 KB".
fn size(bytes: u64) -> String {
    match bytes {
        1_000_000_000.. => format!("{:.1} GB", bytes as f64 / 1e9),
        1_000_000.. => format!("{:.0} MB", bytes as f64 / 1e6),
        _ => format!("{:.0} KB", bytes as f64 / 1e3),
    }
}

/// "ready (Real-ESRGAN General v3 (4×), runs on Metal GPU)" or "unavailable: why".
fn availability(a: &repixel_engine::Availability) -> String {
    match a {
        repixel_engine::Availability::Ready { connection, model, devices } => {
            let place = if connection == model || connection.starts_with(model.as_str()) { String::new() } else { format!(" on {connection}") };
            let devices = devices.as_ref().map(|d| format!(", runs on {d}")).unwrap_or_default();
            format!("ready ({model}{place}{devices})")
        }
        repixel_engine::Availability::Unavailable { reason } => format!("unavailable: {reason}"),
    }
}

/// One line about a job: id, kind, image, state, and what an export wrote.
/// What installing a large model needs, what this computer has, and how long the model typically takes.
fn describe_needs(needs: &repixel_engine::Needs) -> Vec<String> {
    let gb = |bytes: u64| format!("{:.1} GB", bytes as f64 / 1e9);
    let free = match (&needs.folder, needs.disk_free) {
        (Some(folder), Some(f)) => format!(" on the disk that holds {} ({} free)", folder.display(), gb(f)),
        (Some(folder), None) => format!(" on the disk that holds {}", folder.display()),
        (None, Some(f)) => format!(" ({} free)", gb(f)),
        (None, None) => String::new(),
    };
    let here = needs.reported_memory_gib().map_or_else(String::new, |m| format!(" (this computer reports {m:.2} GiB)"));
    let mut lines = match needs.card_memory {
        // A PC: the card's own memory and the PC's. Memory as it is sold, whole gigabytes to the nearest.
        Some(card_memory) => {
            let whole = |bytes: u64| bytes.saturating_add(512 << 20) >> 30;
            let card = match (&needs.card, needs.card_memory_here) {
                (Some(name), Some(m)) => format!(" ({name} has {} GB)", whole(m)),
                (Some(name), None) => format!(" (how much {name} has could not be read)"),
                (None, _) => " (no graphics card answered)".to_owned(),
            };
            let mut lines = vec![format!(
                "needs about {} free while installing{free}, a graphics card with {} GB of its own memory{card}, and {} GiB of reported memory{here}",
                gb(needs.disk),
                card_memory >> 30,
                needs.memory >> 30
            )];
            match (needs.unread_card, &needs.card) {
                (Some(UnreadCard::Accepted), Some(name)) => {
                    lines.push(format!("you accepted running large models on {name} at your own risk, as its memory cannot be read"));
                }
                _ if needs.refusal.is_none() => lines.push("this PC meets these requirements".to_owned()),
                _ => {}
            }
            lines
        }
        None => {
            vec![format!("needs about {} free while installing{free}, and {} GiB of reported memory{here}", gb(needs.disk), needs.memory >> 30)]
        }
    };
    if let Some(tile) = needs.seconds_per_tile {
        let on = if cfg!(target_os = "macos") { "an Apple M4" } else { "an RTX 3070" };
        let mut line = format!("typically about {} a tile on {on}", duration(tile));
        if let Some(setup) = needs.setup_seconds {
            line.push_str(&format!(", and about {} to prepare the model on its first run after each start", duration(setup)));
        }
        lines.push(line);
    }
    if let Some(refusal) = &needs.refusal {
        lines.push(format!("cannot be installed here: {refusal}"));
    }
    if needs.unread_card == Some(UnreadCard::MayAccept) {
        lines.push(format!(
            "if the card has at least {} GB of its own memory, install and run it at your own risk by adding --accept-unread-card to models download",
            needs.card_memory.unwrap_or_default() >> 30
        ));
    }
    lines
}

fn describe_job(job: &JobEntry) -> String {
    let kind = match job.kind {
        JobKind::Enhance => "enhance",
        JobKind::Export => "export",
        JobKind::Download => "download",
    };
    let state = match &job.state {
        JobState::Queued => "queued".to_owned(),
        JobState::Running { done, total } => match job.seconds_left {
            Some(left) => format!("running, step {done} of {total}, about {} left", duration(left)),
            None => format!("running, step {done} of {total}"),
        },
        JobState::Finished => match (&job.output, job.output_bytes, job.kind) {
            (Some(name), Some(bytes), _) => format!("wrote {name} ({bytes} bytes)"),
            (Some(model), None, JobKind::Download) => format!("installed {model}"),
            _ => "finished".to_owned(),
        },
        JobState::Failed { message } => format!("failed: {message}"),
        JobState::Cancelled => "cancelled".to_owned(),
    };
    let mut line = format!("{} {kind} {}: {state}", job.id, job.name);
    for warning in &job.warnings {
        line.push_str(&format!("\n  note: {warning}"));
    }
    if let Some(problem) = &job.problem {
        line.push_str(&format!("\n  {}", problem.reason.advice()));
        line.push_str("\n  To install it by hand, download these in a browser, then run repixel-cli models install-files:");
        for file in &problem.files {
            line.push_str(&format!("\n    {} ({})", file.address, size(file.bytes)));
        }
    }
    line
}
