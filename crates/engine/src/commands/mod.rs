//! The command set: one typed [`Command`] per operation, and the registry [`COMMANDS`] that describes each for
//! menus, `repixel-cli commands` and automation.
//!
//! Only implemented commands are registered. The batch, preset and preview commands of the roadmap are added with
//! the code that runs them, never before.

use repixel_core::{
    Colorize, ComparisonMode, CropRatio, Dimensions, DustRemoval, ExportSpec, FaceRestore, FineDetailVersion, ImageId, JobId, Orientation, PhotoVersion,
    Region, ScaleRequest, SourceDetail, Straighten, UpscaleModel,
};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

use crate::state::{ImageSummary, JobEntry};

/// One operation on the engine. Its JSON form is `{"command": "<id>", "args": {…}}`; commands without
/// arguments omit `args`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "command", content = "args")]
pub enum Command {
    /// Opens image files and adds them to the queue.
    #[serde(rename = "file.open")]
    FileOpen { paths: Vec<PathBuf> },
    /// Opens every supported image directly inside a folder (not its subfolders); other files are skipped and
    /// reported.
    #[serde(rename = "file.open_folder")]
    FileOpenFolder { path: PathBuf },
    /// Lists the queue.
    #[serde(rename = "image.list")]
    ImageList,
    /// Reports one image's details.
    #[serde(rename = "image.inspect")]
    ImageInspect { id: ImageId },
    /// Selects an image.
    #[serde(rename = "image.select")]
    ImageSelect { id: ImageId },
    /// Selects several images; `lead` (one of them, the first when left out) is the one shown and edited.
    #[serde(rename = "image.select_many")]
    ImageSelectMany {
        ids: Vec<ImageId>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        lead: Option<ImageId>,
    },
    /// Removes an image from the queue (the file is untouched).
    #[serde(rename = "image.remove")]
    ImageRemove { id: ImageId },
    /// Crops an image (the selected one when `id` is left out) so that only `region` is enhanced, in the upright
    /// picture's pixels; no `region` enhances the whole image again. Each image keeps its own crop.
    #[serde(rename = "image.set_crop")]
    ImageSetCrop {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<ImageId>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        region: Option<Region>,
    },
    /// Crops an image (the selected one when `id` is left out) to the largest part with `ratio`'s proportions,
    /// centred on its crop (or on the picture when it has none) as far as the picture's edges allow.
    #[serde(rename = "image.fit_crop")]
    ImageFitCrop {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<ImageId>,
        ratio: CropRatio,
    },
    /// Turns and mirrors an image (the selected one when `id` is left out) further by `by`: an optional left-right
    /// mirror, then quarter turns clockwise. Its crop moves with the picture. Each image keeps its own orientation.
    #[serde(rename = "image.orient")]
    ImageOrient {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<ImageId>,
        by: Orientation,
    },
    /// Levels an image (the selected one when `id` is left out) by a fine turn of `degrees`, clockwise when
    /// positive, from −45 to 45 to a hundredth; 0 levels it as it is. The picture keeps its size: it is enlarged just
    /// enough to fill its frame, so its crop stays where it is.
    #[serde(rename = "image.straighten")]
    ImageStraighten {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<ImageId>,
        degrees: Straighten,
    },
    /// Sets the output size asked for. Every `enhance.set_*` command changes the selected image's settings and the
    /// ones the next image opened starts with (only those when nothing is selected); other images keep their own.
    #[serde(rename = "enhance.set_scale")]
    EnhanceSetScale { request: ScaleRequest },
    /// Sets what is treated as each picture's real detail: measured (auto), the picture as it is (full), or a
    /// shrink by 2 to 4 for a picture that was enlarged before. The fine-detail model, which draws detail of its own,
    /// takes an `auto` picture as it is.
    #[serde(rename = "enhance.set_detail")]
    EnhanceSetDetail { detail: SourceDetail },
    /// Chooses the model enhancements use.
    #[serde(rename = "enhance.set_model")]
    EnhanceSetModel { model: UpscaleModel },
    /// Turns face restoration on or off and sets its strength (0 to 100 percent). Restoring faces needs the face model
    /// (`models.download`).
    #[serde(rename = "enhance.set_faces")]
    EnhanceSetFaces { faces: FaceRestore },
    /// Sets how much the enlarged picture is sharpened, 0 to 100 percent (0: not at all).
    #[serde(rename = "enhance.set_sharpen")]
    EnhanceSetSharpen { amount: u8 },
    /// Sets how strongly the General model removes noise, 0 to 100 percent (100: as published; lower keeps grain).
    #[serde(rename = "enhance.set_denoise")]
    EnhanceSetDenoise { amount: u8 },
    /// Sets how strongly JPEG artefacts are repaired before enlarging, 0 to 100 percent (0: off; needs the repair model).
    #[serde(rename = "enhance.set_compression")]
    EnhanceSetCompression { amount: u8 },
    /// Sets whether dust and scratches are removed, and whether anything else is done (needs the dust model).
    #[serde(rename = "enhance.set_dust")]
    EnhanceSetDust { dust: DustRemoval },
    /// Sets whether a black and white picture is colorized, and whether anything else is done (needs the dust model).
    #[serde(rename = "enhance.set_colorize")]
    EnhanceSetColorize { colorize: Colorize },
    /// Sets how strong the colours of a colorized picture are, 0 to 100 percent of what the model draws.
    #[serde(rename = "enhance.set_color_strength")]
    EnhanceSetColorStrength { amount: u8 },
    /// Sets how much new detail the fine-detail model draws, 0 to 8 (other models ignore it).
    #[serde(rename = "enhance.set_creativity")]
    EnhanceSetCreativity { level: u8 },
    /// Reports what enlarging the selected image would take: tiles, and time where it is known.
    #[serde(rename = "enhance.estimate")]
    EnhanceEstimate,
    /// Gives every open image the selected image's settings (each image otherwise keeps its own).
    #[serde(rename = "enhance.apply_to_all")]
    EnhanceApplyToAll,
    /// Reports the output size the current request gives the selected image.
    #[serde(rename = "enhance.output_size")]
    EnhanceOutputSize,
    /// Starts enlarging an image (the selected one when `id` is left out) at the current output size, in the
    /// background, and with `save` writes the result as `export.run` would once it is made. Returns the job; follow
    /// it with `job.list` (or the events).
    #[serde(rename = "enhance.run")]
    EnhanceRun {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<ImageId>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        save: Option<SaveTo>,
    },
    /// Starts enlarging every image in the queue that has no result yet (all of them with `again`) and is not being
    /// enlarged already, in queue order, each saved as `save` says when given.
    /// Enlarges every selected image with its own settings (again when it has a result), in the background, each saved
    /// when `save` is given. Images being enlarged already are left to finish.
    #[serde(rename = "enhance.run_selection")]
    EnhanceRunSelection {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        save: Option<SaveTo>,
    },
    #[serde(rename = "enhance.run_all")]
    EnhanceRunAll {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        save: Option<SaveTo>,
        #[serde(default)]
        again: bool,
    },
    /// Asks a job to stop.
    #[serde(rename = "job.cancel")]
    JobCancel { id: JobId },
    /// Asks every unfinished job to stop.
    #[serde(rename = "job.cancel_all")]
    JobCancelAll,
    /// Lists the session's jobs.
    #[serde(rename = "job.list")]
    JobList,
    /// Writes an image's enhanced result (the selected image's when `id` is left out) to a new file beside the
    /// source, or into `folder`. Never replaces a file: the name gets a number instead. Runs in the background.
    #[serde(rename = "export.run")]
    ExportRun {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<ImageId>,
        #[serde(default)]
        spec: ExportSpec,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        folder: Option<PathBuf>,
    },
    /// Writes the result of every selected image that has one, as `export.run` does for one image.
    #[serde(rename = "export.run_selection")]
    ExportRunSelection {
        #[serde(default)]
        spec: ExportSpec,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        folder: Option<PathBuf>,
    },
    /// Reports whether AI upscaling can run, as the shared Craft AI client resolves it.
    #[serde(rename = "models.status")]
    ModelsStatus,
    /// Makes a weights file the upscale model, through the shared AI client: the publisher's `.pth` checkpoint
    /// (converted, never executed) or a converted `.safetensors`.
    #[serde(rename = "models.install")]
    ModelsInstall { path: PathBuf },
    /// Downloads a model from its publisher and installs it, in the background. The face model's terms must be
    /// accepted (`accept_terms`); `models.terms` shows every model's. On a Windows or Linux PC whose dedicated graphics memory
    /// cannot be read, the fine-detail model is refused unless the person says the card has enough and accepts the
    /// risk (`accept_unread_card`, only where `models.terms` reports `unread_card: "may_accept"`); it is remembered
    /// for that card.
    #[serde(rename = "models.download")]
    ModelsDownload {
        model: DownloadModel,
        #[serde(default)]
        accept_terms: bool,
        #[serde(default)]
        accept_unread_card: bool,
    },
    /// Installs a model from files the person downloaded themselves, in the background and on the same terms as its
    /// download. A failed download's `problem` lists the files it needs and their addresses; they are recognised by
    /// content, whatever they are called, and copied.
    #[serde(rename = "models.install_files")]
    ModelsInstallFiles {
        model: DownloadModel,
        paths: Vec<PathBuf>,
        #[serde(default)]
        accept_terms: bool,
    },
    /// Frees space occupied by interrupted manual imports in the model's folder.
    #[serde(rename = "models.recover_imports")]
    ModelsRecoverImports { model: DownloadModel },
    /// Reports what downloading a model fetches and on what terms.
    #[serde(rename = "models.terms")]
    ModelsTerms { model: DownloadModel },
    /// Chooses which model "Photo" runs: the detailed one (recommended) or the faster one, for every image.
    #[serde(rename = "models.set_photo_version")]
    ModelsSetPhotoVersion { version: PhotoVersion },
    /// Chooses which model "Fine detail" runs: the full one, or the light one for computers with less memory, for every
    /// image. Installing one of them chooses it.
    #[serde(rename = "models.set_fine_detail_version")]
    ModelsSetFineDetailVersion { version: FineDetailVersion },
    /// Reports the folder models download and install into, the default one, and the models used from another folder.
    #[serde(rename = "models.folder")]
    ModelsFolder,
    /// Makes `path` (a full path; made when it is not there) the folder models download and install into. The choice
    /// is kept in the shared AI store, so the other Craft apps use the same folder. Models already installed stay where
    /// they are and keep working from there.
    #[serde(rename = "models.set_folder")]
    ModelsSetFolder { path: PathBuf },
    /// Goes back to the default models folder. Models in the folder chosen before stay there and keep working.
    #[serde(rename = "models.reset_folder")]
    ModelsResetFolder,
    /// Sets the viewport's comparison mode.
    #[serde(rename = "view.set_comparison")]
    ViewSetComparison { mode: ComparisonMode },
}

/// A model RePixel can download from its publisher.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DownloadModel {
    /// The General upscale model (Real-ESRGAN General v3).
    General,
    /// The photo upscale model (4xBHI DAT2 real).
    Photo,
    /// The photo model's faster version (Real-ESRGAN x4plus).
    PhotoFast,
    /// The web-photo upscale model (4xNomosWebPhoto RealPLKSR).
    WebPhoto,
    /// The art upscale model (Real-ESRGAN Anime v3).
    Art,
    /// The text upscale model (2x Text2HD RealPLKSR).
    Text,
    /// The compression-repair model (1xDeJPG RealPLKSR).
    Compression,
    /// The model that removes dust and scratches, and colorizes (FLUX.2 [klein] 4B in 4 bits, Apache-2.0; about 2.6 GB).
    Dust,
    /// The face restorer (GFPGAN v1.4) with its face finder (YuNet).
    Faces,
    /// The fine-detail model (Kandinsky ImageSR 2.0, MIT; about 8.1 GB fetched, 4.2 GB kept).
    FineDetail,
    /// The fine-detail model's light version (Kandinsky ImageSR 2.0 Flash, MIT; about 4.2 GB fetched, 2.2 GB kept).
    FineDetailLight,
}

impl DownloadModel {
    /// The download for `model`.
    pub fn upscaler(model: UpscaleModel) -> Self {
        match model {
            UpscaleModel::General => DownloadModel::General,
            UpscaleModel::Photo => DownloadModel::Photo,
            UpscaleModel::PhotoFast => DownloadModel::PhotoFast,
            UpscaleModel::WebPhoto => DownloadModel::WebPhoto,
            UpscaleModel::Art => DownloadModel::Art,
            UpscaleModel::Text => DownloadModel::Text,
            UpscaleModel::FineDetail => DownloadModel::FineDetail,
            UpscaleModel::FineDetailLight => DownloadModel::FineDetailLight,
        }
    }

    /// The version of Fine detail it downloads, if it does.
    pub fn fine_detail_version(self) -> Option<FineDetailVersion> {
        FineDetailVersion::ALL.into_iter().find(|v| DownloadModel::upscaler(v.model()) == self)
    }

    /// The model's name, as its download job is named.
    pub fn label(self) -> &'static str {
        match self {
            DownloadModel::General => "Real-ESRGAN General v3",
            DownloadModel::Photo => "4xBHI DAT2 real",
            DownloadModel::PhotoFast => "Real-ESRGAN x4plus",
            DownloadModel::WebPhoto => "4xNomosWebPhoto RealPLKSR",
            DownloadModel::Art => "Real-ESRGAN Anime v3",
            DownloadModel::Text => "2x Text2HD RealPLKSR",
            DownloadModel::Compression => "1xDeJPG RealPLKSR",
            DownloadModel::Dust => "FLUX.2 [klein] 4B",
            DownloadModel::Faces => "GFPGAN v1.4",
            DownloadModel::FineDetail => "Kandinsky ImageSR 2.0",
            DownloadModel::FineDetailLight => "Kandinsky ImageSR 2.0 Flash",
        }
    }

    /// Published download size without probing this computer's hardware.
    pub fn download_bytes(self) -> Option<u64> {
        repixel_inference::download_terms(self.what()).ok().map(|download| download.bytes)
    }

    /// What the inference layer downloads for it.
    pub(crate) fn what(self) -> repixel_inference::Downloadable {
        match self {
            DownloadModel::General => repixel_inference::Downloadable::Upscaler(UpscaleModel::General),
            DownloadModel::Photo => repixel_inference::Downloadable::Upscaler(UpscaleModel::Photo),
            DownloadModel::PhotoFast => repixel_inference::Downloadable::Upscaler(UpscaleModel::PhotoFast),
            DownloadModel::WebPhoto => repixel_inference::Downloadable::Upscaler(UpscaleModel::WebPhoto),
            DownloadModel::Art => repixel_inference::Downloadable::Upscaler(UpscaleModel::Art),
            DownloadModel::Text => repixel_inference::Downloadable::Upscaler(UpscaleModel::Text),
            DownloadModel::Compression => repixel_inference::Downloadable::Repair,
            DownloadModel::Dust => repixel_inference::Downloadable::Dust,
            DownloadModel::Faces => repixel_inference::Downloadable::Faces,
            DownloadModel::FineDetail => repixel_inference::Downloadable::Upscaler(UpscaleModel::FineDetail),
            DownloadModel::FineDetailLight => repixel_inference::Downloadable::Upscaler(UpscaleModel::FineDetailLight),
        }
    }
}

/// How and where a result is written: the export settings and the folder (beside the source when left out).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct SaveTo {
    #[serde(default)]
    pub spec: ExportSpec,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub folder: Option<PathBuf>,
}

/// Whether a command reads or changes state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CommandKind {
    /// Reads state; never changes it.
    Query,
    /// Changes state and emits events.
    Change,
}

/// A registered command, as menus, help and automation describe it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct CommandInfo {
    /// The stable id (`image.select`).
    pub id: &'static str,
    /// One line on what it does (English; the interface translates through craft-i18n).
    pub summary: &'static str,
    /// Query or change.
    pub kind: CommandKind,
    /// The JSON shape of `args`, or `None` for a command without arguments.
    pub args: Option<&'static str>,
    /// Whether it works on the selected image.
    pub needs_selection: bool,
}

/// The commands whose arguments are all optional, so their JSON form may leave out `args`.
const OPTIONAL_ARGS: &[&str] = &["enhance.run", "enhance.run_all", "export.run", "image.set_crop"];

/// Every registered command.
pub const COMMANDS: &[CommandInfo] = &[
    CommandInfo {
        id: "file.open",
        summary: "Open image files and add them to the queue",
        kind: CommandKind::Change,
        args: Some(r#"{"paths": ["<file>", …]}"#),
        needs_selection: false,
    },
    CommandInfo {
        id: "file.open_folder",
        summary: "Open every supported image in a folder (not its subfolders); other files are skipped and reported",
        kind: CommandKind::Change,
        args: Some(r#"{"path": "<folder>"}"#),
        needs_selection: false,
    },
    CommandInfo { id: "image.list", summary: "List the images in the queue", kind: CommandKind::Query, args: None, needs_selection: false },
    CommandInfo {
        id: "image.inspect",
        summary: "Report one image's size, format, depth, colour model and file size",
        kind: CommandKind::Query,
        args: Some(r#"{"id": <image id>}"#),
        needs_selection: false,
    },
    CommandInfo { id: "image.select", summary: "Select an image", kind: CommandKind::Change, args: Some(r#"{"id": <image id>}"#), needs_selection: false },
    CommandInfo {
        id: "image.select_many",
        summary: "Select several images; lead is the one shown and edited (the first when left out)",
        kind: CommandKind::Change,
        args: Some(r#"{"ids": [<image id>, ...], "lead": <image id>}"#),
        needs_selection: false,
    },
    CommandInfo {
        id: "image.remove",
        summary: "Remove an image from the queue; the file is not touched",
        kind: CommandKind::Change,
        args: Some(r#"{"id": <image id>}"#),
        needs_selection: false,
    },
    CommandInfo {
        id: "image.set_crop",
        summary: "Enhance only part of an image (the selected one when id is left out), in its upright pixels; no region enhances it whole",
        kind: CommandKind::Change,
        args: Some(r#"{"id": <image id>, "region": {"x": 0, "y": 0, "width": 640, "height": 480}}"#),
        needs_selection: false,
    },
    CommandInfo {
        id: "image.fit_crop",
        summary: "Crop an image (the selected one when id is left out) to the largest part of a ratio, centred on its crop",
        kind: CommandKind::Change,
        args: Some(r#"{"id": <image id>, "ratio": {"width": 16, "height": 9}}"#),
        needs_selection: false,
    },
    CommandInfo {
        id: "image.orient",
        summary: "Turn or mirror an image (the selected one when id is left out): a mirror, then quarter turns clockwise; its crop follows",
        kind: CommandKind::Change,
        args: Some(r#"{"id": <image id>, "by": {"turns": 1} | {"mirrored": true} | {"turns": 2, "mirrored": true}}"#),
        needs_selection: false,
    },
    CommandInfo {
        id: "image.straighten",
        summary: "Level an image (the selected one when id is left out) by a fine turn, -45 to 45 degrees clockwise; it keeps its size",
        kind: CommandKind::Change,
        args: Some(r#"{"id": <image id>, "degrees": -2.5}"#),
        needs_selection: false,
    },
    CommandInfo {
        id: "enhance.set_scale",
        summary: "Set the output size: a factor, a width, a height or an exact size",
        kind: CommandKind::Change,
        args: Some(
            r#"{"request": {"kind": "factor", "factor": 4} | {"kind": "width", "width": 8192} | {"kind": "height", "height": 4096} | {"kind": "exact", "width": 4000, "height": 3000}}"#,
        ),
        needs_selection: false,
    },
    CommandInfo {
        id: "enhance.set_detail",
        summary: "Set what counts as a picture's real detail: measured (fine detail takes it as it is), as it is, or shrunk 2-4x for a picture enlarged before",
        kind: CommandKind::Change,
        args: Some(r#"{"detail": {"mode": "auto"} | {"mode": "full"} | {"mode": "shrink", "factor": 2}}"#),
        needs_selection: false,
    },
    CommandInfo {
        id: "enhance.set_model",
        summary: "Choose the model: general (small, fast, for slightly soft photos), photo, web_photo (recompressed web photos), art, text, or fine_detail or fine_detail_light (draw new detail, both require a GPU)",
        kind: CommandKind::Change,
        args: Some(r#"{"model": "general" | "photo" | "web_photo" | "art" | "text" | "fine_detail"}"#),
        needs_selection: false,
    },
    CommandInfo {
        id: "enhance.set_creativity",
        summary: "Set how much new detail the fine-detail model draws, 0 (closest to the picture; for text and faces) to 8 (until it is set: 4 with the full version, 6 with the light one)",
        kind: CommandKind::Change,
        args: Some(r#"{"level": 4}"#),
        needs_selection: false,
    },
    CommandInfo {
        id: "enhance.estimate",
        summary: "Report what enlarging the selected image would take: its native scale, passes and tiles, and the time where it is known",
        kind: CommandKind::Query,
        args: None,
        needs_selection: true,
    },
    CommandInfo {
        id: "enhance.set_denoise",
        summary: "Set how strongly the General model removes noise, 0 to 100 percent (100: as published; needs its denoise weights)",
        kind: CommandKind::Change,
        args: Some(r#"{"amount": 50}"#),
        needs_selection: false,
    },
    CommandInfo {
        id: "enhance.set_compression",
        summary: "Set how strongly JPEG artefacts are repaired before enlarging, 0 to 100 percent (0: off; needs the repair model)",
        kind: CommandKind::Change,
        args: Some(r#"{"amount": 60}"#),
        needs_selection: false,
    },
    CommandInfo {
        id: "enhance.set_dust",
        summary: "Set whether dust and scratches are removed (needs the dust model; slow): off, first (then the picture is enlarged) or only (nothing else is done: the picture keeps its size and every other pixel)",
        kind: CommandKind::Change,
        args: Some(r#"{"dust": "off" | "first" | "only"}"#),
        needs_selection: false,
    },
    CommandInfo {
        id: "enhance.set_colorize",
        summary: "Set whether a black and white picture is colorized (needs the dust model, which does both; the colors are a guess, not the ones that were there): off, first (then the picture is enlarged) or only (nothing else is done: the picture keeps its size and its light)",
        kind: CommandKind::Change,
        args: Some(r#"{"colorize": "off" | "first" | "only"}"#),
        needs_selection: false,
    },
    CommandInfo {
        id: "enhance.set_color_strength",
        summary: "Set how strong the colors of a colorized picture are, 0 (none) to 100 percent (as the model draws them; default 75)",
        kind: CommandKind::Change,
        args: Some(r#"{"amount": 75}"#),
        needs_selection: false,
    },
    CommandInfo {
        id: "enhance.apply_to_all",
        summary: "Give every open image the selected image's settings (each image otherwise keeps its own)",
        kind: CommandKind::Change,
        args: None,
        needs_selection: true,
    },
    CommandInfo {
        id: "enhance.set_sharpen",
        summary: "Set how much the enlarged picture is sharpened, 0 to 100 percent (0: not at all)",
        kind: CommandKind::Change,
        args: Some(r#"{"amount": 30}"#),
        needs_selection: false,
    },
    CommandInfo {
        id: "enhance.set_faces",
        summary: "Turn face restoration on or off and set its strength in percent (needs the face model: models.download)",
        kind: CommandKind::Change,
        args: Some(r#"{"faces": {"restore": true, "strength": 80}}"#),
        needs_selection: false,
    },
    CommandInfo {
        id: "enhance.output_size",
        summary: "Report the output size the current request gives the selected image",
        kind: CommandKind::Query,
        args: None,
        needs_selection: true,
    },
    CommandInfo {
        id: "enhance.run",
        summary: "Start enlarging an image (the selected one by default) at the current output size, in the background; with save, write the result when it is made",
        kind: CommandKind::Change,
        args: Some(r#"{"id": <image id>, "save": {"spec": <export spec>, "folder": "<folder>"}} (all optional)"#),
        needs_selection: false,
    },
    CommandInfo {
        id: "enhance.run_selection",
        summary: "Start enlarging every selected image with its own settings (again when it has a result), each saved when save is given",
        kind: CommandKind::Change,
        args: Some(r#"{"save": {"spec": <export spec>, "folder": "<folder>"}} (optional)"#),
        needs_selection: true,
    },
    CommandInfo {
        id: "enhance.run_all",
        summary: "Start enlarging every image in the queue without a result (all with again), each saved when save is given",
        kind: CommandKind::Change,
        args: Some(r#"{"save": {"spec": <export spec>, "folder": "<folder>"}, "again": false} (all optional)"#),
        needs_selection: false,
    },
    CommandInfo { id: "job.cancel", summary: "Ask a job to stop", kind: CommandKind::Change, args: Some(r#"{"id": <job id>}"#), needs_selection: false },
    CommandInfo { id: "job.cancel_all", summary: "Ask every unfinished job to stop", kind: CommandKind::Change, args: None, needs_selection: false },
    CommandInfo { id: "job.list", summary: "List the session's jobs and where each stands", kind: CommandKind::Query, args: None, needs_selection: false },
    CommandInfo {
        id: "export.run_selection",
        summary: "Write the result of every selected image that has one to a new file (or into a folder); never replaces a file",
        kind: CommandKind::Change,
        args: Some(r#"{"spec": <export spec>, "folder": "<folder>"} (all optional)"#),
        needs_selection: true,
    },
    CommandInfo {
        id: "export.run",
        summary: "Write an image's enhanced result to a new file beside the source (or into a folder); never replaces a file",
        kind: CommandKind::Change,
        args: Some(
            r#"{"id": <image id>, "spec": {"format": {"format": "png"} | {"format": "jpeg", "quality": 92}, "suffix": "-repixel", "keep_file_date": false, "photo_info": "none" | "without_location" | "with_location"}, "folder": "<folder>"} (all optional)"#,
        ),
        needs_selection: false,
    },
    CommandInfo {
        id: "models.install",
        summary: "Make a weights file (.pth checkpoint or .safetensors) the upscale model, through the shared AI client",
        kind: CommandKind::Change,
        args: Some(r#"{"path": "<file>"}"#),
        needs_selection: false,
    },
    CommandInfo {
        id: "models.download",
        summary: "Download a model (general, photo, photo_fast, web_photo, art, text, fine_detail, fine_detail_light, compression, dust or faces) from its publisher and install it, in the background; the face model's terms must be accepted, and on a PC whose graphics card's memory cannot be read the fine-detail and dust models' risk (accept_unread_card)",
        kind: CommandKind::Change,
        args: Some(r#"{"model": "faces", "accept_terms": true}"#),
        needs_selection: false,
    },
    CommandInfo {
        id: "models.install_files",
        summary: "Install a model from files downloaded by hand, in the background, where RePixel cannot download it; the files are recognised by content, and the face model's terms must be accepted",
        kind: CommandKind::Change,
        args: Some(r#"{"model": "general", "paths": ["<file>"]}"#),
        needs_selection: false,
    },
    CommandInfo {
        id: "models.recover_imports",
        summary: "Remove abandoned temporary copies from the model's folder before checking disk space",
        kind: CommandKind::Change,
        args: Some(r#"{"model": "fine_detail"}"#),
        needs_selection: false,
    },
    CommandInfo {
        id: "models.terms",
        summary: "Report what downloading a model fetches (files, sizes, sites) and on what terms",
        kind: CommandKind::Query,
        args: Some(r#"{"model": "faces"}"#),
        needs_selection: false,
    },
    CommandInfo {
        id: "models.set_photo_version",
        summary: "Choose which model Photo runs: detailed (a transformer, the most detail; recommended) or faster (Real-ESRGAN x4plus, about twice as fast, softer)",
        kind: CommandKind::Change,
        args: Some(r#"{"version": "detailed" | "faster"}"#),
        needs_selection: false,
    },
    CommandInfo {
        id: "models.set_fine_detail_version",
        summary: "Choose which model Fine detail runs: full (the most detail; recommended with 16 GB of memory) or light (half the size, for a PC with 8 GB of memory); installing one chooses it",
        kind: CommandKind::Change,
        args: Some(r#"{"version": "full" | "light"}"#),
        needs_selection: false,
    },
    CommandInfo {
        id: "models.folder",
        summary: "Report the folder models download and install into, the default one, and the models used from another folder",
        kind: CommandKind::Query,
        args: None,
        needs_selection: false,
    },
    CommandInfo {
        id: "models.set_folder",
        summary: "Choose the folder models download and install into, shared with the other Craft apps; installed models stay where they are",
        kind: CommandKind::Change,
        args: Some(r#"{"path": "<full path of a folder>"}"#),
        needs_selection: false,
    },
    CommandInfo {
        id: "models.reset_folder",
        summary: "Go back to the default models folder; models in the folder chosen before stay there and keep working",
        kind: CommandKind::Change,
        args: None,
        needs_selection: false,
    },
    CommandInfo {
        id: "models.status",
        summary: "Report whether AI upscaling can run, and why not when it cannot",
        kind: CommandKind::Query,
        args: None,
        needs_selection: false,
    },
    CommandInfo {
        id: "view.set_comparison",
        summary: "Set how the viewport compares the original with the result",
        kind: CommandKind::Change,
        args: Some(r#"{"mode": "original" | "enhanced" | "split" | "side_by_side"}"#),
        needs_selection: false,
    },
];

impl Command {
    /// The registered id.
    pub fn id(&self) -> &'static str {
        match self {
            Command::FileOpen { .. } => "file.open",
            Command::FileOpenFolder { .. } => "file.open_folder",
            Command::ImageList => "image.list",
            Command::ImageInspect { .. } => "image.inspect",
            Command::ImageSelect { .. } => "image.select",
            Command::ImageSelectMany { .. } => "image.select_many",
            Command::EnhanceRunSelection { .. } => "enhance.run_selection",
            Command::ExportRunSelection { .. } => "export.run_selection",
            Command::ImageRemove { .. } => "image.remove",
            Command::ImageSetCrop { .. } => "image.set_crop",
            Command::ImageFitCrop { .. } => "image.fit_crop",
            Command::ImageOrient { .. } => "image.orient",
            Command::ImageStraighten { .. } => "image.straighten",
            Command::EnhanceSetScale { .. } => "enhance.set_scale",
            Command::EnhanceSetDetail { .. } => "enhance.set_detail",
            Command::EnhanceSetModel { .. } => "enhance.set_model",
            Command::EnhanceSetFaces { .. } => "enhance.set_faces",
            Command::EnhanceSetSharpen { .. } => "enhance.set_sharpen",
            Command::EnhanceApplyToAll => "enhance.apply_to_all",
            Command::EnhanceSetDenoise { .. } => "enhance.set_denoise",
            Command::EnhanceSetCompression { .. } => "enhance.set_compression",
            Command::EnhanceSetDust { .. } => "enhance.set_dust",
            Command::EnhanceSetColorize { .. } => "enhance.set_colorize",
            Command::EnhanceSetColorStrength { .. } => "enhance.set_color_strength",
            Command::EnhanceOutputSize => "enhance.output_size",
            Command::EnhanceRun { .. } => "enhance.run",
            Command::EnhanceRunAll { .. } => "enhance.run_all",
            Command::JobCancel { .. } => "job.cancel",
            Command::JobCancelAll => "job.cancel_all",
            Command::JobList => "job.list",
            Command::ExportRun { .. } => "export.run",
            Command::ModelsStatus => "models.status",
            Command::ModelsInstall { .. } => "models.install",
            Command::ModelsDownload { .. } => "models.download",
            Command::ModelsInstallFiles { .. } => "models.install_files",
            Command::ModelsRecoverImports { .. } => "models.recover_imports",
            Command::ModelsTerms { .. } => "models.terms",
            Command::ModelsSetPhotoVersion { .. } => "models.set_photo_version",
            Command::ModelsSetFineDetailVersion { .. } => "models.set_fine_detail_version",
            Command::ModelsFolder => "models.folder",
            Command::ModelsSetFolder { .. } => "models.set_folder",
            Command::ModelsResetFolder => "models.reset_folder",
            Command::ViewSetComparison { .. } => "view.set_comparison",
            Command::EnhanceSetCreativity { .. } => "enhance.set_creativity",
            Command::EnhanceEstimate => "enhance.estimate",
        }
    }

    /// The registry entry.
    pub fn info(&self) -> &'static CommandInfo {
        let id = self.id();
        // Every id `id()` returns is registered (checked by `every_command_is_registered_once`); the fallback
        // only keeps this total.
        COMMANDS.iter().find(|c| c.id == id).unwrap_or(&COMMANDS[0])
    }

    /// Parses the JSON form. Commands whose arguments are all optional may leave out `args`.
    pub fn from_json(json: &str) -> Result<Self, crate::EngineError> {
        let parse = |e: serde_json::Error| crate::EngineError::Parse(e.to_string());
        let mut value: serde_json::Value = serde_json::from_str(json).map_err(parse)?;
        if let Some(object) = value.as_object_mut()
            && object.get("command").and_then(serde_json::Value::as_str).is_some_and(|c| OPTIONAL_ARGS.contains(&c))
            && !object.contains_key("args")
        {
            object.insert("args".to_owned(), serde_json::Value::Object(serde_json::Map::new()));
        }
        serde_json::from_value(value).map_err(parse)
    }
}

/// What a command returns.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "snake_case", tag = "result")]
pub enum Outcome {
    /// The change was made.
    Done,
    /// Images were opened, with their new ids; `skipped` lists files a folder held that are not supported images.
    Opened { images: Vec<ImageSummary>, skipped: Vec<Skipped> },
    /// One image's details.
    Image { image: ImageSummary },
    /// The queue.
    Images { images: Vec<ImageSummary>, selected: Option<ImageId>, selection: Vec<ImageId> },
    /// The output size for the selected image.
    OutputSize { source: Dimensions, target: Dimensions },
    /// What enlarging the selected image would take.
    Estimate {
        /// The model that would run.
        model: UpscaleModel,
        /// The native scale it would run at.
        scale: u32,
        /// Model passes and tiles over all of them. A picture whose real detail is measured (`auto`) is counted at
        /// the shrink that makes the most work, as its pixels are not read; the fine-detail model takes it as it is.
        passes: u32,
        tiles: u32,
        /// Seconds a tile takes: measured on this computer in this session, or else a typical figure (`measured`
        /// false); `None` where neither is known.
        #[serde(skip_serializing_if = "Option::is_none")]
        seconds_per_tile: Option<f32>,
        measured: bool,
        /// Seconds the first tile adds while the model is prepared (loaded and its graphics-card work measured), when
        /// it has not run in this session.
        setup_seconds: f32,
        /// The whole run, when the tile time is known.
        #[serde(skip_serializing_if = "Option::is_none")]
        seconds: Option<f32>,
        /// Removing dust and scratches first, when that is on. When the picture is not enlarged, `passes` and `tiles` are 0.
        #[serde(skip_serializing_if = "Option::is_none")]
        dust: Option<DustEstimate>,
        /// Colorizing after that, when it is on.
        #[serde(skip_serializing_if = "Option::is_none")]
        colorize: Option<ColorizeEstimate>,
    },
    /// Whether each model can run: `upscale` is the General model, `web_photo` the web-photo model, `faces` the face
    /// restorer.
    ModelsStatus {
        models: std::collections::BTreeMap<UpscaleModel, Availability>,
        faces: Availability,
        /// Whether the General model's weak-denoise weights are installed, so its denoise strength can change.
        denoise: bool,
        /// Whether compression can be repaired.
        compression: Availability,
        /// Whether dust and scratches can be removed, and pictures colorized (one model does both).
        dust: Availability,
    },
    /// A background job was queued.
    Started { job: JobEntry },
    /// The session's jobs.
    Jobs { jobs: Vec<JobEntry> },
    /// A model was installed (`which` of RePixel's models); `bound` says whether its tool now uses it.
    Installed { which: UpscaleModel, model: String, bound: bool },
    /// The face model was installed; `bound` says whether the face tool now uses it.
    FacesInstalled { model: String, bound: bool },
    /// What a model is, what downloading it fetches, and on what terms; for a large model, what installing it needs.
    Terms {
        files: Vec<FileTerms>,
        bytes: u64,
        #[serde(skip_serializing_if = "Option::is_none")]
        needs: Option<Needs>,
        facts: ModelFacts,
    },
    /// Where models download and install to.
    ModelsFolder {
        /// The folder new downloads and installs go into.
        folder: PathBuf,
        /// The folder they go into when none is chosen.
        default: PathBuf,
        /// Whether `folder` was chosen in place of the default (in the shared AI store, so the other Craft apps use it
        /// too).
        chosen: bool,
        /// Whether the chosen folder is missing now (its drive not connected): downloads and installs are refused until
        /// it is back.
        missing: bool,
        /// Models RePixel runs from another folder, where they stay.
        elsewhere: Vec<ModelElsewhere>,
    },
}

/// What removing dust and scratches would take.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct DustEstimate {
    /// Tiles the model redraws.
    pub tiles: u32,
    /// Seconds a tile takes, once measured in this session.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seconds_per_tile: Option<f32>,
}

/// What colorizing would take: one run of the model, whatever the picture's size.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ColorizeEstimate {
    /// Its seconds, once measured in this session.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seconds: Option<f32>,
}

/// What installing a large model needs of this computer, what it has, and how long the model typically takes.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Needs {
    /// The free disk the install needs while it converts, in bytes.
    pub disk: u64,
    /// The free disk now on the disk that holds the models, where it can be read.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub disk_free: Option<u64>,
    /// The models folder on that disk: the one models go into now.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub folder: Option<PathBuf>,
    /// The memory the model needs, in bytes.
    pub memory: u64,
    /// This computer's memory, where it can be read.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_here: Option<u64>,
    /// Whether that is known to be less than the model needs, so it cannot be installed here, whatever else is changed.
    pub short_of_memory: bool,
    /// For a version of Fine detail: whether it is the one for this computer's memory.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recommended: Option<bool>,
    /// On a PC, the memory of its own the graphics card needs, in bytes; a Mac's card shares the computer's memory.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub card_memory: Option<u64>,
    /// On a PC, the graphics card the model would run on, where one answered.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub card: Option<String>,
    /// That card's own memory, where it can be read.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub card_memory_here: Option<u64>,
    /// On a PC whose graphics card's memory cannot be read: whether the person may accept the risk, or already has.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unread_card: Option<UnreadCard>,
    /// Why it cannot be installed here, when it cannot; the download is refused with it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refusal: Option<String>,
    /// What a tile of the result typically takes, in seconds: on an Apple M4 on a Mac, on an RTX 3070 on a PC, both timed with
    /// the full version of Fine detail.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seconds_per_tile: Option<f32>,
    /// What preparing the model adds to its first run after each start, in seconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub setup_seconds: Option<f32>,
}

impl Needs {
    /// The same reported memory figure the installer uses when explaining a refusal.
    pub fn reported_memory_gib(&self) -> Option<f64> {
        self.memory_here.map(repixel_inference::reported_gib)
    }
}

/// A PC whose graphics card's memory cannot be read, so nothing shows it has the fine-detail model's 4 GB.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum UnreadCard {
    /// Refused for that alone: the download may accept it at the person's own risk (`accept_unread_card`).
    MayAccept,
    /// Accepted: the model installs and runs on this card at the person's own risk.
    Accepted,
}

/// One file a download fetches, and the terms its publisher states.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FileTerms {
    /// The file's name.
    pub file: String,
    /// Its size in bytes.
    pub bytes: u64,
    /// The site it comes from.
    pub host: String,
    /// The licence's name, as the publisher states it (or that none is stated).
    pub licence: String,
    /// Where to read it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// What the person should know that the name does not say.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// Whether these terms must be accepted before the download.
    pub accept_required: bool,
}

/// What a model is, for the person choosing it: its name and maker, its size, the precision RePixel keeps it in, how it
/// works and what its publisher says of its training.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelFacts {
    /// Its name as its publisher gives it.
    pub name: String,
    /// Who made it.
    pub maker: String,
    /// How many parameters its main network has, where that is known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parameters: Option<u64>,
    /// The second network it runs with (its decoder), where it has one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decoder: Option<ModelPart>,
    /// The precision of the publisher's file, where RePixel converts it when installing.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub published_precision: Option<String>,
    /// The precision RePixel keeps its weights in.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub precision: Option<String>,
    /// How it works, in a sentence.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,
    /// The scales it enlarges by; empty for a model that does not enlarge.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub scales: Vec<u32>,
    /// What its publisher says of its training data.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub training: Option<String>,
}

/// A second network a model runs with, such as its decoder.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelPart {
    /// What it is.
    pub name: String,
    /// Who made it.
    pub maker: String,
    /// How many parameters it has.
    pub parameters: u64,
}

/// A file that was not opened, and why.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Skipped {
    /// The file name (never the full path).
    pub name: String,
    /// Why.
    pub reason: String,
}

/// A model RePixel runs from a folder other than the one models go into now. It stays there and keeps working.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelElsewhere {
    /// The model's name ("Fine detail", "Faces").
    pub model: String,
    /// The folder its file is in.
    pub folder: PathBuf,
    /// The size of that file, in bytes.
    pub bytes: u64,
}

/// Whether an AI operation can run now.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case", tag = "status")]
pub enum Availability {
    /// It can, with this model on this connection, on these devices when known ("Metal GPU + CPU").
    Ready {
        connection: String,
        model: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        devices: Option<String>,
    },
    /// It cannot; `reason` is safe to show.
    Unavailable { reason: String },
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One of each variant. A new variant fails `id()`'s exhaustive match until it has an id, and fails this
    /// test until it is listed here and registered.
    fn one_of_each() -> Vec<Command> {
        vec![
            Command::FileOpen { paths: vec![] },
            Command::FileOpenFolder { path: PathBuf::from("/photos") },
            Command::ImageList,
            Command::ImageInspect { id: ImageId::new(1) },
            Command::ImageSelect { id: ImageId::new(1) },
            Command::ImageSelectMany { ids: vec![ImageId::new(1), ImageId::new(2)], lead: Some(ImageId::new(2)) },
            Command::EnhanceRunSelection { save: None },
            Command::ExportRunSelection { spec: ExportSpec::default(), folder: None },
            Command::ImageRemove { id: ImageId::new(1) },
            Command::ImageSetCrop { id: Some(ImageId::new(1)), region: Some(Region::new(10, 20, 640, 480).unwrap()) },
            Command::ImageFitCrop { id: None, ratio: CropRatio::new(16, 9).unwrap() },
            Command::ImageOrient { id: None, by: Orientation::RIGHT },
            Command::ImageStraighten { id: None, degrees: Straighten::new(-2.5).unwrap() },
            Command::EnhanceSetScale { request: ScaleRequest::default() },
            Command::EnhanceSetDetail { detail: SourceDetail::Shrink { factor: 3 } },
            Command::EnhanceSetModel { model: UpscaleModel::WebPhoto },
            Command::EnhanceSetFaces { faces: FaceRestore { restore: true, strength: 60 } },
            Command::EnhanceSetSharpen { amount: 30 },
            Command::EnhanceApplyToAll,
            Command::EnhanceSetDenoise { amount: 50 },
            Command::EnhanceSetCompression { amount: 60 },
            Command::EnhanceSetDust { dust: DustRemoval::First },
            Command::EnhanceSetColorize { colorize: Colorize::Only },
            Command::EnhanceSetColorStrength { amount: 60 },
            Command::EnhanceSetCreativity { level: 2 },
            Command::EnhanceEstimate,
            Command::EnhanceOutputSize,
            Command::EnhanceRun { id: None, save: None },
            Command::EnhanceRunAll { save: Some(SaveTo::default()), again: true },
            Command::JobCancel { id: JobId::new(1) },
            Command::JobCancelAll,
            Command::JobList,
            Command::ExportRun { id: Some(ImageId::new(1)), spec: ExportSpec::default(), folder: None },
            Command::ModelsStatus,
            Command::ModelsInstall { path: PathBuf::from("/models/m.pth") },
            Command::ModelsDownload { model: DownloadModel::Faces, accept_terms: true, accept_unread_card: false },
            Command::ModelsInstallFiles { model: DownloadModel::General, paths: vec![PathBuf::from("/downloads/m.pth")], accept_terms: false },
            Command::ModelsRecoverImports { model: DownloadModel::FineDetail },
            Command::ModelsTerms { model: DownloadModel::Faces },
            Command::ModelsSetPhotoVersion { version: PhotoVersion::Faster },
            Command::ModelsSetFineDetailVersion { version: FineDetailVersion::Light },
            Command::ModelsFolder,
            Command::ModelsSetFolder { path: PathBuf::from("/Volumes/Big/AI models") },
            Command::ModelsResetFolder,
            Command::ViewSetComparison { mode: ComparisonMode::Split },
        ]
    }

    #[test]
    fn every_command_is_registered_once() {
        let all = one_of_each();
        assert_eq!(all.len(), COMMANDS.len(), "every registered command has a variant and vice versa");
        for c in &all {
            assert_eq!(COMMANDS.iter().filter(|i| i.id == c.id()).count(), 1, "{} registered once", c.id());
            assert_eq!(c.info().id, c.id());
        }
    }

    #[test]
    fn json_round_trips_and_uses_the_registered_id() {
        for c in one_of_each() {
            let json = serde_json::to_string(&c).unwrap();
            assert!(json.contains(&format!("\"command\":\"{}\"", c.id())), "{json}");
            assert_eq!(Command::from_json(&json).unwrap(), c);
        }
    }

    #[test]
    fn json_forms_documented_in_the_registry_parse() {
        let parsed = Command::from_json(r#"{"command":"enhance.set_scale","args":{"request":{"kind":"width","width":8192}}}"#).unwrap();
        assert_eq!(parsed, Command::EnhanceSetScale { request: ScaleRequest::Width { width: 8192 } });
        let parsed = Command::from_json(r#"{"command":"view.set_comparison","args":{"mode":"side_by_side"}}"#).unwrap();
        assert_eq!(parsed, Command::ViewSetComparison { mode: ComparisonMode::SideBySide });
        assert_eq!(Command::from_json(r#"{"command":"image.list"}"#).unwrap(), Command::ImageList);
        assert_eq!(Command::from_json(r#"{"command":"enhance.run"}"#).unwrap(), Command::EnhanceRun { id: None, save: None });
        assert_eq!(Command::from_json(r#"{"command":"enhance.run_all"}"#).unwrap(), Command::EnhanceRunAll { save: None, again: false });
        let parsed = Command::from_json(r#"{"command":"export.run","args":{"spec":{"format":{"format":"jpeg","quality":90},"suffix":"-big"}}}"#).unwrap();
        assert!(
            matches!(parsed, Command::ExportRun { id: None, folder: None, spec } if spec == ExportSpec { suffix: "-big".to_owned(), format: spec.format, ..ExportSpec::default() })
        );
    }

    #[test]
    fn unknown_commands_are_parse_errors() {
        assert!(matches!(Command::from_json(r#"{"command":"enhance.dream"}"#), Err(crate::EngineError::Parse(_))));
        assert!(matches!(Command::from_json("not json"), Err(crate::EngineError::Parse(_))));
    }
}
