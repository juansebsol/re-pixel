//! The window's contents: the status bar, the body (the viewport, the view bar under it and the image list) under a
//! drop target, and the settings column at the end edge.
//!
//! Every region is built from framework components (`Bar`, `Table`, `Navigator`, `Panel`, `Section`, `Field`,
//! `StatusReadout`), which carry the theme's spacing, surfaces and type. Each region reads the engine's state and
//! dispatches commands; none writes state itself.

use crate::app::{ExportWindow, RePixelApp};
use crate::commands::{EnhanceCommands, FileCommands, PanelCommands};
use crate::crop::CropShape;
use crate::shape_cards;
use crate::viewport::{CropBefore, Layer, Scene};
use craft::behavior::canvas::zoom;
use craft::behavior::kurbo::Size;
use craft::behavior::{CanvasView, ColumnKey, ColumnWidth, DisplayOrder, IconId, ItemSource, Mixed, PixelSize, Selection, ZoomLadder};
use craft::egui::{Align, CursorIcon, Id, Key, Layout, Rangef, Rect, Sense, Stroke, Ui, UiBuilder, WidgetInfo, pos2, vec2};
use craft::theme::TypeRole;
use craft::theme::variant::Variant;
use craft::ui::bars::{Bar, BarKind, StatusProgress, StatusReadout, StatusValues};
use craft::ui::buttons::{Button, IconButton};
use craft::ui::canvas::{AppPaint, Navigator, NavigatorPreview, ProxyColor, ViewCommands};
use craft::ui::choice::{Checkbox, Radio, RadioGroup, Segmented, Switch};
use craft::ui::contract::{
    Bind, CollectionEvent, ColumnKind, ColumnSpec, Entry, FieldLayout, GlyphLabel, LabelKind, Props as _, SelectMode, Show as _, ShowCollection as _,
    ShowContainer as _, SideLabel, Sizing, SweepApply, SweepStep, ToggleColumn, ToggleEdit,
};
use craft::ui::dialog::Dialog;
use craft::ui::display::{Divider, Elide, Progress, Shade, Spinner, Text};
use craft::ui::form::{Field, SliderField};
use craft::ui::layout::RowAlign;
use craft::ui::layout_components::{Row, Stack};
use craft::ui::list::{ListRow, ThumbAspect, ThumbSize, ToggleCell, ToggleState};
use craft::ui::popover::DropVeil;
use craft::ui::runtime::env::Env;
use craft::ui::sections::{DialogRole, FooterButton, Panel, Section};
use craft::ui::shell::CanvasPanel;
use craft::ui::table::Table;
use craft::ui::text::{NumberField, TextField};
use craft::ui::value_drag::{Slider, SliderScale};
use repixel_core::{
    Colorize, ComparisonMode, CropRatio, DustRemoval, FaceRestore, FineDetailVersion, ImageId, JobState, MAX_CREATIVITY, MAX_STRAIGHTEN, Orientation, Region,
    ScaleRequest, SourceDetail, Straighten, UpscaleModel,
};
use repixel_engine::{Availability, Command, DownloadModel, ImageEntry, JobEntry, JobKind, Outcome};
use repixel_image_io::ColorHandling;
use std::borrow::Cow;
use std::cell::Cell;

/// The scale factors the panel offers as segments. Other sizes are set with a width or height (Custom).
const FACTORS: [u32; 5] = [1, 2, 4, 6, 8];

/// The settings column's width, in points, and the most of the body it takes.
const SIDE_WIDTH: f32 = 340.0;
const SIDE_SHARE: f32 = 0.4;
/// The height of the navigator's preview box at the top of the settings column, in points.
const NAVIGATOR_HEIGHT: f32 = 176.0;
/// The image list's height under the view bar, in points, and the most of the body it takes, until its divider is
/// moved. More images scroll in it; the list does not grow.
const QUEUE_HEIGHT: f32 = 200.0;
const QUEUE_SHARE: f32 = 0.4;
/// The least the image list keeps under the view bar (its header and a row) and the least the viewport keeps above
/// it, in points, however the divider is dragged.
const QUEUE_MIN: f32 = 80.0;
const VIEWPORT_MIN: f32 = 160.0;
/// The view bar's height until it has been drawn once, in points.
const VIEW_BAR_GUESS: f32 = 40.0;

/// The image list's columns.
const CHECK: ColumnKey = ColumnKey::new("check");
const NAME: ColumnKey = ColumnKey::new("name");
const SOURCE: ColumnKey = ColumnKey::new("source");
const SCALE: ColumnKey = ColumnKey::new("scale");
const OUTPUT: ColumnKey = ColumnKey::new("output");
const MODEL: ColumnKey = ColumnKey::new("model");
const FACES: ColumnKey = ColumnKey::new("faces");
const STATUS: ColumnKey = ColumnKey::new("status");
const REMOVE: ColumnKey = ColumnKey::new("remove");

fn comparison_label(mode: ComparisonMode) -> &'static str {
    match mode {
        ComparisonMode::Original => "Original",
        ComparisonMode::Enhanced => "Enhanced",
        ComparisonMode::Split => "Split",
        ComparisonMode::SideBySide => "Side by Side",
    }
}

/// Each comparison's icon in the view bar; its label is the segment's tooltip and name.
fn comparison_icon(mode: ComparisonMode) -> &'static str {
    match mode {
        ComparisonMode::Original => "image",
        ComparisonMode::Enhanced => "sparkles",
        ComparisonMode::Split => "contrast",
        ComparisonMode::SideBySide => "split_vertical",
    }
}

/// What each model is for, in a line under its name ("Photo" says which version runs, as Preferences chose).
fn model_use(model: UpscaleModel) -> &'static str {
    match model {
        UpscaleModel::General => "Most photos and pictures; fast",
        UpscaleModel::Photo => "Fur, foliage and landscapes; the most detail, slower",
        UpscaleModel::PhotoFast => "Fur, foliage and landscapes; faster, softer",
        UpscaleModel::WebPhoto => "Photos shrunk or recompressed for the web",
        UpscaleModel::Art => "Drawings, anime and cartoons",
        UpscaleModel::Text => "Screenshots, scans and text",
        UpscaleModel::FineDetail | UpscaleModel::FineDetailLight if cfg!(target_os = "macos") => "Draws new detail; slow, needs 16 GB of memory",
        UpscaleModel::FineDetail | UpscaleModel::FineDetailLight if cfg!(target_os = "linux") => "Draws new detail slowly. Requires a GPU.",
        UpscaleModel::FineDetailLight => "Draws new detail; slow, needs a 4 GB graphics card and 8 GB of memory",
        UpscaleModel::FineDetail => "Draws new detail; slow, needs a 4 GB graphics card and 16 GB of memory",
    }
}

/// The ⓘ button at the end of a section's header: its tooltip explains the section, so the panel itself stays short.
fn about(ui: &mut Ui, tr: &crate::tr::Tr, section: &str, text: &str) {
    let _ = IconButton::new(IconId::new("info")).label(format!("{} {}", tr.t("About"), tr.t(section))).tooltip(text.to_owned()).show(ui);
}

/// The status bar: the zoom and a document readout while an image is shown, the queue position, the last error,
/// and whether AI upscaling can run.
pub(crate) fn status(ui: &mut Ui, app: &mut RePixelApp) {
    let tr = app.tr().clone();
    let state = app.engine().state();
    // The canvas's document: the result when the comparison shows it, the source as it is enhanced (its crop)
    // otherwise, or the whole picture while the crop tool is open.
    let shows_result = state.comparison != ComparisonMode::Original;
    let cropping = app.viewport.cropping();
    let selected = state.selected_image().map(|i| {
        let document = match (&i.result, shows_result) {
            _ if cropping => i.picture(),
            (Some(r), true) => repixel_core::Dimensions::new(r.width, r.height).unwrap_or(i.dimensions),
            _ => i.input(),
        };
        (i.id, document, i.file_name())
    });
    let count = state.images.len();
    let selected_id = selected.as_ref().map(|(id, ..)| *id);
    let position = selected_id.and_then(|id| state.images.iter().position(|i| i.id == id)).map_or(0, |i| i + 1);
    let shown = selected_id.and_then(|id| app.loader.as_ref().and_then(|l| l.shown(id)).map(|_| id));
    let error = app.last_error().map(str::to_owned);
    let ai = match app.upscale() {
        Availability::Ready { model, devices: Some(devices), .. } => format!("{} {model} \u{b7} {devices}", tr.t("Model:")),
        Availability::Ready { model, .. } => format!("{} {model}", tr.t("Model:")),
        Availability::Unavailable { .. } => tr.t("AI upscaling unavailable"),
    };
    let notice = app.notice().map(str::to_owned);
    let unfinished: Vec<JobEntry> = app.engine().state().jobs.iter().filter(|j| !j.state.is_final()).cloned().collect();
    // The job running is the first one past waiting; with none running yet, the first waiting.
    let working = unfinished.iter().find(|j| matches!(j.state, JobState::Running { .. })).or(unfinished.first()).cloned();
    let batch = unfinished.len() > 1;
    let mut cancel = None;
    let mut cancel_all = false;
    let mut item = app.status_item;
    let _ = Bar::new(tr.t("Status"), BarKind::Status)
        .trailing(|ui, _| {
            if let Some(job) = &working {
                let label = if batch { format!("{} \u{b7} {} {}", job_label(&tr, job), unfinished.len() - 1, tr.t("more")) } else { job_label(&tr, job) };
                let output = StatusProgress::new(label, job.state.fraction().filter(|_| matches!(job.state, JobState::Running { total, .. } if total > 0)))
                    .cancel(if batch { tr.t("Stop All") } else { tr.t("Cancel") })
                    .show(ui);
                if output.cancelled {
                    if batch {
                        cancel_all = true;
                    } else {
                        cancel = Some(job.id);
                    }
                }
                Divider::vertical().show(ui);
            }
            // Never claim acceleration that is not running (docs/hardware-support.md).
            let _ = Text::new(ai.clone()).shade(Shade::Muted).show(ui);
        })
        .show(ui, |ui, _| {
            match (&selected, shown) {
                (Some((_, dimensions, name)), Some(_)) => {
                    let mut values = StatusValues::default();
                    values.document_dimensions = Some(PixelSize::new(dimensions.width(), dimensions.height()));
                    let size = Size::new(f64::from(dimensions.width()), f64::from(dimensions.height()));
                    if let Some(picked) = StatusReadout::new(Bind::bound(app.viewport.view_mut()), size, item, &values).show(ui).item {
                        item = picked;
                    }
                    Divider::vertical().show(ui);
                    let _ = Text::new(format!("{name} \u{b7} {position} / {count}")).shade(Shade::Muted).show(ui);
                }
                (Some((_, _, name)), None) => {
                    let _ = Text::new(format!("{name} \u{b7} {position} / {count}")).shade(Shade::Muted).show(ui);
                }
                (None, _) => {
                    let _ = Text::new(tr.t("No image open")).shade(Shade::Muted).show(ui);
                }
            }
            if let Some(error) = &error {
                Divider::vertical().show(ui);
                let _ = Text::new(error.clone()).show(ui);
            } else if let Some(notice) = &notice {
                Divider::vertical().show(ui);
                let _ = Text::new(notice.clone()).shade(Shade::Muted).elide(Elide::End).show(ui);
            }
        });
    app.status_item = item;
    if let Some(id) = cancel {
        app.dispatch(Command::JobCancel { id });
    }
    if cancel_all {
        app.dispatch(Command::JobCancelAll);
    }
}

/// What a running job is doing, in words: "Enhancing photo.png · tile 3 of 12".
pub(crate) fn job_label(tr: &crate::tr::Tr, job: &JobEntry) -> String {
    let verb = match job.kind {
        JobKind::Enhance => tr.t("Enhancing"),
        JobKind::Export => tr.t("Exporting"),
        JobKind::Download => tr.t("Downloading"),
    };
    match job.state {
        _ if job.cancel_requested => format!("{} {}", tr.t("Stopping"), job.name),
        JobState::Running { done, total } if total > 0 && job.kind == JobKind::Enhance => {
            let mut line = format!("{verb} {} \u{b7} {} {} / {total}", job.name, tr.t("tile"), done.min(total));
            if let Some(left) = job.seconds_left.filter(|_| done < total) {
                line.push_str(&format!(" \u{b7} {} {} {}", tr.t("about"), duration_text(tr, left), tr.t("left")));
            }
            line
        }
        JobState::Queued => format!("{verb} {} \u{b7} {}", job.name, tr.t("waiting")),
        _ => format!("{verb} {}", job.name),
    }
}

/// Seconds as a person reads them: "40 s", "6 min", "1 h 10 min".
pub(crate) fn duration_text(tr: &crate::tr::Tr, seconds: f32) -> String {
    let s = seconds.max(0.0).round() as u64;
    match s {
        0..90 => format!("{s} {}", tr.t("s")),
        90..5400 => format!("{} {}", (s + 30) / 60, tr.t("min")),
        _ => format!("{} {} {} {}", s / 3600, tr.t("h"), (s % 3600 + 30) / 60, tr.t("min")),
    }
}

/// The fine-detail strength as assistive technology reads it and the panel shows it: "4 of 8", with the end's word
/// at either end ("0 of 8, faithful").
fn creativity_words(tr: &crate::tr::Tr, level: u8) -> String {
    let of = format!("{level} {} {MAX_CREATIVITY}", tr.t("of"));
    match level {
        0 => format!("{of}, {}", tr.t("Faithful").to_lowercase()),
        l if l >= MAX_CREATIVITY => format!("{of}, {}", tr.t("Inventive").to_lowercase()),
        _ => of,
    }
}

/// What enlarging the selected image with the fine-detail model will take, in a line: "About 3 min · 4 tiles at
/// about 40 s (typical on an Apple M4) and 1 min to prepare the model" (on a PC, typical on an RTX 3070). `None`
/// without an estimate.
fn estimate_line(tr: &crate::tr::Tr, outcome: &Outcome) -> Option<String> {
    let Outcome::Estimate { tiles, seconds_per_tile, measured, setup_seconds, seconds, .. } = outcome else { return None };
    let (total, tile) = ((*seconds)?, (*seconds_per_tile)?);
    let count = if *tiles == 1 { tr.t("1 tile") } else { format!("{tiles} {}", tr.t("tiles")) };
    let how = if *measured {
        tr.t("measured on this computer")
    } else if cfg!(target_os = "macos") {
        tr.t("typical on an Apple M4")
    } else {
        tr.t("typical on an RTX 3070")
    };
    let mut line = format!("{} {} \u{b7} {count} {} {} ({how})", tr.t("About"), duration_text(tr, total), tr.t("at about"), duration_text(tr, tile));
    if *setup_seconds > 0.0 {
        line.push_str(&format!(" {} {} {}", tr.t("and"), duration_text(tr, *setup_seconds), tr.t("to prepare the model")));
    }
    Some(line)
}

/// What removing dust and scratches takes, once the engine's estimate has it: "About 2 min · 6 tiles at about 20 s".
fn dust_line(tr: &crate::tr::Tr, outcome: &Outcome) -> Option<String> {
    let Outcome::Estimate { dust: Some(dust), .. } = outcome else { return None };
    let count = if dust.tiles == 1 { tr.t("1 tile") } else { format!("{} {}", dust.tiles, tr.t("tiles")) };
    Some(match dust.seconds_per_tile {
        Some(tile) => format!(
            "{} {} \u{b7} {count} {} {} ({})",
            tr.t("About"),
            duration_text(tr, tile * dust.tiles as f32),
            tr.t("at about"),
            duration_text(tr, tile),
            tr.t("measured on this computer")
        ),
        None => format!("{count} \u{b7} {}", tr.t("the time left shows as it runs")),
    })
}

/// What colorizing takes, once the engine's estimate has it: "About 20 s (measured on this computer)".
fn colorize_line(tr: &crate::tr::Tr, outcome: &Outcome) -> Option<String> {
    let Outcome::Estimate { colorize: Some(colorize), .. } = outcome else { return None };
    colorize.seconds.map(|s| format!("{} {} ({})", tr.t("About"), duration_text(tr, s), tr.t("measured on this computer")))
}

/// The body under a drop target for files and folders: the main column (the viewport, the view bar under it and the
/// image list at the foot) and the settings column at the end edge.
pub(crate) fn body(ui: &mut Ui, app: &mut RePixelApp) {
    let tr = app.tr().clone();
    let out = DropVeil::new(tr.t("Drop images or folders to open them")).show(ui, |ui, _| {
        let room = ui.available_rect_before_wrap();
        let side_width = if app.side_shown() { SIDE_WIDTH.min(room.width() * SIDE_SHARE) } else { 0.0 };
        let main = Rect::from_min_max(room.min, pos2(room.max.x - side_width, room.max.y));
        main_column(ui, app, main);
        if side_width > 0.0 {
            let column = Rect::from_min_max(pos2(main.max.x, room.min.y), room.max);
            // The rule between the main column and the settings column, in the theme's divider colour.
            let rule = ui.visuals().widgets.noninteractive.bg_stroke;
            ui.painter().vline(column.min.x, column.y_range(), rule);
            ui.scope_builder(UiBuilder::new().max_rect(column).layout(Layout::top_down(Align::Min)), |ui| side(ui, app));
        }
        ui.advance_cursor_after_rect(room);
    });
    if let Some(files) = out.dropped.clone() {
        let paths = files.files.into_iter().filter_map(|f| f.path).collect();
        app.open_dropped(paths);
    }
}

/// The main column in `room`: the viewport, then the view bar with the image list under it. With the list shown, a
/// divider between the viewport and the view bar sets the list's height; with it hidden, the view bar sits at the
/// foot.
fn main_column(ui: &mut Ui, app: &mut RePixelApp, room: Rect) {
    if !app.queue_shown() {
        let mut bar_top = room.max.y;
        ui.scope_builder(UiBuilder::new().max_rect(room).layout(Layout::bottom_up(Align::Min)), |ui| {
            view_bar(ui, app);
            bar_top = ui.min_rect().top();
        });
        viewport(ui, app, Rect::from_min_max(room.min, pos2(room.max.x, bar_top)));
        return;
    }
    let bar = if app.view_bar_height > 0.0 { app.view_bar_height } else { VIEW_BAR_GUESS };
    let list = app.queue_height().unwrap_or_else(|| QUEUE_HEIGHT.min(room.height() * QUEUE_SHARE));
    // The divider's reach: the viewport keeps its least height above it, the list its header and a row under the bar.
    let reach = Rangef::new(room.min.y + VIEWPORT_MIN, room.max.y - bar - QUEUE_MIN);
    let reach = if reach.min <= reach.max { reach } else { Rangef::point(room.max.y - bar - QUEUE_MIN) };
    let edge = (room.max.y - bar - list).clamp(reach.min, reach.max);
    viewport(ui, app, Rect::from_min_max(room.min, pos2(room.max.x, edge)));
    images(ui, app, Rect::from_min_max(pos2(room.min.x, edge), room.max));
    let label = app.tr().t("Resize image list");
    if let Some(to) = list_divider(ui, &label, room, edge, reach) {
        let bar = if app.view_bar_height > 0.0 { app.view_bar_height } else { VIEW_BAR_GUESS };
        app.set_queue_height((room.max.y - to - bar).max(QUEUE_MIN));
    }
}

/// How far the up and down arrows move the image list's divider, in points, and how far its grip reaches above the
/// edge it sits on (the viewport's side, so presses on the view bar stay the bar's).
const DIVIDER_STEP: f32 = 16.0;
const DIVIDER_GRIP: f32 = 6.0;

/// The divider on the edge between the viewport and the view bar, drawn after both so it takes the presses along
/// that edge: dragged, or moved with the up and down arrows once focused (a click focuses it). It reads as a slider
/// named `label` whose value is the list's height. Returns where it was moved to, within `reach`.
fn list_divider(ui: &mut Ui, label: &str, room: Rect, edge: f32, reach: Rangef) -> Option<f32> {
    let grip = Rect::from_x_y_ranges(room.x_range(), Rangef::new(edge - DIVIDER_GRIP, edge + 1.0));
    let response = ui.interact(grip, Id::unique("repixel-list-divider"), Sense::click_and_drag());
    if response.clicked() || response.drag_started() {
        response.request_focus();
    }
    let mut to = response.interact_pointer_pos().filter(|_| response.dragged()).map(|p| p.y);
    if response.has_focus() {
        let (up, down) = ui.input(|i| (i.key_pressed(Key::ArrowUp), i.key_pressed(Key::ArrowDown)));
        if up {
            to = Some(edge - DIVIDER_STEP);
        }
        if down {
            to = Some(edge + DIVIDER_STEP);
        }
    }
    if response.hovered() || response.dragged() {
        ui.ctx().set_cursor_icon(CursorIcon::ResizeVertical);
    }
    let value = f64::from(room.max.y - edge);
    let name = label.to_owned();
    response.widget_info(|| WidgetInfo::slider(true, value, name.clone()));
    // At rest the view bar's own edge shows; under the pointer, while dragged or focused, the selection colour.
    if response.hovered() || response.dragged() || response.has_focus() {
        let stroke = ui.visuals().selection.stroke;
        ui.painter().hline(room.x_range(), edge, Stroke::new(2.0, stroke.color));
    }
    to.map(|y| y.clamp(reach.min, reach.max)).filter(|y| (y - edge).abs() > 0.5)
}

/// The viewport in `rect`, with Enhance in its corner.
fn viewport(ui: &mut Ui, app: &mut RePixelApp, rect: Rect) {
    ui.scope_builder(UiBuilder::new().max_rect(rect), |ui| {
        let _ = CanvasPanel::new().show(ui, |ui, _| canvas(ui, app));
    });
    // Over the canvas, drawn after it so it takes the clicks in its corner.
    enhance_button(ui, app, rect);
}

/// The view bar at the top of `rect` and the image list under it, scrolling when the images do not fit.
fn images(ui: &mut Ui, app: &mut RePixelApp, rect: Rect) {
    let mut bar_bottom = rect.min.y;
    ui.scope_builder(UiBuilder::new().max_rect(rect).layout(Layout::top_down(Align::Min)), |ui| {
        view_bar(ui, app);
        bar_bottom = ui.min_rect().bottom();
    });
    app.view_bar_height = bar_bottom - rect.min.y;
    let list = Rect::from_min_max(pos2(rect.min.x, bar_bottom), rect.max);
    ui.scope_builder(UiBuilder::new().max_rect(list), |ui| queue(ui, app));
}

/// The view bar under the viewport: the arrow that shows or hides the image list, opening images and the image count
/// at the start; the comparison, Fit on Screen, the zoom and the button that shows or hides the side panel at the end.
fn view_bar(ui: &mut Ui, app: &mut RePixelApp) {
    let tr = app.tr().clone();
    let state = app.engine().state();
    let has_image = state.selected.is_some();
    let count = state.images.len();
    let current = state.comparison;
    // Modes that show a result need one; until a model can run there is none, and each says why it is off.
    let has_result = app.has_result();
    let entries: Vec<Entry<ComparisonMode>> = ComparisonMode::ALL
        .iter()
        .map(|&m| {
            let entry = Entry::new(m, tr.t(comparison_label(m))).icon(IconId::new(comparison_icon(m)));
            if m.needs_result() && !has_result { entry.enabled(false).disabled_reason(tr.t("Needs an enhanced result")) } else { entry }
        })
        .collect();
    let can_pick = app.can_pick();
    let document = app.viewport.document();
    let mut view = *app.viewport.view_mut();
    let mut fit = false;
    let mut comparison = None;
    let mut open = None;
    let list_shown = app.queue_shown();
    let mut toggle_list = false;
    let side_shown = app.side_shown();
    let mut toggle_side = false;
    let _ = Bar::new(tr.t("View"), BarKind::Options)
        .trailing(|ui, _| {
            let out = Segmented::new(tr.t("Compare"), Bind::given(current), &entries).enabled(has_image).show(ui);
            comparison = out.events.committed().copied();
            Divider::vertical().show(ui);
            if IconButton::command(IconId::new("maximize_2"), ViewCommands::FitOnScreen).enabled(has_image).show(ui).clicked() {
                fit = true;
            }
            if let Some(document) = document {
                zoom_row(ui, &tr.t("Zoom"), &mut view, document);
            }
            Divider::vertical().show(ui);
            // At the end nearest the side panel, as the image list's arrow is at the start.
            let label = if side_shown { "Hide Side Panel" } else { "Show Side Panel" };
            let side = IconButton::new(IconId::new("panel_right")).label(tr.t(label)).enabled(count > 0).show(ui);
            if side.clicked() {
                toggle_side = true;
            }
        })
        .show(ui, |ui, _| {
            // Down while the list shows (it folds down), up while it is hidden (it comes back up).
            let (icon, label) = if list_shown { ("chevron_down", "Hide Image List") } else { ("chevron_up", "Show Image List") };
            if IconButton::new(IconId::new(icon)).label(tr.t(label)).enabled(count > 0).show(ui).clicked() {
                toggle_list = true;
            }
            Divider::vertical().show(ui);
            if Button::command(FileCommands::OpenImages).icon(IconId::new("plus")).enabled(can_pick).show(ui).clicked() {
                open = Some(false);
            }
            if IconButton::command(IconId::new("folder_open"), FileCommands::OpenFolder).enabled(can_pick).show(ui).clicked() {
                open = Some(true);
            }
            if count > 0 {
                let noun = if count == 1 { tr.t("image") } else { tr.t("images") };
                let _ = Text::new(format!("{count} {noun}")).shade(Shade::Muted).show(ui);
            }
        });
    *app.viewport.view_mut() = view;
    if fit {
        app.viewport.request(ViewCommands::FitOnScreen);
    }
    if let Some(mode) = comparison {
        app.dispatch(Command::ViewSetComparison { mode });
    }
    if let Some(folder) = open {
        app.pick(folder);
    }
    if toggle_list {
        app.run_command(&PanelCommands::Queue.into());
    }
    if toggle_side {
        app.run_command(&PanelCommands::Enhancement.into());
    }
}

/// Zoom Out, a zoom slider over the document's whole zoom range and Zoom In, for the view bar. The slider is
/// logarithmic, so equal distances are equal ratios; every zoom keeps the view's centre.
///
/// The framework's `NavigatorZoomRow` also has a typed zoom field, but that field keeps Tab, Shift+Tab and Escape (its
/// Tab rewrites the typed number and stays), so keyboard focus could never pass it to the settings column. Typed
/// zooms go to the status bar's zoom field, which lets Tab move on.
fn zoom_row(ui: &mut Ui, label: &str, view: &mut CanvasView, document: Size) {
    let env = Env::of(ui);
    let pixels_per_point = env.scale.0;
    let shown = zoom::device(view, pixels_per_point);
    let percent = env.units().zoom_percent(shown * 100.0);
    let _ = Row::new().show(ui, |ui, _| {
        IconButton::command(IconId::new("minus"), ViewCommands::ZoomOut).show(ui);
        let mut device = shown;
        let range = ZoomLadder::min(document).min(shown)..=ZoomLadder::MAX.max(shown);
        let _ = Slider::new(Bind::bound(&mut device), range).scale(SliderScale::Log).label(label.to_owned()).value_text(percent.clone()).show(ui);
        if device != shown {
            *view = zoom::with_device(view, device, document, pixels_per_point);
        }
        IconButton::command(IconId::new("plus"), ViewCommands::ZoomIn).show(ui);
    });
}

/// The canvas group: the selected image in the comparison mode, or the empty state.
pub(crate) fn canvas(ui: &mut Ui, app: &mut RePixelApp) {
    let tr = app.tr().clone();
    let state = app.engine().state();
    let Some(id) = state.selected else {
        app.viewport.clear();
        empty_state(ui, app);
        return;
    };
    // Space held shows the original in place of any comparison (the view stays where it is); so does the crop frame,
    // which is drawn over it.
    let cropping = app.viewport.cropping();
    let mode = if app.viewport.holding_original() || cropping { ComparisonMode::Original } else { state.comparison };
    let (picture, crop) = state.image(id).map_or((None, None), |i| (Some(i.picture()), i.crop));
    // A result made from a crop is compared with the same part of the original.
    let made_from = state.image(id).and_then(|i| i.result.as_ref()).map(|r| (r.orientation, r.straighten, r.crop));
    // The fine turn the original is drawn at: the one being dragged on the slider, else the image's own.
    let live = app.viewport.straighten_live(id);
    let level = live.or_else(|| state.image(id).map(|i| i.straighten.degrees())).unwrap_or(0.0);
    let result = app.engine().result(id).zip(state.image(id).and_then(|i| i.result.as_ref()).map(|r| r.job));
    // Modes that show a result say there is none (automation can still set them).
    if mode.needs_result() && result.is_none() {
        let released = state.image(id).and_then(|i| i.result.as_ref()).and_then(|r| r.saved_as.clone().filter(|_| !r.in_memory));
        let hint = match released {
            Some(name) => {
                format!("{} {name}. {}", tr.t("The result was saved as"), tr.t("It was released from memory to make room; enhance again to compare."))
            }
            None => tr.t("Enhance this image to compare it with its original."),
        };
        centered(ui, |ui| {
            let _ = Text::new(tr.t("No enhanced result")).role(TypeRole::Title).show(ui);
            let _ = Text::new(hint).shade(Shade::Muted).show(ui);
        });
        return;
    }
    let Some(loader) = app.loader.as_ref() else {
        centered(ui, |ui| {
            let _ = Text::new(tr.t("Images cannot be shown in this session.")).shade(Shade::Muted).show(ui);
        });
        return;
    };
    if let Some(error) = loader.error(id) {
        let error = error.to_owned();
        centered(ui, |ui| {
            let _ = Text::new(tr.t("This image could not be shown")).role(TypeRole::BodyStrong).show(ui);
            let _ = Text::new(error).shade(Shade::Muted).show(ui);
        });
        return;
    }
    let Some(shown) = loader.shown(id) else {
        centered(ui, |ui| {
            let _ = Spinner::new().label(tr.t("Loading image")).show(ui);
        });
        return;
    };
    let source_image = shown.image.clone();
    let source_revision = shown.revision;
    let (raw, raw_revision, shown_orientation) = (shown.raw.clone(), shown.raw_revision, shown.orientation);
    let source = Layer { label: tr.t("Original"), image: &source_image, revision: source_revision };
    // The original as it is enhanced: turned, levelled and cut as the result beside it was made, or as the image is
    // set to be now. The crop tool shows the whole turned picture instead, levelled over the canvas, to move the frame
    // on.
    let input_now = state.image(id).map(|i| (i.orientation, i.straighten, i.crop));
    let wanted = match (mode, made_from) {
        _ if cropping => None,
        (ComparisonMode::Split | ComparisonMode::SideBySide, Some(made)) if result.is_some() => Some(made),
        _ => input_now,
    };
    let compared = match wanted {
        Some((orientation, straighten, region)) if region.is_some() || orientation != shown_orientation || !straighten.is_level() => {
            app.viewport.prepared_source(id, &raw, raw_revision, (orientation, straighten), region)
        }
        _ => None,
    };
    let source = match &compared {
        Some((part, revision)) => Layer { label: source.label, image: part, revision: *revision },
        None => source,
    };
    // The original alone is drawn levelled over the canvas; a comparison's original is levelled in its pixels.
    let original_alone = matches!((mode, &result), (ComparisonMode::Original, _) | (_, None));
    let scene = match (mode, &result) {
        (ComparisonMode::Original, _) | (_, None) => Scene::Single(source),
        (ComparisonMode::Enhanced, Some((image, job))) => Scene::Single(enhanced(&tr, image, *job)),
        (ComparisonMode::Split, Some((image, job))) => Scene::Split { source, result: enhanced(&tr, image, *job) },
        (ComparisonMode::SideBySide, Some((image, job))) => Scene::SideBySide { source, result: enhanced(&tr, image, *job) },
    };
    app.viewport.show(ui, id, scene);
    if cropping && original_alone && (level != 0.0 || live.is_some()) {
        app.viewport.paint_straightened(ui, id, &source_image, source_revision, level, live.is_some());
    }
    if let (true, Some(picture)) = (cropping, picture) {
        let (change, finish) = app.viewport.crop_frame(ui, picture, crop, &tr.t("Crop frame"));
        if let Some(region) = change {
            app.dispatch(Command::ImageSetCrop { id: Some(id), region });
        }
        match finish {
            Some(true) => finish_crop(app, true),
            Some(false) => finish_crop(app, false),
            None => {}
        }
    }
}

/// Closes the crop frame: `apply` keeps the crop, orientation and straightening as they are now, otherwise the ones
/// the image had before are put back.
fn finish_crop(app: &mut RePixelApp, apply: bool) {
    if let Some(before) = app.viewport.end_crop()
        && !apply
    {
        let id = Some(before.id);
        if let Some(now) = app.engine().state().image(before.id).map(|i| i.orientation).filter(|now| *now != before.orientation) {
            app.dispatch(Command::ImageOrient { id, by: now.inverse().then(before.orientation) });
        }
        app.dispatch(Command::ImageStraighten { id, degrees: before.straighten });
        app.dispatch(Command::ImageSetCrop { id, region: before.crop });
    }
}

/// What image `image` has now, for Cancel to put back.
fn crop_before(image: &ImageEntry) -> CropBefore {
    CropBefore { id: image.id, crop: image.crop, orientation: image.orientation, straighten: image.straighten }
}

/// The result as a canvas layer. Its revision follows the job that made it, so a new result is read anew.
fn enhanced<'a>(tr: &crate::tr::Tr, image: &'a repixel_image_io::DisplayImage, job: repixel_core::JobId) -> Layer<'a> {
    Layer { label: tr.t("Enhanced"), image, revision: RESULT_REVISIONS + job.get() }
}

/// Result revisions start here, far from the loader's, so the two never meet in one texture cache.
const RESULT_REVISIONS: u64 = 1 << 40;

fn empty_state(ui: &mut Ui, app: &mut RePixelApp) {
    let tr = app.tr().clone();
    let can_pick = app.can_pick();
    let mut open = None;
    centered(ui, |ui| {
        let _ = Text::new(tr.t("Open an image to begin")).role(TypeRole::Title).show(ui);
        let _ = Text::new(tr.t("Drop images or a folder anywhere in this window, or open them.")).shade(Shade::Muted).show(ui);
        ui.add_space(ui.spacing().item_spacing.y * 2.0);
        if Button::command(FileCommands::OpenImages).enabled(can_pick).show(ui).clicked() {
            open = Some(false);
        }
        if Button::command(FileCommands::OpenFolder).enabled(can_pick).show(ui).clicked() {
            open = Some(true);
        }
    });
    if let Some(folder) = open {
        app.pick(folder);
    }
}

/// Content centred in the room offered, both ways.
fn centered(ui: &mut Ui, add: impl FnOnce(&mut Ui)) {
    let room = ui.available_rect_before_wrap();
    ui.scope_builder(craft::egui::UiBuilder::new().max_rect(room).layout(craft::egui::Layout::top_down(craft::egui::Align::Center)), |ui| {
        ui.add_space((room.height() * 0.38).max(0.0));
        add(ui);
    });
}

/// The image list: a row per open image with its check box, its thumbnail, its size, and its own settings (the scale
/// and output size it is enhanced at, the model, faces), where it stands and its remove button. Picking a row selects
/// the image; its check box adds it to the selection or takes it out, and the header's check box selects every image.
pub(crate) fn queue(ui: &mut Ui, app: &mut RePixelApp) {
    let tr = app.tr().clone();
    let state = app.engine().state();
    let rows: Vec<QueueRow> = state
        .images
        .iter()
        .map(|image| {
            let settings = image.settings;
            let planned = match (settings.enlarges(), settings.dust, settings.colorize) {
                (true, ..) => tr.t(settings.model.label()),
                (false, DustRemoval::Off, _) => tr.t("Colorize only"),
                (false, _, Colorize::Off) => tr.t("Dust and scratches only"),
                (false, ..) => tr.t("Dust and scratches, colorize"),
            };
            let faces_on = settings.faces.restore;
            let target =
                image.result.as_ref().and_then(|r| repixel_core::Dimensions::new(r.width, r.height).ok()).or_else(|| settings.target_for(image.input()).ok());
            // How many times larger than what is enhanced: the crop, or the whole turned picture.
            let scale = target.map(|t| f64::from(t.width()) / f64::from(image.input().width().max(1)));
            QueueRow {
                id: image.id,
                checked: state.selection.contains(&image.id),
                name: image.file_name(),
                texture: app.loader.as_ref().and_then(|l| l.thumb(image.id)).map(|t| (t.id(), t.size())),
                source: format!("{} px", image.dimensions),
                scale: scale.map(scale_text).unwrap_or_default(),
                output: target.map(|t| format!("{t} px")).unwrap_or_default(),
                model: image.result.as_ref().map_or_else(|| planned.clone(), |r| r.model.clone()),
                faces: match &image.result {
                    Some(r) if r.faces > 0 => format!("{} {}", r.faces, tr.t("restored")),
                    Some(_) => tr.t("None"),
                    None if faces_on => tr.t("On"),
                    None => tr.t("Off"),
                },
                done: image.result.is_some(),
                status: row_status(&tr, image, &state.jobs, app.loader.as_ref().is_some_and(|l| l.error(image.id).is_some())),
            }
        })
        .collect();
    let columns = vec![
        ColumnSpec::new(CHECK, tr.t("Selected"), ColumnWidth::Controls(1.5)).kind(ColumnKind::Toggle(ToggleColumn::default())),
        // The name takes what the other columns leave, so the remove buttons line up at the end edge.
        ColumnSpec::new(NAME, tr.t("Image"), ColumnWidth::fill(1.0)),
        ColumnSpec::new(SOURCE, tr.t("Original size"), ColumnWidth::Content),
        ColumnSpec::new(SCALE, tr.t("Scale"), ColumnWidth::Content),
        ColumnSpec::new(OUTPUT, tr.t("Output size"), ColumnWidth::Content),
        ColumnSpec::new(MODEL, tr.t("Model"), ColumnWidth::Content).at_most(0.25),
        ColumnSpec::new(FACES, tr.t("Faces"), ColumnWidth::Content),
        ColumnSpec::new(STATUS, tr.t("Status"), ColumnWidth::Content),
        ColumnSpec::new(REMOVE, tr.t("Remove"), ColumnWidth::Content),
    ];
    let index_of = |id: ImageId| rows.iter().position(|r| r.id == id);
    let picked: Vec<usize> = state.selection.iter().filter_map(|id| index_of(*id)).collect();
    let at = state.selected.and_then(index_of);
    let mut selection = Selection::new(picked.clone(), at, at);
    let remove: Cell<Option<ImageId>> = Cell::new(None);
    let remove_label = tr.t("Remove");
    let select_label = tr.t("Select {row}");
    // The header's box: checked with every image selected, a dash with some of them.
    let all: Mixed<bool> = match picked.len() {
        n if n > 0 && n == rows.len() => Mixed::Same(true),
        n if n > 1 => Mixed::Mixed,
        _ => Mixed::Same(false),
    };
    let select_all: Cell<Option<bool>> = Cell::new(None);
    let out = Table::<usize>::new(tr.t("Queue"), columns)
        .select(SelectMode::Multi)
        .selection(Bind::bound(&mut selection))
        .header_field(CHECK, Checkbox::new(Bind::given(all)).label(tr.t("Select all images")), |out| select_all.set(out.value().copied()))
        .show_items(ui, &Order(&rows), &mut |key, icx| {
            let Some(row) = rows.get(*key) else { return ListRow::new(String::new()) };
            let mut list_row = ListRow::new(row.name.clone())
                .cells(icx.cells())
                .toggle(ToggleCell::check(CHECK, ToggleState::of(row.checked), select_label.clone()).row_press())
                .cell(SOURCE, row.source.clone())
                .cell(SCALE, row.scale.clone())
                .cell(OUTPUT, row.output.clone())
                .cell(MODEL, row.model.clone())
                .cell(FACES, row.faces.clone())
                .cell(STATUS, row.status.clone());
            if !row.done {
                // Not made yet: what an enhancement would use, in the muted look; the status column says so in words.
                list_row = list_row.cell_muted(SCALE).cell_muted(OUTPUT).cell_muted(MODEL).cell_muted(FACES);
            }
            if let Some((texture, [w, h])) = row.texture {
                let aspect = ThumbAspect::new(w.clamp(1, usize::from(u16::MAX)) as u16, h.clamp(1, usize::from(u16::MAX)) as u16);
                list_row = list_row.thumb_aspect(ThumbSize::Small, aspect, move |cx, rect| {
                    cx.picture(texture, rect, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), 0.0);
                });
            }
            let id = row.id;
            let remove = &remove;
            list_row.cell_field(REMOVE, IconButton::new(IconId::new("trash")).label(format!("{remove_label} {}", row.name)), move |out| {
                if out.clicked() {
                    remove.set(Some(id));
                }
            })
        });

    if let Some(id) = remove.get() {
        app.dispatch(Command::ImageRemove { id });
        return;
    }
    let flips: Vec<ToggleEdit<usize>> = out
        .events
        .iter()
        .filter_map(|event| match event {
            CollectionEvent::Toggle(edit) => match SweepApply::default().feed(edit) {
                Some(SweepStep::Flip(flip)) if flip.column == CHECK => Some(flip),
                _ => None,
            },
            _ => None,
        })
        .collect();
    if let Some(command) = checks_command(&rows, state.selected, select_all.get(), &flips) {
        app.dispatch(command);
        return;
    }
    // Clicks, Shift and Cmd (Ctrl) clicks and the arrow keys change the selection; the engine keeps it. A selection
    // emptied by a click keeps the one there was.
    let mut now = selection.items.clone();
    now.sort_unstable();
    let mut before = picked;
    before.sort_unstable();
    if !now.is_empty() && (now != before || selection.lead != at) {
        let ids = now.iter().filter_map(|k| rows.get(*k).map(|r| r.id)).collect();
        let lead = selection.lead.and_then(|k| rows.get(k)).map(|r| r.id);
        app.dispatch(Command::ImageSelectMany { ids, lead });
    }
}

/// The selection the check boxes ask for: the header's box selects every image (checked) or only the one shown
/// (cleared); a row's box adds its image (with Shift, every image from the one shown to it) or takes it out. The last
/// selected image stays selected, and the one shown moves to the nearest selected image when its box is cleared.
fn checks_command(rows: &[QueueRow], lead: Option<ImageId>, select_all: Option<bool>, flips: &[ToggleEdit<usize>]) -> Option<Command> {
    let mut picked: Vec<bool> = rows.iter().map(|r| r.checked).collect();
    let mut lead = lead.and_then(|id| rows.iter().position(|r| r.id == id));
    match select_all {
        Some(true) => picked.fill(true),
        Some(false) => {
            picked.fill(false);
            if let Some(at) = lead.or_else(|| rows.iter().position(|r| r.checked)) {
                picked[at] = true;
            }
        }
        None if flips.is_empty() => return None,
        None => {}
    }
    for flip in flips {
        let at = flip.key;
        if at >= picked.len() {
            continue;
        }
        if flip.on {
            let from = if flip.mods.shift { lead.unwrap_or(at) } else { at };
            picked[from.min(at)..=from.max(at)].fill(true);
            lead = Some(at);
        } else if picked.iter().filter(|p| **p).count() > 1 {
            picked[at] = false;
            if lead == Some(at) {
                let after = (at..picked.len()).find(|i| picked[*i]);
                lead = after.or_else(|| (0..at).rev().find(|i| picked[*i]));
            }
        }
    }
    let ids: Vec<ImageId> = rows.iter().zip(&picked).filter(|(_, p)| **p).map(|(r, _)| r.id).collect();
    let lead = lead.and_then(|at| rows.get(at)).map(|r| r.id);
    (!ids.is_empty()).then_some(Command::ImageSelectMany { ids, lead })
}

/// The export window, opened by Export: the format (and the JPEG quality), the name suffix, the folder and what to keep
/// of the originals (file dates, the photo's information, its place) for the selected images' results, then Export or
/// Cancel. The choices are saved only when the person exports.
pub(crate) fn export_window(ui: &mut Ui, app: &mut RePixelApp) {
    let Some(mut window) = app.export_window.take() else { return };
    let tr = app.tr().clone();
    let (selected, with_results) = app.selection_counts();
    let count = if with_results > 0 { with_results } else { selected.max(1) };
    let can_export = app.command_enabled(EnhanceCommands::Export);
    let can_choose = app.can_pick();
    let shown_name = app.engine().state().selected_image().map(ImageEntry::file_name);
    let mut spec_of = app.settings().clone();
    let buttons = [FooterButton::new(tr.t("Export"), DialogRole::Accept).enabled(can_export), FooterButton::new(tr.t("Cancel"), DialogRole::Cancel)];
    let mut open = true;
    let mut choose = false;
    let title = count_label(&tr, count, "Export 1 image", "Export {} images");
    let out = Dialog::new(title).opened(Bind::bound(&mut open)).buttons(buttons).show(ui, |ui, _| {
        let ExportWindow { prefs, quality } = &mut window;
        let formats = [Entry::new("png", "PNG".to_owned()), Entry::new("jpeg", "JPEG".to_owned())];
        let format = if prefs.format == "jpeg" { "jpeg" } else { "png" };
        Field::new(tr.t("Format")).show(ui, |ui, _| {
            if let Some(chosen) = Segmented::new(tr.t("Format"), Bind::given(format), &formats).show(ui).events.committed().copied() {
                prefs.format = chosen.to_owned();
            }
        });
        if format == "jpeg" {
            Field::new(tr.t("Quality")).show(ui, |ui, _| {
                let out = NumberField::new(tr.t("Quality"), Bind::bound(quality)).range(1.0..=100.0).show(ui);
                if let Some(q) = out.edit.events.committed().copied().flatten() {
                    prefs.quality = (q.round() as i64).clamp(1, 100);
                }
            });
        }
        Field::new(tr.t("Suffix")).show(ui, |ui, _| {
            let _ = TextField::new(tr.t("Suffix"), Bind::bound(&mut prefs.suffix)).show(ui);
        });
        // The name the shown image's result takes, with the fallbacks an export uses.
        spec_of.export = prefs.clone();
        let spec = spec_of.export_spec();
        if let Some(stem) = shown_name.as_deref().and_then(|n| std::path::Path::new(n).file_stem()).map(|s| s.to_string_lossy().into_owned()) {
            let _ = Text::new(format!("{stem}{}.{}", spec.suffix, spec.format.extension())).shade(Shade::Muted).show(ui);
        }
        Field::new(tr.t("Folder")).show(ui, |ui, _| {
            let shown = match prefs.folder.trim() {
                "" => tr.t("Beside each original"),
                folder => std::path::Path::new(folder).file_name().map_or_else(|| folder.to_owned(), |n| n.to_string_lossy().into_owned()),
            };
            let _ = Text::new(shown).show(ui);
        });
        let _ = Row::new().show(ui, |ui, _| {
            if Button::new(tr.t("Choose Folder…")).enabled(can_choose).show(ui).clicked() {
                choose = true;
            }
            if !prefs.folder.trim().is_empty() && Button::new(tr.t("Save Beside Originals")).show(ui).clicked() {
                prefs.folder.clear();
            }
        });
        let keep = |ui: &mut Ui, (label, help): (&str, &str), on: &mut bool| {
            let _ = Checkbox::new(Bind::bound(on)).label(tr.t(label)).tooltip(tr.t(help)).show(ui);
        };
        keep(ui, crate::settings::KEEP_FILE_DATE, &mut prefs.keep_file_date);
        keep(ui, crate::settings::KEEP_PHOTO_INFO, &mut prefs.keep_photo_info);
        if prefs.keep_photo_info {
            keep(ui, crate::settings::KEEP_LOCATION, &mut prefs.keep_location);
        }
    });
    if out.picked == Some(0) && can_export {
        app.export_with(window.prefs);
        return;
    }
    if out.closed.is_none() && open {
        app.export_window = Some(window);
        if choose {
            // The folder picked lands in the window (`take_picks`).
            app.run_command(&EnhanceCommands::ChooseExportFolder.into());
        }
    }
}

/// What a finished export could not keep, as the panel and the status bar say it.
pub(crate) fn export_note(tr: &crate::tr::Tr, warning: &str) -> String {
    format!("{} {}", tr.t("Note:"), tr.t(warning))
}

/// `one` for a count of one, otherwise `many` with the count in place of `{}`: "Export 1 image", "Export 3 images".
fn count_label(tr: &crate::tr::Tr, count: usize, one: &str, many: &str) -> String {
    if count == 1 { tr.t(one) } else { tr.t(many).replace("{}", &count.to_string()) }
}

/// How far the Enhance button sits from the viewport's corner, in points.
const CORNER_INSET: f32 = 14.0;

/// Enhance for the selected images, in the viewport's bottom-right corner: "Enhance this image", "Enhance 3 images";
/// Stop Enhancing while one of them is being enhanced.
fn enhance_button(ui: &mut Ui, app: &mut RePixelApp, viewport: Rect) {
    let tr = app.tr().clone();
    let state = app.engine().state();
    let count = state.selection.len();
    if count == 0 {
        return;
    }
    let enhancing = state.selection.iter().any(|id| state.active_job(*id, JobKind::Enhance).is_some());
    let (can_run, can_cancel) = (app.command_enabled(EnhanceCommands::Run), app.command_enabled(EnhanceCommands::Cancel));
    let mut clicked = None;
    ui.scope_builder(UiBuilder::new().max_rect(viewport.shrink(CORNER_INSET)).layout(Layout::bottom_up(Align::Max)), |ui| {
        if enhancing {
            if Button::command(EnhanceCommands::Cancel).enabled(can_cancel).show(ui).clicked() {
                clicked = Some(EnhanceCommands::Cancel);
            }
        } else if Button::new(count_label(&tr, count, "Enhance this image", "Enhance {} images")).variant(Variant::PRIMARY).enabled(can_run).show(ui).clicked()
        {
            clicked = Some(EnhanceCommands::Run);
        }
    });
    if let Some(command) = clicked {
        app.run_command(&command.into());
    }
}

/// A scale factor as the list shows it: "4×", "2.5×".
fn scale_text(factor: f64) -> String {
    if (factor - factor.round()).abs() < 0.005 { format!("{:.0}\u{d7}", factor) } else { format!("{factor:.2}\u{d7}") }
}

struct QueueRow {
    id: ImageId,
    /// The image is in the selection.
    checked: bool,
    name: String,
    texture: Option<(craft::egui::TextureId, [usize; 2])>,
    source: String,
    scale: String,
    output: String,
    model: String,
    faces: String,
    done: bool,
    status: String,
}

/// Where an image stands, in words: waiting, the tile count while enhancing, saving, done, saved (with a note when
/// something was not kept), or failed.
fn row_status(tr: &crate::tr::Tr, image: &ImageEntry, jobs: &[JobEntry], undecodable: bool) -> String {
    let mine: Vec<&JobEntry> = jobs.iter().filter(|j| j.image == Some(image.id)).collect();
    if let Some(job) = mine.iter().rev().find(|j| !j.state.is_final()) {
        return match (job.kind, &job.state) {
            (JobKind::Enhance, JobState::Running { done, total }) if *total > 0 => format!("{} {}/{total}", tr.t("Tile"), (*done).min(*total)),
            (JobKind::Enhance, JobState::Running { .. }) => tr.t("Working"),
            (JobKind::Enhance, _) => tr.t("Waiting"),
            (JobKind::Export, _) => tr.t("Saving"),
            (JobKind::Download, _) => String::new(),
        };
    }
    let last = |kind: JobKind| mine.iter().rev().find(|j| j.kind == kind);
    if let Some(JobEntry { state: JobState::Failed { .. }, .. }) = last(JobKind::Enhance).copied() {
        return tr.t("Failed");
    }
    let Some(result) = image.result.as_ref() else {
        return if undecodable { tr.t("Cannot be read") } else { tr.t("Not enhanced") };
    };
    if let Some(JobEntry { state: JobState::Failed { .. }, .. }) = last(JobKind::Export).copied() {
        return tr.t("Not saved");
    }
    if result.saved_as.is_none() {
        return tr.t("Done");
    }
    // What was not kept is said at the panel's foot, once the image is selected.
    if last(JobKind::Export).is_some_and(|job| !job.warnings.is_empty()) { tr.t("Saved, with a note") } else { tr.t("Saved") }
}

struct Order<'a>(&'a [QueueRow]);

impl DisplayOrder<usize> for Order<'_> {
    fn len(&self) -> usize {
        self.0.len()
    }

    fn key(&self, at: usize) -> usize {
        at
    }

    fn index_of(&self, key: &usize) -> Option<usize> {
        (*key < self.0.len()).then_some(*key)
    }

    fn text(&self, at: usize) -> Option<Cow<'_, str>> {
        self.0.get(at).map(|item| Cow::Borrowed(item.name.as_str()))
    }
}

impl ItemSource<usize> for Order<'_> {
    fn toggled(&self, at: usize, column: &ColumnKey) -> bool {
        *column == CHECK && self.0.get(at).is_some_and(|row| row.checked)
    }
}

/// The scale control's entry for a size in pixels (any request other than one of [`FACTORS`]).
const CUSTOM: u32 = 0;

/// The real-detail control's entries besides the shrinks 2, 3 and 4.
const DETAIL_AUTO: u32 = 0;
const DETAIL_FULL: u32 = 1;

/// What the Enhancement panel's fields hold between passes. A field writes its draft into its value as it is typed,
/// so each value lives here and is reset only when what it shows changes underneath (another image, a new size, a
/// setting changed in Preferences).
#[derive(Default)]
pub(crate) struct Drafts {
    width: Option<f64>,
    height: Option<f64>,
    size_of: Option<repixel_core::Dimensions>,
    face_strength: Option<f64>,
    face_strength_of: Option<u8>,
    sharpen: Option<f64>,
    sharpen_of: Option<u8>,
    denoise: Option<f64>,
    denoise_of: Option<u8>,
    denoise_visible: bool,
    compression: Option<f64>,
    compression_of: Option<u8>,
    /// The fine-detail strength on its slider, and the level it shows.
    creativity: Option<f64>,
    creativity_of: Option<u8>,
    color_strength: Option<f64>,
    color_strength_of: Option<u8>,
    /// The crop's left, top, width and height, and the image size and crop they show.
    crop: [Option<f64>; 4],
    crop_of: Option<(repixel_core::Dimensions, Option<Region>)>,
    /// The crop ratio's two sides, and the ratio they show.
    ratio: [Option<f64>; 2],
    ratio_of: Option<Option<CropRatio>>,
    /// The straighten slider's angle in degrees, the angle field's, and the image's straightening they last showed.
    straighten: f64,
    straighten_typed: Option<f64>,
    straighten_of: Option<Straighten>,
}

impl Drafts {
    /// Shows `crop` of a `picture` image in the crop fields (the whole image when there is none).
    fn sync_crop(&mut self, picture: Option<repixel_core::Dimensions>, crop: Option<Region>) {
        let shows = picture.map(|p| (p, crop));
        if self.crop_of != shows {
            self.crop_of = shows;
            self.crop = match picture {
                Some(p) => {
                    let f = crate::crop::frame_of(crop, p);
                    [Some(f.x0), Some(f.y0), Some(f.width()), Some(f.height())]
                }
                None => [None; 4],
            };
        }
    }

    /// Shows `level` on the straighten slider, unless the slider is away from it in a drag of its own.
    fn sync_straighten(&mut self, level: Straighten) {
        if self.straighten_of != Some(level) {
            self.straighten_of = Some(level);
            self.straighten = level.degrees();
            self.straighten_typed = Some(level.degrees());
        }
    }

    /// Shows `ratio` in the ratio fields.
    fn sync_ratio(&mut self, ratio: Option<CropRatio>) {
        if self.ratio_of != Some(ratio) {
            self.ratio_of = Some(ratio);
            self.ratio = ratio.map_or([None; 2], |r| [Some(f64::from(r.width())), Some(f64::from(r.height()))]);
        }
    }

    fn sync(&mut self, target: Option<repixel_core::Dimensions>, levels: Levels) {
        let Levels { face_strength, sharpen, denoise, compression, creativity, color_strength } = levels;
        if self.color_strength_of != Some(color_strength) {
            self.color_strength_of = Some(color_strength);
            self.color_strength = Some(f64::from(color_strength));
        }
        if self.creativity_of != Some(creativity) {
            self.creativity_of = Some(creativity);
            self.creativity = Some(f64::from(creativity));
        }
        if self.compression_of != Some(compression) {
            self.compression_of = Some(compression);
            self.compression = Some(f64::from(compression));
        }
        if self.denoise_of != Some(denoise) {
            self.denoise_of = Some(denoise);
            self.denoise = Some(f64::from(denoise));
        }
        if self.sharpen_of != Some(sharpen) {
            self.sharpen_of = Some(sharpen);
            self.sharpen = Some(f64::from(sharpen));
        }
        if self.face_strength_of != Some(face_strength) {
            self.face_strength_of = Some(face_strength);
            self.face_strength = Some(f64::from(face_strength));
        }
        if self.size_of != target {
            self.size_of = target;
            self.width = target.map(|t| f64::from(t.width()));
            self.height = target.map(|t| f64::from(t.height()));
        }
    }
}

/// A model as the AI Model section shows it.
struct ModelRow {
    model: UpscaleModel,
    /// The model that runs for it now (the faster photo model when Preferences chose it).
    runs: UpscaleModel,
    ready: bool,
    /// Its download, and what it fetches, in bytes.
    download: DownloadModel,
    bytes: Option<u64>,
    /// Its latest download job.
    job: Option<JobEntry>,
}

/// Why a model's last download failed, when it did.
fn download_failure(ui: &mut Ui, tr: &crate::tr::Tr, job: Option<&JobEntry>) {
    if let Some(JobEntry { state: JobState::Failed { message }, .. }) = job {
        let _ = Text::new(format!("{} {message}", tr.t("Download failed:"))).show(ui);
    }
}

/// A download's progress bar and how far it has got: "Downloading GFPGAN v1.4 · 120 MB / 349 MB".
fn download_progress(ui: &mut Ui, tr: &crate::tr::Tr, job: &JobEntry) {
    let _ = match job.state.fraction() {
        Some(f) => Progress::new(f).show(ui),
        None => Progress::indeterminate().show(ui),
    };
    let line = match job.state {
        // Downloads count KiB.
        JobState::Running { done, total } if total > 0 => format!(
            "{} {} \u{b7} {} / {}",
            tr.t("Downloading"),
            job.name,
            crate::app::size_text(u64::from(done) * 1024),
            crate::app::size_text(u64::from(total) * 1024)
        ),
        _ => format!("{} {}", tr.t("Downloading"), job.name),
    };
    let _ = Text::new(line).shade(Shade::Muted).show(ui);
}

/// The slider levels the drafts follow: in percent, and the fine-detail strength from 0 to 8.
struct Levels {
    face_strength: u8,
    sharpen: u8,
    denoise: u8,
    compression: u8,
    creativity: u8,
    color_strength: u8,
}

/// What the settings column asks of the app after it is drawn.
#[derive(Default)]
struct PanelEdits {
    model: Option<UpscaleModel>,
    detail: Option<u32>,
    factor: Option<u32>,
    width: Option<u32>,
    height: Option<u32>,
    commands: Vec<EnhanceCommands>,
    faces: Option<FaceRestore>,
    sharpen: Option<u8>,
    denoise: Option<u8>,
    compression: Option<u8>,
    dust: Option<DustRemoval>,
    colorize: Option<Colorize>,
    color_strength: Option<u8>,
    creativity: Option<u8>,
    apply_to_all: bool,
    download: Option<DownloadModel>,
    /// The dust and color model's download, asked for to colorize (`true`) or to remove dust.
    dust_download: Option<bool>,
    /// The crop to set (`Some(None)` removes it).
    crop: Option<Option<Region>>,
    /// The crop frame opened.
    start_crop: bool,
}

/// The settings column at the end edge: the navigator over the selected image, then a panel whose body scrolls (the
/// image's size and output size, the model, size, faces, adjustments and the image's facts) with Export pinned at its
/// foot; Export opens the export window.
fn side(ui: &mut Ui, app: &mut RePixelApp) {
    navigator(ui, app);
    match app.engine().state().selected_image().map(|i| (i.id, i.picture(), i.crop)) {
        Some((id, picture, crop)) if app.viewport.cropping() => crop_settings(ui, app, id, picture, crop),
        _ => {
            app.viewport.set_straighten_live(None);
            settings(ui, app);
        }
    }
}

/// How a picture lies, in a few words for the Rotate section.
fn turned_words(o: Orientation) -> &'static str {
    match (o.mirrored(), o.turns()) {
        (false, 1) => "turned right",
        (false, 2) => "upside down",
        (false, 3) => "turned left",
        (true, 0) => "mirrored",
        (true, 1) => "mirrored and turned right",
        (true, 2) => "flipped",
        (true, 3) => "mirrored and turned left",
        _ => "as taken",
    }
}

/// The shapes offered as cards between Free and Original and Custom: a plain name, the ratio, and what it is for.
const SHAPES: [(&str, u32, u32, &str); 6] = [
    ("Square", 1, 1, "Profile pictures and square posts"),
    ("Portrait", 4, 5, "Tall posts and prints"),
    ("Phone", 9, 16, "Phone screens, stories and short videos"),
    ("Photo", 3, 2, "The shape most cameras take"),
    ("Classic", 4, 3, "Tablets, older screens and phone cameras"),
    ("Wide", 16, 9, "TVs, laptops and video"),
];
/// The cards' places: Free, Original, the offered shapes from `CARD_FIRST`, then Custom.
const CARD_FREE: usize = 0;
const CARD_ORIGINAL: usize = 1;
const CARD_FIRST: usize = 2;
const CARD_CUSTOM: usize = CARD_FIRST + SHAPES.len();

/// What the crop panel asks of the app after it is drawn.
#[derive(Default)]
struct CropEdits {
    shape: Option<CropShape>,
    /// The frame fitted to the new shape's proportions.
    fit: bool,
    crop: Option<Option<Region>>,
    /// Closed: `Some(true)` keeps the crop, `Some(false)` puts back the one from before.
    finish: Option<bool>,
    /// The picture turned or mirrored further.
    orient: Option<Orientation>,
    /// The fine turn set, in degrees.
    straighten: Option<f64>,
}

/// A number field with its short `letter` inside it, named `name` in full, filling its share of a row.
fn lettered(
    ui: &mut Ui,
    tr: &crate::tr::Tr,
    name: &str,
    letter: &str,
    value: &mut Option<f64>,
    range: std::ops::RangeInclusive<f64>,
    unit: Option<&'static str>,
) -> bool {
    let side = SideLabel::new().kind(LabelKind::Glyph(GlyphLabel::text(tr.t(letter)))).scrub(true);
    let mut committed = false;
    Field::new(tr.t(name)).side(side).layout(FieldLayout::Inside).show(ui, |ui, _| {
        let field = NumberField::new(tr.t(name), Bind::bound(value)).range(range.clone()).step(1.0).sizing(Sizing::FillWidth);
        let out = match unit {
            Some(unit) => field.unit(unit),
            None => field,
        }
        .show(ui);
        committed = out.edit.events.committed().is_some();
    });
    committed
}

/// The crop panel, in place of the settings while the crop frame is shown over image `id` (a `picture` picture, crop
/// `crop`): cards of the shapes the frame can keep, each the picture cut to it (a shape of one's own typed as its two
/// sides), a button that turns the shape, the crop's size and what it enlarges to, its place and size in pixels, then
/// Cancel and Apply.
fn crop_settings(ui: &mut Ui, app: &mut RePixelApp, id: ImageId, picture: repixel_core::Dimensions, crop: Option<Region>) {
    let tr = app.tr().clone();
    let (orientation, straighten) = app.engine().state().image(id).map(|i| (i.orientation, i.straighten)).unwrap_or_default();
    if let Some(now) = app.engine().state().image(id).map(crop_before) {
        app.viewport.crop_follows(now);
    }
    let shape = app.viewport.crop_shape();
    let opened = app.viewport.crop_opened();
    let ratio = shape.ratio(picture);
    let enlarged = app.engine().state().image(id).and_then(|i| i.settings.target_for(i.input()).ok());
    let thumb = app.loader.as_ref().and_then(|l| l.thumb(id)).map(|t| (t.id(), t.size_vec2()));
    let mut drafts = std::mem::take(&mut app.drafts);
    drafts.sync_crop(Some(picture), crop);
    drafts.sync_ratio(ratio);
    drafts.sync_straighten(straighten);
    let mut edits = CropEdits::default();
    let size = crop.map_or(picture, Region::size);
    // The offered shape the frame keeps, upright or turned.
    // A card of exactly that shape first (16:9 is Wide), else one it is the turn of (16:9 is Phone laid down only when no
    // card is 16:9).
    let offered = |r: CropRatio| {
        let exact = SHAPES.iter().position(|&(_, w, h, _)| (w, h) == (r.width(), r.height()));
        exact.or_else(|| SHAPES.iter().position(|&(_, w, h, _)| (h, w) == (r.width(), r.height())))
    };
    let lit = match shape {
        CropShape::Free => CARD_FREE,
        CropShape::Original => CARD_ORIGINAL,
        CropShape::Ratio(r) => offered(r).map_or(CARD_CUSTOM, |i| CARD_FIRST + i),
        CropShape::Custom(_) => CARD_CUSTOM,
    };
    let own = f64::from(picture.width()) / f64::from(picture.height());
    let mut cards = vec![
        shape_cards::Card {
            name: tr.t("Free"),
            detail: tr.t("Any shape"),
            tip: tr.t("Drag the frame to any shape"),
            look: shape_cards::Look::Free,
            selected: lit == CARD_FREE,
        },
        shape_cards::Card {
            name: tr.t("Original"),
            detail: tr.t("As taken"),
            tip: tr.t("Keeps the picture's own shape"),
            look: shape_cards::Look::Ratio(own),
            selected: lit == CARD_ORIGINAL,
        },
    ];
    for (i, &(name, w, h, tip)) in SHAPES.iter().enumerate() {
        let selected = lit == CARD_FIRST + i;
        // The lit card shows the shape as the frame keeps it, turned or not.
        let (w, h) = match ratio {
            Some(r) if selected => (r.width(), r.height()),
            _ => (w, h),
        };
        let look = shape_cards::Look::Ratio(f64::from(w) / f64::from(h));
        cards.push(shape_cards::Card { name: tr.t(name), detail: format!("{w}:{h}"), tip: tr.t(tip), look, selected });
    }
    let custom = match shape {
        CropShape::Custom(r) => Some(r),
        _ => None,
    };
    cards.push(shape_cards::Card {
        name: tr.t("Custom"),
        detail: custom.map_or_else(|| tr.t("Your own"), |r| r.to_string()),
        tip: tr.t("Type the width and height of a shape of your own"),
        look: shape_cards::Look::Custom(custom.map(CropRatio::value)),
        selected: lit == CARD_CUSTOM,
    });
    // Free, Square and Original-as-is have nothing to turn.
    let turnable = ratio.is_some_and(|r| r.width() != r.height());
    let help = tr.t("Pick a shape for the frame: each card shows your picture cut to it. Free lets you drag any shape (Shift keeps the frame's own), Original keeps the picture's, and Custom takes a width and height of your own. The turn button stands a shape upright or lays it down.\nOn the picture, drag an edge or corner to resize the frame (Option: about its centre), drag inside it to move it, or drag outside it to draw a new one. Once the frame has focus, the arrow keys move it (Shift: ten pixels), Enter applies and Escape cancels.");

    // Its own ids, so its sections keep their own open state, apart from the settings panel's.
    let _ = Panel::new(tr.t("Crop"))
        .id_salt("repixel-crop-panel")
        .footer(|ui, _| {
            // Cancel and Apply share the width.
            let _ = Row::new().fill_width().show(ui, |ui, _| {
                if Button::new(tr.t("Cancel")).sizing(Sizing::Fill).show(ui).clicked() {
                    edits.finish = Some(false);
                }
                if Button::new(tr.t("Apply")).variant(Variant::PRIMARY).sizing(Sizing::Fill).show(ui).clicked() {
                    edits.finish = Some(true);
                }
            });
        })
        .show(ui, |ui, _| {
            // The header's buttons, read after the section: their closure lives beside the body's, which edits too.
            let (reset_clicked, turn_clicked) = (Cell::new(false), Cell::new(false));
            let _ = Section::new(tr.t("Shape"))
                .id_salt(("repixel-crop-shape", opened))
                .initially_open(true)
                .controls(|ui, _| {
                    // Shows the way the shape would lie once swapped.
                    let upright = ratio.is_some_and(|r| r.width() < r.height());
                    let turn = IconButton::new(IconId::new(if upright { "orientation_landscape" } else { "orientation_portrait" }))
                        .label(tr.t("Swap width and height"))
                        .tooltip(tr.t(if upright { "Swap width and height: lay the shape down" } else { "Swap width and height: stand the shape upright" }))
                        .enabled(turnable)
                        .show(ui);
                    if turn.clicked() {
                        turn_clicked.set(true);
                    }
                    let reset = IconButton::new(IconId::new("reset"))
                        .label(tr.t("Reset crop"))
                        .tooltip(tr.t("Reset: the frame covers the whole picture, any shape"))
                        .enabled(crop.is_some() || shape != CropShape::Free)
                        .show(ui);
                    if reset.clicked() {
                        reset_clicked.set(true);
                    }
                    about(ui, &tr, "Crop", &help);
                })
                .show(ui, |ui, _| {
                    if let Some(picked) = shape_cards::show(ui, "repixel-crop-shapes", &cards, thumb) {
                        let next = match picked {
                            CARD_FREE => Some(CropShape::Free),
                            CARD_ORIGINAL => Some(CropShape::Original),
                            // Custom starts from the shape the frame keeps, or the frame's own.
                            CARD_CUSTOM => ratio.or_else(|| CropRatio::of(size)).or_else(|| CropRatio::new(1, 1).ok()).map(CropShape::Custom),
                            i => SHAPES.get(i - CARD_FIRST).and_then(|&(_, w, h, _)| CropRatio::new(w, h).ok()).map(CropShape::Ratio),
                        };
                        if let Some(next) = next.filter(|n| *n != shape) {
                            edits.fit = !matches!(next, CropShape::Free | CropShape::Custom(_));
                            edits.shape = Some(next);
                        }
                    }
                    if custom.is_some() {
                        // The shape of one's own: its two sides.
                        let _ = Row::new().fill_width().show(ui, |ui, _| {
                            let range = 1.0..=f64::from(repixel_core::MAX_RATIO_SIDE);
                            let mut typed = lettered(ui, &tr, "Shape width", "W", &mut drafts.ratio[0], range.clone(), None);
                            typed |= lettered(ui, &tr, "Shape height", "H", &mut drafts.ratio[1], range, None);
                            if typed
                                && let [Some(w), Some(h)] = drafts.ratio
                                && let Ok(typed) = CropRatio::new(w.round() as u32, h.round() as u32)
                            {
                                edits.shape = Some(CropShape::Custom(typed));
                                edits.fit = true;
                            }
                        });
                    }
                });
            if turn_clicked.get()
                && let Some(r) = ratio
            {
                edits.shape = Some(match shape {
                    CropShape::Ratio(_) => CropShape::Ratio(r.swapped()),
                    _ => CropShape::Custom(r.swapped()),
                });
                edits.fit = true;
            }
            if reset_clicked.get() {
                edits.crop = Some(None);
                edits.shape = Some(CropShape::Free);
            }

            // Rotate and the crop's numbers start closed, so the shapes have the room; they open on a click.
            let _ = Section::new(tr.t("Rotate")).id_salt(("repixel-crop-rotate", opened)).initially_open(false).show(ui, |ui, _| {
                // Two to a row: the turns, then the mirrors.
                let rows = [
                    [
                        ("Rotate left", "rotate_ccw", "Turn the picture a quarter to the left", Orientation::LEFT),
                        ("Rotate right", "rotate_cw", "Turn the picture a quarter to the right", Orientation::RIGHT),
                    ],
                    [
                        ("Mirror", "swap_horizontal", "Swap the picture's left and right", Orientation::FLIP_HORIZONTAL),
                        ("Flip", "swap_vertical", "Turn the picture upside down as in a mirror", Orientation::FLIP_VERTICAL),
                    ],
                ];
                for row in rows {
                    let _ = Row::new().fill_width().show(ui, |ui, _| {
                        for (name, icon, tip, by) in row {
                            if Button::new(tr.t(name)).icon(IconId::new(icon)).tooltip(tr.t(tip)).sizing(Sizing::Fill).show(ui).clicked() {
                                edits.orient = Some(by);
                            }
                        }
                    });
                }
                if !orientation.is_identity() {
                    let _ = Text::new(format!("{} {}", tr.t("Now"), tr.t(turned_words(orientation)))).shade(Shade::Muted).show(ui);
                }
                // Straighten: a fine turn either way from level, on a slider centred on 0; the buttons beside it and
                // the arrow keys move it a tenth of a degree, the field takes an exact angle.
                let _ = Row::new().fill_width().align(RowAlign::SpaceBetween).show(ui, |ui, _| {
                    let _ = Text::new(tr.t("Straighten")).role(TypeRole::BodyStrong).show(ui);
                    let _ = Row::new().show(ui, |ui, _| {
                        let out = NumberField::new(tr.t("Straighten angle"), Bind::bound(&mut drafts.straighten_typed))
                            .range(-MAX_STRAIGHTEN..=MAX_STRAIGHTEN)
                            .step(0.1)
                            .unit("\u{b0}")
                            .show(ui);
                        if let Some(Some(degrees)) = out.edit.events.committed().copied() {
                            edits.straighten = Some(degrees);
                        }
                        let level = IconButton::new(IconId::new("reset"))
                            .label(tr.t("Level"))
                            .tooltip(tr.t("Level: no fine turn"))
                            .enabled(!straighten.is_level())
                            .show(ui);
                        if level.clicked() {
                            edits.straighten = Some(0.0);
                        }
                    });
                });
                let _ = Row::new().fill_width().show(ui, |ui, _| {
                    let nudge = |ui: &mut Ui, icon: &'static str, name: &str| {
                        IconButton::new(IconId::new(icon)).label(tr.t(name)).tooltip(tr.t(name)).show(ui).clicked()
                    };
                    if nudge(ui, "rotate_ccw", "Tilt left a tenth of a degree") {
                        edits.straighten = Some(straighten.degrees() - 0.1);
                    }
                    let shown = format!("{:+.1}\u{b0}", drafts.straighten);
                    let out = Slider::new(Bind::bound(&mut drafts.straighten), -MAX_STRAIGHTEN..=MAX_STRAIGHTEN)
                        .label(tr.t("Straighten"))
                        .step(0.1)
                        .marks_labelled([(-MAX_STRAIGHTEN, "-45\u{b0}"), (0.0, "0\u{b0}"), (MAX_STRAIGHTEN, "45\u{b0}")])
                        .ticks(6)
                        .value_text(shown)
                        .sizing(Sizing::Fill)
                        .show(ui);
                    if let Some(&degrees) = out.events.committed() {
                        edits.straighten = Some(degrees);
                    }
                    if nudge(ui, "rotate_cw", "Tilt right a tenth of a degree") {
                        edits.straighten = Some(straighten.degrees() + 0.1);
                    }
                });
            });

            let _ = Section::new(tr.t("Crop size")).id_salt(("repixel-crop-size", opened)).initially_open(false).show(ui, |ui, _| {
                let _ = Text::new(format!("{size} px")).role(TypeRole::Title).show(ui);
                if let Some(enlarged) = enlarged {
                    let _ = Text::new(format!("{} {enlarged} px", tr.t("Enlarges to"))).shade(Shade::Muted).show(ui);
                }
                // The frame's place and size in pixels, two to a row.
                let mut committed = false;
                let rows = [
                    [("Crop left", "X", 0.0, picture.width() - 1), ("Crop top", "Y", 0.0, picture.height() - 1)],
                    [("Crop width", "W", 1.0, picture.width()), ("Crop height", "H", 1.0, picture.height())],
                ];
                for (row, pair) in rows.into_iter().enumerate() {
                    let _ = Row::new().fill_width().show(ui, |ui, _| {
                        for (col, (name, letter, min, max)) in pair.into_iter().enumerate() {
                            committed |= lettered(ui, &tr, name, letter, &mut drafts.crop[row * 2 + col], min..=f64::from(max), Some("px"));
                        }
                    });
                }
                if committed && let [Some(x), Some(y), Some(w), Some(h)] = drafts.crop {
                    let frame = craft::behavior::kurbo::Rect::new(x, y, x + w, y + h).intersect(crate::crop::whole(picture));
                    edits.crop = Some(crate::crop::region_of(frame, picture));
                    // Numbers typed in pixels set the proportions too.
                    edits.shape = Some(CropShape::Free);
                }
            });
        });
    app.drafts = drafts;

    // The picture is drawn at the slider's angle while a drag on it has not set it yet.
    let dragging = edits.straighten.is_none() && (app.drafts.straighten - straighten.degrees()).abs() > 1e-9;
    app.viewport.set_straighten_live(dragging.then_some((id, app.drafts.straighten)));
    if let Some(degrees) = edits.straighten.and_then(|d| Straighten::new(d.clamp(-MAX_STRAIGHTEN, MAX_STRAIGHTEN)).ok()) {
        app.dispatch(Command::ImageStraighten { id: Some(id), degrees });
    }
    if let Some(by) = edits.orient {
        app.dispatch(Command::ImageOrient { id: Some(id), by });
        // The crop turned with the picture, so a shape it keeps now lies the other way too.
        if by.turns() % 2 == 1 {
            let turned = match shape {
                CropShape::Ratio(r) => CropShape::Ratio(r.swapped()),
                CropShape::Custom(r) => CropShape::Custom(r.swapped()),
                other => other,
            };
            app.viewport.set_crop_shape(turned);
        }
    }
    if let Some(shape) = edits.shape {
        app.viewport.set_crop_shape(shape);
    }
    if let Some(region) = edits.crop {
        app.dispatch(Command::ImageSetCrop { id: Some(id), region });
    }
    if let (true, Some(shape)) = (edits.fit, edits.shape) {
        match shape.ratio(picture) {
            Some(ratio) => app.dispatch(Command::ImageFitCrop { id: Some(id), ratio }),
            // The picture's own proportions too fine for a ratio: the whole picture has them.
            None if shape == CropShape::Original => app.dispatch(Command::ImageSetCrop { id: Some(id), region: None }),
            None => {}
        }
    }
    if let Some(apply) = edits.finish {
        finish_crop(app, apply);
    }
}

/// The navigator: the selected image fitted in a box, the part in view outlined; a press or drag there moves the
/// view, as the framework's navigator does.
fn navigator(ui: &mut Ui, app: &mut RePixelApp) {
    let tr = app.tr().clone();
    let room = ui.available_rect_before_wrap();
    let rect = Rect::from_min_size(room.min, vec2(room.width(), NAVIGATOR_HEIGHT.min(room.height())));
    let state = app.engine().state();
    let selected = state.selected;
    let thumb = selected.and_then(|id| app.loader.as_ref().and_then(|l| l.thumb(id))).map(|t| t.id());
    let document = app.viewport.document().filter(|_| selected.is_some());
    // The part of the thumbnail the view shows: the crop the shown picture is cut to (the result's when a comparison
    // shows it), or all of it while the crop tool shows the whole picture.
    let part = state.selected_image().and_then(|i| {
        let shows_result = state.comparison != ComparisonMode::Original && i.result.is_some();
        let crop = if app.viewport.cropping() {
            None
        } else if shows_result {
            i.result.as_ref().and_then(|r| r.crop)
        } else {
            i.crop
        };
        let (w, h) = (i.picture().width() as f32, i.picture().height() as f32);
        crop.map(|c| {
            let (x, y) = (c.x() as f32, c.y() as f32);
            Rect::from_min_max(pos2(x / w, y / h), pos2((x + c.size().width() as f32) / w, (y + c.size().height() as f32) / h))
        })
    });
    let uv = part.unwrap_or(Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)));
    ui.scope_builder(UiBuilder::new().max_rect(rect), |ui| match document {
        Some(document) => {
            let mut view = *app.viewport.view_mut();
            let preview = match thumb {
                Some(texture) => NavigatorPreview::Paint(AppPaint::new(move |cx, at: Rect| {
                    cx.picture(texture, at, uv, 0.0);
                })),
                None => NavigatorPreview::None,
            };
            let _ = Navigator::new(tr.t("Navigator"), Bind::bound(&mut view), document).preview(preview).proxy(ProxyColor::Gray).sizing(Sizing::Fill).show(ui);
            *app.viewport.view_mut() = view;
        }
        None => centered(ui, |ui| {
            let _ = Text::new(tr.t("No image selected")).shade(Shade::Muted).show(ui);
        }),
    });
    ui.advance_cursor_after_rect(rect);
}

/// The settings panel: its sections in a body that scrolls and the actions at its foot.
fn settings(ui: &mut Ui, app: &mut RePixelApp) {
    let tr = app.tr().clone();
    let output = output_line(app);
    // A slow model's time, before it runs: asked of the engine, as the CLI asks it.
    let fine_detail = app.engine().state().current().model == UpscaleModel::FineDetail;
    let dust = app.engine().state().current().dust;
    let colorize = app.engine().state().current().colorize;
    let estimated = if (fine_detail || dust != DustRemoval::Off || colorize != Colorize::Off) && app.unavailable(&Command::EnhanceEstimate).is_none() {
        app.engine_query(Command::EnhanceEstimate).ok()
    } else {
        None
    };
    let estimate = estimated.as_ref().and_then(|o| estimate_line(&tr, o));
    let dust_estimate = estimated.as_ref().and_then(|o| dust_line(&tr, o));
    let colorize_estimate = estimated.as_ref().and_then(|o| colorize_line(&tr, o));
    let (model, reason) = match app.upscale() {
        Availability::Ready { connection, model, .. } => {
            let name = if connection == model { model.clone() } else { format!("{model} \u{b7} {connection}") };
            (name, None)
        }
        Availability::Unavailable { reason } => (tr.t("No model available"), Some(reason.clone())),
    };
    // Each model: whether it is installed, its download's size, and its latest download job.
    let latest_download_of = |models: &[DownloadModel]| {
        app.engine().state().jobs.iter().rev().find(|j| j.kind == JobKind::Download && models.iter().any(|m| m.label() == j.name)).cloned()
    };
    let latest_download = |model: DownloadModel| latest_download_of(&[model]);
    // Each row is a choice offered; "Photo" and "Fine detail" show the version chosen (its state, download and line).
    let fine_detail_version = app.engine().state().fine_detail_version;
    let fine_detail_choice = app.fine_detail_choice() && matches!(app.availability(fine_detail_version.model()), Availability::Ready { .. });
    let models: Vec<ModelRow> = UpscaleModel::ALL
        .iter()
        .map(|&m| {
            let runs = app.engine().state().runs(m);
            let download = DownloadModel::upscaler(runs);
            ModelRow {
                model: m,
                runs,
                ready: matches!(app.availability(runs), Availability::Ready { .. }),
                bytes: app.download_size(download),
                download,
                // The window of either version of Fine detail downloads the other as well.
                job: if m == UpscaleModel::FineDetail {
                    latest_download_of(&FineDetailVersion::ALL.map(|v| DownloadModel::upscaler(v.model())))
                } else {
                    latest_download(download)
                },
            }
        })
        .collect();
    let enabled = [EnhanceCommands::InstallModel, EnhanceCommands::Run, EnhanceCommands::CancelAll, EnhanceCommands::Export].map(|c| app.command_enabled(c));
    let [can_install, can_run, can_cancel_all, can_export] = enabled;
    let run_reason = app.run_refusal();
    let app_selection = app.selection_counts();
    let facts = image_facts(app);
    let state = app.engine().state();
    // The selected image's own settings, or with none selected those the next image opened starts with.
    let current = state.current();
    let request = current.scale;
    let selected = state.selected_image().cloned();
    let several = state.images.len() > 1;
    let target = selected.as_ref().and_then(|i| current.target_for(i.input()).ok());
    let picture = selected.as_ref().map(|i| i.picture());
    let crop = selected.as_ref().and_then(|i| i.crop);
    let scale_key = match request {
        ScaleRequest::Factor { factor } => FACTORS.iter().copied().find(|&f| f64::from(f) == factor).unwrap_or(CUSTOM),
        _ => CUSTOM,
    };
    let jobs: Vec<JobEntry> = selected.as_ref().map(|i| state.jobs.iter().filter(|j| j.image == Some(i.id)).cloned().collect()).unwrap_or_default();
    let faces = current.faces;
    let sharpen = current.sharpen;
    let denoise = current.denoise;
    let compression = current.compression;
    let creativity = current.creativity_for(fine_detail_version);
    let color_strength = current.color_strength;
    let enlarges = current.enlarges();
    let repair_model = app.compression().clone();
    let repair_job = latest_download(DownloadModel::Compression);
    let dust_model = app.dust().clone();
    let restores_alone = app.restores_alone();
    let dust_job = latest_download(DownloadModel::Dust);
    let dust_bytes = app.download_size(DownloadModel::Dust);
    let compression_bytes = app.download_size(DownloadModel::Compression);
    let denoise_ready = app.denoise_ready();
    let mut denoise_visible = false;
    let denoise_job = latest_download(DownloadModel::General);
    // The General download fetches its model and the denoise weights; with the model there, only the latter come.
    let denoise_bytes = app.download_size(DownloadModel::General).map(|b| if models.first().is_some_and(|m| m.ready) { b / 2 } else { b });
    let face_model = app.faces().clone();
    let download = latest_download(DownloadModel::Faces);
    let active = jobs.iter().rev().find(|j| j.kind == JobKind::Enhance && !j.state.is_final()).cloned();
    let last_enhance = jobs.iter().rev().find(|j| j.kind == JobKind::Enhance).cloned();
    let last_export = jobs.iter().rev().find(|j| j.kind == JobKind::Export).cloned();
    let waiting = state.jobs.iter().filter(|j| j.kind == JobKind::Enhance && !j.state.is_final()).count();
    let current_model = current.model;
    let detail_key = match current.detail {
        SourceDetail::Auto => DETAIL_AUTO,
        SourceDetail::Full => DETAIL_FULL,
        SourceDetail::Shrink { factor } => factor,
    };
    let source = selected.as_ref().map_or_else(|| tr.t("No image selected"), |i| format!("{} px \u{b7} {:.1} MP", i.dimensions, i.dimensions.megapixels()));
    let mut edits = PanelEdits::default();
    let mut actions: Vec<EnhanceCommands> = Vec::new();
    let mut drafts = std::mem::take(&mut app.drafts);
    drafts.sync(target, Levels { face_strength: faces.strength, sharpen, denoise, compression, creativity, color_strength });
    drafts.sync_crop(picture, crop);
    let busy = active.is_some();
    // Export counts the selected images it would write: those with a result, or all selected while none has one yet.
    let (selected_count, with_results) = app_selection;
    let export_count = if with_results > 0 { with_results } else { selected_count.max(1) };

    let _ = Panel::new(tr.t("Enhancement"))
        .footer(|ui, _| {
            // One column: how an enhancement stands while it runs, then Export for the selected images, then how the
            // selected image stands. Enhance is in the viewport's corner.
            let _ = Stack::new().sizing(Sizing::FillWidth).show(ui, |ui, _| {
                if let Some(job) = &active {
                    let fraction = match job.state {
                        JobState::Running { total, .. } if total > 0 => job.state.fraction(),
                        _ => None,
                    };
                    let _ = match fraction {
                        Some(f) => Progress::new(f).show(ui),
                        None => Progress::indeterminate().show(ui),
                    };
                    let _ = Text::new(job_label(&tr, job)).shade(Shade::Muted).show(ui);
                }
                if waiting > 1 {
                    let _ = Row::new().show(ui, |ui, _| {
                        let _ = Text::new(format!("{waiting} {}", tr.t("images to enhance"))).shade(Shade::Muted).show(ui);
                        if Button::command(EnhanceCommands::CancelAll).enabled(can_cancel_all).show(ui).clicked() {
                            actions.push(EnhanceCommands::CancelAll);
                        }
                    });
                }
                if Button::new(count_label(&tr, export_count, "Export 1 image", "Export {} images"))
                    .variant(Variant::PRIMARY)
                    .enabled(can_export)
                    .sizing(Sizing::Fill)
                    .show(ui)
                    .clicked()
                {
                    actions.push(EnhanceCommands::Export);
                }
                // How the selected image stands, in a line or two.
                if let Some(reason) = run_reason.as_ref().filter(|_| selected.is_some() && !can_run && !busy) {
                    let _ = Text::new(reason.clone()).shade(Shade::Muted).show(ui);
                } else if let Some(JobEntry { state: JobState::Failed { message }, .. }) = &last_enhance {
                    let _ = Text::new(format!("{} {message}", tr.t("Last attempt failed:"))).show(ui);
                }
                if let Some(result) = selected.as_ref().and_then(|i| i.result.clone()) {
                    let mut line = format!("{} \u{d7} {} \u{b7} {:.1} s", result.width, result.height, result.seconds);
                    if result.detail > 1 {
                        line.push_str(&format!(" \u{b7} {} {}\u{d7}, {} {}", tr.t("shrunk"), result.detail, result.passes, tr.t("passes")));
                    }
                    if result.faces > 0 {
                        line.push_str(&format!(" \u{b7} {} {}", result.faces, tr.t(if result.faces == 1 { "face restored" } else { "faces restored" })));
                    }
                    match result.dust_pixels {
                        Some(0) => line.push_str(&format!(" \u{b7} {}", tr.t("no dust or scratches found"))),
                        Some(pixels) => line.push_str(&format!(" \u{b7} {pixels} {}", tr.t("pixels cleaned"))),
                        None => {}
                    }
                    let _ = Text::new(line).shade(Shade::Muted).show(ui);
                    // A colorized result says so: nobody knows the colours that were there.
                    if let Some(strength) = result.color_strength {
                        let colors = format!("{} ({} {strength}%)", tr.t("Colors guessed by a generative model; they are not the original ones"), tr.t("color strength"));
                        let _ = Text::new(colors).shade(Shade::Muted).show(ui);
                    }
                    // A generative result says so: its detail was drawn, not recovered.
                    if let Some(level) = result.creativity {
                        let drawn = format!(
                            "{} ({} {})",
                            tr.t("Detail drawn by a generative model; it was not in the original"),
                            tr.t("New detail"),
                            creativity_words(&tr, level)
                        );
                        let _ = Text::new(drawn).shade(Shade::Muted).show(ui);
                    }
                    if !result.in_memory {
                        let _ = Text::new(tr.t("Saved and released from memory; enhance again to compare or export it.")).shade(Shade::Muted).show(ui);
                    }
                }
                match &last_export {
                    Some(JobEntry { state: JobState::Finished, output: Some(name), warnings, .. }) => {
                        let _ = Text::new(format!("{} {name}", tr.t("Saved as"))).shade(Shade::Muted).show(ui);
                        for warning in warnings {
                            let _ = Text::new(export_note(&tr, warning)).show(ui);
                        }
                    }
                    Some(JobEntry { state: JobState::Failed { message }, .. }) => {
                        let _ = Text::new(format!("{} {message}", tr.t("Export failed:"))).show(ui);
                    }
                    _ => {}
                }
            });
        })
        .show(ui, |ui, _| {
            Field::new(tr.t("Original")).show(ui, |ui, _| {
                let _ = Text::new(source.clone()).show(ui);
            });
            if let Some(crop) = crop {
                Field::new(tr.t("Crop")).show(ui, |ui, _| {
                    let _ = Text::new(format!("{} px \u{b7} {} {}, {}", crop.size(), tr.t("from"), crop.x(), crop.y())).show(ui);
                });
            }
            Field::new(tr.t("Output")).show(ui, |ui, _| {
                let _ = Text::new(output.clone()).role(TypeRole::BodyStrong).show(ui);
            });

            // What each model is for, in the section's ⓘ and in each choice's tooltip.
            let model_help = models.iter().map(|row| format!("{}: {}", tr.t(row.model.label()), tr.t(model_use(row.runs)))).collect::<Vec<_>>().join("\n");
            let _ = Section::new(tr.t("AI Model")).controls(|ui, _| about(ui, &tr, "AI Model", &model_help)).show(ui, |ui, _| {
                let out = RadioGroup::new(tr.t("Model"), Bind::given(current_model)).enabled(!busy).show(ui, |ui, _| {
                    for row in &models {
                        Radio::new(row.model).label(tr.t(row.model.label())).tooltip(tr.t(model_use(row.runs))).show(ui);
                        // The generative model says what it is in the list itself, not only in its tooltip.
                        if row.model == UpscaleModel::FineDetail {
                            let _ = Text::new(tr.t("Slow \u{b7} draws new detail")).shade(Shade::Muted).show(ui);
                        }
                        let downloading = row.job.as_ref().filter(|j| !j.state.is_final());
                        if row.ready {
                            // Its other version may be on its way.
                            if row.model == UpscaleModel::FineDetail {
                                match downloading {
                                    Some(job) => download_progress(ui, &tr, job),
                                    None => download_failure(ui, &tr, row.job.as_ref()),
                                }
                            }
                            continue;
                        }
                        // Not installed: its download, whose window says first what the model is, or how far it has got.
                        match downloading {
                            Some(job) => download_progress(ui, &tr, job),
                            None => {
                                let size = row.bytes.map(|b| format!(" ({})", crate::app::size_text(b))).unwrap_or_default();
                                let label = format!("{} {}{size}\u{2026}", tr.t("Download"), tr.t(row.model.label()));
                                if Button::new(label).icon(IconId::new("cloud")).show(ui).clicked() {
                                    edits.download = Some(row.download);
                                }
                                download_failure(ui, &tr, row.job.as_ref());
                            }
                        }
                    }
                });
                edits.model = out.output.events.committed().copied();
                // The fine-detail model's strength: how much new detail it may draw, from faithful to inventive.
                if current_model == UpscaleModel::FineDetail {
                    let mut level = drafts.creativity.unwrap_or(f64::from(creativity));
                    let shown = creativity_words(&tr, level.round().clamp(0.0, f64::from(MAX_CREATIVITY)) as u8);
                    let _ = Row::new().fill_width().align(RowAlign::SpaceBetween).show(ui, |ui, _| {
                        let _ = Text::new(tr.t("New detail")).role(TypeRole::BodyStrong).show(ui);
                        let _ = Text::new(shown.clone()).show(ui);
                    });
                    let mut note = tr.t("Lower for text, faces and documents; higher levels draw more that was never in the picture.");
                    // Why it starts higher than the full version, which repairs such a photo at 4.
                    if fine_detail_version == FineDetailVersion::Light {
                        note = format!("{note} {}", tr.t("Below 6, very blurry photos may stay soft."));
                    }
                    let out = Slider::new(Bind::bound(&mut level), 0.0..=f64::from(MAX_CREATIVITY))
                        .label(tr.t("New detail"))
                        .step(1.0)
                        .marks_labelled([(0.0, tr.t("Faithful")), (f64::from(MAX_CREATIVITY), tr.t("Inventive"))])
                        .ticks(usize::from(MAX_CREATIVITY))
                        .value_text(shown)
                        .description(note.clone())
                        .enabled(!busy)
                        .sizing(Sizing::Fill)
                        .show(ui);
                    drafts.creativity = Some(level);
                    if let Some(&level) = out.events.committed() {
                        edits.creativity = Some(level.round().clamp(0.0, f64::from(MAX_CREATIVITY)) as u8);
                    }
                    let _ = Text::new(note).shade(Shade::Muted).show(ui);
                    // Its version, where this computer can run either; it is changed in the window that downloads them.
                    if fine_detail_choice {
                        Field::new(tr.t("Version")).show(ui, |ui, _| {
                            let _ = Row::new().show(ui, |ui, _| {
                                let _ = Text::new(tr.t(crate::fine_detail::name(fine_detail_version))).show(ui);
                                let downloading = models.iter().any(|r| r.model == UpscaleModel::FineDetail && r.job.as_ref().is_some_and(|j| !j.state.is_final()));
                                if Button::new(tr.t("Change Version\u{2026}")).enabled(!downloading).show(ui).clicked() {
                                    edits.download = Some(DownloadModel::upscaler(fine_detail_version.model()));
                                }
                            });
                        });
                    }
                    if let Some(estimate) = &estimate {
                        Field::new(tr.t("Time")).show(ui, |ui, _| {
                            let _ = Text::new(estimate.clone()).show(ui);
                        });
                    }
                }
                Field::new(tr.t("Using")).show(ui, |ui, _| {
                    let _ = Text::new(model.clone()).show(ui);
                });
                if let Some(reason) = &reason {
                    let _ = Text::new(reason.clone()).shade(Shade::Muted).show(ui);
                    if Button::command(EnhanceCommands::InstallModel).enabled(can_install).show(ui).clicked() {
                        edits.commands.push(EnhanceCommands::InstallModel);
                    }
                }
            });

            let size_help = tr.t("Crop: enhance only part of the picture. The crop button opens a frame over it and the crop panel, where a ratio keeps its proportions.\nScale: how many times larger the result is; Custom sets a width or height in pixels.\nReal detail: a picture that was enlarged before holds less detail than its size. Auto finds its real detail and shrinks it to that first, so the model works on real pixels; Fine detail, which draws its own, takes it as it is. As is uses the picture as it is; \u{bd}, \u{2153} and \u{bc} shrink it by that much.");
            // The header's crop button, read after the section: its closure lives beside the body's, which edits too.
            let crop_clicked = std::cell::Cell::new(false);
            let size_controls = |ui: &mut Ui| {
                let toggle = IconButton::new(IconId::new("crop"))
                    .label(tr.t("Crop"))
                    .tooltip(tr.t("Crop: enhance only part of the picture"))
                    .selected(crop.is_some())
                    .enabled(picture.is_some())
                    .show(ui);
                if toggle.clicked() {
                    crop_clicked.set(true);
                }
                about(ui, &tr, "Size", &size_help);
            };
            let _ = Section::new(tr.t("Size")).initially_open(false).controls(|ui, _| size_controls(ui)).show(ui, |ui, _| {
                if crop.is_some() && Button::new(tr.t("Remove crop")).show(ui).clicked() {
                    edits.crop = Some(None);
                }
                let mut entries: Vec<Entry<u32>> = FACTORS.iter().map(|&f| Entry::new(f, format!("{f}\u{d7}"))).collect();
                let custom = Entry::new(CUSTOM, tr.t("Custom"));
                entries.push(if target.is_some() { custom } else { custom.enabled(false).disabled_reason(tr.t("Open an image to set a size in pixels")) });
                Field::new(tr.t("Scale")).show(ui, |ui, _| {
                    let out = Segmented::new(tr.t("Scale"), Bind::given(scale_key), &entries).enabled(!busy).show(ui);
                    edits.factor = out.events.committed().copied();
                });
                if target.is_some() && scale_key == CUSTOM {
                    Field::new(tr.t("Width")).show(ui, |ui, _| {
                        let out = NumberField::new(tr.t("Width"), Bind::bound(&mut drafts.width)).range(1.0..=65535.0).unit("px").enabled(!busy).show(ui);
                        edits.width = out.edit.events.committed().copied().flatten().map(|w| w.round() as u32);
                    });
                    Field::new(tr.t("Height")).show(ui, |ui, _| {
                        let out = NumberField::new(tr.t("Height"), Bind::bound(&mut drafts.height)).range(1.0..=65535.0).unit("px").enabled(!busy).show(ui);
                        edits.height = out.edit.events.committed().copied().flatten().map(|h| h.round() as u32);
                    });
                }
                let details = [
                    Entry::new(DETAIL_AUTO, tr.t("Auto")),
                    Entry::new(DETAIL_FULL, tr.t("As is")),
                    Entry::new(2, "\u{bd}".to_owned()),
                    Entry::new(3, "\u{2153}".to_owned()),
                    Entry::new(4, "\u{bc}".to_owned()),
                ];
                Field::new(tr.t("Real detail")).show(ui, |ui, _| {
                    let out = Segmented::new(tr.t("Real detail"), Bind::given(detail_key), &details).enabled(!busy).show(ui);
                    edits.detail = out.events.committed().copied();
                });
            });

            if crop_clicked.get() {
                edits.start_crop = true;
            }

            let dust_help = tr.t("Finds dust spots, hairs and scratches, as on scanned film, and redraws those places with a generative model. Every other pixel stays as it was. It is slow, and may miss some or take a small bright detail for dust: compare before you save.");
            let _ = Section::new(tr.t("Dust and Scratches")).initially_open(false).controls(|ui, _| about(ui, &tr, "Dust and Scratches", &dust_help)).show(ui, |ui, _| {
                match (&dust_model, dust_job.as_ref().filter(|j| !j.state.is_final())) {
                    (Availability::Ready { model, .. }, _) => {
                        let mut remove = dust != DustRemoval::Off;
                        if Switch::new(Bind::bound(&mut remove)).label(tr.t("Remove dust and scratches")).enabled(!busy).show(ui).events.committed().is_some() {
                            edits.dust = Some(dust_step(remove, restores_alone));
                        }
                        if dust != DustRemoval::Off {
                            if let Some(only) = nothing_else(ui, &tr, !enlarges, busy) {
                                (edits.dust, edits.colorize) = restoring(dust, colorize, only);
                            }
                            let note = match (enlarges, colorize) {
                                (true, Colorize::Off) => tr.t("They are removed first, then the picture is enhanced."),
                                (true, _) => tr.t("They are removed first, then the picture is colorized and enhanced."),
                                (false, Colorize::Off) => tr.t("The picture keeps its size and every other pixel. The model, size, adjustments and faces are not used."),
                                (false, _) => tr.t("They are removed, then the picture is colorized. It keeps its size. The model, size, adjustments and faces are not used."),
                            };
                            let _ = Text::new(note).shade(Shade::Muted).show(ui);
                            if let Some(estimate) = &dust_estimate {
                                Field::new(tr.t("Time")).show(ui, |ui, _| {
                                    let _ = Text::new(estimate.clone()).show(ui);
                                });
                            }
                        }
                        Field::new(tr.t("Using")).show(ui, |ui, _| {
                            let _ = Text::new(model.clone()).show(ui);
                        });
                    }
                    (Availability::Unavailable { .. }, Some(job)) => download_progress(ui, &tr, job),
                    (Availability::Unavailable { .. }, None) => {
                        if dust_download(ui, &tr, dust_bytes, dust_job.as_ref()) {
                            edits.dust_download = Some(false);
                        }
                    }
                }
            });

            let colorize_help = tr.t("Gives a black and white picture natural colors with a generative model. The colors are a guess, not the ones that were there: do not take them for history. The picture keeps its own light and detail; colors it already has are replaced.\nColor strength: 100% is as the model draws them, which is often too much for skin.");
            let _ = Section::new(tr.t("Colorize")).initially_open(false).controls(|ui, _| about(ui, &tr, "Colorize", &colorize_help)).show(ui, |ui, _| {
                match (&dust_model, dust_job.as_ref().filter(|j| !j.state.is_final())) {
                    (Availability::Ready { model, .. }, _) => {
                        let mut on = colorize != Colorize::Off;
                        if Switch::new(Bind::bound(&mut on)).label(tr.t("Colorize black and white")).enabled(!busy).show(ui).events.committed().is_some() {
                            edits.colorize = Some(colorize_step(on, restores_alone));
                        }
                        if colorize != Colorize::Off {
                            let mut amount = drafts.color_strength.unwrap_or(f64::from(color_strength));
                            let out = SliderField::new(tr.t("Color strength"), Bind::bound(&mut amount), 0.0..=100.0).step(1.0).unit("%").enabled(!busy).show(ui);
                            drafts.color_strength = Some(amount);
                            if let Some(amount) = out.edit.events.committed().copied() {
                                edits.color_strength = Some(amount.round().clamp(0.0, 100.0) as u8);
                            }
                            if let Some(only) = nothing_else(ui, &tr, !enlarges, busy) {
                                (edits.dust, edits.colorize) = restoring(dust, colorize, only);
                            }
                            let note = if enlarges {
                                tr.t("The picture is colorized first, then enhanced. The colors are a guess, not the original ones.")
                            } else {
                                tr.t("The picture keeps its size. The model, size, adjustments and faces are not used. The colors are a guess, not the original ones.")
                            };
                            let _ = Text::new(note).shade(Shade::Muted).show(ui);
                            if let Some(estimate) = &colorize_estimate {
                                Field::new(tr.t("Time")).show(ui, |ui, _| {
                                    let _ = Text::new(estimate.clone()).show(ui);
                                });
                            }
                        }
                        Field::new(tr.t("Using")).show(ui, |ui, _| {
                            let _ = Text::new(model.clone()).show(ui);
                        });
                    }
                    (Availability::Unavailable { .. }, Some(job)) => download_progress(ui, &tr, job),
                    (Availability::Unavailable { .. }, None) => {
                        if dust_download(ui, &tr, dust_bytes, dust_job.as_ref()) {
                            edits.dust_download = Some(true);
                        }
                    }
                }
            });

            let adjustments_help = tr.t("Denoise (General model): 100% removes noise as the model does; lower keeps more of the grain.\nCompression repair: removes JPEG blocks and ringing before enlarging.\nSharpen: lifts fine detail after enlarging; restored faces are not sharpened again.");
            let _ = Section::new(tr.t("Adjustments")).initially_open(false).controls(|ui, _| about(ui, &tr, "Adjustments", &adjustments_help)).show(ui, |ui, _| {
                denoise_visible = current_model == UpscaleModel::General;
                // Denoise: the General model's strength, once its denoise weights are installed; shown for it alone.
                if current_model == UpscaleModel::General && !denoise_ready && denoise < 100
                    && Button::new(tr.t("Reset denoise to 100%")).enabled(!busy).show(ui).clicked()
                {
                    edits.denoise = Some(100);
                }
                match (current_model, denoise_ready, &denoise_job) {
                    (UpscaleModel::General, true, _) => {
                        let mut amount = drafts.denoise.unwrap_or(f64::from(denoise));
                        let out = SliderField::new(tr.t("Denoise"), Bind::bound(&mut amount), 0.0..=100.0).step(1.0).unit("%").enabled(!busy).show(ui);
                        drafts.denoise = Some(amount);
                        if let Some(amount) = out.edit.events.committed().copied() {
                            edits.denoise = Some(amount.round().clamp(0.0, 100.0) as u8);
                        }
                    }
                    (UpscaleModel::General, false, Some(job)) if !job.state.is_final() => download_progress(ui, &tr, job),
                    (UpscaleModel::General, false, _) => {
                        let size = denoise_bytes.map(|b| format!(" ({})", crate::app::size_text(b))).unwrap_or_default();
                        if Button::new(format!("{}{size}\u{2026}", tr.t("Download Denoise Weights"))).icon(IconId::new("cloud")).show(ui).clicked() {
                            edits.download = Some(DownloadModel::General);
                        }
                    }
                    _ => {}
                }
                // Compression repair: a 1× pass before enlarging, for any model, once its model is installed.
                match (&repair_model, &repair_job) {
                    (Availability::Ready { .. }, _) => {
                        let mut amount = drafts.compression.unwrap_or(f64::from(compression));
                        let out =
                            SliderField::new(tr.t("Compression repair"), Bind::bound(&mut amount), 0.0..=100.0).step(1.0).unit("%").enabled(!busy).show(ui);
                        drafts.compression = Some(amount);
                        if let Some(amount) = out.edit.events.committed().copied() {
                            edits.compression = Some(amount.round().clamp(0.0, 100.0) as u8);
                        }
                    }
                    (Availability::Unavailable { .. }, Some(job)) if !job.state.is_final() => download_progress(ui, &tr, job),
                    (Availability::Unavailable { .. }, _) => {
                        let size = compression_bytes.map(|b| format!(" ({})", crate::app::size_text(b))).unwrap_or_default();
                        if Button::new(format!("{}{size}\u{2026}", tr.t("Download Compression Repair Model"))).icon(IconId::new("cloud")).show(ui).clicked() {
                            edits.download = Some(DownloadModel::Compression);
                        }
                        if let Some(JobEntry { state: JobState::Failed { message }, .. }) = &repair_job {
                            let _ = Text::new(format!("{} {message}", tr.t("Download failed:"))).show(ui);
                        }
                    }
                }
                let mut amount = drafts.sharpen.unwrap_or(f64::from(sharpen));
                let out = SliderField::new(tr.t("Sharpen"), Bind::bound(&mut amount), 0.0..=100.0).step(1.0).unit("%").enabled(!busy).show(ui);
                drafts.sharpen = Some(amount);
                if let Some(amount) = out.edit.events.committed().copied() {
                    edits.sharpen = Some(amount.round().clamp(0.0, 100.0) as u8);
                }
            });

            let faces_help = tr.t("Restores blurry or small faces after enlarging, with a face model. Strength sets how much of the restored face is used.");
            let _ = Section::new(tr.t("Faces")).initially_open(false).controls(|ui, _| about(ui, &tr, "Faces", &faces_help)).show(ui, |ui, _| match (&face_model, download.as_ref().filter(|j| !j.state.is_final())) {
                (Availability::Ready { model, .. }, _) => {
                    let mut restore = faces.restore;
                    let out = Switch::new(Bind::bound(&mut restore)).label(tr.t("Restore faces")).enabled(!busy).show(ui);
                    if out.events.committed().is_some() || restore != faces.restore {
                        edits.faces = Some(FaceRestore { restore, ..faces });
                    }
                    if faces.restore {
                        let mut strength = drafts.face_strength.unwrap_or(f64::from(faces.strength));
                        let out = SliderField::new(tr.t("Strength"), Bind::bound(&mut strength), 0.0..=100.0).step(1.0).unit("%").enabled(!busy).show(ui);
                        drafts.face_strength = Some(strength);
                        if let Some(strength) = out.edit.events.committed().copied() {
                            edits.faces = Some(FaceRestore { strength: strength.round().clamp(0.0, 100.0) as u8, ..faces });
                        }
                    }
                    Field::new(tr.t("Using")).show(ui, |ui, _| {
                        let _ = Text::new(model.clone()).show(ui);
                    });
                }
                (Availability::Unavailable { .. }, Some(job)) => download_progress(ui, &tr, job),
                (Availability::Unavailable { .. }, None) => {
                    // Without the model there is nothing to switch on: its download (what it is for is in the ⓘ).
                    if Button::new(tr.t("Download Face Model\u{2026}")).show(ui).clicked() {
                        edits.download = Some(DownloadModel::Faces);
                    }
                    if let Some(JobEntry { state: JobState::Failed { message }, .. }) = &download {
                        let _ = Text::new(format!("{} {message}", tr.t("Download failed:"))).show(ui);
                    }
                }
            });

            if several {
                // Each image keeps its own settings; this copies the selected image's to every one.
                if Button::new(tr.t("Apply to All Images")).enabled(selected.is_some() && !busy).show(ui).clicked() {
                    edits.apply_to_all = true;
                }
                let _ = Text::new(tr.t("Each image keeps its own settings; Enhance All uses each one's.")).shade(Shade::Muted).show(ui);
            }

            let _ = Section::new(tr.t("Image Info")).show(ui, |ui, _| match &facts {
                Some((rows, color)) => {
                    for (label, value) in rows {
                        Field::new(label.clone()).show(ui, |ui, _| {
                            let _ = Text::new(value.clone()).show(ui);
                        });
                    }
                    if let Some((color, warnings)) = color {
                        Field::new(tr.t("Colour")).show(ui, |ui, _| {
                            let _ = Text::new(color.clone()).show(ui);
                        });
                        for warning in warnings {
                            let _ = Text::new(warning.clone()).shade(Shade::Muted).show(ui);
                        }
                    }
                }
                None => {
                    let _ = Text::new(tr.t("No image selected")).shade(Shade::Muted).show(ui);
                }
            });
        });
    if denoise_visible && !drafts.denoise_visible {
        app.refresh_upscale();
        ui.ctx().request_repaint();
    }
    drafts.denoise_visible = denoise_visible;
    app.drafts = drafts;
    edits.commands.extend(actions);
    apply_edits(app, edits, target);
}

/// The switch that asks for nothing but removing dust and colorizing, whichever of the two are on. Returns its new state
/// once it is changed.
fn nothing_else(ui: &mut Ui, tr: &crate::tr::Tr, on: bool, busy: bool) -> Option<bool> {
    let mut only = on;
    Switch::new(Bind::bound(&mut only)).label(tr.t("Change nothing else")).enabled(!busy).show(ui).events.committed().is_some().then_some(only)
}

/// Removing dust switched on or off, alone or before the picture is enhanced; and colorizing.
fn dust_step(on: bool, only: bool) -> DustRemoval {
    match (on, only) {
        (false, _) => DustRemoval::Off,
        (true, true) => DustRemoval::Only,
        (true, false) => DustRemoval::First,
    }
}

fn colorize_step(on: bool, only: bool) -> Colorize {
    match (on, only) {
        (false, _) => Colorize::Off,
        (true, true) => Colorize::Only,
        (true, false) => Colorize::First,
    }
}

/// Both steps, those that are on, with nothing else done (`only`) or before the picture is enhanced.
fn restoring(dust: DustRemoval, colorize: Colorize, only: bool) -> (Option<DustRemoval>, Option<Colorize>) {
    (Some(dust_step(dust != DustRemoval::Off, only)), Some(colorize_step(colorize != Colorize::Off, only)))
}

/// The dust and color model's download, and why the last one failed. Returns whether it was asked for.
fn dust_download(ui: &mut Ui, tr: &crate::tr::Tr, bytes: Option<u64>, last: Option<&JobEntry>) -> bool {
    let size = bytes.map(|b| format!(" ({})", crate::app::size_text(b))).unwrap_or_default();
    let asked = Button::new(format!("{}{size}\u{2026}", tr.t("Download Dust and Color Model"))).icon(IconId::new("cloud")).show(ui).clicked();
    if let Some(JobEntry { state: JobState::Failed { message }, .. }) = last {
        let _ = Text::new(format!("{} {message}", tr.t("Download failed:"))).show(ui);
    }
    asked
}

/// Applies what the settings column asked for, through commands.
fn apply_edits(app: &mut RePixelApp, edits: PanelEdits, target: Option<repixel_core::Dimensions>) {
    if let Some(model) = edits.model {
        app.dispatch(Command::EnhanceSetModel { model });
    }
    let detail = match edits.detail {
        Some(DETAIL_AUTO) => Some(SourceDetail::Auto),
        Some(DETAIL_FULL) => Some(SourceDetail::Full),
        Some(k) => SourceDetail::shrink(k).ok(),
        None => None,
    };
    if let Some(detail) = detail {
        app.dispatch(Command::EnhanceSetDetail { detail });
    }
    if let Some(faces) = edits.faces {
        app.dispatch(Command::EnhanceSetFaces { faces });
    }
    if let Some(amount) = edits.sharpen {
        app.dispatch(Command::EnhanceSetSharpen { amount });
    }
    if let Some(amount) = edits.compression {
        app.dispatch(Command::EnhanceSetCompression { amount });
    }
    if let Some(dust) = edits.dust {
        app.dispatch(Command::EnhanceSetDust { dust });
    }
    if let Some(colorize) = edits.colorize {
        app.dispatch(Command::EnhanceSetColorize { colorize });
    }
    if let Some(amount) = edits.color_strength {
        app.dispatch(Command::EnhanceSetColorStrength { amount });
    }
    if let Some(amount) = edits.denoise {
        app.dispatch(Command::EnhanceSetDenoise { amount });
    }
    if let Some(level) = edits.creativity {
        app.dispatch(Command::EnhanceSetCreativity { level });
    }
    if edits.apply_to_all {
        app.dispatch(Command::EnhanceApplyToAll);
    }
    if let Some(region) = edits.crop {
        app.dispatch(Command::ImageSetCrop { id: None, region });
    }
    if edits.start_crop
        && let Some(image) = app.engine().state().selected_image()
    {
        let before = crop_before(image);
        app.viewport.start_crop(before);
    }
    if let Some(model) = edits.download {
        app.open_download(model);
    }
    if let Some(colorize) = edits.dust_download {
        app.open_dust_download(colorize);
    }
    match (edits.factor, target) {
        (Some(CUSTOM), Some(target)) => app.dispatch(Command::EnhanceSetScale { request: ScaleRequest::Width { width: target.width() } }),
        (Some(CUSTOM), None) => {}
        (Some(factor), _) => app.dispatch(Command::EnhanceSetScale { request: ScaleRequest::Factor { factor: f64::from(factor) } }),
        (None, _) => {}
    }
    if let Some(width) = edits.width {
        app.dispatch(Command::EnhanceSetScale { request: ScaleRequest::Width { width } });
    } else if let Some(height) = edits.height {
        app.dispatch(Command::EnhanceSetScale { request: ScaleRequest::Height { height } });
    }
    for command in edits.commands {
        app.run_command(&command.into());
    }
}

/// The output size of the selected image, or why there is none. Asked of the engine, as the CLI asks it.
fn output_line(app: &mut RePixelApp) -> String {
    let tr = app.tr().clone();
    if app.unavailable(&Command::EnhanceOutputSize).is_some() {
        return tr.t("Open an image to see its output size.");
    }
    match app.engine_query(Command::EnhanceOutputSize) {
        Ok(Outcome::OutputSize { target, .. }) => format!("{target} \u{b7} {:.1} MP", target.megapixels()),
        Ok(_) => String::new(),
        Err(e) => e,
    }
}

/// The selected image's facts from its header (engine) and, once decoded, how its colours were handled.
type Facts = (Vec<(String, String)>, Option<(String, Vec<String>)>);

fn image_facts(app: &RePixelApp) -> Option<Facts> {
    let tr = app.tr();
    let image = app.engine().state().selected_image()?;
    let decoded = app.loader.as_ref().and_then(|l| l.shown(image.id)).map(|s| (s.image.color.clone(), s.image.warnings.clone()));
    let mut format = image.format.to_uppercase();
    if let Some(bits) = image.bits_per_sample {
        format.push_str(&format!(" \u{b7} {bits}-bit"));
    }
    if let Some(model) = &image.color_model {
        format.push_str(&format!(" \u{b7} {model}"));
    }
    if image.has_alpha == Some(true) {
        format.push_str(&format!(" \u{b7} {}", tr.t("alpha")));
    }
    let rows = vec![
        (tr.t("Name"), image.file_name()),
        (tr.t("Dimensions"), format!("{} \u{b7} {:.1} MP", image.dimensions, image.dimensions.megapixels())),
        (tr.t("Format"), format),
        (tr.t("File size"), human_bytes(image.file_bytes)),
    ];
    let color = decoded.map(|(color, warnings)| {
        let color = match color {
            ColorHandling::AssumedSrgb => tr.t("No profile; shown as sRGB"),
            ColorHandling::AlreadySrgb => tr.t("sRGB"),
            ColorHandling::Converted => tr.t("Embedded profile, converted to sRGB for display"),
            ColorHandling::NotApplied(why) => format!("{} {why}", tr.t("Profile not applied:")),
        };
        (color, warnings)
    });
    Some((rows, color))
}

fn human_bytes(bytes: u64) -> String {
    const UNITS: [&str; 4] = ["B", "KB", "MB", "GB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1000.0 && unit + 1 < UNITS.len() {
        value /= 1000.0;
        unit += 1;
    }
    if unit == 0 { format!("{bytes} B") } else { format!("{value:.1} {}", UNITS[unit]) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_sizes_read_naturally() {
        assert_eq!(human_bytes(512), "512 B");
        assert_eq!(human_bytes(1_500_000), "1.5 MB");
        assert_eq!(human_bytes(3_200_000_000), "3.2 GB");
    }
}
