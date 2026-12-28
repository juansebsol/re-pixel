//! The whole window, headless: the framework's fixture runs `RePixelApp::show` with the runtime installed and
//! records what is painted. Decoding runs on real background threads, as in the app.

use craft::settings::{Location, SettingsStore};
use craft::ui::shell::app::ShellApp as _;
use craft::ui::testing::Fixture;
use repixel_core::{Colorize, ComparisonMode, Dimensions, DustRemoval, ExportSpec, PhotoInfo};
use repixel_engine::{Command, Engine, Services};
use repixel_image_io::{DisplayImage, write_export};
use repixel_ui_egui::commands::{AppCommands, EnhanceCommands, PanelCommands};
use repixel_ui_egui::settings::Prefs;
use repixel_ui_egui::{RePixelApp, Tr};
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

/// A real `w × h` PNG named `photo-t.png` in `dir`, written through the shared encoder.
fn real_png(dir: &Path, w: u32, h: u32) -> PathBuf {
    let pixels = DisplayImage::from_rgba(Dimensions::new(w, h).unwrap(), [30, 160, 90, 255].repeat((w * h) as usize)).unwrap();
    let spec = ExportSpec { suffix: "-t".into(), ..ExportSpec::default() };
    write_export(&pixels, &spec, &dir.join("photo.png"), dir).unwrap().path
}

type Shared = Rc<RefCell<Option<RePixelApp>>>;

/// A fixture showing the app, with the host (dialogs service, job threads) installed on the fixture's context.
fn window() -> (Fixture, Shared) {
    window_with(None)
}

/// As [`window`], over `settings` when given (settings in memory otherwise).
fn window_with(settings: Option<SettingsStore<Prefs>>) -> (Fixture, Shared) {
    window_over(Services::standard(None), settings)
}

/// As [`window`], over these engine services.
fn window_over(services: Services, settings: Option<SettingsStore<Prefs>>) -> (Fixture, Shared) {
    let app: Shared = Rc::new(RefCell::new(None));
    let shown = app.clone();
    let mut fixture = Fixture::new(move |ui| {
        if let Some(app) = shown.borrow_mut().as_mut() {
            app.show(ui);
        }
    });
    // Tall enough for the whole settings column, every section open (the fixture cannot scroll).
    fixture.room(craft::egui::Vec2::new(1440.0, 1800.0));
    let ctx = fixture.ctx().clone();
    let mut built = RePixelApp::new(Engine::new(services), Tr::english());
    if let Some(settings) = settings {
        built = built.with_settings(settings);
    }
    *app.borrow_mut() = Some(built.with_host(&ctx));
    (fixture, app)
}

fn texts(fixture: &Fixture) -> Vec<String> {
    fixture.texts().iter().map(|t| t.text.clone()).collect()
}

/// Settles until `done` holds for the painted texts, giving the decode threads time between frames.
fn settle_until(fixture: &mut Fixture, done: impl Fn(&[String]) -> bool) -> Vec<String> {
    for _ in 0..300 {
        fixture.settle();
        let now = texts(fixture);
        if done(&now) {
            return now;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    texts(fixture)
}

/// Opens the settings section titled `title`: Size, Adjustments and Faces start closed. The image list may have a
/// column of the same name; the section is the one in the settings column, at the end edge.
fn open_section(fixture: &mut Fixture, title: &str) {
    let tree = fixture.tree();
    let header = tree
        .keys()
        .into_iter()
        .filter(|&k| craft::ui::testing::access::name(tree, k) == Some(title) && craft::ui::testing::access::is_interactive(tree, k))
        .filter_map(|k| fixture.target(k))
        .max_by(|a, b| a.rect.min.x.total_cmp(&b.rect.min.x))
        .unwrap_or_else(|| panic!("the panel has a {title} section"));
    fixture.click(&header).settle();
}

/// Opens a small picture and waits for it to show: the side panel shows only while an image is open. The picture
/// lives in the returned folder.
fn open_an_image(fixture: &mut Fixture, app: &Shared) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let path = real_png(dir.path(), 40, 30);
    dispatch(app, Command::FileOpen { paths: vec![path] });
    settle_until(fixture, |t| t.iter().any(|s| s == "40 px x 30 px"));
    dir
}

fn dispatch(app: &Shared, command: Command) {
    if let Some(app) = app.borrow_mut().as_mut() {
        app.dispatch(command);
    }
}

#[test]
fn an_empty_window_invites_opening_an_image() {
    let (mut fixture, _app) = window();
    fixture.settle();
    let shown = texts(&fixture);
    assert!(shown.iter().any(|t| t == "Open an image to begin"), "{shown:?}");
    assert!(shown.iter().any(|t| t == "No image open"), "{shown:?}");
}

#[test]
fn an_opened_image_is_decoded_in_the_background_and_shown_with_its_zoom() {
    let dir = tempfile::tempdir().unwrap();
    let path = real_png(dir.path(), 64, 48);
    let (mut fixture, app) = window();
    fixture.settle();
    dispatch(&app, Command::FileOpen { paths: vec![path] });
    // The status bar's readout (zoom and document size) appears only once the canvas has the decoded pixels, so it
    // proves the background decode reached the canvas.
    let shown = settle_until(&mut fixture, |t| t.iter().any(|s| s == "64 px x 48 px"));
    assert!(shown.iter().any(|t| t == "64 px x 48 px"), "the canvas shows the image and its readout: {shown:?}");
    assert!(shown.iter().any(|t| t.ends_with('%')), "the status bar shows the zoom: {shown:?}");
    let tree = fixture.tree();
    let zoom_slider =
        tree.keys().into_iter().find(|&k| craft::ui::testing::access::name(tree, k) == Some("Zoom") && tree.value_of(k).is_some_and(|v| v.ends_with('%')));
    assert!(zoom_slider.is_some(), "the view bar's zoom slider reads the zoom as a percent");
    assert!(shown.iter().any(|t| t == "photo-t.png \u{b7} 1 / 1"), "the status bar names the image: {shown:?}");
    let info = fixture.by_label("Image Info").expect("the settings column has the image's facts, folded");
    fixture.click(&info).settle();
    let shown = texts(&fixture);
    assert!(shown.iter().any(|t| t.starts_with("64 \u{d7} 48")), "Image Info shows the dimensions: {shown:?}");
    assert!(shown.iter().any(|t| t == "sRGB"), "decoded colour handling is reported: {shown:?}");
    assert!(!shown.iter().any(|t| t == "Open an image to begin"));
}

#[test]
fn the_enhanced_side_says_there_is_no_result_instead_of_showing_one() {
    let dir = tempfile::tempdir().unwrap();
    let path = real_png(dir.path(), 16, 16);
    let (mut fixture, app) = window();
    dispatch(&app, Command::FileOpen { paths: vec![path] });
    dispatch(&app, Command::ViewSetComparison { mode: ComparisonMode::Enhanced });
    let shown = settle_until(&mut fixture, |t| t.iter().any(|s| s == "No enhanced result"));
    assert!(shown.iter().any(|t| t == "No enhanced result"), "{shown:?}");
}

#[test]
fn an_undecodable_file_reports_its_error_in_the_viewport() {
    let dir = tempfile::tempdir().unwrap();
    let good = real_png(dir.path(), 8, 8);
    // Same valid header, pixel data cut off: the header probe opens it, the decode fails.
    let bytes = std::fs::read(&good).unwrap();
    let cut = dir.path().join("cut.png");
    std::fs::write(&cut, &bytes[..bytes.len() - 20]).unwrap();
    let (mut fixture, app) = window();
    dispatch(&app, Command::FileOpen { paths: vec![cut] });
    let shown = settle_until(&mut fixture, |t| t.iter().any(|s| s.starts_with("This image could not be shown")));
    assert!(shown.iter().any(|t| t.starts_with("This image could not be shown")), "{shown:?}");
}

fn run(app: &Shared, command: impl Into<craft::menu::CommandRef>) {
    if let Some(app) = app.borrow_mut().as_mut() {
        app.run_command(&command.into());
    }
}

/// On Windows and Linux (no system menu bar), the framework's in-window bar shows the menus.
#[test]
fn the_in_window_menu_bar_shows_the_menus() {
    let (mut fixture, _app) = window();
    fixture.os(craft::host::target::Os::Linux);
    fixture.settle();
    let shown = texts(&fixture);
    for title in ["File", "View", "Window", "Help"] {
        assert!(shown.iter().any(|t| t == title), "{title} menu: {shown:?}");
    }
}

#[test]
fn preferences_opens_with_its_pages_and_settings() {
    let (mut fixture, app) = window();
    run(&app, AppCommands::Preferences);
    let shown = settle_until(&mut fixture, |t| t.iter().any(|s| s == "Appearance"));
    for text in ["Interface", "Enhancement", "Appearance"] {
        assert!(shown.iter().any(|t| t == text), "{text}: {shown:?}");
    }
}

/// Preferences → Models shows the folder models download to and what the choice means; a folder typed and applied is
/// where models go from then on, by keyboard, and Reset Section brings the default back.
#[test]
fn preferences_chooses_the_models_folder_and_goes_back_to_the_default() {
    let dir = tempfile::tempdir().unwrap();
    let inference = repixel_inference::Inference::with_store(dir.path().join("ai").join("connections.json")).unwrap();
    let default = inference.models_folder().unwrap().default;
    let (mut fixture, app) = window_over(Services::standard(Some(inference)), None);
    let folder_now = |app: &Shared| match app.borrow_mut().as_mut().unwrap().engine_query(Command::ModelsFolder) {
        Ok(repixel_engine::Outcome::ModelsFolder { folder, chosen, .. }) => (folder, chosen),
        other => panic!("{other:?}"),
    };
    run(&app, AppCommands::Preferences);
    settle_until(&mut fixture, |t| t.iter().any(|s| s == "Models"));
    let page = fixture.by_label("Models").expect("Preferences has a Models page");
    fixture.click(&page).settle();
    let shown = texts(&fixture);
    assert!(shown.iter().any(|t| t.contains("installed models stay where they are")), "what the choice means: {shown:?}");
    let chosen = dir.path().join("big disk");
    let field = fixture.by_label("Models folder").expect("the folder field is named by its label");
    fixture.click(&field).settle();
    // Tab commits the field (Enter would press OK, which applies and closes the window).
    fixture.type_text(&chosen.to_string_lossy()).key(craft::egui::Key::Tab, craft::egui::Modifiers::NONE).settle();
    assert!(!folder_now(&app).1, "nothing changes before Apply");
    let apply = fixture.by_label("Apply").expect("Apply");
    fixture.click(&apply).settle();
    let (folder, is_chosen) = folder_now(&app);
    assert!(is_chosen && folder.ends_with("big disk"), "{folder:?}");
    assert!(texts(&fixture).iter().any(|t| t.starts_with("Models download to")), "the change is said");
    let reset = fixture.by_label("Reset Section").expect("a way back to the default");
    fixture.click(&reset).settle();
    let apply = fixture.by_label("Apply").expect("Apply");
    fixture.click(&apply).settle();
    let (folder, is_chosen) = folder_now(&app);
    assert!(!is_chosen && folder == default, "{folder:?}");
    assert!(chosen.is_dir(), "the folder chosen before is left as it is");
}

#[test]
fn about_names_the_app_and_its_version() {
    let (mut fixture, app) = window();
    run(&app, AppCommands::About);
    let shown = settle_until(&mut fixture, |t| t.iter().any(|s| s.contains(env!("CARGO_PKG_VERSION"))));
    assert!(shown.iter().any(|t| t.contains(env!("CARGO_PKG_VERSION"))), "{shown:?}");
}

/// Settings and the window's regions survive a restart: a hidden settings column stays hidden, and the stored
/// appearance and starting scale are read back.
#[test]
fn settings_and_the_hidden_regions_survive_a_restart() {
    let dir = tempfile::tempdir().unwrap();
    let (mut store, _) = SettingsStore::<Prefs>::open(Location::Dir(dir.path().to_path_buf()));
    store.update(|p| {
        p.interface.appearance = "light".into();
        p.enhancement.default_scale = "2".into();
    });
    {
        let (mut fixture, app) = window_with(Some(store));
        fixture.settle();
        let _picture = open_an_image(&mut fixture, &app);
        assert!(texts(&fixture).iter().any(|t| t == "AI Model"), "the settings column shows once an image is open");
        run(&app, PanelCommands::Enhancement);
        fixture.settle();
        assert!(!texts(&fixture).iter().any(|t| t == "AI Model"), "the settings column is hidden");
        let _ = app.borrow_mut().as_mut().unwrap().close_requested();
    }
    let (store, _) = SettingsStore::<Prefs>::open(Location::Dir(dir.path().to_path_buf()));
    assert!(!store.get().interface.side_panel, "the hidden settings column was saved");
    let (mut fixture, app) = window_with(Some(store));
    fixture.settle();
    let _picture = open_an_image(&mut fixture, &app);
    assert!(!texts(&fixture).iter().any(|t| t == "AI Model"), "the settings column is still hidden, an image open");
    let app = app.borrow();
    let app = app.as_ref().unwrap();
    assert_eq!(app.settings().interface.appearance, "light");
    assert_eq!(app.engine().state().current().scale, repixel_core::ScaleRequest::Factor { factor: 2.0 });
}

/// On macOS the menus belong in the system menu bar: the window draws no in-window bar.
#[test]
fn macos_draws_no_in_window_menu_bar() {
    let (mut fixture, _app) = window();
    fixture.os(craft::host::target::Os::Mac);
    fixture.settle();
    let shown = texts(&fixture);
    assert!(!shown.iter().any(|t| t == "Help"), "{shown:?}");
}

/// Where RePixel draws the window's frame itself (Windows, and Linux desktops that leave it to the app), the title
/// bar's Close button asks the window to close, as File › Quit does: the framework's bar only reports the click
/// (issue #7). The window is given Windows' caption buttons, as the app's frame decision gives it there.
#[test]
fn the_title_bars_close_button_asks_the_window_to_close() {
    use craft::window::policy::{CaptionFamily, Captions, Decision, Desktop, DesktopKind, Frame};
    let ctx = craft::egui::Context::default();
    // The accessibility tree, to find the Close button by its name.
    ctx.enable_accesskit();
    let captions = Captions { family: CaptionFamily::Windows, layout: craft::window::Layout::default() };
    let desktop = Desktop { kind: DesktopKind::Other, ssd: None, gtk_theme: None, icon_theme: None };
    let decision = Decision { frame: Frame::Integrated(captions), overridden: None, desktop };
    let system = Arc::new(craft::window::system::NoWindows);
    craft::ui::install(&ctx, craft::ui::InstallSpec::new(craft::host::target::ShellInfo::default(), system).frame(decision)).unwrap();
    let mut frames = craft::ui::testing::Frames::over(ctx.clone());
    frames.screen(craft::egui::Vec2::new(1280.0, 800.0));
    let mut app = RePixelApp::new(Engine::new(Services::standard(None)), Tr::english()).with_host(&ctx);
    let asked = std::cell::Cell::new(false);
    let mut show = |ui: &mut craft::egui::Ui| {
        app.show(ui);
        // What the window was asked to do in this pass, before the frame hands it on.
        if ui.ctx().viewport(|v| v.commands.contains(&craft::egui::ViewportCommand::Close)) {
            asked.set(true);
        }
    };
    for _ in 0..3 {
        frames.frame(vec![], &mut show);
    }
    assert!(!asked.get(), "nothing asked the window to close yet");
    let tree = frames.tree();
    let close = tree
        .keys()
        .into_iter()
        .find(|&k| craft::ui::testing::access::name(&tree, k) == Some("Close"))
        .and_then(|k| tree.bounds_of(k))
        .expect("the title bar has a Close button");
    craft::ui::testing::pointer::click(&mut frames, close.center(), &mut show);
    assert!(asked.get(), "Close was clicked, yet the window was not asked to close");
}

/// A stand-in model: nearest neighbour at 4×, each tile done at once.
struct Nearest;

struct Done(Option<(Vec<u8>, u32, u32)>);

impl repixel_enhancement::RunningTile for Done {
    fn poll(&mut self) -> repixel_enhancement::TilePoll {
        match self.0.take() {
            Some((rgb, width, height)) => repixel_enhancement::TilePoll::Done { rgb, width, height },
            None => repixel_enhancement::TilePoll::Failed("polled twice".into()),
        }
    }

    fn cancel(&self) {}
}

impl repixel_enhancement::TileRunner for Nearest {
    fn ready(&self) -> Result<String, String> {
        Ok("Stand-in model".into())
    }

    fn context(&self) -> u32 {
        0
    }

    fn max_tile_pixels(&self) -> u64 {
        256 * 256
    }

    fn scale(&self) -> u32 {
        4
    }

    fn start(&self, rgb: Vec<u8>, w: u32, h: u32) -> Result<Box<dyn repixel_enhancement::RunningTile>, String> {
        let mut out = Vec::with_capacity(rgb.len() * 16);
        for y in 0..h * 4 {
            for x in 0..w * 4 {
                let i = (((y / 4) * w + x / 4) * 3) as usize;
                out.extend_from_slice(&rgb[i..i + 3]);
            }
        }
        Ok(Box::new(Done(Some((out, w * 4, h * 4)))))
    }
}

#[test]
fn an_enhanced_result_is_compared_split_and_exported_beside_its_source() {
    let dir = tempfile::tempdir().unwrap();
    let path = real_png(dir.path(), 40, 30);
    let (mut fixture, app) = window_over(Services::standard(None).with_upscaler(Arc::new(Nearest)), None);
    dispatch(&app, Command::FileOpen { paths: vec![path] });
    let shown = settle_until(&mut fixture, |t| t.iter().any(|s| s == "40 px x 30 px"));
    assert!(shown.iter().any(|t| t.starts_with("Stand-in model")), "the panel names the model: {shown:?}");
    run(&app, EnhanceCommands::Run);
    // The canvas's document becomes the result (4×), and the comparison opens split.
    let shown = settle_until(&mut fixture, |t| t.iter().any(|s| s == "160 px x 120 px"));
    assert!(shown.iter().any(|t| t == "160 px x 120 px"), "the result is on the canvas: {shown:?}");
    assert!(shown.iter().any(|t| t.starts_with("160 \u{d7} 120")), "the panel reports the result: {shown:?}");
    let mode = app.borrow().as_ref().map(|a| a.engine().state().comparison);
    assert_eq!(mode, Some(ComparisonMode::Split));
    // The divider is a named slider that the keyboard moves once it has focus.
    let divider = fixture.by_label("Split position").expect("the split divider is in the accessibility tree");
    fixture.click(&divider).settle();
    fixture.key(craft::egui::Key::ArrowRight, craft::egui::Modifiers::NONE).settle();
    let moved = fixture.by_label("Split position").expect("still there");
    assert!(moved.center().x > divider.center().x, "the right arrow moves the divider right");
    run(&app, EnhanceCommands::Export);
    fixture.settle();
    let export = fixture.by_label("Export").expect("Export opens the export window");
    fixture.click(&export).settle();
    let shown = settle_until(&mut fixture, |t| t.iter().any(|s| s.starts_with("Saved as")));
    assert!(shown.iter().any(|t| t == "Saved as photo-t-repixel.png"), "{shown:?}");
    assert!(dir.path().join("photo-t-repixel.png").is_file());
}

#[test]
fn enhance_all_saves_each_result_and_the_queue_shows_where_each_stands() {
    let dir = tempfile::tempdir().unwrap();
    let first = real_png(dir.path(), 20, 12);
    let second = real_png(dir.path(), 12, 20);
    let config = tempfile::tempdir().unwrap();
    let (mut store, _) = SettingsStore::<Prefs>::open(Location::Dir(config.path().to_path_buf()));
    store.update(|p| p.export.save_automatically = true);
    let (mut fixture, app) = window_over(Services::standard(None).with_upscaler(Arc::new(Nearest)), Some(store));
    dispatch(&app, Command::FileOpen { paths: vec![first, second] });
    settle_until(&mut fixture, |t| t.iter().any(|s| s.starts_with("Stand-in model")));
    run(&app, EnhanceCommands::RunAll);
    let shown = settle_until(&mut fixture, |t| t.iter().filter(|s| *s == "Saved").count() == 2);
    assert_eq!(shown.iter().filter(|t| *t == "Saved").count(), 2, "both rows of the image list say they were saved: {shown:?}");
    let files = std::fs::read_dir(dir.path()).unwrap().count();
    assert_eq!(files, 4, "two originals and two results, nothing overwritten");
}

#[test]
fn enhance_and_export_follow_the_selection_and_enhance_runs_every_selected_image() {
    let dir = tempfile::tempdir().unwrap();
    let (first, second) = (real_png(dir.path(), 20, 12), real_png(dir.path(), 12, 20));
    let (mut fixture, app) = window_over(Services::standard(None).with_upscaler(Arc::new(Nearest)), None);
    dispatch(&app, Command::FileOpen { paths: vec![first, second] });
    let shown = settle_until(&mut fixture, |t| t.iter().any(|s| s == "Enhance this image"));
    assert!(shown.iter().any(|t| t == "Export 1 image"), "one image selected: {shown:?}");
    let ids: Vec<_> = app.borrow().as_ref().unwrap().engine().state().images.iter().map(|i| i.id).collect();
    dispatch(&app, Command::ImageSelectMany { ids, lead: None });
    let shown = settle_until(&mut fixture, |t| t.iter().any(|s| s == "Enhance 2 images"));
    assert!(shown.iter().any(|t| t == "Enhance 2 images") && shown.iter().any(|t| t == "Export 2 images"), "{shown:?}");
    let enhance = fixture.by_label("Enhance 2 images").expect("the viewport's corner holds Enhance");
    fixture.click(&enhance).settle();
    let shown = settle_until(&mut fixture, |t| t.iter().filter(|s| *s == "Done").count() == 2);
    assert_eq!(shown.iter().filter(|t| *t == "Done").count(), 2, "both selected images were enhanced: {shown:?}");
}

#[test]
fn the_image_list_stays_hidden_until_images_are_opened_and_opens_for_them() {
    let dir = tempfile::tempdir().unwrap();
    let (first, second) = (real_png(dir.path(), 20, 12), real_png(dir.path(), 12, 20));
    let (mut fixture, app) = window_over(Services::standard(None).with_upscaler(Arc::new(Nearest)), None);
    fixture.settle();
    assert!(fixture.by_label("Queue").is_none(), "no image list while no image is open");
    dispatch(&app, Command::FileOpen { paths: vec![first] });
    settle_until(&mut fixture, |t| t.iter().any(|s| s.starts_with("Stand-in model")));
    assert!(fixture.by_label("Queue").is_some(), "opening an image shows the list");
    let hide = fixture.by_label("Hide Image List").unwrap();
    fixture.click(&hide).settle();
    assert!(fixture.by_label("Queue").is_none());
    dispatch(&app, Command::FileOpen { paths: vec![second] });
    settle_until(&mut fixture, |t| t.iter().any(|s| s == "2 images"));
    assert!(fixture.by_label("Queue").is_some(), "adding images shows the list again");
}

#[test]
fn the_image_list_hides_from_the_view_bar_resizes_from_its_divider_and_scrolls_instead_of_growing() {
    let dir = tempfile::tempdir().unwrap();
    let first = real_png(dir.path(), 20, 12);
    let (mut fixture, app) = window_over(Services::standard(None).with_upscaler(Arc::new(Nearest)), None);
    dispatch(&app, Command::FileOpen { paths: vec![first] });
    settle_until(&mut fixture, |t| t.iter().any(|s| s.starts_with("Stand-in model")));
    let list = |fixture: &Fixture| fixture.by_label("Queue").expect("the image list shows").rect.height();
    let at_first = list(&fixture);
    let more: Vec<PathBuf> = (0..12).map(|_| real_png(dir.path(), 12, 8)).collect();
    dispatch(&app, Command::FileOpen { paths: more });
    settle_until(&mut fixture, |t| t.iter().any(|s| s == "13 images"));
    assert!((list(&fixture) - at_first).abs() < 1.0, "more images scroll in the list; it does not grow");
    // The divider above the view bar sets the list's height, by the keyboard too.
    let divider = fixture.by_label("Resize image list").expect("the divider is in the accessibility tree");
    fixture.click(&divider).settle();
    for _ in 0..5 {
        fixture.key(craft::egui::Key::ArrowUp, craft::egui::Modifiers::NONE).settle();
    }
    assert!(list(&fixture) > at_first + 1.0, "moving the divider up makes the list taller");
    // The arrow at the start of the view bar hides the list and brings it back, at the height it was given.
    let taller = list(&fixture);
    let hide = fixture.by_label("Hide Image List").expect("the view bar's arrow hides the list");
    fixture.click(&hide).settle();
    assert!(fixture.by_label("Queue").is_none(), "the list is hidden");
    assert!(fixture.by_label("Open Images\u{2026}").is_some(), "the view bar stays");
    let show = fixture.by_label("Show Image List").expect("the arrow brings it back");
    fixture.click(&show).settle();
    assert!((list(&fixture) - taller).abs() < 1.0, "the list comes back at its height");
}

#[test]
fn export_asks_for_its_choices_in_a_window_and_keeps_them_only_when_exporting() {
    let dir = tempfile::tempdir().unwrap();
    let path = real_png(dir.path(), 20, 12);
    let (mut fixture, app) = window_over(Services::standard(None).with_upscaler(Arc::new(Nearest)), None);
    dispatch(&app, Command::FileOpen { paths: vec![path] });
    settle_until(&mut fixture, |t| t.iter().any(|s| s.starts_with("Stand-in model")));
    assert!(fixture.by_label("JPEG").is_none(), "the settings column has no export choices");
    run(&app, EnhanceCommands::Run);
    settle_until(&mut fixture, |t| t.iter().any(|s| s == "Done"));
    let format = |app: &Shared| app.borrow().as_ref().map(|a| a.settings().export.format.clone());
    // Cancel leaves the choices as they were and writes nothing.
    let open = fixture.by_label("Export 1 image").expect("Export at the panel's foot");
    fixture.click(&open).settle();
    let jpeg = fixture.by_label("JPEG").expect("the window offers the formats");
    fixture.click(&jpeg).settle();
    let cancel = fixture.by_label("Cancel").expect("the window can be left");
    fixture.click(&cancel).settle();
    assert!(fixture.by_label("JPEG").is_none(), "the window closed");
    assert_eq!(format(&app).as_deref(), Some("png"), "a cancelled choice is not kept");
    // Export keeps them and writes the result with them.
    let open = fixture.by_label("Export 1 image").unwrap();
    fixture.click(&open).settle();
    let jpeg = fixture.by_label("JPEG").unwrap();
    fixture.click(&jpeg).settle();
    let export = fixture.by_label("Export").expect("the window exports");
    fixture.click(&export).settle();
    settle_until(&mut fixture, |t| t.iter().any(|s| s.starts_with("Saved as")));
    assert_eq!(format(&app).as_deref(), Some("jpeg"), "the choice made for this export is kept for the next");
    assert!(dir.path().join("photo-t-repixel.jpg").is_file(), "the result was written as JPEG");
}

#[test]
fn keeping_file_dates_is_chosen_by_keyboard_in_the_export_window_and_says_when_they_could_not_be_kept() {
    use craft::egui::{Key, Modifiers};
    use craft::ui::testing::access::{focused_key, name};
    let dir = tempfile::tempdir().unwrap();
    let path = real_png(dir.path(), 20, 12);
    let taken = std::time::UNIX_EPOCH + Duration::from_secs(1_000_000_000);
    std::fs::File::options().write(true).open(&path).unwrap().set_modified(taken).unwrap();
    let (mut fixture, app) = window_over(Services::standard(None).with_upscaler(Arc::new(Nearest)), None);
    dispatch(&app, Command::FileOpen { paths: vec![path.clone()] });
    settle_until(&mut fixture, |t| t.iter().any(|s| s.starts_with("Stand-in model")));
    run(&app, EnhanceCommands::Run);
    settle_until(&mut fixture, |t| t.iter().any(|s| s == "Done"));
    let kept = |app: &Shared| app.borrow().as_ref().map(|a| a.settings().export.keep_file_date);
    let modified = |name: &str| std::fs::metadata(dir.path().join(name)).and_then(|m| m.modified()).ok();
    assert_eq!(kept(&app), Some(false), "off until it is chosen");
    let open = fixture.by_label("Export 1 image").expect("Export at the panel's foot");
    fixture.click(&open).settle();
    let on_the_box = |fixture: &Fixture| name(fixture.tree(), focused_key(fixture.tree())).is_some_and(|n| n.starts_with("Keep the original file's"));
    for _ in 0..20 {
        if on_the_box(&fixture) {
            break;
        }
        fixture.key(Key::Tab, Modifiers::NONE).settle();
    }
    assert!(on_the_box(&fixture), "Tab reaches the check box");
    fixture.key(Key::Space, Modifiers::NONE).settle();
    let export = fixture.by_label("Export").expect("the window exports");
    fixture.click(&export).settle();
    settle_until(&mut fixture, |t| t.iter().any(|s| s == "Saved"));
    assert_eq!(kept(&app), Some(true), "the choice is kept for the next export");
    assert_eq!(modified("photo-t-repixel.png"), Some(taken));
    // With the original gone the result is still saved, and the window says what it lacks.
    std::fs::remove_file(&path).unwrap();
    let open = fixture.by_label("Export 1 image").unwrap();
    fixture.click(&open).settle();
    let export = fixture.by_label("Export").unwrap();
    fixture.click(&export).settle();
    let shown = settle_until(&mut fixture, |t| t.iter().any(|s| s == "Saved, with a note"));
    assert!(shown.iter().any(|t| t.starts_with("Note:")), "the panel says what was not kept: {shown:?}");
    assert!(modified("photo-t-repixel-2.png").is_some(), "the result is there");
}

#[test]
fn the_place_is_offered_only_with_the_photos_information_and_starts_off() {
    let dir = tempfile::tempdir().unwrap();
    let path = real_png(dir.path(), 20, 12);
    let (mut fixture, app) = window_over(Services::standard(None).with_upscaler(Arc::new(Nearest)), None);
    dispatch(&app, Command::FileOpen { paths: vec![path] });
    settle_until(&mut fixture, |t| t.iter().any(|s| s.starts_with("Stand-in model")));
    run(&app, EnhanceCommands::Run);
    settle_until(&mut fixture, |t| t.iter().any(|s| s == "Done"));
    let chosen = |app: &Shared| app.borrow().as_ref().map(|a| a.settings().export_spec().photo_info);
    assert_eq!(chosen(&app), Some(PhotoInfo::None), "off until it is chosen");
    let open = fixture.by_label("Export 1 image").expect("Export at the panel's foot");
    fixture.click(&open).settle();
    assert!(fixture.by_label("Include where the photo was taken").is_none());
    let info = fixture.by_label("Keep the photo's information").expect("the window offers the photo's information");
    fixture.click(&info).settle();
    assert!(fixture.by_label("Include where the photo was taken").is_some(), "the place is a choice of its own");
    let export = |fixture: &mut Fixture| {
        let export = fixture.by_label("Export").expect("the window exports");
        fixture.click(&export).settle();
        settle_until(fixture, |t| t.iter().any(|s| s == "Saved"));
    };
    export(&mut fixture);
    assert_eq!(chosen(&app), Some(PhotoInfo::WithoutLocation), "the place is left out unless it is chosen");
    let open = fixture.by_label("Export 1 image").unwrap();
    fixture.click(&open).settle();
    let place = fixture.by_label("Include where the photo was taken").expect("the first choice was kept");
    fixture.click(&place).settle();
    export(&mut fixture);
    assert_eq!(chosen(&app), Some(PhotoInfo::WithLocation));
}

#[test]
fn the_check_boxes_add_images_to_the_selection_and_take_them_out() {
    let dir = tempfile::tempdir().unwrap();
    let (first, second) = (real_png(dir.path(), 20, 12), real_png(dir.path(), 12, 20));
    let name = second.file_name().and_then(|n| n.to_str()).unwrap().to_owned();
    let (mut fixture, app) = window_over(Services::standard(None).with_upscaler(Arc::new(Nearest)), None);
    dispatch(&app, Command::FileOpen { paths: vec![first, second] });
    settle_until(&mut fixture, |t| t.iter().any(|s| s == "Enhance this image"));
    let selected = |app: &Shared| app.borrow().as_ref().map_or(0, |a| a.engine().state().selection.len());
    let check = fixture.by_label(&format!("Select {name}")).expect("each row has a check box");
    fixture.click(&check).settle();
    assert_eq!(selected(&app), 2, "checking a row adds its image to the selection");
    assert!(texts(&fixture).iter().any(|t| t == "Enhance 2 images"));
    let check = fixture.by_label(&format!("Select {name}")).unwrap();
    fixture.click(&check).settle();
    assert_eq!(selected(&app), 1, "clearing it takes the image out");
    let all = fixture.by_label("Select all images").expect("the header has a check box for every image");
    fixture.click(&all).settle();
    assert_eq!(selected(&app), 2, "the header's box selects every image");
    let all = fixture.by_label("Select all images").unwrap();
    fixture.click(&all).settle();
    assert_eq!(selected(&app), 1, "clearing it leaves only the image shown");
}

#[test]
fn a_custom_width_sets_the_output_size() {
    let dir = tempfile::tempdir().unwrap();
    let path = real_png(dir.path(), 40, 30);
    let (mut fixture, app) = window_over(Services::standard(None).with_upscaler(Arc::new(Nearest)), None);
    dispatch(&app, Command::FileOpen { paths: vec![path] });
    settle_until(&mut fixture, |t| t.iter().any(|s| s == "40 px x 30 px"));
    open_section(&mut fixture, "Size");
    let custom = fixture.by_label("Custom").expect("the scale control has a custom size");
    fixture.click(&custom).settle();
    let width = fixture.by_label("Width").expect("a width field once the size is custom");
    fixture.click(&width).settle();
    fixture.key(craft::egui::Key::A, craft::egui::Modifiers::COMMAND).type_text("100").key(craft::egui::Key::Enter, craft::egui::Modifiers::NONE).settle();
    let request = app.borrow().as_ref().map(|a| a.engine().state().current().scale);
    assert_eq!(request, Some(repixel_core::ScaleRequest::Width { width: 100 }));
    let shown = texts(&fixture);
    assert!(shown.iter().any(|t| t.starts_with("100 \u{d7} 75")), "the output follows the width, in proportion: {shown:?}");
}

#[test]
fn the_panel_chooses_the_model_and_the_real_detail() {
    let dir = tempfile::tempdir().unwrap();
    let path = real_png(dir.path(), 40, 30);
    let (mut fixture, app) = window_over(Services::standard(None).with_upscaler(Arc::new(Nearest)), None);
    dispatch(&app, Command::FileOpen { paths: vec![path] });
    settle_until(&mut fixture, |t| t.iter().any(|s| s.starts_with("Stand-in model")));
    let web = fixture.by_label("Web photo").expect("the model choice is in the panel");
    fixture.click(&web).settle();
    let model = app.borrow().as_ref().map(|a| a.engine().state().current().model);
    assert_eq!(model, Some(repixel_core::UpscaleModel::WebPhoto));
    let shown = texts(&fixture);
    assert!(shown.iter().any(|t| t == "No model available"), "a model that is not installed says so: {shown:?}");
    open_section(&mut fixture, "Size");
    let half = fixture.by_label("\u{bd}").expect("the real-detail choice is in the panel");
    fixture.click(&half).settle();
    let detail = app.borrow().as_ref().map(|a| a.engine().state().current().detail);
    assert_eq!(detail, Some(repixel_core::SourceDetail::Shrink { factor: 2 }));
}

#[test]
fn a_model_that_is_not_installed_says_what_it_is_before_its_download() {
    let (mut fixture, app) = window_over(Services::standard(None).with_upscaler(Arc::new(Nearest)), None);
    let _picture = open_an_image(&mut fixture, &app);
    let shown = settle_until(&mut fixture, |t| t.iter().any(|s| s.starts_with("Download Web photo")));
    let label = shown.iter().find(|s| s.starts_with("Download Web photo")).cloned().expect("the model that is not installed offers its download");
    assert!(label.ends_with("MB)\u{2026}"), "the button says how much it fetches and that a window comes first: {label}");
    assert!(!shown.iter().any(|t| t.starts_with("Download General")), "an installed model offers none: {shown:?}");
    let button = fixture.by_label(&label).expect("the download is a button");
    fixture.click(&button).settle();
    // The window names the model and its maker; its licence and training are a click away, and nothing has started.
    let shown = texts(&fixture);
    assert!(shown.iter().any(|t| t == "4xNomosWebPhoto RealPLKSR") && shown.iter().any(|t| t == "by Philip Hofmann"), "the model and its maker: {shown:?}");
    assert!(!shown.iter().any(|t| t == "I accept these terms for my own use"), "its terms need no acceptance: {shown:?}");
    assert!(app.borrow().as_ref().is_some_and(|a| a.last_error().is_none() && a.engine().state().jobs.is_empty()), "nothing started");
    let details = fixture.by_label("Model details").expect("the window has a Model details tab");
    fixture.click(&details).settle();
    let shown = texts(&fixture);
    assert!(shown.iter().any(|t| t == "CC-BY-4.0") && shown.iter().any(|t| t.contains("Nomos-v2")), "its licence and training: {shown:?}");
    // Without the shared AI layer (this test's engine) the confirmed download is refused, and the window says why.
    let download = fixture.by_label("Download").expect("the window has a Download button");
    fixture.click(&download).settle();
    let error = app.borrow().as_ref().and_then(|a| a.last_error().map(str::to_owned));
    assert!(error.is_some_and(|e| e.contains("not available")), "the download was asked for");
}

#[test]
fn with_the_general_model_installed_the_denoise_download_names_only_the_file_it_still_needs() {
    let (mut fixture, app) = window_over(Services::standard(None).with_upscaler(Arc::new(Nearest)), None);
    let _picture = open_an_image(&mut fixture, &app);
    settle_until(&mut fixture, |t| t.iter().any(|s| s == "Adjustments"));
    open_section(&mut fixture, "Adjustments");
    let shown = settle_until(&mut fixture, |t| t.iter().any(|s| s.starts_with("Download Denoise Weights")));
    let label = shown.iter().find(|s| s.starts_with("Download Denoise Weights")).cloned().expect("its download is offered");
    let button = fixture.by_label(&label).expect("the download is a button");
    fixture.click(&button).settle();
    let files = fixture.by_label("Files and licences").expect("the window lists its files");
    fixture.click(&files).settle();
    let shown = texts(&fixture);
    assert!(shown.iter().any(|t| t == "realesr-general-wdn-x4v3.pth"), "the denoise weights: {shown:?}");
    assert!(!shown.iter().any(|t| t == "realesr-general-x4v3.pth"), "not the model that is there already: {shown:?}");
}

#[test]
fn only_opening_the_download_dialog_recovers_abandoned_imports() {
    let dir = tempfile::tempdir().unwrap();
    let inference = repixel_inference::Inference::with_store(dir.path().join("ai/connections.json")).unwrap();
    let stage = inference.models_folder().unwrap().folder.join(repixel_inference::WEIGHTS_FOLDER).join(".repixel-import-0123456789ab");
    std::fs::create_dir_all(&stage).unwrap();
    let partial = stage.join("weights.part");
    std::fs::write(&partial, b"interrupted").unwrap();
    let (mut fixture, app) = window_over(Services::standard(Some(inference)), None);
    assert!(partial.exists(), "startup must leave the copy alone");
    let query = Command::ModelsTerms { model: repixel_engine::DownloadModel::FineDetail };
    app.borrow_mut().as_mut().unwrap().engine_query(query).unwrap();
    assert_eq!(std::fs::read(&partial).unwrap(), b"interrupted");
    let _picture = open_an_image(&mut fixture, &app);
    let shown = settle_until(&mut fixture, |t| t.iter().any(|s| s.starts_with("Download Fine detail")));
    let label = shown.iter().find(|s| s.starts_with("Download Fine detail")).unwrap();
    let button = fixture.by_label(label).unwrap();
    fixture.click(&button).settle();
    assert!(!stage.exists());
}

#[test]
fn the_fine_detail_model_says_what_it_is_and_its_download_shows_what_it_needs_first() {
    let (mut fixture, app) = window_over(Services::standard(None).with_upscaler(Arc::new(Nearest)), None);
    let _picture = open_an_image(&mut fixture, &app);
    let shown = settle_until(&mut fixture, |t| t.iter().any(|s| s.starts_with("Download Fine detail")));
    assert!(shown.iter().any(|t| t == "Slow \u{b7} draws new detail"), "the list says it is slow and generative: {shown:?}");
    let label = shown.iter().find(|s| s.starts_with("Download Fine detail")).cloned().expect("its download is offered");
    assert!(label.ends_with("GB)\u{2026}"), "the button says how much it fetches and that a window comes first: {label}");
    let button = fixture.by_label(&label).expect("the download is a button");
    fixture.click(&button).settle();
    // A window first, with what installing needs of the computer and how long the model takes; nothing asked yet.
    let shown = texts(&fixture);
    let row = |label: &str, needs: &str| shown.iter().any(|t| t == label) && shown.iter().any(|t| t == needs);
    let disk = |t: &String| t.starts_with("Needs ") && t.ends_with(" GB while installing");
    assert!(shown.iter().any(|t| t == "Disk space") && shown.iter().any(disk), "the disk it needs: {shown:?}");
    if cfg!(windows) {
        // A PC: its graphics card's own memory and the PC's.
        assert!(row("Graphics card", "Needs 4 GB of its own"), "the card it needs: {shown:?}");
    }
    // The version for this computer is the one shown first: the light one on a PC with too little memory for the full one.
    let light = repixel_inference::recommended_fine_detail() == repixel_core::FineDetailVersion::Light;
    let (memory, name, size) = if light {
        ("Needs 7 GiB reported", "Kandinsky ImageSR 2.0 Flash", "About 2 billion")
    } else {
        (if cfg!(target_os = "macos") { "Needs 16 GiB reported" } else { "Needs 15 GiB reported" }, "Kandinsky ImageSR 2.0", "About 4 billion")
    };
    assert!(row("Memory", memory), "the memory it needs: {shown:?}");
    // The model is named under the title; what it is waits on its own tab.
    assert!(shown.iter().any(|t| t == name), "the model's name: {shown:?}");
    assert!(!shown.iter().any(|t| t == size), "its details are on their own tab: {shown:?}");
    let measured_on = if cfg!(target_os = "macos") { "on an Apple M4" } else { "on an RTX 3070" };
    assert_eq!(shown.iter().any(|t| t.contains(measured_on)), cfg!(any(windows, target_os = "macos")), "how long it takes: {shown:?}");
    assert!(!shown.iter().any(|t| t == "I accept these terms for my own use"), "its terms need no acceptance: {shown:?}");
    assert!(app.borrow().as_ref().is_some_and(|a| a.last_error().is_none() && a.engine().state().jobs.is_empty()), "nothing started");
    let details = fixture.by_label("Model details").expect("the window has a Model details tab");
    fixture.click(&details).settle();
    let shown = texts(&fixture);
    assert!(shown.iter().any(|t| t == size) && shown.iter().any(|t| t == "8-bit weights"), "the model's size and precision: {shown:?}");
    assert!(!shown.iter().any(disk), "the overview gives way to the details: {shown:?}");
    let cancel = fixture.by_label("Cancel").expect("the window can be cancelled");
    fixture.click(&cancel).settle();
    assert!(!texts(&fixture).iter().any(|t| t == name), "cancelled, the window is gone");
    assert!(app.borrow().as_ref().is_some_and(|a| a.engine().state().jobs.is_empty()), "and nothing was downloaded");
}

#[test]
fn fine_detail_sets_its_new_detail_by_keyboard_shows_its_time_first_and_says_its_result_was_drawn() {
    let dir = tempfile::tempdir().unwrap();
    let path = real_png(dir.path(), 40, 30);
    let services = Services::standard(None).with_upscaler(Arc::new(Nearest)).with_upscaler_for(repixel_core::UpscaleModel::FineDetail, Arc::new(Nearest));
    let (mut fixture, app) = window_over(services, None);
    dispatch(&app, Command::FileOpen { paths: vec![path] });
    settle_until(&mut fixture, |t| t.iter().any(|s| s == "40 px x 30 px"));
    let fine = fixture.by_label("Fine detail").expect("the model is in the list");
    fixture.click(&fine).settle();
    let shown = texts(&fixture);
    let typical = if cfg!(target_os = "macos") { "typical on an Apple M4" } else { "typical on an RTX 3070" };
    assert_eq!(
        shown.iter().any(|t| t.starts_with("About") && t.contains(typical)),
        cfg!(any(windows, target_os = "macos")),
        "its time before it runs: {shown:?}"
    );
    // The strength is a named slider that the arrow keys move a level a press.
    let level = |app: &Shared| {
        let app = app.borrow();
        let state = app.as_ref().unwrap().engine().state();
        state.current().creativity_for(state.fine_detail_version)
    };
    let before = level(&app);
    // Focused directly, as a screen reader focuses it, then the arrow key.
    let slider = fixture.by_label("New detail").expect("the strength is a slider named New detail");
    fixture.access(craft::ui::testing::focus::AccessActionKind::Focus, &slider).settle();
    fixture.key(craft::egui::Key::ArrowRight, craft::egui::Modifiers::NONE).settle();
    assert!(level(&app) == before + 1, "the right arrow draws one level more: {before} → {}", level(&app));
    let shown = texts(&fixture);
    assert!(shown.iter().any(|t| t == "Faithful") && shown.iter().any(|t| t == "Inventive"), "its ends are named: {shown:?}");
    run(&app, EnhanceCommands::Run);
    let shown = settle_until(&mut fixture, |t| t.iter().any(|s| s.starts_with("Detail drawn by a generative model")));
    assert!(
        shown.iter().any(|t| t.starts_with("Detail drawn by a generative model") && t.contains(&format!("{} of 8", level(&app)))),
        "the result says its detail was drawn, and at what level: {shown:?}"
    );
}

/// With both versions of Fine detail installed, its window changes which one runs, and the choice is kept for later
/// sessions; nothing is downloaded. The strength moves to where the version starts.
#[test]
fn fine_detail_changes_to_its_other_version_in_its_window_and_keeps_it() {
    use repixel_core::{FineDetailVersion, UpscaleModel};
    let mut engine = Engine::new(Services::standard(None));
    for version in FineDetailVersion::ALL {
        let terms = engine.execute(Command::ModelsTerms { model: repixel_engine::DownloadModel::upscaler(version.model()) });
        if matches!(terms, Ok(repixel_engine::Outcome::Terms { needs: Some(needs), .. }) if needs.short_of_memory) {
            eprintln!("skipped: this computer has too little memory for {version:?}, so there is nothing to choose");
            return;
        }
    }
    let services = Services::standard(None)
        .with_upscaler(Arc::new(Nearest))
        .with_upscaler_for(UpscaleModel::FineDetail, Arc::new(Nearest))
        .with_upscaler_for(UpscaleModel::FineDetailLight, Arc::new(Nearest));
    let (mut fixture, app) = window_over(services, None);
    let _picture = open_an_image(&mut fixture, &app);
    let press = |fixture: &mut Fixture, label: &str| {
        let control = fixture.by_label(label).unwrap_or_else(|| panic!("{label} is there: {:?}", texts(fixture)));
        fixture.click(&control).settle();
    };
    let strength = |fixture: &Fixture| texts(fixture).into_iter().find(|t| t.contains(" of 8")).expect("the strength is in view");
    press(&mut fixture, "Fine detail");
    let of_the_full = strength(&fixture);
    press(&mut fixture, "Change Version\u{2026}");
    press(&mut fixture, "Light");
    press(&mut fixture, "Use This Version");
    assert_ne!(strength(&fixture), of_the_full, "each version has its own until one is chosen");
    let now = app.borrow();
    let now = now.as_ref().unwrap();
    assert_eq!(now.engine().state().fine_detail_version, FineDetailVersion::Light);
    assert_eq!(now.settings().fine_detail_version(), Some(FineDetailVersion::Light), "kept for later sessions");
    assert!(now.engine().state().jobs.is_empty(), "nothing was downloaded");
}

/// The panel follows the download of either version of Fine detail: one that fails says so beside Fine detail, also
/// where the other version is the one in use.
#[test]
fn a_download_of_fine_details_other_version_is_followed_in_the_panel() {
    let dir = tempfile::tempdir().unwrap();
    let inference = repixel_inference::Inference::with_store(dir.path().join("connections.json")).unwrap();
    let (mut fixture, app) = window_over(Services::standard(Some(inference)), None);
    let picture = open_an_image(&mut fixture, &app);
    let in_use = app.borrow().as_ref().map(|a| a.engine().state().fine_detail_version);
    let other = repixel_core::FineDetailVersion::ALL.into_iter().find(|v| Some(*v) != in_use).unwrap();
    let paths = vec![picture.path().join("photo-t.png")];
    dispatch(&app, Command::ModelsInstallFiles { model: repixel_engine::DownloadModel::upscaler(other.model()), paths, accept_terms: true });
    let shown = settle_until(&mut fixture, |t| t.iter().any(|s| s.starts_with("Download failed:")));
    assert!(shown.iter().any(|t| t.starts_with("Download failed:")), "{shown:?}");
}

/// A model whose files did not arrive says so in a window of its own, over nothing else: what to do, each file with a
/// button that opens it in the browser, and the way to choose it. An install from a wrong file fails as a download
/// does, without the network.
#[test]
fn a_model_whose_files_did_not_arrive_opens_a_window_with_the_way_to_install_it_by_hand() {
    let dir = tempfile::tempdir().unwrap();
    let inference = repixel_inference::Inference::with_store(dir.path().join("connections.json")).unwrap();
    let (mut fixture, app) = window_over(Services::standard(Some(inference)), None);
    let picture = open_an_image(&mut fixture, &app);
    let window = "Install it by hand";
    assert!(!texts(&fixture).iter().any(|t| t == window), "nothing failed");
    run(&app, AppCommands::About);
    fixture.settle();
    let wrong = picture.path().join("photo-t.png");
    let install = || Command::ModelsInstallFiles { model: repixel_engine::DownloadModel::General, paths: vec![wrong.clone()], accept_terms: false };
    dispatch(&app, install());
    let failed = |app: &Shared| app.borrow().as_ref().is_some_and(|a| a.last_error().is_some());
    for _ in 0..300 {
        fixture.settle();
        if failed(&app) {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    fixture.settle();
    assert!(failed(&app) && !texts(&fixture).iter().any(|t| t == window), "it waits for the window that is open");
    fixture.key(craft::egui::Key::Escape, craft::egui::Modifiers::NONE).settle();
    let shown = settle_until(&mut fixture, |t| t.iter().any(|s| s == window));
    assert!(shown.iter().any(|t| t.starts_with("None of the chosen files")), "what went wrong: {shown:?}");
    // Each file has a button of its own name, for those who hear it.
    for file in ["realesr-general-x4v3.pth", "realesr-general-wdn-x4v3.pth"] {
        assert!(shown.iter().any(|t| t == file), "{file}: {shown:?}");
        assert!(fixture.by_label(&format!("Open in Browser: {file}")).is_some(), "{file}");
    }
    assert!(fixture.by_label("Choose Files\u{2026}").is_some() && fixture.by_label("Try Again").is_some());
    let close = fixture.by_label("Close").expect("the window can be closed");
    fixture.click(&close).settle();
    let shown = texts(&fixture);
    assert!(!shown.iter().any(|t| t == window), "closed: {shown:?}");
    assert!(shown.iter().any(|t| t.starts_with("Download failed: None of the chosen files")), "the panel still says why: {shown:?}");
}

/// A stand-in face model that is ready and finds no faces.
struct NoFaces;

impl repixel_enhancement::FaceRestorer for NoFaces {
    fn ready(&self) -> Result<String, String> {
        Ok("Face stand-in".into())
    }

    fn find(&self, _rgb: &[u8], _w: u32, _h: u32) -> Result<Vec<repixel_faces::Face>, String> {
        Ok(Vec::new())
    }

    fn start(&self, _rgb: Vec<u8>) -> Result<Box<dyn repixel_enhancement::RunningTile>, String> {
        Err("no faces to restore".into())
    }
}

#[test]
fn without_the_face_model_the_panel_offers_its_download_and_shows_its_terms_before_it() {
    let (mut fixture, app) = window_over(Services::standard(None).with_upscaler(Arc::new(Nearest)), None);
    let _picture = open_an_image(&mut fixture, &app);
    settle_until(&mut fixture, |t| t.iter().any(|s| s == "Faces"));
    open_section(&mut fixture, "Faces");
    let download = fixture.by_label("Download Face Model\u{2026}").expect("the panel offers the face model's download");
    fixture.click(&download).settle();
    let shown = settle_until(&mut fixture, |t| t.iter().any(|s| s.starts_with("GFPGANv1.4.pth")));
    assert!(shown.iter().any(|t| t.starts_with("GFPGANv1.4.pth")), "the window names each file: {shown:?}");
    assert!(shown.iter().any(|t| t.starts_with("No licence stated")), "and its terms: {shown:?}");
    // Download does nothing until the terms are accepted: the window stays, nothing is asked of the engine.
    let download = fixture.by_label("Download").expect("the window has a Download button");
    fixture.click(&download).settle();
    assert!(texts(&fixture).iter().any(|t| t.starts_with("GFPGANv1.4.pth")), "still open");
    assert!(app.borrow().as_ref().is_some_and(|a| a.last_error().is_none()));
    let accept = fixture.by_label("I accept these terms for my own use").expect("the terms are accepted with a check box");
    fixture.click(&accept).settle();
    // Accepted, the download is asked for; without the shared AI layer (this test's engine) it is refused, and the
    // window says why.
    let download = fixture.by_label("Download").unwrap();
    fixture.click(&download).settle();
    let error = app.borrow().as_ref().and_then(|a| a.last_error().map(str::to_owned));
    assert!(error.is_some_and(|e| e.contains("not available")));
}

#[test]
fn with_the_face_model_restore_faces_is_switched_on_from_the_panel() {
    let (mut fixture, app) = window_over(Services::standard(None).with_upscaler(Arc::new(Nearest)).with_faces(Arc::new(NoFaces)), None);
    let _picture = open_an_image(&mut fixture, &app);
    settle_until(&mut fixture, |t| t.iter().any(|s| s == "Faces"));
    open_section(&mut fixture, "Faces");
    settle_until(&mut fixture, |t| t.iter().any(|s| s == "Face stand-in"));
    let restore = fixture.by_label("Restore faces").expect("the panel has the face switch");
    fixture.click(&restore).settle();
    let faces = app.borrow().as_ref().map(|a| a.engine().state().current().faces);
    assert_eq!(faces.map(|f| f.restore), Some(true));
    let shown = settle_until(&mut fixture, |t| t.iter().any(|s| s == "Strength"));
    assert!(shown.iter().any(|t| t == "Strength"), "the strength shows once faces are restored: {shown:?}");
}

/// A stand-in dust model: it finds nothing to change.
struct NoDust;

impl repixel_enhancement::TileRunner for NoDust {
    fn ready(&self) -> Result<String, String> {
        Ok("Dust stand-in".into())
    }

    fn context(&self) -> u32 {
        0
    }

    fn max_tile_pixels(&self) -> u64 {
        256 * 256
    }

    fn scale(&self) -> u32 {
        1
    }

    fn start(&self, rgb: Vec<u8>, w: u32, h: u32) -> Result<Box<dyn repixel_enhancement::RunningTile>, String> {
        Ok(Box::new(Done(Some((rgb, w, h)))))
    }
}

/// A stand-in colorizing model: it draws everything in one warm colour.
struct Sepia;

impl repixel_enhancement::TileRunner for Sepia {
    fn ready(&self) -> Result<String, String> {
        Ok("Color stand-in".into())
    }

    fn context(&self) -> u32 {
        0
    }

    fn max_tile_pixels(&self) -> u64 {
        64 * 64
    }

    fn scale(&self) -> u32 {
        1
    }

    fn start(&self, rgb: Vec<u8>, w: u32, h: u32) -> Result<Box<dyn repixel_enhancement::RunningTile>, String> {
        Ok(Box::new(Done(Some(([150, 110, 80].repeat(rgb.len() / 3), w, h)))))
    }
}

#[test]
fn dust_alone_is_switched_on_from_the_panel_and_runs_without_an_enlarging_model() {
    let (mut fixture, app) = window_over(Services::standard(None).with_dust(Arc::new(NoDust)), None);
    let _picture = open_an_image(&mut fixture, &app);
    let dust = |app: &Shared| app.borrow().as_ref().map(|a| a.engine().state().current().dust).unwrap();
    settle_until(&mut fixture, |t| t.iter().any(|s| s == "Dust and Scratches"));
    open_section(&mut fixture, "Dust and Scratches");
    settle_until(&mut fixture, |t| t.iter().any(|s| s == "Dust stand-in"));
    assert!(fixture.by_label("Change nothing else").is_none(), "the second choice waits for the first");
    let remove = fixture.by_label("Remove dust and scratches").expect("the panel has the switch");
    fixture.click(&remove).settle();
    assert_eq!(dust(&app), DustRemoval::Only, "no enlarging model can run, so nothing else is asked for");
    for expected in [DustRemoval::First, DustRemoval::Only] {
        let only = fixture.by_label("Change nothing else").expect("then whether anything else happens");
        fixture.click(&only).settle();
        assert_eq!(dust(&app), expected);
    }
    run(&app, EnhanceCommands::Run);
    let found_none = |t: &[String]| t.iter().any(|s| s.starts_with("40 \u{d7} 30") && s.contains("no dust or scratches found"));
    let shown = settle_until(&mut fixture, found_none);
    assert!(found_none(&shown), "the same size, and the result says nothing was found: {shown:?}");
}

#[test]
fn colorizing_is_switched_on_from_the_panel_and_shares_the_choice_of_changing_nothing_else_with_dust() {
    let stand_in = Services::standard(None).with_dust(Arc::new(NoDust)).with_colorize(Arc::new(Sepia));
    let (mut fixture, app) = window_over(stand_in, None);
    let _picture = open_an_image(&mut fixture, &app);
    let set = |app: &Shared| app.borrow().as_ref().map(|a| a.engine().state().current()).map(|s| (s.dust, s.colorize)).unwrap();
    settle_until(&mut fixture, |t| t.iter().any(|s| s == "Colorize"));
    open_section(&mut fixture, "Colorize");
    settle_until(&mut fixture, |t| t.iter().any(|s| s == "Dust stand-in"));
    let colorize = fixture.by_label("Colorize black and white").expect("the panel has the switch");
    fixture.click(&colorize).settle();
    assert_eq!(set(&app), (DustRemoval::Off, Colorize::Only), "no enlarging model can run, so nothing else is asked for");
    let shown = settle_until(&mut fixture, |t| t.iter().any(|s| s == "Color strength"));
    assert!(shown.iter().any(|s| s.contains("a guess")), "it says that the colors are a guess: {shown:?}");
    if let Some(app) = app.borrow_mut().as_mut() {
        app.dispatch(repixel_engine::Command::EnhanceSetDust { dust: DustRemoval::Only });
    }
    for expected in [(DustRemoval::First, Colorize::First), (DustRemoval::Only, Colorize::Only)] {
        let only = fixture.by_label("Change nothing else").expect("then whether anything else happens");
        fixture.click(&only).settle();
        assert_eq!(set(&app), expected, "one choice for both");
    }
    run(&app, EnhanceCommands::Run);
    let says_so = |t: &[String]| t.iter().any(|s| s.contains("not the original ones") && s.contains("75%"));
    let shown = settle_until(&mut fixture, says_so);
    assert!(says_so(&shown) && shown.iter().any(|s| s.starts_with("40 \u{d7} 30")), "the result keeps its size and says its colors are guessed: {shown:?}");
}

#[test]
fn without_the_dust_model_the_panel_offers_its_download_and_shows_what_it_needs_first() {
    let (mut fixture, app) = window_over(Services::standard(None).with_upscaler(Arc::new(Nearest)), None);
    let _picture = open_an_image(&mut fixture, &app);
    settle_until(&mut fixture, |t| t.iter().any(|s| s == "Dust and Scratches"));
    open_section(&mut fixture, "Dust and Scratches");
    let shown = settle_until(&mut fixture, |t| t.iter().any(|s| s.starts_with("Download Dust and Color Model")));
    let label = shown.iter().find(|s| s.starts_with("Download Dust and Color Model")).cloned().expect("its download is offered");
    let button = fixture.by_label(&label).expect("the download is a button");
    fixture.click(&button).settle();
    let shown = texts(&fixture);
    assert!(shown.iter().any(|t| t == "FLUX.2 [klein] 4B"), "the window names the model: {shown:?}");
    assert!(
        shown.iter().any(|t| t == if cfg!(any(windows, target_os = "linux")) { "Needs 15 GiB reported" } else { "Needs 16 GiB reported" }),
        "and the memory it needs: {shown:?}"
    );
    assert!(app.borrow().as_ref().is_some_and(|a| a.last_error().is_none() && a.engine().state().jobs.is_empty()), "nothing started");
}

/// One textured mesh the viewport painted: its texture, where it lies and where it is clipped.
struct Painted {
    texture: craft::egui::TextureId,
    bounds: craft::egui::Rect,
    clip: craft::egui::Rect,
}

/// The textured meshes of the viewport (tall clips left of the side panels): the pictures and their checkerboards,
/// not the queue's thumbnails or the panels' icons.
fn viewport_pictures(fixture: &mut Fixture) -> Vec<Painted> {
    fixture
        .frame_clipped_shapes()
        .into_iter()
        .filter_map(|(clip, shape)| match shape {
            craft::egui::Shape::Mesh(mesh) if mesh.texture_id != craft::egui::TextureId::default() => {
                Some(Painted { texture: mesh.texture_id, bounds: mesh.calc_bounds(), clip })
            }
            _ => None,
        })
        .filter(|p| p.clip.height() > 300.0 && p.clip.min.x < 1000.0)
        .collect()
}

/// The pictures cut by the split divider (their clip starts inside them), and the textures drawn whole.
fn cut_and_whole(pictures: &[Painted]) -> (Vec<craft::egui::TextureId>, Vec<craft::egui::TextureId>) {
    let cut = pictures.iter().filter(|p| p.clip.min.x > p.bounds.min.x && p.clip.min.x < p.bounds.max.x).map(|p| p.texture).collect();
    let whole = pictures.iter().filter(|p| p.clip.min.x <= p.bounds.min.x).map(|p| p.texture).collect();
    (cut, whole)
}

#[test]
fn split_shows_the_original_left_of_the_divider_and_space_held_shows_it_whole() {
    let dir = tempfile::tempdir().unwrap();
    let path = real_png(dir.path(), 40, 30);
    let (mut fixture, app) = window_over(Services::standard(None).with_upscaler(Arc::new(Nearest)), None);
    dispatch(&app, Command::FileOpen { paths: vec![path] });
    settle_until(&mut fixture, |t| t.iter().any(|s| s == "40 px x 30 px"));
    run(&app, EnhanceCommands::Run);
    settle_until(&mut fixture, |t| t.iter().any(|s| s == "160 px x 120 px"));
    // Split: the result is cut at the divider, and the original is drawn whole under it, so its left part shows.
    let (cut, whole) = cut_and_whole(&viewport_pictures(&mut fixture));
    assert!(!cut.is_empty(), "the result is cut at the divider");
    assert!(whole.iter().any(|t| !cut.contains(t)), "a picture other than the cut one, the original, shows whole: cut {cut:?}, whole {whole:?}");
    // Space held: the original alone, said in a tag; the comparison setting is untouched.
    fixture.frame(vec![craft::ui::testing::input::key_press(craft::egui::Key::Space, craft::egui::Modifiers::NONE)]).settle();
    let (cut, _) = cut_and_whole(&viewport_pictures(&mut fixture));
    assert!(cut.is_empty(), "nothing is cut while Space is held");
    assert!(!texts(&fixture).iter().any(|t| t == "Showing the original"), "the announcement is spoken, not painted");
    let mode = app.borrow().as_ref().map(|a| a.engine().state().comparison);
    assert_eq!(mode, Some(ComparisonMode::Split));
    // Released: the split again.
    fixture.frame(vec![craft::ui::testing::focus::key_release(craft::egui::Key::Space, craft::egui::Modifiers::NONE)]).settle();
    let (cut, _) = cut_and_whole(&viewport_pictures(&mut fixture));
    assert!(!cut.is_empty(), "the split is back once Space is let go");
}

#[test]
fn reopening_adjustments_detects_a_repaired_denoise_file() {
    let dir = tempfile::tempdir().unwrap();
    let inference = repixel_inference::Inference::with_store(dir.path().join("connections.json")).unwrap();
    let primary = dir.path().join(repixel_inference::WEIGHTS_FILE);
    let weak = dir.path().join("realesr-general-wdn-x4v3.safetensors");
    // A one-channel synthetic 4× model with a zero residual.
    let header = br#"{
        "body.0.weight":{"dtype":"F32","shape":[1,3,3,3],"data_offsets":[0,108]},
        "body.0.bias":{"dtype":"F32","shape":[1],"data_offsets":[108,112]},
        "body.1.weight":{"dtype":"F32","shape":[1],"data_offsets":[112,116]},
        "body.2.weight":{"dtype":"F32","shape":[48,1,3,3],"data_offsets":[116,1844]},
        "body.2.bias":{"dtype":"F32","shape":[48],"data_offsets":[1844,2036]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.resize(bytes.len() + 2036, 0);
    std::fs::write(&primary, bytes).unwrap();
    std::fs::write(&weak, b"truncated").unwrap();
    inference.install_upscaler(&primary).unwrap();
    let (mut fixture, app) = window_over(Services::standard(Some(inference)), None);
    let _picture = open_an_image(&mut fixture, &app);
    // Keep the collapsed header target since the expanded section includes the controls.
    let header = fixture.by_label("Adjustments").unwrap();
    let download = |t: &String| t.starts_with("Download Denoise Weights");
    fixture.click(&header).settle();
    assert!(texts(&fixture).iter().any(download));
    fixture.click(&header);
    let closed = settle_until(&mut fixture, |t| !t.iter().any(download));
    assert!(!closed.iter().any(download));
    std::fs::copy(primary, weak).unwrap();
    fixture.click(&header).settle();
    assert!(app.borrow().as_ref().unwrap().denoise_ready());
    assert!(texts(&fixture).iter().any(|s| s == "Denoise"));
}

#[test]
fn unavailable_denoise_can_be_reset_by_keyboard_without_a_download() {
    use craft::egui::{Key, Modifiers};
    use craft::ui::testing::access::{focused_key, name};
    let (mut fixture, app) = window_over(Services::standard(None).with_upscaler(Arc::new(Nearest)), None);
    let _picture = open_an_image(&mut fixture, &app);
    dispatch(&app, Command::EnhanceSetDenoise { amount: 50 });
    fixture.settle();
    open_section(&mut fixture, "Adjustments");
    let reset = "Reset denoise to 100%";
    assert!(fixture.by_label(reset).is_some());
    let focused = |fixture: &Fixture| name(fixture.tree(), focused_key(fixture.tree())) == Some(reset);
    for _ in 0..60 {
        if focused(&fixture) {
            break;
        }
        fixture.key(Key::Tab, Modifiers::NONE).settle();
    }
    assert!(focused(&fixture));
    fixture.key(Key::Space, Modifiers::NONE).settle();
    assert_eq!(app.borrow().as_ref().unwrap().engine().state().current().denoise, 100);
    assert!(fixture.by_label(reset).is_none());
    assert!(texts(&fixture).iter().any(|s| s.starts_with("Download Denoise Weights")));
}

#[test]
fn adjustments_offer_denoise_only_for_the_general_model() {
    let (mut fixture, app) = window_over(Services::standard(None).with_upscaler(Arc::new(Nearest)), None);
    let _picture = open_an_image(&mut fixture, &app);
    settle_until(&mut fixture, |t| t.iter().any(|s| s == "Adjustments"));
    open_section(&mut fixture, "Adjustments");
    let denoise = |fixture: &Fixture| texts(fixture).iter().any(|t| t.contains("Denoise"));
    assert!(denoise(&fixture), "the General model offers its denoise strength");
    let web = fixture.by_label("Web photo").expect("the model choice is in the panel");
    fixture.click(&web).settle();
    assert!(!denoise(&fixture), "another model shows nothing about it: {:?}", texts(&fixture));
}

#[test]
fn a_small_picture_opens_enlarged_to_fill_the_view() {
    let dir = tempfile::tempdir().unwrap();
    let path = real_png(dir.path(), 40, 30);
    let (mut fixture, app) = window_over(Services::standard(None).with_upscaler(Arc::new(Nearest)), None);
    dispatch(&app, Command::FileOpen { paths: vec![path] });
    let shown = settle_until(&mut fixture, |t| t.iter().any(|s| s == "40 px x 30 px"));
    let zoom = shown.iter().filter_map(|t| t.strip_suffix('%')).filter_map(|z| z.trim().parse::<f64>().ok()).next();
    assert!(zoom.is_some_and(|z| z > 100.0), "the picture is shown larger than its pixels: {shown:?}");
}

#[test]
fn the_crop_panel_sets_the_frame_by_numbers_drag_and_ratio_and_cancel_puts_it_back() {
    let dir = tempfile::tempdir().unwrap();
    let path = real_png(dir.path(), 40, 30);
    let (mut fixture, app) = window_over(Services::standard(None).with_upscaler(Arc::new(Nearest)), None);
    dispatch(&app, Command::FileOpen { paths: vec![path] });
    settle_until(&mut fixture, |t| t.iter().any(|s| s == "40 px x 30 px"));
    open_section(&mut fixture, "Size");
    // The crop tool opens with its shapes showing and Rotate and Crop size closed, which open on a click.
    let open = |fixture: &mut Fixture| {
        let button = fixture.by_label("Crop").expect("the Size section has a crop button");
        fixture.click(&button).settle();
        assert!(fixture.by_label("Crop width").is_none() && fixture.by_label("Rotate right").is_none(), "Rotate and Crop size start closed");
        open_section(fixture, "Crop size");
        open_section(fixture, "Rotate");
    };
    open(&mut fixture);
    let crop = |app: &Shared| app.borrow().as_ref().and_then(|a| a.engine().state().selected_image().and_then(|i| i.crop));
    // By the keyboard: a narrower frame from its width field.
    let width = fixture.by_label("Crop width").expect("the crop panel shows the frame's numbers");
    fixture.click(&width).settle();
    fixture.key(craft::egui::Key::A, craft::egui::Modifiers::COMMAND).type_text("20").key(craft::egui::Key::Enter, craft::egui::Modifiers::NONE).settle();
    assert_eq!(crop(&app).map(|c| (c.x(), c.y(), c.size().width(), c.size().height())), Some((0, 0, 20, 30)));
    // By the pointer: the frame's bottom-right corner, at the middle of the picture, dragged up and left.
    dispatch(&app, Command::ImageSetCrop { id: None, region: Some(repixel_core::Region::new(0, 0, 20, 15).unwrap()) });
    fixture.settle();
    let frame = fixture.by_label("Crop frame, 20 \u{d7} 15").expect("the frame is in the accessibility tree");
    fixture.drag_at(frame.rect.center(), craft::egui::vec2(-200.0, -150.0)).settle();
    let after = crop(&app).expect("still cropped");
    assert!(after.x() == 0 && after.y() == 0 && after.size().width() < 20 && after.size().height() < 15, "the corner moved in: {after:?}");
    // Apply closes the panel and keeps the crop, which the output follows.
    let apply = fixture.by_label("Apply").expect("an Apply button while cropping");
    fixture.click(&apply).settle();
    assert!(fixture.by_label("Crop width").is_none() && crop(&app) == Some(after));
    let output = app.borrow().as_ref().and_then(|a| a.engine().state().selected_image().map(|i| i.settings.scale.target_for(i.input()).unwrap())).unwrap();
    assert!(texts(&fixture).iter().any(|t| t.starts_with(&output.to_string())), "the output is the crop's");
    // The view shows the picture as it is enhanced: the crop.
    let shown = format!("{} px x {} px", after.size().width(), after.size().height());
    assert!(texts(&fixture).contains(&shown), "the view shows the crop, {shown}: {:?}", texts(&fixture));
    // A shape card makes the largest frame of it, and swapping width and height stands it upright; Cancel puts back the crop
    // from before.
    open(&mut fixture);
    let square = fixture.by_label("Square, 1:1").expect("the crop panel offers shapes as cards");
    fixture.click(&square).settle();
    let fitted = crop(&app).expect("a square crop");
    assert!(fitted.size().width() == fitted.size().height() && fitted.size().width() > after.size().width(), "the largest square: {fitted:?}");
    let photo = fixture.by_label("Photo, 3:2").expect("a photo-shaped card");
    fixture.click(&photo).settle();
    let landscape = crop(&app).expect("a 3:2 crop");
    assert!(landscape.size().width() > landscape.size().height(), "laid down first: {landscape:?}");
    // Wide is lit by its own card, not Phone's laid down.
    let wide = fixture.by_label("Wide, 16:9").expect("a wide card");
    fixture.click(&wide).settle();
    let lit =
        |fixture: &Fixture, name: &str| fixture.by_label(name).is_some_and(|n| fixture.tree().toggled_of(n.node) == Some(craft::behavior::Mixed::Same(true)));
    assert!(lit(&fixture, "Wide, 16:9") && !lit(&fixture, "Phone, 9:16"), "Wide lit, Phone not, and Phone still 9:16");
    let photo = fixture.by_label("Photo, 3:2").expect("a photo-shaped card");
    fixture.click(&photo).settle();
    let turn = fixture.by_label("Swap width and height").expect("a button that stands the shape upright");
    fixture.click(&turn).settle();
    let turned = crop(&app).expect("a 2:3 crop");
    assert!(turned.size().width() < turned.size().height(), "stood upright: {turned:?}");
    // Rotating turns the picture and the crop with it.
    let orientation = |app: &Shared| app.borrow().as_ref().and_then(|a| a.engine().state().selected_image().map(|i| (i.orientation, i.picture())));
    let right = fixture.by_label("Rotate right").expect("a Rotate right button");
    fixture.click(&right).settle();
    let (turned_by, picture) = orientation(&app).unwrap();
    assert!(turned_by == repixel_core::Orientation::RIGHT && picture.width() < picture.height(), "turned upright: {picture:?}");
    assert!(crop(&app).is_some_and(|c| c.check_within(picture).is_ok() && c.size().width() > c.size().height()), "the crop turned too");
    // Straightened by an exact angle, then a tenth of a degree more by the button beside the slider.
    let level = |app: &Shared| app.borrow().as_ref().and_then(|a| a.engine().state().selected_image().map(|i| i.straighten.degrees())).unwrap();
    assert!(fixture.by_label("Straighten").is_some(), "a straighten slider");
    let angle = fixture.by_label("Straighten angle").expect("an exact angle field");
    fixture.click(&angle).settle();
    fixture.key(craft::egui::Key::A, craft::egui::Modifiers::COMMAND).type_text("-2.5").key(craft::egui::Key::Enter, craft::egui::Modifiers::NONE).settle();
    assert_eq!(level(&app), -2.5);
    let tilt = fixture.by_label("Tilt right a tenth of a degree").expect("a fine tilt button");
    fixture.click(&tilt).settle();
    assert!((level(&app) + 2.4).abs() < 1e-9, "a tenth back towards level: {}", level(&app));
    let cancel = fixture.by_label("Cancel").expect("a Cancel button while cropping");
    fixture.click(&cancel).settle();
    assert!(fixture.by_label("Crop width").is_none() && crop(&app) == Some(after), "the crop from before is back");
    assert!(orientation(&app).unwrap().0.is_identity(), "and the picture is as it was");
    assert_eq!(level(&app), 0.0, "and level again");
}

#[test]
fn tab_passes_the_view_bar_and_reaches_the_settings_column_and_shift_tab_comes_back() {
    use craft::egui::{Key, Modifiers};
    use craft::ui::testing::access::{focused_key, name};
    let dir = tempfile::tempdir().unwrap();
    let path = real_png(dir.path(), 40, 30);
    let (mut fixture, app) = window_over(Services::standard(None).with_upscaler(Arc::new(Nearest)), None);
    dispatch(&app, Command::FileOpen { paths: vec![path] });
    settle_until(&mut fixture, |t| t.iter().any(|s| s == "40 px x 30 px"));
    let focused = |fixture: &Fixture| {
        let tree = fixture.tree();
        name(tree, focused_key(tree)).map(str::to_owned)
    };
    // The view bar's zoom comes before the settings column in the Tab order; nothing on the way may keep the focus.
    let mut passed_zoom = false;
    let mut reached = false;
    for _ in 0..40 {
        fixture.key(Key::Tab, Modifiers::NONE).settle();
        let now = focused(&fixture);
        passed_zoom |= now.as_deref() == Some("Zoom");
        if passed_zoom && now.as_deref() == Some("AI Model") {
            reached = true;
            break;
        }
    }
    assert!(passed_zoom && reached, "Tab goes on from the view bar's zoom to the settings column, now on {:?}", focused(&fixture));
    fixture.key(Key::Tab, Modifiers::SHIFT).settle();
    assert!(focused(&fixture).as_deref() != Some("AI Model"), "Shift+Tab leaves it again");
}

#[test]
fn the_picture_shows_the_systems_open_hand_and_its_closed_hand_while_dragged() {
    use craft::behavior::{Cursor, CursorIcon};
    let dir = tempfile::tempdir().unwrap();
    let path = real_png(dir.path(), 40, 30);
    let (mut fixture, app) = window_over(Services::standard(None).with_upscaler(Arc::new(Nearest)), None);
    dispatch(&app, Command::FileOpen { paths: vec![path] });
    settle_until(&mut fixture, |t| t.iter().any(|s| s == "40 px x 30 px"));
    let cursor = |fixture: &Fixture| craft::ui::runtime::cursor::current(fixture.ctx());
    // A point well inside the viewport, away from Enhance in its corner.
    let at = craft::egui::pos2(500.0, 600.0);
    fixture.frame(vec![craft::egui::Event::PointerMoved(at)]).settle();
    assert!(matches!(cursor(&fixture), Some(Cursor::System(CursorIcon::Grab))), "over the picture, the system's open hand: {:?}", cursor(&fixture));
    let by = craft::egui::vec2(60.0, 40.0);
    fixture.drag_hold_at(at, by);
    assert!(matches!(cursor(&fixture), Some(Cursor::System(CursorIcon::Grabbing))), "while dragged, its closed hand: {:?}", cursor(&fixture));
    fixture.release_at(at + by).settle();
    assert!(matches!(cursor(&fixture), Some(Cursor::System(CursorIcon::Grab))), "let go, the open hand again: {:?}", cursor(&fixture));
}

#[test]
fn the_side_panel_waits_for_an_image_and_its_button_hides_and_shows_it() {
    let (mut fixture, app) = window_over(Services::standard(None).with_upscaler(Arc::new(Nearest)), None);
    fixture.settle();
    let panel = |fixture: &Fixture| texts(fixture).iter().any(|t| t == "AI Model");
    assert!(!panel(&fixture), "with no image open the window is all viewport");
    let show = fixture.by_label("Show Side Panel").expect("the view bar has the side panel's button");
    fixture.click(&show).settle();
    assert!(!panel(&fixture), "with no image the button does nothing");
    let _picture = open_an_image(&mut fixture, &app);
    assert!(panel(&fixture), "an opened image brings the side panel");
    let hide = fixture.by_label("Hide Side Panel").expect("the button now hides it");
    fixture.click(&hide).settle();
    assert!(!panel(&fixture), "hidden by its button");
    let show = fixture.by_label("Show Side Panel").expect("and then shows it");
    fixture.click(&show).settle();
    assert!(panel(&fixture), "shown again by its button");
}
