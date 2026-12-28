//! Opening RePixel's window, as the Craft apps open theirs: the framework's window options with RePixel's icon,
//! then eframe with the framework's runtime installed.
//!
//! The framework's own `run` takes no icon, and eframe gives a window without one egui's logo, which macOS then
//! shows in the Dock for as long as the app runs. Inside the app bundle the window gets an empty icon instead, so
//! eframe leaves the Dock alone and macOS keeps the bundle's `RePixel.icns`, drawn in its own style; run from a
//! build folder (`cargo run`), it gets the icon's picture.

use crate::app::{ModelStatuses, model_statuses};
use craft::egui::{Context, IconData, RawInput, Ui};
use craft::i18n::han;
use craft::ui::fonts::{I18nScripts, SystemCandidates, UiFonts};
use craft::ui::runtime::InstallSpec;
use craft::ui::runtime::env::SystemReader;
use craft::ui::runtime::frame::request_repaint_after;
use craft::ui::runtime::motion;
use craft::ui::shell::app::{AppSpec, ShellApp, native_options};
use craft::ui::shell::embed;
use repixel_engine::{Engine, Services};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The app icon (`cargo xtask icon` makes it), for a window opened outside the app bundle.
const ICON_PNG: &[u8] = include_bytes!("../../../assets/app-icon/repixel-1024.png");

/// Opens the root window described by `spec` and runs `make`'s app until it closes. The framework's runtime is
/// installed on eframe's context before `make` runs; an install error ends the run with it.
pub fn run<A: ShellApp + 'static>(
    spec: AppSpec,
    services: Services,
    open: Vec<PathBuf>,
    make: impl FnOnce(&Context, Engine, ModelStatuses, Vec<PathBuf>) -> A + 'static,
) -> Result<(), String> {
    let mut options = native_options(&spec);
    let exe = std::env::current_exe().ok();
    options.viewport = options.viewport.with_icon(window_icon(exe.as_deref()));
    draw_through_direct3d_on_windows(&mut options);
    let title = spec.app_id.clone();
    log::info!("opening the window");
    eframe::run_native(
        &title,
        options,
        Box::new(move |cc| {
            if let Some(drawing) = &cc.wgpu_render_state {
                let card = drawing.adapter.get_info();
                log::info!("the window draws on {} through {}", card.name, card.backend);
            }
            let ctx = cc.egui_ctx.clone();
            let system = SystemReader::start(move || ctx.request_repaint());
            let mut install = InstallSpec::new(spec.shell_info, spec.window_system).placement(spec.placement).system(system).app_id(spec.app_id);
            if let Some(decision) = spec.frame {
                install = install.frame(decision);
            }
            let fonts = interface_fonts(sys_locale::get_locales());
            embed::install(&cc.egui_ctx, install, &fonts).map_err(|error| format!("the runtime could not be installed: {error}"))?;
            let driver = if cfg!(target_os = "linux") && services.inference.is_some() {
                Driver::FirstFrame(Box::new(services), Box::new(make), open)
            } else {
                let (engine, statuses) = prepare(services);
                let app = make(&cc.egui_ctx, engine, statuses, open);
                log::info!("the window is ready");
                Driver::Ready(app)
            };
            Ok(Box::new(driver))
        }),
    )
    .map_err(|e| e.to_string())
}

/// The interface's fonts: egui's own for Latin, Cyrillic and Greek, and the computer's for the other writing systems,
/// each read when a text on screen first needs it. The interface is in English, but file and folder names are the
/// user's and can be in any language.
///
/// Chinese, Japanese and Korean share characters that each writes in its own shape. `languages` are the ones the user
/// reads, most preferred first, and the first of those three picks the shapes. They come from the system's settings:
/// an app opened from the Dock or the Start menu has no `LANG` to read.
fn interface_fonts(languages: impl IntoIterator<Item = String>) -> UiFonts<'static> {
    let fonts = UiFonts::new(&I18nScripts).on_demand(Arc::new(SystemCandidates));
    match languages.into_iter().find(|language| han(language).is_some()) {
        Some(language) => fonts.os_locale(&language),
        None => fonts,
    }
}

/// On Windows the window draws through Direct3D 12, not Vulkan, the API the models compute with. wgpu's Vulkan
/// swapchain on Windows waits at most a second for each frame's image and takes a longer wait for a broken device, so
/// whenever a model kept the card busy for longer (a Photo tile is about 2.4 s on an RTX 3070) the window lost its
/// device and closed (2026-12-09); Direct3D 12 skips the late frame instead.
///
/// craft-gpu sets it up as in the other Craft apps: OpenGL only where no card can draw the window through Direct3D 12,
/// and shaders compiled by the compiler that is part of Windows. wgpu's own choice loads any `dxcompiler.dll` on the
/// search path, and another program's copy without its `dxil.dll` kept the window from opening (issue 31).
/// `WGPU_BACKEND` and `WGPU_DX12_COMPILER` still choose.
fn draw_through_direct3d_on_windows(options: &mut eframe::NativeOptions) {
    if !cfg!(target_os = "windows") {
        return;
    }
    if let eframe::egui_wgpu::WgpuSetup::CreateNew(setup) = &mut options.wgpu_options.wgpu_setup {
        craft::gpu::configure(setup);
    }
}

/// The window's icon: empty inside a macOS app bundle, where the bundle's icon is the one to show; the icon's
/// picture anywhere else. `exe` is the running executable.
fn window_icon(exe: Option<&Path>) -> IconData {
    if cfg!(target_os = "macos") && exe.is_some_and(in_app_bundle) {
        return IconData::default();
    }
    eframe::icon_data::from_png_bytes(ICON_PNG).unwrap_or_else(|e| {
        log::warn!("the app icon could not be read ({e}); the window has none");
        IconData::default()
    })
}

/// Whether `exe` lies at `<name>.app/Contents/MacOS/<exe>`.
fn in_app_bundle(exe: &Path) -> bool {
    let name = |p: Option<&Path>| p.and_then(Path::file_name).map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let macos = exe.parent();
    let contents = macos.and_then(Path::parent);
    let bundle = contents.and_then(Path::parent);
    name(macos) == "MacOS" && name(contents) == "Contents" && name(bundle).ends_with(".app")
}

fn prepare(services: Services) -> (Engine, ModelStatuses) {
    let mut engine = Engine::new(services);
    let statuses = model_statuses(&mut engine);
    (engine, statuses)
}

type MakeApp<A> = Box<dyn FnOnce(&Context, Engine, ModelStatuses, Vec<PathBuf>) -> A>;

enum Driver<A> {
    FirstFrame(Box<Services>, MakeApp<A>, Vec<PathBuf>),
    Checking(std::thread::JoinHandle<(Engine, ModelStatuses)>, MakeApp<A>, Vec<PathBuf>),
    Ready(A),
    Failed,
}

impl<A> Driver<A> {
    fn advance(&mut self, ctx: &Context, input: &mut RawInput) {
        // Drops last one frame. Keep their paths with the command-line files until the workspace opens.
        if let Self::FirstFrame(_, _, open) | Self::Checking(_, _, open) = self {
            open.extend(input.dropped_files.drain(..).map(|file| file.path().to_owned()).filter(|path| !path.as_os_str().is_empty()));
        }
        match self {
            Self::FirstFrame(..) if ctx.cumulative_frame_nr() > 0 => {}
            Self::Checking(worker, ..) if worker.is_finished() => {}
            _ => return,
        }
        *self = match std::mem::replace(self, Self::Failed) {
            Self::FirstFrame(services, make, open) => match std::thread::Builder::new().spawn(move || prepare(*services)) {
                Ok(worker) => Self::Checking(worker, make, open),
                Err(error) => {
                    log::error!("Cannot start model discovery: {error}");
                    Self::Failed
                }
            },
            Self::Checking(worker, make, open) => match worker.join() {
                Ok((engine, statuses)) => {
                    let app = make(ctx, engine, statuses, open);
                    log::info!("the window is ready");
                    Self::Ready(app)
                }
                Err(_) => Self::Failed,
            },
            other => other,
        };
    }
}

impl<A: ShellApp> eframe::App for Driver<A> {
    fn raw_input_hook(&mut self, ctx: &Context, input: &mut RawInput) {
        self.advance(ctx, input);
        let Self::Ready(app) = self else { return };
        embed::before_input(ctx, |output| {
            app.output(output);
            app.frame_input()
        });
    }

    fn logic(&mut self, ctx: &Context, _: &mut eframe::Frame) {
        let Self::Ready(app) = self else { return };
        app.logic(ctx);
        let now = motion::now();
        if let Some(due) = app.tick(now) {
            request_repaint_after(ctx, due.saturating_duration_since(now).as_secs_f64());
        }
        embed::logic(ctx, || app.close_requested());
    }

    fn ui(&mut self, ui: &mut Ui, frame: &mut eframe::Frame) {
        let Self::Ready(app) = self else {
            let tr = crate::Tr::english();
            if matches!(self, Self::Failed) {
                ui.vertical_centered(|ui| {
                    ui.label(tr.t("Could not start RePixel. Close the window and try again."));
                    if ui.button(tr.t("Close")).clicked() {
                        ui.ctx().send_viewport_cmd(craft::egui::ViewportCommand::Close);
                    }
                });
            } else {
                ui.ctx().request_repaint_after(std::time::Duration::from_millis(50));
                ui.centered_and_justified(|ui| ui.label(tr.t("Checking available models…")));
            }
            return;
        };
        embed::before_ui(ui.ctx(), frame);
        app.ui(ui);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use craft::egui::{CentralPanel, FontId};
    use craft::ui::fonts::{FontCandidates, MAX_SCRIPT_READS};

    #[test]
    fn discovery_waits_for_a_frame_and_returns_to_the_ui_thread() {
        let ctx = Context::default();
        let main = std::thread::current().id();
        #[derive(Debug)]
        struct DropPath(&'static str);
        impl craft::egui::DroppedFile for DropPath {
            fn path(&self) -> &Path {
                Path::new(self.0)
            }
            fn bytes(&self) -> Result<Vec<u8>, String> {
                Err("path only".into())
            }
        }
        let mut driver = Driver::FirstFrame(Box::default(), Box::new(|_, _, _, paths| (std::thread::current().id(), paths)), vec!["initial.png".into()]);
        let mut input = RawInput::default();
        input.dropped_files.push(Arc::new(DropPath("first.png")));
        driver.advance(&ctx, &mut input);
        assert!(matches!(driver, Driver::FirstFrame(..)));
        let _ = ctx.run_ui(RawInput::default(), |_| {});
        driver.advance(&ctx, &mut input);
        while let Driver::Checking(worker, ..) = &driver {
            assert_ne!(worker.thread().id(), main);
            if worker.is_finished() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        input.dropped_files.push(Arc::new(DropPath("folder")));
        driver.advance(&ctx, &mut input);
        assert!(matches!(&driver, Driver::Ready((id, _)) if *id == main));
        let Driver::Ready((_, paths)) = &driver else { return };
        assert_eq!(paths, &[PathBuf::from("initial.png"), PathBuf::from("first.png"), PathBuf::from("folder")]);
        assert!(input.dropped_files.is_empty());
        input.dropped_files.push(Arc::new(DropPath("later.png")));
        driver.advance(&ctx, &mut input);
        assert_eq!(input.dropped_files.len(), 1, "the workspace handles later drops");
    }

    /// A context that has drawn `names` with the interface's fonts for a user who reads `languages`.
    fn drawn(languages: &[&str], names: &[&str]) -> Context {
        let ctx = Context::default();
        interface_fonts(languages.iter().map(|&l| l.to_owned())).install(&ctx);
        // The fonts are installed by the first frame, and each later one can add a writing system.
        for _ in 0..names.len() + 2 {
            let mut output = ctx.run_ui(RawInput::default(), |ui| {
                CentralPanel::default().show(ui, |ui| names.iter().for_each(|&name| drop(ui.label(name))));
            });
            output.textures_delta.clear();
        }
        ctx
    }

    /// A name in a writing system this computer has no font for is left out: nothing could draw it.
    #[test]
    fn file_names_draw_in_the_writing_systems_the_computer_has_fonts_for() {
        let has_font = |script: &str, name: &str| {
            let first = name.chars().next().unwrap();
            let files = SystemCandidates.files(script, None);
            files.iter().take(MAX_SCRIPT_READS).filter_map(|f| std::fs::read(f).ok()).any(|font| SystemCandidates.covers(&font, first).is_some())
        };
        let names = [("Hani", "阳关三叠"), ("Kana", "さくら"), ("Hang", "한국어"), ("Arab", "صورة"), ("Hebr", "תמונה"), ("Thai", "ภาพ")];
        let names: Vec<&str> = names.into_iter().filter(|(script, name)| has_font(script, name)).map(|(_, name)| name).collect();
        let ctx = drawn(&[], &names);
        for name in names {
            assert!(ctx.fonts_mut(|f| name.chars().all(|c| f.has_glyph(&FontId::proportional(14.0), c))), "{name} is missing characters");
        }
    }

    /// Not on Linux, where one font file holds every region's shapes.
    #[cfg(not(target_os = "linux"))]
    #[test]
    fn the_users_first_language_written_with_chinese_characters_picks_their_font() {
        use craft::i18n::Han;
        use craft::ui::fonts::on_demand_registered;

        for (languages, region) in [(["en-US", "zh-Hant-TW", "ja-JP"], Han::Traditional), (["fr-FR", "ja-JP", "zh-Hans-CN"], Han::Japanese)] {
            let Some(expected) = SystemCandidates.files("Hani", Some(region)).into_iter().next() else { return };
            let fonts = on_demand_registered(&drawn(&languages, &["山"]));
            assert_eq!(fonts.first().map(|(_, file, _)| file), Some(&expected), "{languages:?}");
        }
    }

    /// Inside the app bundle eframe must get an empty icon, or it puts its own logo in the Dock; a window opened
    /// from a build folder gets the picture.
    #[test]
    fn only_a_window_outside_the_app_bundle_gets_the_picture() {
        let bundled = window_icon(Some(Path::new("/Applications/RePixel.app/Contents/MacOS/repixel")));
        let built = window_icon(Some(Path::new("/src/re-pixel/target/release/repixel")));
        assert_eq!(bundled.width == 0, cfg!(target_os = "macos"));
        assert!(built.width > 0 && built.rgba.len() == (built.width * built.height * 4) as usize);
    }
}
