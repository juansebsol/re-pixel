//! Opening RePixel's window, as the Craft apps open theirs: the framework's window options with RePixel's icon,
//! then eframe with the framework's runtime installed.
//!
//! The framework's own `run` takes no icon, and eframe gives a window without one egui's logo, which macOS then
//! shows in the Dock for as long as the app runs. Inside the app bundle the window gets an empty icon instead, so
//! eframe leaves the Dock alone and macOS keeps the bundle's `RePixel.icns`, drawn in its own style; run from a
//! build folder (`cargo run`), it gets the icon's picture.

use craft::egui::{Context, IconData, RawInput, Ui};
use craft::ui::fonts::{I18nScripts, SystemCandidates, UiFonts};
use craft::ui::runtime::InstallSpec;
use craft::ui::runtime::env::SystemReader;
use craft::ui::runtime::frame::request_repaint_after;
use craft::ui::runtime::motion;
use craft::ui::shell::app::{AppSpec, ShellApp, native_options};
use craft::ui::shell::embed;
use std::path::Path;
use std::sync::Arc;

/// The app icon (`cargo xtask icon` makes it), for a window opened outside the app bundle.
const ICON_PNG: &[u8] = include_bytes!("../../../assets/app-icon/repixel-1024.png");

/// Opens the root window described by `spec` and runs `make`'s app until it closes. The framework's runtime is
/// installed on eframe's context before `make` runs; an install error ends the run with it.
pub fn run<A: ShellApp + 'static>(spec: AppSpec, make: impl FnOnce(&Context) -> A + 'static) -> Result<(), String> {
    let mut options = native_options(&spec);
    let exe = std::env::current_exe().ok();
    options.viewport = options.viewport.with_icon(window_icon(exe.as_deref()));
    draw_through_direct3d_on_windows(&mut options);
    let title = spec.app_id.clone();
    eframe::run_native(
        &title,
        options,
        Box::new(move |cc| {
            let ctx = cc.egui_ctx.clone();
            let system = SystemReader::start(move || ctx.request_repaint());
            let mut install = InstallSpec::new(spec.shell_info, spec.window_system).placement(spec.placement).system(system).app_id(spec.app_id);
            if let Some(decision) = spec.frame {
                install = install.frame(decision);
            }
            let fonts = ui_fonts();
            embed::install(&cc.egui_ctx, install, &fonts).map_err(|error| format!("the runtime could not be installed: {error}"))?;
            Ok(Box::new(Driver { app: make(&cc.egui_ctx) }))
        }),
    )
    .map_err(|e| e.to_string())
}

/// The interface font stack: egui's faces for the English interface, and installed system fonts loaded on demand
/// for the scripts they lack. File and folder names are the user's, not the interface's, so they arrive in any
/// script — a picture named 阳关三叠 showed as black squares on macOS, where PingFang was installed
/// all along but nothing asked for it, because no on-demand candidates were registered and no craft-fonts faces are
/// embedded. The OS locale orders the regional Han faces (Traditional for `zh-TW`, Simplified otherwise).
fn ui_fonts() -> UiFonts<'static> {
    /// Maps a language to the scripts it is written in, from craft-i18n's table.
    static SCRIPTS: I18nScripts = I18nScripts;
    let fonts = UiFonts::new(&SCRIPTS).on_demand(Arc::new(SystemCandidates));
    match os_locale() {
        Some(locale) => fonts.os_locale(&locale),
        None => fonts,
    }
}

/// The OS locale tag from the environment, as the other Craft apps read it. A GUI launch on macOS or Windows may
/// carry none, in which case the Han order is the framework's default.
fn os_locale() -> Option<String> {
    ["LC_ALL", "LC_MESSAGES", "LANG"].into_iter().find_map(|name| std::env::var(name).ok().filter(|v| !v.is_empty()))
}

/// On Windows the window draws through Direct3D 12 (OpenGL where a computer has no Direct3D 12 card), not Vulkan, the
/// API the models compute with. wgpu's Vulkan swapchain on Windows waits at most a second for each frame's image and
/// takes a longer wait for a broken device, so whenever a model kept the card busy for longer (a Photo tile is about
/// 2.4 s on an RTX 3070) the window lost its device and closed (2026-12-09); Direct3D 12 skips the late frame instead.
/// `WGPU_BACKEND` still chooses, as eframe's own setting does.
fn draw_through_direct3d_on_windows(options: &mut eframe::NativeOptions) {
    use eframe::egui_wgpu::WgpuSetup;
    use eframe::wgpu::Backends;
    if !cfg!(target_os = "windows") {
        return;
    }
    if let WgpuSetup::CreateNew(setup) = &mut options.wgpu_options.wgpu_setup {
        setup.instance_descriptor.backends = Backends::from_env().unwrap_or(Backends::DX12 | Backends::GL);
    }
}

/// The window's icon: empty inside a macOS app bundle, where the bundle's icon is the one to show; the icon's
/// picture anywhere else. `exe` is the running executable.
fn window_icon(exe: Option<&Path>) -> IconData {
    if cfg!(target_os = "macos") && exe.is_some_and(in_app_bundle) {
        return IconData::default();
    }
    eframe::icon_data::from_png_bytes(ICON_PNG).unwrap_or_else(|e| {
        eprintln!("repixel: the app icon could not be read ({e}); the window has none");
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

/// eframe's `App` over RePixel's `ShellApp`, calling the framework's hooks in [`embed`] as the framework's own `run`
/// does.
struct Driver<A> {
    app: A,
}

impl<A: ShellApp> eframe::App for Driver<A> {
    fn raw_input_hook(&mut self, ctx: &Context, _: &mut RawInput) {
        embed::before_input(ctx, |output| {
            self.app.output(output);
            self.app.frame_input()
        });
    }

    fn logic(&mut self, ctx: &Context, _: &mut eframe::Frame) {
        self.app.logic(ctx);
        let now = motion::now();
        if let Some(due) = self.app.tick(now) {
            request_repaint_after(ctx, due.saturating_duration_since(now).as_secs_f64());
        }
        embed::logic(ctx, || self.app.close_requested());
    }

    fn ui(&mut self, ui: &mut Ui, frame: &mut eframe::Frame) {
        embed::before_ui(ui.ctx(), frame);
        self.app.ui(ui);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Han file name draws from an installed system font instead of as black squares. Machines with no Han
    /// system font at all (some Linux installs) have nothing to load, so the test passes there without asserting.
    #[test]
    fn a_han_file_name_loads_a_system_font_on_demand() {
        use craft::egui::{CentralPanel, RawInput};
        use craft::ui::fonts::{FontCandidates, on_demand_registered};

        if SystemCandidates.files("Hani", None).is_empty() {
            return;
        }
        let ctx = Context::default();
        ui_fonts().install(&ctx);
        // The first pass paints the name with no Han face and asks the loader for one; the second has it.
        for _ in 0..2 {
            let mut output = ctx.run_ui(RawInput::default(), |ui| {
                CentralPanel::default().show(ui, |ui| {
                    let _ = ui.label("阳关三叠");
                });
            });
            output.textures_delta.clear();
        }
        assert!(!on_demand_registered(&ctx).is_empty(), "a Han system face was registered: {:?}", on_demand_registered(&ctx));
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
