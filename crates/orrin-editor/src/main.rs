//! Orrin's editor, in GPUI, over the engine's [`Runtime`].
//!
//! The boot is `App::run`'s, less what only a game or Vulkan needs: settings,
//! then the log stream (whose floor is one of them), the thread pool, the
//! project, the runtime. The window and everything in it is
//! [`workspace::Workspace`].
//!
//! [`Runtime`]: orrin_core::runtime::Runtime

#[cfg(any(target_os = "macos", target_os = "linux"))]
mod assets;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod commands;
#[cfg(target_os = "linux")]
mod global_menu;
#[cfg(any(target_os = "macos", target_os = "linux"))]
#[cfg_attr(target_os = "linux", path = "host_wayland.rs")]
mod host;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod keys;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod layout;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod panels;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod previews;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod sphere;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod theme;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod workspace;

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn main() {
    use gpui_kit::{
        AppContext, Bounds, TitlebarOptions, WindowBackgroundAppearance, WindowBounds,
        WindowOptions, point, px, size,
    };
    use orrin_core::editor::settings::SettingsStore;
    use orrin_core::runtime::Runtime;

    let (settings, heard) = SettingsStore::open(orrin_project::user::dir());
    let startup = settings.current().startup.clone();
    let log = orrin_core::logging::LogConfig::for_this_build_with(startup.log_floor());
    let log_floor = log.min_level;
    let console = orrin_core::logging::init(log);
    for line in heard {
        tracing::warn!("{line}");
    }
    orrin_core::threads::init_with(startup.threads());

    let cwd = std::env::current_dir().unwrap_or_else(|err| {
        tracing::error!("cannot read the current directory: {err}");
        std::process::exit(1);
    });
    // A manifest that exists but doesn't load is fatal: silently falling back
    // to the demo scene would hide the user's real project.
    let project = orrin_project::Project::locate(&cwd).unwrap_or_else(|err| {
        tracing::error!("{err}");
        std::process::exit(1);
    });
    let gamepads = orrin_core::scene::input::Gamepads::new()
        .inspect_err(|error| tracing::warn!("{error}"))
        .ok();
    let runtime = Runtime::new(project, false, console, gamepads, log_floor);

    gpui_kit::application()
        .with_assets(assets::Assets)
        .run(move |cx| {
            gpui_kit::init(cx);
            theme::load(orrin_project::user::dir());
            theme::apply(cx);
            commands::install(cx);
            let bounds = Bounds::centered(None, size(px(1600.), px(960.)), cx);
            let options = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                titlebar: Some(TitlebarOptions {
                    title: Some("Orrin".into()),
                    appears_transparent: true,
                    traffic_light_position: Some(point(px(14.), px(12.))),
                }),
                window_background: WindowBackgroundAppearance::Transparent,
                window_min_size: Some(size(px(900.), px(560.))),
                // GPUI holds an unfocused window to 30 frames a second, and the
                // viewport is watched from beside the window being typed in.
                inactive_frame_interval: None,
                ..Default::default()
            };
            gpui_kit::open_window(options, cx, |window, cx| {
                cx.new(|cx| workspace::Workspace::new(runtime, settings, window, cx))
            })
            .expect("the editor's window opens");
            cx.activate(true);
        });
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn main() {
    eprintln!(
        "orrin-editor runs on macOS and Wayland only for now; use `cargo run -p orrin-core` here"
    );
    std::process::exit(1);
}
