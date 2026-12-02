//! winit's host for the [`Runtime`]: the player. It runs an exported game,
//! and — `cargo run -p orrin-core` — a project played straight from its
//! sources: the project at the working directory, or the built-in scene
//! `ORRIN_SCENE` names without one, playing from the first frame as an exported
//! game does. There is no editor here; that is `crates/orrin-editor`.
//!
//! What it owns is what has a window in it — the window, the renderer's
//! surface and the cursor; the frame itself is the runtime's, run stage by
//! stage in the order `Runtime`'s header gives.
//!
//! A development run differs from an exported game only in what it reads: the
//! user's settings for how to start (backend, threads, validation, the log
//! floor and the present mode), the project's sources rather than its pack, and
//! the watchers that reimport an asset or rebuild the scripts on save.

use std::sync::Arc;

use vulkano::VulkanLibrary;
use vulkano::instance::debug::{
    DebugUtilsMessageSeverity, DebugUtilsMessageType, DebugUtilsMessenger,
    DebugUtilsMessengerCallback, DebugUtilsMessengerCreateInfo,
};
use vulkano::instance::{Instance, InstanceCreateFlags, InstanceCreateInfo};
use vulkano::swapchain::Surface;
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, DeviceId, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{CursorGrabMode, Window, WindowId};

use crate::editor::settings::SettingsStore;
use crate::gfx::BackendChoice;
use crate::gfx::RenderBackend;
use crate::gfx::vulkan::VulkanRenderer;
use crate::runtime::Runtime;
use crate::scene::{InputState, PresentSettings};
use crate::stats::FrameStats;
use orrin_ecs::World;

struct Active {
    window: Arc<Window>,
    renderer: VulkanRenderer,
}

pub struct App {
    /// `None` on a run that does not draw through Vulkan.
    instance: Option<Arc<Instance>>,
    /// Before `runtime`, so the renderer goes before the world.
    active: Option<Active>,
    runtime: Runtime,
    /// Whether the window holds the cursor now, so a change is applied once.
    cursor_grabbed: bool,
    /// Kept alive for the process: dropping the messenger stops validation
    /// output, which is exactly when you need it most.
    _debug_messenger: Option<DebugUtilsMessenger>,
    /// Opened at the start of [`run`](App::run), since what a run starts with
    /// is in it, and applied to the world when the window exists.
    settings: Option<SettingsStore>,
}

impl App {
    pub fn run() {
        let shipped = cfg!(feature = "export");

        // The one place the player resolves the user's directory: everything
        // else is handed it, so a test or a harness never reads the settings
        // of whoever ran it. An exported game keeps none. Before the log
        // stream, whose floor is one of the settings, so what reading them has
        // to say is logged once the stream exists.
        let (settings, heard) = SettingsStore::open(if shipped {
            None
        } else {
            orrin_project::user::dir()
        });
        let startup = settings.current().startup.clone();

        // First of what logs, so that everything below it — and every exit it
        // takes — is heard.
        let log = crate::logging::LogConfig::for_this_build_with(startup.log_floor());
        let log_floor = log.min_level;
        let console = crate::logging::init(log);
        for line in heard {
            tracing::warn!("{line}");
        }

        // Before anything that might dispatch into it — the scene build decodes
        // textures across it, and that happens on the first `resumed`.
        crate::threads::init_with(startup.threads());

        let event_loop = EventLoop::new().unwrap();
        event_loop.set_control_flow(ControlFlow::Poll);

        let backend = BackendChoice::from_env_and(startup.backend_choice());
        let validate = validation_wanted(startup.validation());
        let (instance, debug_messenger) = match backend {
            BackendChoice::Vulkan => {
                let (instance, messenger) = create_vulkan_instance(&event_loop, validate);
                (Some(instance), messenger)
            }
            BackendChoice::Metal => (None, None),
        };

        if shipped
            && !crate::profile::shipped_game_profiles(
                std::env::var("ORRIN_PROFILE").ok().as_deref(),
            )
        {
            crate::profile::set_enabled(false);
        }
        let project = if shipped {
            match Self::shipped_project() {
                Ok(project) => Some(project),
                Err(err) => {
                    tracing::error!("{err}");
                    std::process::exit(1);
                }
            }
        } else {
            let cwd = std::env::current_dir().unwrap_or_else(|err| {
                tracing::error!("cannot read the current directory: {err}");
                std::process::exit(1);
            });

            // A manifest that exists but doesn't load is fatal: silently falling
            // back to the demo scene would hide the user's real project.
            match orrin_project::Project::locate(&cwd) {
                Ok(project) => project,
                Err(err) => {
                    tracing::error!("{err}");
                    std::process::exit(1);
                }
            }
        };
        if let Some(project) = &project {
            tracing::info!(
                "project `{}` at {}",
                project.name(),
                project.root().display()
            );
        }

        // Opened here rather than with the world's resources, because
        // enumerating input devices is an OS scan and the cold-start gate
        // measures `install_default_resources`. Its cost belongs to the run,
        // not to the number that guards scene construction.
        let gamepads = match crate::scene::input::Gamepads::new() {
            Ok(gamepads) => Some(gamepads),
            Err(error) => {
                tracing::warn!("{error}");
                None
            }
        };

        let mut app = App {
            instance,
            active: None,
            runtime: Runtime::new(project, shipped, console, gamepads, log_floor),
            cursor_grabbed: false,
            _debug_messenger: debug_messenger,
            settings: Some(settings),
        };

        event_loop.run_app(&mut app).unwrap();
    }

    /// The game this executable was exported as, from the `orrin.json` beside
    /// it. Never the working directory: a player starts a game from a desktop
    /// shortcut, a launcher or a terminal anywhere, and none of them is the
    /// game's directory.
    fn shipped_project() -> Result<orrin_project::Project, String> {
        let exe = std::env::current_exe()
            .map_err(|err| format!("cannot find this executable's own location: {err}"))?;
        let manifest = exe
            .parent()
            .unwrap_or(std::path::Path::new("."))
            .join(orrin_project::export::FILE_NAME);
        if !manifest.is_file() {
            return Err(format!(
                "{} is missing, so this game does not know what to run. Copy the whole \
                 exported directory, not only the executable",
                manifest.display()
            ));
        }
        orrin_project::Project::from_export(&manifest).map_err(|err| err.to_string())
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.active.is_some() {
            return;
        }

        let title = self
            .runtime
            .project()
            .map_or_else(|| "Orrin".to_owned(), |project| project.name().to_owned());
        let window = Arc::new(
            event_loop
                .create_window(Window::default_attributes().with_title(title))
                .unwrap(),
        );
        let size = window.inner_size();
        let settings = self
            .settings
            .take()
            .unwrap_or_else(|| SettingsStore::open(None).0);
        // Before the swapchain exists, so the saved present mode is the one it
        // is built with rather than a recreate on the first frame.
        settings.current().apply_to_world(&self.runtime.world);
        let present = *self.runtime.world.resource::<PresentSettings>();
        let mut renderer = match self.instance.as_ref() {
            Some(instance) => {
                let surface = Surface::from_window(instance.clone(), window.clone()).unwrap();
                VulkanRenderer::new(instance, surface, [size.width, size.height], present)
            }
            None => metal_renderer(&window, [size.width, size.height], present),
        };

        let device = renderer.device_label();
        self.runtime
            .world
            .resource_mut::<FrameStats>()
            .set_device(device);
        self.runtime
            .open_asset_database(crate::asset_db::Target::of(&renderer));
        self.runtime.open_game(&mut renderer);

        // One entry Behaviour; it finds or spawns everything else itself
        // through the script API. See `Runtime::boot_scripting`.
        #[cfg(feature = "scripting")]
        self.runtime.boot_scripting();

        // A game is played, not edited: there is no transport to press, and no
        // editor to press it in.
        self.runtime
            .world
            .resource_mut::<crate::scene::Play>()
            .set(crate::scene::PlayState::Playing);

        self.runtime
            .print_run_banner(&renderer, self._debug_messenger.is_some());

        self.active = Some(Active { window, renderer });
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let Some(active) = self.active.as_mut() else {
            return;
        };
        let runtime = &mut self.runtime;
        runtime
            .world
            .resource_mut::<InputState>()
            .on_window_event(&event, false);

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                active.renderer.resize([size.width, size.height]);
            }
            WindowEvent::RedrawRequested => {
                let Active { window, renderer } = active;
                let frame = runtime.begin_frame(renderer, |_| {});
                apply_cursor_grab(&runtime.world, &mut self.cursor_grabbed, window);
                runtime.simulate(&frame, renderer.extent(), false, false);
                runtime.settle();
                runtime.prepare(renderer);
                runtime.render(renderer, None);
                runtime.end_frame(renderer);
            }
            _ => {}
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        self.runtime
            .world
            .resource_mut::<InputState>()
            .on_device_event(&event);
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(active) = self.active.as_ref() {
            active.window.request_redraw();
        }
    }
}

/// Hold or release the cursor as the game asks — see `scene::input::cursor`.
/// Once a frame, before the scripts tick, so a game that asks this frame looks
/// from the next.
fn apply_cursor_grab(world: &World, grabbed: &mut bool, window: &Window) {
    let live = world.resource::<crate::scene::Play>().is_live();
    let focused = world.resource::<InputState>().focused();
    let lock = {
        let mut lock = world.resource_mut::<crate::scene::CursorLock>();
        if !live {
            lock.request(false, false);
        }
        *lock
    };
    let grab = crate::scene::input::wants_grab(false, live, focused, lock);
    if grab == *grabbed {
        return;
    }
    *grabbed = grab;
    window.set_cursor_visible(!grab);
    let mode = if grab {
        CursorGrabMode::Locked
    } else {
        CursorGrabMode::None
    };
    // Locked is unsupported on some platforms; fall back to Confined.
    let _ = window.set_cursor_grab(mode).or_else(|_| {
        window.set_cursor_grab(if grab {
            CursorGrabMode::Confined
        } else {
            CursorGrabMode::None
        })
    });
}

/// The Vulkan instance a Vulkan run draws through, with the validation
/// messenger that has to live as long as it does. `display` is whatever owns
/// the windowing connection: winit's event loop here, GPUI's window in the
/// editor.
pub fn create_vulkan_instance(
    display: &impl winit::raw_window_handle::HasDisplayHandle,
    validate: bool,
) -> (Arc<Instance>, Option<DebugUtilsMessenger>) {
    let library = VulkanLibrary::new().expect("failed to load vulkan library");
    let mut enabled_extensions = Surface::required_extensions(display)
        .unwrap()
        .union(&crate::gfx::vulkan::upscaler_instance_extensions(&library));

    // Architecture §3.5: validation on in every dev build. Silently skipped
    // when the layer isn't installed, so a machine without the Vulkan SDK
    // (and CI) still runs — a GPU crash with no named cause is the thing
    // this exists to prevent.
    let validation = validate && has_validation_layer(&library);
    if validation {
        enabled_extensions.ext_debug_utils = true;
    }

    let instance = Instance::new(
        library,
        InstanceCreateInfo {
            flags: InstanceCreateFlags::ENUMERATE_PORTABILITY,
            enabled_extensions,
            enabled_layers: if validation {
                vec![VALIDATION_LAYER.to_owned()]
            } else {
                Vec::new()
            },
            ..Default::default()
        },
    )
    .expect("failed to create instance");

    let debug_messenger = validation.then(|| attach_debug_messenger(&instance));
    if validation {
        tracing::info!("Vulkan validation layer enabled");
    } else if validate {
        tracing::warn!(
            "validation requested but `{VALIDATION_LAYER}` isn't installed; \
             GPU errors will not be named (install the Vulkan SDK)"
        );
    }
    (instance, debug_messenger)
}

/// A renderer whose frames end in `window`'s Metal layer.
#[cfg(target_os = "macos")]
fn metal_renderer(window: &Window, extent: [u32; 2], present: PresentSettings) -> VulkanRenderer {
    use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};
    let RawWindowHandle::AppKit(handle) = window
        .window_handle()
        .expect("the window has no native handle")
        .as_raw()
    else {
        unreachable!("a macOS window is an AppKit one");
    };
    VulkanRenderer::windowed_metal(handle.ns_view, extent, present).unwrap_or_else(|reason| {
        tracing::error!("ORRIN_BACKEND=metal cannot start: {reason}");
        std::process::exit(1);
    })
}

#[cfg(not(target_os = "macos"))]
fn metal_renderer(_: &Window, _: [u32; 2], _: PresentSettings) -> VulkanRenderer {
    unreachable!("BackendChoice never picks Metal off macOS")
}

const VALIDATION_LAYER: &str = "VK_LAYER_KHRONOS_validation";
pub(crate) const VALIDATION_ENV: &str = "ORRIN_VALIDATION";

/// Whether this run validates, given the user's saved choice.
pub fn validation_wanted(saved: Option<bool>) -> bool {
    should_validate(
        std::env::var(VALIDATION_ENV).ok().as_deref(),
        saved,
        cfg!(debug_assertions),
    )
}

/// On by default in dev builds; `ORRIN_VALIDATION=0`/`1` overrides either way,
/// so a release build can be checked without rebuilding it as debug, and the
/// user's saved choice stands between the two.
fn should_validate(env: Option<&str>, saved: Option<bool>, debug: bool) -> bool {
    validation_named(env).or(saved).unwrap_or(debug)
}

/// What `ORRIN_VALIDATION` asks for: `0` and `false` are off, anything else
/// set is on.
pub(crate) fn validation_named(env: Option<&str>) -> Option<bool> {
    match env.map(str::trim) {
        None | Some("") => None,
        Some("0") | Some("false") => Some(false),
        Some(_) => Some(true),
    }
}

fn has_validation_layer(library: &Arc<VulkanLibrary>) -> bool {
    library
        .layer_properties()
        .map(|mut layers| layers.any(|layer| layer.name() == VALIDATION_LAYER))
        .unwrap_or(false)
}

/// Print validation messages with the offending object named, per architecture
/// §3.5. Errors go to stderr so a crash log carries them.
fn attach_debug_messenger(instance: &Arc<Instance>) -> DebugUtilsMessenger {
    // SAFETY: the callback only formats and prints; it makes no Vulkan calls.
    let callback = unsafe {
        DebugUtilsMessengerCallback::new(|severity, message_type, data| {
            let id = data
                .message_id_name
                .map(|name| format!("{name}: "))
                .unwrap_or_default();
            let message = data.message;
            if severity.intersects(DebugUtilsMessageSeverity::ERROR) {
                tracing::error!("vulkan: {id}{message}");
            } else if severity.intersects(DebugUtilsMessageSeverity::WARNING) {
                tracing::warn!("vulkan: {id}{message}");
            } else {
                tracing::info!("vulkan: {id}{message}");
            }
            let _ = message_type;
        })
    };

    // `ext_debug_utils` was enabled on the instance above, which is the only
    // precondition beyond the callback's.
    DebugUtilsMessenger::new(
        instance.clone(),
        DebugUtilsMessengerCreateInfo {
            message_severity: DebugUtilsMessageSeverity::ERROR | DebugUtilsMessageSeverity::WARNING,
            message_type: DebugUtilsMessageType::GENERAL
                | DebugUtilsMessageType::VALIDATION
                | DebugUtilsMessageType::PERFORMANCE,
            ..DebugUtilsMessengerCreateInfo::user_callback(callback)
        },
    )
    .expect("failed to create the validation messenger")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validation_takes_the_environment_then_the_setting_then_the_build() {
        assert!(!should_validate(Some("0"), Some(true), true));
        assert!(!should_validate(Some("false"), Some(true), true));
        assert!(should_validate(Some("1"), Some(false), false));
        assert!(!should_validate(None, Some(false), true));
        assert!(should_validate(None, Some(true), false));
        assert!(should_validate(None, None, true), "on in a debug build");
        assert!(!should_validate(None, None, false), "off in a release one");
        assert!(!should_validate(Some(" "), Some(false), true), "blank");
        assert_eq!(validation_named(Some(" ")), None);
        assert_eq!(validation_named(Some("0")), Some(false));
    }
}
