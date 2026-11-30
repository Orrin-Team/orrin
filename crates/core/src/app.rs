use std::path::PathBuf;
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

use crate::camera_controller::CameraController;
use crate::editor::Editor;
use crate::gfx::BackendChoice;
use crate::gfx::RenderBackend;
use crate::gfx::vulkan::VulkanRenderer;
use crate::profile_scope;
use crate::runtime::Runtime;
use crate::scene::{Camera, Diagnostics, InputState, PresentSettings};
use crate::stats::FrameStats;
use orrin_ecs::World;

struct Active {
    window: Arc<Window>,
    renderer: VulkanRenderer,
    editor: Editor,
}

/// winit's host for the [`Runtime`]: an exported game, and the egui editor
/// until the GPUI one replaces it. What it owns is what has a window in it —
/// the window, the renderer's surface, the editor, the fly camera, the cursor
/// and the storybook's window; the frame itself is the runtime's.
pub struct App {
    /// `None` on a run that does not draw through Vulkan.
    instance: Option<Arc<Instance>>,
    backend: BackendChoice,
    /// Before `runtime`, so the editor and the renderer go before the world.
    active: Option<Active>,
    runtime: Runtime,
    camera_controller: CameraController,
    /// The window the open story is drawn in, and its painter, made the first
    /// time one opens so a session that never opens one pays nothing for it.
    #[cfg(feature = "scripting")]
    story_window: Option<StoryWindow>,
    #[cfg(feature = "scripting")]
    story_ui: Option<crate::gfx::ui::Painter>,
    /// Whether the window holds the cursor now, so a change is applied once.
    cursor_grabbed: bool,
    /// Kept alive for the process: dropping the messenger stops validation
    /// output, which is exactly when you need it most.
    _debug_messenger: Option<DebugUtilsMessenger>,
    /// Opened at the start of [`run`](App::run), since what a run starts with
    /// is in it, and handed to the editor when the window exists.
    settings: Option<crate::editor::settings::SettingsStore>,
    /// The editor asked to start again once the event loop has returned.
    restart: bool,
}

/// How this process was started, so a restart can start it the same way.
struct Launch {
    exe: PathBuf,
    args: Vec<std::ffi::OsString>,
    cwd: PathBuf,
}

impl Launch {
    /// Read as the process starts rather than as it restarts: on Linux
    /// `current_exe` reads `/proc/self/exe`, which names a binary rebuilt since
    /// as `… (deleted)`.
    fn of_this_process() -> Option<Self> {
        Some(Self {
            exe: std::env::current_exe().ok()?,
            args: std::env::args_os().skip(1).collect(),
            cwd: std::env::current_dir().ok()?,
        })
    }
}

impl App {
    pub fn run() {
        let shipped = cfg!(feature = "export");
        let launch = Launch::of_this_process();

        // The one place the user's directory is resolved: everything else is
        // handed it, so a test or a harness never reads the settings of
        // whoever ran it. An exported game is not the editor and keeps none.
        // Before the log stream, whose floor is one of the settings, so what
        // reading them has to say is logged once the stream exists.
        let (settings, heard) = crate::editor::settings::SettingsStore::open(if shipped {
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
        let validate = should_validate(
            std::env::var(VALIDATION_ENV).ok().as_deref(),
            startup.validation(),
            cfg!(debug_assertions),
        );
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
            backend,
            active: None,
            runtime: Runtime::new(project, shipped, console, gamepads, log_floor),
            camera_controller: CameraController::new(),
            #[cfg(feature = "scripting")]
            story_window: None,
            #[cfg(feature = "scripting")]
            story_ui: None,
            cursor_grabbed: false,
            _debug_messenger: debug_messenger,
            settings: Some(settings),
            restart: false,
        };

        event_loop.run_app(&mut app).unwrap();
        // Only once the app is gone: the editor's `Drop` keeps the settings and
        // the layout and waits for autosave, and the world goes before the
        // script host. `run_app` returns on every platform this builds for.
        let restart = app.restart;
        drop(app);
        if restart {
            relaunch(launch);
        }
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
        let shipped = self.runtime.shipped();

        let title = match self.runtime.project() {
            Some(project) if shipped => project.name().to_owned(),
            _ => "Orrin".to_owned(),
        };
        let window = Arc::new(
            event_loop
                .create_window(Window::default_attributes().with_title(title))
                .unwrap(),
        );
        let size = window.inner_size();
        let mut settings = self
            .settings
            .take()
            .unwrap_or_else(|| crate::editor::settings::SettingsStore::open(None).0);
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
        if !shipped {
            // Blender's path and the live link, and every change to them.
            settings.drive_blender(&self.runtime.world);
        }
        self.runtime.open_scene(&mut renderer);
        self.camera_controller
            .sync_from(&self.runtime.world.resource::<Camera>());

        // Attach one entry Behaviour; it finds or spawns everything else itself
        // through the script API. Both the scripts directory and the entry type
        // resolve as env override > project manifest > built-in default, so a
        // developer can always point a run at something else without editing
        // the manifest.
        #[cfg(feature = "scripting")]
        let scripts_dir = self.runtime.boot_scripting();
        #[cfg(not(feature = "scripting"))]
        let scripts_dir = None;

        let mut editor = Editor::new(
            event_loop,
            window.clone(),
            renderer.max_texture_side(),
            self.runtime.project(),
            scripts_dir,
            settings,
            self.backend,
        );
        if !shipped {
            // Listens only once Settings ▸ Agents or `ORRIN_REMOTE` asks.
            editor.offer_remote();
        }
        self.camera_controller.configure(editor.fly_camera());

        if shipped {
            // A game is played, not edited: there is no transport to press, and
            // no editor to press it in.
            self.runtime
                .world
                .resource_mut::<crate::scene::Play>()
                .set(crate::scene::PlayState::Playing);
            self.runtime.world.resource_mut::<Diagnostics>().overlay = false;
        }

        self.runtime
            .print_run_banner(&renderer, self._debug_messenger.is_some());

        self.active = Some(Active {
            window,
            renderer,
            editor,
        });
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        #[cfg_attr(not(feature = "scripting"), allow(unused_variables))] window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(active) = self.active.as_mut() else {
            return;
        };
        let runtime = &mut self.runtime;
        let shipped = runtime.shipped();

        // The storybook's window is the story's alone: none of what follows —
        // the editor, the fly camera, the game's input — hears of it.
        #[cfg(feature = "scripting")]
        if self
            .story_window
            .as_ref()
            .is_some_and(|story| story.window.id() == window_id)
        {
            match &event {
                WindowEvent::CloseRequested => {
                    runtime
                        .world
                        .resource_mut::<crate::ui::story::Storybook>()
                        .open = None;
                }
                WindowEvent::Resized(size) => {
                    active.renderer.resize_ui_window([size.width, size.height]);
                }
                _ => {}
            }
            runtime.stories().on_window_event(&event);
            return;
        }

        // Ahead of egui, and it has to be: the switch this answers is the one that
        // takes egui out of the frame, so it cannot be a key egui is asked about
        // first. F1 rather than a checkbox for the same reason — a UI that is off
        // cannot offer the control that turns it back on.
        if !shipped && pressed_overlay_toggle(&event) {
            let mut diagnostics = runtime.world.resource_mut::<Diagnostics>();
            diagnostics.overlay = !diagnostics.overlay;
        }
        let overlay_on = runtime.world.resource::<Diagnostics>().overlay;

        // The editor sees events first; when it doesn't want one, the camera
        // controller and the script-facing InputState may. All three apply the
        // same egui gate.
        //
        // Skipped entirely with the overlay off, and not merely ignored: egui
        // accumulates window events into the input it hands over at the start of
        // each frame, so feeding a UI that never runs one is an unbounded queue as
        // well as work nobody reads. It also means "overlay off" measures the
        // editor's absence rather than its silence.
        let egui_wants = if overlay_on {
            active.editor.on_window_event(&event)
        } else {
            false
        };
        runtime
            .world
            .resource_mut::<InputState>()
            .on_window_event(&event, egui_wants);
        // The fly camera is the editor's; in a game the camera is the scripts'.
        if !shipped {
            self.camera_controller
                .process_window_event(&event, egui_wants);
        }

        match event {
            // The editor asks first over unsaved work, with the overlay put back
            // so the question is seen; a game has none to lose.
            WindowEvent::CloseRequested => {
                if shipped || active.editor.close_requested() {
                    close(&mut active.renderer, event_loop);
                } else {
                    runtime.world.resource_mut::<Diagnostics>().overlay = true;
                }
            }
            WindowEvent::Resized(size) => {
                active.renderer.resize([size.width, size.height]);
            }
            WindowEvent::RedrawRequested => {
                let Active {
                    window,
                    renderer,
                    editor,
                } = active;

                // An agent's playtest is a device too, and lands where the
                // window's events have: before the resolve that reads them.
                let extent = renderer.extent();
                let frame = runtime.begin_frame(renderer, |world| {
                    editor.feed_game_input(world, extent);
                });
                if frame.scene_landed {
                    self.camera_controller
                        .sync_from(&runtime.world.resource::<Camera>());
                }

                let game_cursor = apply_cursor_grab(
                    &runtime.world,
                    shipped,
                    self.camera_controller.looking(),
                    &mut self.cursor_grabbed,
                    window,
                );
                self.camera_controller.set_game_cursor(game_cursor);

                #[cfg(feature = "scripting")]
                let reload_requested = editor.take_script_reload_request();
                #[cfg(not(feature = "scripting"))]
                let reload_requested = false;
                let reload = runtime.simulate(
                    &frame,
                    renderer.extent(),
                    overlay_on && !shipped,
                    reload_requested,
                );
                if let Some(reload) = reload {
                    editor.script_reloaded(reload.swapped, reload.message);
                }

                // An agent's requests, at the one point in the frame the
                // remote touches the world: after the drain, so `console_read`
                // finds this frame's lines, and before the UI, overlay or not.
                editor.serve_remote(&mut runtime.world, &runtime.registry);

                // Before extraction: the UI may spawn/despawn/edit entities.
                //
                // Not run at all with the overlay off. That is deliberate and it
                // is the whole measurement: `Editor::run` opens an egui pass that
                // only `Editor::draw` closes, so running one without drawing it
                // would leave the pass unbalanced — and the UI's own layout and
                // tessellation are most of what the editor costs, so skipping the
                // draw alone would answer a question nobody asked.
                // And not every frame with it on: the UI is rebuilt at its own
                // cadence and redrawn as it was in between — see
                // `editor::cadence`. Decided once, here, because `run` and
                // `overlay` are one egui pass and have to agree.
                let ui_due = overlay_on && editor.ui_due(std::time::Instant::now());
                if ui_due {
                    profile_scope!("editor");
                    editor.run(&mut runtime.world, &runtime.registry);
                    self.camera_controller.configure(editor.fly_camera());
                    if editor.take_camera_moved() {
                        self.camera_controller
                            .sync_from(&runtime.world.resource::<Camera>());
                    }
                }

                // After the UI, so the editor's own camera edits are the
                // baseline the controller builds on.
                if !shipped {
                    let before = *runtime.world.resource::<Camera>();
                    self.camera_controller.set_view_height(renderer.extent()[1]);
                    if self.camera_controller.wants_pivot() {
                        self.camera_controller
                            .set_selection_centre(editor.selection_centre(&runtime.world));
                    }
                    self.camera_controller
                        .update(&mut runtime.world.resource_mut::<Camera>(), frame.delta);
                    let after = *runtime.world.resource::<Camera>();
                    if overlay_on
                        && (before.position != after.position
                            || before.target != after.target
                            || before.up != after.up)
                    {
                        editor.camera_moved();
                    }
                }

                runtime.settle();
                // After the propagation, so an outline is where its body is
                // drawn this frame.
                if overlay_on && !shipped {
                    editor.outline_colliders(&runtime.world);
                }

                runtime.prepare(renderer);
                // The open story, laid out in its own world for its own
                // window, which is drawn after the frame below.
                #[cfg(feature = "scripting")]
                {
                    let (world, stories) = runtime.world_and_stories();
                    sync_story_window(
                        event_loop,
                        world,
                        &mut self.story_window,
                        stories,
                        self.instance.as_ref(),
                        renderer,
                    );
                    if self.story_window.is_some() {
                        let painter = self
                            .story_ui
                            .get_or_insert_with(crate::gfx::ui::Painter::new);
                        runtime.update_story(renderer, painter, frame.delta);
                    }
                }

                if let Some(view) = editor.take_screenshot_request() {
                    renderer.request_screenshot(view);
                }
                let overlay: Option<crate::gfx::vulkan::Overlay<'_>> = overlay_on.then(|| {
                    if ui_due {
                        editor.overlay()
                    } else {
                        editor.cached_overlay()
                    }
                });
                runtime.render(renderer, overlay);
                // Only a frame the remote asked of drew one; for any other this
                // is the check of an `Option`.
                let reading = std::time::Instant::now();
                if let Some(taken) = renderer.take_screenshot() {
                    editor.screenshot_taken(taken, reading.elapsed());
                }

                #[cfg(feature = "scripting")]
                if renderer.has_ui_window()
                    && let Some(painter) = &self.story_ui
                {
                    profile_scope!("storybook window");
                    renderer.render_ui_window(painter.frame());
                }

                runtime.end_frame(renderer);

                // After the frame, and by the way closing the window goes, so
                // the editor is dropped exactly as it is then.
                if editor.take_restart_request() {
                    self.restart = true;
                    close(renderer, event_loop);
                }
                if editor.take_quit_request() {
                    close(renderer, event_loop);
                }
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
        if !self.runtime.shipped() {
            self.camera_controller.process_device_event(&event);
        }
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

    /// Every way out of the loop comes through here, including the one that
    /// never returns from it: on macOS, Quit from the app menu, Cmd+Q and the
    /// Dock's Quit terminate the process from inside `applicationWillTerminate`,
    /// so `run_app` does not return and nothing `App` owns is dropped. What
    /// must not outlive the editor is let go here rather than left to `Drop`.
    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(active) = self.active.as_mut() {
            active.editor.stop_remote();
        }
    }
}

fn close(renderer: &mut VulkanRenderer, event_loop: &ActiveEventLoop) {
    // Its surface before its window, which the renderer cannot promise once
    // the app is being torn down.
    renderer.close_ui_window();
    event_loop.exit();
}

/// Start this program again as [`Launch`] says it was started. Nothing is
/// waited on: the new process is the session from here.
fn relaunch(launch: Option<Launch>) {
    let Some(Launch { exe, args, cwd }) = launch else {
        tracing::error!(
            "cannot restart: where this executable is could not be read; start Orrin again"
        );
        return;
    };
    match relaunch_command(&exe, &args, &cwd).spawn() {
        Ok(_) => tracing::info!("restarting {}", exe.display()),
        Err(error) => tracing::error!(
            "cannot restart {}: {error}; start Orrin again",
            exe.display()
        ),
    }
}

/// Hold or release the cursor for whichever of the fly camera and the game
/// wants it — see `scene::input::cursor`. Once a frame, so the two cannot
/// release each other's grab, and before the scripts tick, so a game that asks
/// this frame looks from the next. Returns whether the game holds it, which
/// the editor camera's orbit, pan and wheel stand aside for.
fn apply_cursor_grab(
    world: &World,
    shipped: bool,
    fly_camera_looking: bool,
    grabbed: &mut bool,
    window: &Window,
) -> bool {
    /// `Escape` in the engine's key numbering; see `scene::input::keys`.
    const ESCAPE: u32 = 46;
    let live = world.resource::<crate::scene::Play>().is_live();
    let (focused, escaped) = {
        let input = world.resource::<InputState>();
        (input.focused(), input.key_pressed(ESCAPE))
    };
    let lock = {
        let mut lock = world.resource_mut::<crate::scene::CursorLock>();
        if !live || (escaped && !shipped) {
            lock.request(false, false);
        }
        *lock
    };
    let game = crate::scene::input::wants_grab(false, live, focused, lock);
    let grab = crate::scene::input::wants_grab(fly_camera_looking, live, focused, lock);
    if grab == *grabbed {
        return game;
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
    game
}

/// Whether this event is the press that toggles the editor overlay.
///
/// Read off the raw winit event rather than through [`InputState`], because that
/// table is the one C# `KeyCode` mirrors field for field — an editor keybind is
/// no reason to grow a scripting ABI.
fn pressed_overlay_toggle(event: &WindowEvent) -> bool {
    use winit::event::{ElementState, KeyEvent};
    use winit::keyboard::{KeyCode, PhysicalKey};

    matches!(
        event,
        WindowEvent::KeyboardInput {
            event: KeyEvent {
                physical_key: PhysicalKey::Code(KeyCode::F1),
                state: ElementState::Pressed,
                repeat: false,
                ..
            },
            ..
        }
    )
}

/// The Vulkan instance a Vulkan run draws through, with the validation
/// messenger that has to live as long as it does.
fn create_vulkan_instance(
    event_loop: &EventLoop<()>,
    validate: bool,
) -> (Arc<Instance>, Option<DebugUtilsMessenger>) {
    let library = VulkanLibrary::new().expect("failed to load vulkan library");
    let mut enabled_extensions = Surface::required_extensions(event_loop)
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

/// The storybook's window, and the story it was opened or retitled for.
#[cfg(feature = "scripting")]
struct StoryWindow {
    window: Arc<Window>,
    story: String,
}

/// Open, retitle or close the storybook's window to match the story the
/// editor has open. A window that cannot be made closes the story rather than
/// leaving it open with nowhere to draw.
#[cfg(feature = "scripting")]
fn sync_story_window(
    event_loop: &ActiveEventLoop,
    world: &World,
    shown: &mut Option<StoryWindow>,
    runner: &mut crate::storybook::StoryRunner,
    instance: Option<&Arc<Instance>>,
    renderer: &mut VulkanRenderer,
) {
    use crate::storybook::{WindowChange, window_change};
    use crate::ui::story::Storybook;

    let wanted = world.resource::<Storybook>().open.clone();
    let title = |story: &str| format!("Storybook — {story}");
    match window_change(wanted.as_deref(), shown.as_ref().map(|w| w.story.as_str())) {
        WindowChange::Keep => {}
        WindowChange::Retitle => {
            if let (Some(shown), Some(story)) = (shown.as_mut(), wanted) {
                shown.window.set_title(&title(&story));
                shown.story = story;
            }
        }
        WindowChange::Close => {
            renderer.close_ui_window();
            *shown = None;
            runner.close();
        }
        WindowChange::Open => {
            let story = wanted.unwrap_or_default();
            let attributes = Window::default_attributes()
                .with_title(title(&story))
                .with_inner_size(winit::dpi::LogicalSize::new(1280.0, 720.0));
            let opened = event_loop
                .create_window(attributes)
                .map_err(|e| e.to_string())
                .and_then(|window| {
                    let window = Arc::new(window);
                    let size = window.inner_size();
                    let surface = match instance {
                        Some(instance) => Surface::from_window(instance.clone(), window.clone())
                            .map(crate::gfx::vulkan::UiSurface::Vulkan)
                            .map_err(|e| e.to_string()),
                        None => metal_surface(&window),
                    }?;
                    renderer.open_ui_window(surface, [size.width, size.height])?;
                    runner.set_extent([size.width, size.height]);
                    Ok(window)
                });
            match opened {
                Ok(window) => *shown = Some(StoryWindow { window, story }),
                Err(reason) => {
                    tracing::warn!("the storybook window could not open: {reason}");
                    world.resource_mut::<Storybook>().open = None;
                }
            }
        }
    }
}

#[cfg(all(feature = "scripting", target_os = "macos"))]
fn metal_surface(window: &Window) -> Result<crate::gfx::vulkan::UiSurface, String> {
    use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};
    match window.window_handle().map_err(|e| e.to_string())?.as_raw() {
        RawWindowHandle::AppKit(handle) => Ok(crate::gfx::vulkan::UiSurface::Metal(handle.ns_view)),
        _ => Err("a macOS window is an AppKit one".into()),
    }
}

#[cfg(all(feature = "scripting", not(target_os = "macos")))]
fn metal_surface(_: &Window) -> Result<crate::gfx::vulkan::UiSurface, String> {
    unreachable!("BackendChoice never picks Metal off macOS")
}

const VALIDATION_LAYER: &str = "VK_LAYER_KHRONOS_validation";
pub(crate) const VALIDATION_ENV: &str = "ORRIN_VALIDATION";

/// On by default in dev builds; `ORRIN_VALIDATION=0`/`1` overrides either way,
/// so a release build can be checked without rebuilding it as debug, and the
/// editor's saved choice stands between the two.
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

/// Starting this program again as it was started: the same executable,
/// arguments and working directory, with the environment inherited.
fn relaunch_command(
    exe: &std::path::Path,
    args: &[std::ffi::OsString],
    cwd: &std::path::Path,
) -> std::process::Command {
    let mut command = std::process::Command::new(exe);
    command.args(args).current_dir(cwd);
    command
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
    use std::ffi::OsString;
    use std::path::Path;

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

    /// The same program, in the same place, asked the same thing: what the
    /// user typed to start it is what starts it again.
    #[test]
    fn the_relaunch_is_the_same_executable_arguments_and_directory() {
        let exe = Path::new("/opt/orrin/orrin-core");
        let args = [OsString::from("--flag"), OsString::from("two words")];
        let cwd = Path::new("/home/someone/game");
        let command = relaunch_command(exe, &args, cwd);
        assert_eq!(command.get_program(), exe.as_os_str());
        assert_eq!(
            command.get_args().collect::<Vec<_>>(),
            ["--flag", "two words"]
        );
        assert_eq!(command.get_current_dir(), Some(cwd));
        assert_eq!(
            command.get_envs().count(),
            0,
            "the environment is inherited untouched"
        );
    }
}
