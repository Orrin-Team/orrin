//! The editor's one window: the engine under it, the panels over it, and the
//! frame that ties the two together.
//!
//! The engine is ticked from GPUI's display-link callback, every vsync, and
//! GPUI itself lays out and paints only when something calls `notify` — so a
//! still editor costs the frame nothing. The runtime's six stages run here in order, with the editor's own
//! work (the fly camera, for now) where `Runtime`'s header says it belongs.

use std::time::{Duration, Instant};

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::menu::{ContextMenuExt as _, PopupMenuItem};
use gpui_kit::component::{Disableable, Selectable, Sizable, h_flex, v_flex};
use gpui_kit::{
    App, Bounds, Context, FocusHandle, FontWeight, InteractiveElement, IntoElement, KeyDownEvent,
    KeyUpEvent, ModifiersChangedEvent, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent,
    ParentElement, Pixels, Point, Render, ScrollDelta, ScrollEvent, SharedString,
    StatefulInteractiveElement, Styled, Window, WindowControlArea, div, px,
};
use orrin_core::camera_controller::{CameraController, Modifiers};
use orrin_core::editor::flat;
use orrin_core::editor::session::EditorSession;
use orrin_core::editor::settings::SettingsStore;
use orrin_core::editor::viewport::{self, Feedback};
use orrin_core::gfx::RenderBackend;
use orrin_core::gfx::vulkan::OverlayFrame;
use orrin_core::gfx::vulkan::VulkanRenderer;
use orrin_core::runtime::Runtime;
use orrin_core::scene::{Camera, InputState, Play, PlayState, PresentSettings};
use orrin_core::stats::FrameStats;

use crate::host::{EngineView, RawMotion};
use crate::layout::{Kind, Layouts};
use crate::panels::assets::{self, Assets};
use crate::panels::console::{self, Console};
use crate::panels::hierarchy::{self, Hierarchy};
use crate::panels::import;
use crate::panels::inspector::{self, Inspector};
use crate::panels::palette::{self, Palette};
use crate::panels::profiler;
use crate::panels::settings;
use crate::panels::shader::{self, ShaderDoc};
use crate::panels::{tools, unsaved};
use crate::{commands, keys, theme};
use gpui_kit::prelude::FluentBuilder as _;
use orrin_core::editor::state::{GizmoMode, SceneRequest};

/// The macOS traffic lights sit in the title bar's first stretch. Elsewhere
/// the window's controls are the desktop's, and the menus sit there instead.
const TRAFFIC_LIGHTS: Pixels = if cfg!(target_os = "macos") {
    px(78.)
} else {
    px(8.)
};

pub struct Workspace {
    /// Before `runtime`, so the renderer goes before the world it drew.
    renderer: VulkanRenderer,
    /// The editor this window draws: selection, history, the play fork, the
    /// remote. It flushes the settings and waits for autosave as it goes.
    pub(crate) session: EditorSession,
    pub(crate) runtime: Runtime,
    /// The native surface the renderer presents to, which must outlive it.
    view: EngineView,
    /// The app's menus in the desktop's global menu, as macOS shows them.
    #[cfg(target_os = "linux")]
    _global_menu: Option<crate::global_menu::GlobalMenu>,
    /// The app's menus in the title bar, where the desktop has no menu bar to
    /// put them in.
    menu_bar: Option<gpui_kit::Entity<gpui_kit::component::menu::AppMenuBar>>,
    camera: CameraController,
    /// The root's: where commands land when nothing deeper holds the keys.
    focus: FocusHandle,
    viewport_focus: FocusHandle,
    /// Where the pointer last was over the viewport, in window pixels, for
    /// the motion the fly camera turns by.
    pointer: Option<Point<Pixels>>,
    /// Whether a button is held over the viewport, which defers prefs the
    /// session would otherwise write mid-drag.
    pointer_down: bool,
    /// What the scene's own tools saw of the primary button since the last
    /// frame, for `editor::viewport`.
    scene: ScenePointer,
    /// The gizmo's strokes and the selection's outline, handed to the
    /// renderer each frame; kept for its allocations.
    overlay: OverlayFrame,
    /// The marquee and the drag readout the scene's tools asked to show.
    feedback: Feedback,
    shift: bool,
    /// The mouse's raw motion, which a look turns by.
    motion: RawMotion,
    /// Whether the cursor is held now, so a change is applied once.
    cursor_held: bool,
    /// When the frame last ran, by either driver.
    last_tick: Instant,
    stats: Readout,
    pub(crate) hierarchy: Hierarchy,
    pub(crate) inspector: Inspector,
    pub(crate) console: Console,
    pub(crate) assets: Assets,
    pub(crate) profiler: profiler::ProfilerPanel,
    pub(crate) scenes: crate::panels::scenes::Scenes,
    /// The layout tab whose name is being typed, and the field.
    limits: crate::layout::Limits,
    naming_layout: Option<(
        usize,
        gpui_kit::Entity<gpui_kit::component::input::InputState>,
        gpui_kit::Subscription,
    )>,
    /// The selected entity's material on the renderer's sphere.
    pub(crate) inspector_sphere: crate::sphere::Sphere,
    /// A material asset's, on its page.
    pub(crate) browser_sphere: crate::sphere::Sphere,
    pub(crate) previews: crate::previews::Previews,
    pub(crate) layouts: Layouts,
    /// A control raised a request whose effect shows only once the session
    /// has applied it, so the frame that applies it redraws.
    pub(crate) redraw_after_update: bool,
    /// Errors logged when the frame last looked, for the console's Pause on
    /// error.
    errors_seen: u64,
    /// Whether the run banner is out: it names the drawable's size, which is
    /// the viewport's and unknown until the first layout.
    banner_printed: bool,
    /// Where the engine's view was last put, so it moves only on a change.
    placed: Option<Bounds<Pixels>>,
    pub(crate) palette: Option<Palette>,
    /// The Preferences window, while it is open.
    pub(crate) preferences: Option<gpui_kit::AnyWindowHandle>,
    pub(crate) shader: Option<ShaderDoc>,
    /// The animation graph open on the canvas.
    pub(crate) graph: Option<crate::panels::graph::GraphDoc>,
    /// The asset the inspector shows instead of the selection: the last thing
    /// clicked, as Unity's Inspector follows it.
    pub(crate) inspecting_asset: Option<orrin_registry::AssetId>,
    /// The mesh scale field of the asset inspected, kept across renders.
    pub(crate) import_field: Option<(
        orrin_registry::AssetId,
        gpui_kit::Entity<gpui_kit::component::input::InputState>,
    )>,
    /// The clip event fields of the mesh inspected, kept across renders.
    pub(crate) clip_event_fields: Option<crate::panels::clip_events::Fields>,
}

#[derive(Default)]
struct ScenePointer {
    /// Over the viewport and not over the tools floating on it.
    over: bool,
    over_tools: bool,
    down: bool,
    pressed: bool,
    press_at: Option<Point<Pixels>>,
    click: Option<Point<Pixels>>,
    alt: bool,
    command: bool,
}

/// How far a press may travel before its release is a drag rather than a
/// click, in points.
const CLICK_SLOP: f32 = 4.;

/// What the title bar says about the frame, refreshed twice a second rather
/// than every frame so the readout does not make GPUI redraw at 120 Hz.
#[derive(Default)]
struct Readout {
    shown: Option<Instant>,
    text: SharedString,
}

impl Workspace {
    pub fn new(
        mut runtime: Runtime,
        mut settings: SettingsStore,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let view = EngineView::below(window, settings.current().startup.validation());
        // The viewport's real size arrives with the first layout.
        let extent = [640, 360];

        // Before the drawable exists, so the saved present mode is the one it
        // is built with rather than a recreate on the first frame.
        settings.current().apply_to_world(&runtime.world);
        let present = *runtime.world.resource::<PresentSettings>();
        let mut renderer = view.renderer(extent, present).unwrap_or_else(|reason| {
            tracing::error!("the editor's renderer cannot start: {reason}");
            std::process::exit(1);
        });

        let device = renderer.device_label();
        runtime
            .world
            .resource_mut::<FrameStats>()
            .set_device(device);
        runtime.open_asset_database(orrin_core::asset_db::Target::of(&renderer));
        settings.drive_blender(&runtime.world);
        runtime.open_scene(&mut renderer);
        let scripts_dir = runtime.boot_scripting();

        let mut session = EditorSession::new(
            runtime.project(),
            scripts_dir,
            settings,
            EngineView::BACKEND,
        );
        // The panels edit `state.settings`; `settle_model` keeps what they change.
        let EditorSession {
            state, settings, ..
        } = &mut session;
        settings.begin_model(state);
        session.offer_remote();

        let mut camera = CameraController::new();
        camera.configure(session.fly_camera());
        camera.sync_from(&runtime.world.resource::<Camera>());

        #[cfg(target_os = "linux")]
        let global_menu = crate::global_menu::export(&view, window, cx);
        #[cfg(not(target_os = "linux"))]
        let global_menu: Option<()> = None;

        schedule(window, cx);
        keep_ticking(window, cx);
        // The window's close button asks the session first, as Quit does.
        let this = cx.entity().downgrade();
        window.on_window_should_close(cx, move |_, cx| {
            this.update(cx, |workspace, cx| {
                let close = workspace.session.close_requested();
                cx.notify();
                close
            })
            .unwrap_or(true)
        });
        let focus = cx.focus_handle();
        window.focus(&focus, cx);
        let settings_dir = session
            .settings
            .file()
            .and_then(|file| file.parent().map(std::path::Path::to_path_buf));
        let layouts = Layouts::new(cx.entity().downgrade(), settings_dir, window, cx);
        cx.subscribe(
            &layouts.area,
            |this, _, event: &gpui_kit::component::dock::DockEvent, cx| {
                if matches!(event, gpui_kit::component::dock::DockEvent::LayoutChanged) {
                    this.layouts.dirty = Some(Instant::now());
                    cx.notify();
                }
            },
        )
        .detach();
        Self {
            renderer,
            session,
            runtime,
            motion: RawMotion::install(&view),
            menu_bar: (!cfg!(target_os = "macos") && global_menu.is_none())
                .then(|| gpui_kit::component::menu::AppMenuBar::new(cx)),
            #[cfg(target_os = "linux")]
            _global_menu: global_menu,
            view,
            camera,
            focus,
            viewport_focus: cx.focus_handle(),
            pointer: None,
            pointer_down: false,
            scene: ScenePointer::default(),
            overlay: OverlayFrame::default(),
            feedback: Feedback::default(),
            shift: false,
            cursor_held: false,
            last_tick: Instant::now(),
            stats: Readout::default(),
            hierarchy: Hierarchy::new(window, cx),
            inspector: Inspector::default(),
            console: Console::default(),
            assets: Assets::default(),
            profiler: profiler::ProfilerPanel::default(),
            scenes: Default::default(),
            naming_layout: None,
            limits: Default::default(),
            inspector_sphere: crate::sphere::Sphere::new(
                orrin_core::gfx::vulkan::material_preview::Viewer::Inspector,
            ),
            browser_sphere: crate::sphere::Sphere::new(
                orrin_core::gfx::vulkan::material_preview::Viewer::Browser,
            ),
            previews: crate::previews::Previews::default(),
            layouts,
            redraw_after_update: false,
            errors_seen: 0,
            placed: None,
            banner_printed: false,
            palette: None,
            preferences: None,
            shader: None,
            graph: None,
            inspecting_asset: None,
            import_field: None,
            clip_event_fields: None,
        }
    }

    /// One frame: see `Runtime`'s header for what each stage has to come
    /// after.
    fn frame(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.tick(window, cx);
        schedule(window, cx);
    }

    fn tick(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.last_tick = Instant::now();
        if !self.pointer_down {
            self.layouts.hold_limits(window, cx);
        }
        let placed = self.layouts.viewport(cx);
        if placed != self.placed {
            self.view.place(placed, window);
            self.placed = placed;
        }
        if let Some(bounds) = placed {
            let extent = extent(bounds, window.scale_factor());
            if extent != self.renderer.extent() && extent[0] > 0 && extent[1] > 0 {
                self.renderer.resize(extent);
            } else if !self.banner_printed && extent == self.renderer.extent() {
                self.runtime
                    .print_run_banner(&self.renderer, self.view.validating());
                self.banner_printed = true;
            }
        }
        self.layouts.save_when_settled(cx);
        let Self {
            renderer,
            session,
            runtime,
            camera,
            pointer_down,
            scene,
            pointer,
            overlay,
            feedback,
            ..
        } = self;

        let extent = renderer.extent();
        let (dx, dy) = self.motion.take();
        camera.mouse_motion(dx, dy);
        let focused = window.is_window_active();
        let frame = runtime.begin_frame(renderer, |world| {
            {
                let mut input = world.resource_mut::<InputState>();
                input.add_mouse_motion((dx, dy));
                if input.focused() != focused {
                    input.set_focused(focused);
                }
            }
            session.feed_game_input(world, extent);
        });
        if frame.scene_landed {
            camera.sync_from(&runtime.world.resource::<Camera>());
        }
        let game_cursor = hold_cursor_for(
            &runtime.world,
            &self.view,
            camera.looking(),
            &mut self.cursor_held,
        );
        camera.set_game_cursor(game_cursor);

        let reload_requested = session.take_script_reload_request();
        if let Some(reload) = runtime.simulate(&frame, extent, false, reload_requested) {
            if reload.swapped && self.console.clear_on_reload {
                self.console
                    .clear(&mut runtime.world.resource_mut::<orrin_core::scene::LogBuffer>());
            }
            session.script_reloaded(reload.swapped, reload.message);
        }
        let commanded = session.serve_remote(&mut runtime.world, &runtime.registry);

        let play_before = runtime.world.resource::<Play>().state();
        // A click in the scene, an undo or a drag changes what the tree and
        // the inspector show, and GPUI repaints only when told.
        let selection_before = session.state.selection.entities().to_vec();
        let history_before = session.state.history.version();
        let asking_before = session.state.pending_close() || session.state.pending_open().is_some();
        // Before the session applies the edits the panels raised.
        // The scene's tools work in the viewport's own points, the space its
        // frame is drawn in.
        let area = self.placed.unwrap_or_default();
        let to_flat = |at: Point<Pixels>| {
            glam::Vec2::new(
                f32::from(at.x - area.origin.x),
                f32::from(at.y - area.origin.y),
            )
        };
        let seen = viewport::frame(
            &runtime.world,
            &mut session.state,
            &viewport::Pointer {
                screen: flat::Rect {
                    min: glam::Vec2::ZERO,
                    max: glam::Vec2::new(f32::from(area.size.width), f32::from(area.size.height)),
                },
                pixels_per_point: window.scale_factor(),
                pos: pointer.map(to_flat),
                over_scene: scene.over && !scene.over_tools && self.placed.is_some(),
                down: scene.down,
                pressed: std::mem::take(&mut scene.pressed),
                click: scene.click.take().map(to_flat),
                alt: scene.alt,
                command: scene.command,
            },
        );
        let feedback_changed = seen.readout != feedback.readout || seen.marquee != feedback.marquee;
        *feedback = seen;
        // A drag in a panel or the viewport is one gesture until the button
        // comes up: see `scene::edit`.
        session.state.hold(*pointer_down);
        session.update(&mut runtime.world, &runtime.registry, *pointer_down);
        {
            let EditorSession {
                state, settings, ..
            } = session;
            settings.settle_model(&runtime.world, state, *pointer_down);
        }
        session.sync(*pointer_down);
        camera.configure(session.fly_camera());
        if session.take_camera_moved() {
            camera.sync_from(&runtime.world.resource::<Camera>());
        }

        camera.set_view_height(extent[1]);
        if camera.wants_pivot() {
            camera.set_selection_centre(session.selection_centre(&runtime.world));
        }
        let looked = {
            let view = runtime.world.resource::<Camera>();
            view.target - view.position
        };
        camera.update(&mut runtime.world.resource_mut::<Camera>(), frame.delta);
        let turned = {
            let view = runtime.world.resource::<Camera>();
            (view.target - view.position).normalize_or_zero() != looked.normalize_or_zero()
        };

        runtime.settle();
        session.outline_colliders(&runtime.world);
        session.outline_skeletons(&runtime.world);
        runtime.prepare(renderer);

        if let Some(view) = session.take_screenshot_request() {
            renderer.request_screenshot(view);
        }
        std::mem::swap(&mut overlay.gizmo, &mut session.state.gizmo_strokes);
        session.state.gizmo_strokes.clear();
        std::mem::swap(&mut overlay.outline, &mut session.state.outline);
        session.state.outline.clear();
        overlay.wireframe = session.state.wireframe;
        overlay.material_previews = std::mem::take(&mut session.state.material_previews);
        // The panels draw only when notified; a sphere is wanted every frame.
        if let Some(doc) = &mut self.shader {
            doc.resolve(&runtime.world);
        }
        for sphere in self
            .shader
            .as_ref()
            .map(|doc| &doc.sphere)
            .into_iter()
            .chain([&self.inspector_sphere, &self.browser_sphere])
        {
            overlay.material_previews[sphere.viewer() as usize] = sphere.subject();
        }
        overlay.pixels_per_point = window.scale_factor();
        // With no viewport on screen there is no drawable to wait for.
        if self.placed.is_some() {
            runtime.render(renderer, Some(overlay));
        }
        let reading = Instant::now();
        let pictured = self
            .shader
            .as_mut()
            .is_some_and(|doc| doc.sphere.refresh(renderer))
            | self.inspector_sphere.refresh(renderer)
            | self.browser_sphere.refresh(renderer);
        if let Some(taken) = renderer.take_screenshot() {
            session.screenshot_taken(taken, reading.elapsed());
        }
        runtime.end_frame(renderer);

        if session.take_restart_request() || session.take_quit_request() {
            cx.quit();
        }

        // The title bar shows the transport, so a change to it from anywhere
        // — a button, a remote, a script — redraws it.
        let play_now = runtime.world.resource::<Play>().state();
        let play_changed = play_now != play_before;
        if play_before == PlayState::Editing
            && play_now != PlayState::Editing
            && self.console.clear_on_play
        {
            self.console
                .clear(&mut runtime.world.resource_mut::<orrin_core::scene::LogBuffer>());
        }
        let selection_moved = session.state.selection.entities() != selection_before.as_slice();
        if selection_moved {
            self.inspecting_asset = None;
        }
        let edited = selection_moved
            || session.state.history.version() != history_before
            || (session.state.pending_close() || session.state.pending_open().is_some())
                != asking_before;
        let readout_due = self
            .stats
            .shown
            .is_none_or(|shown| shown.elapsed() >= Duration::from_millis(500));
        if readout_due {
            self.stats.shown = Some(Instant::now());
            self.stats.text = readout(&self.runtime.world.resource::<FrameStats>()).into();
        }
        let errors = self
            .runtime
            .world
            .resource::<orrin_core::scene::LogBuffer>()
            .logged(orrin_core::scene::LogLevel::Error);
        if errors > self.errors_seen
            && self.console.pause_on_error
            && self.play_state() == PlayState::Playing
        {
            self.session.state.request_pause();
        }
        self.errors_seen = errors;
        self.console.stamp(
            &self
                .runtime
                .world
                .resource::<orrin_core::scene::LogBuffer>(),
        );
        let logged = self
            .runtime
            .world
            .resource::<orrin_core::scene::LogBuffer>()
            .next_number()
            != self.console.seen;
        if turned {
            self.layouts.notify_viewport(cx);
        }
        // When the graph being watched changes state, and not otherwise.
        if crate::panels::graph::live_moved(self) {
            self.layouts.notify_panel(Kind::Graph, cx);
        }
        // Every frame, as Unity's Profiler window draws, unless paused.
        if !self.profiler.paused() {
            self.layouts.notify_panel(Kind::Profiler, cx);
        }
        let requested = std::mem::take(&mut self.redraw_after_update) || pictured;
        if readout_due
            || play_changed
            || commanded
            || logged
            || feedback_changed
            || edited
            || requested
        {
            cx.notify();
        }
    }

    /// A click on an entity, here or in the scene: Cmd adds or removes it,
    /// Shift selects the rows between it and the primary, and otherwise it
    /// is the selection.
    pub(crate) fn click_entity(
        &mut self,
        entity: orrin_ecs::Entity,
        modifiers: gpui_kit::Modifiers,
        cx: &mut Context<Self>,
    ) {
        self.inspecting_asset = None;
        let selection = &mut self.session.state.selection;
        if crate::keys::command(&modifiers) {
            selection.toggle(entity);
        } else if modifiers.shift {
            selection.extend_to(entity, self.hierarchy.order());
        } else {
            selection.set(entity);
        }
        cx.notify();
    }

    /// Where a scene file dialog starts: the open scene's folder, else the
    /// project's, else the working directory.
    fn scene_folder(&self) -> std::path::PathBuf {
        let state = &self.session.state;
        std::path::Path::new(&state.scene_path)
            .parent()
            .filter(|dir| dir.is_dir())
            .map(std::path::Path::to_path_buf)
            .or_else(|| state.project_root.clone())
            .unwrap_or_else(|| std::path::PathBuf::from("."))
    }

    /// File ▸ Open scene: the system's open panel, then the checked request,
    /// which asks about unsaved work first.
    fn open_scene(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let picked = cx.prompt_for_paths(gpui_kit::PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Open".into()),
        });
        cx.spawn_in(window, async move |this, cx| {
            let Ok(Ok(Some(paths))) = picked.await else {
                return;
            };
            let Some(file) = paths.into_iter().next() else {
                return;
            };
            let _ = this.update(cx, |this, cx| {
                this.session
                    .state
                    .request_open_scene_checked(file.to_string_lossy());
                cx.notify();
            });
        })
        .detach();
    }

    /// File ▸ New scene: the system's save panel names it, in the open scene's
    /// folder, and the session writes it beside the project's others and opens
    /// it, asking about unsaved work first.
    fn new_scene(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.session.state.playing() {
            tracing::warn!("new scene: the game is playing; Stop it first");
            return;
        }
        let picked = cx.prompt_for_new_path(&self.scene_folder(), Some("Untitled.orrin"));
        cx.spawn_in(window, async move |this, cx| {
            let Ok(Ok(Some(file))) = picked.await else {
                return;
            };
            let Some(name) = file
                .file_stem()
                .map(|stem| stem.to_string_lossy().into_owned())
            else {
                return;
            };
            let _ = this.update(cx, |this, cx| {
                this.session.state.request_new_scene(name);
                cx.notify();
            });
        })
        .detach();
    }

    /// File ▸ Save scene as: the system's save panel, then the scene's path
    /// set to the one picked and a save requested.
    fn save_scene_as(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.session.state.playing() {
            tracing::warn!("save as: the game is playing; Stop it first");
            return;
        }
        let name = std::path::Path::new(&self.session.state.scene_path)
            .file_name()
            .map(|name| name.to_string_lossy().into_owned());
        let picked = cx.prompt_for_new_path(&self.scene_folder(), name.as_deref());
        cx.spawn_in(window, async move |this, cx| {
            let Ok(Ok(Some(mut file))) = picked.await else {
                return;
            };
            if file.extension().is_none() {
                file.set_extension(orrin_core::scene::loaded::EXTENSION);
            }
            let _ = this.update(cx, |this, cx| {
                let state = &mut this.session.state;
                state.scene_path =
                    orrin_core::editor::state::plain(file.to_string_lossy().into_owned());
                state.request_scene(SceneRequest::Save);
                cx.notify();
            });
        })
        .detach();
    }

    /// Give the keys back to the window, so the commands reach the workspace.
    pub(crate) fn focus_root(&self, window: &mut Window, cx: &mut Context<Self>) {
        window.focus(&self.focus, cx);
    }

    /// Open an animation graph on the canvas and show it.
    pub(crate) fn open_graph(
        &mut self,
        id: orrin_registry::AssetId,
        name: SharedString,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        crate::panels::graph::open(self, id, name);
        if self.graph.is_some() {
            self.layouts.show(Kind::Graph, window, cx);
        }
    }

    /// Open a shader for editing and show it.
    pub(crate) fn open_shader(
        &mut self,
        id: orrin_registry::AssetId,
        name: SharedString,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        shader::open(self, id, name, window, cx);
        if self.shader.is_some() {
            self.layouts.show(Kind::Shader, window, cx);
        }
    }

    /// Put the camera on `side` of what it orbits, at the distance it is now,
    /// looking back across it: the axis gizmo's click.
    pub(crate) fn look_from(&mut self, side: glam::Vec3) {
        {
            let mut view = self.runtime.world.resource_mut::<Camera>();
            let distance = (view.position - view.target).length().max(0.01);
            view.position = view.target + side * distance;
            // Looking straight down an up vector has no up; the top view puts
            // -Z at the top of the screen, as every editor's does.
            view.up = if side.y.abs() > 0.5 {
                glam::Vec3::Z * -side.y.signum()
            } else {
                glam::Vec3::Y
            };
        }
        self.camera
            .sync_from(&self.runtime.world.resource::<Camera>());
    }

    /// A tile from the asset browser let go over the scene, as Unity takes one:
    /// a prefab is placed on the surface under the pointer, or on the ground
    /// where there is none; a material is given to what the pointer is over;
    /// a scene is opened, asking about unsaved work first.
    fn drop_asset(&mut self, dragged: &assets::AssetDrag, _: &mut Window, cx: &mut Context<Self>) {
        use orrin_core::asset_db::AssetKind;
        use orrin_core::editor::pick;
        let (Some(area), Some(pointer)) = (self.placed, self.pointer) else {
            return;
        };
        let screen = flat::Rect {
            min: glam::Vec2::ZERO,
            max: glam::Vec2::new(f32::from(area.size.width), f32::from(area.size.height)),
        };
        let at = glam::Vec2::new(
            f32::from(pointer.x - area.origin.x),
            f32::from(pointer.y - area.origin.y),
        );
        let camera = *self.runtime.world.resource::<Camera>();
        match dragged.kind {
            // A model drops as an entity drawing it, through the request a
            // prefab drops through, so it stands where it lands either way.
            AssetKind::Prefab | AssetKind::Mesh => {
                let point = pick::surface_at(&self.runtime.world, &camera, screen, at)
                    .or_else(|| {
                        let ndc = at / screen.size() * 2.0 - glam::Vec2::ONE;
                        let (origin, direction) = pick::ray(&camera, screen.aspect_ratio(), ndc);
                        // The ground plane, when the ray comes down to it.
                        (direction.y < -1e-4)
                            .then(|| origin + direction * (-origin.y / direction.y))
                    })
                    .unwrap_or(camera.target);
                self.session.state.request_instantiate_at(dragged.id, point);
            }
            AssetKind::Material => {
                if let Some(entity) = pick::pick_at(&self.runtime.world, &camera, screen, at)
                    && self
                        .runtime
                        .world
                        .has::<orrin_core::scene::MaterialHandle>(entity)
                {
                    self.session.state.edit(
                        entity,
                        orrin_core::scene::registry::MATERIAL,
                        orrin_registry::Value::Asset(dragged.id),
                    );
                }
            }
            AssetKind::Scene => {
                let file = self
                    .runtime
                    .world
                    .get_resource::<orrin_core::asset_db::AssetDatabase>()
                    .map(|db| db.dir().join(dragged.path()));
                if let Some(file) = file {
                    self.session
                        .state
                        .request_open_scene_checked(file.to_string_lossy());
                }
            }
            _ => {}
        }
        cx.notify();
    }

    /// The tools floating on the scene have the pointer, so the scene does not.
    pub(crate) fn set_over_tools(&mut self, over: bool) {
        self.scene.over_tools = over;
    }

    /// The marquee and a gizmo drag's readout, drawn over everything in
    /// window coordinates, which is the space the scene's tools report in.
    fn feedback_layer(&self) -> Option<gpui_kit::AnyElement> {
        let origin = self.placed?.origin;
        let marquee = self.feedback.marquee.map(|rect| {
            div()
                .absolute()
                .left(origin.x + px(rect.min.x))
                .top(origin.y + px(rect.min.y))
                .w(px(rect.width()))
                .h(px(rect.height()))
                .bg(theme::selection())
                .border_1()
                .border_color(theme::accent())
        });
        let readout = self
            .feedback
            .readout
            .clone()
            .zip(self.pointer)
            .map(|(text, at)| {
                div()
                    .absolute()
                    .left(at.x + px(14.))
                    .top(at.y + px(14.))
                    .px_1p5()
                    .py_0p5()
                    .rounded(px(4.))
                    .bg(theme::chrome())
                    .border_1()
                    .border_color(theme::hairline())
                    .font_family(theme::MONO)
                    .text_size(px(11.))
                    .text_color(theme::text())
                    .child(SharedString::from(text))
            });
        if marquee.is_none() && readout.is_none() {
            return None;
        }
        Some(
            div()
                .absolute()
                .inset_0()
                .children(marquee)
                .children(readout)
                .into_any_element(),
        )
    }

    /// The scripts' build, as a dot and a word. A green build waiting to be
    /// loaded (auto-reload off) is a click that loads it.
    fn scripts_status(&self, cx: &mut Context<Self>) -> Option<gpui_kit::AnyElement> {
        use orrin_core::build_watcher::{BuildState, BuildStatus};
        let status = self.runtime.world.get_resource::<BuildStatus>()?;
        let (colour, label) = match &status.state {
            BuildState::Building => (theme::warning(), "Syncing scripts"),
            BuildState::Failed => (theme::danger(), "Script sync failed"),
            BuildState::Succeeded if status.pending_reload => (theme::accent(), "Reload scripts"),
            BuildState::Succeeded | BuildState::Idle => (theme::success(), "Script sync"),
            BuildState::Unavailable(_) | BuildState::Off(_) => (theme::faint(), "Script sync off"),
        };
        let pending = status.pending_reload;
        Some(
            h_flex()
                .id("scripts-status")
                .gap_1p5()
                .items_center()
                .font_family(".SystemUIFont")
                .text_size(theme::TEXT_SIZE)
                .text_color(theme::muted())
                .child(div().size(px(6.)).rounded_full().bg(colour))
                .child(label)
                .when(pending, |this| {
                    this.cursor_pointer()
                        .hover(|this| this.text_color(theme::text()))
                        .on_click(cx.listener(|this, _, _, _| {
                            this.session.state.request_script_reload();
                        }))
                })
                .into_any_element(),
        )
    }

    /// The docks' least sizes during a resize (`layout::Limits`): a move that
    /// would take a held dock under its least is stopped here, in the capture
    /// phase, before the dock's own handler sees it. Window-wide, since the
    /// pointer leaves the handle as soon as it moves.
    fn dock_limits(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let weak = cx.entity().downgrade();
        gpui_kit::canvas(
            |_, _, _| {},
            move |_, _, window, _| {
                window.on_mouse_event(move |event: &MouseMoveEvent, phase, window, cx| {
                    if phase != gpui_kit::DispatchPhase::Capture {
                        return;
                    }
                    let stopped = weak
                        .update(cx, |this, cx| {
                            this.layouts.limit(&this.limits, event.position, window, cx)
                        })
                        .unwrap_or(false);
                    if stopped {
                        cx.stop_propagation();
                    }
                });
            },
        )
        .absolute()
        .size_0()
    }

    /// The remote agents reach the editor through, as a dot and a word:
    /// grey while it is off, blue while it listens for an agent, green while
    /// one is connected. A click opens where it is set up.
    fn mcp_status(&self, cx: &mut Context<Self>) -> gpui_kit::AnyElement {
        let status = self.session.remote_status();
        let (colour, tip) = match status {
            None => (
                theme::faint(),
                "Off — Preferences ▸ Agents turns it on".to_owned(),
            ),
            Some(status) if status.peers == 0 => (
                theme::accent(),
                format!("Listening on port {}; no agent connected", status.port),
            ),
            Some(status) => (
                theme::success(),
                format!(
                    "{} agent{} connected on port {}",
                    status.peers,
                    if status.peers == 1 { "" } else { "s" },
                    status.port
                ),
            ),
        };
        h_flex()
            .id("mcp-status")
            .gap_1p5()
            .items_center()
            .font_family(".SystemUIFont")
            .text_size(theme::TEXT_SIZE)
            .text_color(theme::muted())
            .cursor_pointer()
            .hover(|this| this.text_color(theme::text()))
            .tooltip(move |window, cx| {
                gpui_kit::component::tooltip::Tooltip::new(tip.clone()).build(window, cx)
            })
            .child(div().size(px(6.)).rounded_full().bg(colour))
            .child("MCP")
            .on_click(cx.listener(|this, _, _, cx| crate::panels::settings::open_agents(this, cx)))
            .into_any_element()
    }

    fn play_state(&self) -> PlayState {
        self.runtime.world.resource::<Play>().state()
    }

    fn input(&self) -> std::cell::RefMut<'_, InputState> {
        self.runtime.world.resource_mut::<InputState>()
    }

    fn mouse_down(&mut self, event: &MouseDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        window.focus(&self.viewport_focus, cx);
        if event.button == MouseButton::Left {
            self.scene.down = true;
            self.scene.pressed = true;
            self.scene.press_at = Some(event.position);
        }
        let Some(button) = button_index(event.button) else {
            return;
        };
        self.input().press_mouse_button(button);
        self.camera.mouse_button(button, true, false);
    }

    /// A release over the scene: a press that did not travel is a click.
    fn mouse_up(&mut self, event: &MouseUpEvent, window: &mut Window, cx: &mut Context<Self>) {
        if event.button == MouseButton::Left
            && let Some(from) = self.scene.press_at
        {
            let travel = event.position - from;
            let travel = f32::from(travel.x).hypot(f32::from(travel.y));
            if travel <= CLICK_SLOP {
                self.scene.click = Some(event.position);
            }
        }
        self.mouse_up_out(event, window, cx);
    }

    /// A release anywhere, which ends a press without being a click.
    fn mouse_up_out(&mut self, event: &MouseUpEvent, _: &mut Window, _: &mut Context<Self>) {
        if event.button == MouseButton::Left {
            self.scene.down = false;
            self.scene.press_at = None;
        }
        let Some(button) = button_index(event.button) else {
            return;
        };
        self.input().release_mouse_button(button);
        self.camera.mouse_button(button, false, false);
    }

    fn mouse_move(&mut self, event: &MouseMoveEvent, window: &mut Window, _: &mut Context<Self>) {
        let scale = window.scale_factor();
        let origin = self.placed.unwrap_or_default().origin;
        let at = (
            f32::from(event.position.x - origin.x) * scale,
            f32::from(event.position.y - origin.y) * scale,
        );
        self.pointer = Some(event.position);
        self.input().move_cursor(at);
        self.camera.cursor_moved(at.0, at.1);
    }

    fn scroll(&mut self, event: &ScrollEvent, _: &mut Window, _: &mut Context<Self>) {
        // Notches, as a wheel reports them; a trackpad's pixels at the rate
        // the winit host reads them.
        let (x, y) = match event.delta {
            ScrollDelta::Lines(lines) => (lines.x, lines.y),
            ScrollDelta::Pixels(pixels) => (f32::from(pixels.x) / 50., f32::from(pixels.y) / 50.),
        };
        self.input().scroll_wheel((x, y));
        self.camera.wheel(y, false);
    }

    fn key_down(&mut self, event: &KeyDownEvent, _: &mut Window, cx: &mut Context<Self>) {
        if let Some(code) = keys::engine_code(&event.keystroke.key) {
            self.input().press(code);
            self.camera.key(code, true, false);
        }
        let bare = !event.keystroke.modifiers.modified();
        let live = self.play_state() != PlayState::Editing;
        if bare && !live && !self.camera.looking() {
            let mode = match event.keystroke.key.as_str() {
                "q" => Some(GizmoMode::Select),
                "w" => Some(GizmoMode::Move),
                "e" => Some(GizmoMode::Rotate),
                "r" => Some(GizmoMode::Scale),
                _ => None,
            };
            if let Some(mode) = mode {
                self.session.state.gizmo_mode = mode;
                cx.notify();
            }
        }
    }

    /// Type a new name into layout `ix`'s tab; Enter or a click elsewhere
    /// keeps it, and an empty one keeps the old name.
    fn name_layout(&mut self, ix: usize, window: &mut Window, cx: &mut Context<Self>) {
        let Some(entry) = self.layouts.entries.get(ix).filter(|entry| entry.custom) else {
            return;
        };
        let name = entry.name.clone();
        let field = gpui_kit::AppContext::new(cx, |cx| {
            gpui_kit::component::input::InputState::new(window, cx).default_value(name)
        });
        field.update(cx, |field, cx| {
            field.focus(window, cx);
            field.select_all(window, cx);
        });
        let events = cx.subscribe_in(
            &field,
            window,
            |this, field, event: &gpui_kit::component::input::InputEvent, _, cx| {
                use gpui_kit::component::input::InputEvent;
                if !matches!(event, InputEvent::PressEnter { .. } | InputEvent::Blur) {
                    return;
                }
                if let Some((ix, ..)) = this.naming_layout.take() {
                    let name = field.read(cx).value();
                    this.layouts.rename(ix, &name);
                }
                cx.notify();
            },
        );
        self.naming_layout = Some((ix, field, events));
    }

    /// A tool from its key. A running game owns the number row, so there the
    /// key reaches it instead.
    fn pick_tool(&mut self, mode: GizmoMode, cx: &mut Context<Self>) {
        if self.play_state() == PlayState::Editing {
            self.session.state.gizmo_mode = mode;
            cx.notify();
        } else {
            cx.propagate();
        }
    }

    fn key_up(&mut self, event: &KeyUpEvent, _: &mut Window, _: &mut Context<Self>) {
        if let Some(code) = keys::engine_code(&event.keystroke.key) {
            self.input().release(code);
            self.camera.key(code, false, false);
        }
    }

    fn modifiers(&mut self, event: &ModifiersChangedEvent, _: &mut Window, _: &mut Context<Self>) {
        let held = event.modifiers;
        self.scene.alt = held.alt;
        self.scene.command = crate::keys::command(&held);
        self.camera.set_modifiers(Modifiers {
            control: held.control,
            alt: held.alt,
            command: held.platform,
        });
        if held.shift != self.shift {
            self.shift = held.shift;
            let shift = keys::left_shift();
            if held.shift {
                self.input().press(shift);
            } else {
                self.input().release(shift);
            }
            self.camera.key(shift, held.shift, false);
        }
    }

    fn title_bar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let state = self.play_state();
        let live = state != PlayState::Editing;
        let title: SharedString = self
            .runtime
            .project()
            .map_or_else(|| "Orrin".to_owned(), |project| project.name().to_owned())
            .into();

        let transport = h_flex()
            .gap_1()
            .child(
                Button::new("play")
                    .icon(if live {
                        IconName::Square
                    } else {
                        IconName::Play
                    })
                    .ghost()
                    .small()
                    .selected(live)
                    .tooltip(if live { "Stop" } else { "Play" })
                    .on_click(cx.listener(|this, _, _, _| this.session.state.request_play())),
            )
            .child(
                Button::new("pause")
                    .icon(IconName::Pause)
                    .ghost()
                    .small()
                    .selected(state == PlayState::Paused)
                    .disabled(!live)
                    .tooltip("Pause")
                    .on_click(cx.listener(|this, _, _, _| this.session.state.request_pause())),
            )
            .child(
                Button::new("step")
                    .icon(IconName::StepForward)
                    .ghost()
                    .small()
                    .disabled(state != PlayState::Paused)
                    .tooltip("Step one frame")
                    .on_click(cx.listener(|this, _, _, _| this.session.state.request_step())),
            );

        // Godot's and Blender's workspace tabs: each is a whole arrangement
        // of the panels, kept as the user last left it.
        // The + is Blender's duplicate workspace: the arrangement on screen,
        // under a name typed straight into its tab.
        let current = self.layouts.current;
        let naming = self
            .naming_layout
            .as_ref()
            .map(|(ix, field, _)| (*ix, field.clone()));
        let tabs: Vec<gpui_kit::AnyElement> = self
            .layouts
            .entries
            .iter()
            .enumerate()
            .map(|(ix, entry)| {
                if let Some((_, field)) = naming.as_ref().filter(|(at, _)| *at == ix) {
                    return div()
                        .w(px(120.))
                        .child(gpui_kit::component::input::Input::new(field).small())
                        .into_any_element();
                }
                let custom = entry.custom;
                let tab = Button::new(("layout", ix))
                    .label(SharedString::from(entry.name.clone()))
                    .ghost()
                    .small()
                    .selected(ix == current)
                    .when(custom, |this| {
                        this.tooltip("Double-click to rename, right-click for more")
                    })
                    .on_click(cx.listener(
                        move |this, event: &gpui_kit::ClickEvent, window, cx| {
                            if custom && event.click_count() >= 2 {
                                this.name_layout(ix, window, cx);
                            } else {
                                this.layouts.switch(ix, window, cx);
                            }
                            cx.notify();
                        },
                    ));
                if !custom {
                    return tab.into_any_element();
                }
                let weak = cx.entity().downgrade();
                div()
                    .id(("layout-tab", ix))
                    .child(tab)
                    .context_menu(move |menu, _, _| {
                        let (rename, delete) = (weak.clone(), weak.clone());
                        menu.item(
                            PopupMenuItem::new("Rename")
                                .icon(IconName::Pencil)
                                .on_click(move |_, window, cx| {
                                    let _ = rename.update(cx, |this, cx| {
                                        this.name_layout(ix, window, cx);
                                        cx.notify();
                                    });
                                }),
                        )
                        .item(
                            PopupMenuItem::new("Delete layout")
                                .icon(IconName::Trash)
                                .on_click(move |_, window, cx| {
                                    let _ = delete.update(cx, |this, cx| {
                                        this.naming_layout = None;
                                        this.layouts.remove(ix, window, cx);
                                        cx.notify();
                                    });
                                }),
                        )
                    })
                    .into_any_element()
            })
            .collect();
        let switcher = h_flex().gap_0p5().items_center().children(tabs).child(
            Button::new("layout-add")
                .icon(IconName::Plus)
                .ghost()
                .xsmall()
                .tooltip("New layout from this one")
                .on_click(cx.listener(|this, _, window, cx| {
                    let ix = this.layouts.add(cx);
                    this.name_layout(ix, window, cx);
                    cx.notify();
                })),
        );

        h_flex()
            .id("title-bar")
            .window_control_area(WindowControlArea::Drag)
            .h(theme::TITLE_BAR)
            .flex_none()
            .pl(TRAFFIC_LIGHTS)
            .pr_2()
            .items_center()
            .bg(theme::chrome())
            .border_b_1()
            .border_color(theme::hairline())
            // Unity's bar: what is open and how it is laid out on the left,
            // the transport in the middle, the session's state on the right.
            .child(
                h_flex()
                    .flex_1()
                    .min_w_0()
                    .gap_4()
                    .items_center()
                    .children(
                        self.menu_bar
                            .clone()
                            .map(|bar| div().flex_none().h_full().child(bar)),
                    )
                    .child(
                        div()
                            .truncate()
                            .text_color(theme::text())
                            .font_weight(FontWeight::MEDIUM)
                            .child(title),
                    )
                    .child(switcher),
            )
            .child(transport)
            .child(
                h_flex()
                    .flex_1()
                    .justify_end()
                    .gap_4()
                    .items_center()
                    .children(self.scripts_status(cx))
                    .child(self.mcp_status(cx))
                    .child(
                        div()
                            .font_family(theme::MONO)
                            .text_size(px(11.))
                            .text_color(theme::faint())
                            .child(self.stats.text.clone()),
                    ),
            )
    }

    fn viewport(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let slot = self.layouts.viewport_slot();
        let measure = gpui_kit::canvas(
            move |bounds, _, _| slot.bounds.set(Some(bounds)),
            |_, _, _, _| {},
        )
        .absolute()
        .size_full();
        // Paints nothing: the engine's frame shows through.
        div()
            .id("viewport")
            .key_context(commands::scene())
            .track_focus(&self.viewport_focus)
            .relative()
            .size_full()
            .on_mouse_down(MouseButton::Left, cx.listener(Self::mouse_down))
            .on_mouse_down(MouseButton::Right, cx.listener(Self::mouse_down))
            .on_mouse_down(MouseButton::Middle, cx.listener(Self::mouse_down))
            .on_mouse_up(MouseButton::Left, cx.listener(Self::mouse_up))
            .on_mouse_up(MouseButton::Right, cx.listener(Self::mouse_up))
            .on_mouse_up(MouseButton::Middle, cx.listener(Self::mouse_up))
            .on_mouse_up_out(MouseButton::Left, cx.listener(Self::mouse_up_out))
            .on_mouse_up_out(MouseButton::Right, cx.listener(Self::mouse_up_out))
            .on_mouse_up_out(MouseButton::Middle, cx.listener(Self::mouse_up_out))
            .on_hover(cx.listener(|this, hovered: &bool, _, _| this.scene.over = *hovered))
            .on_mouse_move(cx.listener(Self::mouse_move))
            .on_scroll(cx.listener(Self::scroll))
            .on_key_down(cx.listener(Self::key_down))
            .on_key_up(cx.listener(Self::key_up))
            .on_modifiers_changed(cx.listener(Self::modifiers))
            .drag_over::<assets::AssetDrag>(|this, _, _, _| {
                this.border_2().border_color(theme::accent())
            })
            .on_drop(cx.listener(Self::drop_asset))
            .child(measure)
            .when(self.play_state() == PlayState::Editing, |this| {
                this.child(tools::render(self, cx))
                    .child(tools::content_button(cx))
                    .child(tools::view_menus(self, cx))
                    .child(tools::axes(self, cx))
            })
            // Unreal's play-in-editor outline: what is edited now is the
            // game's fork, and Stop throws it away.
            .when(self.play_state() != PlayState::Editing, |this| {
                this.child(div().absolute().inset_0().border_2().border_color(
                    if self.play_state() == PlayState::Paused {
                        theme::warning()
                    } else {
                        theme::accent()
                    },
                ))
            })
    }
}

impl Workspace {
    /// One dock panel's body; `layout::PanelView` is the shell around it.
    pub(crate) fn render_panel(
        &mut self,
        kind: Kind,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> gpui_kit::AnyElement {
        let body = match kind {
            Kind::Viewport => return self.viewport(cx).into_any_element(),
            Kind::Scene => {
                let query = self.hierarchy.filter.read(cx).value();
                self.hierarchy.refresh(&mut self.runtime.world, &query);
                hierarchy::render(self, cx).into_any_element()
            }
            Kind::Inspector => match self.inspecting_asset {
                Some(id) => import::render(self, id, window, cx),
                None => inspector::render(self, window, cx),
            },
            Kind::Render => inspector::render_settings(self, window, cx),
            Kind::Scenes => crate::panels::scenes::render(self, cx),
            Kind::Scripts => crate::panels::scripts::render(self, cx),
            Kind::Console => console::render(self, window, cx),
            Kind::Assets => assets::render(self, window, cx),
            Kind::Profiler => profiler::render(self, window, cx),
            Kind::Shader if self.shader.is_some() => shader::render(self, cx),
            Kind::Graph => crate::panels::graph::render(self, window, cx),
            Kind::Shader => v_flex()
                .size_full()
                .items_center()
                .justify_center()
                .text_color(theme::faint())
                .child("Double-click a shader in Assets to edit it")
                .into_any_element(),
        };
        v_flex()
            .size_full()
            .bg(theme::surface())
            .child(body)
            .into_any_element()
    }
}

impl Render for Workspace {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let feedback = self.feedback_layer();
        v_flex()
            .id("workspace")
            .relative()
            .key_context(commands::context())
            .track_focus(&self.focus)
            .size_full()
            .on_action(cx.listener(|this, _: &commands::Quit, _, cx| {
                if this.session.close_requested() {
                    cx.quit();
                } else {
                    cx.notify();
                }
            }))
            .on_action(cx.listener(|this, _: &commands::OpenPalette, window, cx| {
                this.palette = Some(Palette::open(window, cx));
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &commands::OpenSettings, _, cx| {
                settings::open(this, cx);
            }))
            .on_action(cx.listener(|this, _: &commands::OpenScene, window, cx| {
                this.open_scene(window, cx);
            }))
            .on_action(cx.listener(|this, _: &commands::SaveSceneAs, window, cx| {
                this.save_scene_as(window, cx);
            }))
            .on_action(cx.listener(|this, _: &commands::Rename, window, cx| {
                hierarchy::begin_rename(this, window, cx);
            }))
            .on_action(cx.listener(|this, _: &commands::Save, _, _| {
                this.session.state.request_scene(SceneRequest::Save);
            }))
            .on_action(cx.listener(|this, _: &commands::Undo, _, _| {
                this.session.state.request_undo();
            }))
            .on_action(cx.listener(|this, _: &commands::Redo, _, _| {
                this.session.state.request_redo();
            }))
            .on_action(cx.listener(|this, _: &commands::Delete, _, _| {
                this.session.state.request_despawn_selection();
            }))
            .on_action(cx.listener(|this, _: &commands::Duplicate, _, _| {
                this.session.state.request_duplicate();
            }))
            .on_action(cx.listener(|this, _: &commands::Copy, _, _| {
                this.session.state.request_copy();
            }))
            .on_action(cx.listener(|this, _: &commands::Paste, _, _| {
                this.session.state.request_paste();
            }))
            .on_action(cx.listener(|this, _: &commands::Frame, _, _| {
                this.session.state.request_frame();
            }))
            .on_action(cx.listener(|this, _: &commands::SelectTool, _, cx| {
                this.pick_tool(GizmoMode::Select, cx)
            }))
            .on_action(cx.listener(|this, _: &commands::MoveTool, _, cx| {
                this.pick_tool(GizmoMode::Move, cx)
            }))
            .on_action(cx.listener(|this, _: &commands::RotateTool, _, cx| {
                this.pick_tool(GizmoMode::Rotate, cx)
            }))
            .on_action(cx.listener(|this, _: &commands::ScaleTool, _, cx| {
                this.pick_tool(GizmoMode::Scale, cx)
            }))
            .on_action(cx.listener(|this, _: &commands::SelectAll, _, cx| {
                let order = this.hierarchy.order();
                if let (Some(&first), Some(&last)) = (order.first(), order.last()) {
                    let selection = &mut this.session.state.selection;
                    selection.set(first);
                    selection.extend_to(last, order);
                }
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &commands::SelectNone, _, cx| {
                this.session.state.selection.clear();
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &commands::Play, _, _| {
                this.session.state.request_play();
            }))
            .on_action(cx.listener(|this, _: &commands::Pause, _, _| {
                this.session.state.request_pause();
            }))
            .on_action(cx.listener(|this, _: &commands::Step, _, _| {
                this.session.state.request_step();
            }))
            .on_action(cx.listener(|this, _: &commands::ReloadScripts, _, _| {
                this.session.state.request_script_reload();
            }))
            .on_action(cx.listener(|this, _: &commands::CreateFolder, _, _| {
                this.session
                    .state
                    .request_spawn(orrin_core::editor::state::SpawnKind::Folder);
            }))
            .on_action(cx.listener(|this, _: &commands::CreateCube, _, _| {
                this.session
                    .state
                    .request_spawn(orrin_core::editor::state::SpawnKind::Cube);
            }))
            .on_action(cx.listener(|this, _: &commands::CreateSphere, _, _| {
                this.session
                    .state
                    .request_spawn(orrin_core::editor::state::SpawnKind::Sphere);
            }))
            .on_action(cx.listener(|this, _: &commands::CreatePlane, _, _| {
                this.session
                    .state
                    .request_spawn(orrin_core::editor::state::SpawnKind::Plane);
            }))
            .on_action(cx.listener(|this, _: &commands::CreatePointLight, _, _| {
                this.session
                    .state
                    .request_spawn(orrin_core::editor::state::SpawnKind::PointLight);
            }))
            .on_action(cx.listener(|this, _: &commands::CreateSpotLight, _, _| {
                this.session
                    .state
                    .request_spawn(orrin_core::editor::state::SpawnKind::SpotLight);
            }))
            .on_action(
                cx.listener(|this, _: &commands::CreateDirectionalLight, _, _| {
                    this.session
                        .state
                        .request_spawn(orrin_core::editor::state::SpawnKind::DirectionalLight);
                }),
            )
            .on_action(cx.listener(|this, _: &commands::CreateCamera, _, _| {
                this.session
                    .state
                    .request_spawn(orrin_core::editor::state::SpawnKind::Camera);
            }))
            .on_action(cx.listener(|this, _: &commands::ExportMac, _, _| {
                this.session
                    .state
                    .request_export(orrin_project::export::Platform::Mac);
            }))
            .on_action(cx.listener(|this, _: &commands::ExportLinux, _, _| {
                this.session
                    .state
                    .request_export(orrin_project::export::Platform::Linux);
            }))
            .on_action(cx.listener(|this, _: &commands::ExportWindows, _, _| {
                this.session
                    .state
                    .request_export(orrin_project::export::Platform::Windows);
            }))
            .on_action(cx.listener(|this, _: &commands::SavePrefab, _, _| {
                this.session.state.request_save_prefab();
            }))
            .on_action(cx.listener(|this, _: &commands::ReloadScene, _, _| {
                this.session.state.request_reload_checked();
            }))
            .on_action(cx.listener(|this, _: &commands::RecoverAutosave, _, _| {
                this.session.state.request_scene(SceneRequest::Recover);
            }))
            .on_action(cx.listener(|this, _: &commands::NewScene, window, cx| {
                this.new_scene(window, cx);
            }))
            .on_action(cx.listener(|this, _: &commands::ImportFiles, window, cx| {
                assets::import_files(this, window, cx);
            }))
            .on_action(cx.listener(|this, _: &commands::ResetLayout, window, cx| {
                this.layouts.reset(window, cx);
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &commands::ShowScene, window, cx| {
                this.layouts.show(Kind::Scene, window, cx);
                cx.notify();
            }))
            .on_action(
                cx.listener(|this, _: &commands::ShowInspector, window, cx| {
                    this.layouts.show(Kind::Inspector, window, cx);
                    cx.notify();
                }),
            )
            .on_action(cx.listener(|this, _: &commands::ShowRender, window, cx| {
                this.layouts.show(Kind::Render, window, cx);
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &commands::ShowConsole, window, cx| {
                this.layouts.show(Kind::Console, window, cx);
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &commands::ShowProfiler, window, cx| {
                this.layouts.show(Kind::Profiler, window, cx);
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &commands::ShowAssets, window, cx| {
                this.layouts.show(Kind::Assets, window, cx);
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &commands::ShowScenes, window, cx| {
                this.layouts.show(Kind::Scenes, window, cx);
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &commands::ShowScripts, window, cx| {
                this.layouts.show(Kind::Scripts, window, cx);
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &commands::ShowShader, window, cx| {
                this.layouts.show(Kind::Shader, window, cx);
                cx.notify();
            }))
            .on_action(
                cx.listener(|this, _: &commands::ShowAnimation, window, cx| {
                    this.layouts.show(Kind::Graph, window, cx);
                    cx.notify();
                }),
            )
            // Window-wide, so a drag that leaves the field it started on keeps
            // going and a release anywhere ends it.
            .capture_any_mouse_down(cx.listener(|this, event: &MouseDownEvent, _, cx| {
                this.pointer_down = true;
                this.layouts.grab(&mut this.limits, event.position, cx);
            }))
            .capture_any_mouse_up(cx.listener(|this, _: &MouseUpEvent, _, cx| {
                this.pointer_down = false;
                this.layouts.release(&mut this.limits);
                if this.inspector.drag.take().is_some() | crate::panels::graph::release(this) {
                    cx.notify();
                }
            }))
            .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, _, cx| {
                if Inspector::drag_to(this, event) | crate::panels::graph::drag_to(this, event) {
                    cx.notify();
                }
            }))
            .text_size(theme::TEXT_SIZE)
            .text_color(theme::text())
            .child(self.dock_limits(cx))
            .child(self.title_bar(cx))
            .child(div().flex_1().min_h_0().child(self.layouts.area.clone()))
            .children(feedback)
            .children(palette::render(self, window, cx))
            .children(unsaved::render(self, cx))
    }
}

fn readout(stats: &FrameStats) -> String {
    let gpu = stats
        .gpu_ms()
        .map_or_else(|| "—".to_owned(), |ms| format!("{ms:.2}"));
    let mb = stats.memory_bytes() as f64 / 1_048_576.;
    let memory = if mb >= 1024. {
        format!("{:.1} GB", mb / 1024.)
    } else {
        format!("{mb:.0} MB")
    };
    format!("{:.0} fps   gpu {gpu} ms   mem {memory}", stats.fps())
}

fn button_index(button: MouseButton) -> Option<u32> {
    match button {
        MouseButton::Left => Some(0),
        MouseButton::Right => Some(1),
        MouseButton::Middle => Some(2),
        _ => None,
    }
}

/// The viewport's size in device pixels, which the renderer's drawable is.
fn extent(bounds: Bounds<Pixels>, scale: f32) -> [u32; 2] {
    [
        (f32::from(bounds.size.width) * scale).round() as u32,
        (f32::from(bounds.size.height) * scale).round() as u32,
    ]
}

/// Hold or release the cursor for whichever of the fly camera and the game
/// wants it, as `app.rs::apply_cursor_grab` decides it for the winit host:
/// once a frame, so neither releases the other's hold. Returns whether the game
/// holds it, which the camera's orbit, pan and wheel stand aside for.
fn hold_cursor_for(
    world: &orrin_ecs::World,
    view: &EngineView,
    looking: bool,
    held: &mut bool,
) -> bool {
    use orrin_core::scene::input::{CursorLock, keys, wants_grab};
    let live = world.resource::<Play>().is_live();
    let escape = keys::key_by_name("Escape").expect("the key table names Escape");
    let (focused, escaped) = {
        let input = world.resource::<InputState>();
        (input.focused(), input.key_pressed(escape))
    };
    let lock = {
        let mut lock = world.resource_mut::<CursorLock>();
        if !live || escaped {
            lock.request(false, false);
        }
        *lock
    };
    let game = wants_grab(false, live, focused, lock);
    let grab = wants_grab(looking, live, focused, lock);
    if grab != *held {
        *held = grab;
        crate::host::hold_cursor(view, grab);
    }
    game
}

/// The cursor is never left held behind a closed window.
impl Drop for Workspace {
    fn drop(&mut self) {
        if self.cursor_held {
            crate::host::hold_cursor(&self.view, false);
        }
    }
}

/// The frame's second driver. GPUI stops a window's display link while the
/// window is covered, and the frame is more than a picture: play mode, audio,
/// a script reload and the remote all advance on it, and an agent driving the
/// editor is exactly the case where the window is behind another. So when the
/// display link has been quiet for a while, a timer ticks the frame instead,
/// at a rate that keeps the session alive without spending a visible
/// window's budget.
fn keep_ticking(window: &mut Window, cx: &mut Context<Workspace>) {
    const QUIET: Duration = Duration::from_millis(100);
    const INTERVAL: Duration = Duration::from_millis(33);
    cx.spawn_in(window, async move |this, cx| {
        loop {
            cx.background_executor().timer(INTERVAL).await;
            let ticked = this.update_in(cx, |workspace, window, cx| {
                if workspace.last_tick.elapsed() >= QUIET {
                    workspace.tick(window, cx);
                }
            });
            if ticked.is_err() {
                break;
            }
        }
    })
    .detach();
}

fn schedule(window: &mut Window, cx: &mut Context<Workspace>) {
    let this = cx.entity().downgrade();
    window.on_next_frame(move |window, cx: &mut App| {
        if let Some(this) = this.upgrade() {
            this.update(cx, |workspace, cx| workspace.frame(window, cx));
        }
    });
}
