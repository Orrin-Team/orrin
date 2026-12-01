//! The editor's one window: the engine under it, the panels over it, and the
//! frame that ties the two together.
//!
//! The engine is ticked from GPUI's display-link callback, every vsync, and
//! GPUI itself lays out and paints only when something calls `notify` — so a
//! still editor costs the frame nothing, where egui rebuilt its whole UI on a
//! cadence. The runtime's six stages run here in order, with the editor's own
//! work (the fly camera, for now) where `Runtime`'s header says it belongs.

use std::time::{Duration, Instant};

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::resizable::{h_resizable, resizable_panel, v_resizable};
use gpui_kit::component::{Disableable, Selectable, Sizable, h_flex, v_flex};
use gpui_kit::{
    App, Context, FocusHandle, FontWeight, InteractiveElement, IntoElement, KeyDownEvent,
    KeyUpEvent, ModifiersChangedEvent, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent,
    ParentElement, Pixels, Point, Render, ScrollDelta, ScrollEvent, SharedString,
    StatefulInteractiveElement, Styled, Window, WindowControlArea, div, px,
};
use orrin_core::camera_controller::{CameraController, Modifiers};
use orrin_core::editor::flat;
use orrin_core::editor::session::EditorSession;
use orrin_core::editor::settings::SettingsStore;
use orrin_core::editor::viewport::{self, Feedback};
use orrin_core::gfx::BackendChoice;
use orrin_core::gfx::RenderBackend;
use orrin_core::gfx::vulkan::OverlayFrame;
use orrin_core::gfx::vulkan::VulkanRenderer;
use orrin_core::runtime::Runtime;
use orrin_core::scene::{Camera, Diagnostics, InputState, Play, PlayState, PresentSettings};
use orrin_core::stats::FrameStats;

use crate::host::{EngineView, RawMotion};
use crate::panels::assets::{self, Assets};
use crate::panels::console::{self, Console};
use crate::panels::hierarchy::{self, Hierarchy};
use crate::panels::import;
use crate::panels::inspector::{self, Inspector};
use crate::panels::palette::{self, Palette};
use crate::panels::profiler;
use crate::panels::settings::{self, SettingsDialog};
use crate::panels::shader::{self, ShaderDoc};
use crate::panels::{tools, unsaved};
use crate::{commands, keys, theme};
use gpui_kit::prelude::FluentBuilder as _;
use orrin_core::editor::state::{GizmoMode, SceneRequest};

const LEFT_PANEL: Pixels = px(260.);
const RIGHT_PANEL: Pixels = px(300.);
const BOTTOM_PANEL: Pixels = px(200.);
/// The macOS traffic lights sit in the title bar's first stretch.
const TRAFFIC_LIGHTS: Pixels = px(78.);

pub struct Workspace {
    /// Before `runtime`, so the renderer goes before the world it drew.
    renderer: VulkanRenderer,
    /// The editor this window draws: selection, history, the play fork, the
    /// remote. It flushes the settings and waits for autosave as it goes.
    pub(crate) session: EditorSession,
    pub(crate) runtime: Runtime,
    /// The NSView the renderer presents to, which must outlive it.
    _view: EngineView,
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
    bottom: Bottom,
    side: Side,
    pub(crate) palette: Option<Palette>,
    pub(crate) settings_dialog: Option<SettingsDialog>,
    pub(crate) shader: Option<ShaderDoc>,
    /// The asset the inspector shows instead of the selection: the last thing
    /// clicked, as Unity's Inspector follows it.
    pub(crate) inspecting_asset: Option<orrin_registry::AssetId>,
    /// The mesh scale field of the asset inspected, kept across renders.
    pub(crate) import_field: Option<(
        orrin_registry::AssetId,
        gpui_kit::Entity<gpui_kit::component::input::InputState>,
    )>,
}

/// Which tool the region right of the viewport shows.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    Inspector,
    Render,
}

/// Which tool the region under the viewport shows.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Bottom {
    Console,
    Assets,
    Profiler,
    Shader,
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
        let view = EngineView::below(window);
        let extent = extent(window);

        // Before the drawable exists, so the saved present mode is the one it
        // is built with rather than a recreate on the first frame.
        settings.current().apply_to_world(&runtime.world);
        let present = *runtime.world.resource::<PresentSettings>();
        let mut renderer = VulkanRenderer::windowed_metal(view.ns_view(), extent, present)
            .unwrap_or_else(|reason| {
                tracing::error!("the editor needs Metal and cannot start: {reason}");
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
        // The engine's own overlay is egui's; this editor draws none.
        runtime.world.resource_mut::<Diagnostics>().overlay = false;
        runtime.print_run_banner(&renderer, false);

        let mut session = EditorSession::new(
            runtime.project(),
            scripts_dir,
            settings,
            BackendChoice::Metal,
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
        Self {
            renderer,
            session,
            runtime,
            _view: view,
            camera,
            focus,
            viewport_focus: cx.focus_handle(),
            pointer: None,
            pointer_down: false,
            scene: ScenePointer::default(),
            overlay: OverlayFrame::default(),
            feedback: Feedback::default(),
            shift: false,
            motion: RawMotion::install(),
            cursor_held: false,
            last_tick: Instant::now(),
            stats: Readout::default(),
            hierarchy: Hierarchy::new(window, cx),
            inspector: Inspector::default(),
            console: Console::default(),
            assets: Assets::default(),
            bottom: Bottom::Console,
            side: Side::Inspector,
            palette: None,
            settings_dialog: None,
            shader: None,
            inspecting_asset: None,
            import_field: None,
        }
    }

    /// One frame, in the order `App` runs the egui editor's: see `Runtime`'s
    /// header for what each stage has to come after.
    fn frame(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.tick(window, cx);
        schedule(window, cx);
    }

    fn tick(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.last_tick = Instant::now();
        let extent = extent(window);
        if extent != self.renderer.extent() && extent[0] > 0 && extent[1] > 0 {
            self.renderer.resize(extent);
        }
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
        let game_cursor = hold_cursor_for(&runtime.world, camera.looking(), &mut self.cursor_held);
        camera.set_game_cursor(game_cursor);

        let reload_requested = session.take_script_reload_request();
        if let Some(reload) = runtime.simulate(&frame, extent, false, reload_requested) {
            session.script_reloaded(reload.swapped, reload.message);
        }
        let commanded = session.serve_remote(&mut runtime.world, &runtime.registry);

        let play_before = runtime.world.resource::<Play>().state();
        // A click in the scene, an undo or a drag changes what the tree and
        // the inspector show, and GPUI repaints only when told.
        let selection_before = session.state.selection.entities().to_vec();
        let history_before = session.state.history.version();
        let asking_before = session.state.pending_close() || session.state.pending_open().is_some();
        // Where the egui editor runs it: inside the UI pass, before the edits
        // that pass raised are applied.
        let size = window.viewport_size();
        let to_flat = |at: Point<Pixels>| glam::Vec2::new(f32::from(at.x), f32::from(at.y));
        let seen = viewport::frame(
            &runtime.world,
            &mut session.state,
            &viewport::Pointer {
                screen: flat::Rect {
                    min: glam::Vec2::ZERO,
                    max: to_flat(gpui_kit::point(size.width, size.height)),
                },
                pixels_per_point: window.scale_factor(),
                pos: pointer.map(to_flat),
                over_scene: scene.over && !scene.over_tools,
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
        camera.update(&mut runtime.world.resource_mut::<Camera>(), frame.delta);

        runtime.settle();
        session.outline_colliders(&runtime.world);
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
        overlay.pixels_per_point = window.scale_factor();
        runtime.render(renderer, Some(overlay));
        let reading = Instant::now();
        if let Some(taken) = renderer.take_screenshot() {
            session.screenshot_taken(taken, reading.elapsed());
        }
        runtime.end_frame(renderer);

        if session.take_restart_request() || session.take_quit_request() {
            cx.quit();
        }

        // The title bar shows the transport, so a change to it from anywhere
        // — a button, a remote, a script — redraws it.
        let play_changed = runtime.world.resource::<Play>().state() != play_before;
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
        let logged = self
            .runtime
            .world
            .resource::<orrin_core::scene::LogBuffer>()
            .next_number()
            != self.console.seen;
        if readout_due || play_changed || commanded || logged || feedback_changed || edited {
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
        if modifiers.platform {
            selection.toggle(entity);
        } else if modifiers.shift {
            selection.extend_to(entity, self.hierarchy.order());
        } else {
            selection.set(entity);
        }
        cx.notify();
    }

    fn bottom_tabs(&self, cx: &mut Context<Self>) -> gpui_kit::AnyElement {
        let tab = |id: &'static str, label: &'static str, of: Bottom| {
            let active = self.bottom == of;
            div()
                .id(id)
                .px_1p5()
                .py_0p5()
                .rounded(px(4.))
                .font_weight(FontWeight::MEDIUM)
                .text_color(if active {
                    theme::text()
                } else {
                    theme::faint()
                })
                .when(!active, |this| {
                    this.hover(|this| this.text_color(theme::muted()))
                })
                .child(label)
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.bottom = of;
                    cx.notify();
                }))
        };
        h_flex()
            .gap_2()
            .child(tab("tab-console", "Console", Bottom::Console))
            .child(tab("tab-assets", "Assets", Bottom::Assets))
            .child(tab("tab-profiler", "Profiler", Bottom::Profiler))
            .when(self.shader.is_some(), |this| {
                this.child(tab("tab-shader", "Shader", Bottom::Shader))
            })
            .into_any_element()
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

    /// File ▸ Save scene as: the system's save panel, then a save to the
    /// path picked, as the egui menu does it.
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
            self.bottom = Bottom::Shader;
        }
    }

    /// The tools floating on the scene have the pointer, so the scene does not.
    pub(crate) fn set_over_tools(&mut self, over: bool) {
        self.scene.over_tools = over;
    }

    /// The marquee and a gizmo drag's readout, drawn over everything in
    /// window coordinates, which is the space the scene's tools report in.
    fn feedback_layer(&self) -> Option<gpui_kit::AnyElement> {
        let marquee = self.feedback.marquee.map(|rect| {
            div()
                .absolute()
                .left(px(rect.min.x))
                .top(px(rect.min.y))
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

    fn side_tabs(&self, cx: &mut Context<Self>) -> gpui_kit::AnyElement {
        let tab = |id: &'static str, label: &'static str, of: Side| {
            let active = self.side == of;
            div()
                .id(id)
                .px_1p5()
                .py_0p5()
                .rounded(px(4.))
                .font_weight(FontWeight::MEDIUM)
                .text_color(if active {
                    theme::text()
                } else {
                    theme::faint()
                })
                .when(!active, |this| {
                    this.hover(|this| this.text_color(theme::muted()))
                })
                .child(label)
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.side = of;
                    cx.notify();
                }))
        };
        h_flex()
            .gap_2()
            .child(tab("tab-inspector", "Inspector", Side::Inspector))
            .child(tab("tab-render", "Render", Side::Render))
            .into_any_element()
    }

    /// The scripts' build, as a dot and a word. A green build waiting to be
    /// loaded (auto-reload off) is a click that loads it.
    fn scripts_status(&self, cx: &mut Context<Self>) -> Option<gpui_kit::AnyElement> {
        use orrin_core::build_watcher::{BuildState, BuildStatus};
        let status = self.runtime.world.get_resource::<BuildStatus>()?;
        let (colour, label) = match &status.state {
            BuildState::Building => (theme::warning(), "Building scripts"),
            BuildState::Failed => (theme::danger(), "Scripts failed"),
            BuildState::Succeeded if status.pending_reload => (theme::accent(), "Reload scripts"),
            BuildState::Succeeded | BuildState::Idle => (theme::success(), "Scripts"),
            BuildState::Unavailable(_) | BuildState::Off(_) => (theme::faint(), "Scripts off"),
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
        let at = (
            f32::from(event.position.x) * scale,
            f32::from(event.position.y) * scale,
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

    fn key_up(&mut self, event: &KeyUpEvent, _: &mut Window, _: &mut Context<Self>) {
        if let Some(code) = keys::engine_code(&event.keystroke.key) {
            self.input().release(code);
            self.camera.key(code, false, false);
        }
    }

    fn modifiers(&mut self, event: &ModifiersChangedEvent, _: &mut Window, _: &mut Context<Self>) {
        let held = event.modifiers;
        self.scene.alt = held.alt;
        self.scene.command = held.platform;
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

        h_flex()
            .id("title-bar")
            .window_control_area(WindowControlArea::Drag)
            .h(theme::TITLE_BAR)
            .flex_none()
            .pl(TRAFFIC_LIGHTS)
            .pr_3()
            .items_center()
            .bg(theme::chrome())
            .border_b_1()
            .border_color(theme::hairline())
            .child(
                div()
                    .flex_1()
                    .text_color(theme::text())
                    .font_weight(FontWeight::MEDIUM)
                    .child(title),
            )
            .child(transport)
            .child(
                div()
                    .flex_1()
                    .flex()
                    .justify_end()
                    .gap_4()
                    .items_center()
                    .children(self.scripts_status(cx))
                    .font_family(theme::MONO)
                    .text_size(px(11.))
                    .text_color(theme::faint())
                    .child(self.stats.text.clone()),
            )
    }

    fn viewport(&self, cx: &mut Context<Self>) -> impl IntoElement {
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
            .when(self.play_state() == PlayState::Editing, |this| {
                this.child(tools::render(self, cx))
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

impl Render for Workspace {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let query = self.hierarchy.filter.read(cx).value();
        self.hierarchy.refresh(&mut self.runtime.world, &query);
        let scene = panel("Scene").child(hierarchy::render(self, cx));
        let tabs = self.bottom_tabs(cx);
        let bottom = match self.bottom {
            Bottom::Console => console::render(self, tabs, cx),
            Bottom::Assets => assets::render(self, tabs, cx),
            Bottom::Profiler => profiler::render(self, tabs, cx),
            Bottom::Shader => shader::render(self, tabs, cx),
        };
        let console = div().size_full().bg(theme::surface()).child(bottom);
        // The viewport's slot paints nothing: the engine's frame shows through.
        let centre = v_resizable("centre")
            .child(resizable_panel().child(self.viewport(cx)))
            .child(
                resizable_panel()
                    .size(BOTTOM_PANEL)
                    .size_range(px(90.)..px(640.))
                    .child(console),
            );
        let side_tabs = self.side_tabs(cx);
        let side_body = match self.side {
            Side::Inspector => match self.inspecting_asset {
                Some(id) => import::render(self, id, window, cx),
                None => inspector::render(self, window, cx),
            },
            Side::Render => inspector::render_settings(self, window, cx),
        };
        let inspector = v_flex()
            .size_full()
            .bg(theme::surface())
            .child(
                h_flex()
                    .h(px(34.))
                    .flex_none()
                    .px_3()
                    .items_center()
                    .child(side_tabs),
            )
            .child(side_body);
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
            // Window-wide, so a drag that leaves the field it started on keeps
            // going and a release anywhere ends it.
            .capture_any_mouse_down(cx.listener(|this, _: &MouseDownEvent, _, _| {
                this.pointer_down = true;
            }))
            .capture_any_mouse_up(cx.listener(|this, _: &MouseUpEvent, _, cx| {
                this.pointer_down = false;
                if this.inspector.drag.take().is_some() {
                    cx.notify();
                }
            }))
            .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, _, cx| {
                if Inspector::drag_to(this, event) {
                    cx.notify();
                }
            }))
            .text_size(theme::TEXT_SIZE)
            .text_color(theme::text())
            .child(self.title_bar(cx))
            .child(
                div().flex_1().min_h_0().child(
                    h_resizable("columns")
                        .child(
                            resizable_panel()
                                .size(LEFT_PANEL)
                                .size_range(px(180.)..px(520.))
                                .child(scene),
                        )
                        .child(resizable_panel().child(centre))
                        .child(
                            resizable_panel()
                                .size(RIGHT_PANEL)
                                .size_range(px(220.)..px(560.))
                                .child(inspector),
                        ),
                ),
            )
            .children(feedback)
            .children(palette::render(self, cx))
            .children(settings::render(self, window, cx))
            .children(unsaved::render(self, cx))
    }
}

fn panel(title: &'static str) -> gpui_kit::Div {
    v_flex().size_full().bg(theme::surface()).child(
        div()
            .h(px(34.))
            .flex_none()
            .flex()
            .items_center()
            .px_3()
            .text_color(theme::muted())
            .font_weight(FontWeight::MEDIUM)
            .child(title),
    )
}

fn readout(stats: &FrameStats) -> String {
    let gpu = stats
        .gpu_ms()
        .map_or_else(|| "—".to_owned(), |ms| format!("{ms:.2}"));
    format!("{:.0} fps   gpu {gpu} ms", stats.fps())
}

fn button_index(button: MouseButton) -> Option<u32> {
    match button {
        MouseButton::Left => Some(0),
        MouseButton::Right => Some(1),
        MouseButton::Middle => Some(2),
        _ => None,
    }
}

/// The window's size in device pixels, which the renderer's drawable is.
fn extent(window: &Window) -> [u32; 2] {
    let size = window.viewport_size();
    let scale = window.scale_factor();
    [
        (f32::from(size.width) * scale).round() as u32,
        (f32::from(size.height) * scale).round() as u32,
    ]
}

/// Hold or release the cursor for whichever of the fly camera and the game
/// wants it, as `app.rs::apply_cursor_grab` decides it for the winit host:
/// once a frame, so neither releases the other's hold. Returns whether the game
/// holds it, which the camera's orbit, pan and wheel stand aside for.
fn hold_cursor_for(world: &orrin_ecs::World, looking: bool, held: &mut bool) -> bool {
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
        crate::host::hold_cursor(grab);
    }
    game
}

/// The cursor is never left held behind a closed window.
impl Drop for Workspace {
    fn drop(&mut self) {
        if self.cursor_held {
            crate::host::hold_cursor(false);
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
