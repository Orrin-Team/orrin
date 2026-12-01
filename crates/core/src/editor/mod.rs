//! In-window editor UI (egui overlay). New tools are added as `panels` modules.
//!
//! egui lays the editor out and tessellates it; the renderer draws it (see
//! `gfx/vulkan/overlay.rs`). What it draws is [`session::EditorSession`], the
//! editor with no toolkit, which the GPUI editor (`crates/orrin-editor`) draws
//! too; `Editor` keeps only what is egui's.

mod autosave;
pub(crate) mod blender;
mod cadence;
pub(crate) mod catalog;
mod commands;
mod dock;
mod export;
pub mod flat;
mod gizmo;
mod glsl;
mod icons;
pub mod kind;
mod panels;
mod pick;
mod prefs;
mod preview;
mod previews;
mod rect_tool;
mod remote;
pub mod selection;
pub mod session;
pub mod settings;
pub(crate) mod source;
mod spread;
pub mod state;
mod theme;
pub mod viewport;
mod widgets;

use std::sync::Arc;

use winit::event::WindowEvent;
use winit::event_loop::ActiveEventLoop;
use winit::window::Window;

use orrin_ecs::World;
use orrin_registry::Registry;

use self::dock::Dock;
use self::previews::Previews;
use self::session::EditorSession;
use self::theme::ThemeSet;
use crate::gfx::vulkan::OverlayFrame;

pub struct Editor {
    ctx: egui::Context,
    input: egui_winit::State,
    window: Arc<Window>,
    themes: ThemeSet,
    dock: Dock,
    previews: Previews,
    /// Kept between frames for its allocations.
    frame: OverlayFrame,
    last_layout_check: std::time::Instant,
    /// Whether this frame rebuilds the UI or redraws the last one. See
    /// `cadence`.
    cadence: cadence::Cadence,
    /// The editor this overlay draws. Last, so the layout is kept in this
    /// view's `Drop` before the session flushes the settings and waits for
    /// autosave in its own.
    session: EditorSession,
}

/// The last chance to keep a layout: a drag in the final two seconds of a
/// session would otherwise be thrown away on exit.
impl Drop for Editor {
    fn drop(&mut self) {
        self.save_layout();
    }
}

impl Editor {
    pub fn new(
        event_loop: &ActiveEventLoop,
        window: Arc<Window>,
        max_texture_side: usize,
        project: Option<&orrin_project::Project>,
        scripts_dir: Option<std::path::PathBuf>,
        settings: settings::SettingsStore,
        backend: crate::gfx::BackendChoice,
    ) -> Self {
        let ctx = egui::Context::default();
        let input = egui_winit::State::new(
            ctx.clone(),
            ctx.viewport_id(),
            event_loop,
            Some(window.scale_factor() as f32),
            // egui's own default, as the system theme it starts from: the
            // editor's palette is applied over it either way.
            Some(winit::window::Theme::Dark),
            Some(max_texture_side),
        );

        let mut session = EditorSession::new(project, scripts_dir, settings, backend);
        let EditorSession {
            state,
            prefs,
            settings,
            ..
        } = &mut session;
        settings.seed(prefs.theme.take(), prefs.icons.take());
        let mut themes = ThemeSet::load(
            settings
                .themes_dir()
                .into_iter()
                .chain(project.map(|project| project.themes_dir())),
        );
        settings.begin(&ctx, state, &mut themes);
        icons::install(&ctx);
        theme::install_fonts(&ctx);
        theme::apply(&ctx, themes.active());
        let dock = Dock::from_saved(prefs.layout.take());

        Self {
            ctx,
            input,
            window,
            themes,
            dock,
            previews: Previews::default(),
            frame: OverlayFrame::default(),
            last_layout_check: std::time::Instant::now(),
            cadence: cadence::Cadence::default(),
            session,
        }
    }

    /// See [`EditorSession::offer_remote`].
    pub fn offer_remote(&mut self) {
        self.session.offer_remote();
    }

    /// See [`EditorSession::stop_remote`].
    pub fn stop_remote(&mut self) {
        self.session.stop_remote();
    }

    /// Answer what an agent asked since the last frame. A command it raised is
    /// carried out by the UI pass, so that pass is made due rather than left
    /// to its cadence.
    pub fn serve_remote(&mut self, world: &mut World, registry: &Registry) {
        if self.session.serve_remote(world, registry) {
            self.cadence.touch();
        }
    }

    pub fn feed_game_input(&mut self, world: &mut World, extent: [u32; 2]) {
        self.session.feed_game_input(world, extent);
    }

    pub fn take_screenshot_request(&mut self) -> Option<crate::gfx::vulkan::frame::ShotView> {
        self.session.take_screenshot_request()
    }

    pub fn screenshot_taken(
        &mut self,
        taken: Result<(Vec<u8>, [u32; 2]), String>,
        readback: std::time::Duration,
    ) {
        self.session.screenshot_taken(taken, readback);
    }

    pub fn script_reloaded(&mut self, swapped: bool, message: String) {
        self.session.script_reloaded(swapped, message);
    }

    /// Returns `true` if the editor wants the event, so the caller can withhold
    /// it from game/camera input.
    ///
    /// egui's own verdict stands for everything but the pointer buttons and the
    /// wheel; those it would claim across the whole window, for the reason
    /// [`Dock::wants_pointer`] describes.
    pub fn on_window_event(&mut self, event: &WindowEvent) -> bool {
        // Every frame brings a redraw request; only what egui can react to
        // makes the next one rebuild the UI.
        if !matches!(event, WindowEvent::RedrawRequested) {
            self.cadence.touch();
        }
        let consumed = self.input.on_window_event(&self.window, event).consumed;
        match event {
            WindowEvent::MouseInput { .. } | WindowEvent::MouseWheel { .. } => {
                self.dock.wants_pointer(&self.ctx)
            }
            _ => consumed,
        }
    }

    /// Whether this frame rebuilds the UI. When it does not, neither
    /// [`run`](Self::run) nor [`overlay`](Self::overlay) is called and the
    /// renderer is handed [`cached_overlay`](Self::cached_overlay) instead.
    pub fn ui_due(&self, now: std::time::Instant) -> bool {
        self.cadence.due(now)
    }

    /// The scene camera moved, and with it everything the editor projects
    /// through it: the gizmo and the selection outline.
    pub fn camera_moved(&mut self) {
        self.cadence.touch();
    }

    /// The last frame [`overlay`](Self::overlay) produced, to be drawn again.
    /// Its texture deltas were drained when it was first drawn, so nothing is
    /// uploaded twice.
    pub fn cached_overlay(&mut self) -> &mut OverlayFrame {
        &mut self.frame
    }

    pub fn run(&mut self, world: &mut World, registry: &Registry) {
        let Editor {
            ctx,
            input,
            window,
            themes,
            dock,
            previews,
            session,
            ..
        } = self;
        ctx.begin_pass(input.take_egui_input(window));
        panels::draw(
            ctx,
            world,
            &mut session.state,
            registry,
            themes,
            dock,
            previews,
        );
        let pointer_down = ctx.input(|input| input.pointer.any_down());
        session.update(world, registry, pointer_down);
        if session.state.take_reveal_request() {
            dock.activate(dock::Tab::Assets);
        }
        if session.state.take_import_request() {
            dock.show_import();
        }
        session
            .settings
            .settle(ctx, world, &mut session.state, themes);
        session.sync(pointer_down);

        self.save_layout_if_settled();
    }

    /// Write the dock tree out when it has stopped moving.
    ///
    /// A layout changes by dragging, so there is no single moment to save at and
    /// no cheap way to ask `DockState` whether it differs. Comparing the
    /// serialised form catches every change including a drag, and throttling it
    /// keeps that comparison off the frame budget — at this interval it is a few
    /// microseconds a minute, and the most a crash can cost is the last drag.
    fn save_layout_if_settled(&mut self) {
        const INTERVAL: std::time::Duration = std::time::Duration::from_secs(2);

        if self.last_layout_check.elapsed() < INTERVAL {
            return;
        }
        self.last_layout_check = std::time::Instant::now();
        self.save_layout();
    }

    fn save_layout(&mut self) {
        let current = self.dock.state();
        if self
            .session
            .prefs
            .layout
            .as_ref()
            .is_some_and(|saved| ron::to_string(saved).ok() == ron::to_string(current).ok())
        {
            return;
        }
        self.session.prefs.layout = Some(current.clone());
        self.session.prefs_file.save(&self.session.prefs);
    }

    /// See [`EditorSession::outline_colliders`].
    pub fn outline_colliders(&mut self, world: &World) {
        self.session.outline_colliders(world);
    }

    pub fn fly_camera(&self) -> crate::camera_controller::FlyCamera {
        self.session.fly_camera()
    }

    pub fn selection_centre(&self, world: &World) -> Option<glam::Vec3> {
        self.session.selection_centre(world)
    }

    pub fn take_camera_moved(&mut self) -> bool {
        self.session.take_camera_moved()
    }

    pub fn take_restart_request(&mut self) -> bool {
        self.session.take_restart_request()
    }

    /// The window's close button. See [`EditorSession::close_requested`]; the
    /// question it may need is asked by the next UI pass, so that is made due.
    pub fn close_requested(&mut self) -> bool {
        self.cadence.touch();
        self.session.close_requested()
    }

    pub fn take_quit_request(&mut self) -> bool {
        self.session.take_quit_request()
    }

    #[cfg(feature = "scripting")]
    pub fn take_script_reload_request(&mut self) -> bool {
        self.session.take_script_reload_request()
    }

    /// Finish the frame [`run`](Self::run) began and hand it to the renderer.
    ///
    /// Tessellated here rather than in `run`, so the editor's profile scope
    /// stays the layout alone and this lands in the overlay's.
    pub fn overlay(&mut self) -> &mut OverlayFrame {
        let output = self.ctx.end_pass();
        self.input
            .handle_platform_output(&self.window, output.platform_output);
        let repaint = output
            .viewport_output
            .get(&egui::ViewportId::ROOT)
            .map_or(std::time::Duration::MAX, |viewport| viewport.repaint_delay);
        self.cadence.ran(std::time::Instant::now(), repaint);

        let ppp = output.pixels_per_point;
        let frame = &mut self.frame;
        std::mem::swap(&mut frame.gizmo, &mut self.session.state.gizmo_strokes);
        self.session.state.gizmo_strokes.clear();
        std::mem::swap(&mut frame.outline, &mut self.session.state.outline);
        self.session.state.outline.clear();
        frame.wireframe = self.session.state.wireframe;
        frame.material_previews = std::mem::take(&mut self.session.state.material_previews);
        frame.pixels_per_point = ppp;
        frame.textures.append(output.textures_delta);
        frame.primitives = self.ctx.tessellate(output.shapes, ppp);
        &mut self.frame
    }
}
