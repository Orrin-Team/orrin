//! The controls that float over the scene: gizmo mode, space and snap at the
//! top left, the frame-stats toggle at the top right.
//!
//! In UI mode (the toolbar's toggle, or T) a click picks the topmost UI element
//! rather than a mesh, and the selected element gets the rect tool (see
//! `editor::rect_tool`) instead of the transform gizmo.
//!
//! With Alt held the left button is the camera's, which orbits on it (see
//! `camera_controller`): no click selects, no drag draws a rectangle, and no
//! handle of the gizmo or the rect tool is taken. The camera reads the window's
//! own events, so the scene only has to stand aside.
//!
//! While the game is live — playing or paused — the scene is the game's. The
//! transform tools and the rect tool are hidden, nothing in it is picked, hovered, outlined or
//! marked, and a click there reaches the game alone, which is what lets an
//! in-game button sit over a crate without selecting it. The frame stats and
//! the play border stay: they describe the session, not the scene.
//!
//! These are the one deliberate exception to the centre painting nothing (see
//! `dock`). They are the commands used while looking at the scene, so they sit
//! on it, where the eye already is — the way every editor the design borrows
//! from places them — rather than in a toolbar row that would take its height
//! from the scene on every frame. Each group is a small `Area`, which is also what
//! makes a click on one belong to the editor rather than to the fly camera:
//! `Dock::wants_pointer` claims any layer above the background.

use glam::Vec3;
use orrin_ecs::World;

use crate::editor::commands::{self, Command};
use crate::editor::state::{EditorState, GizmoMode, GizmoSpace};
use crate::editor::theme::{self, ThemeSet};
use crate::editor::viewport::Pointer;
use crate::editor::widgets;
use crate::editor::{flat, icons, pick};
use crate::scene::{Camera, Play, PlayState};
use crate::stats::FrameStats;

const INSET: f32 = 8.0;

pub fn show(
    ctx: &egui::Context,
    world: &World,
    state: &mut EditorState,
    themes: &ThemeSet,
    viewport: egui::Rect,
    live: bool,
) {
    let bar = themes.active().bar();

    if !live {
        egui::Area::new(egui::Id::new("viewport_tools"))
            .fixed_pos(viewport.min + egui::vec2(INSET, INSET))
            .constrain_to(viewport)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    widgets::toolbar_frame(ui.visuals(), bar).show(ui, |ui| {
                        ui.spacing_mut().item_spacing.x = 2.0;
                        gizmo_modes(ui, state);
                    });
                    widgets::toolbar_frame(ui.visuals(), bar).show(ui, |ui| {
                        ui.spacing_mut().item_spacing.x = 2.0;
                        space_and_snap(ui, state);
                    });
                    widgets::toolbar_frame(ui.visuals(), bar).show(ui, |ui| {
                        let mode = commands::hint(
                            ui.ctx(),
                            &state.settings.keys,
                            Command::UiMode,
                            "UI mode",
                        );
                        let hint = format!("{mode}: pick and lay out UI elements");
                        if widgets::toggle_icon(ui, icons::image(), state.ui_mode, &hint).clicked()
                        {
                            state.ui_mode = !state.ui_mode;
                        }
                    });
                });
            });
    }

    let toggle = egui::Area::new(egui::Id::new("viewport_view"))
        .fixed_pos(egui::pos2(viewport.right() - INSET, viewport.top() + INSET))
        .pivot(egui::Align2::RIGHT_TOP)
        .constrain_to(viewport)
        .show(ctx, |ui| {
            widgets::toolbar_frame(ui.visuals(), bar).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    // Offered where it matters — laying out UI — and kept
                    // while a preview is on, so it can always be turned off.
                    if state.ui_mode || state.preview.resolution.is_some() {
                        resolution(ui, world, state);
                    }
                    let hint = "Frame stats overlay";
                    if widgets::toggle_icon(ui, icons::activity(), state.show_stats, hint).clicked()
                    {
                        state.show_stats = !state.show_stats;
                    }
                });
            });
        })
        .response
        .rect;

    // An area of its own, pinned under the toggle by its right edge: sharing
    // the toggle's would widen it as the readout opened and drag the button
    // out from under the pointer.
    if state.show_stats
        && let Some(stats) = world.get_resource::<FrameStats>()
    {
        egui::Area::new(egui::Id::new("viewport_stats"))
            .fixed_pos(egui::pos2(toggle.right(), toggle.bottom() + 4.0))
            .pivot(egui::Align2::RIGHT_TOP)
            .constrain_to(viewport)
            .show(ctx, |ui| {
                // Never wrapping: an area keeps the width it settled at, and a
                // readout laid out against a narrower one wraps a character to
                // a line.
                ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
                widgets::toolbar_frame(ui.visuals(), bar)
                    .inner_margin(egui::Margin::symmetric(10, 6))
                    .show(ui, |ui| stats_readout(ui, &stats));
            });
    }

    preview_frame(ctx, world, state, viewport);
    play_frame(ctx, world, themes, viewport);
}

/// The resolution the viewport previews: the button says what it is and how
/// large it is drawn, and opens the choice.
fn resolution(ui: &mut egui::Ui, world: &World, state: &mut EditorState) {
    use crate::editor::preview::{MAX_SIDE, PreviewSize, TEMPLATES};

    let hint = "Preview the game's UI at a screen size";
    // Only an icon at rest: the controls over the scene stay a corner's worth.
    let button = match state.preview.resolution {
        None => widgets::toggle_icon(ui, icons::monitor(), false, hint),
        Some([width, height]) => {
            let percent = world
                .get_resource::<crate::scene::GameScreen>()
                .map_or(100.0, |screen| screen.scale * 100.0);
            let word = format!("{width}×{height} · {percent:.0}%");
            widgets::icon_label_button(ui, icons::monitor(), &word, true, hint)
        }
    };
    let popup = ui.make_persistent_id("preview_resolution");
    if button.clicked() {
        ui.memory_mut(|memory| memory.toggle_popup(popup));
    }
    egui::popup_below_widget(
        ui,
        popup,
        &button,
        egui::PopupCloseBehavior::CloseOnClickOutside,
        |ui| {
            ui.set_min_width(220.0);
            let preview = &mut state.preview;
            ui.selectable_value(&mut preview.resolution, None, "Window");
            ui.separator();
            for &(name, size) in TEMPLATES {
                let label = format!("{name}  {}×{}", size[0], size[1]);
                ui.selectable_value(&mut preview.resolution, Some(size), label);
            }
            ui.separator();
            ui.horizontal(|ui| {
                ui.label("Custom");
                let mut custom = preview.resolution.unwrap_or([1920, 1080]);
                let mut changed = false;
                for side in &mut custom {
                    changed |= ui
                        .add(egui::DragValue::new(side).range(1..=MAX_SIDE).speed(4))
                        .changed();
                }
                if icons::button(ui, icons::rotate(), 14.0, ui.visuals().text_color(), false)
                    .on_hover_text("Swap width and height")
                    .clicked()
                {
                    custom.swap(0, 1);
                    changed = true;
                }
                if changed {
                    preview.resolution = Some(custom);
                }
            });
            ui.separator();
            ui.add_enabled_ui(preview.resolution.is_some(), |ui| {
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut preview.size, PreviewSize::Fit, "Fit to window")
                        .on_hover_text("Scale the screen to the viewport");
                    ui.selectable_value(&mut preview.size, PreviewSize::TrueSize, "True size")
                        .on_hover_text("One game pixel to one screen pixel, cut to the viewport");
                });
            });
        },
    );
}

/// What lies outside the previewed screen, dimmed: there the game has no
/// pixels. Under the viewport's controls, which are areas over this layer.
fn preview_frame(ctx: &egui::Context, world: &World, state: &EditorState, viewport: egui::Rect) {
    if state.preview.resolution.is_none() {
        return;
    }
    let Some(screen) = world.get_resource::<crate::scene::GameScreen>().map(|s| *s) else {
        return;
    };
    let ppp = ctx.pixels_per_point();
    let shown = screen.rect();
    let shown = egui::Rect::from_min_size(
        egui::pos2(shown.x, shown.y) / ppp,
        egui::vec2(shown.width, shown.height) / ppp,
    );
    let painter = ctx
        .layer_painter(egui::LayerId::new(
            egui::Order::Background,
            egui::Id::new("preview_frame"),
        ))
        .with_clip_rect(viewport);
    let dim = egui::Color32::from_black_alpha(150);
    let inner = shown.intersect(viewport);
    for band in [
        egui::Rect::from_min_max(viewport.min, egui::pos2(viewport.max.x, inner.min.y)),
        egui::Rect::from_min_max(egui::pos2(viewport.min.x, inner.max.y), viewport.max),
        egui::Rect::from_min_max(
            egui::pos2(viewport.min.x, inner.min.y),
            egui::pos2(inner.min.x, inner.max.y),
        ),
        egui::Rect::from_min_max(
            egui::pos2(inner.max.x, inner.min.y),
            egui::pos2(viewport.max.x, inner.max.y),
        ),
    ] {
        if band.is_positive() {
            painter.rect_filled(band, 0.0, dim);
        }
    }
    painter.rect_stroke(
        shown,
        0.0,
        egui::Stroke::new(1.0_f32, egui::Color32::from_white_alpha(40)),
        egui::StrokeKind::Outside,
    );
}

/// A border round the scene while the game is live, in the accent while it
/// runs and amber while it is paused, so a change made to the fork is never
/// mistaken for one made to the scene: Stop throws it away.
fn play_frame(ctx: &egui::Context, world: &World, themes: &ThemeSet, viewport: egui::Rect) {
    let colour = match world.get_resource::<Play>().map(|play| play.state()) {
        Some(PlayState::Playing) => themes.active().accent(),
        Some(PlayState::Paused) => theme::PENDING,
        Some(PlayState::Editing) | None => return,
    };
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Middle,
        egui::Id::new("play_frame"),
    ));
    painter.rect_stroke(
        viewport,
        0.0,
        egui::Stroke::new(2.0_f32, colour),
        egui::StrokeKind::Inside,
    );
}

fn gizmo_modes(ui: &mut egui::Ui, state: &mut EditorState) {
    for (mode, name, command, icon) in [
        (
            GizmoMode::Select,
            "Select",
            Command::SelectTool,
            icons::pointer(),
        ),
        (GizmoMode::Move, "Move", Command::MoveTool, icons::move_()),
        (
            GizmoMode::Rotate,
            "Rotate",
            Command::RotateTool,
            icons::rotate(),
        ),
        (
            GizmoMode::Scale,
            "Scale",
            Command::ScaleTool,
            icons::scaling(),
        ),
    ] {
        let hint = commands::hint(ui.ctx(), &state.settings.keys, command, name);
        if widgets::toggle_icon(ui, icon, state.gizmo_mode == mode, &hint).clicked() {
            state.gizmo_mode = mode;
        }
    }
}

fn space_and_snap(ui: &mut egui::Ui, state: &mut EditorState) {
    let (icon, word, hint) = match state.gizmo_space {
        GizmoSpace::World => (icons::globe(), "World", "Axes follow the scene"),
        GizmoSpace::Local => (icons::box_(), "Local", "Axes follow the entity"),
    };
    if widgets::icon_label_button(ui, icon, word, false, hint).clicked() {
        state.gizmo_space = match state.gizmo_space {
            GizmoSpace::World => GizmoSpace::Local,
            GizmoSpace::Local => GizmoSpace::World,
        };
    }
    // The increment the current tool would snap to, so the button answers
    // "by how much?" without opening anything.
    let step = state.snap_step(true).map(|step| match state.gizmo_mode {
        GizmoMode::Rotate => format!("{step}°"),
        GizmoMode::Scale => format!("×{step}"),
        _ => format!("{step}"),
    });
    let word = match &step {
        Some(step) if state.snap => step.as_str(),
        _ => "Snap",
    };
    let steps = state.snap_steps;
    let hint = format!(
        "Quantise moves to {} m, turns to {}° and scales to steps of {}. Hold Ctrl while \
         dragging to snap with this off",
        steps.translate, steps.rotate, steps.scale
    );
    if widgets::icon_label_button(ui, icons::grid(), word, state.snap, &hint).clicked() {
        state.snap = !state.snap;
    }
    // The chevron opens a menu rather than toggling, so it sits apart from the
    // button it belongs to instead of reading as part of its label.
    ui.add_space(6.0);
    snap_steps(ui, state);
}

/// The chevron beside the snap button, and the steps it opens.
fn snap_steps(ui: &mut egui::Ui, state: &mut EditorState) {
    let weak = ui.visuals().weak_text_color();
    let chevron =
        icons::button(ui, icons::chevron_down(), 12.0, weak, false).on_hover_text("Snap steps");
    let popup = ui.make_persistent_id("snap_steps");
    if chevron.clicked() {
        ui.memory_mut(|memory| memory.toggle_popup(popup));
    }
    egui::popup_below_widget(
        ui,
        popup,
        &chevron,
        egui::PopupCloseBehavior::CloseOnClickOutside,
        |ui| {
            ui.set_min_width(170.0);
            let steps = &mut state.snap_steps;
            let row = |ui: &mut egui::Ui, label: &str, drag: egui::DragValue| {
                ui.horizontal(|ui| {
                    ui.label(label);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.add(drag);
                    });
                });
            };
            row(
                ui,
                "Move",
                egui::DragValue::new(&mut steps.translate)
                    .speed(0.01)
                    .range(0.001..=100.0)
                    .suffix(" m"),
            );
            row(
                ui,
                "Rotate",
                egui::DragValue::new(&mut steps.rotate)
                    .speed(0.5)
                    .range(0.1..=180.0)
                    .suffix("°"),
            );
            row(
                ui,
                "Scale",
                egui::DragValue::new(&mut steps.scale)
                    .speed(0.01)
                    .range(0.01..=10.0)
                    .prefix("×"),
            );
        },
    );
}

fn stats_readout(ui: &mut egui::Ui, stats: &FrameStats) {
    ui.spacing_mut().item_spacing.y = 2.0;
    use super::performance::{cpu, fps, gpu_or_unknown};
    ui.label(super::figures(fps(stats)).strong());
    ui.label(super::figures(cpu(stats)).color(theme::CPU));
    ui.label(super::figures(gpu_or_unknown(stats)).color(theme::GPU));
}

/// Take a prefab let go over the scene, and place it on what is under the
/// pointer: the surface its ray meets, else the ground, else the camera's
/// focus when the pointer is above the horizon.
///
/// Read off the pointer rather than through a widget: the centre claims no
/// input (see `dock`), and a widget there would take the fly camera's clicks.
pub fn accept_prefab(
    ctx: &egui::Context,
    world: &World,
    state: &mut EditorState,
    dock: &crate::editor::dock::Dock,
    viewport: egui::Rect,
) {
    if !egui::DragAndDrop::has_payload_of_type::<orrin_registry::AssetId>(ctx) {
        return;
    }
    let Some(pos) = ctx.input(|input| {
        input
            .pointer
            .any_released()
            .then(|| input.pointer.latest_pos())
            .flatten()
    }) else {
        return;
    };
    if !viewport.contains(pos) || !dock.over_scene(ctx, pos) {
        return;
    }
    let Some(prefab) = egui::DragAndDrop::take_payload::<orrin_registry::AssetId>(ctx) else {
        return;
    };
    let Some(camera) = world.get_resource::<Camera>().map(|camera| *camera) else {
        state.request_instantiate(*prefab, None);
        return;
    };
    // The scene is drawn across the whole window, behind the tools.
    let screen = ctx.screen_rect();
    let ndc = (pos - screen.min) / screen.size() * 2.0 - egui::Vec2::splat(1.0);
    let at = pick::surface_at(world, &camera, flat_rect(screen), flat_point(pos))
        .or_else(|| ground_point(&camera, screen.aspect_ratio(), ndc))
        .unwrap_or(camera.target);
    state.request_instantiate_at(*prefab, at);
}

/// The scene's pointer for this frame (see `editor::viewport`): egui's input
/// in, and the drag's readout and the selection rectangle drawn back over the
/// scene.
pub fn interact(
    ctx: &egui::Context,
    world: &World,
    state: &mut EditorState,
    dock: &crate::editor::dock::Dock,
    viewport: egui::Rect,
) {
    // Read out of the input first: `over_scene` asks the context about its
    // layers, which would take the context's lock again from inside `ctx.input`.
    let (latest, clicked, down, pressed, modifiers) = ctx.input(|input| {
        let pointer = &input.pointer;
        (
            pointer.latest_pos(),
            pointer.interact_pos().filter(|_| pointer.primary_clicked()),
            pointer.primary_down(),
            pointer.primary_pressed(),
            input.modifiers,
        )
    });
    let on_scene = |pos: egui::Pos2| viewport.contains(pos) && dock.over_scene(ctx, pos);
    let pointer = Pointer {
        screen: flat_rect(ctx.screen_rect()),
        pixels_per_point: ctx.pixels_per_point(),
        pos: latest.map(flat_point),
        over_scene: latest.is_some_and(on_scene),
        down,
        pressed,
        click: clicked.filter(|&pos| on_scene(pos)).map(flat_point),
        alt: modifiers.alt,
        command: modifiers.command,
    };
    let feedback = crate::editor::viewport::frame(world, state, &pointer);
    if let Some(rect) = feedback.marquee {
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("marquee"),
        ));
        let selection = ctx.style().visuals.selection;
        painter.rect(
            egui::Rect::from_min_max(
                egui::pos2(rect.min.x, rect.min.y),
                egui::pos2(rect.max.x, rect.max.y),
            ),
            0.0,
            selection.bg_fill.gamma_multiply(0.25),
            selection.stroke,
            egui::StrokeKind::Inside,
        );
    }
    if let (Some(text), Some(pos)) = (feedback.readout, latest) {
        readout(ctx, pos, text);
    }
}

/// What the drag has done, beside the pointer and above everything else, so
/// the hand on the mouse and the number stay in one place for the eye.
fn readout(ctx: &egui::Context, pointer: egui::Pos2, text: String) {
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Tooltip,
        egui::Id::new("gizmo_readout"),
    ));
    let visuals = ctx.style().visuals.clone();
    let galley = painter.layout_no_wrap(
        text,
        egui::FontId::monospace(12.0),
        visuals.strong_text_color(),
    );
    let at = pointer + egui::vec2(18.0, 14.0);
    let plate = egui::Rect::from_min_size(at, galley.size()).expand2(egui::vec2(6.0, 3.0));
    painter.rect_filled(plate, 4.0, visuals.extreme_bg_color.gamma_multiply(0.9));
    painter.galley(at, galley, visuals.strong_text_color());
}

fn flat_point(pos: egui::Pos2) -> glam::Vec2 {
    glam::vec2(pos.x, pos.y)
}

fn flat_rect(rect: egui::Rect) -> flat::Rect {
    flat::Rect {
        min: flat_point(rect.min),
        max: flat_point(rect.max),
    }
}

/// Where the ray through `ndc` meets the ground plane `y = 0`, if it does in
/// front of the camera.
pub fn ground_point(camera: &Camera, aspect: f32, ndc: egui::Vec2) -> Option<Vec3> {
    let (near, direction) = pick::ray(camera, aspect, glam::vec2(ndc.x, ndc.y));
    if direction.y.abs() < 1e-6 {
        return None;
    }
    let t = -near.y / direction.y;
    (t >= 0.0).then(|| near + direction * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_middle_of_the_screen_lands_on_what_the_camera_looks_at() {
        let camera = Camera::default();
        let at = ground_point(&camera, 1.6, egui::Vec2::ZERO).unwrap();
        assert!((at - camera.target).length() < 1e-3, "{at}");
    }

    #[test]
    fn a_ray_into_the_sky_meets_no_ground() {
        let camera = Camera {
            target: Vec3::new(0.0, 5.0, 0.0),
            ..Camera::default()
        };
        assert_eq!(ground_point(&camera, 1.6, egui::Vec2::ZERO), None);
    }
}
