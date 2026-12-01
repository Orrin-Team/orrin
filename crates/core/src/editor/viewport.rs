//! What the pointer does in the scene: what it is over, the transform gizmo
//! and a drag of it, the selection outline and the markers, the selection
//! rectangle, a click's selection, and in UI mode the rect tool.
//!
//! Both editors run this, the one in this crate and the GPUI one in
//! `orrin-editor`, so it reads no toolkit's input. The host fills in a
//! [`Pointer`] each frame — where the pointer is, its primary button, the
//! modifiers, and whether the scene has it rather than one of the host's
//! panels or tools — calls [`frame`], and draws the [`Feedback`] it gets back.
//! Everything the scene shows of this, the handles, markers and outlines, goes
//! to the renderer through `EditorState`, so it looks the same under either
//! host.
//!
//! With Alt held the left button is the camera's, so nothing here takes a
//! press or a click with it. While the game is live the scene is the game's:
//! nothing in it is picked, hovered, outlined or marked.

use glam::{Mat4, Vec2, Vec3};
use orrin_ecs::{Entity, World};

use crate::editor::flat;
use crate::editor::gizmo::{Drag, Emphasis, Gizmo, LENGTH, Target};
use crate::editor::pick;
use crate::editor::state::EditorState;
use crate::gfx::vulkan::OutlineItem;
use crate::scene::{Camera, Hierarchy, Light, LocalTransform, MeshHandle, Parent, WorldTransform};
use orrin_registry::Reflect;

/// How far above an object its first badge stands, and each badge above the
/// last, in points: a marker's height and a little.
const BADGE_RISE: f32 = 21.0;

/// The pointer as the scene sees it this frame. Positions are in points, in
/// the window's space, y down.
#[derive(Clone, Copy, Debug)]
pub struct Pointer {
    /// What the scene is drawn across: the whole window, behind the tools.
    pub screen: flat::Rect,
    pub pixels_per_point: f32,
    /// Where the pointer is; `None` once it has left the window.
    pub pos: Option<Vec2>,
    /// Whether the scene has the pointer at `pos`: it is in the viewport and
    /// over none of the host's panels, tools or toolbars.
    pub over_scene: bool,
    /// The primary button is held.
    pub down: bool,
    /// The primary button went down this frame.
    pub pressed: bool,
    /// Where a primary click ended this frame, when the scene had the pointer
    /// there. A press and release that travelled is a drag, not a click.
    pub click: Option<Vec2>,
    pub alt: bool,
    /// Ctrl, or Cmd on a Mac.
    pub command: bool,
}

impl Pointer {
    /// `pos`, when the scene has it.
    fn on_scene(&self) -> Option<Vec2> {
        self.pos.filter(|_| self.over_scene)
    }

    /// A press that is the scene's to take rather than the camera's.
    fn pressed(&self) -> bool {
        self.pressed && !self.alt
    }

    /// A click on the scene that is the scene's to answer.
    fn click(&self) -> Option<Vec2> {
        self.click.filter(|_| !self.alt)
    }
}

/// What the host draws over the scene for this frame, beside what goes to the
/// renderer.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Feedback {
    /// What a gizmo drag has done, to show beside the pointer and above
    /// everything else, so the hand on the mouse and the number stay in one
    /// place for the eye.
    pub readout: Option<String>,
    /// The selection rectangle being drawn.
    pub marquee: Option<flat::Rect>,
}

/// Run the scene's pointer for one frame: after the host has drawn its own
/// panels and tools, so `pointer.over_scene` knows what they took, and before
/// the frame's edits are applied.
pub fn frame(world: &World, state: &mut EditorState, pointer: &Pointer) -> Feedback {
    let mut feedback = Feedback::default();
    let live = world
        .get_resource::<crate::scene::Play>()
        .is_some_and(|play| play.is_live());
    if live {
        state.gizmo_strokes.clear();
        state.outline.clear();
        state.rect_drag = None;
        return feedback;
    }
    if state.ui_mode {
        // Before the click, for the reason the gizmo is.
        rect_tool(world, state, pointer);
        select_ui_on_click(world, state, pointer);
    } else {
        state.rect_drag = None;
        hover(world, state, pointer);
        // Before the click: a click on a handle is not a click on the scene.
        feedback.readout = gizmo(world, state, pointer);
        feedback.marquee = marquee(world, state, pointer);
        select_on_click(world, state, pointer);
    }
    feedback
}

/// Find what the pointer is over in the scene. Run before [`gizmo`], whose
/// handle under the pointer from the last frame keeps a hover from showing
/// through it.
fn hover(world: &World, state: &mut EditorState, pointer: &Pointer) {
    state.hovered = None;
    if state.gizmo_drag.is_some() || state.gizmo_hot.is_some() || state.marquee.is_some() {
        return;
    }
    let Some(pos) = pointer.on_scene() else {
        return;
    };
    if let Some(camera) = world.get_resource::<Camera>().map(|camera| *camera) {
        state.hovered = pick::pick_at(world, &camera, pointer.screen, pos);
    }
}

/// The transform gizmo on the selection: which handle the pointer is on, a
/// drag of one, and this frame's strokes for the renderer. Returns the drag's
/// readout.
///
/// The gizmo stands at the centre of everything selected, turned as the
/// primary is, and a drag moves the whole selection about that centre. Each
/// frame of a drag posts the transforms it has reached as edits, so the drag
/// shows as it happens and, the button being held, stays one gesture until it
/// is let go — one undo step (see `scene::edit`).
fn gizmo(world: &World, state: &mut EditorState, pointer: &Pointer) -> Option<String> {
    state.gizmo_strokes.clear();
    state.gizmo_hot = None;
    let primary = state.selection.primary().filter(|&e| world.is_alive(e));
    let camera = world.get_resource::<Camera>().map(|camera| *camera);
    let targets = targets(world, state.selection.entities());
    let screen = pointer.screen;
    let ppp = pointer.pixels_per_point;
    outline(world, state);
    // Under the handles: drawn first.
    if let Some(camera) = camera {
        let view_proj = camera.view_projection(screen.aspect_ratio());
        let forward = (camera.target - camera.position).normalize();
        let (selection, hovered) = (&state.selection, state.hovered);
        let emphasis = |entity| {
            if selection.contains(entity) {
                Emphasis::Selected
            } else if hovered == Some(entity) {
                Emphasis::Hovered
            } else {
                Emphasis::Rest
            }
        };
        let tints = state.settings.appearance.icons;
        pick::each_marker(world, |entity, at, kind| {
            if (at - camera.position).dot(forward) <= camera.near {
                return;
            }
            let on_screen = pick::to_screen(view_proj, screen, at);
            crate::editor::gizmo::marker(
                &mut state.gizmo_strokes,
                on_screen,
                kind,
                tints.of(kind),
                emphasis(entity),
                ppp,
            );
        });
        // Stacked above the object's middle, clear of where the transform
        // gizmo stands.
        pick::each_badge(world, |entity, at, kind, slot| {
            if (at - camera.position).dot(forward) <= camera.near {
                return;
            }
            let rise = BADGE_RISE * (slot + 1) as f32;
            let on_screen = pick::to_screen(view_proj, screen, at) - glam::vec2(0.0, rise);
            crate::editor::gizmo::marker(
                &mut state.gizmo_strokes,
                on_screen,
                kind,
                tints.of(kind),
                emphasis(entity),
                ppp,
            );
        });
        pick::each_camera(world, |entity, model, lens, active| {
            let shape = crate::editor::gizmo::CameraShape::new(lens, model, screen.aspect_ratio());
            crate::editor::gizmo::camera(
                &mut state.gizmo_strokes,
                &shape,
                &camera,
                screen,
                tints.camera(),
                emphasis(entity),
                active,
                ppp,
            );
        });
        // A selected sound's reach: where it is at full volume, half, a
        // quarter, and where its rolloff stops.
        let mut lines = Vec::new();
        for &entity in state.selection.entities() {
            let (Some(source), Some(model)) = (
                world
                    .get::<crate::scene::AudioSource>(entity)
                    .map(|source| *source),
                world.get::<WorldTransform>(entity).map(|world| world.0),
            ) else {
                continue;
            };
            lines.clear();
            crate::editor::gizmo::audio_lines(&source, model, &mut lines);
            crate::editor::gizmo::world_lines(
                &mut state.gizmo_strokes,
                &lines,
                &camera,
                screen,
                tints.of(pick::Marker::Audio { playing: false }),
                ppp,
            );
        }
        // A selected light's reach: its range, its cone, its direction.
        for &entity in state.selection.entities() {
            let (Some(light), Some(model)) = (
                world.get::<Light>(entity).map(|light| *light),
                world.get::<WorldTransform>(entity).map(|world| world.0),
            ) else {
                continue;
            };
            let depth = (model.w_axis.truncate() - camera.position).dot(forward);
            let per_point =
                2.0 * depth.max(camera.near) * (camera.fov_y * 0.5).tan() / screen.height();
            lines.clear();
            crate::editor::gizmo::light_lines(&light, model, LENGTH * per_point, &mut lines);
            crate::editor::gizmo::world_lines(
                &mut state.gizmo_strokes,
                &lines,
                &camera,
                screen,
                tints.of(pick::Marker::Light(pick::LightKind::Point)),
                ppp,
            );
        }
    }
    let placed = primary
        .zip(camera)
        .and_then(|(primary, camera)| Some((primary, camera, pivot(world, primary, &targets)?)));
    let Some((primary, camera, pivot)) = placed else {
        state.gizmo_drag = None;
        return None;
    };
    let Some(handles) = Gizmo::new(&camera, screen, pivot, state.gizmo_space) else {
        state.gizmo_drag = None;
        return None;
    };
    let ray = |pos: Vec2| {
        let ndc = (pos - screen.min) / screen.size() * 2.0 - Vec2::splat(1.0);
        pick::ray(&camera, screen.aspect_ratio(), ndc)
    };

    let mut readout = None;
    match state.gizmo_drag.take() {
        Some((dragged, drag)) if dragged == primary => {
            // Lit through the frame that lets go too, which is the frame a
            // click would otherwise land on whatever is behind the handle.
            state.gizmo_hot = Some(drag.handle);
            if let Some(pos) = pointer.pos.filter(|_| pointer.down) {
                let snap = state.snap_step(pointer.command);
                for (target, moved) in drag.update(ray(pos), snap) {
                    state.edit(target, crate::scene::registry::TRANSFORM, moved.to_value());
                }
                if let Some(sweep) = drag.sweep(ray(pos), snap) {
                    handles.sweep(sweep, ppp, &mut state.gizmo_strokes);
                }
                readout = drag.readout(ray(pos), snap);
                state.gizmo_drag = Some((dragged, drag));
            }
        }
        _ => {
            if let Some(pos) = pointer.on_scene() {
                state.gizmo_hot = handles.hit(state.gizmo_mode, pos);
                if pointer.pressed()
                    && let Some(handle) = state.gizmo_hot
                {
                    state.gizmo_drag =
                        Drag::begin(&handles, state.gizmo_mode, handle, ray(pos), targets)
                            .map(|drag| (primary, drag));
                }
            }
        }
    }
    handles.strokes(
        state.gizmo_mode,
        state.gizmo_hot,
        state.gizmo_drag.is_some(),
        ppp,
        &mut state.gizmo_strokes,
    );
    readout
}

/// What the outline pass is drawn round: every mesh selected or under a
/// selected entity — so a model selected by its root shows whole — and the
/// hovered mesh, unless it is already among them.
fn outline(world: &World, state: &mut EditorState) {
    state.outline.clear();
    let hierarchy = world.get_resource::<Hierarchy>();
    let animation = world.get_resource::<crate::scene::animation::Animation>();
    let item = |entity: Entity, selected: bool| {
        if pick::is_hidden(world, entity) {
            return None;
        }
        // Round the pose, as the frame draws it, not the bind pose.
        let mesh = animation
            .as_ref()
            .and_then(|animation| animation.drawn_mesh(entity))
            .or_else(|| world.get::<MeshHandle>(entity).map(|mesh| *mesh))?;
        let model = world.get::<WorldTransform>(entity)?.0;
        Some(OutlineItem {
            mesh,
            model,
            selected,
        })
    };
    let mut seen = Vec::new();
    let mut stack: Vec<Entity> = state.selection.entities().to_vec();
    while let Some(entity) = stack.pop() {
        if seen.contains(&entity) || !world.is_alive(entity) {
            continue;
        }
        seen.push(entity);
        state.outline.extend(item(entity, true));
        if let Some(hierarchy) = &hierarchy {
            stack.extend_from_slice(hierarchy.children_of(entity));
        }
    }
    if let Some(hovered) = state.hovered
        && !seen.contains(&hovered)
    {
        state.outline.extend(item(hovered, false));
    }
}

/// What a drag of the selection moves: each selected entity with a transform,
/// except one under another that is selected — that one already moves with
/// it, through the hierarchy, and moving it as well would move it twice.
fn targets(world: &World, selection: &[Entity]) -> Vec<Target> {
    let selected_above = |entity: Entity| {
        let mut cursor = entity;
        // Bounded: a cycle the hierarchy has not broken yet would otherwise spin.
        for _ in 0..4096 {
            match world.get::<Parent>(cursor).map(|parent| parent.get()) {
                Some(parent) if selection.contains(&parent) => return true,
                Some(parent) => cursor = parent,
                None => return false,
            }
        }
        false
    };
    selection
        .iter()
        .filter(|&&entity| world.is_alive(entity) && !selected_above(entity))
        .filter_map(|&entity| {
            Some(Target {
                entity,
                local: *world.get::<LocalTransform>(entity)?,
                world: world.get::<WorldTransform>(entity)?.0,
                parent: crate::scene::parent_world_matrix(world, entity),
            })
        })
        .collect()
}

/// Where the gizmo stands: at the centre of `targets`, turned as `primary`
/// is — or as the first target is, when the primary is not one of them.
fn pivot(world: &World, primary: Entity, targets: &[Target]) -> Option<Mat4> {
    let first = targets.first()?;
    let centre = targets
        .iter()
        .map(|target| target.world.w_axis.truncate())
        .sum::<Vec3>()
        / targets.len() as f32;
    let turned = world
        .get::<WorldTransform>(primary)
        .map_or(first.world, |world| world.0);
    let (_, rotation, _) = turned.to_scale_rotation_translation();
    Some(Mat4::from_rotation_translation(rotation, centre))
}

/// A drag on the scene that did not start on a handle draws a rectangle, and
/// letting go selects what stands inside it. Returns the rectangle while it
/// is being drawn.
fn marquee(world: &World, state: &mut EditorState, pointer: &Pointer) -> Option<flat::Rect> {
    // A press on a handle is the gizmo's, which has already taken it.
    if pointer.pressed()
        && state.gizmo_drag.is_none()
        && state.gizmo_hot.is_none()
        && let Some(pos) = pointer.on_scene()
    {
        state.marquee = Some(pos);
    }
    let (Some(from), Some(to)) = (state.marquee, pointer.pos) else {
        return None;
    };
    let rect = flat::Rect {
        min: from.min(to),
        max: from.max(to),
    };
    // Short of this it is a click, which `select_on_click` answers.
    let drawn = rect.width().max(rect.height()) > 4.0;
    if pointer.down {
        return drawn.then_some(rect);
    }
    state.marquee = None;
    let camera = world.get_resource::<Camera>().map(|camera| *camera)?;
    if !drawn {
        return None;
    }
    let screen = pointer.screen;
    let view_proj = camera.view_projection(screen.aspect_ratio());
    let forward = (camera.target - camera.position).normalize();
    // By where each entity stands, not by any part of it: a floor reaching
    // under every rectangle would otherwise join every selection.
    let mut inside = Vec::new();
    world
        .query::<&WorldTransform>()
        .for_each(|entity, transform| {
            let at = transform.translation();
            if (at - camera.position).dot(forward) > camera.near
                && rect.contains(pick::to_screen(view_proj, screen, at))
            {
                inside.push(entity);
            }
        });
    inside.retain(|&entity| !pick::is_locked(world, entity) && !pick::is_hidden(world, entity));
    inside.sort_by_key(|entity| entity.index());
    if !pointer.command {
        state.selection.clear();
    }
    for entity in inside {
        if !state.selection.contains(entity) {
            state.selection.toggle(entity);
        }
    }
    None
}

/// Select what a plain click on the scene lands on, or nothing when it lands
/// on nothing; with Ctrl, add or remove it instead.
fn select_on_click(world: &World, state: &mut EditorState, pointer: &Pointer) {
    let Some(pos) = pointer.click() else {
        return;
    };
    if state.gizmo_hot.is_some() {
        return;
    }
    let Some(camera) = world.get_resource::<Camera>().map(|camera| *camera) else {
        return;
    };
    match (
        pick::pick_at(world, &camera, pointer.screen, pos),
        pointer.command,
    ) {
        (Some(entity), true) => state.selection.toggle(entity),
        (Some(entity), false) => state.selection.set(entity),
        (None, true) => {}
        (None, false) => state.selection.clear(),
    }
}

/// The topmost UI element under `pos`, a point, that is not locked: what a
/// click in UI mode selects. Any element counts, raycast target or not — the
/// editor picks what is drawn, not what the game would hit.
fn ui_at(world: &World, layout: &crate::ui::Layout, pos: Vec2, ppp: f32) -> Option<usize> {
    let at = [pos.x * ppp, pos.y * ppp];
    layout.elements().iter().rposition(|element| {
        crate::ui::layout::contains(element.rect, at)
            && !pick::is_locked(world, element.entity)
            && !pick::is_hidden(world, element.entity)
    })
}

/// UI mode's rect tool: an outline round the element under the pointer, the
/// tool on the selected one, and a drag of it — each frame of which posts the
/// transform it has reached as an edit, one undo step when the button comes
/// up. The 3D gizmo, hover and marquee stand down in UI mode.
fn rect_tool(world: &World, state: &mut EditorState, pointer: &Pointer) {
    use crate::editor::rect_tool::{self, Frame, RectDrag, SNAP};

    state.gizmo_strokes.clear();
    state.outline.clear();
    state.hovered = None;
    state.gizmo_drag = None;
    state.rect_hot = None;
    let Some(tree) = world.get_resource::<crate::ui::UiTree>() else {
        state.rect_drag = None;
        return;
    };
    let layout = &tree.layout;
    let ppp = pointer.pixels_per_point;
    let over = pointer.on_scene();
    let selected = state
        .selection
        .primary()
        .and_then(|entity| layout.index_of(entity));
    if state.rect_drag.is_none()
        && let Some(index) = over.and_then(|pos| ui_at(world, layout, pos, ppp))
        && Some(index) != selected
    {
        rect_tool::hovered(&mut state.gizmo_strokes, layout.elements()[index].rect, ppp);
    }
    let Some(index) = selected else {
        state.rect_drag = None;
        return;
    };
    let element = layout.elements()[index];
    let Some(transform) = world
        .get::<crate::ui::RectTransform>(element.entity)
        .map(|transform| *transform)
    else {
        state.rect_drag = None;
        return;
    };
    let frame = Frame::of(&element, &transform, ppp);
    let pixels = |pos: Vec2| pos * ppp;
    match state.rect_drag.take() {
        Some(drag) if drag.entity == element.entity => {
            state.rect_hot = Some(drag.grip);
            if let Some(pos) = pointer.pos.filter(|_| pointer.down) {
                let snap = (!pointer.command).then_some(SNAP * ppp);
                let (moved, guides) = drag.update(pixels(pos), snap);
                if moved != transform {
                    state.edit(
                        element.entity,
                        crate::scene::registry::RECT_TRANSFORM,
                        moved.to_value(),
                    );
                }
                let parent = layout.parent_rect(index);
                rect_tool::guides(&mut state.gizmo_strokes, &guides, parent, ppp);
                state.rect_drag = Some(drag);
            }
        }
        _ => {
            if let Some(pos) = over {
                state.rect_hot = frame.hit(pos);
                if pointer.pressed()
                    && let Some(grip) = state.rect_hot
                {
                    let parent = layout.parent_rect(index);
                    state.rect_drag = Some(RectDrag::begin(
                        grip,
                        transform,
                        &element,
                        parent,
                        pixels(pos),
                    ));
                }
            }
        }
    }
    frame.strokes(state.rect_hot, &mut state.gizmo_strokes, ppp);
}

/// [`select_on_click`] for UI mode: the topmost element under the click, or
/// nothing. A click on one of the rect tool's handles keeps the selection.
fn select_ui_on_click(world: &World, state: &mut EditorState, pointer: &Pointer) {
    use crate::editor::rect_tool::Grip;

    let Some(pos) = pointer.click() else {
        return;
    };
    if matches!(state.rect_hot, Some(Grip::Pivot | Grip::Edge { .. })) {
        return;
    }
    let Some(tree) = world.get_resource::<crate::ui::UiTree>() else {
        return;
    };
    let hit = ui_at(world, &tree.layout, pos, pointer.pixels_per_point)
        .map(|index| tree.layout.elements()[index].entity);
    match (hit, pointer.command) {
        (Some(entity), true) => state.selection.toggle(entity),
        (Some(entity), false) => state.selection.set(entity),
        (None, true) => {}
        (None, false) => state.selection.clear(),
    }
}
