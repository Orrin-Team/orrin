//! An animation graph on a canvas, as Unity's Animator window, Godot's
//! AnimationTree editor and Roblox Studio's Animation Graph Editor draw one:
//! each state a node, each transition a line with an arrow at its middle, the
//! parameters in a panel floating over the canvas, and whatever is selected
//! edited in a second one beside it.
//!
//! **The canvas.** A node is dragged to move it; the dot on its right edge is
//! dragged onto another node to join them, and an arrow is clicked to select
//! its transition. Two nodes stand left of the graph: Entry, whose dot is
//! dragged onto a state to make it the one the graph starts in, and Any State,
//! where a transition that fires from every state starts. The empty canvas
//! pans with a drag or the wheel and zooms with Cmd held; Fit frames every
//! node, as opening a graph does. Positions are the graph's own, saved with
//! it, so the layout is part of the file.
//!
//! **Edits are the panel's until saved.** The graph here is a copy; Save
//! writes the `.oanim`, the watcher hears it, and every animator running the
//! graph reads it again from the next frame, its parameters kept by name.
//! Renaming a state or a parameter renames every reference to it, because the
//! file names them by name.
//!
//! **Watching it run.** When the entity selected in the scene runs this graph,
//! each node shows how much of the pose it is and how far through its motion,
//! and the parameter values are the entity's own: editing one sets it on the
//! running graph, as Studio's do, rather than changing the file's default.
//!
//! **Previewing it.** Play in the toolbar runs this graph in edit mode
//! (`animation::Preview`) on the selected entity with an animator — whatever
//! that animator plays, which is left unedited — or, with none selected, on
//! the first in the scene whose animator names this graph. That entity is the
//! one watched while it plays, so a parameter dragged here takes its
//! transitions without entering play mode; Stop puts back what it played.

use std::cell::Cell;
use std::collections::HashMap;
use std::rc::Rc;

use glam::Vec2;
use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::menu::{DropdownMenu as _, PopupMenuItem};
use gpui_kit::component::{Disableable, Selectable, Sizable, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, AppContext as _, Bounds, Context, Entity, FontWeight, Hsla, InteractiveElement,
    IntoElement, MouseButton, MouseDownEvent, MouseMoveEvent, ParentElement, Pixels, Point,
    ScrollDelta, ScrollEvent, SharedString, StatefulInteractiveElement, Styled, Window, div, point,
    px, relative, size,
};
use orrin_core::asset_db::AssetDatabase;
use orrin_core::scene::animation::{
    AnimGraph, Animation, AnimationLibrary, BlendPoint, Condition, GraphLayer, GraphParameter,
    GraphState, GraphTransition, ParameterKind, Preview, Test,
};
use orrin_core::scene::{Animator, MeshHandle};
use orrin_registry::AssetId;

use super::inspector::widgets::{check, choice, number};
use super::inspector::{hinted, row};
use crate::theme;
use crate::workspace::Workspace;

/// A state's node, in the graph's units, which are points at zoom one.
const NODE: Vec2 = Vec2::new(168.0, 54.0);
/// Entry's and Any State's, which carry a word and nothing else.
const SYSTEM: Vec2 = Vec2::new(112.0, 34.0);
/// How far left of the leftmost state Entry and Any State stand.
const SYSTEM_GAP: f32 = 210.0;
/// How far below Entry Any State stands.
const ANY_DROP: f32 = 76.0;
/// The grid's spacing, in the graph's units.
const GRID: f32 = 24.0;
/// The floating panels' widths, and the margin they keep from the canvas edge.
const PARAMETERS_WIDTH: f32 = 236.0;
const PROPERTIES_WIDTH: f32 = 268.0;
const MARGIN: f32 = 8.0;

/// Entry's and Any State's fill: one colour for the two nodes that are the
/// graph's rather than the user's, so they read as a different kind of thing.
fn system_fill() -> Hsla {
    gpui_kit::hsla(350. / 360., 0.42, 0.30, 1.0)
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Pick {
    State(usize),
    Transition(usize),
    Any,
}

/// Where a line being drawn starts.
#[derive(Clone, Copy, PartialEq, Debug)]
enum From {
    State(usize),
    Any,
    Entry,
}

#[derive(Clone, Copy, Debug)]
enum CanvasDrag {
    Node {
        state: usize,
        start: Point<Pixels>,
        from: Vec2,
    },
    Pan {
        start: Point<Pixels>,
        from: Vec2,
    },
    Link(From),
}

pub struct GraphDoc {
    pub(crate) id: AssetId,
    name: SharedString,
    graph: AnimGraph,
    /// The graph as last saved, against which the copy is unsaved work.
    saved: AnimGraph,
    pan: Vec2,
    zoom: f32,
    selected: Option<Pick>,
    drag: Option<CanvasDrag>,
    /// Where the canvas was last painted, in window coordinates.
    bounds: Rc<Cell<Bounds<Pixels>>>,
    /// Whether the view frames every node the next time the canvas has a
    /// size: on opening, and on Fit.
    fit_pending: bool,
    parameters_open: bool,
    pointer: Point<Pixels>,
    /// The text fields of what is drawn, made when first drawn.
    fields: HashMap<String, Entity<InputState>>,
    error: Option<String>,
    /// The watched entity's state and the one it fades from, as last drawn,
    /// so the frame redraws the panel only when they move.
    pub(crate) live: Option<(String, Option<String>)>,
    /// The machine on the canvas: nought for the graph's own, else one past
    /// the index of its layer. A layer is edited by swapping its states,
    /// entry and transitions into the graph's own fields while it is shown
    /// (see [`GraphDoc::swap_layer`]), so every edit below is written once.
    layer: usize,
}

/// Open graph `id` for editing.
pub fn open(workspace: &mut Workspace, id: AssetId, name: SharedString) {
    if workspace.graph.as_ref().is_some_and(|doc| doc.id == id) {
        return;
    }
    let read = workspace
        .runtime
        .world
        .get_resource::<AssetDatabase>()
        .ok_or_else(|| "there is no project to read a graph from".to_owned())
        .and_then(|db| db.anim_graph(id));
    match read {
        Ok(graph) => {
            workspace.graph = Some(GraphDoc {
                id,
                name,
                saved: graph.clone(),
                graph,
                pan: Vec2::new(SYSTEM_GAP + 60.0, 80.0),
                zoom: 1.0,
                selected: None,
                drag: None,
                bounds: Rc::new(Cell::new(Bounds::default())),
                fit_pending: true,
                parameters_open: true,
                pointer: Point::default(),
                fields: HashMap::new(),
                error: None,
                live: None,
                layer: 0,
            });
        }
        Err(error) => tracing::warn!("could not open the animation graph: {error}"),
    }
}

impl GraphDoc {
    fn dirty(&self) -> bool {
        self.authored() != self.saved
    }

    /// Exchange the machine on the canvas with the graph's own: an
    /// involution, so calling it again puts both back.
    fn swap_layer(graph: &mut AnimGraph, layer: usize) {
        if layer == 0 {
            return;
        }
        let Some(machine) = graph.layers.get_mut(layer - 1) else {
            return;
        };
        std::mem::swap(&mut graph.states, &mut machine.states);
        std::mem::swap(&mut graph.entry, &mut machine.entry);
        std::mem::swap(&mut graph.transitions, &mut machine.transitions);
    }

    /// The graph as its file holds it, whichever machine is on the canvas.
    fn authored(&self) -> AnimGraph {
        let mut graph = self.graph.clone();
        Self::swap_layer(&mut graph, self.layer);
        graph
    }

    /// Put machine `layer` on the canvas.
    fn show_layer(&mut self, layer: usize) {
        if layer == self.layer || layer > self.graph.layers.len() {
            return;
        }
        Self::swap_layer(&mut self.graph, self.layer);
        self.layer = layer;
        Self::swap_layer(&mut self.graph, self.layer);
        self.select(None);
        self.fields.clear();
        self.fit_pending = true;
    }

    /// The name of the machine on the canvas.
    fn layer_name(&self) -> String {
        match self.layer {
            0 => "Base layer".to_owned(),
            layer => self.graph.layers[layer - 1].name.clone(),
        }
    }

    fn screen(&self, at: Vec2) -> Vec2 {
        at * self.zoom + self.pan
    }

    /// Entry's place: left of the leftmost state, level with the topmost.
    fn entry_position(&self) -> Vec2 {
        let (left, top) = self
            .graph
            .states
            .iter()
            .fold((f32::INFINITY, f32::INFINITY), |(left, top), state| {
                (left.min(state.position.x), top.min(state.position.y))
            });
        if left.is_finite() {
            Vec2::new(left - SYSTEM_GAP, top + (NODE.y - SYSTEM.y) * 0.5)
        } else {
            Vec2::new(-SYSTEM_GAP, 0.0)
        }
    }

    fn any_position(&self) -> Vec2 {
        self.entry_position() + Vec2::new(0.0, ANY_DROP)
    }

    /// Where `from`'s node is, and its size, in the graph's units.
    fn node(&self, from: From) -> (Vec2, Vec2) {
        match from {
            From::State(state) => (self.graph.states[state].position, NODE),
            From::Any => (self.any_position(), SYSTEM),
            From::Entry => (self.entry_position(), SYSTEM),
        }
    }

    /// The pointer, a window position, in the canvas's own.
    fn local(&self, pointer: Point<Pixels>) -> Vec2 {
        let origin = self.bounds.get().origin;
        Vec2::new(
            f32::from(pointer.x - origin.x),
            f32::from(pointer.y - origin.y),
        )
    }

    /// The state whose node is under `pointer`, a window position.
    fn state_at(&self, pointer: Point<Pixels>) -> Option<usize> {
        let at = self.local(pointer);
        self.graph.states.iter().position(|state| {
            let low = self.screen(state.position);
            let high = low + NODE * self.zoom;
            at.cmpge(low).all() && at.cmple(high).all()
        })
    }

    /// Pan and zoom so every node is in view and clear of the floating
    /// panels: beside the parameters or below them, whichever lets the graph
    /// be drawn larger.
    fn fit(&mut self) {
        let size = self.bounds.get().size;
        let canvas = Vec2::new(f32::from(size.width), f32::from(size.height));
        let mut low = self.entry_position();
        let mut high = self.any_position() + SYSTEM;
        for state in &self.graph.states {
            low = low.min(state.position);
            high = high.max(state.position + NODE);
        }
        let extent = (high - low).max(Vec2::splat(1.0));
        // The parameters panel's height: its header, and a row a parameter.
        let panel = if self.parameters_open {
            30.0 + 16.0 + 28.0 * self.graph.parameters.len().max(1) as f32
        } else {
            30.0
        };
        let toolbar = MARGIN * 2.0 + 30.0;
        let beside = (
            Vec2::new(PARAMETERS_WIDTH + MARGIN * 3.0, toolbar),
            canvas - Vec2::new(PARAMETERS_WIDTH + MARGIN * 6.0, toolbar + MARGIN * 3.0),
        );
        let below_top = toolbar.max(MARGIN * 2.0 + panel);
        let below = (
            Vec2::new(MARGIN * 3.0, below_top),
            canvas - Vec2::new(MARGIN * 6.0, below_top + MARGIN * 3.0),
        );
        let zoom = |room: Vec2| (room.max(Vec2::splat(1.0)) / extent).min_element();
        let (corner, room) = if zoom(below.1) >= zoom(beside.1) {
            below
        } else {
            beside
        };
        self.zoom = zoom(room).clamp(0.7, 1.25);
        let used = extent * self.zoom;
        self.pan = corner + (room - used).max(Vec2::ZERO) * 0.5 - low * self.zoom;
    }

    fn select(&mut self, pick: Option<Pick>) {
        if self.selected != pick {
            self.selected = pick;
            self.fields.retain(|key, _| key.starts_with("parameter"));
        }
    }

    fn unique_state(&self, stem: &str) -> String {
        (1..)
            .map(|n| match n {
                1 => stem.to_owned(),
                n => format!("{stem} {n}"),
            })
            .find(|name| self.graph.states.iter().all(|state| state.name != *name))
            .expect("an unbounded range finds one")
    }

    fn unique_parameter(&self, stem: &str) -> String {
        (1..)
            .map(|n| match n {
                1 => stem.to_owned(),
                n => format!("{stem}_{n}"),
            })
            .find(|name| self.graph.parameters.iter().all(|p| p.name != *name))
            .expect("an unbounded range finds one")
    }

    fn rename_state(&mut self, index: usize, name: String) {
        if name.is_empty() || self.graph.states.iter().any(|state| state.name == name) {
            return;
        }
        let old = std::mem::replace(&mut self.graph.states[index].name, name.clone());
        for transition in &mut self.graph.transitions {
            if transition.from == old {
                transition.from.clone_from(&name);
            }
            if transition.to == old {
                transition.to.clone_from(&name);
            }
        }
        if self.graph.entry == old {
            self.graph.entry = name;
        }
    }

    fn rename_parameter(&mut self, index: usize, name: String) {
        if name.is_empty() || self.graph.parameters.iter().any(|p| p.name == name) {
            return;
        }
        let old = std::mem::replace(&mut self.graph.parameters[index].name, name.clone());
        let rename = |text: &mut String| {
            if *text == old {
                text.clone_from(&name);
            }
        };
        // Every machine reads the parameters: the one on the canvas and each
        // layer's fields, which hold the base while a layer is shown.
        let graph = &mut self.graph;
        let machines = std::iter::once((&mut graph.states, &mut graph.transitions)).chain(
            graph
                .layers
                .iter_mut()
                .map(|layer| (&mut layer.states, &mut layer.transitions)),
        );
        for (states, transitions) in machines {
            for state in states.iter_mut() {
                rename(&mut state.blend_by);
                rename(&mut state.blend_y);
            }
            for condition in transitions
                .iter_mut()
                .flat_map(|transition| &mut transition.conditions)
            {
                rename(&mut condition.parameter);
            }
        }
        for layer in &mut self.graph.layers {
            rename(&mut layer.weight_by);
        }
    }

    fn remove_state(&mut self, index: usize) {
        let name = self.graph.states.remove(index).name;
        self.graph
            .transitions
            .retain(|transition| transition.from != name && transition.to != name);
        if self.graph.entry == name {
            self.graph.entry = self
                .graph
                .states
                .first()
                .map(|state| state.name.clone())
                .unwrap_or_default();
        }
        self.select(None);
    }

    fn link(&mut self, from: From, to: usize) {
        let to_name = self.graph.states[to].name.clone();
        let from_name = match from {
            From::Entry => {
                self.graph.entry = to_name;
                return;
            }
            From::State(from) if from == to => return,
            From::State(from) => self.graph.states[from].name.clone(),
            From::Any => String::new(),
        };
        if self
            .graph
            .transitions
            .iter()
            .any(|transition| transition.from == from_name && transition.to == to_name)
        {
            return;
        }
        self.graph.transitions.push(GraphTransition {
            from: from_name,
            to: to_name,
            duration: 0.25,
            has_exit_time: false,
            exit_time: 1.0,
            conditions: Vec::new(),
            interruptible: false,
        });
        let index = self.graph.transitions.len() - 1;
        self.select(Some(Pick::Transition(index)));
    }
}

/// The pointer moved during a drag of the canvas: the node, the view or the
/// line being drawn follows it.
pub fn drag_to(workspace: &mut Workspace, event: &MouseMoveEvent) -> bool {
    let Some(doc) = workspace.graph.as_mut() else {
        return false;
    };
    doc.pointer = event.position;
    let Some(drag) = doc.drag else {
        return false;
    };
    let travel = |start: Point<Pixels>| {
        Vec2::new(
            f32::from(event.position.x - start.x),
            f32::from(event.position.y - start.y),
        )
    };
    match drag {
        CanvasDrag::Node { state, start, from } => {
            if let Some(state) = doc.graph.states.get_mut(state) {
                state.position = (from + travel(start) / doc.zoom).round();
            }
        }
        CanvasDrag::Pan { start, from } => doc.pan = from + travel(start),
        CanvasDrag::Link(_) => {}
    }
    true
}

/// A button came up anywhere: a line being drawn lands on the node under it,
/// and every drag ends.
pub fn release(workspace: &mut Workspace) -> bool {
    let Some(doc) = workspace.graph.as_mut() else {
        return false;
    };
    let Some(drag) = doc.drag.take() else {
        return false;
    };
    if let CanvasDrag::Link(from) = drag
        && let Some(to) = doc.state_at(doc.pointer)
    {
        doc.link(from, to);
    }
    true
}

/// The graph running on the selected scene entity, when it runs this one.
struct Watched {
    entity: orrin_ecs::Entity,
    state: String,
    fading: Option<String>,
    parameters: Vec<f32>,
    /// Each state's share of the pose and how far through its motion.
    shares: Vec<(f32, f32)>,
}

/// The entity the panel shows running this graph: the one previewing it,
/// else the selected one whose animator names it.
fn watched(workspace: &Workspace, id: AssetId) -> Option<Watched> {
    let world = &workspace.runtime.world;
    let animation = world.get_resource::<Animation>()?;
    let entity = preview_of(workspace, id)
        .map(|preview| preview.entity)
        .or_else(|| {
            workspace
                .session
                .state
                .selection
                .entities()
                .iter()
                .copied()
                .find(|&entity| world.get::<Animator>(entity).is_some_and(|a| a.graph == id))
        })?;
    let run = animation.graph_run(entity)?;
    let machine = workspace.graph.as_ref().map_or(0, |doc| doc.layer) as u16;
    let states = run
        .graph
        .machines
        .get(usize::from(machine))
        .map_or(0, |machine| machine.states.len());
    Some(Watched {
        entity,
        state: run.state_name_in(machine).to_owned(),
        fading: (machine == 0)
            .then(|| run.fading_from().map(str::to_owned))
            .flatten(),
        parameters: run.parameters.clone(),
        shares: (0..states)
            .map(|state| run.share_in(machine, state))
            .collect(),
    })
}

/// Whether the watched graph moved since the panel last drew, which is when
/// the frame redraws it. While a game plays or a preview runs, a watched
/// node's bar moves every frame, so it is every frame.
///
/// A preview belongs to the graph on the canvas: once another is opened, or
/// its entity loses its animator, it is stopped here, so nothing plays that
/// the panel no longer shows.
pub fn live_moved(workspace: &mut Workspace) -> bool {
    let id = workspace.graph.as_ref().map(|doc| doc.id);
    let previewing = id.and_then(|id| preview_of(workspace, id));
    let world = &workspace.runtime.world;
    if previewing.is_none()
        && let Some(mut animation) = world.get_resource_mut::<Animation>()
        && animation.preview().is_some()
    {
        animation.stop_preview();
    }
    let Some(id) = id else {
        return false;
    };
    let now = watched(workspace, id);
    let playing = world.resource::<orrin_core::scene::Play>().is_live()
        || previewing.is_some_and(|preview| preview.playing);
    let doc = workspace.graph.as_mut().expect("checked above");
    let key = now.as_ref().map(|w| (w.state.clone(), w.fading.clone()));
    let moved = doc.live != key;
    doc.live = key;
    moved || (playing && now.is_some())
}

/// The preview of graph `id`, if one is running on an entity that still has
/// an animator.
fn preview_of(workspace: &Workspace, id: AssetId) -> Option<Preview> {
    let world = &workspace.runtime.world;
    world
        .get_resource::<Animation>()?
        .preview()
        .filter(|preview| preview.graph == id && world.get::<Animator>(preview.entity).is_some())
}

/// What Play previews graph `id` on: the selected entity with an animator,
/// whatever it plays, else the first in the scene whose animator names `id`.
fn preview_target(workspace: &Workspace, id: AssetId) -> Option<orrin_ecs::Entity> {
    let world = &workspace.runtime.world;
    let animated = |entity| {
        world.get::<Animator>(entity).is_some() && world.get::<MeshHandle>(entity).is_some()
    };
    if let Some(&entity) = workspace
        .session
        .state
        .selection
        .entities()
        .iter()
        .find(|&&entity| animated(entity))
    {
        return Some(entity);
    }
    let mut found = None;
    world.query::<&Animator>().for_each(|entity, animator| {
        if found.is_none() && animator.graph == id && animated(entity) {
            found = Some(entity);
        }
    });
    found
}

fn edit(workspace: &mut Workspace, change: impl FnOnce(&mut GraphDoc)) {
    if let Some(doc) = workspace.graph.as_mut() {
        change(doc);
    }
}

pub fn render(
    workspace: &mut Workspace,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let Some(doc) = workspace.graph.as_mut() else {
        return v_flex()
            .size_full()
            .items_center()
            .justify_center()
            .text_color(theme::faint())
            .child("Double-click an animation graph in Assets to edit it")
            .into_any_element();
    };
    if doc.fit_pending {
        if f32::from(doc.bounds.get().size.width) > 0.0 {
            doc.fit();
            doc.fit_pending = false;
        } else {
            // Its size is known once it has been painted.
            window.request_animation_frame();
        }
    }
    let id = doc.id;
    let live = watched(workspace, id);
    let canvas = canvas_view(workspace, live.as_ref(), cx);
    let parameters = parameters_panel(workspace, live.as_ref(), window, cx);
    let toolbar = toolbar(workspace, cx);
    let actions = actions(workspace, cx);
    let properties = properties_panel(workspace, window, cx);
    let doc = workspace.graph.as_ref().expect("checked above");
    let empty = doc.graph.states.is_empty().then(|| {
        v_flex()
            .absolute()
            .inset_0()
            .items_center()
            .justify_center()
            .gap_2()
            .text_color(theme::muted())
            .child("No states yet")
            .child(create_state_button("graph-create-empty", cx))
    });
    div()
        .relative()
        .size_full()
        .overflow_hidden()
        .child(canvas)
        .children(empty)
        .child(parameters)
        .child(toolbar)
        .child(actions)
        .children(properties)
        .into_any_element()
}

/// A floating surface over the canvas: one step off it, rounded, with a soft
/// shadow because it floats.
fn floating() -> gpui_kit::Div {
    div()
        .absolute()
        .bg(theme::chrome())
        .rounded(px(6.))
        .shadow_md()
}

fn create_state_button(key: &'static str, cx: &mut Context<Workspace>) -> Button {
    Button::new(key)
        .label("Create state")
        .icon(IconName::Plus)
        .xsmall()
        .on_click(cx.listener(|this, _, _, cx| {
            edit(this, |doc| {
                let name = doc.unique_state("State");
                // At the middle of the view, on the grid.
                let size = doc.bounds.get().size;
                let middle = Vec2::new(f32::from(size.width), f32::from(size.height)) * 0.5;
                let at = ((middle - doc.pan) / doc.zoom - NODE * 0.5) / GRID;
                doc.graph.states.push(GraphState {
                    name,
                    motion: vec![BlendPoint {
                        source: AssetId::NIL,
                        clip: String::new(),
                        threshold: 0.0,
                        threshold_y: 0.0,
                    }],
                    blend_by: String::new(),
                    blend_y: String::new(),
                    speed: 1.0,
                    looping: true,
                    position: at.round() * GRID,
                });
                if doc.graph.states.len() == 1 {
                    doc.graph.entry = doc.graph.states[0].name.clone();
                }
                let index = doc.graph.states.len() - 1;
                doc.select(Some(Pick::State(index)));
            });
            cx.notify();
        }))
}

/// The graph's name, the preview's transport and what makes a state, beside
/// the parameters.
fn toolbar(workspace: &Workspace, cx: &mut Context<Workspace>) -> AnyElement {
    let transport = transport(workspace, cx);
    let doc = workspace.graph.as_ref().expect("drawn with a graph open");
    let left = if doc.parameters_open {
        MARGIN * 2.0 + PARAMETERS_WIDTH
    } else {
        MARGIN
    };
    floating()
        .top(px(MARGIN))
        .left(px(left))
        .h(px(30.))
        .px_2()
        .flex()
        .items_center()
        .gap_2()
        .child(
            div()
                .text_color(theme::text())
                .font_weight(FontWeight::MEDIUM)
                .child(doc.name.clone()),
        )
        .when(doc.dirty(), |this| {
            this.child(
                div()
                    .text_size(px(11.))
                    .text_color(theme::faint())
                    .child("Unsaved"),
            )
        })
        .child(layer_menu(doc, cx))
        .child(create_state_button("graph-create-state", cx))
        .child(div().w(px(1.)).h(px(16.)).bg(theme::hairline()))
        .children(transport)
        .into_any_element()
}

/// Play or pause this graph on an animated entity without entering play
/// mode, and stop, which puts back what the entity played. Unavailable while
/// the game runs.
fn transport(workspace: &Workspace, cx: &mut Context<Workspace>) -> Vec<AnyElement> {
    let doc = workspace.graph.as_ref().expect("drawn with a graph open");
    let id = doc.id;
    let world = &workspace.runtime.world;
    let game = world.resource::<orrin_core::scene::Play>().is_live();
    let preview = preview_of(workspace, id);
    let playing = preview.is_some_and(|preview| preview.playing);
    let entity = preview
        .map(|preview| preview.entity)
        .or_else(|| preview_target(workspace, id));
    let tooltip: SharedString = match (game, entity, playing) {
        (true, _, _) => "Unavailable while the game plays".into(),
        (false, None, _) => "Select an object with an Animator to preview this graph on".into(),
        (false, Some(_), true) => "Pause the preview".into(),
        (false, Some(entity), false) => {
            let name = world
                .get::<orrin_core::scene::Name>(entity)
                .map_or_else(|| "the selected object".to_owned(), |name| name.0.clone());
            format!("Preview on {name}").into()
        }
    };
    let play = Button::new("graph-preview")
        .icon(if playing {
            IconName::Pause
        } else {
            IconName::Play
        })
        .ghost()
        .xsmall()
        .selected(playing)
        .disabled(game || entity.is_none())
        .tooltip(tooltip)
        .on_click(cx.listener(move |this, _, _, cx| {
            let Some(entity) = entity else {
                return;
            };
            if let Some(mut animation) = this.runtime.world.get_resource_mut::<Animation>() {
                animation.set_preview(entity, id, !playing);
            }
            cx.notify();
        }));
    let stop = preview.map(|_| {
        Button::new("graph-preview-stop")
            .icon(IconName::Square)
            .ghost()
            .xsmall()
            .tooltip("Stop, and put back what it played before")
            .on_click(cx.listener(|this, _, _, cx| {
                if let Some(mut animation) = this.runtime.world.get_resource_mut::<Animation>() {
                    animation.stop_preview();
                }
                cx.notify();
            }))
            .into_any_element()
    });
    std::iter::once(play.into_any_element())
        .chain(stop)
        .collect()
}

/// Which machine is on the canvas — the graph's own or one of its layers —
/// and Add layer.
fn layer_menu(doc: &GraphDoc, cx: &mut Context<Workspace>) -> AnyElement {
    let weak = cx.entity().downgrade();
    let mut names = vec!["Base layer".to_owned()];
    names.extend(doc.graph.layers.iter().map(|layer| layer.name.clone()));
    let shown = doc.layer;
    Button::new("graph-layers")
        .label(SharedString::from(doc.layer_name()))
        .icon(IconName::Layers)
        .ghost()
        .xsmall()
        .dropdown_caret(true)
        .dropdown_menu(move |mut menu, _, _| {
            for (layer, name) in names.iter().enumerate() {
                let weak = weak.clone();
                menu = menu.item(
                    PopupMenuItem::new(SharedString::from(name.clone()))
                        .checked(layer == shown)
                        .on_click(move |_, _, cx| {
                            let _ = weak.update(cx, |this, cx| {
                                edit(this, |doc| doc.show_layer(layer));
                                cx.notify();
                            });
                        }),
                );
            }
            let weak = weak.clone();
            menu.separator()
                .item(PopupMenuItem::new("Add layer").on_click(move |_, _, cx| {
                    let _ = weak.update(cx, |this, cx| {
                        edit(this, |doc| {
                            let name = (1..)
                                .map(|n| format!("Layer {n}"))
                                .find(|name| doc.graph.layers.iter().all(|l| l.name != *name))
                                .expect("an unbounded range finds one");
                            doc.graph.layers.push(GraphLayer {
                                name,
                                mask: String::new(),
                                weight: 1.0,
                                weight_by: String::new(),
                                states: Vec::new(),
                                entry: String::new(),
                                transitions: Vec::new(),
                            });
                            let layer = doc.graph.layers.len();
                            doc.show_layer(layer);
                        });
                        cx.notify();
                    });
                }))
        })
        .into_any_element()
}

/// The shown layer's own settings: what it covers and how much.
fn layer_rows(
    workspace: &mut Workspace,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> Vec<AnyElement> {
    let doc = workspace.graph.as_ref().expect("drawn with a graph open");
    let at = doc.layer - 1;
    let layer = doc.graph.layers[at].clone();
    let mut floats = vec![(SharedString::from("None"), String::new())];
    floats.extend(
        doc.graph
            .parameters
            .iter()
            .filter(|p| p.kind == ParameterKind::Float)
            .map(|p| (p.name.clone().into(), p.name.clone())),
    );
    vec![
        heading("Layer"),
        hinted(
            "Name",
            "What the layer is called in this graph",
            name_field(
                workspace,
                &format!("layer-{at}-name"),
                &layer.name,
                move |doc, typed| {
                    if !typed.is_empty() {
                        doc.graph.layers[at].name = typed;
                    }
                },
                window,
                cx,
            ),
        ),
        hinted(
            "Mask",
            "The joint whose subtree the layer overrides, as `spine` for an upper body; \
             empty for the whole skeleton",
            name_field(
                workspace,
                &format!("layer-{at}-mask"),
                &layer.mask,
                move |doc, typed| doc.graph.layers[at].mask = typed,
                window,
                cx,
            ),
        ),
        hinted(
            "Weight",
            "How much of the pose under the mask is this layer's",
            number(
                "graph-layer-weight",
                layer.weight,
                0.01,
                (0.0, 1.0),
                None,
                move |workspace, value| {
                    edit(workspace, |doc| doc.graph.layers[at].weight = value);
                },
                cx,
            ),
        ),
        hinted(
            "Weighted by",
            "A float parameter the weight is multiplied by, so a script can bring the \
             layer in and out",
            pick_name(
                "layer-weight-by",
                &layer.weight_by,
                floats,
                move |doc, name| doc.graph.layers[at].weight_by = name,
                cx,
            ),
        ),
        h_flex()
            .pt_3()
            .child(div().flex_1())
            .child(
                Button::new("graph-layer-remove")
                    .label("Delete layer")
                    .xsmall()
                    .ghost()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        edit(this, |doc| {
                            doc.show_layer(0);
                            doc.graph.layers.remove(at);
                        });
                        cx.notify();
                    })),
            )
            .into_any_element(),
    ]
}

/// Fit, Revert and Save, at the top right.
fn actions(workspace: &Workspace, cx: &mut Context<Workspace>) -> AnyElement {
    let doc = workspace.graph.as_ref().expect("drawn with a graph open");
    let dirty = doc.dirty();
    let right = if doc.selected.is_some() || doc.layer > 0 {
        MARGIN * 2.0 + PROPERTIES_WIDTH
    } else {
        MARGIN
    };
    floating()
        .top(px(MARGIN))
        .right(px(right))
        .h(px(30.))
        .px_1()
        .flex()
        .items_center()
        .gap_1()
        .children(doc.error.clone().map(|error| {
            div()
                .max_w(px(240.))
                .truncate()
                .text_color(theme::danger())
                .child(SharedString::from(error))
        }))
        .child(
            Button::new("graph-fit")
                .icon(IconName::Frame)
                .ghost()
                .xsmall()
                .tooltip("Frame every node")
                .on_click(cx.listener(|this, _, _, cx| {
                    edit(this, |doc| doc.fit());
                    cx.notify();
                })),
        )
        .child(
            Button::new("graph-revert")
                .label("Revert")
                .ghost()
                .xsmall()
                .disabled(!dirty)
                .on_click(cx.listener(|this, _, _, cx| {
                    edit(this, |doc| {
                        doc.graph = doc.saved.clone();
                        doc.layer = 0;
                        doc.select(None);
                        doc.fields.clear();
                    });
                    cx.notify();
                })),
        )
        .child(
            Button::new("graph-save")
                .label("Save")
                .xsmall()
                .when(dirty, |button| button.primary())
                .disabled(!dirty)
                .on_click(cx.listener(|this, _, _, cx| {
                    save(this);
                    cx.notify();
                })),
        )
        .into_any_element()
}

/// Write the graph's file. Every animator running it reads it again.
pub fn save(workspace: &mut Workspace) {
    let Some(doc) = workspace.graph.as_mut() else {
        return;
    };
    let written = workspace
        .runtime
        .world
        .get_resource_mut::<AssetDatabase>()
        .ok_or_else(|| "there is no project to write the graph into".to_owned())
        .and_then(|mut db| db.write_anim_graph(doc.id, &doc.authored()));
    match written {
        Ok(()) => {
            doc.saved = doc.authored();
            doc.error = None;
        }
        Err(error) => doc.error = Some(error),
    }
}

/// Where the line between the centres of two nodes leaves the first's edge.
fn edge(centre: Vec2, toward: Vec2, half: Vec2) -> Vec2 {
    let d = toward - centre;
    if d.length_squared() < 1e-6 {
        return centre;
    }
    let scale = (half.x / d.x.abs().max(1e-6)).min(half.y / d.y.abs().max(1e-6));
    centre + d * scale.min(1.0)
}

fn canvas_view(
    workspace: &Workspace,
    live: Option<&Watched>,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let doc = workspace.graph.as_ref().expect("drawn with a graph open");
    let centre_of = |from: From| {
        let (at, size) = doc.node(from);
        doc.screen(at + size * 0.5)
    };
    let half_of = |from: From| doc.node(from).1 * doc.zoom * 0.5;
    let index_of = |name: &str| doc.graph.states.iter().position(|s| s.name == name);

    // Each line's ends, nudged aside when its reverse also exists so the two
    // do not draw over each other.
    let mut lines: Vec<(Option<usize>, Vec2, Vec2, Hsla)> = Vec::new();
    for (index, transition) in doc.graph.transitions.iter().enumerate() {
        let from = if transition.from.is_empty() {
            From::Any
        } else {
            match index_of(&transition.from) {
                Some(from) => From::State(from),
                None => continue,
            }
        };
        let Some(to) = index_of(&transition.to) else {
            continue;
        };
        if from == From::State(to) {
            continue;
        }
        let (a, b) = (centre_of(from), centre_of(From::State(to)));
        let reverse = doc
            .graph
            .transitions
            .iter()
            .any(|other| other.from == transition.to && other.to == transition.from);
        let side = (b - a).perp().normalize_or_zero() * if reverse { 7.0 } else { 0.0 };
        let start = edge(a, b, half_of(from)) + side;
        let end = edge(b, a, half_of(From::State(to))) + side;
        let colour = if doc.selected == Some(Pick::Transition(index)) {
            theme::accent()
        } else {
            theme::muted()
        };
        lines.push((Some(index), start, end, colour));
    }
    if let Some(entry) = index_of(&doc.graph.entry) {
        let (a, b) = (centre_of(From::Entry), centre_of(From::State(entry)));
        lines.push((
            None,
            edge(a, b, half_of(From::Entry)),
            edge(b, a, half_of(From::State(entry))),
            theme::muted(),
        ));
    }
    let link = match doc.drag {
        Some(CanvasDrag::Link(from)) => Some((centre_of(from), doc.local(doc.pointer))),
        _ => None,
    };

    let painted = lines.clone();
    let (bounds_cell, pan, zoom) = (doc.bounds.clone(), doc.pan, doc.zoom);
    let painter = gpui_kit::canvas(
        |_, _, _| {},
        move |bounds, _, window, _| {
            bounds_cell.set(bounds);
            let at = |v: Vec2| bounds.origin + point(px(v.x), px(v.y));
            // The grid: a dot where the lines would cross, fainter as the
            // view zooms out so it never becomes a texture.
            let step = GRID * zoom;
            if step >= 8.0 {
                let width = f32::from(bounds.size.width);
                let height = f32::from(bounds.size.height);
                let dot = theme::hairline();
                let mut y = pan.y.rem_euclid(step);
                while y < height {
                    let mut x = pan.x.rem_euclid(step);
                    while x < width {
                        window.paint_quad(gpui_kit::fill(
                            Bounds::new(at(Vec2::new(x, y)), size(px(1.5), px(1.5))),
                            dot,
                        ));
                        x += step;
                    }
                    y += step;
                }
            }
            let mut stroke = |a: Vec2, b: Vec2, colour: Hsla| {
                let mut path = gpui_kit::PathBuilder::stroke(px(1.25));
                path.move_to(at(a));
                path.line_to(at(b));
                if let Ok(path) = path.build() {
                    window.paint_path(path, colour);
                }
            };
            for &(_, start, end, colour) in &painted {
                stroke(start, end, colour);
            }
            if let Some((from, to)) = link {
                stroke(from, to, theme::accent());
            }
            // An arrowhead at each line's middle, pointing along it.
            for &(_, start, end, colour) in &painted {
                let along = (end - start).normalize_or_zero();
                let middle = (start + end) * 0.5;
                let (tip, back) = (middle + along * 6.0, middle - along * 6.0);
                let wing = along.perp() * 5.5;
                let mut path = gpui_kit::PathBuilder::fill();
                path.move_to(at(tip));
                path.line_to(at(back + wing));
                path.line_to(at(back - wing));
                path.line_to(at(tip));
                if let Ok(path) = path.build() {
                    window.paint_path(path, colour);
                }
            }
        },
    )
    .absolute()
    .size_full();

    // Type and padding scale with the view, as everything else on the canvas
    // does: a node's text fixed while its box shrinks is clipped by it.
    let z = doc.zoom;
    let title = px(12.5 * z);
    let small = px(11.0 * z);
    let mut nodes: Vec<AnyElement> = Vec::new();
    for (from, label, key) in [
        (From::Entry, "Entry", "graph-entry-node"),
        (From::Any, "Any State", "graph-any-node"),
    ] {
        let (at, node_size) = doc.node(from);
        let at = doc.screen(at);
        let selected = from == From::Any && doc.selected == Some(Pick::Any);
        nodes.push(
            div()
                .id(key)
                .group(key)
                .absolute()
                .left(px(at.x))
                .top(px(at.y))
                .w(px(node_size.x * doc.zoom))
                .h(px(node_size.y * doc.zoom))
                .flex()
                .items_center()
                .justify_center()
                .rounded(px(6.))
                .bg(system_fill())
                .border_1()
                .border_color(if selected {
                    theme::text()
                } else {
                    system_fill()
                })
                .text_color(theme::text())
                .text_size(title)
                .font_weight(FontWeight::MEDIUM)
                .child(label)
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                        if from == From::Any {
                            edit(this, |doc| doc.select(Some(Pick::Any)));
                        }
                        cx.stop_propagation();
                        cx.notify();
                    }),
                )
                .child(port(key, from, node_size.y * doc.zoom, cx))
                .into_any_element(),
        );
    }

    for (index, state) in doc.graph.states.iter().enumerate() {
        let at = doc.screen(state.position);
        let selected = doc.selected == Some(Pick::State(index));
        let (share, progress) = live
            .and_then(|w| w.shares.get(index).copied())
            .unwrap_or((0.0, 0.0));
        let active = live.is_some_and(|w| w.state == state.name);
        let kind = if state.motion.len() > 1 {
            "Blend"
        } else {
            "Clip"
        };
        let detail: SharedString = match state.motion.as_slice() {
            [] => "Nothing to play".into(),
            [only] if only.clip.is_empty() => "No clip".into(),
            [only] => only.clip.clone().into(),
            many if state.blend_y.is_empty() => {
                format!("{} clips by {}", many.len(), state.blend_by).into()
            }
            _ => format!("{} \u{d7} {}", state.blend_by, state.blend_y).into(),
        };
        let key = SharedString::from(format!("graph-state-{index}"));
        let body = match live {
            // How much of the pose it is, as a number and a bar that fills
            // with its progress, as Studio's nodes show their weight.
            Some(_) => h_flex()
                .gap_2()
                .items_center()
                .child(
                    div()
                        .w(px(30. * z))
                        .font_family(theme::MONO)
                        .text_size(small)
                        .text_color(if share > 0.0 {
                            theme::text()
                        } else {
                            theme::faint()
                        })
                        .child(SharedString::from(format!("{share:.2}"))),
                )
                .child(
                    div()
                        .flex_1()
                        .h(px(4. * z))
                        .rounded_full()
                        .bg(theme::pressed())
                        .child(
                            div()
                                .h_full()
                                .rounded_full()
                                .w(relative(if share > 0.0 { progress } else { 0.0 }))
                                .bg(theme::accent().opacity(0.35 + 0.65 * share)),
                        ),
                )
                .into_any_element(),
            None => div()
                .truncate()
                .text_size(small)
                .text_color(theme::muted())
                .child(detail)
                .into_any_element(),
        };
        nodes.push(
            div()
                .id(key.clone())
                .group(key.clone())
                .absolute()
                .left(px(at.x))
                .top(px(at.y))
                .w(px(NODE.x * z))
                .h(px(NODE.y * z))
                .px(px(10. * z))
                .flex()
                .flex_col()
                .justify_center()
                .gap(px(3. * z))
                .rounded(px(6.))
                .bg(if active {
                    theme::accent().opacity(0.16)
                } else {
                    theme::raised()
                })
                .border_1()
                .border_color(if selected {
                    theme::accent()
                } else {
                    theme::hairline()
                })
                .cursor_move()
                .child(
                    h_flex()
                        .gap_1()
                        .items_baseline()
                        .min_w_0()
                        .child(
                            div()
                                .truncate()
                                .text_size(title)
                                .text_color(theme::text())
                                .font_weight(FontWeight::SEMIBOLD)
                                .child(SharedString::from(state.name.clone())),
                        )
                        .child(
                            div()
                                .flex_none()
                                .text_size(small)
                                .text_color(theme::faint())
                                .child(kind),
                        ),
                )
                .child(body)
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |this, event: &MouseDownEvent, _, cx| {
                        edit(this, |doc| {
                            doc.select(Some(Pick::State(index)));
                            if let Some(state) = doc.graph.states.get(index) {
                                doc.drag = Some(CanvasDrag::Node {
                                    state: index,
                                    start: event.position,
                                    from: state.position,
                                });
                            }
                        });
                        cx.stop_propagation();
                        cx.notify();
                    }),
                )
                .child(port(&key, From::State(index), NODE.y * doc.zoom, cx))
                .into_any_element(),
        );
    }

    // Each arrowhead is its transition's handle: a hit area over the painted
    // triangle, a little larger than it.
    for &(index, start, end, _) in &lines {
        let Some(index) = index else {
            continue;
        };
        let middle = (start + end) * 0.5;
        nodes.push(
            div()
                .id(SharedString::from(format!("graph-arrow-{index}")))
                .absolute()
                .left(px(middle.x - 9.))
                .top(px(middle.y - 9.))
                .size(px(18.))
                .rounded_full()
                .cursor_pointer()
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                        edit(this, |doc| doc.select(Some(Pick::Transition(index))));
                        cx.stop_propagation();
                        cx.notify();
                    }),
                )
                .into_any_element(),
        );
    }

    div()
        .id("graph-canvas")
        .absolute()
        .inset_0()
        .bg(theme::surface())
        .on_mouse_down(
            MouseButton::Left,
            cx.listener(|this, event: &MouseDownEvent, _, cx| {
                edit(this, |doc| {
                    doc.select(None);
                    doc.drag = Some(CanvasDrag::Pan {
                        start: event.position,
                        from: doc.pan,
                    });
                });
                cx.notify();
            }),
        )
        .on_scroll(cx.listener(|this, event: &ScrollEvent, _, cx| {
            edit(this, |doc| {
                let delta = match event.delta {
                    ScrollDelta::Lines(lines) => Vec2::new(lines.x, lines.y) * 20.0,
                    ScrollDelta::Pixels(pixels) => {
                        Vec2::new(f32::from(pixels.x), f32::from(pixels.y))
                    }
                };
                if crate::keys::command(&event.modifiers) {
                    // About the pointer, so what is under it stays there.
                    let at = doc.local(event.position);
                    let zoom = (doc.zoom * (1.0 + delta.y * 0.005)).clamp(0.5, 2.0);
                    doc.pan = at - (at - doc.pan) * (zoom / doc.zoom);
                    doc.zoom = zoom;
                } else {
                    doc.pan += delta;
                }
            });
            cx.notify();
        }))
        .child(painter)
        .children(nodes)
        .into_any_element()
}

/// The dot on a node's right edge a line is drawn out of. Faint until the
/// node is hovered, so a graph at rest is its names and its arrows.
fn port(group: &str, from: From, height: f32, cx: &mut Context<Workspace>) -> AnyElement {
    let group = SharedString::from(group.to_owned());
    div()
        .id(SharedString::from(format!("{group}-port")))
        .absolute()
        .right(px(-5.))
        .top(px(height * 0.5 - 5.))
        .size(px(10.))
        .rounded_full()
        .bg(theme::muted())
        .border_2()
        .border_color(theme::surface())
        .cursor_crosshair()
        .group_hover(group, |style| style.bg(theme::accent()))
        .on_mouse_down(
            MouseButton::Left,
            cx.listener(move |this, event: &MouseDownEvent, _, cx| {
                edit(this, |doc| {
                    doc.pointer = event.position;
                    doc.drag = Some(CanvasDrag::Link(from));
                });
                cx.stop_propagation();
                cx.notify();
            }),
        )
        .into_any_element()
}

/// A text field over one name, applied when Enter is pressed or it loses
/// focus, made once while it is drawn.
fn name_field(
    workspace: &mut Workspace,
    key: &str,
    text: &str,
    apply: impl Fn(&mut GraphDoc, String) + 'static,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let doc = workspace.graph.as_mut().expect("drawn with a graph open");
    if let Some(field) = doc.fields.get(key) {
        return Input::new(field).xsmall().into_any_element();
    }
    let initial = text.to_owned();
    let field = cx.new(|cx| InputState::new(window, cx).default_value(initial));
    cx.subscribe(
        &field,
        move |this: &mut Workspace, field, event: &InputEvent, cx| {
            if !matches!(event, InputEvent::PressEnter { .. } | InputEvent::Blur) {
                return;
            }
            let typed = field.read(cx).value().trim().to_string();
            edit(this, |doc| apply(doc, typed));
            cx.notify();
        },
    )
    .detach();
    let doc = workspace.graph.as_mut().expect("drawn with a graph open");
    doc.fields.insert(key.to_owned(), field.clone());
    Input::new(&field).xsmall().into_any_element()
}

/// A dropdown of names, for a parameter, a state or a clip.
fn pick_name(
    key: &str,
    shown: &str,
    options: Vec<(SharedString, String)>,
    pick: impl Fn(&mut GraphDoc, String) + 'static,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let pick = Rc::new(pick);
    let weak = cx.entity().downgrade();
    let current = shown.to_owned();
    Button::new(SharedString::from(format!("graph-pick-{key}")))
        .label(if shown.is_empty() {
            SharedString::from("None")
        } else {
            SharedString::from(shown.to_owned())
        })
        .xsmall()
        .w_full()
        .dropdown_caret(true)
        .dropdown_menu(move |mut menu, _, _| {
            for (label, value) in &options {
                let (pick, weak, value) = (pick.clone(), weak.clone(), value.clone());
                menu = menu.item(
                    PopupMenuItem::new(label.clone())
                        .checked(*value == current)
                        .on_click(move |_, _, cx| {
                            let _ = weak.update(cx, |this, cx| {
                                edit(this, |doc| pick(doc, value.clone()));
                                cx.notify();
                            });
                        }),
                );
            }
            menu
        })
        .into_any_element()
}

fn heading(text: &str) -> AnyElement {
    div()
        .pt_2()
        .pb_1()
        .text_size(px(11.))
        .text_color(theme::faint())
        .child(SharedString::from(text.to_owned()))
        .into_any_element()
}

/// The parameters, floating over the canvas's top left: a name and a value a
/// row, the value the running graph's while one is watched.
fn parameters_panel(
    workspace: &mut Workspace,
    live: Option<&Watched>,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let doc = workspace.graph.as_ref().expect("drawn with a graph open");
    let open = doc.parameters_open;
    let parameters = doc.graph.parameters.clone();
    let max_height = (f32::from(doc.bounds.get().size.height) - MARGIN * 2.0).max(80.0);
    let watching = live.map(|w| (w.entity, w.parameters.clone()));
    let header = h_flex()
        .id("graph-parameters-header")
        .h(px(30.))
        .px_2()
        .gap_1()
        .items_center()
        .cursor_pointer()
        .child(
            gpui_kit::component::Icon::new(if open {
                IconName::ChevronDown
            } else {
                IconName::ChevronRight
            })
            .xsmall()
            .text_color(theme::muted()),
        )
        .child(
            div()
                .flex_1()
                .text_color(theme::text())
                .font_weight(FontWeight::MEDIUM)
                .child("Parameters"),
        )
        .on_click(cx.listener(|this, _, _, cx| {
            edit(this, |doc| doc.parameters_open = !doc.parameters_open);
            cx.notify();
        }))
        .child(add_parameter(cx));
    let mut panel = floating()
        .top(px(MARGIN))
        .left(px(MARGIN))
        .w(px(PARAMETERS_WIDTH))
        .max_h(px(max_height))
        .flex()
        .flex_col()
        .child(header);
    if !open {
        return panel.into_any_element();
    }
    let mut rows = Vec::new();
    for (index, parameter) in parameters.iter().enumerate() {
        let name = name_field(
            workspace,
            &format!("parameter-{index}"),
            &parameter.name,
            move |doc, typed| doc.rename_parameter(index, typed),
            window,
            cx,
        );
        let value = watching
            .as_ref()
            .and_then(|(_, values)| values.get(index).copied())
            .unwrap_or(parameter.default);
        let target = watching.as_ref().map(|(entity, _)| *entity);
        let parameter_name = parameter.name.clone();
        // While a graph is watched, a value is set on it; otherwise it is the
        // default the file starts every graph at.
        let set = move |workspace: &mut Workspace, value: f32| match target {
            Some(entity) => {
                if let Some(mut animation) = workspace.runtime.world.get_resource_mut::<Animation>()
                {
                    animation.set_parameter(entity, &parameter_name, value);
                }
            }
            None => edit(workspace, |doc| doc.graph.parameters[index].default = value),
        };
        let editor = match parameter.kind {
            ParameterKind::Float => number(
                &format!("graph-value-{index}"),
                value,
                0.01,
                (f32::MIN, f32::MAX),
                None,
                set,
                cx,
            ),
            ParameterKind::Bool | ParameterKind::Trigger => check(
                &format!("graph-value-{index}"),
                value != 0.0,
                move |workspace, on| set(workspace, f32::from(u8::from(on))),
                cx,
            ),
        };
        let remove = Button::new(SharedString::from(format!(
            "graph-parameter-remove-{index}"
        )))
        .icon(IconName::Close)
        .ghost()
        .xsmall()
        .tooltip("Remove the parameter")
        .on_click(cx.listener(move |this, _, _, cx| {
            edit(this, |doc| {
                doc.graph.parameters.remove(index);
                doc.fields.retain(|key, _| !key.starts_with("parameter"));
            });
            cx.notify();
        }));
        let kind = match parameter.kind {
            ParameterKind::Float => "Float",
            ParameterKind::Bool => "Bool",
            ParameterKind::Trigger => "Trigger",
        };
        rows.push(
            h_flex()
                .id(SharedString::from(format!("graph-parameter-row-{index}")))
                .group(SharedString::from(format!("graph-parameter-row-{index}")))
                .gap_1()
                .items_center()
                .child(div().w(px(96.)).flex_none().child(name))
                .child(div().flex_1().min_w_0().child(editor))
                .child(
                    div()
                        .w(px(20.))
                        .flex_none()
                        .invisible()
                        .group_hover(
                            SharedString::from(format!("graph-parameter-row-{index}")),
                            |style| style.visible(),
                        )
                        .child(remove),
                )
                .tooltip(move |window, cx| {
                    gpui_kit::component::tooltip::Tooltip::new(kind).build(window, cx)
                })
                .into_any_element(),
        );
    }
    if parameters.is_empty() {
        rows.push(
            div()
                .py_1()
                .text_size(px(11.))
                .text_color(theme::faint())
                .child("None yet. Add one with +")
                .into_any_element(),
        );
    }
    panel = panel.child(
        v_flex()
            .id("graph-parameters")
            .px_2()
            .pb_2()
            .gap_1()
            .overflow_y_scroll()
            .children(rows),
    );
    panel.into_any_element()
}

/// The + that adds a parameter, asking which kind.
fn add_parameter(cx: &mut Context<Workspace>) -> AnyElement {
    let weak = cx.entity().downgrade();
    Button::new("graph-add-parameter")
        .icon(IconName::Plus)
        .ghost()
        .xsmall()
        .dropdown_menu(move |mut menu, _, _| {
            for (label, kind, stem) in [
                ("Float", ParameterKind::Float, "speed"),
                ("Bool", ParameterKind::Bool, "grounded"),
                ("Trigger", ParameterKind::Trigger, "jump"),
            ] {
                let weak = weak.clone();
                menu = menu.item(PopupMenuItem::new(label).on_click(move |_, _, cx| {
                    let _ = weak.update(cx, |this, cx| {
                        edit(this, |doc| {
                            let name = doc.unique_parameter(stem);
                            doc.graph.parameters.push(GraphParameter {
                                name,
                                kind,
                                default: 0.0,
                            });
                            doc.parameters_open = true;
                        });
                        cx.notify();
                    });
                }));
            }
            menu
        })
        .into_any_element()
}

/// What is selected, floating at the canvas's right; nothing when nothing is.
fn properties_panel(
    workspace: &mut Workspace,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> Option<AnyElement> {
    let doc = workspace.graph.as_ref().expect("drawn with a graph open");
    let rows = match doc.selected {
        None if doc.layer > 0 => layer_rows(workspace, window, cx),
        None => return None,
        Some(pick) => match pick {
            Pick::State(index) if index < doc.graph.states.len() => {
                state_rows(workspace, index, window, cx)
            }
            Pick::Transition(index) if index < doc.graph.transitions.len() => {
                transition_rows(workspace, index, cx)
            }
            Pick::Any => vec![
                heading("Any State"),
                div()
                    .text_color(theme::muted())
                    .child(
                        "A transition drawn from here fires from whichever state the graph is \
                     in, as a reaction to a hit does. Drag its dot onto a state.",
                    )
                    .into_any_element(),
            ],
            _ => return None,
        },
    };
    let doc = workspace.graph.as_ref().expect("drawn with a graph open");
    let max_height = (f32::from(doc.bounds.get().size.height) - MARGIN * 2.0).max(80.0);
    Some(
        floating()
            .id("graph-properties")
            .top(px(MARGIN))
            .right(px(MARGIN))
            .w(px(PROPERTIES_WIDTH))
            .max_h(px(max_height))
            .overflow_y_scroll()
            .px_3()
            .pb_3()
            .child(v_flex().gap_1().children(rows))
            .into_any_element(),
    )
}

fn state_rows(
    workspace: &mut Workspace,
    index: usize,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> Vec<AnyElement> {
    let doc = workspace.graph.as_ref().expect("drawn with a graph open");
    let state = doc.graph.states[index].clone();
    let entry = doc.graph.entry == state.name;
    let floats: Vec<(SharedString, String)> = doc
        .graph
        .parameters
        .iter()
        .filter(|p| p.kind == ParameterKind::Float)
        .map(|p| (p.name.clone().into(), p.name.clone()))
        .collect();
    let world = &workspace.runtime.world;
    let clips: Vec<(SharedString, String)> = world
        .get_resource::<AnimationLibrary>()
        .map(|library| {
            let mut clips: Vec<_> = library
                .clip_sources()
                .flat_map(|(source, clips)| {
                    let asset = asset_name(world, source);
                    clips.iter().map(move |clip| {
                        (
                            SharedString::from(format!("{asset} / {}", clip.name)),
                            format!("{}\u{1f}{}", encode(source), clip.name),
                        )
                    })
                })
                .collect();
            clips.sort();
            clips
        })
        .unwrap_or_default();
    let shown: Vec<String> = state
        .motion
        .iter()
        .map(|motion| {
            if motion.clip.is_empty() {
                String::new()
            } else if motion.source.is_nil() {
                motion.clip.clone()
            } else {
                format!("{} / {}", asset_name(world, motion.source), motion.clip)
            }
        })
        .collect();
    let mut rows = vec![heading("State")];
    rows.push(hinted(
        "Name",
        "What transitions and scripts call it",
        name_field(
            workspace,
            &format!("state-{index}"),
            &state.name,
            move |doc, typed| doc.rename_state(index, typed),
            window,
            cx,
        ),
    ));
    rows.push(hinted(
        "Speed",
        "A multiple of its clips' own pace",
        number(
            "graph-state-speed",
            state.speed,
            0.01,
            (-10.0, 10.0),
            None,
            move |workspace, value| edit(workspace, |doc| doc.graph.states[index].speed = value),
            cx,
        ),
    ));
    rows.push(row(
        "Loop".into(),
        0,
        check(
            "graph-state-loop",
            state.looping,
            move |workspace, on| edit(workspace, |doc| doc.graph.states[index].looping = on),
            cx,
        ),
    ));
    if state.motion.len() > 1 {
        rows.push(hinted(
            "Blend by",
            "The float parameter that places the blend between its clips",
            pick_name(
                "blend-by",
                &state.blend_by,
                floats.clone(),
                move |doc, name| doc.graph.states[index].blend_by = name,
                cx,
            ),
        ));
        let mut second = vec![(SharedString::from("None"), String::new())];
        second.extend(floats);
        rows.push(hinted(
            "And by",
            "A second float parameter, which spreads the clips over a plane: the three \
             around the value play",
            pick_name(
                "blend-y",
                &state.blend_y,
                second,
                move |doc, name| doc.graph.states[index].blend_y = name,
                cx,
            ),
        ));
    }
    let plane = !state.blend_y.is_empty();
    rows.push(heading(if state.motion.len() > 1 {
        "Blend space"
    } else {
        "Clip"
    }));
    for (point, motion) in state.motion.iter().enumerate() {
        let picker = pick_name(
            &format!("clip-{point}"),
            &shown[point],
            clips.clone(),
            move |doc, chosen| {
                if let Some((source, clip)) = chosen.split_once('\u{1f}')
                    && let Some(source) = decode(source)
                {
                    let motion = &mut doc.graph.states[index].motion[point];
                    motion.source = source;
                    motion.clip = clip.to_owned();
                }
            },
            cx,
        );
        let remove = Button::new(SharedString::from(format!("graph-clip-remove-{point}")))
            .icon(IconName::Close)
            .ghost()
            .xsmall()
            .disabled(state.motion.len() == 1)
            .on_click(cx.listener(move |this, _, _, cx| {
                edit(this, |doc| {
                    doc.graph.states[index].motion.remove(point);
                });
                cx.notify();
            }));
        rows.push(
            h_flex()
                .gap_1()
                .child(div().flex_1().min_w_0().child(picker))
                .child(remove)
                .into_any_element(),
        );
        if state.motion.len() > 1 {
            let x = number(
                &format!("graph-threshold-{point}"),
                motion.threshold,
                0.01,
                (f32::MIN, f32::MAX),
                plane.then(|| theme::axis(0)),
                move |workspace, value| {
                    edit(workspace, |doc| {
                        doc.graph.states[index].motion[point].threshold = value;
                    });
                },
                cx,
            );
            let at = if plane {
                let y = number(
                    &format!("graph-threshold-y-{point}"),
                    motion.threshold_y,
                    0.01,
                    (f32::MIN, f32::MAX),
                    Some(theme::axis(1)),
                    move |workspace, value| {
                        edit(workspace, |doc| {
                            doc.graph.states[index].motion[point].threshold_y = value;
                        });
                    },
                    cx,
                );
                h_flex().gap_1().child(x).child(y).into_any_element()
            } else {
                x
            };
            rows.push(row("At".into(), 1, at));
        }
    }
    rows.push(
        Button::new("graph-add-clip")
            .label("Add clip")
            .icon(IconName::Plus)
            .ghost()
            .xsmall()
            .on_click(cx.listener(move |this, _, _, cx| {
                edit(this, |doc| {
                    let motion = &mut doc.graph.states[index].motion;
                    let next = motion.last().map_or(0.0, |point| point.threshold + 1.0);
                    let copy = motion.last().cloned();
                    motion.push(BlendPoint {
                        threshold: next,
                        ..copy.unwrap_or(BlendPoint {
                            source: AssetId::NIL,
                            clip: String::new(),
                            threshold: 0.0,
                            threshold_y: 0.0,
                        })
                    });
                });
                cx.notify();
            }))
            .into_any_element(),
    );
    rows.push(
        h_flex()
            .pt_3()
            .gap_1()
            .child(
                Button::new("graph-entry")
                    .label(if entry { "Entry state" } else { "Make entry" })
                    .xsmall()
                    .ghost()
                    .disabled(entry)
                    .on_click(cx.listener(move |this, _, _, cx| {
                        edit(this, |doc| {
                            doc.graph.entry = doc.graph.states[index].name.clone();
                        });
                        cx.notify();
                    })),
            )
            .child(div().flex_1())
            .child(
                Button::new("graph-state-remove")
                    .label("Delete state")
                    .xsmall()
                    .ghost()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        edit(this, |doc| doc.remove_state(index));
                        cx.notify();
                    })),
            )
            .into_any_element(),
    );
    rows
}

fn transition_rows(
    workspace: &mut Workspace,
    index: usize,
    cx: &mut Context<Workspace>,
) -> Vec<AnyElement> {
    let doc = workspace.graph.as_ref().expect("drawn with a graph open");
    let transition = doc.graph.transitions[index].clone();
    let parameters = doc.graph.parameters.clone();
    let from = if transition.from.is_empty() {
        "Any State".to_owned()
    } else {
        transition.from.clone()
    };
    let mut rows = vec![
        heading("Transition"),
        div()
            .pb_1()
            .text_color(theme::text())
            .font_weight(FontWeight::MEDIUM)
            .child(SharedString::from(format!("{from}  →  {}", transition.to)))
            .into_any_element(),
        hinted(
            "Duration",
            "Seconds the two states are crossfaded over",
            number(
                "graph-duration",
                transition.duration,
                0.01,
                (0.0, 10.0),
                None,
                move |workspace, value| {
                    edit(workspace, |doc| {
                        doc.graph.transitions[index].duration = value
                    });
                },
                cx,
            ),
        ),
        hinted(
            "Exit time",
            "Wait for the state it leaves to play this far, 1 being the end of its first \
             pass, as well as for the conditions",
            check(
                "graph-has-exit",
                transition.has_exit_time,
                move |workspace, on| {
                    edit(workspace, |doc| {
                        doc.graph.transitions[index].has_exit_time = on;
                    });
                },
                cx,
            ),
        ),
        hinted(
            "Interruptible",
            "May fire while a crossfade into the state it leaves is still running; the \
             pose fades on from where it was",
            check(
                "graph-interruptible",
                transition.interruptible,
                move |workspace, on| {
                    edit(workspace, |doc| {
                        doc.graph.transitions[index].interruptible = on;
                    });
                },
                cx,
            ),
        ),
    ];
    if transition.has_exit_time {
        rows.push(row(
            "At".into(),
            1,
            number(
                "graph-exit-time",
                transition.exit_time,
                0.01,
                (0.0, 100.0),
                None,
                move |workspace, value| {
                    edit(workspace, |doc| {
                        doc.graph.transitions[index].exit_time = value
                    });
                },
                cx,
            ),
        ));
    }
    rows.push(heading("When"));
    let names: Vec<(SharedString, String)> = parameters
        .iter()
        .map(|p| (p.name.clone().into(), p.name.clone()))
        .collect();
    for (at, condition) in transition.conditions.iter().enumerate() {
        let kind = parameters
            .iter()
            .find(|p| p.name == condition.parameter)
            .map(|p| p.kind);
        let tests: &[(Test, &'static str)] = match kind {
            Some(ParameterKind::Float) => &[(Test::Greater, ">"), (Test::Less, "<")],
            Some(ParameterKind::Bool) => &[(Test::True, "true"), (Test::False, "false")],
            Some(ParameterKind::Trigger) => &[(Test::True, "set")],
            None => &[],
        };
        let parameter = pick_name(
            &format!("condition-{at}"),
            &condition.parameter,
            names.clone(),
            move |doc, name| {
                let kind = doc
                    .graph
                    .parameters
                    .iter()
                    .find(|p| p.name == name)
                    .map(|p| p.kind);
                let condition = &mut doc.graph.transitions[index].conditions[at];
                condition.parameter = name;
                condition.test = match kind {
                    Some(ParameterKind::Float) => Test::Greater,
                    _ => Test::True,
                };
            },
            cx,
        );
        let remove = Button::new(SharedString::from(format!("graph-condition-remove-{at}")))
            .icon(IconName::Close)
            .ghost()
            .xsmall()
            .on_click(cx.listener(move |this, _, _, cx| {
                edit(this, |doc| {
                    doc.graph.transitions[index].conditions.remove(at);
                });
                cx.notify();
            }));
        let mut line = h_flex()
            .gap_1()
            .items_center()
            .child(div().w(px(84.)).flex_none().child(parameter));
        if !tests.is_empty() {
            line = line.child(choice(
                &format!("graph-test-{at}"),
                condition.test,
                tests,
                move |workspace, test| {
                    edit(workspace, |doc| {
                        doc.graph.transitions[index].conditions[at].test = test;
                    });
                },
                cx,
            ));
        }
        if kind == Some(ParameterKind::Float) {
            line = line.child(div().flex_1().min_w_0().child(number(
                &format!("graph-test-value-{at}"),
                condition.value,
                0.01,
                (f32::MIN, f32::MAX),
                None,
                move |workspace, value| {
                    edit(workspace, |doc| {
                        doc.graph.transitions[index].conditions[at].value = value;
                    });
                },
                cx,
            )));
        } else {
            line = line.child(div().flex_1());
        }
        rows.push(line.child(remove).into_any_element());
    }
    if transition.conditions.is_empty() {
        rows.push(
            div()
                .text_size(px(11.))
                .text_color(theme::faint())
                .child(if transition.has_exit_time {
                    "At its exit time"
                } else {
                    "At once: add a condition"
                })
                .into_any_element(),
        );
    }
    rows.push(
        h_flex()
            .pt_1()
            .gap_1()
            .child(
                Button::new("graph-add-condition")
                    .label("Add condition")
                    .icon(IconName::Plus)
                    .ghost()
                    .xsmall()
                    .disabled(parameters.is_empty())
                    .on_click(cx.listener(move |this, _, _, cx| {
                        edit(this, |doc| {
                            let Some(first) = doc.graph.parameters.first() else {
                                return;
                            };
                            let test = match first.kind {
                                ParameterKind::Float => Test::Greater,
                                _ => Test::True,
                            };
                            let parameter = first.name.clone();
                            doc.graph.transitions[index].conditions.push(Condition {
                                parameter,
                                test,
                                value: 0.0,
                            });
                        });
                        cx.notify();
                    })),
            )
            .child(div().flex_1())
            .child(
                Button::new("graph-transition-remove")
                    .label("Delete")
                    .xsmall()
                    .ghost()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        edit(this, |doc| {
                            doc.graph.transitions.remove(index);
                            doc.select(None);
                        });
                        cx.notify();
                    })),
            )
            .into_any_element(),
    );
    rows
}

/// An asset's name for a list: its file's, else the engine's own name for it.
fn asset_name(world: &orrin_ecs::World, id: AssetId) -> String {
    let label = super::inspector::asset_label(world, id);
    label.rsplit('/').next().unwrap_or(&label).to_owned()
}

fn encode(id: AssetId) -> String {
    id.to_bytes().iter().map(|b| format!("{b:02x}")).collect()
}

fn decode(text: &str) -> Option<AssetId> {
    let mut bytes = [0u8; 16];
    for (slot, pair) in bytes.iter_mut().zip(text.as_bytes().chunks(2)) {
        *slot = u8::from_str_radix(std::str::from_utf8(pair).ok()?, 16).ok()?;
    }
    (text.len() == 32).then(|| AssetId::from_bytes(bytes))
}
