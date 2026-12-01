//! Animation graphs: a state machine an `Animator` can run instead of its own
//! layers, saved as an `.oanim` asset.
//!
//! Each state plays one clip, or a blend space of several placed by one or
//! two parameters; transitions move between states when their conditions on
//! the graph's parameters hold, crossfading over a set time. It is Mecanim's
//! and Godot's `AnimationNodeStateMachine`, not Unreal's AnimGraph: nothing in
//! it produces a pose. Each frame the running graph comes down to weighted
//! samples — per machine, the state it is in and up to three it is leaving,
//! each up to three clips of a blend space — and those are layers, sampled and
//! blended by [`Pose`](super::Pose) as authored layers are, a graph layer's
//! inside an override group of its own. So a graph costs what the layers it
//! compiles to cost, and the evaluator, the bench behind it and the skin pass
//! do not know graphs exist. What that still rules out is additive poses,
//! which need a reference pose subtracted per clip rather than a blend.
//!
//! **States are named, and named by name.** A transition names the states it
//! joins and a condition the parameter it tests, so a file reads and diffs as
//! what it means; the editor renames the references with the state. A name
//! nothing declares is a warning naming the graph when it is compiled, and the
//! transition is dropped rather than guessed at.
//!
//! **What is authored and what runs.** [`AnimGraph`] is the file;
//! [`CompiledGraph`] the same with every name resolved to an index, made once
//! a load; [`GraphRun`] the runtime state per entity — the current state, its
//! phase, the one it is fading from, the parameters — which, like the pose,
//! is not saved and not in the play fork's snapshot.
//!
//! **Time is a phase.** A state's progress is its phase, one per pass through
//! its motion, and a blend space plays every clip at the one phase, so a walk
//! blended into a run keeps its feet in step: the phase advances by the
//! weighted average of the clips' lengths, as Unity's blend trees do. An exit
//! time is a phase too, `1.0` being the end of the first pass.
//!
//! **A blend space is a line or a plane.** Blended by one parameter, a state's
//! clips sit at thresholds on a line and the two either side of the value
//! play. Blended by two, they sit at points on a plane, triangulated (Delaunay)
//! when the graph is compiled, and the triangle the value falls in plays its
//! three clips by barycentric weight; outside every triangle, the nearest edge
//! of the hull plays its two. That is Godot's `AnimationNodeBlendSpace2D`, and
//! it keeps a 2D state to three clips, where Unity's gradient-band weighting
//! plays every clip a little.
//!
//! **Layers override what lies under their mask.** A graph's own states are
//! its base machine; each of its [`GraphLayer`]s is another machine over the
//! same parameters, limited to a joint's subtree, that replaces the base there
//! by its weight — an attack on the upper body over legs that keep walking.
//! Override rather than average, which is what the authored `Animator` layers
//! do: an average would put a layer at weight one only halfway over the
//! machine below it. Unity's override layers; additive layers are not here.
//!
//! **A crossfade can be interrupted.** A transition marked interruptible may
//! fire while a fade is running; the states being faded out keep fading from
//! the share each had when it began, so the pose moves on from where it was
//! rather than snapping. At most three states fade at once, the faintest
//! dropped first.

use std::sync::Arc;

use glam::Vec2;
use orrin_registry::{AssetId, Reflect};

use super::Clip;

/// A state machine as its file holds it.
#[derive(Clone, Debug, Default, PartialEq, Reflect)]
pub struct AnimGraph {
    pub parameters: Vec<GraphParameter>,
    pub states: Vec<GraphState>,
    /// The state the machine starts in. Empty, or a name no state has, is the
    /// first state.
    pub entry: String,
    /// Tried in order each frame, and the first whose conditions hold fires.
    pub transitions: Vec<GraphTransition>,
    /// Machines over the same parameters, each overriding the pose under its
    /// mask, in order: a later layer over an earlier one.
    #[reflect(default)]
    pub layers: Vec<GraphLayer>,
}

/// A state machine stacked over the graph's own.
#[derive(Clone, Debug, Default, PartialEq, Reflect)]
pub struct GraphLayer {
    pub name: String,
    /// The joint whose subtree the layer overrides; empty for the whole
    /// skeleton.
    #[reflect(default)]
    pub mask: String,
    /// How much of the pose under the mask is this layer's, nought to one.
    pub weight: f32,
    /// A float parameter the weight is multiplied by, clamped to nought to
    /// one, so a script can bring a layer in and out; empty for none.
    #[reflect(default)]
    pub weight_by: String,
    pub states: Vec<GraphState>,
    #[reflect(default)]
    pub entry: String,
    #[reflect(default)]
    pub transitions: Vec<GraphTransition>,
}

/// A value a script sets and the transitions test.
#[derive(Clone, Debug, PartialEq, Reflect)]
pub struct GraphParameter {
    pub name: String,
    pub kind: ParameterKind,
    /// The value it starts at: a float's, or a bool's as nought or one.
    pub default: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Reflect)]
pub enum ParameterKind {
    #[default]
    Float,
    Bool,
    /// A bool that resets itself once a transition testing it fires: a jump,
    /// a hit.
    Trigger,
}

/// One state: a clip, or a blend space over several.
#[derive(Clone, Debug, PartialEq, Reflect)]
pub struct GraphState {
    pub name: String,
    /// One point plays its clip. Several are a blend space along
    /// [`blend_by`](Self::blend_by), and across
    /// [`blend_y`](Self::blend_y) as well where it names a parameter.
    pub motion: Vec<BlendPoint>,
    /// The float parameter a blend space is placed by; unused with one point.
    #[reflect(default)]
    pub blend_by: String,
    /// A second float parameter, which makes the blend space a plane.
    #[reflect(default)]
    pub blend_y: String,
    pub speed: f32,
    pub looping: bool,
    /// Where the node is drawn on the editor's canvas, in its units.
    #[reflect(default)]
    pub position: Vec2,
}

/// One clip of a state, and where it sits in the state's blend space.
#[derive(Clone, Debug, PartialEq, Reflect)]
pub struct BlendPoint {
    pub source: AssetId,
    pub clip: String,
    #[reflect(default)]
    pub threshold: f32,
    /// Where it sits along [`GraphState::blend_y`].
    #[reflect(default)]
    pub threshold_y: f32,
}

/// A move from one state to another.
#[derive(Clone, Debug, PartialEq, Reflect)]
pub struct GraphTransition {
    /// The state it leaves, or empty for any state but its target: what a
    /// reaction to a hit does.
    pub from: String,
    pub to: String,
    /// Seconds the two states are crossfaded over.
    pub duration: f32,
    /// Whether it waits for the state it leaves to reach
    /// [`exit_time`](Self::exit_time), as well as for its conditions.
    pub has_exit_time: bool,
    pub exit_time: f32,
    /// All of them must hold.
    pub conditions: Vec<Condition>,
    /// Whether it may fire while a crossfade into its source is still
    /// running, rather than waiting for it to end.
    #[reflect(default)]
    pub interruptible: bool,
}

/// One test of one parameter.
#[derive(Clone, Debug, PartialEq, Reflect)]
pub struct Condition {
    pub parameter: String,
    pub test: Test,
    /// What `Greater` and `Less` compare against.
    #[reflect(default)]
    pub value: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Reflect)]
pub enum Test {
    #[default]
    Greater,
    Less,
    /// A bool that is set, or a trigger that was.
    True,
    False,
}

/// No state: what a transition from any state carries as its source.
const ANY: u16 = u16::MAX;
/// The most states fading out of one machine at once.
const FADING: usize = 3;

/// A graph with every name resolved, made once a load.
#[derive(Debug)]
pub struct CompiledGraph {
    pub parameters: Vec<(String, ParameterKind, f32)>,
    /// The base machine first, then each layer.
    pub machines: Vec<CompiledMachine>,
}

/// One state machine of a graph.
#[derive(Debug)]
pub struct CompiledMachine {
    pub name: String,
    /// The joint whose subtree it overrides, by name; empty for all of it.
    /// Resolved against each skeleton that plays it.
    pub mask: String,
    weight: f32,
    weight_by: Option<u16>,
    pub states: Vec<CompiledState>,
    pub entry: u16,
    transitions: Vec<CompiledTransition>,
}

#[derive(Debug)]
pub struct CompiledState {
    pub name: String,
    /// `(source, clip, place)`, a line's sorted along it.
    pub points: Vec<(AssetId, String, Vec2)>,
    blend: Blend,
    speed: f32,
    looping: bool,
}

#[derive(Debug)]
enum Blend {
    Single,
    Line(u16),
    /// Two parameters, the triangles over the points, and the edges of their
    /// hull — or, where the points are on a line, each point to the next.
    Plane {
        x: u16,
        y: u16,
        triangles: Vec<[u16; 3]>,
        hull: Vec<[u16; 2]>,
    },
}

#[derive(Debug)]
struct CompiledTransition {
    from: u16,
    to: u16,
    duration: f32,
    exit_time: Option<f32>,
    interruptible: bool,
    conditions: Vec<(u16, Test, f32)>,
}

impl CompiledGraph {
    /// Resolve every name in `graph`, warning by `name` about each it cannot.
    pub fn compile(graph: &AnimGraph, name: &str) -> Self {
        let parameter = |wanted: &str| {
            graph
                .parameters
                .iter()
                .position(|parameter| parameter.name == wanted)
                .map(|index| index as u16)
        };
        let mut machines = vec![compile_machine(
            &graph.states,
            &graph.entry,
            &graph.transitions,
            &parameter,
            name,
        )];
        for layer in &graph.layers {
            let mut machine = compile_machine(
                &layer.states,
                &layer.entry,
                &layer.transitions,
                &parameter,
                &format!("{name}, layer `{}`", layer.name),
            );
            machine.name.clone_from(&layer.name);
            machine.mask.clone_from(&layer.mask);
            machine.weight = layer.weight.clamp(0.0, 1.0);
            machine.weight_by = (!layer.weight_by.is_empty())
                .then(|| {
                    let found = parameter(&layer.weight_by);
                    if found.is_none() {
                        tracing::warn!(
                            "animation graph {name}: layer `{}` is weighted by `{}`, which is \
                             not one of its parameters",
                            layer.name,
                            layer.weight_by
                        );
                    }
                    found
                })
                .flatten();
            machines.push(machine);
        }
        Self {
            parameters: graph
                .parameters
                .iter()
                .map(|p| (p.name.clone(), p.kind, p.default))
                .collect(),
            machines,
        }
    }

    pub fn parameter(&self, name: &str) -> Option<usize> {
        self.parameters.iter().position(|(n, _, _)| n == name)
    }

    /// The base machine's states.
    pub fn states(&self) -> &[CompiledState] {
        &self.machines[0].states
    }
}

fn compile_machine(
    states: &[GraphState],
    entry: &str,
    transitions: &[GraphTransition],
    parameter: &impl Fn(&str) -> Option<u16>,
    name: &str,
) -> CompiledMachine {
    let state = |wanted: &str| {
        states
            .iter()
            .position(|state| state.name == wanted)
            .map(|index| index as u16)
    };
    let blend_parameter = |state: &GraphState, wanted: &str| {
        let found = parameter(wanted);
        if found.is_none() {
            tracing::warn!(
                "animation graph {name}: state `{}` blends by `{wanted}`, which is not one of its \
                 parameters; it plays its first clip",
                state.name,
            );
        }
        found
    };
    let compiled_states = states
        .iter()
        .map(|authored| {
            let mut points: Vec<_> = authored
                .motion
                .iter()
                .map(|point| {
                    (
                        point.source,
                        point.clip.clone(),
                        Vec2::new(point.threshold, point.threshold_y),
                    )
                })
                .collect();
            let plane = !authored.blend_y.is_empty();
            if !plane {
                points.sort_by(|a, b| a.2.x.total_cmp(&b.2.x));
            }
            let blend = if points.len() < 2 {
                Blend::Single
            } else if plane {
                match (
                    blend_parameter(authored, &authored.blend_by),
                    blend_parameter(authored, &authored.blend_y),
                ) {
                    (Some(x), Some(y)) => {
                        let places: Vec<Vec2> = points.iter().map(|point| point.2).collect();
                        let (triangles, hull) = triangulate(&places);
                        Blend::Plane {
                            x,
                            y,
                            triangles,
                            hull,
                        }
                    }
                    _ => Blend::Single,
                }
            } else {
                blend_parameter(authored, &authored.blend_by).map_or(Blend::Single, Blend::Line)
            };
            CompiledState {
                name: authored.name.clone(),
                points,
                blend,
                speed: authored.speed,
                looping: authored.looping,
            }
        })
        .collect();
    let compiled_transitions = transitions
        .iter()
        .filter_map(|transition| {
            let from = if transition.from.is_empty() {
                ANY
            } else {
                state(&transition.from)?
            };
            let Some(to) = state(&transition.to) else {
                tracing::warn!(
                    "animation graph {name}: a transition goes to `{}`, which is not a state; it \
                     is dropped",
                    transition.to
                );
                return None;
            };
            let conditions = transition
                .conditions
                .iter()
                .map(|condition| {
                    let index = parameter(&condition.parameter);
                    if index.is_none() {
                        tracing::warn!(
                            "animation graph {name}: a transition to `{}` tests `{}`, which is \
                             not a parameter; it is dropped",
                            transition.to,
                            condition.parameter
                        );
                    }
                    Some((index?, condition.test, condition.value))
                })
                .collect::<Option<Vec<_>>>()?;
            Some(CompiledTransition {
                from,
                to,
                duration: transition.duration.max(0.0),
                exit_time: transition.has_exit_time.then_some(transition.exit_time),
                interruptible: transition.interruptible,
                conditions,
            })
        })
        .collect();
    CompiledMachine {
        name: String::new(),
        mask: String::new(),
        weight: 1.0,
        weight_by: None,
        states: compiled_states,
        entry: state(entry).unwrap_or(0),
        transitions: compiled_transitions,
    }
}

/// The Delaunay triangles over `points` (Bowyer–Watson), and the edges of
/// their hull. Points all on one line have no triangles, and their "hull" is
/// each point to the next along the line.
fn triangulate(points: &[Vec2]) -> (Vec<[u16; 3]>, Vec<[u16; 2]>) {
    let n = points.len();
    let (min, max) = points.iter().fold(
        (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN)),
        |(lo, hi), p| (lo.min(*p), hi.max(*p)),
    );
    let span = (max - min).max_element().max(1e-3);
    let centre = (min + max) * 0.5;
    let mut all: Vec<Vec2> = points.to_vec();
    all.extend([
        centre + Vec2::new(-20.0, -10.0) * span,
        centre + Vec2::new(20.0, -10.0) * span,
        centre + Vec2::new(0.0, 20.0) * span,
    ]);
    let circumcircle = |t: [usize; 3]| {
        let (a, b, c) = (all[t[0]], all[t[1]], all[t[2]]);
        let d = 2.0 * (a.x * (b.y - c.y) + b.x * (c.y - a.y) + c.x * (a.y - b.y));
        if d.abs() < 1e-12 {
            return None;
        }
        let (a2, b2, c2) = (a.length_squared(), b.length_squared(), c.length_squared());
        let centre = Vec2::new(
            (a2 * (b.y - c.y) + b2 * (c.y - a.y) + c2 * (a.y - b.y)) / d,
            (a2 * (c.x - b.x) + b2 * (a.x - c.x) + c2 * (b.x - a.x)) / d,
        );
        Some((centre, centre.distance_squared(a)))
    };
    let mut triangles: Vec<[usize; 3]> = vec![[n, n + 1, n + 2]];
    for (index, &point) in points.iter().enumerate() {
        let (bad, good): (Vec<_>, Vec<_>) = triangles.into_iter().partition(|&t| {
            circumcircle(t)
                .is_some_and(|(centre, r2)| centre.distance_squared(point) < r2 * (1.0 - 1e-6))
        });
        triangles = good;
        let mut edges: Vec<[usize; 2]> = Vec::new();
        for t in &bad {
            for edge in [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]] {
                let shared = bad.iter().filter(|o| {
                    let has = |v| o.contains(&v);
                    has(edge[0]) && has(edge[1])
                });
                if shared.count() == 1 {
                    edges.push(edge);
                }
            }
        }
        for [a, b] in edges {
            triangles.push([a, b, index]);
        }
    }
    let area = |t: &[usize; 3]| {
        (all[t[1]] - all[t[0]])
            .perp_dot(all[t[2]] - all[t[0]])
            .abs()
    };
    let kept: Vec<[u16; 3]> = triangles
        .into_iter()
        .filter(|t| t.iter().all(|&v| v < n) && area(t) > 1e-6 * span * span)
        .map(|t| t.map(|v| v as u16))
        .collect();
    let hull = if kept.is_empty() {
        let mut order: Vec<usize> = (0..n).collect();
        let axis = (max - min).normalize_or(Vec2::X);
        order.sort_by(|&a, &b| points[a].dot(axis).total_cmp(&points[b].dot(axis)));
        order
            .windows(2)
            .map(|w| [w[0] as u16, w[1] as u16])
            .collect()
    } else {
        let mut edges = Vec::new();
        for t in &kept {
            for edge in [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]] {
                let count = kept
                    .iter()
                    .filter(|o| o.contains(&edge[0]) && o.contains(&edge[1]))
                    .count();
                if count == 1 {
                    edges.push(edge);
                }
            }
        }
        edges
    };
    (kept, hull)
}

/// Each blend point's share of `state` with `parameters`, as `(point, weight)`;
/// at most three have weight.
fn blend(state: &CompiledState, parameters: &[f32]) -> [(usize, f32); 3] {
    const ONE: [(usize, f32); 3] = [(0, 1.0), (0, 0.0), (0, 0.0)];
    let count = state.points.len();
    match &state.blend {
        Blend::Single => ONE,
        Blend::Line(by) => {
            let value = parameters[usize::from(*by)];
            let above = state.points.partition_point(|point| point.2.x <= value);
            if above == 0 {
                return ONE;
            }
            if above == count {
                return [(count - 1, 1.0), (0, 0.0), (0, 0.0)];
            }
            let (low, high) = (state.points[above - 1].2.x, state.points[above].2.x);
            let t = if high > low {
                (value - low) / (high - low)
            } else {
                0.0
            };
            [(above - 1, 1.0 - t), (above, t), (0, 0.0)]
        }
        Blend::Plane {
            x,
            y,
            triangles,
            hull,
        } => {
            let at = Vec2::new(parameters[usize::from(*x)], parameters[usize::from(*y)]);
            let place = |i: u16| state.points[usize::from(i)].2;
            for t in triangles {
                let (a, b, c) = (place(t[0]), place(t[1]), place(t[2]));
                let area = (b - a).perp_dot(c - a);
                let wb = (at - a).perp_dot(c - a) / area;
                let wc = (b - a).perp_dot(at - a) / area;
                let wa = 1.0 - wb - wc;
                if wa >= -1e-5 && wb >= -1e-5 && wc >= -1e-5 {
                    let clean = |w: f32| w.max(0.0);
                    let sum = clean(wa) + clean(wb) + clean(wc);
                    return [
                        (usize::from(t[0]), clean(wa) / sum),
                        (usize::from(t[1]), clean(wb) / sum),
                        (usize::from(t[2]), clean(wc) / sum),
                    ];
                }
            }
            let nearest = hull
                .iter()
                .map(|&[i, j]| {
                    let (a, b) = (place(i), place(j));
                    let along = b - a;
                    let t = if along.length_squared() > 0.0 {
                        ((at - a).dot(along) / along.length_squared()).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    (i, j, t, at.distance_squared(a + along * t))
                })
                .min_by(|a, b| a.3.total_cmp(&b.3));
            match nearest {
                Some((i, j, t, _)) => [(usize::from(i), 1.0 - t), (usize::from(j), t), (0, 0.0)],
                None => ONE,
            }
        }
    }
}

/// One clip a running graph plays this frame: what a layer would say.
#[derive(Clone, Copy, Debug)]
pub struct GraphSample {
    /// The machine it is in: nought for the base, then each layer.
    pub machine: u16,
    pub state: u16,
    /// Which of the state's blend points.
    pub point: u16,
    /// Seconds into the clip.
    pub time: f32,
    /// Its share of its machine's pose.
    pub weight: f32,
    /// Where the clip's playhead was before and after the last advance, in
    /// unwrapped seconds, as `events::crossed` and root motion read it.
    pub from: f32,
    pub to: f32,
    pub looping: bool,
}

impl GraphSample {
    /// The asset and the name of the clip it plays.
    pub fn clip<'a>(&self, graph: &'a CompiledGraph) -> (AssetId, &'a str) {
        let (source, clip, _) = &graph.machines[usize::from(self.machine)].states
            [usize::from(self.state)]
        .points[usize::from(self.point)];
        (*source, clip)
    }
}

/// A state a machine is in or fading out of.
#[derive(Clone, Copy, Debug)]
struct Active {
    state: u16,
    /// Passes through its motion, unwrapped, so an exit time past one waits
    /// for a later pass.
    phase: f32,
    /// The phase before the last advance.
    before: f32,
    /// For a state fading out, its share of the pose when the fade began.
    weight: f32,
}

impl Active {
    fn entered(state: u16) -> Self {
        Self {
            state,
            phase: 0.0,
            before: 0.0,
            weight: 1.0,
        }
    }
}

#[derive(Debug)]
struct MachineRun {
    current: Active,
    /// The states being faded out, each from the share it had.
    leaving: Vec<Active>,
    fade_elapsed: f32,
    fade_duration: f32,
    /// Whether the current state has not advanced since it was entered, so
    /// the next advance passes its first instant.
    fresh: bool,
    /// Whether the machine has advanced at all, so the first advance can say
    /// it entered the entry state.
    begun: bool,
}

impl MachineRun {
    /// How far the fade into the current state has come: one with none.
    fn fade(&self) -> f32 {
        if self.leaving.is_empty() || self.fade_duration <= 0.0 {
            1.0
        } else {
            (self.fade_elapsed / self.fade_duration).clamp(0.0, 1.0)
        }
    }
}

/// A graph running on one entity.
#[derive(Debug)]
pub struct GraphRun {
    pub graph: Arc<CompiledGraph>,
    pub parameters: Vec<f32>,
    machines: Vec<MachineRun>,
}

/// What one [`GraphRun::advance`] did, for whatever reacts to it: the events
/// and signals of `animation::events`. Each names its machine first.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Moved {
    /// `state` played from phase `from` to `to`; `start` when `from` is the
    /// instant it was entered.
    Played {
        machine: u16,
        state: u16,
        from: f32,
        to: f32,
        start: bool,
    },
    Entered(u16, u16),
    Exited(u16, u16),
    /// A state that does not loop reached the end of its motion.
    Finished(u16, u16),
}

impl GraphRun {
    pub fn new(graph: Arc<CompiledGraph>) -> Self {
        Self {
            parameters: graph.parameters.iter().map(|(_, _, d)| *d).collect(),
            machines: graph
                .machines
                .iter()
                .map(|machine| MachineRun {
                    current: Active::entered(machine.entry),
                    leaving: Vec::with_capacity(FADING + 1),
                    fade_elapsed: 0.0,
                    fade_duration: 0.0,
                    fresh: true,
                    begun: false,
                })
                .collect(),
            graph,
        }
    }

    fn state(&self, machine: u16, state: u16) -> Option<&CompiledState> {
        self.graph
            .machines
            .get(usize::from(machine))?
            .states
            .get(usize::from(state))
    }

    /// The base machine's state.
    pub fn state_name(&self) -> &str {
        self.state_name_in(0)
    }

    /// The state machine `machine` is in.
    pub fn state_name_in(&self, machine: u16) -> &str {
        self.machines
            .get(usize::from(machine))
            .and_then(|run| self.state(machine, run.current.state))
            .map_or("", |state| state.name.as_str())
    }

    /// Name of state `state` of machine `machine`.
    pub fn name_of(&self, machine: u16, state: u16) -> &str {
        self.state(machine, state)
            .map_or("", |state| state.name.as_str())
    }

    /// The base machine's phase in its current state.
    pub fn phase(&self) -> f32 {
        self.machines[0].current.phase
    }

    /// The state the base machine is fading out of most, while a fade runs.
    pub fn fading_from(&self) -> Option<&str> {
        let run = &self.machines[0];
        let leaving = run
            .leaving
            .iter()
            .max_by(|a, b| a.weight.total_cmp(&b.weight))?;
        Some(self.name_of(0, leaving.state))
    }

    /// How much of the base machine's pose `state` is this frame, and how far
    /// through a pass of its motion it is.
    pub fn share(&self, state: usize) -> (f32, f32) {
        self.share_in(0, state)
    }

    /// [`share`](Self::share) in machine `machine`.
    pub fn share_in(&self, machine: u16, state: usize) -> (f32, f32) {
        let Some(run) = self.machines.get(usize::from(machine)) else {
            return (0.0, 0.0);
        };
        let fraction = |phase: f32| {
            let looping = self.state(machine, state as u16).is_some_and(|s| s.looping);
            if looping {
                phase.rem_euclid(1.0)
            } else {
                phase.clamp(0.0, 1.0)
            }
        };
        let fade = run.fade();
        let mut weight = 0.0;
        let mut phase = None;
        if usize::from(run.current.state) == state {
            weight += fade;
            phase = Some(run.current.phase);
        }
        for leaving in &run.leaving {
            if usize::from(leaving.state) == state {
                weight += (1.0 - fade) * leaving.weight;
                phase.get_or_insert(leaving.phase);
            }
        }
        (weight, phase.map_or(0.0, fraction))
    }

    /// How much of the pose under its mask layer `machine` takes, its own
    /// weight times the parameter it is weighted by. The base is one.
    pub fn layer_weight(&self, machine: u16) -> f32 {
        let Some(compiled) = self.graph.machines.get(usize::from(machine)) else {
            return 0.0;
        };
        if machine == 0 {
            return 1.0;
        }
        let by = compiled
            .weight_by
            .map_or(1.0, |by| self.parameters[usize::from(by)].clamp(0.0, 1.0));
        compiled.weight * by
    }

    /// The clip that leads `state` at its blend now, `(source, clip)`: the
    /// one whose events a blend space fires.
    pub fn leading_clip(&self, machine: u16, state: u16) -> Option<(AssetId, &str)> {
        let state = self.state(machine, state)?;
        let shares = blend(state, &self.parameters);
        let (point, _) = shares.iter().copied().max_by(|a, b| a.1.total_cmp(&b.1))?;
        let (source, clip, _) = state.points.get(point)?;
        Some((*source, clip.as_str()))
    }

    /// Whether `state` loops.
    pub fn loops(&self, machine: u16, state: u16) -> bool {
        self.state(machine, state)
            .is_some_and(|state| state.looping)
    }

    /// How long one pass through `state`'s motion takes, at its blend now.
    fn length(
        &self,
        state: &CompiledState,
        duration: &impl Fn(AssetId, &str) -> Option<f32>,
    ) -> f32 {
        blend(state, &self.parameters)
            .iter()
            .filter(|(_, weight)| *weight > 0.0)
            .filter_map(|&(point, weight)| {
                let (source, clip, _) = state.points.get(point)?;
                Some(duration(*source, clip)? * weight)
            })
            .sum()
    }

    fn advance_phase(
        &self,
        state: &CompiledState,
        phase: f32,
        dt: f32,
        duration: &impl Fn(AssetId, &str) -> Option<f32>,
    ) -> f32 {
        let length = self.length(state, duration);
        if length <= 0.0 {
            return phase;
        }
        let next = phase + dt * state.speed / length;
        if state.looping {
            next
        } else {
            next.clamp(0.0, 1.0)
        }
    }

    /// Move every machine on by `dt`: phases, fades, and the first transition
    /// whose conditions hold, which consumes the triggers it tested. While a
    /// fade runs, only an interruptible transition is taken.
    pub fn advance(&mut self, dt: f32, duration: impl Fn(AssetId, &str) -> Option<f32>) {
        self.advance_reporting(dt, duration, &mut |_| {});
    }

    /// [`advance`](Self::advance), saying into `moved` what it did, in order.
    pub fn advance_reporting(
        &mut self,
        dt: f32,
        duration: impl Fn(AssetId, &str) -> Option<f32>,
        moved: &mut impl FnMut(Moved),
    ) {
        let graph = self.graph.clone();
        for (index, compiled) in graph.machines.iter().enumerate() {
            if compiled.states.is_empty() {
                continue;
            }
            let machine = index as u16;
            let mut run = std::mem::replace(
                &mut self.machines[index],
                MachineRun {
                    current: Active::entered(0),
                    leaving: Vec::new(),
                    fade_elapsed: 0.0,
                    fade_duration: 0.0,
                    fresh: false,
                    begun: true,
                },
            );
            self.advance_machine(machine, compiled, &mut run, dt, &duration, moved);
            self.machines[index] = run;
        }
    }

    fn advance_machine(
        &mut self,
        machine: u16,
        compiled: &CompiledMachine,
        run: &mut MachineRun,
        dt: f32,
        duration: &impl Fn(AssetId, &str) -> Option<f32>,
        moved: &mut impl FnMut(Moved),
    ) {
        if !run.begun {
            run.begun = true;
            moved(Moved::Entered(machine, run.current.state));
        }
        let state = &compiled.states[usize::from(run.current.state)];
        let from = run.current.phase;
        run.current.before = from;
        run.current.phase = self.advance_phase(state, from, dt, duration);
        moved(Moved::Played {
            machine,
            state: run.current.state,
            from,
            to: run.current.phase,
            start: std::mem::take(&mut run.fresh),
        });
        if !state.looping && from < 1.0 && run.current.phase >= 1.0 {
            moved(Moved::Finished(machine, run.current.state));
        }
        for leaving in &mut run.leaving {
            let state = &compiled.states[usize::from(leaving.state)];
            leaving.before = leaving.phase;
            leaving.phase = self.advance_phase(state, leaving.phase, dt, duration);
            moved(Moved::Played {
                machine,
                state: leaving.state,
                from: leaving.before,
                to: leaving.phase,
                start: false,
            });
        }
        run.fade_elapsed += dt;
        if run.fade_elapsed >= run.fade_duration {
            run.leaving.clear();
        }

        let fading = !run.leaving.is_empty();
        let current = run.current;
        let parameters = &self.parameters;
        let fired = compiled.transitions.iter().find(|transition| {
            (!fading || transition.interruptible)
                && (transition.from == current.state
                    || (transition.from == ANY && transition.to != current.state))
                && transition
                    .exit_time
                    .is_none_or(|exit| current.phase >= exit)
                && transition
                    .conditions
                    .iter()
                    .all(|&(parameter, test, value)| {
                        let at = parameters[usize::from(parameter)];
                        match test {
                            Test::Greater => at > value,
                            Test::Less => at < value,
                            Test::True => at != 0.0,
                            Test::False => at == 0.0,
                        }
                    })
        });
        let Some(transition) = fired else {
            return;
        };
        for &(parameter, _, _) in &transition.conditions {
            if self.graph.parameters[usize::from(parameter)].1 == ParameterKind::Trigger {
                self.parameters[usize::from(parameter)] = 0.0;
            }
        }
        moved(Moved::Exited(machine, current.state));
        moved(Moved::Entered(machine, transition.to));
        if transition.duration > 0.0 {
            // Everything on screen now fades out from the share it has.
            let fade = run.fade();
            for leaving in &mut run.leaving {
                leaving.weight *= 1.0 - fade;
            }
            run.leaving.push(Active {
                weight: fade,
                ..current
            });
            run.leaving.sort_by(|a, b| b.weight.total_cmp(&a.weight));
            run.leaving.retain(|leaving| leaving.weight > 1e-3);
            run.leaving.truncate(FADING);
            let total: f32 = run.leaving.iter().map(|leaving| leaving.weight).sum();
            if total > 0.0 {
                for leaving in &mut run.leaving {
                    leaving.weight /= total;
                }
            }
            run.fade_elapsed = 0.0;
            run.fade_duration = transition.duration;
        } else {
            run.leaving.clear();
        }
        run.current = Active::entered(transition.to);
        run.fresh = true;
    }

    /// The clips this frame plays and how much of each, into `out`, machine
    /// by machine: each state's at its share of the fade, split across its
    /// blend points. Weights are within a machine; a layer's own weight is
    /// [`layer_weight`](Self::layer_weight).
    pub fn samples(
        &self,
        duration: impl Fn(AssetId, &str) -> Option<f32>,
        out: &mut impl FnMut(GraphSample),
    ) {
        for (index, (compiled, run)) in self.graph.machines.iter().zip(&self.machines).enumerate() {
            if compiled.states.is_empty() {
                continue;
            }
            let machine = index as u16;
            let fade = run.fade();
            let mut emit = |active: &Active, weight: f32| {
                let state = &compiled.states[usize::from(active.state)];
                let fraction = |phase: f32| {
                    if state.looping {
                        phase.rem_euclid(1.0)
                    } else {
                        phase.clamp(0.0, 1.0)
                    }
                };
                for (point, share) in blend(state, &self.parameters) {
                    if share <= 0.0 {
                        continue;
                    }
                    let Some((source, clip, _)) = state.points.get(point) else {
                        continue;
                    };
                    let Some(length) = duration(*source, clip) else {
                        continue;
                    };
                    out(GraphSample {
                        machine,
                        state: active.state,
                        point: point as u16,
                        time: fraction(active.phase) * length,
                        weight: weight * share,
                        from: active.before * length,
                        to: active.phase * length,
                        looping: state.looping,
                    });
                }
            };
            emit(&run.current, fade);
            for leaving in &run.leaving {
                emit(leaving, (1.0 - fade) * leaving.weight);
            }
        }
    }
}

/// The clips a graph's states name, for a caller that has them: a
/// convenience for the duration callbacks above.
pub fn clip_length(clips: &[Clip], name: &str) -> Option<f32> {
    clips
        .iter()
        .find(|clip| clip.name == name)
        .map(|clip| clip.duration)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(clip: &str, threshold: f32) -> BlendPoint {
        BlendPoint {
            source: AssetId::NIL,
            clip: clip.to_owned(),
            threshold,
            threshold_y: 0.0,
        }
    }

    fn state(name: &str, motion: Vec<BlendPoint>, looping: bool) -> GraphState {
        GraphState {
            name: name.to_owned(),
            motion,
            blend_by: "speed".to_owned(),
            blend_y: String::new(),
            speed: 1.0,
            looping,
            position: Vec2::ZERO,
        }
    }

    fn transition(
        from: &str,
        to: &str,
        duration: f32,
        conditions: Vec<Condition>,
    ) -> GraphTransition {
        GraphTransition {
            from: from.to_owned(),
            to: to.to_owned(),
            duration,
            has_exit_time: false,
            exit_time: 0.0,
            conditions,
            interruptible: false,
        }
    }

    fn when(parameter: &str) -> Vec<Condition> {
        vec![Condition {
            parameter: parameter.into(),
            test: Test::True,
            value: 0.0,
        }]
    }

    fn parameter(name: &str, kind: ParameterKind, default: f32) -> GraphParameter {
        GraphParameter {
            name: name.into(),
            kind,
            default,
        }
    }

    /// A one-second walk, a half-second run, a one-second jump; every other
    /// clip a second.
    fn length(_: AssetId, clip: &str) -> Option<f32> {
        match clip {
            "run" => Some(0.5),
            "" => None,
            _ => Some(1.0),
        }
    }

    fn samples(run: &GraphRun) -> Vec<(String, f32)> {
        let mut out = Vec::new();
        run.samples(length, &mut |sample: GraphSample| {
            out.push((sample.clip(&run.graph).1.to_owned(), sample.weight))
        });
        out
    }

    fn compile(graph: &AnimGraph) -> GraphRun {
        GraphRun::new(Arc::new(CompiledGraph::compile(graph, "test")))
    }

    /// Locomotion blends by speed; a trigger jumps, once, crossfading; the
    /// jump's exit time brings it back.
    #[test]
    fn a_machine_blends_fires_its_trigger_once_and_crossfades() {
        let mut back = transition("Jump", "Move", 0.0, Vec::new());
        back.has_exit_time = true;
        back.exit_time = 1.0;
        let graph = AnimGraph {
            parameters: vec![
                parameter("speed", ParameterKind::Float, 2.0),
                parameter("jump", ParameterKind::Trigger, 0.0),
            ],
            states: vec![
                state("Move", vec![point("run", 3.0), point("walk", 1.0)], true),
                state("Jump", vec![point("jump", 0.0)], false),
            ],
            entry: "Move".into(),
            transitions: vec![transition("", "Jump", 0.2, when("jump")), back],
            layers: Vec::new(),
        };
        let mut run = compile(&graph);
        assert_eq!(run.state_name(), "Move");
        // Halfway between the walk at 1 and the run at 3, sorted by threshold
        // whatever order the file had them in.
        assert_eq!(samples(&run), [("walk".into(), 0.5), ("run".into(), 0.5)]);
        // One pass takes the blended length, 0.75 s, so the phase is in step.
        run.advance(0.375, length);
        assert!((run.phase() - 0.5).abs() < 1e-5, "{}", run.phase());

        run.parameters[1] = 1.0;
        run.advance(0.1, length);
        assert_eq!(run.state_name(), "Jump");
        assert_eq!(run.parameters[1], 0.0, "the trigger is consumed");
        run.advance(0.1, length);
        let fading = samples(&run);
        let total: f32 = fading.iter().map(|(_, w)| w).sum();
        assert!((total - 1.0).abs() < 1e-5, "{fading:?}");
        assert!(
            fading
                .iter()
                .any(|(clip, w)| clip == "jump" && *w > 0.0 && *w < 1.0)
        );

        // Not jumping again while the trigger is unset, and back to moving
        // once the jump has played through.
        for _ in 0..10 {
            run.advance(0.1, length);
        }
        assert_eq!(run.state_name(), "Move");
    }

    /// Two parameters place the value on a plane of clips: inside a triangle
    /// its three corners play, on a clip that clip alone, and outside the hull
    /// the nearest edge's two — every weight summing to one.
    #[test]
    fn a_plane_blends_the_triangle_the_value_falls_in() {
        let at = |clip: &str, x: f32, y: f32| BlendPoint {
            threshold: x,
            threshold_y: y,
            ..point(clip, 0.0)
        };
        let mut strafe = state(
            "Strafe",
            vec![
                at("idle", 0.0, 0.0),
                at("forward", 0.0, 1.0),
                at("back", 0.0, -1.0),
                at("left", -1.0, 0.0),
                at("right", 1.0, 0.0),
            ],
            true,
        );
        strafe.blend_by = "x".into();
        strafe.blend_y = "y".into();
        let graph = AnimGraph {
            parameters: vec![
                parameter("x", ParameterKind::Float, 0.0),
                parameter("y", ParameterKind::Float, 0.0),
            ],
            states: vec![strafe],
            entry: String::new(),
            transitions: Vec::new(),
            layers: Vec::new(),
        };
        let mut run = compile(&graph);
        let weights = |run: &GraphRun| {
            let mut out = samples(run);
            out.sort_by(|a, b| a.0.cmp(&b.0));
            out
        };

        assert_eq!(weights(&run), [("idle".into(), 1.0)]);
        run.parameters = vec![0.25, 0.5];
        let inside = weights(&run);
        let names: Vec<_> = inside.iter().map(|(clip, _)| clip.as_str()).collect();
        assert_eq!(names, ["forward", "idle", "right"], "{inside:?}");
        let expect = [("forward", 0.5), ("idle", 0.25), ("right", 0.25)];
        for ((clip, weight), (want, wanted)) in inside.iter().zip(expect) {
            assert_eq!(clip, want);
            assert!((weight - wanted).abs() < 1e-5, "{inside:?}");
        }
        run.parameters = vec![2.0, 2.0];
        let outside = weights(&run);
        assert_eq!(outside.len(), 2, "{outside:?}");
        assert!(
            outside
                .iter()
                .all(|(clip, w)| ["forward", "right"].contains(&clip.as_str())
                    && (w - 0.5).abs() < 1e-5),
            "{outside:?}"
        );
    }

    /// An interruptible transition cuts into a running fade, and the pose
    /// carries on from where it was: the weight of the state first left does
    /// not jump, every weight still sums to one, and a transition that is not
    /// interruptible waits for the fade.
    #[test]
    fn an_interruption_fades_on_from_where_the_pose_was() {
        let mut hit = transition("", "Hit", 0.4, when("hit"));
        hit.interruptible = true;
        let graph = AnimGraph {
            parameters: vec![
                parameter("go", ParameterKind::Trigger, 0.0),
                parameter("hit", ParameterKind::Trigger, 0.0),
                parameter("stop", ParameterKind::Trigger, 0.0),
            ],
            states: vec![
                state("Idle", vec![point("idle", 0.0)], true),
                state("Walk", vec![point("walk", 0.0)], true),
                state("Hit", vec![point("hit", 0.0)], true),
            ],
            entry: "Idle".into(),
            transitions: vec![
                transition("Idle", "Walk", 0.4, when("go")),
                transition("Walk", "Idle", 0.4, when("stop")),
                hit,
            ],
            layers: Vec::new(),
        };
        let mut run = compile(&graph);
        let weight = |run: &GraphRun, clip: &str| {
            samples(run)
                .iter()
                .filter(|(c, _)| c == clip)
                .map(|(_, w)| w)
                .sum::<f32>()
        };
        run.parameters[0] = 1.0;
        run.advance(0.0, length);
        run.advance(0.2, length);
        assert!((weight(&run, "walk") - 0.5).abs() < 1e-5);

        run.parameters[2] = 1.0;
        run.advance(0.0, length);
        assert_eq!(run.state_name(), "Walk", "stop is not interruptible");

        run.parameters[1] = 1.0;
        let before = weight(&run, "idle");
        run.advance(0.0, length);
        assert_eq!(run.state_name(), "Hit");
        assert!((weight(&run, "idle") - before).abs() < 1e-5, "idle jumped");
        run.advance(0.2, length);
        let all = samples(&run);
        let total: f32 = all.iter().map(|(_, w)| w).sum();
        assert!((total - 1.0).abs() < 1e-5, "{all:?}");
        assert!((weight(&run, "hit") - 0.5).abs() < 1e-5, "{all:?}");
        assert!(
            weight(&run, "idle") > 0.0 && weight(&run, "walk") > 0.0,
            "{all:?}"
        );
        run.advance(0.3, length);
        assert_eq!(samples(&run), [("hit".into(), 1.0)]);
    }
}
