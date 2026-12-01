use std::sync::Arc;

use glam::{Affine3A, Mat4, Quat, Vec3};
use orrin_ecs::{Entity, FxHashMap, World};
use orrin_registry::{AssetId, EntityId};

use super::events::crossed;
use super::graph::clip_length;
use super::ik::{IkJob, joints_of};
use super::root_motion::{self, RootDelta};
use super::{
    AnimGraph, Clip, ClipBinding, ClipEvent, CompiledGraph, EventKind, FiredEvent, GraphRun,
    GraphSample, LayerSample, MeshAnimation, Moved, Pose, Rig,
};
use crate::geom::Aabb;
use crate::gfx::RenderBackend;
use crate::scene::{
    Animator, AnimatorIk, BoneAttachment, IkKind, LocalTransform, MeshBounds, MeshHandle, Parent,
    Transform, WorldTransform,
};

/// Every skeleton and clip the loaded meshes carry.
///
/// Rigs are keyed by the mesh's upload slot, because that is what an entity
/// names; clips by the asset they came in, because that is how a layer names
/// one. A reimport replaces an entry and bumps its generation, and an instance
/// built against the old one rebuilds.
#[derive(Default)]
pub struct AnimationLibrary {
    rigs: FxHashMap<u32, (Arc<Rig>, u32)>,
    clips: FxHashMap<AssetId, (Arc<[Clip]>, u32)>,
    bindings: FxHashMap<BindingKey, Bound>,
    /// Each animation graph named so far, compiled, or `None` for one that did
    /// not read, so it is not read again until it changes.
    graphs: FxHashMap<AssetId, Option<Arc<CompiledGraph>>>,
    /// Each asset's clip events, a list a clip, each in time order.
    events: FxHashMap<AssetId, Vec<ClipEvents>>,
    generation: u32,
}

/// A clip, as `(asset, index)`, and the mesh slot whose rig it is bound to.
type BindingKey = (AssetId, u32, u32);

/// One clip's name and its events in time order.
type ClipEvents = (String, Arc<[ClipEvent]>);

/// A binding, and the rig's and the clips' generations it was made against.
type Bound = (u32, u32, Arc<ClipBinding>);

impl AnimationLibrary {
    /// Record what an uploaded mesh carries, replacing what its slot or asset
    /// carried before. `asset` is the id a layer names its clips by.
    pub fn insert(&mut self, mesh: MeshHandle, asset: AssetId, animation: Option<&MeshAnimation>) {
        self.generation += 1;
        let generation = self.generation;
        match animation.and_then(|animation| animation.skin.as_ref()) {
            Some(skin) => {
                self.rigs
                    .insert(mesh.0, (Arc::new(Rig::new(skin)), generation));
            }
            None => {
                self.rigs.remove(&mesh.0);
            }
        }
        match animation.filter(|animation| !animation.clips.is_empty()) {
            Some(animation) => {
                self.clips
                    .insert(asset, (animation.clips.clone().into(), generation));
            }
            None => {
                self.clips.remove(&asset);
            }
        }
    }

    pub fn rig(&self, mesh: MeshHandle) -> Option<&Arc<Rig>> {
        self.rigs.get(&mesh.0).map(|(rig, _)| rig)
    }

    /// The clips `asset` carries, in file order.
    pub fn clips(&self, asset: AssetId) -> &[Clip] {
        self.clips.get(&asset).map_or(&[], |(clips, _)| clips)
    }

    /// Every asset that carries clips, and its clips: what an editor offers
    /// a state to play.
    pub fn clip_sources(&self) -> impl Iterator<Item = (AssetId, &[Clip])> {
        self.clips.iter().map(|(id, (clips, _))| (*id, &clips[..]))
    }

    fn clip_set(&self, asset: AssetId) -> Option<Arc<[Clip]>> {
        self.clips.get(&asset).map(|(clips, _)| clips.clone())
    }

    /// `asset`'s clip `clip` matched to `mesh`'s rig, once per pair.
    fn binding(&mut self, asset: AssetId, clip: u32, mesh: MeshHandle) -> Option<Arc<ClipBinding>> {
        let (rig, rig_generation) = self.rigs.get(&mesh.0)?;
        let (clips, clip_generation) = self.clips.get(&asset)?;
        let key = (asset, clip, mesh.0);
        if let Some((rigs, clips, binding)) = self.bindings.get(&key)
            && *rigs == *rig_generation
            && *clips == *clip_generation
        {
            return Some(binding.clone());
        }
        let binding = Arc::new(rig.bind(clips.get(clip as usize)?));
        self.bindings
            .insert(key, (*rig_generation, *clip_generation, binding.clone()));
        Some(binding)
    }

    /// Graph `id`, compiled, read from `db` the first time it is asked for.
    /// A graph that does not read is warned about once, by name, and is
    /// `None` until it changes.
    pub fn graph(
        &mut self,
        id: AssetId,
        db: Option<&crate::asset_db::AssetDatabase>,
    ) -> Option<Arc<CompiledGraph>> {
        if let Some(graph) = self.graphs.get(&id) {
            return graph.clone();
        }
        let graph = match db.map(|db| db.anim_graph(id)) {
            Some(Ok(graph)) => Some(Arc::new(CompiledGraph::compile(&graph, &id.to_string()))),
            Some(Err(error)) => {
                tracing::warn!("Animator: {error}; it plays its own layers");
                None
            }
            None => None,
        };
        self.graphs.insert(id, graph.clone());
        graph
    }

    /// Install `graph` as `id` directly: one the engine builds, or a test's.
    pub fn insert_graph(&mut self, id: AssetId, graph: &AnimGraph) {
        self.graphs.insert(
            id,
            Some(Arc::new(CompiledGraph::compile(graph, &id.to_string()))),
        );
    }

    /// Mark `events` on `asset`'s clips in place of what it had.
    pub fn set_events(&mut self, asset: AssetId, events: &[ClipEvent]) {
        let mut by_clip: Vec<(String, Vec<ClipEvent>)> = Vec::new();
        for event in events {
            match by_clip.iter_mut().find(|(clip, _)| *clip == event.clip) {
                Some((_, list)) => list.push(event.clone()),
                None => by_clip.push((event.clip.clone(), vec![event.clone()])),
            }
        }
        if by_clip.is_empty() {
            self.events.remove(&asset);
            return;
        }
        let by_clip = by_clip
            .into_iter()
            .map(|(clip, mut list)| {
                list.sort_by(|a, b| a.time.total_cmp(&b.time));
                (clip, list.into())
            })
            .collect();
        self.events.insert(asset, by_clip);
    }

    /// The events on `asset`'s clip `clip`, in time order.
    pub fn events(&self, asset: AssetId, clip: &str) -> &[ClipEvent] {
        self.events
            .get(&asset)
            .and_then(|clips| clips.iter().find(|(name, _)| name == clip))
            .map_or(&[], |(_, events)| events)
    }

    /// Forget graph `id`, so the next animator naming it reads it again.
    pub fn forget_graph(&mut self, id: AssetId) {
        self.graphs.remove(&id);
    }

    fn generations(&self, mesh: MeshHandle, asset: AssetId) -> (u32, u32) {
        (
            self.rigs.get(&mesh.0).map_or(0, |(_, g)| *g),
            self.clips.get(&asset).map_or(0, |(_, g)| *g),
        )
    }
}

/// What a layer resolved to the last time its authored fields were seen, so
/// a frame compares a name rather than searching for it, and what this frame
/// samples it at.
#[derive(Default)]
struct LayerState {
    source: AssetId,
    clip: String,
    mask: String,
    generation: u32,
    resolved: Option<(Arc<[Clip]>, u32, Arc<ClipBinding>)>,
    mask_joint: Option<u16>,
    cursors: Vec<u32>,
    time: f32,
    weight: f32,
    masked: Option<u16>,
    /// Whether the clip has not advanced since it was bound, so its next
    /// advance passes its first instant.
    fresh: bool,
    /// The graph machine it plays in: nought for the base, and for an
    /// animator's own layers.
    machine: u16,
}

#[derive(Default)]
struct IkCache {
    joint: String,
    kind: Option<IkKind>,
    joints: Option<[u16; 3]>,
    target: EntityId,
    entity: Option<Entity>,
}

struct Instance {
    entity: Entity,
    mesh: MeshHandle,
    rig: Arc<Rig>,
    rig_generation: u32,
    pose: Pose,
    previous: Vec<Affine3A>,
    layers: Vec<LayerState>,
    bounds: Aabb,
    /// The arena span this instance is skinned into, once the renderer has
    /// given it one; `Err` where it refused, so it is not asked every frame.
    gpu: Option<Result<MeshHandle, ()>>,
    /// Whether the pose differs from the last frame's.
    moved: bool,
    seen: u64,
    /// The graph playing in place of the animator's layers, where it names one.
    graph: Option<GraphRun>,
    /// The joint root motion holds, while the animator asks for root motion.
    root: Option<u16>,
    /// Each machine of the running graph: the weight its layer overrides by
    /// and the joint its mask is resolved to. Empty with no graph.
    machines: Vec<(f32, Option<u16>)>,
    /// This frame's IK goals, solved after the blend.
    ik: Vec<IkJob>,
    /// What each goal of the entity's `AnimatorIk` was resolved to, so a name
    /// or an entity id is looked up only when it changes.
    ik_cache: Vec<IkCache>,
    /// What root motion moved the entity by on the last advancing frame, in
    /// its model space: across the ground, and about the up axis in radians.
    motion: (Vec3, f32),
}

impl Instance {
    /// Sample and blend every layer, and derive what the renderer and the
    /// culling read. Touches nothing but this instance, so instances go
    /// across the pool.
    fn evaluate(&mut self) {
        let rig = &*self.rig;
        self.pose.begin();
        // A graph's layers come machine by machine, each over the ones before.
        let mut machine = 0;
        for layer in &mut self.layers {
            if layer.machine != machine {
                if machine != 0 {
                    let (weight, mask) = self.machines[usize::from(machine)];
                    self.pose.end_override(rig, weight, mask);
                }
                machine = layer.machine;
                self.pose.begin_override();
            }
            let Some((clips, index, binding)) = &layer.resolved else {
                continue;
            };
            let sample = LayerSample {
                clip: &clips[*index as usize],
                binding,
                time: layer.time,
                weight: layer.weight,
                mask: layer.masked,
            };
            self.pose.accumulate(rig, &sample, &mut layer.cursors);
        }
        if machine != 0 {
            let (weight, mask) = self.machines[usize::from(machine)];
            self.pose.end_override(rig, weight, mask);
        }
        let first = self.previous.is_empty();
        if !first {
            self.previous.copy_from_slice(&self.pose.palette);
        }
        self.pose.finish_holding(rig, self.root);
        for job in &self.ik {
            super::ik::solve(&mut self.pose, rig, job);
        }
        if first {
            self.previous.extend_from_slice(&self.pose.palette);
        }
        self.moved = first || self.previous != self.pose.palette;
        self.bounds = self.pose.bounds(rig);
    }
}

/// One instance's skinning, for the renderer.
#[derive(Clone, Copy, Debug)]
pub struct SkinJob {
    /// The arena span to write, a mesh handle of its own.
    pub instance: MeshHandle,
    /// The skinned mesh it is a pose of.
    pub source: MeshHandle,
    /// Where this frame's palette starts in [`SkinFrame::palettes`], and last
    /// frame's after it, each one matrix a joint.
    pub palette: u32,
    pub joints: u32,
    /// Model-space bounds of the pose.
    pub bounds: Aabb,
    /// Whether the pose changed since last frame: a still transform with a
    /// moving pose is not a still shadow caster.
    pub moved: bool,
}

/// Everything the skin pass does this frame.
#[derive(Default)]
pub struct SkinFrame {
    pub jobs: Vec<SkinJob>,
    /// Every job's palettes end to end, as the rows of 3x4 affine matrices.
    pub palettes: Vec<[f32; 12]>,
}

/// A graph played in edit mode on one entity, for the editor's preview. It
/// stands in for whatever the entity's `Animator` plays — its own graph,
/// another, or its layers — without editing it; it advances, raises no events
/// and carries no root motion, so the scene is left as it was authored, and
/// stopping it puts back what the entity played before.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Preview {
    pub entity: Entity,
    pub graph: AssetId,
    pub playing: bool,
}

/// Runtime animation state, keyed by entity. See the [module](super) docs for
/// why none of it is reflected.
///
/// Instances are a dense array, indexed by entity through a map, so the
/// evaluation can hand the pool one slice.
#[derive(Default)]
pub struct Animation {
    instances: Vec<Instance>,
    /// Parameters set on an entity whose graph has not started yet — a
    /// script's `OnStart` runs before the first evaluation — applied when it
    /// does.
    pending: Vec<(Entity, String, f32)>,
    /// What the last advancing frame raised, until the script tick takes it.
    fired: Vec<FiredEvent>,
    /// Root motion measured by the sweep, for the entities it carries.
    carried: Vec<(Entity, (Vec3, f32))>,
    /// The entity the editor previews a graph on in edit mode.
    preview: Option<Preview>,
    /// Scratch for a graph's advance and samples, kept to allocate once.
    moves: Vec<Moved>,
    samples: Vec<GraphSample>,
    index: FxHashMap<Entity, u32>,
    released: Vec<MeshHandle>,
    frame: SkinFrame,
    tick: u64,
}

impl Animation {
    fn instance(&self, entity: Entity) -> Option<&Instance> {
        Some(&self.instances[*self.index.get(&entity)? as usize])
    }

    /// The mesh `entity` is drawn with this frame in place of its own: the
    /// span its pose was skinned into.
    pub fn drawn_mesh(&self, entity: Entity) -> Option<MeshHandle> {
        match self.instance(entity)?.gpu {
            Some(Ok(handle)) => Some(handle),
            _ => None,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.instances.is_empty()
    }

    pub fn preview(&self) -> Option<Preview> {
        self.preview
    }

    /// Preview `graph` on `entity`, playing or paused. A preview of anything
    /// else is stopped first.
    pub fn set_preview(&mut self, entity: Entity, graph: AssetId, playing: bool) {
        if self
            .preview
            .is_some_and(|preview| preview.entity != entity || preview.graph != graph)
        {
            self.stop_preview();
        }
        self.preview = Some(Preview {
            entity,
            graph,
            playing,
        });
    }

    /// End the preview, and put back what its entity played before it, from
    /// the start: its graph from its entry with its parameters' defaults, or
    /// its layers.
    pub fn stop_preview(&mut self) {
        let Some(preview) = self.preview.take() else {
            return;
        };
        if let Some(&slot) = self.index.get(&preview.entity) {
            let instance = &mut self.instances[slot as usize];
            instance.graph = None;
            instance.machines.clear();
            instance.layers.clear();
        }
    }

    /// The posed box of `entity` in its model space.
    pub fn bounds(&self, entity: Entity) -> Option<Aabb> {
        self.instance(entity).map(|instance| instance.bounds)
    }

    /// Each joint's model-space transform and its parent, for the overlay
    /// and for a script asking where a joint is.
    pub fn joints(&self, entity: Entity) -> Option<(&Rig, &[Affine3A])> {
        let instance = self.instance(entity)?;
        Some((&instance.rig, &instance.pose.model))
    }

    /// Set graph parameter `name` on `entity`: a float to `value`, a bool or
    /// a trigger to whether it is non-zero. False where `entity` runs a graph
    /// that has no such parameter; one whose graph has not started yet keeps
    /// the value until it does.
    pub fn set_parameter(&mut self, entity: Entity, name: &str, value: f32) -> bool {
        match self.index.get(&entity) {
            Some(&slot) => match &mut self.instances[slot as usize].graph {
                Some(run) => set(run, name, value),
                None => false,
            },
            None => {
                self.pending.push((entity, name.to_owned(), value));
                true
            }
        }
    }

    /// Graph parameter `name` on `entity` as it stands, a bool's or a
    /// trigger's as nought or one.
    pub fn parameter(&self, entity: Entity, name: &str) -> Option<f32> {
        let run = self.instance(entity)?.graph.as_ref()?;
        Some(run.parameters[run.graph.parameter(name)?])
    }

    /// The events and signals the last advancing frame raised, in the order
    /// they were raised; see `animation::events`.
    pub fn events(&self) -> &[FiredEvent] {
        &self.fired
    }

    /// [`events`](Self::events), handed over to be delivered.
    pub fn take_events(&mut self) -> Vec<FiredEvent> {
        std::mem::take(&mut self.fired)
    }

    /// Drop what was raised and not delivered: the play session it was raised
    /// in has ended.
    pub fn clear_events(&mut self) {
        self.fired.clear();
    }

    /// The graph running on `entity`, for the editor to show where it is.
    pub fn graph_run(&self, entity: Entity) -> Option<&GraphRun> {
        self.instance(entity)?.graph.as_ref()
    }

    /// What root motion moved `entity` by on the last advancing frame, in its
    /// model space: across the ground, and about the up axis in radians.
    pub fn root_motion(&self, entity: Entity) -> Option<(Vec3, f32)> {
        let instance = self.instance(entity)?;
        instance.root.map(|_| instance.motion)
    }

    /// `entity`'s joint `name` in its model space.
    pub fn joint(&self, entity: Entity, name: &str) -> Option<Mat4> {
        let (rig, model) = self.joints(entity)?;
        Some(Mat4::from(model[usize::from(rig.joint(name)?)]))
    }
}

/// Bring `state` up to date with the clip `(source, clip)` and the mask
/// `mask` on `mesh`'s rig, resolving names only when one changed. Whether the
/// clip was found.
fn bind(
    state: &mut LayerState,
    library: &mut AnimationLibrary,
    mesh: MeshHandle,
    rig: &Rig,
    source: AssetId,
    clip: &str,
    mask: &str,
) -> bool {
    let (_, generation) = library.generations(mesh, source);
    if state.source != source || state.clip != clip || state.generation != generation {
        state.source = source;
        state.clip.clear();
        state.clip.push_str(clip);
        state.generation = generation;
        state.resolved = library
            .clip_set(source)
            .and_then(|clips| {
                let index = clips.iter().position(|c| c.name == clip)?;
                Some((clips, index as u32))
            })
            .and_then(|(clips, index)| {
                let binding = library.binding(source, index, mesh)?;
                Some((clips, index, binding))
            });
        let tracks = state
            .resolved
            .as_ref()
            .map_or(0, |(clips, index, _)| clips[*index as usize].tracks.len());
        state.cursors.clear();
        state.cursors.resize(tracks, 0);
        state.fresh = true;
    }
    if state.mask != mask {
        state.mask.clear();
        state.mask.push_str(mask);
        state.mask_joint = rig.joint(mask);
    }
    state.resolved.is_some()
}

fn set(run: &mut GraphRun, name: &str, value: f32) -> bool {
    let Some(index) = run.graph.parameter(name) else {
        return false;
    };
    run.parameters[index] = match run.graph.parameters[index].1 {
        super::ParameterKind::Float => value,
        _ => f32::from(u8::from(value != 0.0)),
    };
    true
}

fn wrap(time: f32, duration: f32, looping: bool) -> f32 {
    if duration <= 0.0 {
        0.0
    } else if looping {
        time.rem_euclid(duration)
    } else {
        time.clamp(0.0, duration)
    }
}

/// Advance every `Animator`'s layers by `dt` when `advance`, then evaluate
/// each pose and place every [`BoneAttachment`] at its joint.
///
/// In `simulate` after the script tick, so a time or weight a script sets is
/// the pose this frame draws. Two halves: one sweep of the world that resolves
/// names and advances times, and the evaluation, one instance a task across
/// the pool. Allocates only when an instance first meets its rig or its
/// layers change.
pub fn animate(world: &World, dt: f32, advance: bool) {
    let (Some(mut animation), Some(mut library)) = (
        world.get_resource_mut::<Animation>(),
        world.get_resource_mut::<AnimationLibrary>(),
    ) else {
        return;
    };
    let animation = &mut *animation;
    let library = &mut *library;
    animation.tick += 1;
    let tick = animation.tick;
    let mut db = world.get_resource_mut::<crate::asset_db::AssetDatabase>();
    if let Some(db) = db.as_deref_mut() {
        for id in db.take_graph_changes() {
            library.forget_graph(id);
        }
        for id in db.take_event_changes() {
            library.set_events(id, db.clip_events(id));
        }
    }
    if advance {
        animation.fired.clear();
    }
    let preview = animation.preview.filter(|_| !advance);

    world
        .query::<(&mut Animator, &MeshHandle)>()
        .for_each(|entity, (animator, mesh)| {
            let Some(rig) = library.rig(*mesh).cloned() else {
                return;
            };
            let (rig_generation, _) = library.generations(*mesh, AssetId::NIL);
            let slot = *animation.index.entry(entity).or_insert_with(|| {
                animation.instances.push(Instance {
                    entity,
                    mesh: *mesh,
                    rig: rig.clone(),
                    rig_generation,
                    pose: Pose::new(&rig),
                    previous: Vec::new(),
                    layers: Vec::new(),
                    bounds: Aabb::EMPTY,
                    gpu: None,
                    moved: true,
                    seen: tick,
                    graph: None,
                    machines: Vec::new(),
                    ik: Vec::new(),
                    ik_cache: Vec::new(),
                    root: None,
                    motion: (Vec3::ZERO, 0.0),
                });
                animation.instances.len() as u32 - 1
            });
            let instance = &mut animation.instances[slot as usize];
            if instance.mesh != *mesh || instance.rig_generation != rig_generation {
                if let Some(Ok(handle)) = instance.gpu.take() {
                    animation.released.push(handle);
                }
                instance.mesh = *mesh;
                instance.rig = rig.clone();
                instance.rig_generation = rig_generation;
                instance.pose = Pose::new(&rig);
                instance.previous.clear();
                instance.layers.clear();
                instance.machines.clear();
                instance.ik_cache.clear();
            }
            instance.ik.clear();
            instance.seen = tick;
            instance.root = animator.root_motion.then(|| rig.root()).flatten();
            // Every clip's root travel this frame, summed by weight.
            let mut travel = (RootDelta::default(), 0.0f32);

            let previewed = preview.filter(|preview| preview.entity == entity);
            let graph_id = previewed.map_or(animator.graph, |preview| preview.graph);
            let graph = (!graph_id.is_nil())
                .then(|| library.graph(graph_id, db.as_deref()))
                .flatten();
            match graph {
                Some(compiled) => {
                    let Instance {
                        graph: running,
                        layers,
                        machines,
                        root,
                        ..
                    } = instance;
                    let fresh = !matches!(
                        running.as_ref(),
                        Some(run) if Arc::ptr_eq(&run.graph, &compiled)
                    );
                    let run = match running {
                        Some(run) if !fresh => run,
                        slot => {
                            // A graph read again keeps what its parameters had
                            // been set to, by name.
                            let mut run = GraphRun::new(compiled);
                            if let Some(old) = slot.take() {
                                for (index, (name, _, _)) in run.graph.parameters.iter().enumerate()
                                {
                                    if let Some(at) = old.graph.parameter(name) {
                                        run.parameters[index] = old.parameters[at];
                                    }
                                }
                            }
                            let pending = &mut animation.pending;
                            pending.retain(|(owner, name, value)| {
                                if *owner == entity {
                                    if !set(&mut run, name, *value) {
                                        tracing::warn!(
                                            "Animator.SetParameter: the graph has no parameter \
                                             `{name}`"
                                        );
                                    }
                                    false
                                } else {
                                    true
                                }
                            });
                            slot.insert(run)
                        }
                    };
                    let graph = run.graph.clone();
                    if fresh || machines.len() != graph.machines.len() {
                        machines.clear();
                        machines.extend(graph.machines.iter().map(|machine| {
                            let mask = (!machine.mask.is_empty())
                                .then(|| rig.joint(&machine.mask))
                                .flatten();
                            (1.0, mask)
                        }));
                    }
                    for (index, (weight, _)) in machines.iter_mut().enumerate() {
                        *weight = run.layer_weight(index as u16);
                    }
                    let length =
                        |source: AssetId, clip: &str| clip_length(library.clips(source), clip);
                    if advance {
                        let moves = &mut animation.moves;
                        moves.clear();
                        run.advance_reporting(dt, length, &mut |moved| moves.push(moved));
                        let fired = &mut animation.fired;
                        let mut raise = |kind, name: &str, clip: &str| {
                            fired.push(FiredEvent {
                                entity,
                                kind,
                                name: name.to_owned(),
                                clip: clip.to_owned(),
                            });
                        };
                        for moved in moves.drain(..) {
                            match moved {
                                Moved::Played {
                                    machine,
                                    state,
                                    from,
                                    to,
                                    start,
                                } => {
                                    let Some((source, clip)) = run.leading_clip(machine, state)
                                    else {
                                        continue;
                                    };
                                    let events = library.events(source, clip);
                                    let Some(length) =
                                        length(source, clip).filter(|_| !events.is_empty())
                                    else {
                                        continue;
                                    };
                                    crossed(
                                        events,
                                        length,
                                        run.loops(machine, state),
                                        from * length,
                                        to * length,
                                        start,
                                        &mut |event| {
                                            raise(EventKind::Event, &event.name, &event.clip)
                                        },
                                    );
                                }
                                Moved::Entered(machine, state) => {
                                    raise(EventKind::StateEntered, run.name_of(machine, state), "")
                                }
                                Moved::Exited(machine, state) => {
                                    raise(EventKind::StateExited, run.name_of(machine, state), "")
                                }
                                Moved::Finished(machine, state) => {
                                    raise(EventKind::Finished, run.name_of(machine, state), "")
                                }
                            }
                        }
                    } else if previewed.is_some_and(|preview| preview.playing) {
                        run.advance(dt, length);
                    }
                    let samples = &mut animation.samples;
                    samples.clear();
                    run.samples(length, &mut |sample| samples.push(sample));
                    if layers.len() != samples.len() {
                        layers.resize_with(samples.len(), LayerState::default);
                    }
                    for (sample, state) in samples.iter().zip(layers.iter_mut()) {
                        let (source, clip) = sample.clip(&graph);
                        state.machine = sample.machine;
                        if !bind(state, library, *mesh, &rig, source, clip, "") {
                            continue;
                        }
                        state.time = sample.time;
                        state.weight = sample.weight;
                        state.masked = None;
                        if let (true, 0, Some(root), Some((clips, index, binding))) =
                            (advance, sample.machine, *root, &state.resolved)
                            && sample.weight > 0.0
                        {
                            let clip = &clips[*index as usize];
                            let delta = root_motion::delta(
                                &rig,
                                clip,
                                binding,
                                root,
                                clip.duration,
                                sample.looping,
                                sample.from,
                                sample.to,
                            );
                            travel.0 = travel.0.add(delta.scaled(sample.weight));
                            travel.1 += sample.weight;
                        }
                    }
                }
                None => {
                    instance.graph = None;
                    instance.machines.clear();
                    if instance.layers.len() != animator.layers.len() {
                        instance
                            .layers
                            .resize_with(animator.layers.len(), LayerState::default);
                    }
                    for (layer, state) in animator.layers.iter_mut().zip(&mut instance.layers) {
                        if !bind(
                            state,
                            library,
                            *mesh,
                            &rig,
                            layer.source,
                            &layer.clip,
                            &layer.mask,
                        ) {
                            continue;
                        }
                        let Some((clips, index, _)) = &state.resolved else {
                            continue;
                        };
                        let duration = clips[*index as usize].duration;
                        if advance {
                            let from = wrap(layer.time, duration, layer.looping);
                            let step = dt * layer.speed;
                            let to = if layer.looping {
                                from + step
                            } else {
                                (from + step).clamp(0.0, duration)
                            };
                            let start = std::mem::take(&mut state.fresh);
                            if let (Some(root), Some((clips, index, binding))) =
                                (instance.root, &state.resolved)
                                && layer.weight > 0.0
                            {
                                let delta = root_motion::delta(
                                    &rig,
                                    &clips[*index as usize],
                                    binding,
                                    root,
                                    duration,
                                    layer.looping,
                                    from,
                                    to,
                                );
                                travel.0 = travel.0.add(delta.scaled(layer.weight));
                                travel.1 += layer.weight;
                            }
                            if layer.weight > 0.0 {
                                crossed(
                                    library.events(layer.source, &layer.clip),
                                    duration,
                                    layer.looping,
                                    from,
                                    to,
                                    start,
                                    &mut |event| {
                                        animation.fired.push(FiredEvent {
                                            entity,
                                            kind: EventKind::Event,
                                            name: event.name.clone(),
                                            clip: event.clip.clone(),
                                        })
                                    },
                                );
                            }
                            let ended = if step > 0.0 {
                                from < duration && to >= duration
                            } else {
                                from > 0.0 && to <= 0.0
                            };
                            if !layer.looping && duration > 0.0 && step != 0.0 && ended {
                                animation.fired.push(FiredEvent {
                                    entity,
                                    kind: EventKind::Finished,
                                    name: layer.clip.clone(),
                                    clip: layer.clip.clone(),
                                });
                            }
                            layer.time =
                                wrap(layer.time + dt * layer.speed, duration, layer.looping);
                            if layer.fade != 0.0 {
                                layer.weight = (layer.weight + layer.fade * dt).clamp(0.0, 1.0);
                                if layer.weight == 0.0 || layer.weight == 1.0 {
                                    layer.fade = 0.0;
                                }
                            }
                        }
                        state.time = wrap(layer.time, duration, layer.looping);
                        state.weight = layer.weight;
                        state.masked = (!layer.mask.is_empty())
                            .then_some(state.mask_joint)
                            .flatten();
                    }
                }
            }
            if let Some(root) = instance.root
                && advance
            {
                let (sum, weight) = travel;
                let step = if weight > 0.0 {
                    sum.scaled(1.0 / weight)
                } else {
                    RootDelta::default()
                };
                let (_, facing) = root_motion::ground(&rig.rest_model(root));
                instance.motion = (Quat::from_rotation_y(facing) * step.translation, step.yaw);
                if instance.motion != (Vec3::ZERO, 0.0) {
                    animation.carried.push((entity, instance.motion));
                }
            }
        });

    // Root motion moves the entity it carries, after the sweep that measured
    // it. What that does to the entity's world transform, which was propagated
    // before it moved, is kept for the IK below.
    let mut moved_by: Vec<(Entity, Mat4)> = Vec::new();
    for (entity, (translation, yaw)) in animation.carried.drain(..) {
        if let Some(mut local) = world.get_mut::<LocalTransform>(entity) {
            let before = local.0.matrix();
            let transform = &mut local.0;
            transform.translation += transform.rotation * (transform.scale * translation);
            transform.rotation = (transform.rotation * Quat::from_rotation_y(yaw)).normalize();
            moved_by.push((entity, before.inverse() * transform.matrix()));
        }
    }

    // Each goal's joints, and its target in the model space of the entity
    // where it now stands.
    world
        .query::<(&AnimatorIk, &WorldTransform)>()
        .for_each(|entity, (ik, placed)| {
            let Some(&slot) = animation.index.get(&entity) else {
                return;
            };
            let instance = &mut animation.instances[slot as usize];
            if instance.seen != tick {
                return;
            }
            let mut placed = placed.0;
            if let Some((_, by)) = moved_by.iter().find(|(moved, _)| *moved == entity) {
                placed *= *by;
            }
            let to_model = placed.inverse();
            instance
                .ik_cache
                .resize_with(ik.goals.len(), IkCache::default);
            for (goal, cache) in ik.goals.iter().zip(&mut instance.ik_cache) {
                if cache.joint != goal.joint || cache.kind != Some(goal.kind) {
                    cache.joint.clone_from(&goal.joint);
                    cache.kind = Some(goal.kind);
                    cache.joints = joints_of(&instance.rig, goal.kind, &goal.joint);
                }
                if cache.target != goal.target
                    || cache.entity.is_some_and(|target| !world.is_alive(target))
                {
                    cache.target = goal.target;
                    cache.entity = crate::scene::entity_ref::entity_of(world, goal.target);
                }
                let at = match cache.entity {
                    Some(target) => world
                        .get::<WorldTransform>(target)
                        .map(|transform| transform.0.w_axis.truncate()),
                    None if goal.target.is_nil() => Some(goal.position),
                    None => None,
                };
                let (Some(joints), Some(at)) = (cache.joints, at) else {
                    continue;
                };
                instance.ik.push(IkJob {
                    kind: goal.kind,
                    joints,
                    target: to_model.transform_point3(at),
                    weight: goal.weight,
                    hint: goal.hint,
                });
            }
        });

    // Gone or no longer animated: the span goes back, and the last instance
    // moves into the hole so the array stays dense.
    let mut slot = 0;
    while slot < animation.instances.len() {
        if animation.instances[slot].seen == tick {
            slot += 1;
            continue;
        }
        let gone = animation.instances.swap_remove(slot);
        animation.index.remove(&gone.entity);
        if let Some(Ok(handle)) = gone.gpu {
            animation.released.push(handle);
        }
        if let Some(moved) = animation.instances.get(slot) {
            animation.index.insert(moved.entity, slot as u32);
        }
    }

    // What was set on an entity the sweep did not start a graph on had
    // nothing to set.
    animation.pending.clear();

    crate::threads::for_each_mut(&mut animation.instances, Instance::evaluate);

    // A parent nothing animates still has a skeleton, and the attachment
    // stands at its joint in the rest pose, as the mesh is drawn.
    world
        .query::<(&BoneAttachment, &Parent, &mut LocalTransform)>()
        .for_each(|_, (attachment, parent, local)| {
            let model = match animation.instance(parent.get()) {
                Some(instance) => instance
                    .rig
                    .joint(&attachment.joint)
                    .map(|joint| instance.pose.model[usize::from(joint)]),
                None => world
                    .get::<MeshHandle>(parent.get())
                    .and_then(|mesh| library.rig(*mesh))
                    .and_then(|rig| Some(rig.rest_model(rig.joint(&attachment.joint)?))),
            };
            let Some(model) = model else {
                return;
            };
            let (scale, rotation, translation) = model.to_scale_rotation_translation();
            local.0 = Transform {
                translation,
                rotation,
                scale,
            };
        });
}

/// Give each animated instance its arena span, hand the renderer this frame's
/// jobs, and keep [`MeshBounds`] holding every span's posed box.
///
/// In `prepare`, with the backend in hand and after the asset service, so a
/// mesh that finished loading this frame is skinned this frame.
pub fn sync_skinning(world: &World, backend: &mut impl RenderBackend) {
    let Some(mut animation) = world.get_resource_mut::<Animation>() else {
        return;
    };
    let animation = &mut *animation;
    for handle in animation.released.drain(..) {
        backend.release_skin_instance(handle);
    }
    let mut bounds = world.get_resource_mut::<MeshBounds>();
    let frame = &mut animation.frame;
    frame.jobs.clear();
    frame.palettes.clear();
    for instance in &mut animation.instances {
        let gpu = *instance
            .gpu
            .get_or_insert_with(|| backend.create_skin_instance(instance.mesh).ok_or(()));
        let Ok(handle) = gpu else {
            continue;
        };
        let palette = frame.palettes.len() as u32;
        let rows = |matrix: &Affine3A| {
            let m = Mat4::from(*matrix);
            let [r0, r1, r2] = [m.row(0), m.row(1), m.row(2)];
            [
                r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w, r2.x, r2.y, r2.z, r2.w,
            ]
        };
        frame
            .palettes
            .extend(instance.pose.palette.iter().map(rows));
        frame.palettes.extend(instance.previous.iter().map(rows));
        frame.jobs.push(SkinJob {
            instance: handle,
            source: instance.mesh,
            palette,
            joints: instance.pose.palette.len() as u32,
            bounds: instance.bounds,
            moved: instance.moved,
        });
        if let Some(bounds) = bounds.as_mut() {
            bounds.insert(handle, instance.bounds);
        }
    }
    backend.skin(frame);
}

#[cfg(test)]
mod tests {
    use orrin_ecs::World;

    use super::{Animation, AnimationLibrary, animate};
    use crate::scene::Animator;
    use crate::scene::MeshHandle;
    use crate::scene::animation::{
        figure_animator, figure_graph, figure_graph_id, figure_id, figure_mesh,
    };

    /// The editor's preview plays a graph on an entity whose animator plays
    /// layers, without touching the animator: a parameter set on it takes the
    /// transition it would in play, it raises no events, pausing holds it,
    /// and stopping it puts the layers back.
    #[test]
    fn a_preview_plays_a_graph_in_place_of_the_animators_own() {
        let mut world = World::new();
        let mesh = figure_mesh();
        let mut library = AnimationLibrary::default();
        library.insert(MeshHandle(0), figure_id(), mesh.animation.as_deref());
        library.insert_graph(figure_graph_id(), &figure_graph());
        world.insert_resource(library);
        world.insert_resource(Animation::default());
        let entity = world.spawn();
        world.insert(entity, MeshHandle(0));
        world.insert(entity, figure_animator(0.3, 0.0));
        let run = |world: &World| {
            let animation = world.resource::<Animation>();
            animation
                .graph_run(entity)
                .map(|run| (run.state_name().to_owned(), run.phase()))
        };

        animate(&world, 0.1, false);
        assert_eq!(run(&world), None, "the animator plays its layers");

        world
            .resource_mut::<Animation>()
            .set_preview(entity, figure_graph_id(), true);
        animate(&world, 0.1, false);
        assert!(
            world
                .resource_mut::<Animation>()
                .set_parameter(entity, "speed", 2.0)
        );
        for _ in 0..5 {
            animate(&world, 0.1, false);
        }
        assert_eq!(run(&world).unwrap().0, "Locomotion");
        assert!(world.resource::<Animation>().events().is_empty());
        let edited = world
            .get::<Animator>(entity)
            .unwrap()
            .layers
            .iter()
            .any(|layer| layer.time != 0.0);
        assert!(!edited, "the animator is not edited");

        world
            .resource_mut::<Animation>()
            .set_preview(entity, figure_graph_id(), false);
        let held = run(&world);
        animate(&world, 0.1, false);
        assert_eq!(run(&world), held, "paused");

        world.resource_mut::<Animation>().stop_preview();
        animate(&world, 0.1, false);
        assert_eq!(run(&world), None, "the layers are back");
    }
}
