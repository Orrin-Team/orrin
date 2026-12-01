//! Skeletal animation: skins and clips imported with a mesh, sampled and
//! blended on the CPU, and skinned once a frame on the GPU into the shared
//! geometry arena.
//!
//! # Three decisions, and what each rules out
//!
//! **Skinning is one compute pass, not a vertex-shader variant.** The pass
//! (`gfx::vulkan::skin`) writes each animated instance's posed positions,
//! normals and tangents into a span of the arena of its own, so to every pass
//! after it a posed character is an ordinary mesh: no geometry shader, no
//! pipeline and no surface-shader twin gains a variant, a character is skinned
//! once a frame rather than once per view, and an acceleration structure can
//! be refitted to the pose. That is Unreal's GPU Skin Cache and Godot 4's
//! shape. Skinning in the vertex shader (Bevy, Godot 3) would double every mesh
//! pipeline and leave the ray tracer holding the bind pose.
//!
//! **The skeleton is an asset and the pose is a flat array.** A skeleton is
//! part of the mesh it skins ([`Skin`]), prepared once into a [`Rig`], and a
//! pose is arrays the length of the rig ([`Pose`]). Joints are not entities,
//! as they are in Unity and Bevy: that would be sixty to two hundred entities a
//! character through `Hierarchy::propagate`, in every scene file, prefab and
//! undo diff. Something that has to follow a joint asks for it by name with a
//! [`BoneAttachment`](crate::scene::BoneAttachment), Godot's `BoneAttachment3D`.
//!
//! **Playback is weighted layers, driven from C#.** An
//! [`Animator`](crate::scene::Animator) is a list of layers, each a clip, a
//! time, a speed, a weight and an optional joint mask, and they blend as
//! [`Pose::begin`] says. A state machine or blend tree with a graph editor
//! is a layer of authoring over these, not a replacement for them: an
//! `Animator` that names an animation graph ([`graph`]) is driven by it, and
//! the graph comes down to these layers each frame.
//!
//! **After the blend, the pose is adjusted, never replaced.** Root motion
//! (`root_motion`) holds the root across the ground and moves the entity by
//! what it would have travelled; IK (`ik`) bends limbs and turns heads toward
//! targets. Both run on the blended pose, in the same evaluation, so a frame
//! is still one pass per instance across the pool.
//!
//! # Naming a clip
//!
//! A clip is `(asset, name)`: the mesh asset that carries it and its name in
//! that file. It binds to a skeleton by joint name, once per (clip, rig) pair,
//! so it plays on any skeleton that has the joints it names, and a file of
//! clips with no mesh is a library for every character that shares a rig.
//! There is no sub-asset machinery: nothing else in the database is addressed
//! below the file.
//!
//! What a script hears of a clip — a footstep marked on it, a graph's state
//! coming and going — is in `events`: marked in the mesh's sidecar, fired as
//! the playhead crosses it, delivered to `Behaviour.OnAnimationEvent`.
//!
//! # Where the pose lives
//!
//! [`Animation`] is runtime state keyed by entity: the pose, the cursors, the
//! last frame's palette. It is not reflected, not saved and not in the play
//! fork's snapshot, for the reason `WorldTransform` is not — it is a function
//! of the authored layers, recomputed every frame. What is authored is the
//! `Animator`; in play mode its times advance on game time, and in edit mode
//! they hold where they were set, so the editor shows the pose at the authored
//! time.
//!
//! The one exception is the editor's preview ([`Preview`]): a graph played
//! in edit mode on one entity, on the real clock, in place of whatever its
//! `Animator` names. It advances only the running graph, which is runtime
//! state, so it raises no events and carries no root motion — the scene stays
//! as authored, the root walks in place — and stopping it puts back what the
//! entity played, from the start, which is the pose edit mode showed before.
//! It plays a graph and never layers: a layer's time is an authored field of
//! the `Animator`, and advancing it would edit the scene.

mod clip;
mod events;
mod figure;
mod graph;
mod ik;
mod rig;
mod root_motion;
mod skin;
mod system;

pub use clip::{Clip, Interpolation, Property, Track};
pub use events::{ClipEvent, EventKind, FiredEvent};
pub use figure::{
    FIGURE, figure_animator, figure_graph, figure_graph_id, figure_id, figure_mesh, install_figure,
};
pub use graph::{
    AnimGraph, BlendPoint, CompiledGraph, Condition, GraphLayer, GraphParameter, GraphRun,
    GraphSample, GraphState, GraphTransition, Moved, ParameterKind, Test,
};
pub use rig::{ClipBinding, LayerSample, Pose, Rig};
pub use root_motion::RootDelta;
pub use skin::{Influence, Joint, MeshAnimation, Skeleton, Skin};
pub use system::{
    Animation, AnimationLibrary, Preview, SkinFrame, SkinJob, animate, sync_skinning,
};
