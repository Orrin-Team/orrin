//! A skinned mesh the engine builds itself: a jointed column two metres tall,
//! with a `walk` and a `run` clip.
//!
//! It exists so animation has something to draw with no file behind it — the
//! animation scene, a capture, the perf harness and the GPU test all pose it —
//! the way the rig's cube and sphere exist for the material features. Its
//! clips are named the way a character's are, so the demo game's behaviour
//! that blends them by speed is the one it would be on a real one, and it
//! carries a graph over them ([`figure_graph`]) for the same reason.

use std::f32::consts::TAU;
use std::sync::Arc;

use glam::{Mat4, Quat, Vec3, Vec4};
use orrin_ecs::World;
use orrin_registry::AssetId;

use super::{
    AnimGraph, AnimationLibrary, BlendPoint, Clip, Condition, GraphParameter, GraphState,
    GraphTransition, Influence, Interpolation, Joint, MeshAnimation, ParameterKind, Property,
    Skeleton, Skin, Test, Track,
};
use crate::gfx::{RenderBackend, Vertex};
use crate::scene::{Animator, AnimatorLayer, Assets, CpuMesh, MeshBounds, MeshHandle, Transform};

/// The name the figure is registered under in [`Assets`].
pub const FIGURE: &str = "figure";

const HEIGHT: f32 = 2.0;
const HALF_WIDTH: f32 = 0.2;
const RINGS: u32 = 24;
const JOINTS: usize = 6;

/// The id a layer names the figure's clips by.
pub fn figure_id() -> AssetId {
    AssetId::named("mesh", FIGURE)
}

fn joint_name(index: usize) -> String {
    format!("segment_{index}")
}

/// The figure's geometry, skin and clips.
pub fn figure_mesh() -> CpuMesh {
    let spacing = HEIGHT / (JOINTS - 1) as f32;
    let mut vertices = Vec::new();
    let mut influences = Vec::new();
    let mut indices = Vec::new();

    let influence = |y: f32| {
        let t = (y / spacing).clamp(0.0, (JOINTS - 1) as f32);
        let lower = (t.floor() as usize).min(JOINTS - 2);
        let f = t - lower as f32;
        Influence::normalised(
            [lower as u16, lower as u16 + 1, 0, 0],
            [1.0 - f, f, 0.0, 0.0],
        )
    };

    // Four faces, each its own column of quads so its normals are flat.
    let faces = [
        (Vec3::Z, Vec3::X),
        (Vec3::X, Vec3::NEG_Z),
        (Vec3::NEG_Z, Vec3::NEG_X),
        (Vec3::NEG_X, Vec3::Z),
    ];
    for (normal, across) in faces {
        let base = vertices.len() as u32;
        for ring in 0..=RINGS {
            let v = ring as f32 / RINGS as f32;
            let y = v * HEIGHT;
            for side in [-1.0f32, 1.0] {
                let position = normal * HALF_WIDTH + across * HALF_WIDTH * side + Vec3::Y * y;
                vertices.push(Vertex {
                    position: position.to_array(),
                    normal: normal.to_array(),
                    color: [1.0; 3],
                    uv: [side * 0.5 + 0.5, v],
                    tangent: across.extend(1.0).to_array(),
                });
                influences.push(influence(y));
            }
        }
        for ring in 0..RINGS {
            let a = base + ring * 2;
            indices.extend_from_slice(&[a, a + 1, a + 3, a, a + 3, a + 2]);
        }
    }
    // A cap, on the last joint.
    let base = vertices.len() as u32;
    for (x, z) in [(-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
        vertices.push(Vertex {
            position: [x * HALF_WIDTH, HEIGHT, z * HALF_WIDTH],
            normal: [0.0, 1.0, 0.0],
            color: [1.0; 3],
            uv: [x * 0.5 + 0.5, z * 0.5 + 0.5],
            tangent: [1.0, 0.0, 0.0, 1.0],
        });
        influences.push(Influence::rigid(JOINTS as u16 - 1));
    }
    indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);

    let joints = (0..JOINTS)
        .map(|index| Joint {
            name: joint_name(index),
            parent: index.checked_sub(1).map(|parent| parent as u16),
            rest: Transform::from_translation(if index == 0 {
                Vec3::ZERO
            } else {
                Vec3::Y * spacing
            }),
            offset: None,
        })
        .collect();
    let inverse_binds = (0..JOINTS)
        .map(|index| Mat4::from_translation(Vec3::Y * -(index as f32 * spacing)))
        .collect();
    let joint_bounds = Skin::measure(
        vertices.iter().map(|v| Vec3::from(v.position)),
        &influences,
        JOINTS,
    );

    let mut mesh = CpuMesh::new(vertices, indices);
    mesh.animation = Some(Arc::new(MeshAnimation {
        skin: Some(Skin {
            skeleton: Skeleton {
                joints,
                inverse_binds,
            },
            influences,
            joint_bounds,
        }),
        clips: vec![
            sway("walk", 1.2, Vec3::Z, 12.0, 0.6),
            sway("run", 0.6, Vec3::X, 22.0, 0.9),
        ],
    }));
    mesh
}

/// Every joint above the root swinging about `axis`, `degrees` either way,
/// each `lag` radians behind the one below it, looping every `period` seconds.
fn sway(name: &str, period: f32, axis: Vec3, degrees: f32, lag: f32) -> Clip {
    const KEYS: usize = 13;
    let times: Vec<f32> = (0..KEYS)
        .map(|key| key as f32 / (KEYS - 1) as f32 * period)
        .collect();
    let tracks = (1..JOINTS)
        .map(|joint| Track {
            joint: joint_name(joint),
            property: Property::Rotation,
            interpolation: Interpolation::Linear,
            times: times.clone(),
            values: times
                .iter()
                .map(|&time| {
                    let phase = time / period * TAU - joint as f32 * lag;
                    Vec4::from(Quat::from_axis_angle(
                        axis,
                        degrees.to_radians() * phase.sin(),
                    ))
                })
                .collect(),
        })
        .collect();
    Clip::new(name.to_owned(), tracks)
}

/// Upload the figure once and register it everywhere a mesh is looked up,
/// returning its handle. A second call returns the first one's.
pub fn install_figure(world: &mut World, backend: &mut impl RenderBackend) -> MeshHandle {
    if let Some(handle) = world
        .get_resource::<Assets>()
        .and_then(|assets| assets.mesh(FIGURE))
    {
        return handle;
    }
    let mesh = figure_mesh();
    let handle = backend.load_mesh(&mesh);
    if world.get_resource::<Assets>().is_none() {
        world.insert_resource(Assets::new());
    }
    world.resource_mut::<Assets>().insert_mesh(FIGURE, handle);
    if world.get_resource::<MeshBounds>().is_none() {
        world.insert_resource(MeshBounds::default());
    }
    let mut bounds = world.resource_mut::<MeshBounds>();
    bounds.insert(handle, mesh.bounds());
    bounds.insert_geometry(handle, &mesh);
    drop(bounds);
    if world.get_resource::<AnimationLibrary>().is_none() {
        world.insert_resource(AnimationLibrary::default());
    }
    if world.get_resource::<super::Animation>().is_none() {
        world.insert_resource(super::Animation::default());
    }
    let mut library = world.resource_mut::<AnimationLibrary>();
    library.insert(handle, figure_id(), mesh.animation.as_deref());
    library.insert_graph(figure_graph_id(), &figure_graph());
    drop(library);
    handle
}

/// The id the figure's graph is installed under.
pub fn figure_graph_id() -> AssetId {
    AssetId::named("anim_graph", FIGURE)
}

/// A graph for the figure: standing in a slow sway, and moving, blended from
/// the walk into the run by `speed` in metres a second, with a crossfade each
/// way when the speed crosses a tenth of a metre a second.
pub fn figure_graph() -> AnimGraph {
    let clip = |clip: &str, threshold| BlendPoint {
        source: figure_id(),
        clip: clip.to_owned(),
        threshold,
        threshold_y: 0.0,
    };
    let moving = |test, to: &str, from: &str| GraphTransition {
        from: from.to_owned(),
        to: to.to_owned(),
        duration: 0.3,
        has_exit_time: false,
        exit_time: 0.0,
        conditions: vec![Condition {
            parameter: "speed".to_owned(),
            test,
            value: 0.1,
        }],
        interruptible: false,
    };
    AnimGraph {
        parameters: vec![GraphParameter {
            name: "speed".to_owned(),
            kind: ParameterKind::Float,
            default: 0.0,
        }],
        states: vec![
            GraphState {
                name: "Idle".to_owned(),
                motion: vec![clip("walk", 0.0)],
                blend_by: String::new(),
                blend_y: String::new(),
                speed: 0.25,
                looping: true,
                position: glam::Vec2::new(0.0, 0.0),
            },
            GraphState {
                name: "Locomotion".to_owned(),
                motion: vec![clip("walk", 1.4), clip("run", 4.0)],
                blend_by: "speed".to_owned(),
                blend_y: String::new(),
                speed: 1.0,
                looping: true,
                position: glam::Vec2::new(260.0, 0.0),
            },
        ],
        entry: "Idle".to_owned(),
        transitions: vec![
            moving(Test::Greater, "Locomotion", "Idle"),
            moving(Test::Less, "Idle", "Locomotion"),
        ],
        layers: Vec::new(),
    }
}

/// An animator playing the figure's two clips, `run` at `run` of the weight
/// and `walk` at the rest, both from `time`.
pub fn figure_animator(run: f32, time: f32) -> Animator {
    let layer = |clip: &str, weight: f32| AnimatorLayer {
        source: figure_id(),
        clip: clip.to_owned(),
        time,
        weight,
        ..AnimatorLayer::default()
    };
    Animator {
        layers: vec![layer("walk", 1.0 - run), layer("run", run)],
        graph: AssetId::NIL,
        root_motion: false,
    }
}
