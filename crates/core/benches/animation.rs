//! Animation's CPU half as `simulate` runs it: one `animate` a frame, at 60
//! fps, over characters each blending two clips.
//!
//! A character here is what a shipped one is shaped like rather than the
//! engine's own six-joint figure: a hundred joints in a tree, every joint
//! animated in translation, rotation and scale by both clips, thirty keys a
//! second. Two groups:
//!
//! - `blend`: both layers at half weight — sampling twice and the weighted
//!   average, which is a crossfade's frame.
//! - `masked`: the second layer limited to half the skeleton, which adds the
//!   per-layer subtree walk.

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use glam::{Mat4, Quat, Vec3, Vec4};

use orrin_core::geom::Aabb;
use orrin_core::scene::animation::{
    Animation, AnimationLibrary, Clip, Interpolation, Joint, MeshAnimation, Property, Skeleton,
    Skin, Track, animate,
};
use orrin_core::scene::{Animator, AnimatorLayer, MeshHandle, Transform};
use orrin_ecs::World;
use orrin_registry::AssetId;

const JOINTS: usize = 100;
const KEYS: usize = 31;
const COUNTS: [usize; 3] = [1, 100, 1_000];

fn name(joint: usize) -> String {
    format!("joint_{joint}")
}

fn clip(clip: &str, phase: f32) -> Clip {
    let times: Vec<f32> = (0..KEYS).map(|k| k as f32 / (KEYS - 1) as f32).collect();
    let mut tracks = Vec::new();
    for joint in 0..JOINTS {
        for property in [Property::Translation, Property::Rotation, Property::Scale] {
            let values = times
                .iter()
                .map(|&t| {
                    let a = (t * std::f32::consts::TAU + phase + joint as f32 * 0.1).sin();
                    match property {
                        Property::Translation => Vec4::new(a * 0.01, 0.1, 0.0, 0.0),
                        Property::Rotation => Vec4::from(Quat::from_rotation_z(a * 0.3)),
                        Property::Scale => Vec4::new(1.0, 1.0 + a * 0.01, 1.0, 0.0),
                    }
                })
                .collect();
            tracks.push(Track {
                joint: name(joint),
                property,
                interpolation: Interpolation::Linear,
                times: times.clone(),
                values,
            });
        }
    }
    Clip::new(clip.to_owned(), tracks)
}

fn library() -> (AnimationLibrary, AssetId) {
    let joints = (0..JOINTS)
        .map(|joint| Joint {
            name: name(joint),
            // A tree four children wide, as a hand or a spine's branches are.
            parent: joint.checked_sub(1).map(|j| (j / 4) as u16),
            rest: Transform::from_translation(Vec3::Y * 0.1),
            offset: None,
        })
        .collect();
    let skin = Skin {
        skeleton: Skeleton {
            joints,
            inverse_binds: vec![Mat4::IDENTITY; JOINTS],
        },
        influences: Vec::new(),
        joint_bounds: vec![
            Aabb {
                min: glam::Vec3A::splat(-0.1),
                max: glam::Vec3A::splat(0.1),
            };
            JOINTS
        ],
    };
    let id = AssetId::named("mesh", "bench_character");
    let mut library = AnimationLibrary::default();
    library.insert(
        MeshHandle(0),
        id,
        Some(&MeshAnimation {
            skin: Some(skin),
            clips: vec![clip("a", 0.0), clip("b", 1.0)],
        }),
    );
    (library, id)
}

fn world(count: usize, mask: &str) -> World {
    let (library, id) = library();
    let mut world = World::new();
    world.insert_resource(library);
    world.insert_resource(Animation::default());
    let layer = |clip: &str, mask: &str| AnimatorLayer {
        source: id,
        clip: clip.to_owned(),
        weight: 0.5,
        mask: mask.to_owned(),
        ..AnimatorLayer::default()
    };
    for index in 0..count {
        let entity = world.spawn();
        world.insert(entity, MeshHandle(0));
        world.insert(
            entity,
            Animator {
                layers: vec![
                    AnimatorLayer {
                        time: index as f32 * 0.013,
                        ..layer("a", "")
                    },
                    layer("b", mask),
                ],
                graph: AssetId::NIL,
                root_motion: false,
            },
        );
    }
    world
}

fn bench(c: &mut Criterion) {
    for (group, mask) in [("blend", ""), ("masked", "joint_1")] {
        let mut group = c.benchmark_group(group);
        for count in COUNTS {
            let world = world(count, mask);
            // The first frame sizes every pose and binds every clip; what is
            // measured is the frames after.
            animate(&world, 1.0 / 60.0, true);
            group.throughput(Throughput::Elements(count as u64));
            group.bench_function(format!("{count}"), |b| {
                b.iter(|| animate(&world, 1.0 / 60.0, true));
            });
        }
        group.finish();
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);
