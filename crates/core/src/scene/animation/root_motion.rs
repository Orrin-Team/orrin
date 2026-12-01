//! Root motion: a clip's travel across the ground moving the entity, rather
//! than the mesh walking away from it.
//!
//! With `Animator::root_motion` on, the skeleton's root (its first joint with
//! no parent) is held in the pose where the rest pose stands it across the
//! ground and the way it faces there, and what the clips did to it — the
//! horizontal travel and the turn about the up axis — is added to the
//! entity's transform instead. Its height and its tilt stay in the pose, so a
//! jump still leaves the ground and a stumble still leans: Unity's generic
//! root motion with the vertical baked into the pose, which is its default.
//!
//! **A delta is measured in the root's own heading.** Each clip's travel
//! between last frame's time and this one's is taken relative to where the
//! root faced at the start of the step, so a walk that turns as it goes
//! curves rather than sliding sideways, and a looping clip that wraps adds
//! the end of the pass to the start of the next. Every clip in the pose — the
//! layers, the clips of a blend space, both states of a crossfade — gives a
//! delta, and they are averaged by the weight each has in the pose, as the
//! pose itself is.
//!
//! **The entity is moved by its `LocalTransform`**, after the sweep and
//! before the pose is evaluated. A dynamic rigid body would be teleported by
//! that, so a body moved by root motion is kinematic, or a script reads the
//! motion and drives the body itself.

use glam::{Affine3A, Quat, Vec3};

use super::{Clip, ClipBinding, Property, Rig};

/// A step of root motion in the frame the root faced when it began: the
/// travel across the ground, in metres of model space, and the turn about the
/// up axis, in radians.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RootDelta {
    pub translation: Vec3,
    pub yaw: f32,
}

impl RootDelta {
    /// This step followed by `next`, which began facing where this one ended.
    fn then(self, next: Self) -> Self {
        Self {
            translation: self.translation + Quat::from_rotation_y(self.yaw) * next.translation,
            yaw: self.yaw + next.yaw,
        }
    }

    pub(super) fn scaled(self, weight: f32) -> Self {
        Self {
            translation: self.translation * weight,
            yaw: self.yaw * weight,
        }
    }

    pub(super) fn add(self, other: Self) -> Self {
        Self {
            translation: self.translation + other.translation,
            yaw: self.yaw + other.yaw,
        }
    }
}

/// The angle `rotation` turns its forward (+Z) about the up axis.
pub fn yaw(rotation: Quat) -> f32 {
    let forward = rotation * Vec3::Z;
    forward.x.atan2(forward.z)
}

/// Where `model` stands on the ground, its height dropped, and its yaw.
pub fn ground(model: &Affine3A) -> (Vec3, f32) {
    let (_, rotation, translation) = model.to_scale_rotation_translation();
    (Vec3::new(translation.x, 0.0, translation.z), yaw(rotation))
}

/// The root's model-space transform in `clip` at `time`.
fn root_at(rig: &Rig, clip: &Clip, binding: &ClipBinding, root: u16, time: f32) -> Affine3A {
    let mut local = rig.rest_local(root);
    for &(track, joint) in &binding.tracks {
        if joint != root {
            continue;
        }
        let track = &clip.tracks[track as usize];
        let value = track.sample(time, &mut 0);
        match track.property {
            Property::Translation => local.2 = value.truncate(),
            Property::Rotation => local.1 = Quat::from_vec4(value).normalize(),
            Property::Scale => local.0 = value.truncate(),
        }
    }
    rig.model_of(root, |joint| {
        (joint == root)
            .then(|| Affine3A::from_scale_rotation_translation(local.0, local.1, local.2))
    })
}

/// The root's travel and turn from `from` to `to`, seconds in one pass.
fn segment(
    rig: &Rig,
    clip: &Clip,
    binding: &ClipBinding,
    root: u16,
    from: f32,
    to: f32,
) -> RootDelta {
    let (start, start_yaw) = ground(&root_at(rig, clip, binding, root, from));
    let (end, end_yaw) = ground(&root_at(rig, clip, binding, root, to));
    let turn = (end_yaw - start_yaw + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU)
        - std::f32::consts::PI;
    RootDelta {
        translation: Quat::from_rotation_y(-start_yaw) * (end - start),
        yaw: turn,
    }
}

/// The root's motion in `clip` (`duration` seconds long) as its playhead moves
/// from `from` to `to`, unwrapped seconds as `events::crossed` takes them. A
/// move past the end of a looping clip is the rest of this pass and then the
/// start of the next; one longer than a pass is cut to its last pass.
#[allow(
    clippy::too_many_arguments,
    reason = "the clip, its binding and its playhead are each needed and none bundles the rest"
)]
pub fn delta(
    rig: &Rig,
    clip: &Clip,
    binding: &ClipBinding,
    root: u16,
    duration: f32,
    looping: bool,
    from: f32,
    to: f32,
) -> RootDelta {
    if duration <= 0.0 || from == to {
        return RootDelta::default();
    }
    if !looping {
        return segment(rig, clip, binding, root, from, to);
    }
    let from = if (to - from).abs() > duration {
        if to > from {
            to - duration
        } else {
            to + duration
        }
    } else {
        from
    };
    let pass = |time: f32| (time / duration).floor();
    let (start, end) = (pass(from), pass(to));
    let (a, b) = (from - start * duration, to - end * duration);
    if start == end {
        return segment(rig, clip, binding, root, a, b);
    }
    if to > from {
        segment(rig, clip, binding, root, a, duration)
            .then(segment(rig, clip, binding, root, 0.0, b))
    } else {
        segment(rig, clip, binding, root, a, 0.0)
            .then(segment(rig, clip, binding, root, duration, b))
    }
}

#[cfg(test)]
mod tests {

    use glam::{Quat, Vec3, Vec4};
    use orrin_ecs::World;
    use orrin_registry::AssetId;

    use crate::geom::Aabb;
    use crate::scene::animation::{
        Animation, AnimationLibrary, Clip, Interpolation, Joint, MeshAnimation, Property, Skeleton,
        Skin, Track, animate,
    };
    use crate::scene::{Animator, AnimatorLayer, LocalTransform, MeshHandle, Transform};

    /// A one-joint skeleton and a looping one-second clip that walks its root
    /// a metre forward and turns it `turn` radians.
    fn walker(world: &mut World, turn: f32) -> AssetId {
        let asset = AssetId::named("mesh", "walker");
        let skin = Skin {
            skeleton: Skeleton {
                joints: vec![Joint {
                    name: "root".into(),
                    parent: None,
                    rest: Transform::default(),
                    offset: None,
                }],
                inverse_binds: vec![glam::Mat4::IDENTITY],
            },
            influences: Vec::new(),
            joint_bounds: vec![Aabb::EMPTY],
        };
        let track = |property, values: Vec<Vec4>| Track {
            joint: "root".into(),
            property,
            interpolation: Interpolation::Linear,
            times: vec![0.0, 1.0],
            values,
        };
        let clip = Clip::new(
            "walk".into(),
            vec![
                track(Property::Translation, vec![Vec4::ZERO, Vec4::Z]),
                track(
                    Property::Rotation,
                    vec![
                        Vec4::from(Quat::IDENTITY),
                        Vec4::from(Quat::from_rotation_y(turn)),
                    ],
                ),
            ],
        );
        let mut library = AnimationLibrary::default();
        library.insert(
            MeshHandle(0),
            asset,
            Some(&MeshAnimation {
                skin: Some(skin),
                clips: vec![clip],
            }),
        );
        world.insert_resource(library);
        world.insert_resource(Animation::default());
        asset
    }

    /// `steps` frames of a tenth of a second.
    fn carried(turn: f32, facing: Quat, steps: usize) -> (Transform, Vec3) {
        let mut world = World::new();
        let asset = walker(&mut world, turn);
        let entity = world.spawn();
        world.insert(entity, MeshHandle(0));
        world.insert(
            entity,
            LocalTransform(Transform {
                rotation: facing,
                ..Transform::default()
            }),
        );
        world.insert(
            entity,
            Animator {
                layers: vec![AnimatorLayer {
                    source: asset,
                    clip: "walk".into(),
                    ..AnimatorLayer::default()
                }],
                graph: AssetId::NIL,
                root_motion: true,
            },
        );
        animate(&world, 0.0, false);
        for _ in 0..steps {
            animate(&world, 0.1, true);
        }
        let transform = world.get::<LocalTransform>(entity).unwrap().0;
        let animation = world.resource::<Animation>();
        let (rig, model) = animation.joints(entity).unwrap();
        let root = Vec3::from(model[usize::from(rig.root().unwrap())].translation);
        (transform, root)
    }

    /// A straight walk carries its entity a metre a second along the way the
    /// entity faces, through every wrap of the loop, while the mesh's root
    /// stays on the entity.
    #[test]
    fn a_walk_carries_its_entity_the_way_it_faces() {
        let facing = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        let (transform, root) = carried(0.0, facing, 15);
        assert!(
            transform
                .translation
                .abs_diff_eq(Vec3::new(1.5, 0.0, 0.0), 1e-4),
            "{}",
            transform.translation
        );
        assert!(
            root.abs_diff_eq(Vec3::ZERO, 1e-5),
            "the root is held: {root}"
        );
    }

    /// A clip that turns as it walks turns the entity by as much, and its
    /// path curves: a quarter turn a second for four seconds comes back to
    /// where it started, facing the way it set off.
    #[test]
    fn a_turning_walk_curves_and_turns_its_entity() {
        let (transform, root) = carried(std::f32::consts::FRAC_PI_2, Quat::IDENTITY, 40);
        assert!(
            transform.translation.length() < 0.2,
            "a square of quarter turns closes: {}",
            transform.translation
        );
        let (_, yaw) = super::ground(&glam::Affine3A::from_quat(transform.rotation));
        assert!(
            yaw.abs() < 1e-3 || (yaw.abs() - std::f32::consts::TAU).abs() < 1e-3,
            "{yaw}"
        );
        assert!(root.abs_diff_eq(Vec3::ZERO, 1e-5), "{root}");
    }
}
