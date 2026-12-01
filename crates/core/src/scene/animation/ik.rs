//! Inverse kinematics: the evaluated pose bent toward targets, from
//! [`AnimatorIk`](crate::scene::AnimatorIk).
//!
//! Two solvers, both analytic and both a handful of quaternions a goal: a
//! two-bone limb (a joint, its parent and its grandparent — a leg to a
//! foothold, an arm to a handle) and a look-at (one joint turned so an axis
//! of its own points at the goal). They are what Unity's `OnAnimatorIK` and
//! Godot's `TwoBoneIK3D` and `LookAtModifier3D` give, and what a game needs
//! most of IK; an iterative chain of any length (FABRIK, CCD) is not here.
//!
//! **Run after the blend, before the skin.** A goal rotates its joints' local
//! transforms and the model-space pass runs again, so everything below them
//! follows, and the skin pass, the bounds and the bone attachments all see the
//! solved pose. Goals run in order, each on the pose the last left.
//!
//! **The limb is solved in the plane it already bends in.** The middle joint
//! bends the way the animation bends it unless a hint says which way, which
//! is what keeps a knee from flipping backwards when the leg is straight and
//! the plane is undefined. A goal beyond the limb's reach straightens it
//! toward the goal rather than stretching it.

use glam::{Quat, Vec3};

use super::{Pose, Rig};
use crate::scene::IkKind;

/// One goal, resolved for a frame: its joints on the rig and its target in
/// the entity's model space.
#[derive(Clone, Copy, Debug)]
pub(super) struct IkJob {
    pub kind: IkKind,
    /// `[root, middle, end]` of a limb; a look-at's joint is the last.
    pub joints: [u16; 3],
    pub target: Vec3,
    pub weight: f32,
    pub hint: Vec3,
}

/// The joints a goal on `joint` moves: the limb ending at it, or the joint
/// alone for a look-at (repeated, so the array has one shape).
pub(super) fn joints_of(rig: &Rig, kind: IkKind, joint: &str) -> Option<[u16; 3]> {
    let end = rig.joint(joint)?;
    match kind {
        IkKind::LookAt => Some([end; 3]),
        IkKind::TwoBone => {
            let middle = rig.parent(end)?;
            Some([rig.parent(middle)?, middle, end])
        }
    }
}

/// Bend `pose` toward `job`'s goal and derive it again.
pub(super) fn solve(pose: &mut Pose, rig: &Rig, job: &IkJob) {
    let weight = job.weight.clamp(0.0, 1.0);
    if weight <= 0.0 {
        return;
    }
    match job.kind {
        IkKind::TwoBone => two_bone(pose, rig, job, weight),
        IkKind::LookAt => look_at(pose, job, weight),
    }
    pose.derive(rig);
}

fn position(pose: &Pose, joint: u16) -> Vec3 {
    Vec3::from(pose.model[usize::from(joint)].translation)
}

fn global_rotation(pose: &Pose, joint: u16) -> Quat {
    let (_, rotation, _) = pose.model[usize::from(joint)].to_scale_rotation_translation();
    rotation
}

/// Turn `joint` by `turn`, a rotation in model space, by `weight`.
fn turn_local(pose: &mut Pose, joint: u16, turn: Quat, weight: f32) {
    let global = global_rotation(pose, joint);
    let local = global.inverse() * turn * global;
    let index = usize::from(joint);
    let target = (pose.rotation[index] * local).normalize();
    pose.rotation[index] = pose.rotation[index].slerp(target, weight);
}

/// The law of cosines in the limb's own plane, after Daniel Holden's
/// "Simple Two Joint IK": open or close the middle joint until the end can
/// reach as far as the goal, then swing the whole limb onto it.
fn two_bone(pose: &mut Pose, rig: &Rig, job: &IkJob, weight: f32) {
    let [root, middle, end] = job.joints;
    let (a, b, c) = (
        position(pose, root),
        position(pose, middle),
        position(pose, end),
    );
    let upper = (b - a).length();
    let lower = (c - b).length();
    if upper < 1e-6 || lower < 1e-6 {
        return;
    }
    let reach = (job.target - a)
        .length()
        .clamp(1e-4, (upper + lower) * (1.0 - 1e-4));

    let law = |opposite: f32, x: f32, y: f32| {
        ((x * x + y * y - opposite * opposite) / (2.0 * x * y))
            .clamp(-1.0, 1.0)
            .acos()
    };
    let at_root = law(lower, upper, reach);
    let at_middle = law(reach, upper, lower);

    let bend = if job.hint.length_squared() > 1e-8 {
        job.hint
    } else {
        b - a
    };
    let mut axis = (c - a).cross(bend);
    if axis.length_squared() < 1e-10 {
        axis = (c - a).any_orthogonal_vector();
    }
    let axis = axis.normalize();
    // Signed about the axis, positive with the middle joint on the bend's
    // side, so a limb bent the other way is turned over rather than bent
    // further the wrong way.
    let signed = |from: Vec3, to: Vec3| {
        let (from, to) = (from.normalize_or_zero(), to.normalize_or_zero());
        from.cross(to).dot(axis).atan2(from.dot(to))
    };
    let at_root_now = signed(c - a, b - a);
    let at_middle_now = signed(a - b, c - b);
    // A positive turn about the axis widens both signed angles.
    let open = Quat::from_axis_angle(axis, at_root - at_root_now);
    let fold = Quat::from_axis_angle(axis, at_middle - at_middle_now);
    turn_local(pose, root, open, weight);
    pose.derive(rig);
    turn_local(pose, middle, fold, weight);
    pose.derive(rig);

    let c = position(pose, end);
    let a = position(pose, root);
    let swing = Quat::from_rotation_arc(
        (c - a).normalize_or(Vec3::Z),
        (job.target - a).normalize_or(Vec3::Z),
    );
    turn_local(pose, root, swing, weight);
}

fn look_at(pose: &mut Pose, job: &IkJob, weight: f32) {
    let joint = job.joints[2];
    let at = position(pose, joint);
    let toward = job.target - at;
    if toward.length_squared() < 1e-10 || job.hint.length_squared() < 1e-10 {
        return;
    }
    let facing = global_rotation(pose, joint) * job.hint.normalize();
    let turn = Quat::from_rotation_arc(facing.normalize_or(Vec3::Z), toward.normalize());
    turn_local(pose, joint, turn, weight);
}

#[cfg(test)]
mod tests {
    use glam::Mat4;

    use super::*;
    use crate::geom::Aabb;
    use crate::scene::Transform;
    use crate::scene::animation::{Joint, Skeleton, Skin};

    /// A leg: a hip at the origin, a knee half a metre down and bent a little
    /// forward, an ankle half a metre below that.
    fn leg() -> (Rig, Pose) {
        let joint = |name: &str, parent, translation: Vec3| Joint {
            name: name.into(),
            parent,
            rest: Transform {
                translation,
                ..Transform::default()
            },
            offset: None,
        };
        let rig = Rig::new(&Skin {
            skeleton: Skeleton {
                joints: vec![
                    joint("hip", None, Vec3::ZERO),
                    joint("knee", Some(0), Vec3::new(0.0, -0.5, 0.05)),
                    joint("ankle", Some(1), Vec3::new(0.0, -0.5, -0.05)),
                ],
                inverse_binds: vec![Mat4::IDENTITY; 3],
            },
            influences: Vec::new(),
            joint_bounds: vec![Aabb::EMPTY; 3],
        });
        let mut pose = Pose::new(&rig);
        pose.begin();
        pose.finish(&rig);
        (rig, pose)
    }

    fn job(rig: &Rig, target: Vec3, hint: Vec3) -> IkJob {
        IkJob {
            kind: IkKind::TwoBone,
            joints: joints_of(rig, IkKind::TwoBone, "ankle").unwrap(),
            target,
            weight: 1.0,
            hint,
        }
    }

    /// The foot lands on a reachable goal, both bones keep their length, the
    /// knee bends the way the hint says, and a goal out of reach straightens
    /// the leg toward it rather than stretching it.
    #[test]
    fn a_limb_reaches_its_goal_and_bends_the_way_it_is_told() {
        let (rig, base) = leg();
        let lengths = |pose: &Pose| {
            let p = |j| position(pose, j);
            ((p(1) - p(0)).length(), (p(2) - p(1)).length())
        };
        let rest = lengths(&base);
        for (target, hint) in [
            (Vec3::new(0.2, -0.7, 0.1), Vec3::Z),
            (Vec3::new(-0.3, -0.4, 0.3), Vec3::Z),
            (Vec3::new(0.0, -0.6, 0.0), Vec3::NEG_Z),
        ] {
            let (_, mut pose) = leg();
            solve(&mut pose, &rig, &job(&rig, target, hint));
            let foot = position(&pose, 2);
            assert!(foot.abs_diff_eq(target, 1e-3), "{foot} against {target}");
            let (upper, lower) = lengths(&pose);
            assert!((upper - rest.0).abs() < 1e-4 && (lower - rest.1).abs() < 1e-4);
            let knee = position(&pose, 1);
            let side = (knee - target * 0.5).dot(hint);
            assert!(side > 0.0, "the knee bends toward {hint}: {knee}");
        }

        let (_, mut pose) = leg();
        let far = Vec3::new(0.0, -3.0, 1.0);
        solve(&mut pose, &rig, &job(&rig, far, Vec3::Z));
        let foot = position(&pose, 2);
        assert!((foot.length() - (rest.0 + rest.1)).abs() < 1e-2, "{foot}");
        assert!(
            foot.normalize().abs_diff_eq(far.normalize(), 1e-2),
            "{foot}"
        );
    }

    /// A look-at points the joint's axis at the goal, and at half weight
    /// halfway.
    #[test]
    fn a_look_at_points_its_axis_at_the_goal() {
        let (rig, _) = leg();
        let look = |weight| {
            let (_, mut pose) = leg();
            solve(
                &mut pose,
                &rig,
                &IkJob {
                    kind: IkKind::LookAt,
                    joints: [0; 3],
                    target: Vec3::new(1.0, 0.0, 0.0),
                    weight,
                    hint: Vec3::Z,
                },
            );
            global_rotation(&pose, 0) * Vec3::Z
        };
        assert!(look(1.0).abs_diff_eq(Vec3::X, 1e-4));
        let half = look(0.5);
        assert!((half.angle_between(Vec3::Z) - std::f32::consts::FRAC_PI_4).abs() < 1e-3);
    }
}
