use glam::{Affine3A, Mat4, Quat, Vec3, Vec3A, Vec4};

use super::{Clip, Property, Skin};
use crate::geom::Aabb;

const NO_PARENT: u16 = u16::MAX;

/// A skeleton in the shape evaluation reads it: flat arrays in parent-first
/// order, built once per skinned mesh and shared by every instance of it.
#[derive(Debug)]
pub struct Rig {
    pub names: Vec<String>,
    parents: Vec<u16>,
    offsets: Vec<Option<Affine3A>>,
    inverse_binds: Vec<Affine3A>,
    rest_translation: Vec<Vec3A>,
    rest_rotation: Vec<Quat>,
    rest_scale: Vec<Vec3A>,
    joint_bounds: Vec<Aabb>,
}

/// A clip's tracks matched to one rig's joints, as `(track, joint)` pairs.
/// Tracks naming a joint the rig does not have are left out.
#[derive(Debug, Default)]
pub struct ClipBinding {
    pub tracks: Vec<(u32, u16)>,
}

impl Rig {
    pub fn new(skin: &Skin) -> Self {
        let joints = &skin.skeleton.joints;
        Self {
            names: joints.iter().map(|joint| joint.name.clone()).collect(),
            parents: joints
                .iter()
                .map(|joint| joint.parent.unwrap_or(NO_PARENT))
                .collect(),
            offsets: joints
                .iter()
                .map(|joint| joint.offset.map(Affine3A::from_mat4))
                .collect(),
            inverse_binds: (0..joints.len())
                .map(|index| {
                    let matrix = skin
                        .skeleton
                        .inverse_binds
                        .get(index)
                        .copied()
                        .unwrap_or(Mat4::IDENTITY);
                    Affine3A::from_mat4(matrix)
                })
                .collect(),
            rest_translation: joints
                .iter()
                .map(|joint| joint.rest.translation.into())
                .collect(),
            rest_rotation: joints.iter().map(|joint| joint.rest.rotation).collect(),
            rest_scale: joints.iter().map(|joint| joint.rest.scale.into()).collect(),
            joint_bounds: skin.joint_bounds.clone(),
        }
    }

    pub fn joint_count(&self) -> usize {
        self.names.len()
    }

    pub fn joint(&self, name: &str) -> Option<u16> {
        self.names
            .iter()
            .position(|joint| joint == name)
            .map(|index| index as u16)
    }

    pub fn parent(&self, joint: u16) -> Option<u16> {
        let parent = self.parents[usize::from(joint)];
        (parent != NO_PARENT).then_some(parent)
    }

    /// `joint`'s model-space transform in the rest pose, for something that
    /// follows a joint of a mesh nothing animates.
    pub fn rest_model(&self, joint: u16) -> Affine3A {
        self.model_of(joint, |_| None)
    }

    /// `joint`'s rest transform as `(scale, rotation, translation)`.
    pub(super) fn rest_local(&self, joint: u16) -> (Vec3, Quat, Vec3) {
        let index = usize::from(joint);
        (
            Vec3::from(self.rest_scale[index]),
            self.rest_rotation[index],
            Vec3::from(self.rest_translation[index]),
        )
    }

    /// The first joint with no parent: what root motion moves by unless an
    /// animator names another.
    pub fn root(&self) -> Option<u16> {
        self.parents
            .iter()
            .position(|&parent| parent == NO_PARENT)
            .map(|joint| joint as u16)
    }

    /// `joint`'s model-space transform with the local transforms `local`
    /// gives, the rest pose's where it gives none.
    pub(super) fn model_of(&self, joint: u16, local: impl Fn(u16) -> Option<Affine3A>) -> Affine3A {
        let mut at = Some(joint);
        let mut model = Affine3A::IDENTITY;
        while let Some(joint) = at {
            let index = usize::from(joint);
            let mut local = local(joint).unwrap_or_else(|| {
                Affine3A::from_scale_rotation_translation(
                    Vec3::from(self.rest_scale[index]),
                    self.rest_rotation[index],
                    Vec3::from(self.rest_translation[index]),
                )
            });
            if let Some(offset) = self.offsets[index] {
                local = offset * local;
            }
            model = local * model;
            at = self.parent(joint);
        }
        model
    }

    /// Match `clip`'s tracks to this rig's joints by name.
    pub fn bind(&self, clip: &Clip) -> ClipBinding {
        ClipBinding {
            tracks: clip
                .tracks
                .iter()
                .enumerate()
                .filter_map(|(track, t)| Some((track as u32, self.joint(&t.joint)?)))
                .collect(),
        }
    }
}

/// One layer as evaluation reads it.
pub struct LayerSample<'a> {
    pub clip: &'a Clip,
    pub binding: &'a ClipBinding,
    /// Seconds into the clip, already wrapped or clamped.
    pub time: f32,
    pub weight: f32,
    /// The joint whose subtree this layer is limited to, or the whole rig.
    pub mask: Option<u16>,
}

/// Weighted sums of what the layers landing on each joint say, per property.
#[derive(Debug, Default)]
struct Sums {
    translation: Vec<Vec3A>,
    scale: Vec<Vec3A>,
    rotation: Vec<Vec4>,
    /// How much weight has landed on translation, rotation and scale: a clip
    /// need not animate all three.
    weight: Vec<Vec3A>,
}

impl Sums {
    fn new(joints: usize) -> Self {
        Self {
            translation: vec![Vec3A::ZERO; joints],
            scale: vec![Vec3A::ZERO; joints],
            rotation: vec![Vec4::ZERO; joints],
            weight: vec![Vec3A::ZERO; joints],
        }
    }

    fn clear(&mut self) {
        self.translation.fill(Vec3A::ZERO);
        self.scale.fill(Vec3A::ZERO);
        self.rotation.fill(Vec4::ZERO);
        self.weight.fill(Vec3A::ZERO);
    }
}

/// A posed skeleton: every joint's local transform, its model-space transform
/// and its skinning matrix, in arrays the length of the rig.
///
/// Every array is sized once, when an instance first meets its rig (the
/// override group's when it is first used), so a frame of evaluation
/// allocates nothing.
#[derive(Debug, Default)]
pub struct Pose {
    sums: Sums,
    /// An override layer's own samples, averaged among themselves before it
    /// is laid over `sums`; see [`begin_override`](Self::begin_override).
    over: Sums,
    overriding: bool,
    translation: Vec<Vec3A>,
    pub(super) rotation: Vec<Quat>,
    scale: Vec<Vec3A>,
    mask: Vec<bool>,
    pub model: Vec<Affine3A>,
    pub palette: Vec<Affine3A>,
}

impl Pose {
    pub fn new(rig: &Rig) -> Self {
        let joints = rig.joint_count();
        Self {
            sums: Sums::new(joints),
            over: Sums::default(),
            overriding: false,
            translation: vec![Vec3A::ZERO; joints],
            rotation: vec![Quat::IDENTITY; joints],
            scale: vec![Vec3A::ZERO; joints],
            mask: vec![false; joints],
            model: vec![Affine3A::IDENTITY; joints],
            palette: vec![Affine3A::IDENTITY; joints],
        }
    }

    /// Blend layers into this pose: [`begin`](Self::begin), one
    /// [`accumulate`](Self::accumulate) a layer, then [`finish`](Self::finish),
    /// which derives the model-space transforms and skinning matrices.
    ///
    /// Layers combine as a weighted average, per joint and per property, of
    /// what each animates: two layers at `1 - t` and `t` are a crossfade, and
    /// a layer masked to the upper body only competes there. Where the weights
    /// landing on a property sum to less than one, the rest pose takes the
    /// remainder, so a lone layer at half weight is halfway out of the rest
    /// pose rather than at full strength. An override group
    /// ([`begin_override`](Self::begin_override)) replaces what is below it
    /// instead.
    pub fn begin(&mut self) {
        self.sums.clear();
        self.overriding = false;
    }

    /// Start an override group: the layers accumulated until
    /// [`end_override`](Self::end_override) average among themselves, and the
    /// result then replaces the pose so far by the group's weight. A graph's
    /// layer is one.
    pub fn begin_override(&mut self) {
        if self.over.weight.len() != self.sums.weight.len() {
            self.over = Sums::new(self.sums.weight.len());
        } else {
            self.over.clear();
        }
        self.overriding = true;
    }

    /// Lay the group over the pose so far, by `weight`, on `mask`'s subtree
    /// or the whole rig. Linear in the sums, so the rest pose's share of what
    /// lies below is kept for [`finish`](Self::finish) to fill.
    pub fn end_override(&mut self, rig: &Rig, weight: f32, mask: Option<u16>) {
        self.overriding = false;
        if weight <= 0.0 {
            return;
        }
        self.mark(rig, mask);
        for joint in 0..rig.joint_count() {
            if mask.is_some() && !self.mask[joint] {
                continue;
            }
            let (over, sums) = (&self.over, &mut self.sums);
            let g = over.weight[joint];
            let t = &mut sums.weight[joint];
            if g.x > 0.0 {
                let w = weight * g.x.min(1.0);
                let mut below = sums.translation[joint];
                let mut total = t.x;
                if total >= 1.0 {
                    below /= total;
                    total = 1.0;
                }
                sums.translation[joint] = below * (1.0 - w) + over.translation[joint] / g.x * w;
                t.x = w + total * (1.0 - w);
            }
            if g.z > 0.0 {
                let w = weight * g.z.min(1.0);
                let mut below = sums.scale[joint];
                let mut total = t.z;
                if total >= 1.0 {
                    below /= total;
                    total = 1.0;
                }
                sums.scale[joint] = below * (1.0 - w) + over.scale[joint] / g.z * w;
                t.z = w + total * (1.0 - w);
            }
            if g.y > 0.0 {
                let w = weight * g.y.min(1.0);
                let mut below = sums.rotation[joint];
                let mut total = t.y;
                if total >= 1.0 {
                    below /= total;
                    total = 1.0;
                }
                let reference = if total > 0.0 {
                    below
                } else {
                    Vec4::from(rig.rest_rotation[joint])
                };
                let value = over.rotation[joint].normalize_or(Vec4::W);
                let value = if value.dot(reference) < 0.0 {
                    -value
                } else {
                    value
                };
                sums.rotation[joint] = below * (1.0 - w) + value * w;
                t.y = w + total * (1.0 - w);
            }
        }
    }

    /// Flag `root`'s subtree in `mask`.
    fn mark(&mut self, rig: &Rig, root: Option<u16>) {
        let Some(root) = root else {
            return;
        };
        for joint in 0..rig.joint_count() {
            let parent = rig.parents[joint];
            self.mask[joint] = joint == usize::from(root)
                || (parent != NO_PARENT && self.mask[usize::from(parent)]);
        }
    }

    /// Add one layer. `cursors` is one a track of the layer's clip; see
    /// [`Track::sample`](super::Track::sample).
    pub fn accumulate(&mut self, rig: &Rig, layer: &LayerSample<'_>, cursors: &mut [u32]) {
        if layer.weight <= 0.0 {
            return;
        }
        self.mark(rig, layer.mask);
        let w = layer.weight;
        let sums = if self.overriding {
            &mut self.over
        } else {
            &mut self.sums
        };
        for &(track, joint) in &layer.binding.tracks {
            let joint = usize::from(joint);
            if layer.mask.is_some() && !self.mask[joint] {
                continue;
            }
            let track_index = track as usize;
            let track = &layer.clip.tracks[track_index];
            let value = track.sample(layer.time, &mut cursors[track_index]);
            match track.property {
                Property::Translation => {
                    sums.translation[joint] += Vec3A::from(value.truncate()) * w;
                    sums.weight[joint].x += w;
                }
                Property::Rotation => {
                    let reference = if sums.weight[joint].y > 0.0 {
                        sums.rotation[joint]
                    } else {
                        Vec4::from(rig.rest_rotation[joint])
                    };
                    let aligned = if value.dot(reference) < 0.0 {
                        -value
                    } else {
                        value
                    };
                    sums.rotation[joint] += aligned * w;
                    sums.weight[joint].y += w;
                }
                Property::Scale => {
                    sums.scale[joint] += Vec3A::from(value.truncate()) * w;
                    sums.weight[joint].z += w;
                }
            }
        }
    }

    pub fn finish(&mut self, rig: &Rig) {
        self.finish_holding(rig, None);
    }

    /// [`finish`](Self::finish), with joint `root` held where the rest pose
    /// stands it across the ground and the way it faces there: its travel and
    /// its turn are root motion, carried by the entity instead (see
    /// `animation::root_motion`). Its height and its tilt stay in the pose.
    pub fn finish_holding(&mut self, rig: &Rig, root: Option<u16>) {
        self.blend_rest(rig);
        if let Some(root) = root {
            self.hold(rig, usize::from(root));
        }
        self.derive(rig);
    }

    fn hold(&mut self, rig: &Rig, joint: usize) {
        let offset = rig.offsets[joint].unwrap_or(Affine3A::IDENTITY);
        let local = Affine3A::from_scale_rotation_translation(
            Vec3::from(self.scale[joint]),
            self.rotation[joint],
            Vec3::from(self.translation[joint]),
        );
        let (scale, rotation, translation) = (offset * local).to_scale_rotation_translation();
        let (rest_at, rest_yaw) = super::root_motion::ground(&rig.rest_model(joint as u16));
        let rotation =
            Quat::from_rotation_y(rest_yaw - super::root_motion::yaw(rotation)) * rotation;
        let translation = Vec3::new(rest_at.x, translation.y, rest_at.z);
        let held = offset.inverse()
            * Affine3A::from_scale_rotation_translation(scale, rotation, translation);
        let (_, rotation, translation) = held.to_scale_rotation_translation();
        self.rotation[joint] = rotation;
        self.translation[joint] = translation.into();
    }

    /// Each joint's blended local transform, the rest pose taking whatever
    /// weight the layers left.
    fn blend_rest(&mut self, rig: &Rig) {
        for joint in 0..rig.joint_count() {
            let weight = self.sums.weight[joint];
            let fill = |sum: Vec3A, total: f32, rest: Vec3A| {
                if total >= 1.0 {
                    sum / total
                } else {
                    sum + rest * (1.0 - total)
                }
            };
            self.translation[joint] = fill(
                self.sums.translation[joint],
                weight.x,
                rig.rest_translation[joint],
            );
            self.scale[joint] = fill(self.sums.scale[joint], weight.z, rig.rest_scale[joint]);
            let rest = Vec4::from(rig.rest_rotation[joint]);
            let sum = self.sums.rotation[joint];
            let rotation = if weight.y >= 1.0 {
                sum
            } else {
                let rest = if rest.dot(sum) < 0.0 { -rest } else { rest };
                sum + rest * (1.0 - weight.y)
            };
            self.rotation[joint] = Quat::from_vec4(rotation.normalize_or(Vec4::W));
        }
    }

    /// Model-space transforms and skinning matrices from the local ones, in
    /// one pass over the parent-first order.
    pub(super) fn derive(&mut self, rig: &Rig) {
        for joint in 0..rig.joint_count() {
            let mut local = Affine3A::from_scale_rotation_translation(
                Vec3::from(self.scale[joint]),
                self.rotation[joint],
                Vec3::from(self.translation[joint]),
            );
            if let Some(offset) = rig.offsets[joint] {
                local = offset * local;
            }
            let parent = rig.parents[joint];
            self.model[joint] = if parent == NO_PARENT {
                local
            } else {
                self.model[usize::from(parent)] * local
            };
            self.palette[joint] = self.model[joint] * rig.inverse_binds[joint];
        }
    }

    /// The box the posed mesh fits in, in model space: the union of each
    /// joint's bind-space box under its skinning matrix. See
    /// [`Skin::joint_bounds`].
    pub fn bounds(&self, rig: &Rig) -> Aabb {
        let mut bounds = Aabb::EMPTY;
        for (palette, joint) in self.palette.iter().zip(&rig.joint_bounds) {
            if joint.is_valid() {
                bounds = bounds.union(&joint.transformed(&Mat4::from(*palette)));
            }
        }
        bounds
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::Transform;
    use crate::scene::animation::{Interpolation, Joint, Skeleton, Track};

    /// A chain of three joints, `hips`, `spine`, `arm`, and a clip holding
    /// every one of them turned `degrees` about Z.
    fn chain() -> Rig {
        let joint = |name: &str, parent| Joint {
            name: name.into(),
            parent,
            rest: Transform::default(),
            offset: None,
        };
        Rig::new(&Skin {
            skeleton: Skeleton {
                joints: vec![
                    joint("hips", None),
                    joint("spine", Some(0)),
                    joint("arm", Some(1)),
                ],
                inverse_binds: vec![Mat4::IDENTITY; 3],
            },
            influences: Vec::new(),
            joint_bounds: vec![Aabb::EMPTY; 3],
        })
    }

    fn turned(degrees: f32) -> Clip {
        let rotation = Vec4::from(Quat::from_rotation_z(degrees.to_radians()));
        Clip::new(
            format!("{degrees}"),
            ["hips", "spine", "arm"]
                .map(|joint| Track {
                    joint: joint.into(),
                    property: Property::Rotation,
                    interpolation: Interpolation::Step,
                    times: vec![0.0],
                    values: vec![rotation],
                })
                .to_vec(),
        )
    }

    fn angles(rig: &Rig, over: f32, mask: Option<u16>) -> Vec<f32> {
        let (base, top) = (turned(10.0), turned(90.0));
        let (base_binding, top_binding) = (rig.bind(&base), rig.bind(&top));
        let mut pose = Pose::new(rig);
        pose.begin();
        let sample = |clip, binding| LayerSample {
            clip,
            binding,
            time: 0.0,
            weight: 1.0,
            mask: None,
        };
        pose.accumulate(rig, &sample(&base, &base_binding), &mut [0; 3]);
        pose.begin_override();
        pose.accumulate(rig, &sample(&top, &top_binding), &mut [0; 3]);
        pose.end_override(rig, over, mask);
        pose.finish(rig);
        pose.rotation
            .iter()
            .map(|rotation| rotation.to_axis_angle().1.to_degrees())
            .collect()
    }

    /// A layer overrides what is under its mask by its weight — at one it is
    /// the whole pose there, not half of it as an average would make it — and
    /// leaves everything else alone.
    #[test]
    fn an_override_replaces_the_pose_under_its_mask_by_its_weight() {
        let rig = chain();
        let spine = rig.joint("spine");
        let close = |got: Vec<f32>, want: [f32; 3]| {
            assert!(
                got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-3),
                "{got:?} against {want:?}"
            );
        };
        close(angles(&rig, 1.0, spine), [10.0, 90.0, 90.0]);
        close(angles(&rig, 0.5, spine), [10.0, 50.0, 50.0]);
        close(angles(&rig, 0.0, spine), [10.0, 10.0, 10.0]);
        close(angles(&rig, 1.0, None), [90.0, 90.0, 90.0]);
    }
}
