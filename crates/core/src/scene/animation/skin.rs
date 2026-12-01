use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};

use super::Clip;
use crate::geom::Aabb;
use crate::scene::Transform;

/// One joint of a skeleton.
#[derive(Clone, Debug)]
pub struct Joint {
    pub name: String,
    /// Always a lower index than this joint's own: a skeleton is stored parent
    /// before child, so its model-space transforms are one pass in order.
    pub parent: Option<u16>,
    /// The joint's local transform when nothing animates it.
    pub rest: Transform,
    /// What sits between this joint and its parent that is not a joint, in the
    /// parent's space — or, for a root, between the joint and the model's
    /// origin. Usually none; a Blender armature's object transform is the
    /// common case of a root's.
    pub offset: Option<Mat4>,
}

#[derive(Clone, Debug)]
pub struct Skeleton {
    pub joints: Vec<Joint>,
    /// Model space into each joint's bind space, one a joint.
    pub inverse_binds: Vec<Mat4>,
}

/// The four joints a vertex follows and how much of each.
///
/// Four, as glTF's `JOINTS_0` carries: an influence past the fourth is rare
/// enough in real content that every engine taking this shape stops there too.
/// The weights sum to one, and an unused slot has weight zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct Influence {
    pub joints: [u16; 4],
    pub weights: [f32; 4],
}

impl Influence {
    /// `weights` renormalised to sum to one, or the whole vertex on the first
    /// joint where they sum to nothing — glTF requires a non-zero sum, and a
    /// file that breaks the rule should still draw rather than collapse to the
    /// origin.
    pub fn normalised(joints: [u16; 4], weights: [f32; 4]) -> Self {
        let weights = weights.map(|w| if w.is_finite() { w.max(0.0) } else { 0.0 });
        let sum: f32 = weights.iter().sum();
        if sum <= f32::EPSILON {
            return Self {
                joints,
                weights: [1.0, 0.0, 0.0, 0.0],
            };
        }
        Self {
            joints,
            weights: weights.map(|w| w / sum),
        }
    }

    /// The whole vertex on one joint, for geometry that follows a joint
    /// rigidly.
    pub fn rigid(joint: u16) -> Self {
        Self {
            joints: [joint, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        }
    }
}

/// A mesh's skin: the skeleton its vertices are bound to and how each vertex is.
#[derive(Clone, Debug)]
pub struct Skin {
    pub skeleton: Skeleton,
    /// One a vertex of the mesh it belongs to, in the same order.
    pub influences: Vec<Influence>,
    /// For each joint, the bind-space box of the vertices it moves at all.
    ///
    /// A skinned vertex is a weighted average of its joints' transforms of
    /// it, so it lies inside the union of those joints' transformed boxes:
    /// a posed instance's box is that union, a few dozen box transforms a
    /// frame rather than a pass over its vertices. Godot stores the same.
    pub joint_bounds: Vec<Aabb>,
}

impl Skin {
    /// The per-joint boxes for `positions` under `influences`.
    pub fn measure(
        positions: impl Iterator<Item = Vec3>,
        influences: &[Influence],
        joints: usize,
    ) -> Vec<Aabb> {
        let mut bounds = vec![Aabb::EMPTY; joints];
        for (position, influence) in positions.zip(influences) {
            let point = Aabb::from_points([position]);
            for (&joint, &weight) in influence.joints.iter().zip(&influence.weights) {
                if weight > 0.0
                    && let Some(slot) = bounds.get_mut(usize::from(joint))
                {
                    *slot = slot.union(&point);
                }
            }
        }
        bounds
    }
}

/// What a mesh asset carries besides its triangles.
///
/// Both halves are optional and independent: a character has a skin and
/// usually clips, and a clip library is clips and no mesh at all — it binds to
/// whichever skeleton plays it, by joint name.
#[derive(Clone, Debug, Default)]
pub struct MeshAnimation {
    pub skin: Option<Skin>,
    pub clips: Vec<Clip>,
}

impl MeshAnimation {
    /// The same for a mesh whose positions were multiplied by `scale`: every
    /// length is, and no angle or ratio. See `ImportSettings::scale`.
    pub fn scaled(&self, scale: f32) -> Self {
        let translate = |m: Mat4| {
            let mut m = m;
            m.w_axis = (m.w_axis.truncate() * scale).extend(m.w_axis.w);
            m
        };
        let mut out = self.clone();
        if let Some(skin) = &mut out.skin {
            for joint in &mut skin.skeleton.joints {
                joint.rest.translation *= scale;
                joint.offset = joint.offset.map(translate);
            }
            for inverse in &mut skin.skeleton.inverse_binds {
                *inverse = translate(*inverse);
            }
            for bounds in &mut skin.joint_bounds {
                if bounds.is_valid() {
                    *bounds = Aabb {
                        min: bounds.min * scale,
                        max: bounds.max * scale,
                    };
                }
            }
        }
        for track in out.clips.iter_mut().flat_map(|clip| &mut clip.tracks) {
            if track.property == super::Property::Translation {
                for value in &mut track.values {
                    *value *= scale;
                }
            }
        }
        out
    }
}
