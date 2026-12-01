use glam::Vec3;
use orrin_registry::{AssetId, EntityId, Reflect};

/// Plays clips on the skeleton of the entity's skinned mesh.
///
/// The authored half of animation: which clips, where in them, how fast and
/// how much of each. The pose itself is runtime state in
/// [`Animation`](crate::scene::animation::Animation), derived from this every
/// frame. An entity with a skinned mesh and no `Animator` draws its bind pose
/// through the static path and pays nothing for having a skeleton.
#[derive(Clone, Debug, Default, PartialEq, Reflect)]
pub struct Animator {
    /// Blended as a weighted average per joint. See
    /// [`Pose::begin`](crate::scene::animation::Pose::begin).
    pub layers: Vec<AnimatorLayer>,
    /// An animation graph that plays in place of `layers`, or nil for none.
    /// See `scene::animation::graph`.
    #[reflect(default)]
    pub graph: AssetId,
    /// Whether the skeleton's root carries the entity: its travel and turn
    /// move this entity's transform rather than the mesh away from it. See
    /// `scene::animation::root_motion`.
    #[reflect(default)]
    pub root_motion: bool,
}

/// One clip, playing.
#[derive(Clone, Debug, PartialEq, Reflect)]
pub struct AnimatorLayer {
    /// The mesh asset the clip is in, which need not be the one being animated.
    pub source: AssetId,
    pub clip: String,
    /// Seconds into the clip. Advanced on game time while the game plays, and
    /// left where it is set otherwise, so the editor shows this moment.
    pub time: f32,
    pub speed: f32,
    pub looping: bool,
    pub weight: f32,
    /// How fast the weight moves while the game plays, per second, stopping
    /// at nought or one: a crossfade is one layer fading in while the others
    /// fade out.
    #[reflect(default)]
    pub fade: f32,
    /// A joint whose subtree is all this layer animates; empty for the whole
    /// skeleton.
    #[reflect(default)]
    pub mask: String,
}

impl Default for AnimatorLayer {
    fn default() -> Self {
        Self {
            source: AssetId::NIL,
            clip: String::new(),
            time: 0.0,
            speed: 1.0,
            looping: true,
            weight: 1.0,
            fade: 0.0,
            mask: String::new(),
        }
    }
}

/// Places its entity at one joint of its parent's skeleton.
///
/// On a child of an animated entity: after the pose is evaluated, its local
/// transform is set to the joint's model-space transform, and propagation does
/// the rest. Godot's `BoneAttachment3D`; the way to hang a sword in a hand
/// without making the hand an entity.
#[derive(Clone, Debug, Default, PartialEq, Reflect)]
pub struct BoneAttachment {
    pub joint: String,
}

/// Bends the animated pose toward targets after it is evaluated: a leg to a
/// foothold, an arm to a handle, a head toward what it watches.
///
/// On the entity whose [`Animator`] it adjusts. Each goal is solved in the
/// order listed, in the entity's model space, after the clips are blended and
/// before the pose is skinned, so the shadows, the bounds and anything at a
/// [`BoneAttachment`] see the adjusted pose. See `scene::animation::ik`.
#[derive(Clone, Debug, Default, PartialEq, Reflect)]
pub struct AnimatorIk {
    pub goals: Vec<IkGoal>,
}

/// One target for one joint.
#[derive(Clone, Debug, PartialEq, Reflect)]
pub struct IkGoal {
    pub kind: IkKind,
    /// The joint the goal is about: the end of a two-bone chain (a foot, a
    /// hand), whose parent and grandparent bend, or the joint that looks.
    pub joint: String,
    /// The entity whose position is the goal; nil to use
    /// [`position`](Self::position) instead.
    #[reflect(default)]
    pub target: EntityId,
    /// The goal in world space, where `target` names no entity: what a script
    /// sets each frame for a foothold it found with a raycast.
    #[reflect(default)]
    pub position: Vec3,
    /// How far from the animated pose toward the solved one, nought to one.
    pub weight: f32,
    /// A two-bone chain's middle joint bends toward this direction, in the
    /// entity's model space — a knee forward is `+Z`; zero keeps the way the
    /// animation bends it. For a look-at, the joint's own axis that is pointed
    /// at the goal.
    pub hint: Vec3,
}

impl Default for IkGoal {
    fn default() -> Self {
        Self {
            kind: IkKind::TwoBone,
            joint: String::new(),
            target: EntityId::NIL,
            position: Vec3::ZERO,
            weight: 1.0,
            hint: Vec3::Z,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Reflect)]
pub enum IkKind {
    /// The joint, its parent and its grandparent as a limb, solved exactly.
    #[default]
    TwoBone,
    /// The joint turned so its hint axis points at the goal.
    LookAt,
}
