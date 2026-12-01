using Orrin.Math;
using System.Runtime.InteropServices;

namespace Orrin;

/// <summary>
/// One layer of an <see cref="Animator"/>: where it is in its clip, how fast
/// it plays, and how much of the pose it is. Read and write it with
/// <see cref="Animator.GetLayer"/> and <see cref="Animator.SetLayer"/>.
/// </summary>
// Layout must match Rust CAnimatorLayer: four floats and a flag as a word.
[StructLayout(LayoutKind.Sequential)]
public struct AnimatorLayer
{
    /// <summary>Seconds into the clip. Advances by <see cref="Speed"/> while the game plays.</summary>
    public float Time;

    /// <summary>A multiple of the clip's own pace: 1 as authored, 0 holds, below 0 plays backwards.</summary>
    public float Speed;

    /// <summary>
    /// How much of the pose this layer is, from 0 to 1. Layers are averaged by
    /// weight, and where the weights sum to less than one the rest pose makes
    /// up the remainder.
    /// </summary>
    public float Weight;

    /// <summary>How fast <see cref="Weight"/> moves, per second, stopping at 0 or 1.</summary>
    public float Fade;

    uint _loop;

    /// <summary>Whether the clip starts again at its end, rather than holding its last pose.</summary>
    public bool Loop
    {
        readonly get => _loop != 0;
        set => _loop = value ? 1u : 0u;
    }
}

/// <summary>
/// Plays clips on the skeleton of an entity's skinned mesh, as weighted
/// layers. The entity needs an Animator component, added in the inspector; a
/// clip is named by the mesh asset it came in and its name in that file, and
/// plays on any skeleton that has the joints it animates.
/// </summary>
public readonly struct Animator
{
    /// <summary>The entity whose Animator this is.</summary>
    public readonly Entity Entity;

    /// <summary>The Animator on <paramref name="entity"/>.</summary>
    public Animator(Entity entity) => Entity = entity;

    /// <summary>Whether the entity has an Animator at all.</summary>
    public bool Exists => Entity.HasComponent<Animator>();

    /// <summary>
    /// Play <paramref name="clip"/> alone, from its start, at full weight.
    /// Returns its layer's index, or -1 where the entity has no Animator or the
    /// asset no such clip; the engine logs which.
    /// </summary>
    public int Play(AssetRef<Mesh> source, string clip, bool loop = true) =>
        Native.AnimatorPlay(Entity, source.Id, clip, loop);

    /// <summary>
    /// Fade <paramref name="clip"/> in over <paramref name="seconds"/> while
    /// every other layer fades out. A layer already playing the clip is the
    /// one faded in, so crossfading back and forth keeps two layers. Returns
    /// its index, or -1.
    /// </summary>
    public int CrossFade(AssetRef<Mesh> source, string clip, float seconds, bool loop = true) =>
        Native.AnimatorCrossFade(Entity, source.Id, clip, seconds, loop);

    /// <summary>How many layers there are, 0 without an Animator.</summary>
    public int LayerCount => Native.AnimatorLayerCount(Entity);

    /// <summary>Layer <paramref name="index"/>, or false where there is none.</summary>
    public bool GetLayer(int index, out AnimatorLayer layer) =>
        Native.AnimatorGetLayer(Entity, index, out layer);

    /// <summary>
    /// Replace layer <paramref name="index"/>'s numbers; its clip stays. The
    /// pose drawn this frame already reflects it.
    /// </summary>
    public bool SetLayer(int index, AnimatorLayer layer) => Native.AnimatorSetLayer(Entity, index, layer);

    /// <summary>A layer's weight, 0 where there is no such layer.</summary>
    public float GetWeight(int index) => GetLayer(index, out var layer) ? layer.Weight : 0f;

    /// <summary>Set a layer's weight, clamped to 0..1, and stop any fade on it.</summary>
    public bool SetWeight(int index, float weight)
    {
        if (!GetLayer(index, out var layer))
            return false;
        layer.Weight = weight;
        layer.Fade = 0f;
        return SetLayer(index, layer);
    }

    /// <summary>Set a layer's speed: 1 as authored.</summary>
    public bool SetSpeed(int index, float speed)
    {
        if (!GetLayer(index, out var layer))
            return false;
        layer.Speed = speed;
        return SetLayer(index, layer);
    }

    /// <summary>Set where a layer is in its clip, in seconds.</summary>
    public bool SetTime(int index, float seconds)
    {
        if (!GetLayer(index, out var layer))
            return false;
        layer.Time = seconds;
        return SetLayer(index, layer);
    }

    /// <summary>
    /// Set the animation graph's float parameter <paramref name="name"/>.
    /// Returns false where the entity runs no graph with such a parameter; the
    /// engine logs which. A value set before the graph's first frame is kept
    /// for it.
    /// </summary>
    public bool SetFloat(string name, float value) => Native.AnimatorSetParameter(Entity, name, value);

    /// <summary>Set the animation graph's bool parameter <paramref name="name"/>.</summary>
    public bool SetBool(string name, bool value) =>
        Native.AnimatorSetParameter(Entity, name, value ? 1f : 0f);

    /// <summary>
    /// Set the animation graph's trigger <paramref name="name"/>: it stays set
    /// until a transition that tests it fires, and that transition clears it.
    /// </summary>
    public bool SetTrigger(string name) => Native.AnimatorSetParameter(Entity, name, 1f);

    /// <summary>A graph parameter as it stands, 0 where there is no such parameter.</summary>
    public float GetFloat(string name) => Native.AnimatorGetParameter(Entity, name, out var value) ? value : 0f;

    /// <summary>A graph bool or trigger as it stands.</summary>
    public bool GetBool(string name) => GetFloat(name) != 0f;

    /// <summary>
    /// The name of the state the animation graph is in, or null where the
    /// entity runs no graph. Moves on when the animation runs, after every
    /// script's OnUpdate.
    /// </summary>
    public string? CurrentState => Native.AnimatorState(Entity);

    /// <summary>
    /// Joint <paramref name="joint"/>'s transform in the entity's own space, as
    /// the pose was last evaluated — this frame's after the animation runs,
    /// which is after every script's OnUpdate. False where the entity is not
    /// animated or has no such joint.
    /// </summary>
    public bool TryGetJoint(string joint, out Transform transform) =>
        Native.AnimatorJoint(Entity, joint, out transform);

    /// <summary>
    /// Whether the skeleton's root carries the entity: its travel across the
    /// ground and its turn move this entity's transform, and the mesh stays on
    /// the entity, rather than walking away from it. A body moved this way
    /// should be kinematic, or read <see cref="TryGetRootMotion"/> and drive
    /// itself.
    /// </summary>
    public bool ApplyRootMotion
    {
        get => Native.AnimatorRootMotion(Entity, out _, out _) == 1;
        set => Native.AnimatorSetRootMotion(Entity, value);
    }

    /// <summary>
    /// What root motion moved the entity by on the last frame the animation
    /// advanced: <paramref name="delta"/> in the entity's own space, and the
    /// turn about its up axis in degrees. False where root motion is off.
    /// </summary>
    public bool TryGetRootMotion(out Vector3 delta, out float yaw) =>
        Native.AnimatorRootMotion(Entity, out delta, out yaw) == 1;

    /// <summary>
    /// Bend the limb ending at <paramref name="joint"/> — a foot, a hand — so
    /// it reaches <paramref name="position"/>, in world space, by
    /// <paramref name="weight"/>. Sets the goal in the entity's Animator IK,
    /// which must exist, adding one for the joint the first time.
    /// </summary>
    public bool SetIKGoal(string joint, Vector3 position, float weight = 1f) =>
        Native.AnimatorSetIk(Entity, joint, 0, position, weight);

    /// <summary>
    /// Turn <paramref name="joint"/> — a head, an eye — toward
    /// <paramref name="position"/>, in world space, by <paramref name="weight"/>.
    /// </summary>
    public bool SetLookAt(string joint, Vector3 position, float weight = 1f) =>
        Native.AnimatorSetIk(Entity, joint, 1, position, weight);

    /// <summary>Remove every IK goal on <paramref name="joint"/>.</summary>
    public bool ClearIK(string joint) => Native.AnimatorClearIk(Entity, joint);
}
