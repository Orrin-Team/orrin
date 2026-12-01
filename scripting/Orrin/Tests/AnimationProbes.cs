namespace Orrin.Tests;

// Test-only behaviour for the animation events, driven by
// crates/core/tests/animation_script.rs. It ships in Orrin.dll for the reason
// the lifecycle probes do.

/// Logs every animation event its entity raises, with the entity's index.
class AnimationProbe : Behaviour
{
    public override void OnAnimationEvent(AnimationEvent animationEvent) =>
        Native.Log(
            $"AnimationProbe:{animationEvent.Kind} {Entity.Index} {animationEvent.Name} {animationEvent.Clip}".TrimEnd());
}

/// Calls each root motion and IK entry point once on start, logging what each
/// answered, and logs the root motion it reads on every update.
class AnimatorApiProbe : Behaviour
{
    public override void OnStart()
    {
        var animator = new Animator(Entity);
        animator.ApplyRootMotion = true;
        var reach = animator.SetIKGoal("segment_5", new Orrin.Math.Vector3(1f, 2f, 3f), 0.5f);
        var look = animator.SetLookAt("segment_4", new Orrin.Math.Vector3(0f, 2f, 5f));
        var cleared = animator.ClearIK("segment_4");
        Native.Log(
            $"AnimatorApiProbe:OnStart {(animator.ApplyRootMotion ? 1 : 0)} {(reach ? 1 : 0)} "
            + $"{(look ? 1 : 0)} {(cleared ? 1 : 0)}");
    }

    public override void OnUpdate(float deltaTime)
    {
        var moved = new Animator(Entity).TryGetRootMotion(out var delta, out var yaw);
        Native.Log($"AnimatorApiProbe:OnUpdate {(moved ? 1 : 0)} {delta.x:R} {yaw:R}");
    }
}
