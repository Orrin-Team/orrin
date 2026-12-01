using Orrin;
using Orrin.Math;

namespace DemoGame;

// Animation demo entry, over the animation scene — run with:
//   ORRIN_SCENE=animation ORRIN_ENTRY="DemoGame.AnimationDemo, DemoGame" \
//     cargo run -p orrin-core
//
// Every figure the scene tags "figure" walks or runs at one speed: W speeds
// them up and S slows them down. The two clips are blended by that speed, the
// way a character's locomotion is, and each plays faster as the speed rises
// within its own range, so a stride neither slides nor stalls. A figure that
// runs an animation graph is only told the speed: S down to a stop sends it
// to its graph's idle state.
public class AnimationDemo : Behaviour
{
    /// The speed the walk clip was authored at, in metres a second.
    public float WalkSpeed = 1.4f;

    /// The speed the run clip was authored at.
    public float RunSpeed = 4f;

    /// How fast the speed follows the keys, in metres a second per second.
    public float Acceleration = 3f;

    private float _speed;
    private float _target;
    private Entity[] _figures = [];

    public override void OnStart()
    {
        _figures = World.FindAllByTag("figure");
        _speed = _target = WalkSpeed;
        Debug.Log($"animation demo: {_figures.Length} figures; W runs, S walks");
    }

    public override void OnUpdate(float deltaTime)
    {
        if (Input.GetKey(KeyCode.W))
            _target = Mathf.Min(_target + Acceleration * deltaTime, RunSpeed);
        if (Input.GetKey(KeyCode.S))
            _target = Mathf.Max(_target - Acceleration * deltaTime, 0f);
        _speed = Mathf.MoveTowards(_speed, _target, Acceleration * deltaTime);

        var run = Mathf.Clamp01((_speed - WalkSpeed) / (RunSpeed - WalkSpeed));
        foreach (var figure in _figures)
        {
            var animator = new Animator(figure);
            // A figure that runs a graph is told its speed, and the graph's
            // blend space and transitions do the rest.
            if (animator.CurrentState != null)
            {
                animator.SetFloat("speed", _speed);
                continue;
            }
            // The scene authors the walk as layer 0 and the run as layer 1.
            animator.SetWeight(0, 1f - run);
            animator.SetWeight(1, run);
            animator.SetSpeed(0, _speed / WalkSpeed);
            animator.SetSpeed(1, Mathf.Max(_speed, WalkSpeed) / RunSpeed);
        }
    }
}
