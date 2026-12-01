namespace Orrin;

/// <summary>
/// What an <see cref="AnimationEvent"/> reports. Lock-step with Rust's
/// <c>scene::animation::EventKind</c>.
/// </summary>
public enum AnimationEventKind
{
    /// <summary>A name marked on a clip was reached.</summary>
    Event = 0,

    /// <summary>The animation graph moved into a state.</summary>
    StateEntered = 1,

    /// <summary>The animation graph moved out of a state.</summary>
    StateExited = 2,

    /// <summary>A clip or a graph state that does not loop reached its end.</summary>
    Finished = 3,
}

/// <summary>
/// Something this entity's <see cref="Animator"/> raised, delivered to
/// <see cref="Behaviour.OnAnimationEvent"/>.
/// </summary>
public readonly struct AnimationEvent(AnimationEventKind kind, string name, string clip)
{
    /// <summary>What happened.</summary>
    public AnimationEventKind Kind { get; } = kind;

    /// <summary>
    /// The event's name as it was marked on the clip; for a state entered or
    /// exited, or one that finished, the state's name; for a layer whose clip
    /// finished, the clip's.
    /// </summary>
    public string Name { get; } = name;

    /// <summary>The clip the event is marked on; empty for a graph state's signals.</summary>
    public string Clip { get; } = clip;

    /// <inheritdoc/>
    public override string ToString() =>
        Clip.Length == 0 ? $"AnimationEvent({Kind} {Name})" : $"AnimationEvent({Kind} {Name} on {Clip})";
}
