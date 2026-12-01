//! Animation events: a name marked at a time on a clip, and the signals a
//! graph raises as it moves between states, for scripts to hear.
//!
//! **An event belongs to its clip.** It is authored in the sidecar of the mesh
//! asset that carries the clip (`[[events]]`: the clip's name, a time in
//! seconds and the event's name), as Unity keeps them in a model's import
//! settings and Unreal on the sequence, so a footstep marked once on a walk is
//! heard wherever the walk plays — a layer a script set, or a graph's state.
//! It is not an import setting: it is not hashed into the cache key, so
//! marking one never imports the model again.
//!
//! **It fires when the playhead crosses it**, in play mode only, once per
//! crossing. A looping clip that wraps fires what lies past the end and then
//! what lies before the new pass's time; a clip played backwards fires in
//! reverse; a clip that has only just started fires what sits at its first
//! instant. A blend space plays every clip at one phase, so only its heaviest
//! clip's events fire — a walk blended with a run would otherwise step twice.
//! Both states of a crossfade fire theirs, as Unity's do: the one leaving is
//! still on screen.
//!
//! **A graph's signals need no authoring**: a state entered, the state it left
//! (both at the moment the transition is taken, not when its fade ends), and a
//! clip or a state that does not loop reaching its end.
//!
//! **Heard one tick late.** The pose is evaluated after the script tick, so
//! what a frame raised reaches `Behaviour.OnAnimationEvent` at the next tick,
//! before `OnUpdate`, beside that tick's collisions. Only the types that
//! override it are called.

use orrin_ecs::Entity;

/// One event as a sidecar holds it.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipEvent {
    /// The clip it is on, by its name in the file.
    pub clip: String,
    /// Seconds into the clip.
    pub time: f32,
    pub name: String,
}

/// What a fired event is. The numbers are lock-step with C#
/// `Orrin.AnimationEventKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum EventKind {
    /// A [`ClipEvent`] was crossed.
    Event = 0,
    /// A graph moved into a state.
    StateEntered = 1,
    /// A graph moved out of a state.
    StateExited = 2,
    /// A clip or a graph state that does not loop reached its end.
    Finished = 3,
}

/// An event raised this frame, for the script tick to deliver.
#[derive(Clone, Debug, PartialEq)]
pub struct FiredEvent {
    pub entity: Entity,
    pub kind: EventKind,
    /// The event's name, or the state's, or for a finished layer its clip's.
    pub name: String,
    /// The clip the event is on; empty for a state's signals.
    pub clip: String,
}

/// Every event in `events` (one clip's, `duration` seconds long) that a
/// playhead moving from `from` to `to` passes, in the order it passes them.
///
/// Both are unwrapped seconds, so a looping clip advanced past its end is
/// `from < duration < to`. `from` is passed only when `start`, the first move
/// of a clip that has just begun; a move longer than a whole pass is cut to
/// its last pass, so a hitch fires each event once rather than many times.
pub(super) fn crossed<'a>(
    events: &'a [ClipEvent],
    duration: f32,
    looping: bool,
    from: f32,
    to: f32,
    start: bool,
    out: &mut impl FnMut(&'a ClipEvent),
) {
    if events.is_empty() || duration <= 0.0 || (from == to && !start) {
        return;
    }
    let forward = to >= from;
    let (from, start) = if (to - from).abs() > duration {
        (
            if forward {
                to - duration
            } else {
                to + duration
            },
            false,
        )
    } else {
        (from, start)
    };
    let passes = if looping {
        let (low, high) = if forward { (from, to) } else { (to, from) };
        (low / duration).floor() as i64..=(high / duration).floor() as i64
    } else {
        0..=0
    };
    let hit = |at: f32| {
        let past_from = if forward { at > from } else { at < from };
        let before_to = if forward { at <= to } else { at >= to };
        (past_from || (start && at == from)) && before_to
    };
    if forward {
        for pass in passes {
            let base = pass as f32 * duration;
            for event in events {
                if hit(base + event.time) {
                    out(event);
                }
            }
        }
    } else {
        for pass in passes.rev() {
            let base = pass as f32 * duration;
            for event in events.iter().rev() {
                if hit(base + event.time) {
                    out(event);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fired(from: f32, to: f32, looping: bool, start: bool) -> Vec<String> {
        let events = [0.0, 0.25, 0.5, 1.0].map(|time| ClipEvent {
            clip: "walk".into(),
            time,
            name: format!("{time}"),
        });
        let mut names = Vec::new();
        crossed(&events, 1.0, looping, from, to, start, &mut |event| {
            names.push(event.name.clone())
        });
        names
    }

    /// Once per crossing, through a wrap, backwards, from the first instant,
    /// and through a hitch longer than the clip.
    #[test]
    fn an_event_fires_once_each_time_the_playhead_crosses_it() {
        assert_eq!(fired(0.0, 0.3, true, true), ["0", "0.25"]);
        assert_eq!(fired(0.0, 0.3, true, false), ["0.25"]);
        assert!(fired(0.3, 0.3, true, false).is_empty());
        assert_eq!(fired(0.4, 1.3, true, false), ["0.5", "1", "0", "0.25"]);
        assert_eq!(fired(0.6, 0.1, true, false), ["0.5", "0.25"]);
        assert_eq!(fired(0.1, -0.6, true, false), ["0", "1", "0.5"]);
        assert_eq!(fired(0.9, 1.0, false, false), ["1"]);
        assert_eq!(fired(0.2, 7.2, true, false), ["0.25", "0.5", "1", "0"]);
    }
}
