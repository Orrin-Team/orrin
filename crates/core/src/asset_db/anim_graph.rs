//! `.oanim`: an animation graph as a file — see `scene::animation::graph`.
//!
//! The scene grammar under a header of its own (`orrin-anim-graph 1
//! min-reader 1`), so a graph reads, diffs and merges as a scene does. It is
//! the [`AnimGraph`]'s reflected value, field for field: every field the type
//! adds later carries a default, so a file written before it still reads, and
//! one the type does not know is refused by name.
//!
//! Like a font or a sound it has nothing to import and is read as it is, on
//! the thread that asks for it, when an `Animator` first names it and again
//! after every save the watcher hears.

use orrin_registry::{Reflect, Value};

use crate::scene::animation::{AnimGraph, BlendPoint, GraphState};

/// The word a `.oanim` header starts with.
pub const KIND: &str = "orrin-anim-graph";
pub const VERSION: u32 = 1;
pub const EXTENSION: &str = "oanim";

pub fn parse(text: &str, rel: &str) -> Result<AnimGraph, String> {
    let fields = orrin_registry::parse_value_document(text, KIND, VERSION)
        .map_err(|error| format!("{rel}: {error}"))?;
    AnimGraph::from_value(&Value::Struct(fields)).map_err(|error| format!("{rel}: {error}"))
}

pub fn write(graph: &AnimGraph) -> String {
    let Value::Struct(fields) = graph.to_value() else {
        unreachable!("a graph reflects as a struct");
    };
    let mut out = String::new();
    orrin_registry::write_value_document(&mut out, KIND, VERSION, VERSION, &fields);
    out
}

/// What a new graph starts as: one state, playing nothing yet.
pub fn starter() -> AnimGraph {
    AnimGraph {
        parameters: Vec::new(),
        states: vec![GraphState {
            name: "Idle".to_owned(),
            motion: vec![BlendPoint {
                source: orrin_registry::AssetId::NIL,
                clip: String::new(),
                threshold: 0.0,
                threshold_y: 0.0,
            }],
            blend_by: String::new(),
            blend_y: String::new(),
            speed: 1.0,
            looping: true,
            position: glam::Vec2::ZERO,
        }],
        entry: "Idle".to_owned(),
        transitions: Vec::new(),
        layers: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::animation::{
        Condition, GraphLayer, GraphParameter, GraphTransition, ParameterKind, Test,
    };
    use orrin_registry::AssetId;

    /// Every kind of field a graph has goes through the file and comes back —
    /// a layer and a plane among them — and a file from before the canvas
    /// positions existed still reads.
    #[test]
    fn a_graph_survives_its_file() {
        let clip = |clip: &str, threshold| BlendPoint {
            source: AssetId::named("mesh", "hero"),
            clip: clip.to_owned(),
            threshold,
            threshold_y: 0.0,
        };
        let graph = AnimGraph {
            parameters: vec![
                GraphParameter {
                    name: "speed".into(),
                    kind: ParameterKind::Float,
                    default: 0.5,
                },
                GraphParameter {
                    name: "jump".into(),
                    kind: ParameterKind::Trigger,
                    default: 0.0,
                },
            ],
            states: vec![
                GraphState {
                    name: "Locomotion".into(),
                    motion: vec![clip("walk", 1.4), clip("run", 4.0)],
                    blend_by: "speed".into(),
                    blend_y: String::new(),
                    speed: 1.0,
                    looping: true,
                    position: glam::Vec2::new(40.0, -12.5),
                },
                GraphState {
                    name: "Jump".into(),
                    motion: vec![clip("jump", 0.0)],
                    blend_by: String::new(),
                    blend_y: String::new(),
                    speed: 1.2,
                    looping: false,
                    position: glam::Vec2::new(260.0, 0.0),
                },
            ],
            entry: "Locomotion".into(),
            transitions: vec![
                GraphTransition {
                    from: String::new(),
                    to: "Jump".into(),
                    duration: 0.1,
                    has_exit_time: false,
                    exit_time: 0.0,
                    conditions: vec![Condition {
                        parameter: "jump".into(),
                        test: Test::True,
                        value: 0.0,
                    }],
                    interruptible: true,
                },
                GraphTransition {
                    from: "Jump".into(),
                    to: "Locomotion".into(),
                    duration: 0.2,
                    has_exit_time: true,
                    exit_time: 0.9,
                    conditions: Vec::new(),
                    interruptible: false,
                },
            ],
            layers: vec![GraphLayer {
                name: "Upper body".into(),
                mask: "spine_1".into(),
                weight: 0.8,
                weight_by: "aim".into(),
                states: vec![GraphState {
                    name: "Aim".into(),
                    motion: vec![
                        BlendPoint {
                            threshold_y: 1.0,
                            ..clip("aim_up", -1.0)
                        },
                        clip("aim_left", -1.0),
                        clip("aim_right", 1.0),
                    ],
                    blend_by: "yaw".into(),
                    blend_y: "pitch".into(),
                    speed: 1.0,
                    looping: true,
                    position: glam::Vec2::ZERO,
                }],
                entry: "Aim".into(),
                transitions: Vec::new(),
            }],
        };
        let text = write(&graph);
        assert!(
            text.starts_with("orrin-anim-graph 1 min-reader 1"),
            "{text}"
        );
        assert_eq!(parse(&text, "hero.oanim").unwrap(), graph);

        let older = text
            .lines()
            .filter(|line| !line.trim_start().starts_with("position"))
            .collect::<Vec<_>>()
            .join("\n");
        let read = parse(&older, "hero.oanim").unwrap();
        assert_eq!(read.states[0].position, glam::Vec2::ZERO);
    }
}
