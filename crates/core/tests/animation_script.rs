//! The animator's half of the C# ABI, through the demo game's own behaviour:
//! held W, `AnimationDemo` fades every figure from walking into running —
//! through its layers, or through the parameter of the graph it runs — and S
//! brings the graph back to its idle state. `Orrin.Tests.AnimationProbe`
//! hears what the two figures raise on the way: the steps marked on the clips
//! and the graph's states coming and going.
//!
//! The table's `sizeof` handshake catches a function added on one side only;
//! it cannot catch two appended in a different order, which would call the
//! wrong function with the right shape. Driving every call through a real
//! script does.
//!
//! Needs both C# assemblies built (`dotnet build scripting/Orrin` and
//! `dotnet build scripting/DemoGame`) and skips without them. One test,
//! because CoreCLR boots once per process.

#![cfg(feature = "scripting")]

use std::path::{Path, PathBuf};

use orrin_core::gfx::HeadlessBackend;
use orrin_core::logging::{ConsoleQueue, LogConfig, Stream};
use orrin_core::scene::animation::{
    Animation, AnimationLibrary, ClipEvent, animate, figure_animator, figure_graph_id, figure_id,
    install_figure,
};
use orrin_core::scene::entities::spawn_mesh;
use orrin_core::scene::{
    Animator, AnimatorIk, IkKind, InputState, LogBuffer, MaterialHandle, Tag, Transform,
    propagate_transforms, register_components,
};
use orrin_core::scripting::Scripting;
use orrin_ecs::World;
use orrin_registry::Registry;

const W: u32 = 23;
const S: u32 = 19;
const FRAME: f32 = 1.0 / 60.0;
const PROBE: &str = "Orrin.Tests.AnimationProbe, Orrin";

/// The probe's lines since the last call, without its prefix.
fn heard(console: &ConsoleQueue) -> Vec<String> {
    let mut buffer = LogBuffer::default();
    console.drain_into(&mut buffer, 0);
    buffer
        .iter()
        .filter_map(|entry| {
            let message = entry.message.as_str();
            message
                .strip_prefix("AnimationProbe:")
                .or(message.starts_with("AnimatorApiProbe:").then_some(message))
        })
        .map(str::to_owned)
        .collect()
}

fn assemblies() -> Option<(PathBuf, PathBuf)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let bindings = Scripting::find_bindings_dir(&root.join("scripting/Orrin"))?;
    let game = Scripting::find_game_assembly(&root.join("scripting/DemoGame"), "DemoGame")?;
    Some((bindings, game))
}

#[test]
fn a_script_blends_walk_into_run_through_the_animator() {
    let Some((bindings, game)) = assemblies() else {
        eprintln!("skipping: build scripting/Orrin and scripting/DemoGame first");
        return;
    };
    let (stream, console, _) = Stream::new(LogConfig {
        stderr: false,
        ..LogConfig::editor()
    });
    let _subscriber = tracing::subscriber::set_default(stream);
    let scripting = Scripting::boot(&bindings, &game).expect("CoreCLR failed to boot");
    let mut registry = Registry::new();
    register_components(&mut registry);
    scripting.register_components(&mut registry);

    let mut world = World::new();
    world.insert_resource(LogBuffer::default());
    world.insert_resource(InputState::new());
    let figure = install_figure(&mut world, &mut HeadlessBackend::new());
    let step = |clip: &str, time| ClipEvent {
        clip: clip.to_owned(),
        time,
        name: "step".to_owned(),
    };
    world.resource_mut::<AnimationLibrary>().set_events(
        figure_id(),
        &[
            step("walk", 0.3),
            step("walk", 0.9),
            step("run", 0.15),
            step("run", 0.45),
        ],
    );
    let entity = spawn_mesh(
        &mut world,
        "Figure",
        Transform::default(),
        figure,
        MaterialHandle(0),
    );
    world.insert(entity, figure_animator(0.0, 0.0));
    world.insert(entity, Tag::new("figure"));
    let driven = spawn_mesh(
        &mut world,
        "Graph figure",
        Transform::default(),
        figure,
        MaterialHandle(0),
    );
    world.insert(
        driven,
        Animator {
            layers: Vec::new(),
            graph: figure_graph_id(),
            root_motion: false,
        },
    );
    world.insert(driven, Tag::new("figure"));
    let driver = world.spawn();
    scripting.attach(&mut world, driver, "DemoGame.AnimationDemo, DemoGame");
    scripting.attach(&mut world, entity, PROBE);
    scripting.attach(&mut world, driven, PROBE);
    world.insert(entity, AnimatorIk::default());
    scripting.attach(&mut world, entity, "Orrin.Tests.AnimatorApiProbe, Orrin");
    heard(&console);
    let (layered, graphed) = (entity.index, driven.index);
    let of = |lines: &[String], index: u32| -> Vec<String> {
        lines
            .iter()
            .filter(|line| !line.starts_with("AnimatorApiProbe:"))
            .filter_map(|line| {
                let (kind, rest) = line.split_once(' ')?;
                let (at, rest) = rest.split_once(' ')?;
                (at == index.to_string()).then(|| format!("{kind} {rest}"))
            })
            .collect()
    };

    let weights = |world: &World| {
        let animator = world.get::<Animator>(entity).unwrap();
        (animator.layers[0].weight, animator.layers[1].weight)
    };
    let frame = |world: &mut World| {
        propagate_transforms(world);
        scripting.tick(world, &registry, FRAME);
        animate(world, FRAME, true);
        world.resource_mut::<InputState>().end_frame();
    };

    // A sixth of a second: the graph starts in its idle state and leaves it
    // at once, since the demo starts everything at walking pace; the walk's
    // first step is a tenth of a second away yet.
    for _ in 0..10 {
        frame(&mut world);
    }
    assert_eq!(
        weights(&world),
        (1.0, 0.0),
        "at walking pace the walk is the whole pose"
    );
    let lines = heard(&console);
    assert_eq!(
        of(&lines, graphed),
        [
            "StateEntered Idle",
            "StateExited Idle",
            "StateEntered Locomotion"
        ]
    );
    // Root motion and IK through the script: on, a reaching goal kept at its
    // world position and weight, the look-at set and then cleared; the
    // figure's root does not travel, so the motion read back is nothing.
    assert!(
        lines.contains(&"AnimatorApiProbe:OnStart 1 1 1 1".to_owned()),
        "{lines:?}"
    );
    assert!(world.get::<Animator>(entity).unwrap().root_motion);
    let goals = world.get::<AnimatorIk>(entity).unwrap().goals.clone();
    assert_eq!(goals.len(), 1, "{goals:?}");
    assert_eq!(
        (goals[0].joint.as_str(), goals[0].kind, goals[0].weight),
        ("segment_5", IkKind::TwoBone, 0.5)
    );
    assert_eq!(goals[0].position, glam::Vec3::new(1.0, 2.0, 3.0));
    assert!(
        lines
            .last()
            .is_some_and(|line| line == "AnimatorApiProbe:OnUpdate 1 0 0"),
        "{lines:?}"
    );
    assert!(of(&lines, layered).is_empty(), "{lines:?}");

    // Another second of walking crosses both the walk's steps once, and only
    // the walk's: the run is in the pose at no weight.
    for _ in 0..60 {
        frame(&mut world);
    }
    let lines = heard(&console);
    assert_eq!(
        of(&lines, layered),
        ["Event step walk", "Event step walk"],
        "{lines:?}"
    );

    world.resource_mut::<InputState>().press(W);
    for _ in 0..120 {
        frame(&mut world);
    }
    let (walk, run) = weights(&world);
    assert!(
        run > 0.9 && (walk + run - 1.0).abs() < 1e-5,
        "walk {walk}, run {run}"
    );
    let animator = world.get::<Animator>(entity).unwrap();
    assert!(animator.layers[1].speed > 0.9, "{:?}", animator.layers[1]);
    drop(animator);

    // The figure on the graph was told the same speed, by name, and is moving.
    let graph = |world: &World| {
        let animation = world.resource::<Animation>();
        let run = animation.graph_run(driven).expect("the graph runs");
        (
            run.state_name().to_owned(),
            animation.parameter(driven, "speed").unwrap(),
        )
    };
    let (state, speed) = graph(&world);
    assert_eq!(state, "Locomotion");
    assert!(speed > 3.0, "{speed}");

    // Speeding up stays in the blend space, and its steps come from whichever
    // clip leads the blend — never from both at one crossing.
    let lines = heard(&console);
    let graph_lines = of(&lines, graphed);
    assert!(
        graph_lines
            .iter()
            .all(|line| line.starts_with("Event step")),
        "{graph_lines:?}"
    );
    let steps = graph_lines
        .iter()
        .filter(|line| line.starts_with("Event step"))
        .count();
    assert!((3..=8).contains(&steps), "{graph_lines:?}");
    let layer_steps = of(&lines, layered);
    assert!(
        layer_steps.contains(&"Event step walk".to_owned())
            && layer_steps.contains(&"Event step run".to_owned()),
        "both layers carried weight as the walk faded into the run: {layer_steps:?}"
    );

    world.resource_mut::<InputState>().release(W);
    world.resource_mut::<InputState>().press(S);
    for _ in 0..180 {
        frame(&mut world);
    }
    assert_eq!(graph(&world), ("Idle".to_owned(), 0.0));
    let lines = heard(&console);
    let changes: Vec<_> = of(&lines, graphed)
        .into_iter()
        .filter(|line| line.starts_with("State"))
        .collect();
    assert_eq!(changes, ["StateExited Locomotion", "StateEntered Idle"]);
}
