//! A row of animated figures on a lit ground: the scene skeletal animation is
//! looked at in. Each figure blends `walk` into `run` by a different amount, one
//! carries a block on its top joint through a `BoneAttachment`, one behind
//! them runs the figure's animation graph instead of layers, and all of them
//! cast onto the ground, so a pose that is skinned wrong, a box that is culled
//! wrong or a shadow that is cached as static shows here first.
//!
//! The motion vectors a pose writes are temporal and no still capture shows
//! them: this scene with TAA and motion blur on, in play, is where they are
//! judged.

use glam::Vec3;

use orrin_ecs::World;

use super::library::{load_library, load_material};
use super::textures::sky_equirect;
use super::{spawn_directional_light, spawn_mesh};
use crate::gfx::{Material, RenderBackend};
use crate::scene::animation::{figure_animator, install_figure};
use crate::scene::{
    BoneAttachment, Camera, EnvironmentSettings, LocalTransform, Name, Parent, Tag, Transform,
};

const TO_SUN: Vec3 = Vec3::new(0.5, 0.8, 0.35);

pub fn build_animation_scene(world: &mut World, backend: &mut impl RenderBackend) {
    let (mut assets, mesh_bounds, mut blends, mut previews) = load_library(backend);
    let cube = assets.mesh("cube_plain").unwrap();
    let mut material = |name: &str, base_color: Vec3, roughness: f32| {
        load_material(
            backend,
            &mut assets,
            &mut blends,
            &mut previews,
            name,
            &Material {
                base_color,
                metallic: 0.0,
                roughness,
                ..Material::default()
            },
        );
        assets.material(name).unwrap()
    };
    let ground = material("ground", Vec3::new(0.5, 0.48, 0.44), 0.9);
    let skin = material("figure_skin", Vec3::new(0.75, 0.45, 0.3), 0.55);
    let block = material("figure_block", Vec3::new(0.15, 0.3, 0.7), 0.4);
    world.insert_resource(assets);
    world.insert_resource(mesh_bounds);
    world.insert_resource(blends);
    world.insert_resource(previews);

    let figure = install_figure(world, backend);

    spawn_mesh(
        world,
        "Ground",
        Transform {
            translation: Vec3::new(0.0, -0.5, 0.0),
            scale: Vec3::new(24.0, 1.0, 16.0),
            ..Default::default()
        },
        cube,
        ground,
    );

    for index in 0..5 {
        let run = index as f32 / 4.0;
        let entity = spawn_mesh(
            world,
            format!("Figure {index}"),
            Transform::from_translation(Vec3::new(index as f32 * 1.6 - 3.2, 0.0, 0.0)),
            figure,
            skin,
        );
        world.insert(entity, figure_animator(run, index as f32 * 0.17));
        // What the demo game's `AnimationDemo` finds them by.
        world.insert(entity, Tag::new("figure"));
        if index == 2 {
            // The block hangs off a child of the attachment, so it can sit
            // above the joint: the attachment's own transform is the pose's.
            let joint = world
                .spawn_entity()
                .with(Name::new("Top joint"))
                .with(LocalTransform::default())
                .with(Parent::new(entity))
                .with(BoneAttachment {
                    joint: "segment_5".to_owned(),
                })
                .id();
            let held = spawn_mesh(
                world,
                "Held block",
                Transform {
                    translation: Vec3::new(0.0, 0.25, 0.0),
                    scale: Vec3::splat(0.3),
                    ..Default::default()
                },
                cube,
                block,
            );
            world.insert(held, Parent::new(joint));
        }
    }

    // Behind the row, one driven by the figure's graph rather than its own
    // layers: `AnimationDemo` sets its speed and the graph walks or runs it.
    let driven = spawn_mesh(
        world,
        "Graph figure",
        Transform::from_translation(Vec3::new(0.0, 0.0, -2.0)),
        figure,
        skin,
    );
    world.insert(
        driven,
        crate::scene::Animator {
            layers: Vec::new(),
            graph: crate::scene::animation::figure_graph_id(),
            root_motion: false,
        },
    );
    world.insert(driven, Tag::new("figure"));

    let sun = -TO_SUN.normalize();
    spawn_directional_light(world, "Sun", sun, Vec3::new(1.0, 0.95, 0.88), 60_000.0);
    const SKY: [u32; 2] = [1024, 512];
    backend.load_environment(&sky_equirect(SKY[0], SKY[1], -sun), SKY[0], SKY[1]);
    world.insert_resource(EnvironmentSettings {
        sky_luminance: 4000.0,
        ..EnvironmentSettings::default()
    });
    world.insert_resource(Camera {
        position: Vec3::new(0.0, 2.2, 7.5),
        target: Vec3::new(0.0, 1.0, 0.0),
        ..Camera::default()
    });
}
