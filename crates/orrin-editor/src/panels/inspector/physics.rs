//! Physics as Unity draws it rather than as its raw fields.
//!
//! **Physics settings**, as the egui editor drew them: gravity in m/s², the
//! step's rate, and the layer matrix as a triangle of cells, each pair of
//! layers once, rather than the eight bitmasks it is stored as.
//!
//! **Collider.** Its shape is a list that converts it, keeping the old shape's
//! footprint and height, so changing a crate's box to a capsule does not shrink
//! it to the default; the generic rows can show an enum's variant but never
//! change it. Only the dimensions the shape has are offered, in the half
//! lengths the scene file and the scripting API both use.
//!
//! **Rigid body**, with its mass on a logarithmic bar and each switch saying
//! what it costs or does.

use std::rc::Rc;

use glam::Vec3;
use gpui_kit::component::{Icon, Sizable, h_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, Context, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, div, px,
};
use orrin_core::scene::registry::{COLLIDER, PHYSICS_SETTINGS, RIGID_BODY};
use orrin_core::scene::{Collider, ColliderShape, PHYSICS_LAYERS, PhysicsSettings, RigidBody};
use orrin_registry::{ComponentId, Reflect};

use super::widgets::{HEIGHT, check, number, select, slider, suffixed};
use super::{hinted, row};
use crate::theme;
use crate::workspace::Workspace;

pub(super) fn drawn_here(id: &ComponentId) -> bool {
    *id == PHYSICS_SETTINGS || *id == COLLIDER || *id == RIGID_BODY
}

fn post(
    workspace: &mut Workspace,
    entity: orrin_ecs::Entity,
    id: ComponentId,
    value: impl Reflect,
) {
    super::all(&mut workspace.session.state, |state| {
        state.edit(entity, id, value.to_value())
    });
}

pub(super) fn rows(
    workspace: &Workspace,
    entity: orrin_ecs::Entity,
    component: &ComponentId,
    cx: &mut Context<Workspace>,
) -> Option<Vec<AnyElement>> {
    let world = &workspace.runtime.world;
    if *component == PHYSICS_SETTINGS {
        let settings = world.get::<PhysicsSettings>(entity)?.clone();
        Some(settings_rows(settings, entity, cx))
    } else if *component == COLLIDER {
        let collider = *world.get::<Collider>(entity)?;
        let has_body = world.has::<RigidBody>(entity);
        Some(collider_rows(collider, has_body, entity, cx))
    } else if *component == RIGID_BODY {
        let body = *world.get::<RigidBody>(entity)?;
        Some(body_rows(body, entity, cx))
    } else {
        None
    }
}

fn settings_rows(
    settings: PhysicsSettings,
    entity: orrin_ecs::Entity,
    cx: &mut Context<Workspace>,
) -> Vec<AnyElement> {
    let settings = Rc::new(settings);
    let set = {
        let settings = settings.clone();
        move |workspace: &mut Workspace, change: &dyn Fn(&mut PhysicsSettings)| {
            let mut next = (*settings).clone();
            change(&mut next);
            post(workspace, entity, PHYSICS_SETTINGS, next);
        }
    };
    let set = Rc::new(set);
    let gravity = settings.gravity.to_array();
    let axes: Vec<AnyElement> = (0..3)
        .map(|axis| {
            let set = set.clone();
            number(
                &format!("gravity:{axis}"),
                gravity[axis],
                0.1,
                (-1000., 1000.),
                Some(theme::axis(axis)),
                move |workspace, reached| set(workspace, &|s| s.gravity[axis] = reached),
                cx,
            )
        })
        .collect();
    let mut rows = vec![
        row(
            "Gravity".into(),
            0,
            suffixed(
                h_flex().flex_1().gap_1().children(axes).into_any_element(),
                "m/s²",
            ),
        ),
        hinted(
            "Steps per second",
            "Higher stacks stiffer and costs proportionally more; the frame interpolates \
             between steps either way",
            suffixed(
                number(
                    "steps-per-second",
                    settings.steps_per_second as f32,
                    0.5,
                    (10., 240.),
                    None,
                    {
                        let set = set.clone();
                        move |workspace, v| {
                            set(workspace, &|s| s.steps_per_second = v.round() as u32)
                        }
                    },
                    cx,
                ),
                "Hz",
            ),
        ),
        hinted(
            "Max steps per frame",
            "A slower frame drops the rest of its time rather than spend more steps \
             catching up",
            number(
                "max-steps",
                settings.max_steps_per_frame as f32,
                0.05,
                (1., 16.),
                None,
                {
                    let set = set.clone();
                    move |workspace, v| {
                        set(workspace, &|s| s.max_steps_per_frame = v.round() as u32)
                    }
                },
                cx,
            ),
        ),
    ];
    // Unity's matrix: the column numbers over a triangle, one row a layer.
    rows.push(row(
        "Layers".into(),
        0,
        cells((0..PHYSICS_LAYERS).map(|column| {
            div()
                .size(px(HEIGHT))
                .flex()
                .items_center()
                .justify_center()
                .text_size(px(11.))
                .font_family(theme::MONO)
                .text_color(theme::faint())
                .child(SharedString::from(column.to_string()))
                .into_any_element()
        })),
    ));
    for layer in 0..PHYSICS_LAYERS {
        let line = cells((0..=layer).map(|column| {
            let set = set.clone();
            meets(
                layer,
                column,
                settings.collides(layer, column),
                move |workspace, collide| {
                    set(workspace, &|s| s.set_collides(layer, column, collide))
                },
                cx,
            )
        }));
        rows.push(row(layer.to_string().into(), 1, line));
    }
    rows
}

fn cells(cells: impl Iterator<Item = AnyElement>) -> AnyElement {
    h_flex().gap_0p5().children(cells).into_any_element()
}

/// Whether two layers collide, as one cell of the matrix.
fn meets(
    layer: u32,
    column: u32,
    on: bool,
    set: impl Fn(&mut Workspace, bool) + 'static,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let hint: SharedString = format!("Layer {layer} meets layer {column}").into();
    div()
        .id(SharedString::from(format!("meets:{layer}:{column}")))
        .size(px(HEIGHT))
        .flex()
        .items_center()
        .justify_center()
        .rounded(px(3.))
        .bg(if on {
            theme::selection()
        } else {
            theme::raised()
        })
        .hover(|this| this.bg(theme::pressed()))
        .when(on, |this| {
            this.child(
                Icon::new(gpui_kit::assets::IconName::Check)
                    .xsmall()
                    .text_color(theme::text()),
            )
        })
        .tooltip(move |window, cx| {
            gpui_kit::component::tooltip::Tooltip::new(hint.clone()).build(window, cx)
        })
        .on_click(cx.listener(move |this, _, _, cx| {
            set(this, !on);
            cx.notify();
        }))
        .into_any_element()
}

/// A collider shape's kind, without its dimensions.
#[derive(Clone, Copy, PartialEq)]
enum Shape {
    Box,
    Sphere,
    Capsule,
    Cylinder,
    Mesh,
    ConvexHull,
}

fn shape_of(shape: ColliderShape) -> Shape {
    match shape {
        ColliderShape::Box { .. } => Shape::Box,
        ColliderShape::Sphere { .. } => Shape::Sphere,
        ColliderShape::Capsule { .. } => Shape::Capsule,
        ColliderShape::Cylinder { .. } => Shape::Cylinder,
        ColliderShape::Mesh => Shape::Mesh,
        ColliderShape::ConvexHull => Shape::ConvexHull,
    }
}

/// `shape` as another kind, as wide and as tall as it was. A shape read from
/// the mesh has no authored size, so one made from it starts at the unit
/// cube's.
fn reshaped(shape: ColliderShape, kind: Shape) -> ColliderShape {
    let (radius, half_tall) = match shape {
        ColliderShape::Box { half_extents } => (half_extents.x.max(half_extents.z), half_extents.y),
        ColliderShape::Sphere { radius } => (radius, radius),
        ColliderShape::Capsule {
            radius,
            half_height,
        } => (radius, half_height + radius),
        ColliderShape::Cylinder {
            radius,
            half_height,
        } => (radius, half_height),
        ColliderShape::Mesh | ColliderShape::ConvexHull => (0.5, 0.5),
    };
    match kind {
        Shape::Box => ColliderShape::Box {
            half_extents: Vec3::new(radius, half_tall, radius),
        },
        Shape::Sphere => ColliderShape::Sphere { radius },
        Shape::Capsule => ColliderShape::Capsule {
            radius,
            half_height: (half_tall - radius).max(0.),
        },
        Shape::Cylinder => ColliderShape::Cylinder {
            radius,
            half_height: half_tall,
        },
        Shape::Mesh => ColliderShape::Mesh,
        Shape::ConvexHull => ColliderShape::ConvexHull,
    }
}

/// Lengths a shape is authored in: from a millimetre up, since Jolt refuses
/// a shape with no extent.
const LENGTH: (f32, f32) = (0.001, 10_000.);

fn collider_rows(
    collider: Collider,
    has_body: bool,
    entity: orrin_ecs::Entity,
    cx: &mut Context<Workspace>,
) -> Vec<AnyElement> {
    let edit = move |change: fn(&mut Collider, f32)| {
        move |workspace: &mut Workspace, value: f32| {
            let mut next = collider;
            change(&mut next, value);
            post(workspace, entity, COLLIDER, next);
        }
    };
    let kind = shape_of(collider.shape);
    let mut rows = vec![hinted(
        "Shape",
        "A box, sphere, capsule or cylinder is sized here; a mesh or convex hull is read \
         from the entity's mesh",
        select(
            "collider-shape",
            kind,
            &[
                (Shape::Box, "Box"),
                (Shape::Sphere, "Sphere"),
                (Shape::Capsule, "Capsule"),
                (Shape::Cylinder, "Cylinder"),
                (Shape::Mesh, "Mesh"),
                (Shape::ConvexHull, "Convex hull"),
            ],
            move |workspace, chosen| {
                if chosen != kind {
                    let mut next = collider;
                    next.shape = reshaped(collider.shape, chosen);
                    post(workspace, entity, COLLIDER, next);
                }
            },
            cx,
        ),
    )];
    let length = |key: &str, value: f32, change: fn(&mut Collider, f32), cx: &mut _| {
        suffixed(
            number(key, value, 0.01, LENGTH, None, edit(change), cx),
            "m",
        )
    };
    match collider.shape {
        ColliderShape::Box { half_extents } => {
            let extents = half_extents.to_array();
            let axes: Vec<AnyElement> = (0..3)
                .map(|axis| {
                    number(
                        &format!("half-extents:{axis}"),
                        extents[axis],
                        0.01,
                        LENGTH,
                        Some(theme::axis(axis)),
                        move |workspace, reached| {
                            let mut next = collider;
                            if let ColliderShape::Box { half_extents } = &mut next.shape {
                                half_extents[axis] = reached;
                            }
                            post(workspace, entity, COLLIDER, next);
                        },
                        cx,
                    )
                })
                .collect();
            rows.push(hinted(
                "Half extents",
                "Half the box's size on each axis, before the transform's scale",
                suffixed(
                    h_flex().flex_1().gap_1().children(axes).into_any_element(),
                    "m",
                ),
            ));
        }
        ColliderShape::Sphere { radius } => {
            rows.push(row(
                "Radius".into(),
                0,
                length(
                    "radius",
                    radius,
                    |c, v| {
                        if let ColliderShape::Sphere { radius } = &mut c.shape {
                            *radius = v;
                        }
                    },
                    cx,
                ),
            ));
        }
        ColliderShape::Capsule {
            radius,
            half_height,
        }
        | ColliderShape::Cylinder {
            radius,
            half_height,
        } => {
            rows.push(row(
                "Radius".into(),
                0,
                length(
                    "radius",
                    radius,
                    |c, v| {
                        if let ColliderShape::Capsule { radius, .. }
                        | ColliderShape::Cylinder { radius, .. } = &mut c.shape
                        {
                            *radius = v;
                        }
                    },
                    cx,
                ),
            ));
            let hint = if kind == Shape::Capsule {
                "From the centre to where each hemisphere begins: the whole is \
                 2 × (half height + radius) tall"
            } else {
                "Half its height, along its local Y axis"
            };
            rows.push(hinted(
                "Half height",
                hint,
                length(
                    "half-height",
                    half_height,
                    |c, v| {
                        if let ColliderShape::Capsule { half_height, .. }
                        | ColliderShape::Cylinder { half_height, .. } = &mut c.shape
                        {
                            *half_height = v;
                        }
                    },
                    cx,
                ),
            ));
        }
        ColliderShape::Mesh | ColliderShape::ConvexHull => {
            // The physics step gives a rigid body a hull in place of a hollow
            // mesh; saying so here saves finding it in the log.
            let (note, colour) = if kind == Shape::Mesh && has_body {
                (
                    "A rigid body is given the convex hull instead",
                    theme::warning(),
                )
            } else {
                ("Read from the entity's mesh", theme::faint())
            };
            rows.push(row(
                "".into(),
                0,
                div()
                    .text_size(px(11.))
                    .text_color(colour)
                    .child(note)
                    .into_any_element(),
            ));
        }
    }
    rows.push(hinted(
        "Is trigger",
        "Reports entering and leaving like a solid one, but pushes nothing and is never \
         pushed",
        check(
            "is-trigger",
            collider.is_trigger,
            move |workspace, on| {
                let mut next = collider;
                next.is_trigger = on;
                post(workspace, entity, COLLIDER, next);
            },
            cx,
        ),
    ));
    rows.push(hinted(
        "Friction",
        "Where two colliders meet, the geometric mean of theirs",
        slider(
            "friction",
            collider.friction,
            (0., 1.),
            false,
            "",
            edit(|c, v| c.friction = v),
            cx,
        ),
    ));
    rows.push(hinted(
        "Restitution",
        "How much of its speed a bounce gives back; where two meet, the larger wins",
        slider(
            "restitution",
            collider.restitution,
            (0., 1.),
            false,
            "",
            edit(|c, v| c.restitution = v),
            cx,
        ),
    ));
    const LAYERS: [(u32, &str); PHYSICS_LAYERS as usize] = [
        (0, "0"),
        (1, "1"),
        (2, "2"),
        (3, "3"),
        (4, "4"),
        (5, "5"),
        (6, "6"),
        (7, "7"),
    ];
    rows.push(hinted(
        "Layer",
        "Its row and column in the Physics Settings layer matrix",
        select(
            "collider-layer",
            collider.layer.min(PHYSICS_LAYERS - 1),
            &LAYERS,
            move |workspace, layer| {
                let mut next = collider;
                next.layer = layer;
                post(workspace, entity, COLLIDER, next);
            },
            cx,
        ),
    ));
    rows
}

fn body_rows(
    body: RigidBody,
    entity: orrin_ecs::Entity,
    cx: &mut Context<Workspace>,
) -> Vec<AnyElement> {
    let edit = move |change: fn(&mut RigidBody, f32)| {
        move |workspace: &mut Workspace, value: f32| {
            let mut next = body;
            change(&mut next, value);
            post(workspace, entity, RIGID_BODY, next);
        }
    };
    let switch = |key: &'static str, on: bool, change: fn(&mut RigidBody, bool), cx: &mut _| {
        check(
            key,
            on,
            move |workspace, on| {
                let mut next = body;
                change(&mut next, on);
                post(workspace, entity, RIGID_BODY, next);
            },
            cx,
        )
    };
    vec![
        hinted(
            "Kinematic",
            "Moved by its transform like a plain collider, but still pushes what it moves \
             into — a lift, a door",
            switch("kinematic", body.kinematic, |b, on| b.kinematic = on, cx),
        ),
        row(
            "Mass".into(),
            0,
            slider(
                "mass",
                body.mass,
                (0.01, 10_000.),
                true,
                " kg",
                edit(|b, v| b.mass = v),
                cx,
            ),
        ),
        hinted(
            "Gravity scale",
            "1 falls at the scene's gravity, 0 floats",
            number(
                "gravity-scale",
                body.gravity_scale,
                0.01,
                (-100., 100.),
                None,
                edit(|b, v| b.gravity_scale = v),
                cx,
            ),
        ),
        hinted(
            "Linear damping",
            "The fraction of its velocity it loses each second",
            slider(
                "linear-damping",
                body.linear_damping,
                (0., 1.),
                false,
                "",
                edit(|b, v| b.linear_damping = v),
                cx,
            ),
        ),
        hinted(
            "Angular damping",
            "The fraction of its spin it loses each second",
            slider(
                "angular-damping",
                body.angular_damping,
                (0., 1.),
                false,
                "",
                edit(|b, v| b.angular_damping = v),
                cx,
            ),
        ),
        hinted(
            "Continuous",
            "Sweeps it along its motion each step, so a fast body cannot pass through \
             something thin; costs a cast per step",
            switch("continuous", body.continuous, |b, on| b.continuous = on, cx),
        ),
        hinted(
            "Lock rotation",
            "Never turns: a character's capsule, a crate that should only slide",
            switch(
                "lock-rotation",
                body.lock_rotation,
                |b, on| b.lock_rotation = on,
                cx,
            ),
        ),
    ]
}
