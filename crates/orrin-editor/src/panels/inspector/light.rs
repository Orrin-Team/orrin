//! A light as Unity's Light inspector and the egui editor drew it, rather than
//! as its raw fields: its type as a choice that converts it, its colour as a
//! swatch, its power in the unit the field is named for on a logarithmic bar,
//! its channels as bits, and the per-light shadow overrides behind the switch
//! that turns its shadows on.
//!
//! Each control edits a copy of the light as it was when drawn and posts the
//! whole value, so a drag is one undoable gesture like any other edit.

use gpui_kit::component::{Sizable, h_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{AnyElement, Context, IntoElement, ParentElement, SharedString, Styled, div, px};
use orrin_core::editor::pick::LightKind;
use orrin_core::scene::registry::LIGHT;
use orrin_core::scene::{INHERIT, Light, LightShadows, MAX_SHADOW_SHARPNESS};
use orrin_registry::Reflect as _;

use super::row;
use super::widgets::{bits, check, choice, colour, slider};
use crate::theme;
use crate::workspace::Workspace;

pub(super) fn drawn_here(id: &orrin_registry::ComponentId) -> bool {
    *id == LIGHT
}

/// Post `light` as the entity's.
fn post(workspace: &mut Workspace, entity: orrin_ecs::Entity, light: Light) {
    super::all(&mut workspace.session.state, |state| {
        state.edit(entity, LIGHT, light.to_value())
    });
}

/// The light's rows, or nothing when the entity has none.
pub(super) fn rows(
    workspace: &Workspace,
    entity: orrin_ecs::Entity,
    cx: &mut Context<Workspace>,
) -> Option<Vec<AnyElement>> {
    let light = *workspace.runtime.world.get::<Light>(entity)?;
    let edit = move |change: fn(&mut Light, f32)| {
        move |workspace: &mut Workspace, value: f32| {
            let mut next = light;
            change(&mut next, value);
            post(workspace, entity, next);
        }
    };
    let kind = match light {
        Light::Directional { .. } => LightKind::Sun,
        Light::Point { .. } => LightKind::Point,
        Light::Spot { .. } => LightKind::Spot,
    };
    let mut rows = vec![row(
        "Type".into(),
        0,
        choice(
            "light-type",
            kind,
            &[
                (LightKind::Sun, "Directional"),
                (LightKind::Point, "Point"),
                (LightKind::Spot, "Spot"),
            ],
            move |workspace, chosen| {
                if chosen != kind {
                    post(workspace, entity, retyped(light, chosen));
                }
            },
            cx,
        ),
    )];
    let (Light::Directional {
        color, channels, ..
    }
    | Light::Point {
        color, channels, ..
    }
    | Light::Spot {
        color, channels, ..
    }) = light;
    rows.push(row(
        "Colour".into(),
        0,
        colour(
            "light-colour",
            color.to_array(),
            move |workspace, rgb| {
                let mut next = light;
                let (Light::Directional { color, .. }
                | Light::Point { color, .. }
                | Light::Spot { color, .. }) = &mut next;
                *color = rgb.into();
                post(workspace, entity, next);
            },
            cx,
        ),
    ));
    match light {
        Light::Directional { lux, .. } => {
            rows.push(hinted(
                "Illuminance",
                "Noon sun 100 000, overcast 20 000, sunset under 1 000",
                slider(
                    "lux",
                    lux,
                    (1., 150_000.),
                    true,
                    " lx",
                    edit(|light, v| {
                        if let Light::Directional { lux, .. } = light {
                            *lux = v;
                        }
                    }),
                    cx,
                ),
            ));
        }
        Light::Point {
            lumens,
            range,
            casts_shadows,
            shadows,
            ..
        }
        | Light::Spot {
            lumens,
            range,
            casts_shadows,
            shadows,
            ..
        } => {
            rows.push(hinted(
                "Power",
                "Domestic bulb 800, shop light 4 000, flood tens of thousands",
                slider(
                    "lumens",
                    lumens,
                    (1., 100_000.),
                    true,
                    " lm",
                    edit(|light, v| {
                        if let Light::Point { lumens, .. } | Light::Spot { lumens, .. } = light {
                            *lumens = v;
                        }
                    }),
                    cx,
                ),
            ));
            rows.push(hinted(
                "Range",
                "Where the falloff reaches zero: a budget, not a brightness",
                slider(
                    "range",
                    range,
                    (0., 100.),
                    false,
                    " m",
                    edit(|light, v| {
                        if let Light::Point { range, .. } | Light::Spot { range, .. } = light {
                            *range = v;
                        }
                    }),
                    cx,
                ),
            ));
            if let Light::Spot {
                inner_angle,
                outer_angle,
                reflector,
                ..
            } = light
            {
                rows.push(hinted(
                    "Reflector",
                    "On, the cone concentrates the power; off, it only masks a bare bulb",
                    check(
                        "reflector",
                        reflector,
                        move |workspace, on| {
                            let mut next = light;
                            if let Light::Spot { reflector, .. } = &mut next {
                                *reflector = on;
                            }
                            post(workspace, entity, next);
                        },
                        cx,
                    ),
                ));
                // The inner cone cannot leave the outer one: the falloff
                // divides by their difference.
                rows.push(hinted(
                    "Outer angle",
                    "Half angle from the axis, where the cone reaches nothing",
                    slider(
                        "outer",
                        outer_angle,
                        (1., 89.),
                        false,
                        "°",
                        edit(|light, v| {
                            if let Light::Spot {
                                inner_angle,
                                outer_angle,
                                ..
                            } = light
                            {
                                *outer_angle = v;
                                *inner_angle = inner_angle.min(v);
                            }
                        }),
                        cx,
                    ),
                ));
                rows.push(hinted(
                    "Inner angle",
                    "Half angle out to which it is still at full brightness",
                    slider(
                        "inner",
                        inner_angle,
                        (0., outer_angle),
                        false,
                        "°",
                        edit(|light, v| {
                            if let Light::Spot {
                                inner_angle,
                                outer_angle,
                                ..
                            } = light
                            {
                                *inner_angle = v.min(*outer_angle);
                            }
                        }),
                        cx,
                    ),
                ));
            }
            rows.push(row(
                "Shadows".into(),
                0,
                check(
                    "casts",
                    casts_shadows,
                    move |workspace, on| {
                        let mut next = light;
                        if let Light::Point { casts_shadows, .. }
                        | Light::Spot { casts_shadows, .. } = &mut next
                        {
                            *casts_shadows = on;
                        }
                        post(workspace, entity, next);
                    },
                    cx,
                ),
            ));
            if casts_shadows {
                rows.extend(shadow_rows(light, shadows, entity, cx));
            }
        }
    }
    rows.push(hinted(
        "Channels",
        "Lights and meshes that share a channel see each other",
        bits(
            "channels",
            channels,
            move |workspace, mask| {
                let mut next = light;
                let (Light::Directional { channels, .. }
                | Light::Point { channels, .. }
                | Light::Spot { channels, .. }) = &mut next;
                *channels = mask;
                post(workspace, entity, next);
            },
            cx,
        ),
    ));
    Some(rows)
}

/// A row whose label explains itself on hover.
fn hinted(label: &'static str, hint: &'static str, editor: AnyElement) -> AnyElement {
    use gpui_kit::{InteractiveElement as _, StatefulInteractiveElement as _};
    div()
        .id(SharedString::from(format!("hint:{label}")))
        .tooltip(move |window, cx| {
            gpui_kit::component::tooltip::Tooltip::new(hint).build(window, cx)
        })
        .child(row(label.into(), 0, editor))
        .into_any_element()
}

/// How one light's shadow differs from the scene's.
fn shadow_rows(
    light: Light,
    shadows: LightShadows,
    entity: orrin_ecs::Entity,
    cx: &mut Context<Workspace>,
) -> Vec<AnyElement> {
    use orrin_core::scene::ShadowUpdate;
    let with = move |change: fn(&mut LightShadows, f32)| {
        move |workspace: &mut Workspace, value: f32| {
            let mut next = light;
            if let Light::Point { shadows, .. } | Light::Spot { shadows, .. } = &mut next {
                change(shadows, value);
            }
            post(workspace, entity, next);
        }
    };
    let set = move |workspace: &mut Workspace, change: &dyn Fn(&mut LightShadows)| {
        let mut next = light;
        if let Light::Point { shadows, .. } | Light::Spot { shadows, .. } = &mut next {
            change(shadows);
        }
        post(workspace, entity, next);
    };
    let mut rows = vec![
        hinted(
            "Shadow tile",
            "The largest tile a face gets; smaller as the light covers less screen",
            choice(
                "tile",
                shadows.resolution,
                &[
                    (0, "Scene"),
                    (128, "128"),
                    (256, "256"),
                    (512, "512"),
                    (1024, "1024"),
                ],
                move |workspace, size| set(workspace, &|s| s.resolution = size),
                cx,
            ),
        ),
        hinted(
            "Priority",
            "Worth this much more of a tile than another light when they run short",
            slider(
                "priority",
                shadows.priority,
                (0.1, 10.),
                true,
                "",
                with(|s, v| s.priority = v),
                cx,
            ),
        ),
        hinted(
            "Shadow range",
            "How far its shadows reach; zero is as far as its light",
            slider(
                "shadow-range",
                shadows.range,
                (0., 100.),
                false,
                " m",
                with(|s, v| s.range = v),
                cx,
            ),
        ),
        row(
            "Update".into(),
            0,
            choice(
                "update",
                shadows.update,
                &[
                    (ShadowUpdate::Always, "Always"),
                    (ShadowUpdate::OnChange, "On change"),
                    (ShadowUpdate::OnDemand, "On demand"),
                ],
                move |workspace, update| set(workspace, &|s| s.update = update),
                cx,
            ),
        ),
    ];
    if shadows.update == ShadowUpdate::OnDemand {
        rows.push(row(
            "".into(),
            0,
            gpui_kit::component::button::Button::new("redraw-shadow")
                .label("Redraw")
                .xsmall()
                .on_click(cx.listener(move |this, _, _, cx| {
                    set(this, &|s| s.revision = s.revision.wrapping_add(1));
                    cx.notify();
                }))
                .into_any_element(),
        ));
    }
    // Each is the scene's setting until switched on, as the egui editor had.
    for (label, value, start, (min, max), log, unit, field) in [
        (
            "Softness",
            shadows.softness,
            0.03,
            (0.001, 0.5),
            true,
            " m",
            (|s: &mut LightShadows, v| s.softness = v) as fn(&mut LightShadows, f32),
        ),
        (
            "Sharpness",
            shadows.sharpness,
            0.,
            (0., MAX_SHADOW_SHARPNESS),
            false,
            "",
            |s, v| s.sharpness = v,
        ),
        (
            "Bias",
            shadows.constant_bias,
            2.,
            (0., 8.),
            false,
            "",
            |s, v| s.constant_bias = v,
        ),
        (
            "Slope bias",
            shadows.slope_bias,
            3.,
            (0., 8.),
            false,
            "",
            |s, v| s.slope_bias = v,
        ),
    ] {
        let overrides = value >= 0.;
        let toggle = check(
            label,
            overrides,
            move |workspace, on| {
                let mut next = light;
                if let Light::Point { shadows, .. } | Light::Spot { shadows, .. } = &mut next {
                    field(shadows, if on { start } else { INHERIT });
                }
                post(workspace, entity, next);
            },
            cx,
        );
        let editor = h_flex()
            .w_full()
            .gap_2()
            .items_center()
            .child(toggle)
            .map(|this| {
                if overrides {
                    this.child(div().flex_1().child(slider(
                        label,
                        value,
                        (min, max),
                        log,
                        unit,
                        with(field),
                        cx,
                    )))
                } else {
                    this.child(
                        div()
                            .text_size(px(11.))
                            .text_color(theme::faint())
                            .child("Scene's"),
                    )
                }
            })
            .into_any_element();
        rows.push(row(label.into(), 0, editor));
    }
    rows
}

/// `light` as another kind. The colour and channels carry over, and between
/// a point and a spot so does the bulb; a sun's lux and a bulb's lumens
/// measure different things, so neither is made from the other.
fn retyped(light: Light, kind: LightKind) -> Light {
    let (Light::Directional { color, .. } | Light::Point { color, .. } | Light::Spot { color, .. }) =
        light;
    let (Light::Directional { channels, .. }
    | Light::Point { channels, .. }
    | Light::Spot { channels, .. }) = light;
    let bulb = match light {
        Light::Point {
            lumens,
            range,
            casts_shadows,
            shadows,
            ..
        }
        | Light::Spot {
            lumens,
            range,
            casts_shadows,
            shadows,
            ..
        } => Some((lumens, range, casts_shadows, shadows)),
        Light::Directional { .. } => None,
    };
    let mut retyped = match kind {
        LightKind::Sun => Light::default(),
        LightKind::Point => Light::default_point(),
        LightKind::Spot => Light::default_spot(),
    };
    match &mut retyped {
        Light::Directional {
            color: new,
            channels: lit,
            ..
        } => (*new, *lit) = (color, channels),
        Light::Point {
            color: new,
            lumens,
            range,
            casts_shadows,
            channels: lit,
            shadows,
        }
        | Light::Spot {
            color: new,
            lumens,
            range,
            casts_shadows,
            channels: lit,
            shadows,
            ..
        } => {
            (*new, *lit) = (color, channels);
            if let Some(bulb) = bulb {
                (*lumens, *range, *casts_shadows, *shadows) = bulb;
            }
        }
    }
    retyped
}
