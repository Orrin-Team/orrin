//! The Render tab: the scene's `RenderSettings` as a quality preset and its
//! effects, each with what it costs now.

use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::{Selectable, Sizable, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};
use orrin_registry::Value;

use super::fields;
use crate::theme;
use crate::workspace::Workspace;

/// An effect the Render tab lists: what it is called, the field of
/// `RenderSettings` it switches, and the GPU passes it costs.
struct Effect {
    label: &'static str,
    path: [&'static str; 2],
    passes: &'static [&'static str],
}

const EFFECTS: [Effect; 15] = [
    Effect {
        label: "Shadows",
        path: ["shadows", "enabled"],
        passes: &["shadows", "shadow_static"],
    },
    Effect {
        label: "Ambient occlusion",
        path: ["ssao", "enabled"],
        passes: &["ssao_"],
    },
    Effect {
        label: "Contact shadows",
        path: ["contact_shadows", "enabled"],
        passes: &["contact_shadows"],
    },
    Effect {
        label: "Global illumination",
        path: ["gi", "enabled"],
        passes: &["gi_"],
    },
    Effect {
        label: "Reflections",
        path: ["ssr", "enabled"],
        passes: &["ssr_"],
    },
    Effect {
        label: "Subsurface scattering",
        path: ["subsurface", "enabled"],
        passes: &["subsurface_"],
    },
    Effect {
        label: "Transparency",
        path: ["transparency", "enabled"],
        passes: &["oit_"],
    },
    Effect {
        label: "Refraction",
        path: ["refraction", "enabled"],
        passes: &["refraction_"],
    },
    Effect {
        label: "Decals",
        path: ["decals", "enabled"],
        passes: &[],
    },
    Effect {
        label: "Volumetric fog",
        path: ["fog", "volumetric"],
        passes: &["fog_"],
    },
    Effect {
        label: "Bloom",
        path: ["bloom", "enabled"],
        passes: &["bloom_"],
    },
    Effect {
        label: "Temporal anti-aliasing",
        path: ["taa", "enabled"],
        passes: &["taa_resolve", "reactive_mask"],
    },
    Effect {
        label: "Motion blur",
        path: ["motion_blur", "enabled"],
        passes: &["motion_blur_"],
    },
    Effect {
        label: "Depth of field",
        path: ["dof", "enabled"],
        passes: &["dof_"],
    },
    Effect {
        label: "Ray tracing",
        path: ["ray_tracing", "enabled"],
        passes: &["ray_"],
    },
];

/// Unreal's scalability levels, as the effects each one turns on. A preset
/// switches only what trades picture for frame time; depth of field and motion
/// blur are how a shot looks, and reflections and ray tracing are still
/// experimental, so those are left as they are.
const PRESETS: [(&str, &[&str]); 4] = [
    ("Low", &["shadows", "taa"]),
    ("Medium", &["shadows", "taa", "ssao", "bloom", "subsurface"]),
    (
        "High",
        &[
            "shadows",
            "taa",
            "ssao",
            "bloom",
            "subsurface",
            "contact_shadows",
            "fog",
        ],
    ),
    (
        "Ultra",
        &[
            "shadows",
            "taa",
            "ssao",
            "bloom",
            "subsurface",
            "contact_shadows",
            "fog",
            "gi",
        ],
    ),
];
const SCALED: [&str; 8] = [
    "shadows",
    "taa",
    "ssao",
    "bloom",
    "subsurface",
    "contact_shadows",
    "fog",
    "gi",
];

fn flag_mut<'a>(value: &'a mut Value, path: [&str; 2]) -> Option<&'a mut bool> {
    let Value::Struct(members) = value else {
        return None;
    };
    let (_, inner) = members.iter_mut().find(|(name, _)| name == path[0])?;
    let Value::Struct(members) = inner else {
        return None;
    };
    match members.iter_mut().find(|(name, _)| name == path[1])? {
        (_, Value::Bool(on)) => Some(on),
        _ => None,
    }
}

fn flag(value: &Value, path: [&str; 2]) -> Option<bool> {
    flag_mut(&mut value.clone(), path).map(|on| *on)
}

/// The Render tab: a quality preset, then each effect with its switch and
/// what it costs on this GPU now, from the profiler's per-pass timings —
/// Unreal's scalability with RenderDoc's numbers beside it. Every field of the
/// scene's `RenderSettings` is under Advanced. All of it is one undoable edit
/// of that component.
pub fn render_settings(
    workspace: &mut Workspace,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let id = orrin_core::scene::registry::RENDER_SETTINGS;
    let world = &workspace.runtime.world;
    let carrier = workspace.runtime.registry.get(&id).and_then(|vtable| {
        world
            .entities()
            .find(|&entity| vtable.has(world, entity))
            .and_then(|entity| Some((entity, vtable.read(world, entity)?)))
    });
    let Some((entity, value)) = carrier else {
        return v_flex()
            .px_3()
            .gap_2()
            .child(
                div()
                    .text_color(theme::faint())
                    .child("This scene uses the engine's defaults."),
            )
            .child(
                Button::new("add-render-settings")
                    .label("Give the scene its own settings")
                    .ghost()
                    .small()
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.session.state.request_add_render_settings();
                        cx.notify();
                    })),
            )
            .into_any_element();
    };

    let timing = orrin_core::profile::gpu_passes_enabled();
    let passes = world
        .resource::<orrin_core::profile::Profiler>()
        .aggregate(orrin_core::profile::Lane::Gpu);
    let frame_ms = world.resource::<orrin_core::stats::FrameStats>().gpu_ms();
    let cost = |effect: &Effect| -> Option<f32> {
        if !timing || effect.passes.is_empty() {
            return None;
        }
        // `None` until the GPU has reported one of the effect's passes.
        passes
            .iter()
            .filter(|row| effect.passes.iter().any(|pass| row.name.starts_with(pass)))
            .map(|row| row.avg_ms)
            .reduce(|sum, ms| sum + ms)
    };
    let costs: Vec<Option<f32>> = EFFECTS.iter().map(cost).collect();
    let dearest = costs
        .iter()
        .flatten()
        .copied()
        .fold(0f32, f32::max)
        .max(0.01);

    let preset = PRESETS.iter().position(|(_, on)| {
        SCALED.iter().all(|field| {
            let path = EFFECTS
                .iter()
                .find(|effect| effect.path[0] == *field)
                .map(|effect| effect.path)
                .expect("every scaled field is an effect");
            flag(&value, path) == Some(on.contains(field))
        })
    });
    let presets = h_flex()
        .px_3()
        .pb_2()
        .gap_1()
        .items_center()
        .children(PRESETS.iter().enumerate().map(|(index, (name, on))| {
            let (base, on, id) = (value.clone(), *on, id.clone());
            Button::new(SharedString::from(format!("preset-{name}")))
                .label(*name)
                .ghost()
                .xsmall()
                .selected(preset == Some(index))
                .on_click(cx.listener(move |this, _, _, cx| {
                    let mut value = base.clone();
                    for effect in &EFFECTS {
                        if SCALED.contains(&effect.path[0])
                            && let Some(flag) = flag_mut(&mut value, effect.path)
                        {
                            *flag = on.contains(&effect.path[0]);
                        }
                    }
                    this.session.state.edit(entity, id.clone(), value);
                    cx.notify();
                }))
        }))
        .child(div().flex_1())
        .child(
            div()
                .font_family(theme::MONO)
                .text_size(px(11.))
                .text_color(theme::muted())
                .child(SharedString::from(
                    frame_ms.map_or_else(|| "—".to_owned(), |ms| format!("{ms:.2} ms")),
                )),
        );

    let weak = cx.entity().downgrade();
    let rows: Vec<AnyElement> = EFFECTS
        .iter()
        .zip(costs)
        .enumerate()
        .filter_map(|(index, (effect, cost))| {
            let on = flag(&value, effect.path)?;
            let base = value.clone();
            let path = effect.path;
            let switch = gpui_kit::component::switch::Switch::new(("effect", index))
                .checked(on)
                .xsmall()
                .on_click({
                    let weak = weak.clone();
                    let id = id.clone();
                    move |checked, _, cx| {
                        let mut value = base.clone();
                        if let Some(flag) = flag_mut(&mut value, path) {
                            *flag = *checked;
                        }
                        let id = id.clone();
                        let _ = weak.update(cx, |this, cx| {
                            this.session.state.edit(entity, id, value);
                            cx.notify();
                        });
                    }
                });
            let shown_cost = match (on, cost) {
                (false, _) => "off".to_owned(),
                (true, Some(ms)) => format!("{ms:.2}"),
                (true, None) if effect.passes.is_empty() => "forward".to_owned(),
                (true, None) => "—".to_owned(),
            };
            let bar = cost.filter(|_| on).map(|ms| {
                div()
                    .h(px(4.))
                    .w(gpui_kit::relative((ms / dearest).clamp(0.02, 1.)))
                    .rounded(px(2.))
                    .bg(if ms > 0.3 {
                        theme::warning()
                    } else {
                        theme::accent()
                    })
            });
            Some(
                h_flex()
                    .h(theme::ROW)
                    .px_3()
                    .gap_2()
                    .items_center()
                    .child(switch)
                    .child(
                        div()
                            .w(px(132.))
                            .flex_none()
                            .truncate()
                            .text_color(if on { theme::text() } else { theme::faint() })
                            .child(effect.label),
                    )
                    .child(
                        div()
                            .w(px(56.))
                            .flex_none()
                            .text_right()
                            .whitespace_nowrap()
                            .font_family(theme::MONO)
                            .text_size(px(11.))
                            .text_color(theme::muted())
                            .child(SharedString::from(shown_cost)),
                    )
                    .child(div().flex_1().children(bar))
                    .into_any_element(),
            )
        })
        .collect();

    let advanced = workspace.inspector.render_advanced;
    let mut fields_rows = Vec::new();
    if advanced {
        fields(
            &mut fields_rows,
            &SharedString::from("Render settings"),
            workspace,
            entity,
            &id,
            &value,
            &mut Vec::new(),
            0,
            window,
            cx,
        );
    }
    div()
        .id("render-settings")
        .flex_1()
        .min_h_0()
        .overflow_y_scroll()
        .child(
            v_flex()
                .pt_1()
                .pb_3()
                .child(presets)
                .children(rows)
                .when(!timing, |this| {
                    this.child(
                        div()
                            .px_3()
                            .pt_1()
                            .text_size(px(11.))
                            .text_color(theme::faint())
                            .child("Turn on Time each GPU pass in the Profiler to see each effect's cost"),
                    )
                })
                .child(
                    h_flex()
                        .id("render-advanced")
                        .mt_2()
                        .h(px(28.))
                        .px_2()
                        .gap_1p5()
                        .items_center()
                        .border_t_1()
                        .border_color(theme::hairline())
                        .cursor_pointer()
                        .text_color(theme::muted())
                        .font_weight(FontWeight::MEDIUM)
                        .child(
                            gpui_kit::component::Icon::new(if advanced {
                                gpui_kit::assets::IconName::ChevronDown
                            } else {
                                gpui_kit::assets::IconName::ChevronRight
                            })
                            .xsmall(),
                        )
                        .child("Advanced")
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.inspector.render_advanced = !this.inspector.render_advanced;
                            cx.notify();
                        })),
                )
                .children(fields_rows.into_iter().map(|(_, row)| row)),
        )
        .into_any_element()
}
