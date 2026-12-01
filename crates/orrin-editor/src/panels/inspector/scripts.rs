//! Each C# Behaviour on the entity as a card of its own, as the egui editor
//! drew them, after the engine's components.
//!
//! The switch in its header is the Behaviour's *desired* state, written
//! straight into `Scripts` rather than through the edit pipeline: the script
//! tick sees the change next frame and dispatches OnEnable or OnDisable itself.
//! A Behaviour a hook threw in is faulted and skipped by every tick, and says
//! so, with a way to re-arm it. Its fields are drawn as their attributes ask —
//! hidden, under a header, with a hint, on a slider within a range — and
//! anything else as the generic rows draw it.
//!
//! A Behaviour with no `[Component]` has no id for the edit pipeline to name,
//! so it is shown without fields and cannot be removed here: a removal that
//! skipped the pipeline would be the one edit undo never saw.
//!
//! Every entity reference, here or in any other component, is an
//! [`entity_slot`]: the asset slot's interaction over the world rather than
//! the asset index.

use std::rc::Rc;

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::menu::{DropdownMenu as _, PopupMenuItem};
use gpui_kit::component::switch::Switch;
use gpui_kit::component::{Icon, Sizable, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, ClickEvent, Context, FontWeight, InteractiveElement, IntoElement, ParentElement,
    SharedString, StatefulInteractiveElement, Styled, Window, div, px,
};
use orrin_core::scene::entity_ref;
use orrin_core::scene::{Name, Scripts};
use orrin_registry::{ComponentId, EntityId, FieldInfo, Value};

use super::material::{Choice, Pick, list, listing, toggle_list};
use super::{Step, row, widgets};
use crate::panels::hierarchy::Dragged;
use crate::theme;
use crate::workspace::Workspace;

/// What a card needs of one Behaviour, copied out: reading its fields
/// through the registry borrows the same storage.
struct Shown {
    type_name: String,
    enabled: bool,
    faulted: bool,
    active: bool,
    started: bool,
}

/// One card per Behaviour on `entity`, in attach order.
pub(super) fn cards(
    workspace: &mut Workspace,
    entity: orrin_ecs::Entity,
    query: &str,
    marked: &[ComponentId],
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> Vec<AnyElement> {
    let shown: Vec<Shown> = workspace
        .runtime
        .world
        .get::<Scripts>(entity)
        .map(|scripts| {
            scripts
                .iter()
                .map(|script| Shown {
                    type_name: script.type_name.clone(),
                    enabled: script.enabled,
                    faulted: script.faulted,
                    active: script.active,
                    started: script.started,
                })
                .collect()
        })
        .unwrap_or_default();
    let mut cards = Vec::new();
    for (ix, script) in shown.into_iter().enumerate() {
        let binding = workspace.runtime.registry.components().find(|vtable| {
            vtable
                .script
                .as_ref()
                .is_some_and(|binding| binding.type_name == script.type_name)
        });
        let title: SharedString = match binding {
            Some(vtable) => vtable.name.to_string().into(),
            None => {
                let qualified = script.type_name.split(',').next().unwrap_or_default();
                qualified
                    .rsplit(['.', '+'])
                    .next()
                    .unwrap_or(qualified)
                    .to_owned()
                    .into()
            }
        };
        let component = binding.map(|vtable| vtable.id.clone());
        let annotations: Vec<FieldInfo> = binding
            .and_then(|vtable| vtable.script.as_ref())
            .map(|binding| binding.fields.clone())
            .unwrap_or_default();
        let value = binding.and_then(|vtable| vtable.read(&workspace.runtime.world, entity));

        let key = component
            .clone()
            .unwrap_or_else(|| ComponentId::owned(format!("script:{}", script.type_name)));
        let folded = workspace.inspector.folded.contains(&key) && query.is_empty();
        let mut rows: Vec<(SharedString, AnyElement)> = Vec::new();
        if !folded {
            if script.faulted {
                rows.push(("State".into(), fault_row(entity, &script.type_name, cx)));
            }
            if let (Some(component), Some(Value::Struct(bag))) = (&component, &value) {
                for (name, field) in bag {
                    let info = annotations.iter().find(|info| info.name == *name);
                    field_rows(
                        &mut rows, &title, workspace, entity, component, name, field, info, window,
                        cx,
                    );
                }
            }
        }
        if !query.is_empty() && !title.to_lowercase().contains(query) {
            rows.retain(|(label, _)| label.to_lowercase().contains(query));
            if rows.is_empty() {
                continue;
            }
        }
        let lifecycle = match (script.faulted, script.active, script.started) {
            (true, ..) => "faulted",
            (false, true, _) => "active",
            (false, false, true) => "inactive",
            (false, false, false) => "not started",
        };
        let overridden = component.as_ref().is_some_and(|id| marked.contains(id));
        cards.push(
            v_flex()
                .border_t_1()
                .border_color(theme::hairline())
                .pb_1()
                .child(header(
                    ix,
                    entity,
                    &script,
                    title,
                    format!("{} · {lifecycle}", script.type_name).into(),
                    key,
                    folded,
                    overridden,
                    component,
                    cx,
                ))
                .children(rows.into_iter().map(|(_, row)| row))
                .into_any_element(),
        );
    }
    cards
}

/// A card's header: fold, the Behaviour's switch, its name, and its ⋮ menu
/// when it has a component id to remove it by.
#[allow(clippy::too_many_arguments)]
fn header(
    ix: usize,
    entity: orrin_ecs::Entity,
    script: &Shown,
    title: SharedString,
    hint: SharedString,
    key: ComponentId,
    folded: bool,
    overridden: bool,
    component: Option<ComponentId>,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let fold = cx.listener(move |this: &mut Workspace, _: &ClickEvent, _, cx| {
        if !this.inspector.folded.remove(&key) {
            this.inspector.folded.insert(key.clone());
        }
        cx.notify();
    });
    let weak = cx.entity().downgrade();
    let switch = {
        let (weak, type_name) = (weak.clone(), script.type_name.clone());
        Switch::new(("script-enabled", ix))
            .checked(script.enabled)
            .xsmall()
            .on_click(move |checked, _, cx| {
                let _ = weak.update(cx, |this, cx| {
                    live(this, entity, &type_name, |script| script.enabled = *checked);
                    cx.notify();
                });
            })
    };
    let menu = component.map(|component| {
        Button::new(("script-menu", ix))
            .icon(IconName::EllipsisVertical)
            .ghost()
            .xsmall()
            .dropdown_menu(move |menu, _, _| {
                let (weak, component) = (weak.clone(), component.clone());
                menu.item(
                    PopupMenuItem::new("Remove component").on_click(move |_, _, cx| {
                        let _ = weak.update(cx, |this, cx| {
                            super::all(&mut this.session.state, |state| {
                                state.request_remove_component(entity, component.clone())
                            });
                            cx.notify();
                        });
                    }),
                )
            })
    });
    let (_, tint) = theme::kind(orrin_core::editor::kind::Kind::Script);
    h_flex()
        .id(("script-card", ix))
        .h(px(28.))
        .pl_2()
        .pr_1()
        .gap_1p5()
        .items_center()
        .child(
            div()
                .id(("script-fold", ix))
                .flex()
                .items_center()
                .gap_1p5()
                .flex_1()
                .min_w_0()
                .cursor_pointer()
                .on_click(fold)
                .tooltip(move |window, cx| {
                    gpui_kit::component::tooltip::Tooltip::new(hint.clone()).build(window, cx)
                })
                .child(
                    Icon::new(if folded {
                        IconName::ChevronRight
                    } else {
                        IconName::ChevronDown
                    })
                    .xsmall()
                    .text_color(theme::faint()),
                )
                .child(switch)
                .child(Icon::new(IconName::FileCode).xsmall().text_color(tint))
                .child(
                    div()
                        .truncate()
                        .text_color(if overridden {
                            theme::prefab()
                        } else {
                            theme::text()
                        })
                        .font_weight(FontWeight::MEDIUM)
                        .child(title),
                ),
        )
        .children(menu)
        .into_any_element()
}

/// Change the live Behaviour of `type_name` on `entity`.
fn live(
    workspace: &mut Workspace,
    entity: orrin_ecs::Entity,
    type_name: &str,
    change: impl FnOnce(&mut orrin_core::scene::ScriptComponent),
) {
    if let Some(mut scripts) = workspace.runtime.world.get_mut::<Scripts>(entity)
        && let Some(script) = scripts.get_mut(type_name)
    {
        change(script);
    }
}

/// A hook threw and the engine disabled the script; the log has the
/// exception. Clearing re-arms it from the next tick, the manual counterpart
/// of a hot reload re-creating it.
fn fault_row(
    entity: orrin_ecs::Entity,
    type_name: &str,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let type_name = type_name.to_owned();
    row(
        "State".into(),
        0,
        h_flex()
            .w_full()
            .gap_1p5()
            .items_center()
            .child(
                Icon::new(IconName::TriangleAlert)
                    .xsmall()
                    .text_color(theme::danger()),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .text_color(theme::danger())
                    .child("Faulted"),
            )
            .child(
                Button::new(SharedString::from(format!("clear-fault:{type_name}")))
                    .label("Clear fault")
                    .ghost()
                    .xsmall()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        live(this, entity, &type_name, |script| script.faulted = false);
                        cx.notify();
                    })),
            )
            .into_any_element(),
    )
}

/// One top-level field of a Behaviour, as its attributes ask.
#[allow(clippy::too_many_arguments)]
fn field_rows(
    rows: &mut Vec<(SharedString, AnyElement)>,
    title: &SharedString,
    workspace: &mut Workspace,
    entity: orrin_ecs::Entity,
    component: &ComponentId,
    name: &str,
    field: &Value,
    info: Option<&FieldInfo>,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) {
    if info.is_some_and(|info| info.hidden) {
        return;
    }
    if let Some(header) = info.and_then(|info| info.header.clone()) {
        rows.push((
            header.clone().into(),
            div()
                .px_3()
                .pt_1p5()
                .text_color(theme::text())
                .font_weight(FontWeight::MEDIUM)
                .child(header)
                .into_any_element(),
        ));
    }
    let first = rows.len();
    let range = info.and_then(|info| info.range);
    match (range, field) {
        // A range bounds only what a drag can produce: a value already
        // outside it is shown as it is until someone moves the slider.
        (Some(range), Value::F32(_) | Value::I32(_) | Value::U32(_)) => {
            let shown = match field {
                Value::F32(v) => *v,
                Value::I32(v) => *v as f32,
                Value::U32(v) => *v as f32,
                _ => 0.,
            };
            let path = vec![Step::Field(name.to_owned())];
            let component = component.clone();
            let label = super::pretty(name);
            let slider = widgets::slider(
                &format!("{}:{name}", component.as_str()),
                shown,
                range,
                false,
                "",
                move |workspace, reached| {
                    let Some(mut value) = workspace
                        .runtime
                        .registry
                        .get(&component)
                        .and_then(|vtable| vtable.read(&workspace.runtime.world, entity))
                    else {
                        return;
                    };
                    if super::set_number(&mut value, &path, f64::from(reached)) {
                        super::all(&mut workspace.session.state, |state| {
                            state.edit(entity, component.clone(), value)
                        });
                    }
                },
                cx,
            );
            rows.push((label.clone(), row(label, 0, slider)));
        }
        _ => super::member(
            rows,
            title,
            workspace,
            entity,
            component,
            name,
            field,
            &mut Vec::new(),
            0,
            window,
            cx,
        ),
    }
    if let Some(hint) = info.and_then(|info| info.tooltip.clone())
        && let Some((label, drawn)) = (first < rows.len()).then(|| rows.remove(first))
    {
        let hint = SharedString::from(hint);
        let wrapped = div()
            .id(SharedString::from(format!(
                "hint:{}:{name}",
                component.as_str()
            )))
            .tooltip(move |window, cx| {
                gpui_kit::component::tooltip::Tooltip::new(hint.clone()).build(window, cx)
            })
            .child(drawn)
            .into_any_element();
        rows.insert(first, (label, wrapped));
    }
}

/// One entity reference at `path` inside `component`: the target's name,
/// which opens a list of the scene's entities, a drop target for a row
/// dragged out of the hierarchy, and a way to empty it. Returns the field
/// and, while it is open, the list to draw under its row.
pub(super) fn entity_slot(
    workspace: &mut Workspace,
    entity: orrin_ecs::Entity,
    component: &ComponentId,
    id: EntityId,
    path: &[Step],
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> (AnyElement, Option<AnyElement>) {
    let key = format!("entity:{}:{:?}", component.as_str(), path);
    let world = &workspace.runtime.world;
    let current = entity_ref::entity_of(world, id);
    let name = match current {
        Some(target) => label(world, target),
        None if id.is_nil() => "None".to_owned(),
        None => "Missing entity".to_owned(),
    };
    let pick: Pick<orrin_ecs::Entity> = {
        let (component, path) = (component.clone(), path.to_vec());
        Rc::new(move |workspace, target| {
            let world = &workspace.runtime.world;
            let Some(mut value) = workspace
                .runtime
                .registry
                .get(&component)
                .and_then(|vtable| vtable.read(world, entity))
            else {
                return;
            };
            let to = target.map_or(EntityId::NIL, |target| entity_ref::id_of(world, target));
            if let Some(Value::Entity(held)) = super::leaf_mut(&mut value, &path)
                && *held != to
            {
                *held = to;
                super::all(&mut workspace.session.state, |state| {
                    state.edit(entity, component.clone(), value)
                });
            }
        })
    };
    let open = listing(workspace, &key);
    let filled = current.is_some();
    let field = h_flex()
        .id(SharedString::from(format!("slot:{key}")))
        .flex_1()
        .min_w_0()
        .h(px(22.))
        .px_1p5()
        .gap_2()
        .items_center()
        .rounded(px(4.))
        .bg(theme::raised())
        .border_1()
        .border_color(if open {
            theme::accent()
        } else {
            gpui_kit::transparent_black()
        })
        .hover(|this| this.bg(theme::pressed()))
        .cursor_pointer()
        .child(
            Icon::new(IconName::CircleDot)
                .xsmall()
                .text_color(theme::faint()),
        )
        .child(
            div()
                .flex_1()
                .min_w_0()
                .truncate()
                .text_color(if filled {
                    theme::text()
                } else {
                    theme::faint()
                })
                .child(SharedString::from(name)),
        )
        .child(
            Icon::new(IconName::ChevronDown)
                .xsmall()
                .text_color(theme::faint()),
        )
        .drag_over::<Dragged>(|this, _, _, _| {
            this.border_color(theme::accent()).bg(theme::selection())
        })
        .on_drop({
            let pick = pick.clone();
            cx.listener(move |this, dragged: &Dragged, _, cx| {
                pick(this, Some(dragged.entity));
                cx.notify();
            })
        })
        .on_click({
            let key = key.clone();
            cx.listener(move |this, _: &ClickEvent, window, cx| {
                toggle_list(this, &key, window, cx);
            })
        });
    let field = h_flex()
        .flex_1()
        .min_w_0()
        .gap_1()
        .child(field)
        .when(!id.is_nil(), |this| {
            let pick = pick.clone();
            this.child(
                Button::new(SharedString::from(format!("clear:{key}")))
                    .icon(IconName::Close)
                    .ghost()
                    .xsmall()
                    .tooltip("Empty this slot")
                    .on_click(cx.listener(move |this, _, _, cx| {
                        pick(this, None);
                        cx.notify();
                    })),
            )
        })
        .into_any_element();
    // Listed only while the list is open: a scene can hold many thousands.
    let choices = |workspace: &mut Workspace| -> Vec<Choice<orrin_ecs::Entity>> {
        let world = &workspace.runtime.world;
        let mut choices: Vec<Choice<orrin_ecs::Entity>> = world
            .entities()
            .map(|target| Choice {
                id: Some(target),
                name: label(world, target),
                picture: None,
            })
            .collect();
        choices.sort_by(|a, b| a.name.cmp(&b.name));
        choices
    };
    let list = open.then(|| {
        list(
            workspace,
            &key,
            current,
            Box::new(choices),
            pick,
            window,
            cx,
        )
    });
    (field, list)
}

fn label(world: &orrin_ecs::World, entity: orrin_ecs::Entity) -> String {
    world.get::<Name>(entity).map_or_else(
        || format!("Entity {}", entity.index()),
        |name| name.0.clone(),
    )
}
