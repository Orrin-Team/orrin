//! The selection's components, drawn from what the registry knows about them
//! and nothing else: each component is read as a `Value` and drawn by shape,
//! so a component a game registers is inspectable the moment it exists.
//!
//! An edit is the component's whole value with one leaf changed, posted
//! through `EditorState::edit` like every other edit, so it is undoable and a
//! drag is one gesture: the workspace holds the gesture open while a button is
//! down. A drag starts from the value as it was when the button went down and
//! never from what the last frame wrote, so it cannot accumulate rounding.
//!
//! What a `Value` cannot say — a variant's alternatives, a list element's
//! default — is not offered: an enum shows its variant and a list its
//! elements, and neither changes shape here.
//!
//! Each component is a card, as Unity's Inspector draws them: it folds, its
//! header carries a switch where the component has a top-level `enabled`, and
//! its ⋮ menu resets it to the registry's default, copies its values, pastes
//! values copied from the same component, or removes it. A field search above
//! the cards narrows them to the rows whose label matches, or to whole cards
//! whose name does — Unreal's Details search. A component is added from every
//! registered one the entity lacks, grouped as `editor::catalog` files them and
//! searched as Unity's Add Component is: typed into at once, Enter taking the
//! first match.
//! All of it is the session's requests and edits. A text value is a field that keeps its
//! text on Enter or when it loses the keys.

use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::menu::{DropdownMenu as _, PopupMenuItem};
use gpui_kit::component::{Selectable, Sizable, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, AppContext, Context, CursorStyle, FontWeight, Hsla, InteractiveElement,
    IntoElement, MouseButton, MouseDownEvent, MouseMoveEvent, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};
use orrin_registry::{ComponentId, Value};

use crate::theme;
use crate::workspace::Workspace;

const LABEL: f32 = 92.;

/// One step into a component's value, down to the number being dragged.
#[derive(Clone, Debug, PartialEq)]
enum Step {
    Field(String),
    Index(usize),
    /// One component of a vector or colour.
    Axis(usize),
    /// One Euler angle of a rotation, in degrees, Y then X then Z.
    Euler(usize),
}

pub struct Drag {
    entity: orrin_ecs::Entity,
    component: ComponentId,
    path: Vec<Step>,
    /// The component's whole value as the button went down.
    base: Value,
    start: f64,
    start_x: f32,
    /// Units per point of travel.
    speed: f64,
}

#[derive(Default)]
pub struct Inspector {
    pub drag: Option<Drag>,
    /// The cards folded shut, kept across selections as Unity keeps them.
    folded: std::collections::HashSet<ComponentId>,
    /// A component's values as Copy values took them, for Paste values.
    copied: Option<(ComponentId, Value)>,
    search: Option<gpui_kit::Entity<InputState>>,
    /// Add component's search while its list is open.
    adding: Option<gpui_kit::Entity<InputState>>,
    /// What Add component offers the entity shown, for Enter to take.
    addable: Vec<(orrin_core::editor::catalog::Group, ComponentId, String)>,
    /// Whether the Render tab shows every field under its effects.
    render_advanced: bool,
    /// The text fields of the entity shown, by component and path, made the
    /// first time each is drawn and let go when the entity changes.
    fields: std::collections::HashMap<String, gpui_kit::Entity<InputState>>,
    fields_of: Option<orrin_ecs::Entity>,
}

impl Inspector {
    /// The pointer moved during a drag: the value the drag has reached,
    /// posted as an edit.
    pub fn drag_to(workspace: &mut Workspace, event: &MouseMoveEvent) -> bool {
        let Some(drag) = &workspace.inspector.drag else {
            return false;
        };
        let travel = f32::from(event.position.x) - drag.start_x;
        let fine = if event.modifiers.alt { 0.1 } else { 1.0 };
        let reached = drag.start + f64::from(travel) * drag.speed * fine;
        let mut value = drag.base.clone();
        if set_number(&mut value, &drag.path, reached) {
            let (entity, component) = (drag.entity, drag.component.clone());
            workspace.session.state.edit(entity, component, value);
            return true;
        }
        false
    }
}

pub fn render(
    workspace: &mut Workspace,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let world = &workspace.runtime.world;
    let Some(entity) = workspace
        .session
        .state
        .selection
        .primary()
        .filter(|&entity| world.is_alive(entity))
    else {
        return div()
            .px_3()
            .text_color(theme::faint())
            .child("Nothing selected")
            .into_any_element();
    };

    if workspace.inspector.fields_of != Some(entity) {
        workspace.inspector.fields.clear();
        workspace.inspector.fields_of = Some(entity);
    }
    let world = &workspace.runtime.world;
    let name: SharedString = world
        .get::<orrin_core::scene::Name>(entity)
        .map(|name| name.0.clone())
        .unwrap_or_else(|| format!("Entity {}", entity.index()))
        .into();
    let (icon, tint) = theme::kind(orrin_core::editor::kind::Kind::of(world, entity));

    let sections: Vec<(ComponentId, SharedString, Value)> = workspace
        .runtime
        .registry
        .components()
        .filter(|vtable| vtable.id != orrin_core::scene::registry::NAME)
        .filter_map(|vtable| {
            let value = vtable.read(world, entity)?;
            Some((vtable.id.clone(), vtable.name.to_string().into(), value))
        })
        .collect();

    let search = workspace
        .inspector
        .search
        .get_or_insert_with(|| {
            let field = cx.new(|cx| InputState::new(window, cx).placeholder("Find field"));
            cx.subscribe(&field, |_, _, event: &InputEvent, cx| {
                if matches!(event, InputEvent::Change) {
                    cx.notify();
                }
            })
            .detach();
            field
        })
        .clone();
    let query = search.read(cx).value().trim().to_lowercase();
    let mut body = v_flex().child(
        h_flex()
            .px_3()
            .pt_1()
            .pb_2()
            .gap_2()
            .items_center()
            .child(
                gpui_kit::component::Icon::new(icon)
                    .size(px(15.))
                    .text_color(tint),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .text_color(theme::text())
                    .font_weight(FontWeight::MEDIUM)
                    .child(name),
            )
            .child(
                div()
                    .w(px(130.))
                    .flex_none()
                    .child(Input::new(&search).xsmall().cleanable(true)),
            ),
    );
    let mut missing: Vec<(orrin_core::editor::catalog::Group, ComponentId, String)> = workspace
        .runtime
        .registry
        .components()
        .filter(|vtable| !vtable.has(&workspace.runtime.world, entity))
        .map(|vtable| {
            (
                orrin_core::editor::catalog::group(vtable),
                vtable.id.clone(),
                vtable.name.to_string(),
            )
        })
        .collect();
    missing.sort_by(|a, b| (a.0, &a.2).cmp(&(b.0, &b.2)));

    let weak = cx.entity().downgrade();
    for (index, (component, title, value)) in sections.into_iter().enumerate() {
        let folded = workspace.inspector.folded.contains(&component) && query.is_empty();
        let enabled = match &value {
            Value::Struct(members) => members.iter().find_map(|(name, member)| match member {
                Value::Bool(on) if name == "enabled" => Some(*on),
                _ => None,
            }),
            _ => None,
        };
        let mut rows = Vec::new();
        if !folded {
            fields(
                &mut rows,
                workspace,
                entity,
                &component,
                &value,
                &mut Vec::new(),
                0,
                window,
                cx,
            );
        }
        // The switch in the header is the `enabled` row.
        if enabled.is_some()
            && let Some(at) = rows
                .iter()
                .position(|(label, _)| label.as_ref() == "Enabled")
        {
            rows.remove(at);
        }
        let title_matches = title.to_lowercase().contains(&query);
        if !query.is_empty() && !title_matches {
            rows.retain(|(label, _)| label.to_lowercase().contains(&query));
            if rows.is_empty() {
                continue;
            }
        }
        body = body.child(
            v_flex()
                .border_t_1()
                .border_color(theme::hairline())
                .pb_1()
                .child(card_header(
                    index,
                    entity,
                    &component,
                    &title,
                    &value,
                    folded,
                    enabled,
                    weak.clone(),
                    workspace,
                    cx,
                ))
                .children(rows.into_iter().map(|(_, row)| row)),
        );
    }

    // Unity's Add Component: a searchable list by category, typed into at
    // once, Enter taking the first match.
    let adding = workspace.inspector.adding.clone();
    let foot = match adding {
        None => div()
            .border_t_1()
            .border_color(theme::hairline())
            .p_3()
            .child(
                Button::new("add-component")
                    .label("Add component")
                    .icon(gpui_kit::assets::IconName::Plus)
                    .ghost()
                    .small()
                    .w_full()
                    .on_click(cx.listener(|this, _, window, cx| {
                        let field = cx
                            .new(|cx| InputState::new(window, cx).placeholder("Search components"));
                        field.update(cx, |field, cx| field.focus(window, cx));
                        cx.subscribe_in(
                            &field,
                            window,
                            |this, field, event: &InputEvent, window, cx| match event {
                                InputEvent::Change => cx.notify(),
                                InputEvent::PressEnter { .. } => {
                                    let query = field.read(cx).value().trim().to_lowercase();
                                    let first = this
                                        .inspector
                                        .addable
                                        .iter()
                                        .find(|(_, _, name)| name.to_lowercase().contains(&query))
                                        .map(|(_, id, _)| id.clone());
                                    if let (Some(id), Some(entity)) =
                                        (first, this.session.state.selection.primary())
                                    {
                                        this.session.state.request_add_component(entity, id);
                                    }
                                    this.inspector.adding = None;
                                    this.focus_root(window, cx);
                                    cx.notify();
                                }
                                InputEvent::Blur | InputEvent::Focus => {}
                            },
                        )
                        .detach();
                        this.inspector.adding = Some(field);
                        cx.notify();
                    })),
            )
            .into_any_element(),
        Some(field) => {
            let query = field.read(cx).value().trim().to_lowercase();
            let mut list = v_flex().max_h(px(280.)).gap_px();
            let mut heading = None;
            let mut shown = 0;
            for (group, id, name) in &missing {
                if !query.is_empty() && !name.to_lowercase().contains(&query) {
                    continue;
                }
                if heading != Some(*group) {
                    heading = Some(*group);
                    list = list.child(
                        div()
                            .px_2()
                            .pt_1p5()
                            .text_size(px(11.))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(theme::faint())
                            .child(group.label()),
                    );
                }
                let id = id.clone();
                list = list.child(
                    div()
                        .id(SharedString::from(format!("add-{name}")))
                        .h(theme::ROW)
                        .px_2()
                        .flex()
                        .items_center()
                        .rounded(px(4.))
                        .when(shown == 0 && !query.is_empty(), |this| {
                            this.bg(theme::selection())
                        })
                        .hover(|this| this.bg(theme::raised()))
                        .child(SharedString::from(name.clone()))
                        .on_click(cx.listener(move |this, _, window, cx| {
                            this.session.state.request_add_component(entity, id.clone());
                            this.inspector.adding = None;
                            this.focus_root(window, cx);
                            cx.notify();
                        })),
                );
                shown += 1;
            }
            v_flex()
                .border_t_1()
                .border_color(theme::hairline())
                .p_2()
                .gap_1()
                .child(
                    h_flex()
                        .gap_1()
                        .child(div().flex_1().child(Input::new(&field).small()))
                        .child(
                            Button::new("add-cancel")
                                .icon(gpui_kit::assets::IconName::Close)
                                .ghost()
                                .xsmall()
                                .on_click(cx.listener(|this, _, window, cx| {
                                    this.inspector.adding = None;
                                    this.focus_root(window, cx);
                                    cx.notify();
                                })),
                        ),
                )
                .child(
                    div()
                        .id("add-list")
                        .overflow_y_scroll()
                        .max_h(px(280.))
                        .child(list),
                )
                .when(shown == 0, |this| {
                    this.child(
                        div()
                            .px_2()
                            .text_color(theme::faint())
                            .child("No component by that name"),
                    )
                })
                .into_any_element()
        }
    };
    workspace.inspector.addable = missing;
    body = body.child(foot);
    div()
        .id("inspector")
        .flex_1()
        .min_h_0()
        .overflow_y_scroll()
        .child(body)
        .into_any_element()
}

/// A card's header: fold, switch, name and its ⋮ menu.
#[allow(clippy::too_many_arguments)]
fn card_header(
    index: usize,
    entity: orrin_ecs::Entity,
    component: &ComponentId,
    title: &SharedString,
    value: &Value,
    folded: bool,
    enabled: Option<bool>,
    weak: gpui_kit::WeakEntity<Workspace>,
    workspace: &Workspace,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let fold = {
        let component = component.clone();
        cx.listener(
            move |this: &mut Workspace, _: &gpui_kit::ClickEvent, _, cx| {
                let folded = &mut this.inspector.folded;
                if !folded.remove(&component) {
                    folded.insert(component.clone());
                }
                cx.notify();
            },
        )
    };
    let switch = enabled.map(|on| {
        let (component, value) = (component.clone(), value.clone());
        let weak = weak.clone();
        gpui_kit::component::switch::Switch::new(("enabled", index))
            .checked(on)
            .xsmall()
            .on_click(move |checked, _, cx| {
                let mut value = value.clone();
                if let Value::Struct(members) = &mut value
                    && let Some((_, Value::Bool(on))) =
                        members.iter_mut().find(|(name, _)| name == "enabled")
                {
                    *on = *checked;
                }
                let component = component.clone();
                let _ = weak.update(cx, |this, cx| {
                    this.session.state.edit(entity, component, value);
                    cx.notify();
                });
            })
    });
    let can_paste = workspace
        .inspector
        .copied
        .as_ref()
        .is_some_and(|(copied, _)| copied == component);
    let menu = {
        let (component, value) = (component.clone(), value.clone());
        Button::new(SharedString::from(format!("card-menu-{index}")))
            .icon(gpui_kit::assets::IconName::EllipsisVertical)
            .ghost()
            .xsmall()
            .dropdown_menu(move |menu, _, _| {
                let act = |label: &'static str, f: Box<dyn Fn(&mut Workspace)>| {
                    let weak = weak.clone();
                    PopupMenuItem::new(label).on_click(move |_, _, cx| {
                        let _ = weak.update(cx, |this, cx| {
                            f(this);
                            cx.notify();
                        });
                    })
                };
                let (reset, copy, paste, remove) = (
                    component.clone(),
                    (component.clone(), value.clone()),
                    component.clone(),
                    component.clone(),
                );
                menu.item(act(
                    "Reset",
                    Box::new(move |this| {
                        if let Some(default) = this
                            .runtime
                            .registry
                            .get(&reset)
                            .map(|vtable| vtable.default())
                        {
                            this.session.state.edit(entity, reset.clone(), default);
                        }
                    }),
                ))
                .item(PopupMenuItem::separator())
                .item(act(
                    "Copy values",
                    Box::new(move |this| this.inspector.copied = Some(copy.clone())),
                ))
                .item(
                    act(
                        "Paste values",
                        Box::new(move |this| {
                            if let Some((_, value)) = this.inspector.copied.clone() {
                                this.session.state.edit(entity, paste.clone(), value);
                            }
                        }),
                    )
                    .disabled(!can_paste),
                )
                .item(PopupMenuItem::separator())
                .item(act(
                    "Remove component",
                    Box::new(move |this| {
                        this.session
                            .state
                            .request_remove_component(entity, remove.clone())
                    }),
                ))
            })
    };
    h_flex()
        .id(SharedString::from(format!("card-{index}")))
        .h(px(28.))
        .pl_2()
        .pr_1()
        .gap_1p5()
        .items_center()
        .child(
            div()
                .id(SharedString::from(format!("fold-{index}")))
                .flex()
                .items_center()
                .gap_1p5()
                .flex_1()
                .min_w_0()
                .cursor_pointer()
                .on_click(fold)
                .child(
                    gpui_kit::component::Icon::new(if folded {
                        gpui_kit::assets::IconName::ChevronRight
                    } else {
                        gpui_kit::assets::IconName::ChevronDown
                    })
                    .xsmall()
                    .text_color(theme::faint()),
                )
                .children(switch)
                .child(
                    div()
                        .truncate()
                        .text_color(theme::text())
                        .font_weight(FontWeight::MEDIUM)
                        .child(title.clone()),
                ),
        )
        .child(menu)
        .into_any_element()
}

/// The rows of `value`, which sits at `path` inside `component`.
#[allow(clippy::too_many_arguments)]
fn fields(
    rows: &mut Vec<(SharedString, AnyElement)>,
    workspace: &mut Workspace,
    entity: orrin_ecs::Entity,
    component: &ComponentId,
    value: &Value,
    path: &mut Vec<Step>,
    depth: usize,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) {
    match value {
        Value::Struct(members)
        | Value::Enum {
            fields: members, ..
        } => {
            if let Value::Enum { variant, .. } = value {
                rows.push(labelled(label_of(path), depth, text(variant)));
            }
            for (name, member) in members {
                path.push(Step::Field(name.clone()));
                if is_group(member) {
                    rows.push(labelled(pretty(name), depth, div().into_any_element()));
                    fields(
                        rows,
                        workspace,
                        entity,
                        component,
                        member,
                        path,
                        depth + 1,
                        window,
                        cx,
                    );
                } else {
                    fields(
                        rows, workspace, entity, component, member, path, depth, window, cx,
                    );
                }
                path.pop();
            }
        }
        Value::List(items) => {
            rows.push(labelled(
                label_of(path),
                depth,
                text(&format!("{} items", items.len())),
            ));
            for (index, item) in items.iter().enumerate() {
                path.push(Step::Index(index));
                fields(
                    rows,
                    workspace,
                    entity,
                    component,
                    item,
                    path,
                    depth + 1,
                    window,
                    cx,
                );
                path.pop();
            }
        }
        leaf => {
            let editor = match leaf {
                Value::String(text) => {
                    text_field(workspace, entity, component, text, path, window, cx)
                }
                _ => leaf_editor(&workspace.runtime.world, entity, component, leaf, path, cx),
            };
            rows.push(labelled(label_of(path), depth, editor));
        }
    }
}

fn is_group(value: &Value) -> bool {
    matches!(
        value,
        Value::Struct(_) | Value::Enum { .. } | Value::List(_)
    )
}

fn leaf_editor(
    world: &orrin_ecs::World,
    entity: orrin_ecs::Entity,
    component: &ComponentId,
    value: &Value,
    path: &[Step],
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let number =
        |step: Option<Step>, shown: f64, axis: Option<Hsla>, cx: &mut Context<Workspace>| {
            let mut path = path.to_vec();
            path.extend(step);
            drag_number(entity, component, path, shown, axis, cx)
        };
    match value {
        Value::F32(v) => number(None, f64::from(*v), None, cx),
        Value::I32(v) => number(None, f64::from(*v), None, cx),
        Value::U32(v) => number(None, f64::from(*v), None, cx),
        Value::Bool(on) => toggle(entity, component, path.to_vec(), *on, cx),
        Value::Vec2(v) => axes(
            v.to_array().iter().map(|&x| f64::from(x)),
            |i, x, axis, cx| number(Some(Step::Axis(i)), x, axis, cx),
            cx,
        ),
        Value::Vec3(v) => axes(
            v.to_array().iter().map(|&x| f64::from(x)),
            |i, x, axis, cx| number(Some(Step::Axis(i)), x, axis, cx),
            cx,
        ),
        Value::Quat(q) => {
            let (y, x, z) = q.to_euler(glam::EulerRot::YXZ);
            let degrees = [y, x, z].map(|angle| f64::from(angle.to_degrees()));
            // Shown X, Y, Z like every other vector; stored Y, X, Z.
            let order = [1usize, 0, 2];
            let elements: Vec<AnyElement> = order
                .iter()
                .enumerate()
                .map(|(shown, &stored)| {
                    number(
                        Some(Step::Euler(stored)),
                        degrees[stored],
                        Some(theme::axis(shown)),
                        cx,
                    )
                })
                .collect();
            h_flex().gap_1().children(elements).into_any_element()
        }
        Value::Color(rgba) => {
            let swatch = gpui_kit::Rgba {
                r: rgba[0].clamp(0., 1.),
                g: rgba[1].clamp(0., 1.),
                b: rgba[2].clamp(0., 1.),
                a: 1.,
            };
            let channels: Vec<AnyElement> = (0..3)
                .map(|i| number(Some(Step::Axis(i)), f64::from(rgba[i]), None, cx))
                .collect();
            h_flex()
                .gap_1()
                .child(
                    div()
                        .size(px(16.))
                        .flex_none()
                        .rounded(px(3.))
                        .border_1()
                        .border_color(theme::hairline())
                        .bg(swatch),
                )
                .children(channels)
                .into_any_element()
        }
        Value::String(s) => text(s),
        Value::Entity(id) => text(&format!("Entity {id:?}")),
        Value::Asset(id) => text(&asset_label(world, *id)),
        Value::Struct(_) | Value::Enum { .. } | Value::List(_) => div().into_any_element(),
    }
}

/// A text value as a field, kept on Enter or when it loses the keys.
fn text_field(
    workspace: &mut Workspace,
    entity: orrin_ecs::Entity,
    component: &ComponentId,
    text: &str,
    path: &[Step],
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let key = format!("{}:{:?}", component.as_str(), path);
    if let Some(field) = workspace.inspector.fields.get(&key) {
        return Input::new(field).xsmall().into_any_element();
    }
    let initial = text.to_owned();
    let field = cx.new(|cx| InputState::new(window, cx).default_value(initial));
    let (component, path) = (component.clone(), path.to_vec());
    cx.subscribe(
        &field,
        move |this: &mut Workspace, field, event: &InputEvent, cx| {
            if !matches!(event, InputEvent::PressEnter { .. } | InputEvent::Blur) {
                return;
            }
            let typed = field.read(cx).value().to_string();
            let Some(mut value) = this
                .runtime
                .registry
                .get(&component)
                .and_then(|vtable| vtable.read(&this.runtime.world, entity))
            else {
                return;
            };
            if let Some(Value::String(stored)) = leaf_mut(&mut value, &path)
                && *stored != typed
            {
                *stored = typed;
                this.session.state.edit(entity, component.clone(), value);
                cx.notify();
            }
        },
    )
    .detach();
    workspace.inspector.fields.insert(key, field.clone());
    Input::new(&field).xsmall().into_any_element()
}

fn axes(
    values: impl Iterator<Item = f64>,
    mut number: impl FnMut(usize, f64, Option<Hsla>, &mut Context<Workspace>) -> AnyElement,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let elements: Vec<AnyElement> = values
        .enumerate()
        .map(|(i, x)| number(i, x, Some(theme::axis(i)), cx))
        .collect();
    h_flex().gap_1().children(elements).into_any_element()
}

/// A label and its editor; a component whose whole value is one field has no
/// label to give it, and its editor takes the row.
fn labelled(label: SharedString, depth: usize, editor: AnyElement) -> (SharedString, AnyElement) {
    (label.clone(), row(label, depth, editor))
}

fn row(label: SharedString, depth: usize, editor: AnyElement) -> AnyElement {
    h_flex()
        .h(theme::ROW)
        .pl(px(12. + depth as f32 * 10.))
        .pr_3()
        .gap_2()
        .items_center()
        .when(!label.is_empty(), |this| {
            this.child(
                div()
                    .w(px(LABEL - depth as f32 * 10.))
                    .flex_none()
                    .truncate()
                    .text_color(theme::muted())
                    .child(label),
            )
        })
        .child(div().flex_1().min_w_0().child(editor))
        .into_any_element()
}

/// What an asset is called: its path in the project, else the built-in
/// name the scene gave it, else its id.
fn asset_label(world: &orrin_ecs::World, id: orrin_registry::AssetId) -> String {
    if let Some(db) = world.get_resource::<orrin_core::asset_db::AssetDatabase>()
        && let Some(entry) = db.get(id)
    {
        return entry.path.clone();
    }
    if let Some(assets) = world.get_resource::<orrin_core::scene::Assets>() {
        if let Some(name) = assets
            .mesh_by_id(id)
            .and_then(|mesh| assets.mesh_name(mesh))
        {
            return name.to_owned();
        }
        if let Some(name) = assets
            .material_by_id(id)
            .and_then(|material| assets.material_name(material))
        {
            return name.to_owned();
        }
    }
    format!("{id:?}")
}

fn text(value: &str) -> AnyElement {
    div()
        .truncate()
        .text_color(theme::text())
        .child(SharedString::from(value.to_owned()))
        .into_any_element()
}

/// A number dragged sideways to change, with an axis's colour on its edge
/// when it is one of a vector's.
fn drag_number(
    entity: orrin_ecs::Entity,
    component: &ComponentId,
    path: Vec<Step>,
    shown: f64,
    axis: Option<Hsla>,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let id = SharedString::from(format!("{}:{:?}", component.as_str(), path));
    let component = component.clone();
    div()
        .id(gpui_kit::ElementId::Name(id))
        .flex_1()
        .min_w_0()
        .h(px(20.))
        .px_1p5()
        .flex()
        .items_center()
        .rounded(px(3.))
        .bg(theme::raised())
        .when_some(axis, |this, axis| this.border_l_2().border_color(axis))
        .hover(|this| this.bg(theme::pressed()))
        .cursor(CursorStyle::ResizeLeftRight)
        .font_family(theme::MONO)
        .text_size(px(11.))
        .text_color(theme::text())
        .child(SharedString::from(compact(shown)))
        .on_mouse_down(
            MouseButton::Left,
            cx.listener(move |this, event: &MouseDownEvent, _, cx| {
                let Some(base) = this
                    .runtime
                    .registry
                    .get(&component)
                    .and_then(|vtable| vtable.read(&this.runtime.world, entity))
                else {
                    return;
                };
                let speed = (shown.abs() * 0.005).max(0.01);
                this.inspector.drag = Some(Drag {
                    entity,
                    component: component.clone(),
                    path: path.clone(),
                    base,
                    start: shown,
                    start_x: f32::from(event.position.x),
                    speed,
                });
                cx.stop_propagation();
            }),
        )
        .into_any_element()
}

fn toggle(
    entity: orrin_ecs::Entity,
    component: &ComponentId,
    path: Vec<Step>,
    on: bool,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let id = SharedString::from(format!("{}:{:?}", component.as_str(), path));
    let component = component.clone();
    div()
        .id(gpui_kit::ElementId::Name(id))
        .size(px(16.))
        .rounded(px(4.))
        .border_1()
        .border_color(if on {
            theme::accent()
        } else {
            theme::hairline()
        })
        .when(on, |this| this.bg(theme::accent()))
        .when(!on, |this| this.bg(theme::raised()))
        .on_click(cx.listener(move |this, _, _, cx| {
            let Some(mut value) = this
                .runtime
                .registry
                .get(&component)
                .and_then(|vtable| vtable.read(&this.runtime.world, entity))
            else {
                return;
            };
            if let Some(Value::Bool(flag)) = leaf_mut(&mut value, &path) {
                *flag = !*flag;
                this.session.state.edit(entity, component.clone(), value);
                cx.notify();
            }
        }))
        .into_any_element()
}

fn leaf_mut<'a>(value: &'a mut Value, path: &[Step]) -> Option<&'a mut Value> {
    let mut at = value;
    for step in path {
        at = match (step, at) {
            (Step::Field(name), Value::Struct(members))
            | (
                Step::Field(name),
                Value::Enum {
                    fields: members, ..
                },
            ) => members
                .iter_mut()
                .find(|(member, _)| member == name)
                .map(|(_, v)| v)?,
            (Step::Index(index), Value::List(items)) => items.get_mut(*index)?,
            (Step::Axis(_) | Step::Euler(_), leaf) => return Some(leaf),
            _ => return None,
        };
    }
    Some(at)
}

/// Write `number` into the leaf at `path`, in the leaf's own type.
fn set_number(value: &mut Value, path: &[Step], number: f64) -> bool {
    let last = path.last().cloned();
    let Some(leaf) = leaf_mut(value, path) else {
        return false;
    };
    match (leaf, last) {
        (Value::F32(v), _) => *v = number as f32,
        (Value::I32(v), _) => *v = number.round() as i32,
        (Value::U32(v), _) => *v = number.round().max(0.) as u32,
        (Value::Vec2(v), Some(Step::Axis(i))) => v[i] = number as f32,
        (Value::Vec3(v), Some(Step::Axis(i))) => v[i] = number as f32,
        (Value::Color(c), Some(Step::Axis(i))) => c[i] = number as f32,
        (Value::Quat(q), Some(Step::Euler(i))) => {
            let (y, x, z) = q.to_euler(glam::EulerRot::YXZ);
            let mut angles = [y, x, z];
            angles[i] = (number as f32).to_radians();
            *q = glam::Quat::from_euler(glam::EulerRot::YXZ, angles[0], angles[1], angles[2]);
        }
        _ => return false,
    }
    true
}

fn label_of(path: &[Step]) -> SharedString {
    match path.last() {
        Some(Step::Field(name)) => pretty(name),
        Some(Step::Index(index)) => format!("{index}").into(),
        _ => SharedString::default(),
    }
}

/// `max_distance` as "Max distance".
fn pretty(name: &str) -> SharedString {
    let spaced = name.replace('_', " ");
    let mut chars = spaced.chars();
    match chars.next() {
        Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str()).into(),
        None => SharedString::default(),
    }
}

/// A number short enough for a field a third of a panel wide.
fn compact(value: f64) -> String {
    let text = format!("{value:.3}");
    let text = text.trim_end_matches('0').trim_end_matches('.');
    if text == "-0" {
        "0".to_owned()
    } else {
        text.to_owned()
    }
}

/// The scene's render settings: the one entity carrying `RenderSettings`,
/// drawn and edited as the inspector draws any component, or the offer to give
/// the scene some.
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
