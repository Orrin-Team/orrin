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
//! A component is added from every registered one the entity lacks, grouped
//! as `editor::catalog` files them, and removed from its section's header;
//! both are the session's requests. A text value is a field that keeps its
//! text on Enter or when it loses the keys.

use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::menu::{DropdownMenu as _, PopupMenuItem};
use gpui_kit::component::{Sizable, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, AppContext, Context, CursorStyle, FontWeight, Hsla, InteractiveElement,
    IntoElement, MouseButton, MouseDownEvent, MouseMoveEvent, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, div, px,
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

pub fn render(workspace: &mut Workspace, cx: &mut Context<Workspace>) -> AnyElement {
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

    let mut body = v_flex().child(
        h_flex()
            .px_3()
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
                    .truncate()
                    .text_color(theme::text())
                    .font_weight(FontWeight::MEDIUM)
                    .child(name),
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

    for (index, (component, title, value)) in sections.into_iter().enumerate() {
        let mut rows = Vec::new();
        fields(
            &mut rows,
            workspace,
            entity,
            &component,
            &value,
            &mut Vec::new(),
            0,
            cx,
        );
        let group = SharedString::from(format!("section-{index}"));
        let removed = component.clone();
        body = body.child(
            v_flex()
                .border_t_1()
                .border_color(theme::hairline())
                .pt_2()
                .pb_2()
                .child(
                    h_flex()
                        .group(group.clone())
                        .px_3()
                        .h(px(24.))
                        .items_center()
                        .child(
                            div()
                                .flex_1()
                                .text_color(theme::muted())
                                .font_weight(FontWeight::MEDIUM)
                                .child(title),
                        )
                        .child(
                            div()
                                .invisible()
                                .group_hover(group, |this| this.visible())
                                .child(
                                    Button::new(SharedString::from(format!("remove-{index}")))
                                        .icon(gpui_kit::assets::IconName::Minus)
                                        .ghost()
                                        .xsmall()
                                        .tooltip("Remove component")
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.session
                                                .state
                                                .request_remove_component(entity, removed.clone());
                                            cx.notify();
                                        })),
                                ),
                        ),
                )
                .children(rows),
        );
    }

    let weak = cx.entity().downgrade();
    body = body.child(
        div()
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
                    .dropdown_menu(move |mut menu, _, _| {
                        let mut heading = None;
                        for (group, id, name) in &missing {
                            if heading != Some(*group) {
                                heading = Some(*group);
                                menu = menu.label(group.label());
                            }
                            let (workspace, id) = (weak.clone(), id.clone());
                            menu = menu.item(PopupMenuItem::new(name.clone()).on_click(
                                move |_, _, cx| {
                                    let _ = workspace.update(cx, |this, cx| {
                                        this.session
                                            .state
                                            .request_add_component(entity, id.clone());
                                        cx.notify();
                                    });
                                },
                            ));
                        }
                        menu
                    }),
            ),
    );
    div()
        .id("inspector")
        .flex_1()
        .min_h_0()
        .overflow_y_scroll()
        .child(body)
        .into_any_element()
}

/// The rows of `value`, which sits at `path` inside `component`.
#[allow(clippy::too_many_arguments)]
fn fields(
    rows: &mut Vec<AnyElement>,
    workspace: &mut Workspace,
    entity: orrin_ecs::Entity,
    component: &ComponentId,
    value: &Value,
    path: &mut Vec<Step>,
    depth: usize,
    cx: &mut Context<Workspace>,
) {
    match value {
        Value::Struct(members)
        | Value::Enum {
            fields: members, ..
        } => {
            if let Value::Enum { variant, .. } = value {
                rows.push(row(label_of(path), depth, text(variant)));
            }
            for (name, member) in members {
                path.push(Step::Field(name.clone()));
                if is_group(member) {
                    rows.push(row(pretty(name), depth, div().into_any_element()));
                    fields(
                        rows,
                        workspace,
                        entity,
                        component,
                        member,
                        path,
                        depth + 1,
                        cx,
                    );
                } else {
                    fields(rows, workspace, entity, component, member, path, depth, cx);
                }
                path.pop();
            }
        }
        Value::List(items) => {
            rows.push(row(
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
                    cx,
                );
                path.pop();
            }
        }
        leaf => {
            let editor = match leaf {
                Value::String(text) => text_field(workspace, entity, component, text, path, cx),
                _ => leaf_editor(&workspace.runtime.world, entity, component, leaf, path, cx),
            };
            rows.push(row(label_of(path), depth, editor));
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
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let key = format!("{}:{:?}", component.as_str(), path);
    let field = match workspace.inspector.fields.get(&key) {
        Some(field) => field.clone(),
        None => {
            let Some(window) = workspace.window_handle() else {
                return self::text(text);
            };
            let initial = text.to_owned();
            let field = window
                .update(cx, |_, window, cx| {
                    cx.new(|cx| InputState::new(window, cx).default_value(initial))
                })
                .ok();
            let Some(field) = field else {
                return self::text(text);
            };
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
            field
        }
    };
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
pub fn render_settings(workspace: &mut Workspace, cx: &mut Context<Workspace>) -> AnyElement {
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
    let mut rows = Vec::new();
    fields(
        &mut rows,
        workspace,
        entity,
        &id,
        &value,
        &mut Vec::new(),
        0,
        cx,
    );
    div()
        .id("render-settings")
        .flex_1()
        .min_h_0()
        .overflow_y_scroll()
        .child(v_flex().pb_3().children(rows))
        .into_any_element()
}
