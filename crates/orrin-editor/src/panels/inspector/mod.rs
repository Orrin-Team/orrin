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
//! What a `Value` cannot say — a list element's default, a variant's fields —
//! is not offered: a list shows its elements and does not change length here,
//! and an enum with a variant that carries fields shows the one it holds. An
//! enum's alternatives are its type's, which the registry answers
//! (`Reflect::variants`), so an enum whose variants carry nothing is picked
//! from a list of them.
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
//! text on Enter or when it loses the keys, and an entity reference is a slot
//! over the world (`scripts::entity_slot`).
//!
//! A component whose numbers mean something is drawn by hand instead, one
//! module each — `light`, `physics`, `audio`, `folder`, and `material` for
//! what an entity draws — still on the same card and the same row grid. An
//! instance of a prefab shows that prefab above the cards (`prefab`), and each
//! C# Behaviour has a card of its own after them (`scripts`).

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

/// The label column every row shares, so values keep one left edge however
/// deep a field is nested: depth indents the label inside the column, never
/// the value.
pub(super) const LABEL: f32 = 112.;
/// Every row's height, a control's plus its breathing room.
pub(super) const ROW: f32 = 26.;

/// One step into a component's value, down to the number being dragged.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Step {
    Field(String),
    Index(usize),
    /// One component of a vector or colour.
    Axis(usize),
    /// One Euler angle of a rotation, in degrees, Y then X then Z.
    Euler(usize),
}

pub struct Drag {
    target: Target,
    start: f64,
    start_x: f32,
    /// Units per point of travel.
    speed: f64,
}

/// Make an edit of the primary selection reach every other selected entity
/// that holds the component, as Unity's multi-object editing does: as the
/// change it made, so a field nobody touched keeps each entity's own value
/// (`editor::spread`). The name is the one thing never spread, and is posted
/// elsewhere.
fn all(
    state: &mut orrin_core::editor::state::EditorState,
    edit: impl FnOnce(&mut orrin_core::editor::state::EditorState),
) {
    let from = state.posted();
    edit(state);
    state.spread(from);
}

/// What a free drag does with the value it has reached.
type Apply = std::rc::Rc<dyn Fn(&mut Workspace, f64)>;

/// What a drag writes.
enum Target {
    /// A number inside a component, edited as the component's whole value.
    Field {
        entity: orrin_ecs::Entity,
        component: ComponentId,
        path: Vec<Step>,
        /// The component's whole value as the button went down.
        base: Value,
    },
    /// Anything else — a material's finish — through `apply`, within `range`.
    Free { range: (f64, f64), apply: Apply },
}

#[derive(Default)]
pub struct Inspector {
    pub drag: Option<Drag>,
    /// The cards folded shut, kept across selections as Unity keeps them.
    folded: std::collections::HashSet<ComponentId>,
    /// A component's values as Copy values took them, for Paste values.
    copied: Option<(ComponentId, Value)>,
    search: Option<gpui_kit::Entity<InputState>>,
    /// The name field of the entity shown.
    name: Option<(orrin_ecs::Entity, gpui_kit::Entity<InputState>)>,
    /// The asset slot whose list is open.
    picking: Option<material::Picking>,
    /// What a press outside put away, so its trigger does not reopen it.
    closed: crate::panels::popout::Closed,
    /// The colour picker that is open.
    colour: Option<picker::Picking>,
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
        match &drag.target {
            Target::Field {
                entity,
                component,
                path,
                base,
            } => {
                let mut value = base.clone();
                let uniform = workspace.session.state.scale_linked
                    && *component == orrin_core::scene::registry::TRANSFORM
                    && path.first() == Some(&Step::Field("scale".to_owned()))
                    && drag.start.abs() > f64::EPSILON;
                if uniform {
                    // The moved axis's ratio, carried to all three.
                    let ratio = reached / drag.start;
                    for axis in 0..3 {
                        let lane = vec![Step::Field("scale".to_owned()), Step::Axis(axis)];
                        if let Some(Value::Vec3(scale)) =
                            leaf_mut(&mut base.clone(), &lane[..1]).cloned()
                        {
                            let start = f64::from(scale.to_array()[axis]);
                            set_number(&mut value, &lane, start * ratio);
                        }
                    }
                    let (entity, component) = (*entity, component.clone());
                    all(&mut workspace.session.state, |state| {
                        state.edit(entity, component, value)
                    });
                    return true;
                }
                if set_number(&mut value, path, reached) {
                    let (entity, component) = (*entity, component.clone());
                    all(&mut workspace.session.state, |state| {
                        state.edit(entity, component, value)
                    });
                    return true;
                }
                false
            }
            Target::Free { range, apply } => {
                let apply = apply.clone();
                apply(workspace, reached.clamp(range.0, range.1));
                true
            }
        }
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
        // A Behaviour's fields are drawn on its own card.
        .filter(|vtable| vtable.script.is_none())
        .filter_map(|vtable| {
            let value = vtable.read(world, entity)?;
            Some((vtable.id.clone(), vtable.name.to_string().into(), value))
        })
        .collect();

    let search = workspace
        .inspector
        .search
        .get_or_insert_with(|| {
            let field = cx.new(|cx| InputState::new(window, cx).placeholder("Search fields"));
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
    // Unity's header: the kind's tile, the name as a field, what it is, and
    // what can be done to the entity as a whole.
    let name_field = name_field(workspace, entity, &name, window, cx);
    let kind = orrin_core::editor::kind::Kind::of(&workspace.runtime.world, entity);
    let selected = workspace.session.state.selection.len();
    let what = match selected {
        0 | 1 => kind.label().to_owned(),
        n => format!("{} · {n} selected, edits reach all of them", kind.label()),
    };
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

    let add_row = add_row(workspace, entity, &search, &missing, window, cx);
    let weak = cx.entity().downgrade();
    let mut body = v_flex()
        .child(
            h_flex()
                .px_3()
                .pt_2()
                .gap_2()
                .items_center()
                .child(
                    div()
                        .size(px(40.))
                        .flex_none()
                        .rounded(px(6.))
                        .flex()
                        .items_center()
                        .justify_center()
                        .bg(tint.opacity(0.16))
                        .child(
                            gpui_kit::component::Icon::new(icon)
                                .size(px(18.))
                                .text_color(tint),
                        ),
                )
                .child(
                    v_flex()
                        .flex_1()
                        .min_w_0()
                        .h(px(40.))
                        .justify_center()
                        .gap_0p5()
                        .child(Input::new(&name_field).small())
                        .child(
                            div()
                                .pl_1()
                                .text_size(px(11.))
                                .text_color(theme::faint())
                                .truncate()
                                .child(SharedString::from(what)),
                        ),
                )
                .child(
                    Button::new("entity-menu")
                        .icon(gpui_kit::assets::IconName::EllipsisVertical)
                        .ghost()
                        .xsmall()
                        .dropdown_menu_with_anchor(
                            gpui_kit::Anchor::TopRight,
                            move |menu, _, _| entity_menu(menu, weak.clone()),
                        ),
                ),
        )
        .child(add_row);
    let overrides = prefab::overrides(workspace, entity);
    let marked = overrides
        .as_ref()
        .map(|overrides| prefab::marked(overrides, entity))
        .unwrap_or_default();
    if let Some(overrides) = &overrides {
        body = body.children(prefab::card(workspace, entity, overrides, &query, cx));
    }

    let weak = cx.entity().downgrade();
    let mut drawn = material::cards(workspace, entity, &query, window, cx).into_iter();
    let mut placed = false;
    for (index, (component, title, value)) in sections.into_iter().enumerate() {
        if material::drawn_here(&component) {
            continue;
        }
        // Unity's order: what draws comes straight after where it stands.
        if index > 0 && !placed {
            placed = true;
            body = body.children(drawn.by_ref());
        }
        let folded = workspace.inspector.folded.contains(&component) && query.is_empty();
        let enabled = match &value {
            Value::Struct(members) => members.iter().find_map(|(name, member)| match member {
                Value::Bool(on) if name == "enabled" => Some(*on),
                _ => None,
            }),
            _ => None,
        };
        let mut rows = Vec::new();
        if folded {
        } else if let Some(drawn) = drawn_rows(workspace, entity, &component, window, cx) {
            // Labelled with the card's title, so a search names the card.
            rows.extend(drawn.into_iter().map(|row| (title.clone(), row)));
        } else {
            fields(
                &mut rows,
                &title,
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
                    marked.contains(&component),
                    weak.clone(),
                    workspace,
                    cx,
                ))
                .children(rows.into_iter().map(|(_, row)| row)),
        );
    }

    workspace.inspector.addable = missing;
    // An entity whose only components are what draws still shows them.
    body = body.children(drawn);
    let behaviours = scripts::cards(workspace, entity, &query, &marked, window, cx);
    body = body.children(behaviours);
    div()
        .id("inspector")
        .flex_1()
        .min_h_0()
        .overflow_y_scroll()
        .child(body)
        .into_any_element()
}

/// The rows of a component one of the hand-drawn sections draws in place of
/// its fields, or nothing when none does.
fn drawn_rows(
    workspace: &mut Workspace,
    entity: orrin_ecs::Entity,
    component: &ComponentId,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> Option<Vec<AnyElement>> {
    if light::drawn_here(component) {
        light::rows(workspace, entity, cx)
    } else if animator::drawn_here(component) {
        animator::rows(workspace, entity, window, cx)
    } else if physics::drawn_here(component) {
        physics::rows(workspace, entity, component, cx)
    } else if audio::drawn_here(component) {
        audio::rows(workspace, entity, window, cx)
    } else if folder::drawn_here(component) {
        folder::rows(workspace, entity, cx)
    } else {
        None
    }
}

/// The search over the cards and Unity's Add Component, side by side under
/// the header. Add Component opens a list of every registered component the
/// entity lacks, by category with each one's icon, floating over the cards and
/// typed into at once; Enter takes the first match.
fn add_row(
    workspace: &mut Workspace,
    entity: orrin_ecs::Entity,
    search: &gpui_kit::Entity<InputState>,
    missing: &[(orrin_core::editor::catalog::Group, ComponentId, String)],
    _: &mut Window,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let adding = workspace.inspector.adding.clone();
    let open = adding.is_some();
    let button = Button::new("add-component")
        .label("Add component")
        .icon(gpui_kit::assets::IconName::Plus)
        .outline()
        .small()
        .w_full()
        .selected(open)
        .on_click(cx.listener(|this, _, window, cx| {
            if this.inspector.adding.take().is_some() || this.inspector.closed.just("add") {
                cx.notify();
                return;
            }
            let field = cx.new(|cx| InputState::new(window, cx).placeholder("Search components"));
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
                            all(&mut this.session.state, |state| {
                                state.request_add_component(entity, id)
                            });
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
        }));
    let list = adding.map(|field| {
        let query = field.read(cx).value().trim().to_lowercase();
        let mut list = v_flex().gap_px();
        let mut heading = None;
        let mut shown = 0;
        for (group, id, name) in missing {
            if !query.is_empty() && !name.to_lowercase().contains(&query) {
                continue;
            }
            if heading != Some(*group) {
                heading = Some(*group);
                list = list.child(
                    div()
                        .px_2()
                        .pt_1p5()
                        .pb_0p5()
                        .text_size(px(11.))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(theme::faint())
                        .child(group.label()),
                );
            }
            let icon = theme::component_icon(id, *group);
            let tint = theme::component_tint(id, *group);
            let id = id.clone();
            list = list.child(
                h_flex()
                    .id(SharedString::from(format!("add-{name}")))
                    .h(px(26.))
                    .px_2()
                    .gap_2()
                    .items_center()
                    .rounded(px(4.))
                    .when(shown == 0 && !query.is_empty(), |this| {
                        this.bg(theme::selection())
                    })
                    .hover(|this| this.bg(theme::raised()))
                    .child(
                        gpui_kit::component::Icon::new(icon)
                            .small()
                            .text_color(tint),
                    )
                    .child(SharedString::from(name.clone()))
                    .on_click(cx.listener(move |this, _, window, cx| {
                        all(&mut this.session.state, |state| {
                            state.request_add_component(entity, id.clone())
                        });
                        this.inspector.adding = None;
                        this.focus_root(window, cx);
                        cx.notify();
                    })),
            );
            shown += 1;
        }
        let content = v_flex()
            .gap_1()
            .child(Input::new(&field).small())
            .child(
                div()
                    .id("add-list")
                    .max_h(px(320.))
                    .overflow_y_scroll()
                    .child(list),
            )
            .when(shown == 0, |this| {
                this.child(
                    div()
                        .px_2()
                        .py_1()
                        .text_color(theme::faint())
                        .child("No component by that name"),
                )
            })
            .into_any_element();
        crate::panels::popout::popout(
            px(280.),
            content,
            |this, window, cx| {
                if this.inspector.adding.take().is_some() {
                    this.inspector.closed.record("add");
                    this.focus_root(window, cx);
                }
            },
            cx,
        )
    });
    h_flex()
        .px_3()
        .pt_2()
        .pb_2()
        .gap_2()
        .child(
            div()
                .flex_1()
                .min_w_0()
                .child(Input::new(search).small().cleanable(true)),
        )
        .child(v_flex().flex_1().min_w_0().child(button).children(list))
        .into_any_element()
}

/// Unity's chain beside Scale: while it is closed, dragging one axis scales
/// all three by the same ratio.
fn scale_link(linked: bool, cx: &mut Context<Workspace>) -> AnyElement {
    Button::new("scale-link")
        .icon(if linked {
            gpui_kit::assets::IconName::Link
        } else {
            gpui_kit::assets::IconName::Unlink
        })
        .ghost()
        .xsmall()
        .selected(linked)
        .tooltip(if linked {
            "Axes scale together"
        } else {
            "Axes scale apart"
        })
        .on_click(cx.listener(|this, _, _, cx| {
            this.session.state.scale_linked = !this.session.state.scale_linked;
            cx.notify();
        }))
        .into_any_element()
}

/// The entity's name as a field, made when the entity is first shown and kept
/// on Enter or when it loses the keys, as one undoable edit. A name is the
/// entity's own, so it never reaches the rest of the selection.
fn name_field(
    workspace: &mut Workspace,
    entity: orrin_ecs::Entity,
    name: &SharedString,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> gpui_kit::Entity<InputState> {
    if let Some((of, field)) = &workspace.inspector.name
        && *of == entity
    {
        return field.clone();
    }
    let initial = name.to_string();
    let field = cx.new(|cx| InputState::new(window, cx).default_value(initial));
    cx.subscribe(
        &field,
        move |this: &mut Workspace, field, event: &InputEvent, cx| {
            if !matches!(event, InputEvent::PressEnter { .. } | InputEvent::Blur) {
                return;
            }
            let typed = field.read(cx).value().trim().to_owned();
            let current = this
                .runtime
                .world
                .get::<orrin_core::scene::Name>(entity)
                .map(|name| name.0.clone());
            if !typed.is_empty() && current.as_deref() != Some(typed.as_str()) {
                this.session.state.edit(
                    entity,
                    orrin_core::scene::registry::NAME,
                    orrin_registry::Reflect::to_value(&orrin_core::scene::Name::new(typed)),
                );
                cx.notify();
            }
        },
    )
    .detach();
    workspace.inspector.name = Some((entity, field.clone()));
    field
}

/// What can be done to the entity as a whole, as a hierarchy row's menu has.
fn entity_menu(
    menu: gpui_kit::component::menu::PopupMenu,
    workspace: gpui_kit::WeakEntity<Workspace>,
) -> gpui_kit::component::menu::PopupMenu {
    let run = |label: &'static str, act: fn(&mut orrin_core::editor::state::EditorState)| {
        let workspace = workspace.clone();
        PopupMenuItem::new(label).on_click(move |_, _, cx| {
            let _ = workspace.update(cx, |this, cx| {
                act(&mut this.session.state);
                cx.notify();
            });
        })
    };
    menu.item(run("Duplicate", |state| state.request_duplicate()))
        .item(run("Copy", |state| state.request_copy()))
        .item(run("Paste", |state| state.request_paste()))
        .item(run("Frame in the scene view", |state| {
            state.request_frame()
        }))
        .item(PopupMenuItem::separator())
        .item(run("Delete", |state| state.request_despawn_selection()))
}

/// A card's header: fold, switch, name — in the prefab colour when the entity
/// overrides its prefab's component — and its ⋮ menu.
#[allow(clippy::too_many_arguments)]
fn card_header(
    index: usize,
    entity: orrin_ecs::Entity,
    component: &ComponentId,
    title: &SharedString,
    value: &Value,
    folded: bool,
    enabled: Option<bool>,
    overridden: bool,
    weak: gpui_kit::WeakEntity<Workspace>,
    workspace: &Workspace,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let group = workspace
        .runtime
        .registry
        .get(component)
        .map_or(orrin_core::editor::catalog::Group::General, |vtable| {
            orrin_core::editor::catalog::group(vtable)
        });
    let icon = theme::component_icon(component, group);
    let tint = theme::component_tint(component, group);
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
                    all(&mut this.session.state, |state| {
                        state.edit(entity, component, value)
                    });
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
                            all(&mut this.session.state, |state| {
                                state.edit(entity, reset.clone(), default)
                            });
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
                                all(&mut this.session.state, |state| {
                                    state.edit(entity, paste.clone(), value)
                                });
                            }
                        }),
                    )
                    .disabled(!can_paste),
                )
                .item(PopupMenuItem::separator())
                .item(act(
                    "Remove component",
                    Box::new(move |this| {
                        all(&mut this.session.state, |state| {
                            state.request_remove_component(entity, remove.clone())
                        })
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
                    gpui_kit::component::Icon::new(icon)
                        .xsmall()
                        .text_color(tint),
                )
                .child(
                    div()
                        .truncate()
                        .text_color(if overridden {
                            theme::prefab()
                        } else {
                            theme::text()
                        })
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
    title: &SharedString,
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
                let editor = variant_picker(workspace, entity, component, variant, path, cx)
                    .unwrap_or_else(|| text(variant));
                rows.push(labelled(named(path, title), depth, editor));
            }
            for (name, value) in members {
                member(
                    rows, title, workspace, entity, component, name, value, path, depth, window, cx,
                );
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
                    title,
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
        Value::Entity(id) => {
            let (slot, list) =
                scripts::entity_slot(workspace, entity, component, *id, path, window, cx);
            let label = named(path, title);
            rows.push(labelled(label.clone(), depth, slot));
            rows.extend(list.map(|list| (label, list)));
        }
        leaf => {
            let editor = match leaf {
                Value::String(text) => {
                    text_field(workspace, entity, component, text, path, window, cx)
                }
                _ => leaf_editor(
                    &workspace.runtime.world,
                    workspace.inspector.colour.as_ref(),
                    entity,
                    component,
                    leaf,
                    path,
                    cx,
                ),
            };
            let scale = *component == orrin_core::scene::registry::TRANSFORM
                && *path == [Step::Field("scale".to_owned())];
            if scale {
                let label = named(path, title);
                let link = scale_link(workspace.session.state.scale_linked, cx);
                rows.push((label.clone(), row_with(label, Some(link), depth, editor)));
            } else {
                rows.push(labelled(named(path, title), depth, editor));
            }
        }
    }
}

/// The rows of the field `name` of the struct at `path`: a heading over its
/// own rows when it is composite, else its row.
#[allow(clippy::too_many_arguments)]
pub(super) fn member(
    rows: &mut Vec<(SharedString, AnyElement)>,
    title: &SharedString,
    workspace: &mut Workspace,
    entity: orrin_ecs::Entity,
    component: &ComponentId,
    name: &str,
    value: &Value,
    path: &mut Vec<Step>,
    depth: usize,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) {
    path.push(Step::Field(name.to_owned()));
    if is_group(value) {
        rows.push(labelled(pretty(name), depth, div().into_any_element()));
        fields(
            rows,
            title,
            workspace,
            entity,
            component,
            value,
            path,
            depth + 1,
            window,
            cx,
        );
    } else {
        fields(
            rows, title, workspace, entity, component, value, path, depth, window, cx,
        );
    }
    path.pop();
}

/// An enum holding a variant without fields is its one row, the picker.
fn is_group(value: &Value) -> bool {
    match value {
        Value::Struct(_) | Value::List(_) => true,
        Value::Enum { fields, .. } => !fields.is_empty(),
        _ => false,
    }
}

/// The variants of the enum at `path` as a list to pick from, the choice
/// posted as the component's whole value. Only an enum whose every variant
/// has no fields gets one: a variant with fields needs a value for each, which
/// the type does not supply.
fn variant_picker(
    workspace: &Workspace,
    entity: orrin_ecs::Entity,
    component: &ComponentId,
    current: &str,
    path: &[Step],
    cx: &mut Context<Workspace>,
) -> Option<AnyElement> {
    let segments = path
        .iter()
        .map(|step| match step {
            Step::Field(name) => Some(orrin_registry::PathSegment::Field(name.clone())),
            Step::Index(index) => Some(orrin_registry::PathSegment::Index(*index)),
            Step::Axis(_) | Step::Euler(_) => None,
        })
        .collect::<Option<Vec<_>>>()?;
    let vtable = workspace.runtime.registry.get(component)?;
    let root = vtable.read(&workspace.runtime.world, entity)?;
    let variants = vtable.variants(&root, &segments)?;
    if !variants.iter().all(|variant| variant.unit) {
        return None;
    }
    let current = variants
        .iter()
        .find(|variant| variant.name == current)?
        .name;
    let options: Vec<(&'static str, SharedString)> = variants
        .iter()
        .map(|variant| (variant.name, spaced(variant.name)))
        .collect();
    let (component, path) = (component.clone(), path.to_vec());
    let key = format!("{}:{:?}", component.as_str(), path);
    Some(widgets::select(
        &key,
        current,
        &options,
        move |workspace, chosen| {
            let Some(mut value) = workspace
                .runtime
                .registry
                .get(&component)
                .and_then(|vtable| vtable.read(&workspace.runtime.world, entity))
            else {
                return;
            };
            if let Some(Value::Enum { variant, .. }) = leaf_mut(&mut value, &path)
                && variant != chosen
            {
                *variant = chosen.to_owned();
                all(&mut workspace.session.state, |state| {
                    state.edit(entity, component.clone(), value)
                });
            }
        },
        cx,
    ))
}

/// `UltraPerformance` as "Ultra performance".
fn spaced(name: &str) -> SharedString {
    let mut out = String::with_capacity(name.len() + 4);
    for (index, c) in name.chars().enumerate() {
        if index > 0 && c.is_uppercase() {
            out.push(' ');
            out.extend(c.to_lowercase());
        } else {
            out.push(c);
        }
    }
    out.into()
}

fn leaf_editor(
    world: &orrin_ecs::World,
    open: Option<&picker::Picking>,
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
            let channels: Vec<AnyElement> = (0..3)
                .map(|i| number(Some(Step::Axis(i)), f64::from(rgba[i]), None, cx))
                .collect();
            let (component, path) = (component.clone(), path.to_vec());
            let key = format!("{}:{:?}", component.as_str(), path);
            let swatch = picker::swatch(
                open,
                &key,
                [rgba[0], rgba[1], rgba[2]],
                picker::Space::Linear,
                move |workspace, picked| {
                    let Some(mut value) = workspace
                        .runtime
                        .registry
                        .get(&component)
                        .and_then(|vtable| vtable.read(&workspace.runtime.world, entity))
                    else {
                        return;
                    };
                    for (axis, channel) in picked.into_iter().enumerate() {
                        let mut lane = path.clone();
                        lane.push(Step::Axis(axis));
                        set_number(&mut value, &lane, f64::from(channel));
                    }
                    let component = component.clone();
                    all(&mut workspace.session.state, |state| {
                        state.edit(entity, component, value)
                    });
                },
                cx,
            );
            h_flex()
                .gap_1()
                .child(swatch)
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
                all(&mut this.session.state, |state| {
                    state.edit(entity, component.clone(), value)
                });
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

pub(crate) fn row(label: SharedString, depth: usize, editor: AnyElement) -> AnyElement {
    row_with(label, None, depth, editor)
}

/// A row whose label explains itself on hover.
pub(crate) fn hinted(
    label: impl Into<SharedString>,
    hint: impl Into<SharedString>,
    editor: AnyElement,
) -> AnyElement {
    let (label, hint) = (label.into(), hint.into());
    div()
        .id(SharedString::from(format!("hint:{label}:{hint}")))
        .tooltip(move |window, cx| {
            gpui_kit::component::tooltip::Tooltip::new(hint.clone()).build(window, cx)
        })
        .child(row(label, 0, editor))
        .into_any_element()
}

/// A row with a control at the end of its label, inside the label column, so
/// the value still starts where every other row's does.
fn row_with(
    label: SharedString,
    trailing: Option<AnyElement>,
    depth: usize,
    editor: AnyElement,
) -> AnyElement {
    h_flex()
        .min_h(px(ROW))
        .px_3()
        .gap_2()
        .items_center()
        .child(
            h_flex()
                .w(px(LABEL))
                .flex_none()
                .pl(px(depth as f32 * 10.))
                .gap_1()
                .items_center()
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .truncate()
                        .text_color(theme::muted())
                        .child(label),
                )
                .children(trailing),
        )
        // A block, so whatever the editor is fills the column.
        .child(div().flex_1().min_w_0().child(editor))
        .into_any_element()
}

/// What an asset is called: its path in the project, else the built-in
/// name the scene gave it, else its id.
pub(crate) fn asset_label(world: &orrin_ecs::World, id: orrin_registry::AssetId) -> String {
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
        .child(SharedString::from(widgets::trimmed(shown as f32)))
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
                    target: Target::Field {
                        entity,
                        component: component.clone(),
                        path: path.clone(),
                        base,
                    },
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
                all(&mut this.session.state, |state| {
                    state.edit(entity, component.clone(), value)
                });
                cx.notify();
            }
        }))
        .into_any_element()
}

pub(super) fn leaf_mut<'a>(value: &'a mut Value, path: &[Step]) -> Option<&'a mut Value> {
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
pub(super) fn set_number(value: &mut Value, path: &[Step], number: f64) -> bool {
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

/// A row's label: its field's name, or for a component that is one value,
/// the component's.
fn named(path: &[Step], title: &SharedString) -> SharedString {
    if path.is_empty() {
        title.clone()
    } else {
        label_of(path)
    }
}

fn label_of(path: &[Step]) -> SharedString {
    match path.last() {
        Some(Step::Field(name)) => pretty(name),
        Some(Step::Index(index)) => format!("{index}").into(),
        _ => SharedString::default(),
    }
}

/// `max_distance` as "Max distance".
pub(super) fn pretty(name: &str) -> SharedString {
    let spaced = name.replace('_', " ");
    let mut chars = spaced.chars();
    match chars.next() {
        Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str()).into(),
        None => SharedString::default(),
    }
}

mod animator;
mod audio;
mod folder;
mod light;
mod material;
mod physics;
mod picker;
mod prefab;
mod render_tab;
mod scripts;
pub(crate) mod widgets;
pub(in crate::panels) use material::{Sphere, material_card};
pub use render_tab::render_settings;
