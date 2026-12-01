//! The scene as a tree: every entity, its kind and its children, filtered by
//! name, and selection by click, Cmd-click and Shift-click.
//!
//! Rows are a flat list rebuilt from the engine's `Hierarchy` order on every
//! render, and GPUI renders only on `notify` — a structural change, a click, a
//! keystroke in the filter, the readout's two ticks a second. The list draws
//! only the rows on screen, so a stress scene of thousands costs the snapshot
//! and nothing per row off screen.
//!
//! The scene file heads the tree and folds it, with a dot while it has
//! unsaved changes and its own menu to save, save as or go back to the saved
//! file, as Unity's Hierarchy names the open scene. A prefab instance and
//! everything in it is drawn in Unity's prefab blue, and its root's menu has
//! Unity's Prefab items. Each row ends in two toggles, at its right edge so the
//! tree keeps the panel's left edge: an eye that hides the entity from the
//! editor's own view of the scene and a lock that keeps the viewport's clicks
//! off it. Both show on hover, and stay shown where they are on — faintly where
//! the state comes from an ancestor. Hiding is the editor's view and is never
//! saved or undone (`scene::editor_hidden`); a lock is the `Locked` component,
//! saved with the scene and undone like any edit.
//!
//! A match keeps its ancestors visible: dropping them would collapse the tree
//! out from under the match. A closed row hides its subtree unless a filter is
//! active, which opens everything it matched.
//!
//! Editing goes through the session's requests like every other control's:
//! a row's menu, a rename (one undoable edit of `Name`, kept on Enter or when
//! the field loses the keys, and nothing if it is left empty), and a drag that drops
//! a row onto another to reparent it, or onto the tree's empty space to make
//! it a root. A row cannot be dropped between two others: siblings have no
//! order of their own, only their slots in the ECS, and a scene file writes
//! them sorted by id.

use std::collections::HashSet;

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::menu::DropdownMenu as _;
use gpui_kit::component::menu::{ContextMenuExt, PopupMenu, PopupMenuItem};
use gpui_kit::component::{Icon, Sizable, h_flex, v_flex};
use gpui_kit::{
    AnyElement, App, AppContext, ClickEvent, Context, Entity, InteractiveElement, IntoElement,
    ParentElement, SharedString, StatefulInteractiveElement, Styled, Window, div, px, uniform_list,
};
use orrin_core::editor::kind::Kind;
use orrin_core::editor::pick;
use orrin_core::editor::state::SpawnKind;
use orrin_core::scene::{Hierarchy as Tree, Name};
use orrin_ecs::World;
use orrin_registry::Reflect as _;

use crate::theme;
use crate::workspace::Workspace;

const INDENT: f32 = 14.;
/// The eye and the lock, each a square this wide.
const TOGGLE: f32 = 18.;

pub struct Hierarchy {
    pub filter: Entity<InputState>,
    /// Held while the tree has the keys, so the scene's commands reach it.
    focus: gpui_kit::FocusHandle,
    closed: HashSet<orrin_ecs::Entity>,
    /// The row being renamed, and its field.
    renaming: Option<(orrin_ecs::Entity, Entity<InputState>)>,
    rows: Vec<Row>,
    /// Whether the scene row is folded shut, hiding the whole tree.
    scene_closed: bool,
    /// Every row shown, in order, for a Shift-click's range.
    order: Vec<orrin_ecs::Entity>,
}

/// Whether a row's eye or lock is on, and whose doing that is.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Held {
    Off,
    Own,
    Inherited,
}

impl Held {
    fn of(own: bool, any: bool) -> Self {
        match (own, any) {
            (true, _) => Held::Own,
            (false, true) => Held::Inherited,
            _ => Held::Off,
        }
    }
}

#[derive(Clone)]
struct Row {
    entity: orrin_ecs::Entity,
    label: SharedString,
    kind: Kind,
    depth: usize,
    has_children: bool,
    open: bool,
    hidden: Held,
    locked: Held,
    /// A prefab instance's root, or something inside one.
    prefab: Prefab,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Prefab {
    None,
    Root,
    Member,
}

/// Whether `entity` is a prefab instance or inside one.
fn prefab_of(world: &World, entity: orrin_ecs::Entity) -> Prefab {
    use orrin_core::scene::{Parent, PrefabInstance};
    if world.has::<PrefabInstance>(entity) {
        return Prefab::Root;
    }
    let mut cursor = entity;
    // Bounded, as `pick::is_locked` is, against a cycle not yet broken.
    for _ in 0..4096 {
        match world.get::<Parent>(cursor).map(|parent| parent.get()) {
            Some(parent) if world.has::<PrefabInstance>(parent) => return Prefab::Member,
            Some(parent) => cursor = parent,
            None => break,
        }
    }
    Prefab::None
}

impl Hierarchy {
    pub fn new(window: &mut Window, cx: &mut Context<Workspace>) -> Self {
        let filter = cx.new(|cx| InputState::new(window, cx).placeholder("Filter"));
        cx.subscribe_in(&filter, window, |_, _, event: &InputEvent, _, cx| {
            if matches!(event, InputEvent::Change) {
                cx.notify();
            }
        })
        .detach();
        Self {
            filter,
            focus: cx.focus_handle(),
            closed: HashSet::new(),
            renaming: None,
            rows: Vec::new(),
            scene_closed: false,
            order: Vec::new(),
        }
    }

    /// Rebuild the rows from the world, as filtered by `query`.
    pub fn refresh(&mut self, world: &mut World, query: &str) {
        orrin_core::scene::ensure_current(world);
        let tree = world.resource::<Tree>();
        let query = query.trim().to_lowercase();

        let label = |entity: orrin_ecs::Entity| -> String {
            world
                .get::<Name>(entity)
                .map(|name| name.0.clone())
                .unwrap_or_else(|| format!("Entity {}", entity.index()))
        };
        // Whether a row or anything under it matches; `order` puts parents
        // before children, so walking it backwards settles children first.
        let mut keeps = std::collections::HashMap::new();
        for &entity in tree.order().iter().rev() {
            let own = query.is_empty() || label(entity).to_lowercase().contains(&query);
            let child = tree
                .children_of(entity)
                .iter()
                .any(|child| keeps.get(child).copied().unwrap_or(false));
            keeps.insert(entity, own || child);
        }

        self.rows.clear();
        let mut stack: Vec<(orrin_ecs::Entity, usize)> =
            tree.roots().iter().rev().map(|&root| (root, 0)).collect();
        while let Some((entity, depth)) = stack.pop() {
            if !keeps.get(&entity).copied().unwrap_or(false) {
                continue;
            }
            let children = tree.children_of(entity);
            let open = !query.is_empty() || !self.closed.contains(&entity);
            let own_hidden = world
                .get_resource::<orrin_core::scene::EditorHidden>()
                .is_some_and(|hidden| hidden.contains(entity));
            self.rows.push(Row {
                prefab: prefab_of(world, entity),
                hidden: Held::of(own_hidden, pick::is_hidden(world, entity)),
                locked: Held::of(
                    world.has::<orrin_core::scene::Locked>(entity),
                    pick::is_locked(world, entity),
                ),
                entity,
                label: label(entity).into(),
                kind: Kind::of(world, entity),
                depth,
                has_children: !children.is_empty(),
                open,
            });
            if open {
                stack.extend(children.iter().rev().map(|&child| (child, depth + 1)));
            }
        }
        if self.scene_closed && query.is_empty() {
            self.rows.clear();
        }
        self.order = self.rows.iter().map(|row| row.entity).collect();
    }

    pub fn toggle(&mut self, entity: orrin_ecs::Entity) {
        if !self.closed.remove(&entity) {
            self.closed.insert(entity);
        }
    }

    pub fn order(&self) -> &[orrin_ecs::Entity] {
        &self.order
    }
}

/// A row being dragged onto another.
#[derive(Clone)]
pub struct Dragged {
    pub(crate) entity: orrin_ecs::Entity,
    label: SharedString,
}

impl gpui_kit::Render for Dragged {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
            .px_2()
            .py_1()
            .rounded(px(4.))
            .bg(theme::raised())
            .border_1()
            .border_color(theme::hairline())
            .text_color(theme::text())
            .child(self.label.clone())
    }
}

/// Start renaming the primary selection in its row.
pub fn begin_rename(workspace: &mut Workspace, window: &mut Window, cx: &mut Context<Workspace>) {
    let Some(entity) = workspace.session.state.selection.primary() else {
        return;
    };
    let current = workspace
        .runtime
        .world
        .get::<Name>(entity)
        .map(|name| name.0.clone())
        .unwrap_or_default();
    let field = cx.new(|cx| InputState::new(window, cx).default_value(current));
    field.update(cx, |field, cx| field.focus(window, cx));
    cx.subscribe_in(
        &field,
        window,
        move |this, field, event: &InputEvent, _, cx| {
            let commit = match event {
                InputEvent::PressEnter { .. } | InputEvent::Blur => true,
                _ => return,
            };
            if commit
                && this
                    .hierarchy
                    .renaming
                    .as_ref()
                    .is_some_and(|(renamed, _)| *renamed == entity)
            {
                let text = field.read(cx).value().trim().to_owned();
                if !text.is_empty() {
                    this.session.state.edit(
                        entity,
                        orrin_core::scene::registry::NAME,
                        Name::new(text).to_value(),
                    );
                }
                this.hierarchy.renaming = None;
                cx.notify();
            }
        },
    )
    .detach();
    workspace.hierarchy.renaming = Some((entity, field));
    cx.notify();
}

fn row_menu(
    menu: PopupMenu,
    workspace: gpui_kit::WeakEntity<Workspace>,
    prefab_root: Option<orrin_ecs::Entity>,
) -> PopupMenu {
    let run = |label: &'static str,
               act: fn(&mut Workspace, &mut Window, &mut Context<Workspace>)| {
        let workspace = workspace.clone();
        PopupMenuItem::new(label).on_click(move |_, window, cx| {
            let _ = workspace.update(cx, |this, cx| act(this, window, cx));
        })
    };
    menu.item(run("Rename", |this, window, cx| {
        begin_rename(this, window, cx)
    }))
    .item(run("Duplicate", |this, _, _| {
        this.session.state.request_duplicate()
    }))
    .item(PopupMenuItem::separator())
    .item(run("Copy", |this, _, _| this.session.state.request_copy()))
    .item(run("Paste", |this, _, _| {
        this.session.state.request_paste()
    }))
    .when_some(prefab_root, |menu, root| {
        use orrin_core::editor::state::PrefabAction;
        let prefab = |label: &'static str, action: PrefabAction| {
            let workspace = workspace.clone();
            PopupMenuItem::new(label).on_click(move |_, _, cx| {
                let _ = workspace.update(cx, |this, cx| {
                    this.session.state.request_prefab_action(action, root);
                    cx.notify();
                });
            })
        };
        menu.item(PopupMenuItem::separator())
            .label("Prefab")
            .item(prefab("Apply overrides", PrefabAction::Apply))
            .item(prefab("Revert overrides", PrefabAction::Revert))
            .item(prefab("Unpack", PrefabAction::Unpack))
            .item(prefab("Select asset", PrefabAction::Reveal))
    })
    .item(PopupMenuItem::separator())
    .item(run("Delete", |this, _, _| {
        this.session.state.request_despawn_selection()
    }))
}

/// The scene row's menu: Unity's Save Scene, Save Scene As and a way back to
/// the file as it was saved, which asks about unsaved work first.
fn scene_menu(menu: PopupMenu, workspace: gpui_kit::WeakEntity<Workspace>) -> PopupMenu {
    let run = |label: &'static str, act: fn(&mut Workspace, &mut Window, &mut App)| {
        let workspace = workspace.clone();
        PopupMenuItem::new(label).on_click(move |_, window, cx| {
            let _ = workspace.update(cx, |this, cx| {
                act(this, window, cx);
                cx.notify();
            });
        })
    };
    menu.item(run("Save scene", |this, _, _| {
        this.session
            .state
            .request_scene(orrin_core::editor::state::SceneRequest::Save)
    }))
    .item(run("Save scene as…", |_, window, cx| {
        window.dispatch_action(Box::new(crate::commands::SaveSceneAs), cx)
    }))
    .item(run("Open scene…", |_, window, cx| {
        window.dispatch_action(Box::new(crate::commands::OpenScene), cx)
    }))
    .item(PopupMenuItem::separator())
    .item(run("Revert to saved", |this, _, _| {
        this.session.state.request_reload_checked()
    }))
}

fn create_menu(menu: PopupMenu, workspace: gpui_kit::WeakEntity<Workspace>) -> PopupMenu {
    let spawn = |label: &'static str, kind: SpawnKind| {
        let workspace = workspace.clone();
        let (icon, tint) = match kind {
            SpawnKind::Folder => (IconName::Folder, theme::muted()),
            SpawnKind::Cube => (IconName::Box, theme::tint::mesh()),
            SpawnKind::Sphere => (IconName::Circle, theme::tint::mesh()),
            SpawnKind::Plane => (IconName::Square, theme::tint::mesh()),
            SpawnKind::PointLight => (IconName::Lightbulb, theme::tint::light()),
            SpawnKind::SpotLight => (IconName::Flashlight, theme::tint::light()),
            SpawnKind::DirectionalLight => (IconName::Sun, theme::tint::light()),
            SpawnKind::Camera => (IconName::Video, theme::tint::camera()),
            SpawnKind::Ui(_) => (IconName::LayoutTemplate, theme::tint::ui()),
        };
        PopupMenuItem::new(label)
            .icon(gpui_kit::component::Icon::new(icon).text_color(tint))
            .on_click(move |_, _, cx| {
                let _ = workspace.update(cx, |this, _| this.session.state.request_spawn(kind));
            })
    };
    menu.item(spawn("Folder", SpawnKind::Folder))
        .item(PopupMenuItem::separator())
        .item(spawn("Cube", SpawnKind::Cube))
        .item(spawn("Sphere", SpawnKind::Sphere))
        .item(spawn("Plane", SpawnKind::Plane))
        .item(PopupMenuItem::separator())
        .item(spawn("Point light", SpawnKind::PointLight))
        .item(spawn("Spot light", SpawnKind::SpotLight))
        .item(spawn("Directional light", SpawnKind::DirectionalLight))
        .item(spawn("Camera", SpawnKind::Camera))
}

/// The panel's body: the filter and the tree.
pub fn render(workspace: &mut Workspace, cx: &mut Context<Workspace>) -> impl IntoElement {
    let count = workspace.hierarchy.rows.len();
    let weak = cx.entity().downgrade();
    let tree = v_flex()
        .id("scene-tree")
        .key_context(crate::commands::scene())
        .track_focus(&workspace.hierarchy.focus)
        .flex_1()
        .min_h_0()
        .child(
            h_flex()
                .px_2()
                .pt_1()
                .pb_1()
                .gap_1()
                .child(
                    div().flex_1().child(
                        Input::new(&workspace.hierarchy.filter)
                            .small()
                            .cleanable(true),
                    ),
                )
                .child({
                    let weak = weak.clone();
                    Button::new("create")
                        .icon(IconName::Plus)
                        .ghost()
                        .small()
                        .tooltip("Create")
                        .dropdown_menu(move |menu, _, _| create_menu(menu, weak.clone()))
                }),
        )
        .child(scene_row(workspace, cx))
        .child(
            uniform_list(
                "hierarchy",
                count,
                cx.processor(|this, range: std::ops::Range<usize>, _window, cx| {
                    let mut rows = Vec::with_capacity(range.len());
                    for ix in range {
                        let Some(row) = this.hierarchy.rows.get(ix).cloned() else {
                            continue;
                        };
                        let selected = this.session.state.selection.contains(row.entity);
                        let renaming = this
                            .hierarchy
                            .renaming
                            .as_ref()
                            .filter(|(renamed, _)| *renamed == row.entity)
                            .map(|(_, field)| field.clone());
                        rows.push(row_element(ix, row, selected, renaming, cx));
                    }
                    rows
                }),
            )
            .flex_1(),
        )
        .on_drop(cx.listener(|this, dragged: &Dragged, _, cx| {
            this.session.state.request_reparent(dragged.entity, None);
            cx.notify();
        }));
    tree.context_menu(move |menu, _, _| create_menu(menu, weak.clone()))
}

/// The open scene, heading the tree.
fn scene_row(workspace: &Workspace, cx: &mut Context<Workspace>) -> impl IntoElement {
    let weak = cx.entity().downgrade();
    let state = &workspace.session.state;
    let name: SharedString = std::path::Path::new(&state.scene_path)
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .filter(|stem| !stem.is_empty())
        .unwrap_or_else(|| "Untitled scene".to_owned())
        .into();
    let closed = workspace.hierarchy.scene_closed;
    h_flex()
        .id("scene-row")
        .h(theme::ROW)
        .pl(px(4.))
        .pr_2()
        .gap_1()
        .items_center()
        .text_color(theme::text())
        .font_weight(gpui_kit::FontWeight::MEDIUM)
        .cursor_pointer()
        .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
            this.hierarchy.scene_closed = !this.hierarchy.scene_closed;
            cx.notify();
        }))
        .child(
            div()
                .w(px(INDENT))
                .flex_none()
                .flex()
                .justify_center()
                .child(
                    Icon::new(if closed {
                        IconName::ChevronRight
                    } else {
                        IconName::ChevronDown
                    })
                    .xsmall()
                    .text_color(theme::faint()),
                ),
        )
        .child(
            Icon::new(IconName::Clapperboard)
                .small()
                .text_color(theme::muted()),
        )
        .child(div().flex_1().min_w_0().truncate().child(name))
        .when(state.scene_dirty(), |this| {
            this.child(
                div()
                    .id("unsaved")
                    .size(px(6.))
                    .flex_none()
                    .rounded_full()
                    .bg(theme::warning())
                    .tooltip(|window, cx| {
                        gpui_kit::component::tooltip::Tooltip::new("Unsaved changes")
                            .build(window, cx)
                    }),
            )
        })
        .child(
            Button::new("scene-menu")
                .icon(IconName::EllipsisVertical)
                .ghost()
                .xsmall()
                .dropdown_menu_with_anchor(gpui_kit::Anchor::TopRight, move |menu, _, _| {
                    scene_menu(menu, weak.clone())
                }),
        )
}

/// One square of a row's gutter: shown while the row is hovered, and kept
/// where it is on.
fn toggle(
    id: (&'static str, usize),
    held: Held,
    on: IconName,
    off: IconName,
    tip: &'static str,
    flip: impl Fn(&mut Workspace) + 'static,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let icon = Icon::new(if held == Held::Off { off } else { on })
        .xsmall()
        .text_color(match held {
            Held::Own => theme::text(),
            Held::Inherited => theme::faint(),
            Held::Off => theme::muted(),
        });
    div()
        .id(id)
        .w(px(TOGGLE))
        .h_full()
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .rounded(px(3.))
        .when(held == Held::Off, |this| {
            this.invisible().group_hover("row", |this| this.visible())
        })
        .hover(|this| this.bg(theme::pressed()))
        .child(icon)
        .tooltip(move |window, cx| {
            gpui_kit::component::tooltip::Tooltip::new(tip).build(window, cx)
        })
        .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
            cx.stop_propagation();
            flip(this);
            this.redraw_after_update = true;
            cx.notify();
        }))
        .into_any_element()
}

fn row_element(
    ix: usize,
    row: Row,
    selected: bool,
    renaming: Option<Entity<InputState>>,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let entity = row.entity;
    let prefab_root = (row.prefab == Prefab::Root).then_some(entity);
    let weak = cx.entity().downgrade();
    let dragged = Dragged {
        entity,
        label: row.label.clone(),
    };
    let (icon, tint) = theme::kind(row.kind);
    let disclosure = div()
        .id(("disclosure", ix))
        .w(px(INDENT))
        .flex_none()
        .flex()
        .justify_center()
        .when(row.has_children, |this| {
            this.child(
                Icon::new(if row.open {
                    gpui_kit::assets::IconName::ChevronDown
                } else {
                    gpui_kit::assets::IconName::ChevronRight
                })
                .xsmall()
                .text_color(theme::faint()),
            )
            .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                cx.stop_propagation();
                this.hierarchy.toggle(entity);
                cx.notify();
            }))
        });

    let eye = toggle(
        ("eye", ix),
        row.hidden,
        IconName::EyeOff,
        IconName::Eye,
        "Hide in the scene view",
        move |this| this.session.state.request_toggle_hidden(entity),
        cx,
    );
    let own_lock = row.locked == Held::Own;
    let lock = toggle(
        ("lock", ix),
        row.locked,
        IconName::Lock,
        IconName::LockOpen,
        "Lock against picking in the scene view",
        move |this| {
            let state = &mut this.session.state;
            if own_lock {
                state.request_remove_component(entity, orrin_core::scene::registry::LOCKED);
            } else {
                state.request_add_component(entity, orrin_core::scene::registry::LOCKED);
            }
        },
        cx,
    );

    h_flex()
        .id(("row", ix))
        .group("row")
        .w_full()
        .h(theme::ROW)
        .pl(px(4. + (row.depth + 1) as f32 * INDENT))
        .pr_1()
        .gap_1()
        .items_center()
        .text_color(match (row.prefab, selected) {
            (Prefab::None, true) => theme::text(),
            (Prefab::None, false) => theme::muted(),
            (_, true) => theme::prefab().opacity(1.),
            (_, false) => theme::prefab().opacity(0.85),
        })
        .when(selected, |this| this.bg(theme::selection()))
        .when(!selected, |this| {
            this.hover(|this| this.bg(theme::raised()).text_color(theme::text()))
        })
        .on_click(cx.listener(move |this, event: &ClickEvent, window, cx| {
            window.focus(&this.hierarchy.focus, cx);
            this.click_entity(entity, event.modifiers(), cx);
        }))
        .on_mouse_down(
            gpui_kit::MouseButton::Right,
            cx.listener(move |this, _, _, cx| {
                if !this.session.state.selection.contains(entity) {
                    this.session.state.selection.set(entity);
                    cx.notify();
                }
            }),
        )
        .on_drag(dragged, |dragged, _, _, cx| cx.new(|_| dragged.clone()))
        .drag_over::<Dragged>(|style, _, _, _| style.bg(theme::selection()))
        .on_drop(cx.listener(move |this, dragged: &Dragged, _, cx| {
            cx.stop_propagation();
            if dragged.entity != entity {
                this.session
                    .state
                    .request_reparent(dragged.entity, Some(entity));
                cx.notify();
            }
        }))
        .child(disclosure)
        .child(Icon::new(icon).small().text_color(tint))
        .when(row.hidden != Held::Off, |this| this.opacity(0.55))
        .child(match renaming {
            Some(field) => div()
                .flex_1()
                .child(Input::new(&field).xsmall())
                .into_any_element(),
            None => div()
                .flex_1()
                .min_w_0()
                .truncate()
                .child(row.label)
                .into_any_element(),
        })
        .child(eye)
        .child(lock)
        .context_menu(move |menu, _, _| row_menu(menu, weak.clone(), prefab_root))
        .into_any_element()
}

use gpui_kit::prelude::FluentBuilder as _;
