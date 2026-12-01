//! The scene as a tree: every entity, its kind and its children, filtered by
//! name, and selection by click, Cmd-click and Shift-click.
//!
//! Rows are a flat list rebuilt from the engine's `Hierarchy` order on every
//! render, and GPUI renders only on `notify` — a structural change, a click, a
//! keystroke in the filter, the readout's two ticks a second. The list draws
//! only the rows on screen, so a stress scene of thousands costs the snapshot
//! and nothing per row off screen.
//!
//! A match keeps its ancestors visible: dropping them would collapse the tree
//! out from under the match. A closed row hides its subtree unless a filter is
//! active, which opens everything it matched.

use std::collections::HashSet;

use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::{Icon, Sizable, h_flex, v_flex};
use gpui_kit::{
    AnyElement, AppContext, ClickEvent, Context, Entity, InteractiveElement, IntoElement,
    ParentElement, SharedString, StatefulInteractiveElement, Styled, Window, div, px, uniform_list,
};
use orrin_core::editor::kind::Kind;
use orrin_core::scene::{Hierarchy as Tree, Name};
use orrin_ecs::World;

use crate::theme;
use crate::workspace::Workspace;

const INDENT: f32 = 14.;

pub struct Hierarchy {
    pub filter: Entity<InputState>,
    /// Held while the tree has the keys, so the scene's commands reach it.
    focus: gpui_kit::FocusHandle,
    closed: HashSet<orrin_ecs::Entity>,
    rows: Vec<Row>,
    /// Every row shown, in order, for a Shift-click's range.
    order: Vec<orrin_ecs::Entity>,
}

#[derive(Clone)]
struct Row {
    entity: orrin_ecs::Entity,
    label: SharedString,
    kind: Kind,
    depth: usize,
    has_children: bool,
    open: bool,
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
            rows: Vec::new(),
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
            self.rows.push(Row {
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

/// The panel's body: the filter and the tree.
pub fn render(workspace: &mut Workspace, cx: &mut Context<Workspace>) -> impl IntoElement {
    let count = workspace.hierarchy.rows.len();
    v_flex()
        .id("scene-tree")
        .key_context(crate::commands::scene())
        .track_focus(&workspace.hierarchy.focus)
        .flex_1()
        .min_h_0()
        .child(
            div().px_2().pb_2().child(
                Input::new(&workspace.hierarchy.filter)
                    .small()
                    .cleanable(true),
            ),
        )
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
                        rows.push(row_element(ix, row, selected, cx));
                    }
                    rows
                }),
            )
            .flex_1(),
        )
}

fn row_element(ix: usize, row: Row, selected: bool, cx: &mut Context<Workspace>) -> AnyElement {
    let entity = row.entity;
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

    h_flex()
        .id(("row", ix))
        .w_full()
        .h(theme::ROW)
        .pl(px(6. + row.depth as f32 * INDENT))
        .pr_2()
        .gap_1()
        .items_center()
        .text_color(if selected {
            theme::text()
        } else {
            theme::muted()
        })
        .when(selected, |this| this.bg(theme::selection()))
        .when(!selected, |this| {
            this.hover(|this| this.bg(theme::raised()).text_color(theme::text()))
        })
        .on_click(cx.listener(move |this, event: &ClickEvent, window, cx| {
            window.focus(&this.hierarchy.focus, cx);
            this.click_entity(entity, event.modifiers(), cx);
        }))
        .child(disclosure)
        .child(Icon::new(icon).small().text_color(tint))
        .child(div().truncate().child(row.label))
        .into_any_element()
}

use gpui_kit::prelude::FluentBuilder as _;
