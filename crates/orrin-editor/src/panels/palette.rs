//! Cmd+K: one field that finds any command and any entity by name.
//!
//! A command runs by dispatching its action from the workspace's own focus,
//! so it does exactly what its key and its menu item do. An entity is selected
//! and framed. Enter takes the first match; Escape or a click outside closes
//! it, as Godot's and VS Code's palettes close. Losing the keys does not,
//! since a click on a result takes them from the field before it lands.

use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::{h_flex, v_flex};
use gpui_kit::{
    Action, AnyElement, AppContext, ClickEvent, Context, Entity, FontWeight, InteractiveElement,
    IntoElement, MouseButton, ParentElement, SharedString, StatefulInteractiveElement, Styled,
    Window, div, px,
};

use crate::commands;
use crate::theme;
use crate::workspace::Workspace;

const SHOWN: usize = 12;

pub struct Palette {
    field: Entity<InputState>,
}

#[derive(Clone)]
enum Hit {
    Command(&'static str, MakeAction),
    Entity(orrin_ecs::Entity, SharedString),
}

/// How a listed command makes its action.
type MakeAction = fn() -> Box<dyn Action>;

fn command_list() -> Vec<(&'static str, MakeAction)> {
    vec![
        ("Play", || Box::new(commands::Play)),
        ("Pause", || Box::new(commands::Pause)),
        ("Step", || Box::new(commands::Step)),
        ("Save scene", || Box::new(commands::Save)),
        ("Save scene as…", || Box::new(commands::SaveSceneAs)),
        ("Open scene…", || Box::new(commands::OpenScene)),
        ("Undo", || Box::new(commands::Undo)),
        ("Redo", || Box::new(commands::Redo)),
        ("Duplicate", || Box::new(commands::Duplicate)),
        ("Delete", || Box::new(commands::Delete)),
        ("Rename", || Box::new(commands::Rename)),
        ("Frame selection", || Box::new(commands::Frame)),
        ("Select all", || Box::new(commands::SelectAll)),
        ("Reload scripts", || Box::new(commands::ReloadScripts)),
    ]
}

impl Palette {
    pub fn open(window: &mut Window, cx: &mut Context<Workspace>) -> Self {
        let field = cx.new(|cx| InputState::new(window, cx).placeholder("Command or entity"));
        field.update(cx, |field, cx| field.focus(window, cx));
        cx.subscribe_in(
            &field,
            window,
            |this, _, event: &InputEvent, window, cx| match event {
                InputEvent::Change => cx.notify(),
                InputEvent::PressEnter { .. } => {
                    if let Some(hit) = hits(this, cx).into_iter().next() {
                        run(this, hit, window, cx);
                    }
                }
                InputEvent::Blur | InputEvent::Focus => {}
            },
        )
        .detach();
        Self { field }
    }
}

fn hits(workspace: &Workspace, cx: &Context<Workspace>) -> Vec<Hit> {
    let Some(palette) = &workspace.palette else {
        return Vec::new();
    };
    let query = palette.field.read(cx).value().trim().to_lowercase();
    let matches = |label: &str| query.is_empty() || label.to_lowercase().contains(&query);
    let mut hits: Vec<Hit> = command_list()
        .into_iter()
        .filter(|(label, _)| matches(label))
        .map(|(label, action)| Hit::Command(label, action))
        .collect();
    if !query.is_empty() {
        let world = &workspace.runtime.world;
        world
            .query::<&orrin_core::scene::Name>()
            .for_each(|entity, name| {
                if hits.len() < SHOWN * 4 && matches(&name.0) {
                    hits.push(Hit::Entity(entity, name.0.clone().into()));
                }
            });
    }
    hits.truncate(SHOWN);
    hits
}

pub fn close(workspace: &mut Workspace, window: &mut Window, cx: &mut Context<Workspace>) {
    if workspace.palette.take().is_some() {
        workspace.focus_root(window, cx);
        cx.notify();
    }
}

fn run(workspace: &mut Workspace, hit: Hit, window: &mut Window, cx: &mut Context<Workspace>) {
    close(workspace, window, cx);
    match hit {
        Hit::Command(_, action) => window.dispatch_action(action(), cx),
        Hit::Entity(entity, _) => {
            workspace.session.state.selection.set(entity);
            workspace.session.state.request_frame();
        }
    }
    cx.notify();
}

pub fn render(workspace: &Workspace, cx: &mut Context<Workspace>) -> Option<AnyElement> {
    let palette = workspace.palette.as_ref()?;
    let rows: Vec<AnyElement> = hits(workspace, cx)
        .into_iter()
        .enumerate()
        .map(|(ix, hit)| {
            let (label, kind): (SharedString, &str) = match &hit {
                Hit::Command(label, _) => ((*label).into(), "Command"),
                Hit::Entity(_, name) => (name.clone(), "Entity"),
            };
            h_flex()
                .id(("palette", ix))
                .h(theme::ROW)
                .px_3()
                .rounded(px(4.))
                .items_center()
                .when(ix == 0, |this| this.bg(theme::raised()))
                .hover(|this| this.bg(theme::pressed()))
                .child(div().flex_1().text_color(theme::text()).child(label))
                .child(div().text_color(theme::faint()).child(kind))
                .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
                    run(this, hit.clone(), window, cx);
                }))
                .into_any_element()
        })
        .collect();
    Some(
        div()
            .id("palette-backdrop")
            .absolute()
            .inset_0()
            .flex()
            .justify_center()
            .pt(px(90.))
            .occlude()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, window, cx| close(this, window, cx)),
            )
            .child(
                v_flex()
                    .id("palette")
                    .key_context("Palette")
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .on_action(cx.listener(|this, _: &commands::ClosePalette, window, cx| {
                        close(this, window, cx);
                    }))
                    .w(px(520.))
                    .max_h(px(420.))
                    .p_2()
                    .gap_1()
                    .rounded(px(10.))
                    .bg(theme::popover())
                    .border_1()
                    .border_color(theme::hairline())
                    .occlude()
                    .child(Input::new(&palette.field))
                    .when(rows.is_empty(), |this| {
                        this.child(
                            div()
                                .px_3()
                                .py_1()
                                .text_color(theme::faint())
                                .font_weight(FontWeight::NORMAL)
                                .child("Nothing matches"),
                        )
                    })
                    .children(rows),
            )
            .into_any_element(),
    )
}

use gpui_kit::prelude::FluentBuilder as _;
