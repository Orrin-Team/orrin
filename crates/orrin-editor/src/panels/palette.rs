//! Cmd+K: one field that finds an entity, an asset or a command by name, as
//! Raycast and Linear find things — results grouped by what they are, the
//! highlighted one previewed beside the list with what Enter will do to it.
//!
//! An entity is selected and framed. An asset is opened when it can be — a
//! scene through the checked request, so unsaved work is asked about first, a
//! shader in its panel — and otherwise shown in the inspector, as a click in
//! the asset browser shows it. A command runs by dispatching its action from
//! the workspace's own focus, so it does exactly what its key and its menu item
//! do, and its row shows that key.
//!
//! Up and Down move the highlight, Enter takes it; Escape or a click outside
//! closes the palette, as Godot's and VS Code's do. Losing the keys does not,
//! since a click on a result takes them from the field before it lands.

use gpui_kit::assets::IconName;
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::kbd::Kbd;
use gpui_kit::component::{Icon, Sizable, h_flex, v_flex};
use gpui_kit::{
    Action, AnyElement, AppContext, ClickEvent, Context, Entity, FontWeight, Hsla,
    InteractiveElement, IntoElement, KeyDownEvent, MouseButton, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};
use orrin_core::asset_db::{AssetDatabase, AssetKind};

use crate::commands;
use crate::theme;
use crate::workspace::Workspace;

const ENTITIES: usize = 6;
const ASSETS: usize = 6;
const COMMANDS: usize = 8;

pub struct Palette {
    field: Entity<InputState>,
    /// The highlighted hit, by its place in the list.
    highlighted: usize,
}

#[derive(Clone)]
enum Hit {
    Entity(orrin_ecs::Entity, SharedString),
    Asset {
        id: orrin_registry::AssetId,
        path: String,
        kind: AssetKind,
    },
    Command(&'static str, MakeAction),
}

impl Hit {
    fn group(&self) -> &'static str {
        match self {
            Hit::Entity(..) => "Entities",
            Hit::Asset { .. } => "Assets",
            Hit::Command(..) => "Commands",
        }
    }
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
        ("Select tool", || Box::new(commands::SelectTool)),
        ("Move tool", || Box::new(commands::MoveTool)),
        ("Rotate tool", || Box::new(commands::RotateTool)),
        ("Scale tool", || Box::new(commands::ScaleTool)),
        ("Select all", || Box::new(commands::SelectAll)),
        ("Reload scripts", || Box::new(commands::ReloadScripts)),
        ("Show assets", || Box::new(commands::ShowAssets)),
        ("Preferences…", || Box::new(commands::OpenSettings)),
        ("Reset layout", || Box::new(commands::ResetLayout)),
        ("Show console", || Box::new(commands::ShowConsole)),
        ("Show profiler", || Box::new(commands::ShowProfiler)),
        ("Show animation graph", || Box::new(commands::ShowAnimation)),
        ("Show render settings", || Box::new(commands::ShowRender)),
    ]
}

impl Palette {
    pub fn open(window: &mut Window, cx: &mut Context<Workspace>) -> Self {
        let field = cx.new(|cx| {
            InputState::new(window, cx).placeholder("Search entities, assets and commands")
        });
        field.update(cx, |field, cx| field.focus(window, cx));
        cx.subscribe_in(
            &field,
            window,
            |this, _, event: &InputEvent, window, cx| match event {
                InputEvent::Change => {
                    if let Some(palette) = &mut this.palette {
                        palette.highlighted = 0;
                    }
                    cx.notify();
                }
                InputEvent::PressEnter { .. } => {
                    let at = this
                        .palette
                        .as_ref()
                        .map_or(0, |palette| palette.highlighted);
                    if let Some(hit) = hits(this, cx).into_iter().nth(at) {
                        run(this, hit, window, cx);
                    }
                }
                InputEvent::Blur | InputEvent::Focus => {}
            },
        )
        .detach();
        Self {
            field,
            highlighted: 0,
        }
    }
}

fn hits(workspace: &Workspace, cx: &Context<Workspace>) -> Vec<Hit> {
    let Some(palette) = &workspace.palette else {
        return Vec::new();
    };
    let query = palette.field.read(cx).value().trim().to_lowercase();
    let matches = |label: &str| query.is_empty() || label.to_lowercase().contains(&query);
    let mut hits = Vec::new();
    if !query.is_empty() {
        let world = &workspace.runtime.world;
        let mut entities = 0;
        world
            .query::<&orrin_core::scene::Name>()
            .for_each(|entity, name| {
                if entities < ENTITIES && matches(&name.0) {
                    entities += 1;
                    hits.push(Hit::Entity(entity, name.0.clone().into()));
                }
            });
        if let Some(db) = world.get_resource::<AssetDatabase>() {
            hits.extend(
                db.iter()
                    .filter(|entry| matches(entry.name()))
                    .take(ASSETS)
                    .map(|entry| Hit::Asset {
                        id: entry.id,
                        path: entry.path.clone(),
                        kind: entry.kind,
                    }),
            );
        }
    }
    hits.extend(
        command_list()
            .into_iter()
            .filter(|(label, _)| matches(label))
            .take(COMMANDS)
            .map(|(label, action)| Hit::Command(label, action)),
    );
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
        Hit::Asset { id, path, kind } => match kind {
            AssetKind::Scene => {
                let file = workspace
                    .runtime
                    .world
                    .get_resource::<AssetDatabase>()
                    .map(|db| db.dir().join(&path));
                if let Some(file) = file {
                    workspace
                        .session
                        .state
                        .request_open_scene_checked(file.to_string_lossy());
                }
            }
            AssetKind::Shader => {
                let name = name_of(&path).to_owned();
                workspace.open_shader(id, name.into(), window, cx);
            }
            AssetKind::AnimGraph => {
                let name = name_of(&path).to_owned();
                workspace.open_graph(id, name.into(), window, cx);
            }
            _ => {
                workspace.inspecting_asset = Some(id);
                workspace
                    .layouts
                    .show(crate::layout::Kind::Inspector, window, cx);
            }
        },
    }
    cx.notify();
}

fn name_of(path: &str) -> &str {
    path.rsplit_once('/').map_or(path, |(_, name)| name)
}

fn asset_icon(kind: AssetKind) -> (IconName, Hsla) {
    match kind {
        AssetKind::Texture => (IconName::Image, theme::muted()),
        AssetKind::Mesh => (IconName::Box, gpui_kit::rgb(0x7fa7e8).into()),
        AssetKind::Prefab => (IconName::Package, gpui_kit::rgb(0x5eb8f2).into()),
        AssetKind::Material => (IconName::Palette, gpui_kit::rgb(0xe2b655).into()),
        AssetKind::Scene => (IconName::Clapperboard, theme::text()),
        AssetKind::Shader => (IconName::FileCode, gpui_kit::rgb(0xb193f0).into()),
        AssetKind::Audio => (IconName::AudioLines, gpui_kit::rgb(0xf09a5e).into()),
        AssetKind::AnimGraph => (IconName::Workflow, gpui_kit::rgb(0x6fd0a8).into()),
        _ => (IconName::File, theme::muted()),
    }
}

fn shortcut(action: MakeAction, window: &Window) -> Option<Kbd> {
    let action = action();
    Kbd::binding_for_action(&*action, Some(commands::context()), window)
        .or_else(|| Kbd::binding_for_action(&*action, Some(commands::scene()), window))
}

/// What the highlighted hit is, and what Enter does with it.
fn preview(workspace: &Workspace, hit: &Hit, window: &Window) -> AnyElement {
    let world = &workspace.runtime.world;
    let line = |text: String| {
        div()
            .text_color(theme::muted())
            .child(SharedString::from(text))
    };
    let (title, lines, verb): (SharedString, Vec<gpui_kit::Div>, &str) = match hit {
        Hit::Entity(entity, name) => {
            let kind = orrin_core::editor::kind::Kind::of(world, *entity);
            let mut lines = vec![line(format!("{kind:?}"))];
            if let Some(transform) = world.get::<orrin_core::scene::LocalTransform>(*entity) {
                let at = transform.translation;
                lines.push(line(format!("At {:.1}, {:.1}, {:.1}", at.x, at.y, at.z)));
            }
            let components: Vec<String> = workspace
                .runtime
                .registry
                .components()
                .filter(|vtable| {
                    vtable.has(world, *entity) && vtable.id != orrin_core::scene::registry::NAME
                })
                .map(|vtable| vtable.name.to_string())
                .take(6)
                .collect();
            if !components.is_empty() {
                lines.push(line(components.join(" · ")));
            }
            (name.clone(), lines, "Select and frame")
        }
        Hit::Asset { path, kind, .. } => (
            name_of(path).to_owned().into(),
            vec![line(format!("{kind:?}")), line(path.clone())],
            match kind {
                AssetKind::Scene => "Open",
                AssetKind::Shader => "Edit",
                _ => "Show in the inspector",
            },
        ),
        Hit::Command(label, action) => {
            let key = shortcut(*action, window);
            (
                (*label).into(),
                vec![
                    line("Does what its menu item and key do".to_owned()),
                    h_flex().children(key),
                ],
                "Run",
            )
        }
    };
    v_flex()
        .flex_1()
        .min_w_0()
        .p_3()
        .gap_1()
        .child(
            div()
                .text_color(theme::text())
                .font_weight(FontWeight::MEDIUM)
                .truncate()
                .child(title),
        )
        .children(
            lines
                .into_iter()
                .map(|line| line.text_size(px(11.5)).truncate()),
        )
        .child(div().flex_1())
        .child(
            h_flex()
                .gap_1p5()
                .items_center()
                .text_size(px(11.5))
                .text_color(theme::faint())
                .child(verb)
                .child(Kbd::label("↵")),
        )
        .into_any_element()
}

fn hint(keys: &[&'static str], what: &'static str) -> impl IntoElement {
    h_flex()
        .gap_1()
        .items_center()
        .children(keys.iter().map(|key| Kbd::label(*key)))
        .child(what)
}

pub fn render(
    workspace: &Workspace,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> Option<AnyElement> {
    let palette = workspace.palette.as_ref()?;
    let hits = hits(workspace, cx);
    let highlighted = palette.highlighted.min(hits.len().saturating_sub(1));
    let shown = hits
        .get(highlighted)
        .map(|hit| preview(workspace, hit, window));
    let count = hits.len();

    let mut list = v_flex()
        .id("palette-list")
        .w(px(330.))
        .flex_none()
        .overflow_y_scroll()
        .p_1()
        .gap_px();
    let mut group = "";
    for (ix, hit) in hits.into_iter().enumerate() {
        if hit.group() != group {
            group = hit.group();
            list = list.child(
                div()
                    .px_2()
                    .pt_1p5()
                    .pb_0p5()
                    .text_size(px(11.))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(theme::faint())
                    .child(group),
            );
        }
        let (icon, tint, label): (IconName, Hsla, SharedString) = match &hit {
            Hit::Entity(entity, name) => {
                let (icon, tint) = theme::kind(orrin_core::editor::kind::Kind::of(
                    &workspace.runtime.world,
                    *entity,
                ));
                (icon, tint, name.clone())
            }
            Hit::Asset { path, kind, .. } => {
                let (icon, tint) = asset_icon(*kind);
                (icon, tint, name_of(path).to_owned().into())
            }
            Hit::Command(label, _) => (IconName::ChevronRight, theme::faint(), (*label).into()),
        };
        let key = match &hit {
            Hit::Command(_, action) => shortcut(*action, window),
            _ => None,
        };
        list = list.child(
            h_flex()
                .id(("palette", ix))
                .h(px(28.))
                .px_2()
                .gap_2()
                .rounded(px(5.))
                .items_center()
                .when(ix == highlighted, |this| this.bg(theme::selection()))
                .when(ix != highlighted, |this| {
                    this.hover(|this| this.bg(theme::raised()))
                })
                .child(Icon::new(icon).small().text_color(tint))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .truncate()
                        .text_color(theme::text())
                        .child(label),
                )
                .children(key)
                .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
                    run(this, hit.clone(), window, cx);
                })),
        );
    }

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
                    // Ahead of the field, which would take Up and Down as
                    // moves of its caret.
                    .capture_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                        let step: isize = match event.keystroke.key.as_str() {
                            "up" => -1,
                            "down" => 1,
                            _ => return,
                        };
                        if let Some(palette) = &mut this.palette
                            && count > 0
                        {
                            let at = palette.highlighted.min(count - 1) as isize;
                            palette.highlighted = (at + step).rem_euclid(count as isize) as usize;
                        }
                        cx.stop_propagation();
                        cx.notify();
                    }))
                    .w(px(680.))
                    .h(px(400.))
                    .rounded(px(10.))
                    .bg(theme::popover())
                    .border_1()
                    .border_color(theme::hairline())
                    .shadow_lg()
                    .overflow_hidden()
                    .occlude()
                    .child(
                        div()
                            .p_2()
                            .border_b_1()
                            .border_color(theme::hairline())
                            .child(Input::new(&palette.field)),
                    )
                    .child(div().flex_1().min_h_0().child(if count == 0 {
                        div()
                            .p_3()
                            .text_color(theme::faint())
                            .child("Nothing matches")
                            .into_any_element()
                    } else {
                        h_flex()
                            .flex_1()
                            .min_h_0()
                            .items_start()
                            .child(list.h_full().border_r_1().border_color(theme::hairline()))
                            .children(shown)
                            .into_any_element()
                    }))
                    // Raycast's and Linear's foot: the keys the list answers to.
                    .child(
                        h_flex()
                            .h(px(30.))
                            .flex_none()
                            .px_3()
                            .gap_4()
                            .items_center()
                            .border_t_1()
                            .border_color(theme::hairline())
                            .text_size(px(11.))
                            .text_color(theme::faint())
                            .child(hint(&["↑", "↓"], "to move"))
                            .child(hint(&["↵"], "to choose"))
                            .child(hint(&["esc"], "to close")),
                    ),
            )
            .into_any_element(),
    )
}

use gpui_kit::prelude::FluentBuilder as _;
