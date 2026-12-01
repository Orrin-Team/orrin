//! The Scene manager, as the egui editor had it: which scene is open and
//! whether it is saved, what the game has loaded beside it while it plays,
//! and the project's scenes, to open or to start a new one.
//!
//! Opening another scene over unsaved work goes through the checked request,
//! which asks first, as every other way of opening one does.

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::{Icon, Sizable, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, ClickEvent, Context, FontWeight, InteractiveElement, IntoElement, ParentElement,
    SharedString, StatefulInteractiveElement, Styled, div, px,
};
use orrin_core::asset_db::{AssetDatabase, AssetKind};
use orrin_core::editor::state::SceneRequest;
use orrin_core::scene::loaded::LoadedScenes;

use crate::theme;
use crate::workspace::Workspace;

pub fn render(workspace: &Workspace, cx: &mut Context<Workspace>) -> AnyElement {
    let state = &workspace.session.state;
    let world = &workspace.runtime.world;
    let open = std::path::Path::new(&state.scene_path);
    let name: SharedString = open
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .filter(|stem| !stem.is_empty())
        .unwrap_or_else(|| "Untitled scene".to_owned())
        .into();
    let dirty = state.scene_dirty();
    let playing = state.playing();

    let header = h_flex()
        .px_3()
        .py_2()
        .gap_2()
        .items_center()
        .border_b_1()
        .border_color(theme::hairline())
        .child(
            Icon::new(IconName::Clapperboard)
                .small()
                .text_color(theme::muted()),
        )
        .child(
            v_flex()
                .flex_1()
                .min_w_0()
                .child(div().truncate().font_weight(FontWeight::MEDIUM).child(name))
                .child(
                    div()
                        .text_size(px(11.))
                        .text_color(if dirty {
                            theme::warning()
                        } else {
                            theme::faint()
                        })
                        .child(if dirty { "Unsaved changes" } else { "Saved" }),
                ),
        )
        .child(
            Button::new("scene-save")
                .label("Save")
                .ghost()
                .xsmall()
                .disabled(!dirty || playing)
                .on_click(cx.listener(|this, _, _, cx| {
                    this.session.state.request_scene(SceneRequest::Save);
                    cx.notify();
                })),
        )
        .child(
            Button::new("scene-new")
                .icon(IconName::Plus)
                .ghost()
                .xsmall()
                .tooltip("New scene")
                .on_click(cx.listener(|_, _, window, cx| {
                    window.dispatch_action(Box::new(crate::commands::NewScene), cx);
                })),
        );

    let loaded: Vec<(String, bool, bool)> = world
        .get_resource::<LoadedScenes>()
        .map(|loaded| {
            let active = loaded.active().handle;
            loaded
                .iter()
                .map(|scene| (scene.name.clone(), scene.handle == active, scene.persistent))
                .collect()
        })
        .unwrap_or_default();
    let (root, mut scenes): (Option<std::path::PathBuf>, Vec<(String, String)>) = world
        .get_resource::<AssetDatabase>()
        .map(|db| {
            let scenes = db
                .iter()
                .filter(|entry| entry.kind == AssetKind::Scene)
                .map(|entry| (entry.name().to_owned(), entry.path.clone()))
                .collect();
            (Some(db.dir().to_path_buf()), scenes)
        })
        .unwrap_or_default();
    scenes.sort();
    let heading = |label: &'static str| {
        div()
            .px_3()
            .pt_3()
            .pb_1()
            .text_size(px(11.))
            .font_weight(FontWeight::MEDIUM)
            .text_color(theme::faint())
            .child(label)
    };

    v_flex()
        .id("scenes")
        .size_full()
        .overflow_y_scroll()
        .child(header)
        .when(playing && loaded.len() > 1, |this| {
            this.child(heading("Loaded by the game"))
                .children(loaded.into_iter().map(|(name, active, persistent)| {
                    h_flex()
                        .h(theme::ROW)
                        .px_3()
                        .gap_2()
                        .items_center()
                        .child(div().flex_1().truncate().child(SharedString::from(name)))
                        .when(active, |this| {
                            this.child(div().text_color(theme::accent()).child("Active"))
                        })
                        .when(persistent, |this| {
                            this.child(div().text_color(theme::faint()).child("Persistent"))
                        })
                }))
        })
        .child(heading("In this project"))
        .when(scenes.is_empty(), |this| {
            this.child(
                div()
                    .px_3()
                    .text_color(theme::faint())
                    .child(if root.is_some() {
                        "No scene files yet"
                    } else {
                        "Open a project to list its scenes"
                    }),
            )
        })
        .children(scenes.into_iter().enumerate().map(|(ix, (name, path))| {
            let file = root.as_ref().map(|root| root.join(&path));
            let current = file.as_deref() == Some(open);
            h_flex()
                .id(("scene", ix))
                .h(theme::ROW)
                .px_3()
                .gap_2()
                .items_center()
                .when(current, |this| this.bg(theme::selection()))
                .when(!current, |this| this.hover(|this| this.bg(theme::raised())))
                .child(
                    Icon::new(IconName::Clapperboard)
                        .xsmall()
                        .text_color(theme::muted()),
                )
                .child(div().flex_1().truncate().child(SharedString::from(name)))
                .child(
                    div()
                        .text_size(px(11.))
                        .text_color(theme::faint())
                        .truncate()
                        .child(SharedString::from(path)),
                )
                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                    if let Some(file) = &file
                        && !current
                    {
                        this.session
                            .state
                            .request_open_scene_checked(file.to_string_lossy());
                        cx.notify();
                    }
                }))
        }))
        .into_any_element()
}

use gpui_kit::component::Disableable as _;
