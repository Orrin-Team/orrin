//! The Scene manager, as the egui editor had it and Unity's Project window
//! lists scenes: which scene is open and whether it is saved, with Save, Save
//! as, Open and New as buttons beside it; what the game has loaded while it
//! plays; and every scene there is, to open one.
//!
//! "Every scene" is the project's, from its asset database. With no project
//! the editor saves beside where it was started, so it is the `.orrin` files
//! under that folder instead — but not inside another project's — found by a
//! walk that is kept for a couple of seconds rather than taken every frame.
//!
//! Opening another scene over unsaved work goes through the checked request,
//! which asks first, as every other way of opening one does.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::{Disableable as _, Icon, Sizable, h_flex, v_flex};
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

/// How long a walk of the working folder is believed.
const FRESH: Duration = Duration::from_secs(2);
/// How deep the walk goes, which is deep enough for `assets/scenes/` in a
/// folder of projects and shallow enough to stay instant.
const DEPTH: usize = 4;

/// The scenes found under the working folder when there is no project.
#[derive(Default)]
pub struct Scenes {
    found: Vec<Scene>,
    at: Option<Instant>,
}

#[derive(Clone)]
struct Scene {
    name: String,
    /// Where it is, relative to what the list is of.
    shown: String,
    file: PathBuf,
}

fn walk(dir: &Path, root: &Path, depth: usize, found: &mut Vec<Scene>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        // Hidden folders hold autosaves and caches, not scenes anyone made.
        if name.starts_with('.') || matches!(name.as_str(), "target" | "bin" | "obj") {
            continue;
        }
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        // A folder with a manifest is another project, whose scenes name
        // assets this session cannot resolve.
        if kind.is_dir() && depth > 0 && !path.join("orrin.toml").exists() {
            walk(&path, root, depth - 1, found);
        } else if kind.is_file() && path.extension().is_some_and(|ext| ext == "orrin") {
            found.push(Scene {
                name: path
                    .file_stem()
                    .map(|stem| stem.to_string_lossy().into_owned())
                    .unwrap_or(name),
                shown: path
                    .strip_prefix(root)
                    .unwrap_or(&path)
                    .to_string_lossy()
                    .into_owned(),
                file: path,
            });
        }
    }
}

/// Every scene there is, and what the list is of.
fn scenes(workspace: &mut Workspace) -> (&'static str, Vec<Scene>) {
    if let Some(db) = workspace.runtime.world.get_resource::<AssetDatabase>() {
        let root = db.dir().to_path_buf();
        let scenes = db
            .iter()
            .filter(|entry| entry.kind == AssetKind::Scene)
            .map(|entry| Scene {
                name: entry.name().to_owned(),
                shown: entry.path.clone(),
                file: root.join(&entry.path),
            })
            .collect();
        return ("In this project", scenes);
    }
    let kept = &mut workspace.scenes;
    if kept.at.is_none_or(|at| at.elapsed() > FRESH) {
        kept.found.clear();
        if let Ok(root) = std::env::current_dir() {
            walk(&root, &root, DEPTH, &mut kept.found);
        }
        kept.found.sort_by(|a, b| a.shown.cmp(&b.shown));
        kept.at = Some(Instant::now());
    }
    ("In this folder", kept.found.clone())
}

pub fn render(workspace: &mut Workspace, cx: &mut Context<Workspace>) -> AnyElement {
    let (heading_label, mut scenes) = scenes(workspace);
    scenes.sort_by_key(|scene| scene.name.to_lowercase());
    let state = &workspace.session.state;
    let world = &workspace.runtime.world;
    let open = std::path::absolute(&state.scene_path).unwrap_or_default();
    let name: SharedString = open
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .filter(|stem| !stem.is_empty())
        .unwrap_or_else(|| "Untitled scene".to_owned())
        .into();
    let dirty = state.scene_dirty();
    let playing = state.playing();

    let header = v_flex()
        .px_3()
        .py_2()
        .gap_2()
        .border_b_1()
        .border_color(theme::hairline())
        .child(
            h_flex()
                .gap_2()
                .items_center()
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
                ),
        )
        .child(
            h_flex()
                .gap_1()
                .child(
                    Button::new("scene-save")
                        .label("Save")
                        .icon(IconName::Save)
                        .small()
                        .when(dirty, |this| this.primary())
                        .when(!dirty, |this| this.outline())
                        .disabled(!dirty || playing)
                        .tooltip(if playing {
                            "Stop playing to save"
                        } else {
                            "Save the scene (⌘S)"
                        })
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.session.state.request_scene(SceneRequest::Save);
                            cx.notify();
                        })),
                )
                .child(
                    Button::new("scene-save-as")
                        .label("Save as…")
                        .small()
                        .outline()
                        .disabled(playing)
                        .on_click(cx.listener(|_, _, window, cx| {
                            window.dispatch_action(Box::new(crate::commands::SaveSceneAs), cx);
                        })),
                )
                .child(div().flex_1())
                .child(
                    Button::new("scene-open")
                        .icon(IconName::FolderOpen)
                        .small()
                        .ghost()
                        .tooltip("Open a scene… (⌘O)")
                        .on_click(cx.listener(|_, _, window, cx| {
                            window.dispatch_action(Box::new(crate::commands::OpenScene), cx);
                        })),
                )
                .child(
                    Button::new("scene-new")
                        .icon(IconName::Plus)
                        .small()
                        .ghost()
                        .tooltip("New scene")
                        .on_click(cx.listener(|_, _, window, cx| {
                            window.dispatch_action(Box::new(crate::commands::NewScene), cx);
                        })),
                ),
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
    let heading = |label: SharedString| {
        div()
            .px_3()
            .pt_3()
            .pb_1()
            .text_size(px(11.))
            .font_weight(FontWeight::MEDIUM)
            .text_color(theme::faint())
            .child(label)
    };
    let count = scenes.len();

    v_flex()
        .id("scenes")
        .size_full()
        .overflow_y_scroll()
        .child(header)
        .when(playing && loaded.len() > 1, |this| {
            this.child(heading("Loaded by the game".into()))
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
        .child(heading(format!("{heading_label} · {count}").into()))
        .when(scenes.is_empty(), |this| {
            this.child(
                div()
                    .px_3()
                    .text_color(theme::faint())
                    .child("No scenes yet — Save as… makes the first"),
            )
        })
        .children(scenes.into_iter().enumerate().map(|(ix, scene)| {
            let current = std::path::absolute(&scene.file).ok().as_deref() == Some(open.as_path());
            let file = scene.file;
            h_flex()
                .id(("scene", ix))
                .h(px(38.))
                .mx_1()
                .px_2()
                .gap_2()
                .items_center()
                .rounded(px(4.))
                .when(current, |this| this.bg(theme::selection()))
                .when(!current, |this| {
                    this.cursor_pointer().hover(|this| this.bg(theme::raised()))
                })
                .child(
                    Icon::new(IconName::Clapperboard)
                        .small()
                        .text_color(if current {
                            theme::accent()
                        } else {
                            theme::muted()
                        }),
                )
                .child(
                    v_flex()
                        .flex_1()
                        .min_w_0()
                        .child(div().truncate().child(SharedString::from(scene.name)))
                        .child(
                            div()
                                .text_size(px(10.5))
                                .text_color(theme::faint())
                                .truncate()
                                .child(SharedString::from(scene.shown)),
                        ),
                )
                .when(current, |this| {
                    this.child(
                        div()
                            .text_size(px(11.))
                            .text_color(theme::accent())
                            .child("Open"),
                    )
                })
                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                    if !current {
                        this.session
                            .state
                            .request_open_scene_checked(file.to_string_lossy());
                        cx.notify();
                    }
                }))
        }))
        .into_any_element()
}
