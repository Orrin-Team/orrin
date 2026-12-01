//! The project's assets, one folder at a time: its subfolders and its
//! entries as tiles, the path to it as breadcrumbs, and a double-click that
//! opens what can be opened — a folder, or a scene, through the same checked
//! request the egui browser makes, so unsaved work is asked about first.
//!
//! Reads the `AssetDatabase` the runtime opened, which keeps itself current
//! from the disk. A session with no project has no database, and says so.

use gpui_kit::assets::IconName;
use gpui_kit::component::{Icon, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, ClickEvent, Context, Hsla, InteractiveElement, IntoElement, ParentElement,
    SharedString, StatefulInteractiveElement, Styled, div, px,
};
use orrin_core::asset_db::{AssetDatabase, AssetKind};

use crate::theme;
use crate::workspace::Workspace;

#[derive(Default)]
pub struct Assets {
    /// The folder shown, relative to the assets directory with `/`
    /// separators; empty for the root.
    folder: String,
    selected: Option<String>,
}

struct Tile {
    id: Option<orrin_registry::AssetId>,
    path: String,
    name: SharedString,
    icon: IconName,
    tint: Hsla,
    folder: bool,
    kind: Option<AssetKind>,
}

fn kind_icon(kind: AssetKind) -> (IconName, Hsla) {
    match kind {
        AssetKind::Texture => (IconName::Image, theme::muted()),
        AssetKind::Mesh => (IconName::Box, hsla_of(0x7fa7e8)),
        AssetKind::Prefab => (IconName::Package, hsla_of(0x5eb8f2)),
        AssetKind::Material => (IconName::Palette, hsla_of(0xe2b655)),
        AssetKind::Scene => (IconName::Clapperboard, theme::text()),
        AssetKind::Font => (IconName::Type, theme::muted()),
        AssetKind::Audio => (IconName::AudioLines, hsla_of(0xf09a5e)),
        AssetKind::Folder => (IconName::Folder, theme::muted()),
        AssetKind::Shader => (IconName::FileCode, hsla_of(0xb193f0)),
        #[allow(unreachable_patterns)]
        _ => (IconName::File, theme::muted()),
    }
}

fn hsla_of(hex: u32) -> Hsla {
    gpui_kit::rgb(hex).into()
}

/// The parent of `path`, or the root.
fn parent(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |(parent, _)| parent)
}

fn name(path: &str) -> &str {
    path.rsplit_once('/').map_or(path, |(_, name)| name)
}

pub fn render(
    workspace: &mut Workspace,
    tabs: AnyElement,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let header = h_flex()
        .h(px(34.))
        .flex_none()
        .px_3()
        .items_center()
        .child(tabs);
    let Some(db) = workspace.runtime.world.get_resource::<AssetDatabase>() else {
        return v_flex()
            .size_full()
            .child(header)
            .child(
                div()
                    .px_3()
                    .text_color(theme::faint())
                    .child("Open a project to browse its assets"),
            )
            .into_any_element();
    };
    let here = workspace.assets.folder.clone();
    let mut tiles: Vec<Tile> = db
        .folders()
        .iter()
        .filter(|folder| parent(&folder.path) == here && !folder.path.is_empty())
        .map(|folder| Tile {
            id: None,
            path: folder.path.clone(),
            name: name(&folder.path).to_owned().into(),
            icon: IconName::Folder,
            tint: theme::muted(),
            folder: true,
            kind: None,
        })
        .collect();
    tiles.sort_by(|a, b| a.name.cmp(&b.name));
    let mut files: Vec<Tile> = db
        .iter()
        .filter(|entry| parent(&entry.path) == here)
        .map(|entry| {
            let (icon, tint) = kind_icon(entry.kind);
            Tile {
                id: Some(entry.id),
                path: entry.path.clone(),
                name: name(&entry.path).to_owned().into(),
                icon,
                tint,
                folder: false,
                kind: Some(entry.kind),
            }
        })
        .collect();
    files.sort_by(|a, b| a.name.cmp(&b.name));
    tiles.extend(files);
    let root = db.dir().to_path_buf();
    drop(db);

    let mut crumbs = h_flex()
        .gap_1()
        .items_center()
        .child(crumb("Assets", String::new(), cx));
    let mut walked = String::new();
    for part in here.split('/').filter(|part| !part.is_empty()) {
        if !walked.is_empty() {
            walked.push('/');
        }
        walked.push_str(part);
        crumbs = crumbs
            .child(div().text_color(theme::faint()).child("/"))
            .child(crumb(part, walked.clone(), cx));
    }

    let selected = workspace.assets.selected.clone();
    let empty = tiles.is_empty();
    let grid = div()
        .id("asset-grid")
        .flex_1()
        .min_h_0()
        .overflow_y_scroll()
        .p_2()
        .flex()
        .flex_wrap()
        .content_start()
        .gap_1()
        .children(tiles.into_iter().enumerate().map(|(ix, tile)| {
            let is_selected = selected.as_deref() == Some(tile.path.as_str());
            tile_element(ix, tile, is_selected, root.clone(), cx)
        }))
        .when(empty, |this| {
            this.child(
                div()
                    .p_2()
                    .text_color(theme::faint())
                    .child("This folder is empty"),
            )
        });

    v_flex()
        .size_full()
        // At the root the tab already says where this is.
        .child(header.when(!here.is_empty(), |this| {
            this.child(div().w(px(16.))).child(crumbs)
        }))
        .child(grid)
        .into_any_element()
}

fn crumb(label: &str, path: String, cx: &mut Context<Workspace>) -> AnyElement {
    div()
        .id(SharedString::from(format!("crumb:{path}")))
        .px_1()
        .rounded(px(3.))
        .text_color(theme::muted())
        .hover(|this| this.text_color(theme::text()).bg(theme::raised()))
        .child(SharedString::from(label.to_owned()))
        .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
            this.assets.folder = path.clone();
            this.assets.selected = None;
            cx.notify();
        }))
        .into_any_element()
}

fn tile_element(
    ix: usize,
    tile: Tile,
    selected: bool,
    root: std::path::PathBuf,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let Tile {
        id,
        path,
        name,
        icon,
        tint,
        folder,
        kind,
    } = tile;
    let name_for_open = name.clone();
    v_flex()
        .id(("asset", ix))
        .w(px(84.))
        .h(px(78.))
        .p_1()
        .gap_1()
        .items_center()
        .justify_center()
        .rounded(px(5.))
        .when(selected, |this| this.bg(theme::selection()))
        .when(!selected, |this| {
            this.hover(|this| this.bg(theme::raised()))
        })
        .child(Icon::new(icon).size(px(26.)).text_color(tint))
        .child(
            div()
                .w_full()
                .text_center()
                .truncate()
                .text_size(px(11.5))
                .text_color(if selected {
                    theme::text()
                } else {
                    theme::muted()
                })
                .child(name),
        )
        .on_click(cx.listener(move |this, event: &ClickEvent, window, cx| {
            if event.click_count() >= 2 {
                if kind == Some(AssetKind::Shader)
                    && let Some(id) = id
                {
                    this.open_shader(id, name_for_open.clone(), window, cx);
                } else if folder {
                    this.assets.folder = path.clone();
                    this.assets.selected = None;
                } else if kind == Some(AssetKind::Scene) {
                    let file = root.join(&path);
                    this.session
                        .state
                        .request_open_scene_checked(file.to_string_lossy());
                }
            } else {
                this.assets.selected = Some(path.clone());
                if let Some(id) = id {
                    this.inspecting_asset = Some(id);
                }
            }
            cx.notify();
        }))
        .into_any_element()
}
