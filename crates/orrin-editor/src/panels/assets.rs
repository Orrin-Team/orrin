//! The project's assets, drawn two ways from one grid: as a dock panel, and as
//! Unreal's content drawer — Ctrl+Space slides the same browser up over the
//! viewport and anything that drops something into the scene or opens it puts
//! it away again, so the layout needs no permanent room for assets.
//!
//! The grid shows one folder: its subfolders and its entries as tiles, the
//! path to it as breadcrumbs, and a double-click that opens what can be opened
//! — a folder, a shader, or a scene through the same checked request, so
//! unsaved work is asked about first. A kind filter or a search instead lists
//! every match in the project, flat, as Unreal's filters do. A texture's tile
//! is the image itself; every other kind is its icon.
//!
//! Reads the `AssetDatabase` the runtime opened, which keeps itself current
//! from the disk. A session with no project has no database, and says so.

use std::time::Duration;

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::{Icon, Sizable, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    Animation, AnimationExt as _, AnyElement, AppContext as _, ClickEvent, Context, FocusHandle,
    Hsla, InteractiveElement, IntoElement, MouseButton, ObjectFit, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, StyledImage as _, Window, div, img, px,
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
    /// The drawer's kind filter; `None` browses folders.
    kind: Option<AssetKind>,
    search: Option<gpui_kit::Entity<InputState>>,
    /// Whether the content drawer is out.
    pub drawer: bool,
    drawer_focus: Option<FocusHandle>,
}

impl Assets {
    pub fn toggle_drawer(&mut self, window: &mut Window, cx: &mut Context<Workspace>) {
        self.drawer = !self.drawer;
        if self.drawer {
            let focus = self.drawer_focus.get_or_insert_with(|| cx.focus_handle());
            window.focus(focus, cx);
        }
        cx.notify();
    }
}

/// The kinds the drawer filters by, in Unreal's order of how often each is
/// reached for.
const FILTERS: [(AssetKind, &str); 8] = [
    (AssetKind::Mesh, "Meshes"),
    (AssetKind::Material, "Materials"),
    (AssetKind::Texture, "Textures"),
    (AssetKind::Shader, "Shaders"),
    (AssetKind::Prefab, "Prefabs"),
    (AssetKind::Scene, "Scenes"),
    (AssetKind::Audio, "Audio"),
    (AssetKind::Font, "Fonts"),
];

/// What GPUI decodes, and so what a texture's tile can show.
const PICTURES: [&str; 6] = ["png", "jpg", "jpeg", "gif", "bmp", "webp"];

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

/// The tiles for the folder shown, or every match for a filter or a search.
fn tiles(db: &AssetDatabase, here: &str, kind: Option<AssetKind>, query: &str) -> Vec<Tile> {
    let flat = kind.is_some() || !query.is_empty();
    let mut tiles: Vec<Tile> = if flat {
        Vec::new()
    } else {
        db.folders()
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
            .collect()
    };
    tiles.sort_by(|a, b| a.name.cmp(&b.name));
    let mut files: Vec<Tile> = db
        .iter()
        .filter(|entry| {
            if flat {
                kind.is_none_or(|kind| entry.kind == kind)
                    && name(&entry.path).to_lowercase().contains(query)
            } else {
                parent(&entry.path) == here
            }
        })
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
    tiles
}

fn search_field(
    workspace: &mut Workspace,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> gpui_kit::Entity<InputState> {
    workspace
        .assets
        .search
        .get_or_insert_with(|| {
            let field = cx.new(|cx| InputState::new(window, cx).placeholder("Search assets"));
            cx.subscribe(&field, |_, _, event: &InputEvent, cx| {
                if matches!(event, InputEvent::Change) {
                    cx.notify();
                }
            })
            .detach();
            field
        })
        .clone()
}

/// The browser's bar and grid, shared by the panel and the drawer.
fn browser(
    workspace: &mut Workspace,
    trailing: Option<AnyElement>,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let search = search_field(workspace, window, cx);
    let query = search.read(cx).value().trim().to_lowercase();
    let Some(db) = workspace.runtime.world.get_resource::<AssetDatabase>() else {
        return v_flex()
            .size_full()
            .child(
                div()
                    .p_3()
                    .text_color(theme::faint())
                    .child("Open a project to browse its assets"),
            )
            .into_any_element();
    };
    let here = workspace.assets.folder.clone();
    let kind = workspace.assets.kind;
    let tiles = tiles(&db, &here, kind, &query);
    let root = db.dir().to_path_buf();
    drop(db);

    let mut crumbs = h_flex()
        .flex_1()
        .min_w_0()
        .gap_1()
        .items_center()
        .child(crumb("Assets", String::new(), cx));
    if kind.is_none() && query.is_empty() {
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
    } else {
        crumbs = crumbs.child(
            div()
                .text_color(theme::faint())
                .child(SharedString::from(format!("{} found", tiles.len()))),
        );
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
            this.child(div().p_2().text_color(theme::faint()).child(
                if query.is_empty() && kind.is_none() {
                    "This folder is empty"
                } else {
                    "Nothing matches"
                },
            ))
        });

    v_flex()
        .size_full()
        .child(
            h_flex()
                .h(px(34.))
                .flex_none()
                .px_2()
                .gap_2()
                .items_center()
                .child(crumbs)
                .child(
                    div()
                        .w(px(200.))
                        .child(Input::new(&search).xsmall().cleanable(true)),
                )
                .children(trailing),
        )
        .child(grid)
        .into_any_element()
}

pub fn render(
    workspace: &mut Workspace,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    browser(workspace, None, window, cx)
}

/// The content drawer, laid over the bottom of the viewport at `area`, or
/// nothing while it is put away.
pub fn drawer(
    workspace: &mut Workspace,
    area: gpui_kit::Bounds<gpui_kit::Pixels>,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> Option<AnyElement> {
    if !workspace.assets.drawer {
        return None;
    }
    let focus = workspace
        .assets
        .drawer_focus
        .get_or_insert_with(|| cx.focus_handle())
        .clone();
    let close = Button::new("close-drawer")
        .icon(IconName::ChevronDown)
        .ghost()
        .xsmall()
        .tooltip("Put away (Ctrl+Space)")
        .on_click(cx.listener(|this, _, _, cx| {
            this.assets.drawer = false;
            cx.notify();
        }));
    let body = browser(workspace, Some(close.into_any_element()), window, cx);
    let current = workspace.assets.kind;
    let filter = |id: &'static str, label: &'static str, kind: Option<AssetKind>| {
        let (icon, tint) = kind.map_or((IconName::LayoutDashboard, theme::muted()), kind_icon);
        let on = current == kind;
        h_flex()
            .id(id)
            .h(theme::ROW)
            .px_2()
            .gap_2()
            .items_center()
            .rounded(px(4.))
            .text_color(if on { theme::text() } else { theme::muted() })
            .when(on, |this| this.bg(theme::selection()))
            .when(!on, |this| this.hover(|this| this.bg(theme::raised())))
            .child(Icon::new(icon).xsmall().text_color(tint))
            .child(label)
            .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                this.assets.kind = kind;
                cx.notify();
            }))
    };
    let filters = v_flex()
        .h_full()
        .w(px(150.))
        .flex_none()
        .p_1()
        .gap_0p5()
        .border_r_1()
        .border_color(theme::hairline())
        .child(filter("filter-all", "All", None))
        .children(
            FILTERS
                .iter()
                .map(|&(kind, label)| filter(label, label, Some(kind))),
        );

    let height = (area.size.height * 0.62)
        .max(px(220.))
        .min(area.size.height);
    let panel = h_flex()
        .id("content-drawer")
        .items_start()
        .key_context("ContentDrawer")
        .track_focus(&focus)
        .absolute()
        .left(area.origin.x)
        .w(area.size.width)
        .top(area.origin.y + area.size.height - height)
        .h(height)
        .bg(theme::surface())
        .border_t_1()
        .border_color(theme::hairline())
        .shadow_lg()
        .occlude()
        .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
        .on_action(
            cx.listener(|this, _: &crate::commands::CloseContentDrawer, _, cx| {
                this.assets.drawer = false;
                cx.notify();
            }),
        )
        .child(filters)
        .child(div().flex_1().min_w_0().h_full().child(body));
    // Slides up from the viewport's foot, decelerating into place.
    Some(
        panel
            .with_animation(
                "drawer-in",
                Animation::new(Duration::from_millis(200)).with_easing(gpui_kit::ease_out_quint()),
                move |this, delta| this.mt((height * 0.15) * (1. - delta)),
            )
            .into_any_element(),
    )
}

fn crumb(label: &str, path: String, cx: &mut Context<Workspace>) -> AnyElement {
    div()
        .id(SharedString::from(format!("crumb:{path}")))
        .px_1()
        .rounded(px(3.))
        .text_color(theme::muted())
        .hover(|this| this.text_color(theme::text()).bg(theme::raised()))
        .child(SharedString::from(label.to_owned()))
        .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
            this.assets.folder = path.clone();
            this.assets.selected = None;
            this.assets.kind = None;
            if let Some(search) = &this.assets.search {
                search.update(cx, |search, cx| search.set_value("", window, cx));
            }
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
    let picture = (kind == Some(AssetKind::Texture))
        .then(|| root.join(&path))
        .filter(|file| {
            file.extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| PICTURES.contains(&ext.to_ascii_lowercase().as_str()))
        });
    v_flex()
        .id(("asset", ix))
        .w(px(88.))
        .h(px(92.))
        .p_1()
        .gap_1()
        .items_center()
        .justify_center()
        .rounded(px(5.))
        .when(selected, |this| this.bg(theme::selection()))
        .when(!selected, |this| {
            this.hover(|this| this.bg(theme::raised()))
        })
        .child(
            div()
                .size(px(54.))
                .flex()
                .items_center()
                .justify_center()
                .rounded(px(4.))
                .overflow_hidden()
                .map(|this| match picture {
                    Some(file) => this.bg(theme::raised()).child(
                        img(file)
                            .size_full()
                            .object_fit(ObjectFit::Cover)
                            .with_fallback(move || {
                                Icon::new(icon)
                                    .size(px(26.))
                                    .text_color(tint)
                                    .into_any_element()
                            }),
                    ),
                    None => this.child(Icon::new(icon).size(px(28.)).text_color(tint)),
                }),
        )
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
                    this.assets.drawer = false;
                    this.open_shader(id, name_for_open.clone(), window, cx);
                } else if folder {
                    this.assets.folder = path.clone();
                    this.assets.selected = None;
                } else if kind == Some(AssetKind::Scene) {
                    this.assets.drawer = false;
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
