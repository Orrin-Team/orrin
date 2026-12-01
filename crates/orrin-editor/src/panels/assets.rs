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
//! is the image itself; every other kind is its icon. Each tile carries
//! Unreal's colour strip for its kind under the picture and the kind's name
//! under its own, and the foot counts what is shown.
//!
//! What a project browser does with files is here too, as Unity's Project
//! window and Unreal's Content Browser do it: a right-click on the background
//! makes a folder, a material or a shader, or imports files into the folder
//! shown; a right-click on a tile opens, renames, deletes or reveals it; a
//! tile dragged onto a folder or a breadcrumb moves it there; and a tile
//! dropped into the scene places a prefab where it lands or gives a material
//! to what it lands on. Each is a file operation of the asset database's, with
//! no undo, as in a file explorer; Delete asks first.
//!
//! The drawer's left column is Unreal's: the project's folders as a tree over
//! the kind filters. Dock in Layout puts the drawer away and brings the docked
//! Assets panel forward, as Unreal's button of that name does.
//!
//! Reads the `AssetDatabase` the runtime opened, which keeps itself current
//! from the disk. A session with no project has no database, and says so.

use std::time::Duration;

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::menu::{ContextMenuExt as _, PopupMenu, PopupMenuItem};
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
    /// The tile being renamed, by path, and its field.
    renaming: Option<(String, gpui_kit::Entity<InputState>)>,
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

/// A tile dragged from the browser, for a slot that takes assets: Unity's
/// object fields take one dropped on them.
#[derive(Clone)]
pub struct AssetDrag {
    pub id: orrin_registry::AssetId,
    pub kind: AssetKind,
    path: String,
    name: SharedString,
    picture: Option<crate::previews::Picture>,
}

impl AssetDrag {
    /// Where the asset is, relative to the assets folder.
    pub fn path(&self) -> &str {
        &self.path
    }
}

impl gpui_kit::Render for AssetDrag {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        h_flex()
            .px_2()
            .py_1()
            .gap_2()
            .items_center()
            .rounded(px(5.))
            .bg(theme::raised())
            .border_1()
            .border_color(theme::hairline())
            .children(
                self.picture
                    .clone()
                    .map(|picture| img(picture).size(px(20.)).rounded(px(3.))),
            )
            .child(self.name.clone())
    }
}

struct Tile {
    /// The import's thumbnail, for the kinds that have one.
    picture: Option<crate::previews::Picture>,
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

/// Unreal's habit of a colour per asset type, under each tile's picture.
fn kind_colour(kind: AssetKind) -> Hsla {
    hsla_of(match kind {
        AssetKind::Mesh => 0x35c3c3,
        AssetKind::Material => 0x5fb55a,
        AssetKind::Texture => 0xd05a5a,
        AssetKind::Prefab => 0x5b8cff,
        AssetKind::Scene => 0xe8b34a,
        AssetKind::Shader => 0xb193f0,
        AssetKind::Audio => 0xf09a5e,
        _ => 0x5b5f67,
    })
}

fn kind_name(kind: AssetKind) -> &'static str {
    match kind {
        AssetKind::Texture => "Texture",
        AssetKind::Mesh => "Mesh",
        AssetKind::Prefab => "Prefab",
        AssetKind::Material => "Material",
        AssetKind::Scene => "Scene",
        AssetKind::Font => "Font",
        AssetKind::Audio => "Audio",
        AssetKind::Folder => "Folder",
        AssetKind::Shader => "Shader",
        #[allow(unreachable_patterns)]
        _ => "File",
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
                picture: None,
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
                picture: None,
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
    let mut tiles = tiles(&db, &here, kind, &query);
    for tile in &mut tiles {
        tile.picture = tile.id.and_then(|id| workspace.previews.asset(&db, id));
    }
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
    let count = tiles.len();
    let here_for_menu = here.clone();
    let weak = cx.entity().downgrade();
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
            let renaming = workspace
                .assets
                .renaming
                .as_ref()
                .filter(|(path, _)| *path == tile.path)
                .map(|(_, field)| field.clone());
            let menu_path = tile.path.clone();
            let (menu_folder, menu_kind, menu_id) = (tile.folder, tile.kind, tile.id);
            let weak = cx.entity().downgrade();
            let root_for_menu = root.clone();
            div()
                .child(tile_element(
                    ix,
                    tile,
                    is_selected,
                    renaming,
                    root.clone(),
                    cx,
                ))
                .context_menu(move |menu, _, _| {
                    tile_menu(
                        menu,
                        weak.clone(),
                        menu_path.clone(),
                        menu_folder,
                        menu_kind,
                        menu_id,
                        root_for_menu.clone(),
                    )
                })
        }))
        .when(empty, |this| {
            this.child(div().p_2().text_color(theme::faint()).child(
                if query.is_empty() && kind.is_none() {
                    "This folder is empty"
                } else {
                    "Nothing matches"
                },
            ))
        })
        .context_menu(move |menu, _, _| background_menu(menu, weak.clone(), here_for_menu.clone()));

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
        .child(
            h_flex()
                .h(px(24.))
                .flex_none()
                .px_3()
                .border_t_1()
                .border_color(theme::hairline())
                .text_size(px(11.))
                .text_color(theme::faint())
                .child(SharedString::from(format!(
                    "{count} item{}{}",
                    if count == 1 { "" } else { "s" },
                    if selected.is_some() {
                        " (1 selected)"
                    } else {
                        ""
                    }
                ))),
        )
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
    let dock = Button::new("dock-assets")
        .label("Dock in layout")
        .ghost()
        .xsmall()
        .on_click(cx.listener(|this, _, window, cx| {
            this.assets.drawer = false;
            this.layouts.show(crate::layout::Kind::Assets, window, cx);
            cx.notify();
        }));
    let trailing = h_flex().gap_1().child(dock).child(close).into_any_element();
    let body = browser(workspace, Some(trailing), window, cx);
    let mut folders: Vec<String> = workspace
        .runtime
        .world
        .get_resource::<AssetDatabase>()
        .map(|db| {
            db.folders()
                .iter()
                .map(|folder| folder.path.clone())
                .filter(|path| !path.is_empty())
                .collect()
        })
        .unwrap_or_default();
    folders.sort();
    let here = workspace.assets.folder.clone();
    let browsing = workspace.assets.kind.is_none();
    let folder_row = |path: String, label: String, depth: usize| {
        let on = browsing && here == path;
        h_flex()
            .id(SharedString::from(format!("source:{path}")))
            .h(theme::ROW)
            .pl(px(8. + depth as f32 * 12.))
            .pr_2()
            .gap_2()
            .items_center()
            .rounded(px(4.))
            .text_color(if on { theme::text() } else { theme::muted() })
            .when(on, |this| this.bg(theme::selection()))
            .when(!on, |this| this.hover(|this| this.bg(theme::raised())))
            .child(
                Icon::new(IconName::Folder)
                    .xsmall()
                    .text_color(theme::muted()),
            )
            .child(div().truncate().child(SharedString::from(label)))
            .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                this.assets.folder = path.clone();
                this.assets.kind = None;
                this.assets.selected = None;
                cx.notify();
            }))
    };
    let heading = |label: &'static str| {
        div()
            .px_2()
            .pt_1p5()
            .pb_0p5()
            .text_size(px(11.))
            .font_weight(gpui_kit::FontWeight::MEDIUM)
            .text_color(theme::faint())
            .child(label)
    };
    let sources = v_flex()
        .gap_0p5()
        .child(heading("Folders"))
        .child(folder_row(String::new(), "Assets".to_owned(), 0))
        .children(folders.into_iter().map(|path| {
            let depth = path.matches('/').count() + 1;
            let label = name(&path).to_owned();
            folder_row(path, label, depth)
        }));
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
        .id("drawer-sources")
        .h_full()
        .w(px(180.))
        .flex_none()
        .overflow_y_scroll()
        .p_1()
        .gap_0p5()
        .border_r_1()
        .border_color(theme::hairline())
        .child(sources)
        .child(heading("Filters"))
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
        .drag_over::<AssetDrag>(|this, _, _, _| this.bg(theme::selection()))
        .on_drop({
            let into = path.clone();
            cx.listener(move |this, dragged: &AssetDrag, _, cx| {
                move_into(this, &dragged.path, &into);
                cx.notify();
            })
        })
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
    renaming: Option<gpui_kit::Entity<InputState>>,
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
        picture: thumbnail,
    } = tile;
    let name_for_open = name.clone();
    // A texture GPUI can decode is shown from its file until its import has
    // made a thumbnail.
    let file = (kind == Some(AssetKind::Texture) && thumbnail.is_none())
        .then(|| root.join(&path))
        .filter(|file| {
            file.extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| PICTURES.contains(&ext.to_ascii_lowercase().as_str()))
        });
    let dragged = id
        .zip(kind)
        .filter(|_| !folder)
        .map(|(id, kind)| AssetDrag {
            id,
            kind,
            path: path.clone(),
            name: name.clone(),
            picture: thumbnail.clone(),
        });
    v_flex()
        .id(("asset", ix))
        .w(px(88.))
        .h(px(104.))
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
                .map(|this| match (thumbnail, file) {
                    (Some(picture), _) => this
                        .bg(theme::raised())
                        .child(img(picture).size_full().object_fit(ObjectFit::Cover)),
                    (None, Some(file)) => this.bg(theme::raised()).child(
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
                    (None, None) => this.child(Icon::new(icon).size(px(28.)).text_color(tint)),
                }),
        )
        .when_some(dragged, |this, dragged| {
            let weak = cx.entity().downgrade();
            this.on_drag(dragged, move |dragged, _, _, cx| {
                // Unreal's drawer gets out of the way of what it is dragging
                // into the scene.
                let _ = weak.update(cx, |this, cx| {
                    if this.assets.drawer {
                        this.assets.drawer = false;
                        cx.notify();
                    }
                });
                cx.new(|_| dragged.clone())
            })
        })
        .when(folder, |this| {
            let into = path.clone();
            this.drag_over::<AssetDrag>(|this, _, _, _| this.bg(theme::selection()))
                .on_drop(cx.listener(move |this, dragged: &AssetDrag, _, cx| {
                    move_into(this, &dragged.path, &into);
                    cx.notify();
                }))
        })
        .when_some(kind.filter(|_| !folder), |this, kind| {
            this.child(
                div()
                    .w(px(54.))
                    .h(px(2.))
                    .mt(px(-3.))
                    .rounded(px(1.))
                    .bg(kind_colour(kind)),
            )
        })
        .child(match renaming {
            Some(field) => div()
                .w_full()
                .child(Input::new(&field).xsmall())
                .into_any_element(),
            None => div()
                .w_full()
                .text_center()
                .truncate()
                .text_size(px(11.5))
                .text_color(if selected {
                    theme::text()
                } else {
                    theme::muted()
                })
                .child(name)
                .into_any_element(),
        })
        .child(
            div()
                .text_size(px(10.))
                .text_color(theme::faint())
                .child(if folder {
                    "Folder"
                } else {
                    kind.map_or("File", kind_name)
                }),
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

/// Move the asset or folder at `path` into `folder`, by the database, which
/// takes its sidecar along so its id survives.
fn move_into(workspace: &mut Workspace, path: &str, folder: &str) {
    if parent(path) == folder || path == folder {
        return;
    }
    if let Some(mut db) = workspace.runtime.world.get_resource_mut::<AssetDatabase>()
        && let Err(error) = db.move_into(path, folder)
    {
        tracing::error!("{error}");
    }
}

/// The background's menu: what can be made in, or brought into, the folder
/// shown.
fn background_menu(
    menu: PopupMenu,
    workspace: gpui_kit::WeakEntity<Workspace>,
    folder: String,
) -> PopupMenu {
    let make = |label: &'static str, act: fn(&mut AssetDatabase, &str) -> Result<(), String>| {
        let (workspace, folder) = (workspace.clone(), folder.clone());
        PopupMenuItem::new(label).on_click(move |_, _, cx| {
            let _ = workspace.update(cx, |this, cx| {
                if let Some(mut db) = this.runtime.world.get_resource_mut::<AssetDatabase>()
                    && let Err(error) = act(&mut db, &folder)
                {
                    tracing::error!("{error}");
                }
                cx.notify();
            });
        })
    };
    let import = {
        let workspace = workspace.clone();
        PopupMenuItem::new("Import files…").on_click(move |_, window, cx| {
            let _ = workspace.update(cx, |this, cx| import_files(this, window, cx));
        })
    };
    let reveal = {
        let (workspace, folder) = (workspace.clone(), folder.clone());
        PopupMenuItem::new("Show in Finder").on_click(move |_, _, cx| {
            let dir = workspace.upgrade().and_then(|this| {
                let this = this.read(cx);
                let db = this.runtime.world.get_resource::<AssetDatabase>()?;
                Some(db.dir().join(&folder))
            });
            if let Some(dir) = dir {
                cx.reveal_path(&dir);
            }
        })
    };
    menu.item(make("New folder", |db, folder| {
        db.create_folder(folder).map(drop)
    }))
    .item(make("New material", |db, folder| {
        db.create_material(folder).map(drop)
    }))
    .item(make("New surface shader", |db, folder| {
        db.create_shader(folder).map(drop)
    }))
    .item(PopupMenuItem::separator())
    .item(import)
    .item(reveal)
}

/// A tile's menu: open what opens, then rename, reveal and delete.
fn tile_menu(
    menu: PopupMenu,
    workspace: gpui_kit::WeakEntity<Workspace>,
    path: String,
    folder: bool,
    kind: Option<AssetKind>,
    id: Option<orrin_registry::AssetId>,
    root: std::path::PathBuf,
) -> PopupMenu {
    let file = root.join(&path);
    let mut menu = menu;
    if let (Some(AssetKind::Scene), false) = (kind, folder) {
        let (workspace, file) = (workspace.clone(), file.clone());
        menu = menu.item(PopupMenuItem::new("Open scene").on_click(move |_, _, cx| {
            let _ = workspace.update(cx, |this, cx| {
                this.assets.drawer = false;
                this.session
                    .state
                    .request_open_scene_checked(file.to_string_lossy());
                cx.notify();
            });
        }));
    }
    if let (Some(AssetKind::Shader), Some(id)) = (kind, id) {
        let (workspace, name) = (workspace.clone(), name(&path).to_owned());
        menu = menu.item(
            PopupMenuItem::new("Edit shader").on_click(move |_, window, cx| {
                let _ = workspace.update(cx, |this, cx| {
                    this.assets.drawer = false;
                    this.open_shader(id, name.clone().into(), window, cx);
                });
            }),
        );
    }
    if let Some(id) = id {
        let workspace = workspace.clone();
        menu = menu.item(
            PopupMenuItem::new("Show in inspector").on_click(move |_, window, cx| {
                let _ = workspace.update(cx, |this, cx| {
                    this.inspecting_asset = Some(id);
                    this.layouts
                        .show(crate::layout::Kind::Inspector, window, cx);
                    cx.notify();
                });
            }),
        );
    }
    let rename = {
        let (workspace, path) = (workspace.clone(), path.clone());
        PopupMenuItem::new("Rename").on_click(move |_, window, cx| {
            let _ = workspace.update(cx, |this, cx| begin_rename(this, path.clone(), window, cx));
        })
    };
    let reveal = PopupMenuItem::new("Show in Finder").on_click(move |_, _, cx| {
        cx.reveal_path(&file);
    });
    let delete = {
        let (workspace, path) = (workspace.clone(), path.clone());
        PopupMenuItem::new("Delete…").on_click(move |_, window, cx| {
            let answer = window.prompt(
                gpui_kit::PromptLevel::Warning,
                &format!("Delete {}?", name(&path)),
                Some(
                    "The file and its settings go, and this cannot be undone. Anything that \
                     used it draws a placeholder until it is given another.",
                ),
                &["Delete", "Cancel"],
                cx,
            );
            let (workspace, path) = (workspace.clone(), path.clone());
            window
                .spawn(cx, async move |cx| {
                    if answer.await != Ok(0) {
                        return;
                    }
                    let _ = workspace.update(cx, |this, cx| {
                        if let Some(mut db) = this.runtime.world.get_resource_mut::<AssetDatabase>()
                            && let Err(error) = db.delete(&path)
                        {
                            tracing::error!("{error}");
                        }
                        this.assets.selected = None;
                        cx.notify();
                    });
                })
                .detach();
        })
    };
    menu.item(PopupMenuItem::separator())
        .item(rename)
        .item(reveal)
        .item(PopupMenuItem::separator())
        .item(delete)
}

/// Rename the tile at `path` in place, kept on Enter or when the field loses
/// the keys, and nothing if it is left empty or unchanged.
fn begin_rename(
    workspace: &mut Workspace,
    path: String,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) {
    let current = name(&path).to_owned();
    let field = cx.new(|cx| InputState::new(window, cx).default_value(current.clone()));
    field.update(cx, |field, cx| field.focus(window, cx));
    let renamed = path.clone();
    cx.subscribe(
        &field,
        move |this: &mut Workspace, field, event: &InputEvent, cx| {
            if !matches!(event, InputEvent::PressEnter { .. } | InputEvent::Blur) {
                return;
            }
            if this
                .assets
                .renaming
                .as_ref()
                .is_none_or(|(path, _)| *path != renamed)
            {
                return;
            }
            let typed = field.read(cx).value().trim().to_owned();
            this.assets.renaming = None;
            if !typed.is_empty()
                && typed != current
                && let Some(mut db) = this.runtime.world.get_resource_mut::<AssetDatabase>()
            {
                match db.rename(&renamed, &typed) {
                    Ok(to) => this.assets.selected = Some(to),
                    Err(error) => tracing::error!("{error}"),
                }
            }
            cx.notify();
        },
    )
    .detach();
    workspace.assets.renaming = Some((path, field));
    cx.notify();
}

/// File ▸ Import: the system's open panel, then the files copied into the
/// folder the browser shows, each imported as what it is.
pub fn import_files(workspace: &mut Workspace, window: &mut Window, cx: &mut Context<Workspace>) {
    let folder = workspace.assets.folder.clone();
    let picked = cx.prompt_for_paths(gpui_kit::PathPromptOptions {
        files: true,
        directories: false,
        multiple: true,
        prompt: Some("Import".into()),
    });
    cx.spawn_in(window, async move |this, cx| {
        let Ok(Ok(Some(files))) = picked.await else {
            return;
        };
        let _ = this.update(cx, |this, cx| {
            if let Some(mut db) = this.runtime.world.get_resource_mut::<AssetDatabase>() {
                let (_, errors) = db.bring_in(&files, &folder);
                for error in errors {
                    tracing::error!("{error}");
                }
            }
            cx.notify();
        });
    })
    .detach();
}
