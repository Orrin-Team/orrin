//! The window's layout: every panel is a dock panel that can be dragged into
//! a tab group, split off beside another or moved to another dock, and the
//! title bar switches between arrangements of them — Scene for building,
//! Shading for writing a surface shader, Assets for importing — as Godot's and
//! Blender's workspaces do. Its + makes another from the one on screen, as
//! Blender duplicates a workspace and Unity saves a layout: named by the user,
//! kept like the others, and the only ones that can be renamed or deleted —
//! the three built-ins are what Reset and a fresh install fall back on.
//!
//! A panel here is a shell around a kind: its body is drawn by the
//! `Workspace`, which owns everything a panel reads, so moving a panel or
//! switching layouts rebuilds shells and never the state behind them. Each
//! layout is kept as gpui-component's `DockAreaState` and written beside the
//! user's settings, so a rearrangement survives a restart.
//!
//! The viewport is the one panel that cannot close: the engine's view follows
//! wherever it is drawn, and a layout without one would have nowhere to show
//! the frame.

use std::cell::Cell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

use gpui_kit::component::Sizable as _;
use gpui_kit::component::button::ButtonVariants as _;
use gpui_kit::component::dock::{
    BasePanel, BasePanelView, DockArea, DockAreaState, DockLayout, DockPlacement, DockSkin, Panel,
    PanelEvent, TitleStyle, panel_handle, register_panel,
};
use gpui_kit::{
    App, AppContext as _, Context, Entity, EventEmitter, FocusHandle, Focusable,
    InteractiveElement as _, IntoElement, ParentElement as _, Pixels, Render, SharedString,
    Styled as _, WeakEntity, Window, div, px,
};

use crate::workspace::Workspace;

/// The saved format. A layout written by another version is replaced by the
/// default rather than half-read.
const VERSION: usize = 2;
const FILE: &str = "layouts.json";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Scene,
    Viewport,
    Inspector,
    Render,
    Console,
    Profiler,
    Assets,
    Shader,
    Scenes,
    Scripts,
    Graph,
}

impl Kind {
    pub const ALL: [Kind; 11] = [
        Kind::Scene,
        Kind::Viewport,
        Kind::Inspector,
        Kind::Render,
        Kind::Console,
        Kind::Profiler,
        Kind::Assets,
        Kind::Shader,
        Kind::Scenes,
        Kind::Scripts,
        Kind::Graph,
    ];

    /// The name a saved layout knows the panel by; never change one.
    fn id(self) -> &'static str {
        match self {
            Kind::Scene => "orrin.scene",
            Kind::Viewport => "orrin.viewport",
            Kind::Inspector => "orrin.inspector",
            Kind::Render => "orrin.render",
            Kind::Console => "orrin.console",
            Kind::Profiler => "orrin.profiler",
            Kind::Assets => "orrin.assets",
            Kind::Shader => "orrin.shader",
            Kind::Scenes => "orrin.scenes",
            Kind::Scripts => "orrin.scripts",
            Kind::Graph => "orrin.anim_graph",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Kind::Scene => "Scene",
            Kind::Viewport => "Viewport",
            Kind::Inspector => "Inspector",
            Kind::Render => "Render",
            Kind::Console => "Console",
            Kind::Profiler => "Profiler",
            Kind::Assets => "Assets",
            Kind::Shader => "Shader",
            Kind::Scenes => "Scenes",
            Kind::Scripts => "Scripts",
            Kind::Graph => "Animation",
        }
    }

    fn of(id: &str) -> Option<Kind> {
        Kind::ALL.into_iter().find(|kind| kind.id() == id)
    }

    /// Where a panel opened from the View menu goes when the layout has none.
    fn home(self) -> DockPlacement {
        match self {
            Kind::Scene | Kind::Scenes => DockPlacement::Left,
            Kind::Inspector | Kind::Render => DockPlacement::Right,
            Kind::Viewport => DockPlacement::Center,
            Kind::Console
            | Kind::Profiler
            | Kind::Assets
            | Kind::Shader
            | Kind::Scripts
            | Kind::Graph => DockPlacement::Bottom,
        }
    }

    /// The narrowest this panel stays usable at, across a side dock, and the
    /// shortest, in the bottom one: what the rubber band pulls a dock back to.
    fn least(self) -> (f32, f32) {
        match self {
            Kind::Viewport => (240., 160.),
            Kind::Scene => (200., 140.),
            Kind::Scenes | Kind::Scripts => (220., 140.),
            Kind::Inspector | Kind::Render => (280., 160.),
            Kind::Console => (300., 120.),
            Kind::Profiler | Kind::Assets => (320., 200.),
            Kind::Shader => (360., 200.),
            Kind::Graph => (480., 220.),
        }
    }
}

/// How near a dock's inner edge a press has to land to be taken for its
/// resize handle.
const GRAB: f32 = 6.;

/// The docks' least sizes, held as hard limits: a dock's edge stops where its
/// panels would start to squeeze rather than following the pointer past it.
/// Base clamps only at its own 100-point minimum and cannot be told another,
/// and correcting the size it set afterwards drew two sizes in one frame and
/// shook, so the move is stopped before it reaches base: a press on a dock's
/// edge is remembered, and while it holds, a move that would make the dock
/// smaller than its least sets it to that least and goes no further. Anything
/// that gets past — a saved layout from before the limits, a window made
/// smaller — is put right once no button is down.
#[derive(Default)]
pub struct Limits {
    /// The dock whose edge the button went down on.
    dragging: Option<DockPlacement>,
}

const SIDES: [DockPlacement; 3] = [
    DockPlacement::Left,
    DockPlacement::Right,
    DockPlacement::Bottom,
];

/// The three arrangements the title bar switches between.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Layout {
    Scene,
    Shading,
    Assets,
}

impl Layout {
    pub const ALL: [Layout; 3] = [Layout::Scene, Layout::Shading, Layout::Assets];

    pub fn title(self) -> &'static str {
        match self {
            Layout::Scene => "Scene",
            Layout::Shading => "Shading",
            Layout::Assets => "Assets",
        }
    }

    fn key(self) -> &'static str {
        match self {
            Layout::Scene => "scene",
            Layout::Shading => "shading",
            Layout::Assets => "assets",
        }
    }

    fn of_key(key: &str) -> Option<Layout> {
        Layout::ALL.into_iter().find(|layout| layout.key() == key)
    }
}

/// A tab of the title bar's switcher.
pub struct Entry {
    pub name: String,
    /// The built-in it is, or for one the user made, the built-in of the
    /// layout it was made from: what Reset puts back.
    base: Layout,
    pub custom: bool,
    saved: Option<DockAreaState>,
}

impl Entry {
    fn builtin(layout: Layout, saved: Option<DockAreaState>) -> Self {
        Self {
            name: layout.title().to_owned(),
            base: layout,
            custom: false,
            saved,
        }
    }
}

/// Where the viewport is and whether it is the tab on show, which the frame
/// reads to place the engine's view. Shared rather than kept on the
/// `Workspace`, because the dock tells a panel it was shown from inside edits
/// the workspace itself is making.
#[derive(Default)]
pub struct ViewportSlot {
    pub bounds: Cell<Option<gpui_kit::Bounds<Pixels>>>,
    pub shown: Cell<bool>,
    /// The viewport's panel, for what redraws the viewport alone: the axis
    /// gizmo follows the camera every frame it turns, and redrawing every
    /// panel for it would cost the whole editor's layout.
    view: std::cell::RefCell<Option<WeakEntity<PanelView>>>,
}

#[derive(Clone)]
struct Shell {
    workspace: WeakEntity<Workspace>,
    viewport: Rc<ViewportSlot>,
    /// The panel on show for each kind, for what redraws one panel alone.
    shown: Rc<std::cell::RefCell<std::collections::HashMap<&'static str, WeakEntity<PanelView>>>>,
}

pub struct PanelView {
    kind: Kind,
    shell: Shell,
    focus: FocusHandle,
    /// A panel is a cached view, redrawn only when it is notified itself, so
    /// it follows the workspace that owns everything it shows.
    observing: Option<gpui_kit::Subscription>,
}

impl PanelView {
    fn build(kind: Kind, shell: &Shell, cx: &mut App) -> Arc<dyn BasePanelView> {
        let shell = shell.clone();
        panel_handle(cx.new(|cx| Self {
            kind,
            shell,
            focus: cx.focus_handle(),
            observing: None,
        }))
    }
}

impl EventEmitter<PanelEvent> for PanelView {}

impl Focusable for PanelView {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl Render for PanelView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let kind = self.kind;
        // A view the dock draws afresh is one on show; the dock tells it when
        // it stops being.
        if kind == Kind::Viewport {
            self.shell.viewport.shown.set(true);
            *self.shell.viewport.view.borrow_mut() = Some(cx.entity().downgrade());
        }
        self.shell
            .shown
            .borrow_mut()
            .insert(kind.id(), cx.entity().downgrade());
        // Here rather than at construction: the first layout's panels are
        // built while the workspace itself is still being made.
        if self.observing.is_none()
            && let Some(workspace) = self.shell.workspace.upgrade()
        {
            self.observing = Some(cx.observe(&workspace, |_, _, cx| cx.notify()));
        }
        let body = self
            .shell
            .workspace
            .update(cx, |workspace, cx| workspace.render_panel(kind, window, cx))
            .ok();
        div()
            .id(kind.id())
            .track_focus(&self.focus)
            .size_full()
            .children(body)
    }
}

impl BasePanel for PanelView {
    fn panel_name(&self) -> &'static str {
        self.kind.id()
    }

    fn closable(&self, _: &App) -> bool {
        self.kind != Kind::Viewport
    }

    fn set_active(&mut self, active: bool, _: &mut Window, _: &mut Context<Self>) {
        if self.kind == Kind::Viewport {
            self.shell.viewport.shown.set(active);
        }
        if !active {
            self.shell.shown.borrow_mut().remove(self.kind.id());
        }
    }

    fn on_removed(&mut self, _: &mut Window, _: &mut Context<Self>) {
        if self.kind == Kind::Viewport {
            self.shell.viewport.shown.set(false);
        }
        self.shell.shown.borrow_mut().remove(self.kind.id());
    }
}

impl Panel for PanelView {
    fn tab_name(&self, _: &App) -> Option<SharedString> {
        Some(self.kind.title().into())
    }

    fn title(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        self.kind.title()
    }

    /// Under the dock lies the window's transparent surface, so every row
    /// it draws for a panel has to be filled — except the viewport's, where
    /// the engine's frame shows through.
    fn title_style(&self, _: &App) -> Option<TitleStyle> {
        (self.kind != Kind::Viewport).then(|| TitleStyle {
            background: crate::theme::surface(),
            foreground: crate::theme::muted(),
        })
    }

    fn inner_padding(&self, _: &App) -> bool {
        false
    }

    /// The viewport alone in its group needs no name over it: it is the
    /// picture.
    fn title_bar(&self, _: &App) -> bool {
        self.kind != Kind::Viewport
    }
}

/// The dock and the layouts not on screen.
pub struct Layouts {
    pub area: Entity<DockArea>,
    shell: Shell,
    /// Which of `entries` is on screen.
    pub current: usize,
    pub entries: Vec<Entry>,
    file: Option<PathBuf>,
    /// When the layout last changed and has not been written since.
    pub dirty: Option<std::time::Instant>,
}

impl Layouts {
    pub fn new(
        workspace: WeakEntity<Workspace>,
        settings_dir: Option<PathBuf>,
        window: &mut Window,
        cx: &mut Context<Workspace>,
    ) -> Self {
        let shell = Shell {
            workspace,
            viewport: Rc::default(),
            shown: Rc::default(),
        };
        for kind in Kind::ALL {
            let shell = shell.clone();
            register_panel(cx, kind.id(), move |_, _, cx| {
                PanelView::build(kind, &shell, cx)
            });
        }
        let mut made = None;
        let area = cx.new(|cx| {
            let skin = DockSkin::new(cx);
            made = Some(skin.clone());
            DockArea::new("orrin-layout", Some(VERSION), window, cx)
                .with_renderer(Rc::new(Skin(skin, cx.entity().downgrade())))
        });
        // Every tab but the viewport's closes from its own ×, as a browser's
        // or an IDE's does, rather than from the group's menu.
        if let Some(skin) = made {
            skin.set_close_button_visible(true, cx);
            skin.set_panel_style(gpui_kit::component::dock::PanelStyle::TabBar, cx);
        }
        let file = settings_dir.map(|dir| dir.join(FILE));
        let entries = file.as_deref().map(read).unwrap_or_else(|| {
            Layout::ALL
                .into_iter()
                .map(|layout| Entry::builtin(layout, None))
                .collect()
        });
        let mut layouts = Self {
            area,
            shell,
            current: 0,
            entries,
            file,
            dirty: None,
        };
        layouts.install(0, window, cx);
        layouts
    }

    /// Put `layout` on screen: its saved state if it has a usable one, else
    /// its default.
    fn install(&mut self, ix: usize, window: &mut Window, cx: &mut App) {
        self.current = ix;
        let layout = self.entries[ix].base;
        let saved = self.entries[ix]
            .saved
            .clone()
            .filter(|state| state.version == Some(VERSION));
        let loaded = saved.is_some_and(|state| {
            self.area
                .update(cx, |area, cx| area.load(state, window, cx).is_ok())
        }) && self.contains(Kind::Viewport, cx);
        if !loaded {
            let shell = self.shell.clone();
            self.area.update(cx, |area, cx| {
                default(layout, &shell, area, window, cx);
            });
        }
    }

    pub fn switch(&mut self, ix: usize, window: &mut Window, cx: &mut App) {
        if ix == self.current || ix >= self.entries.len() {
            return;
        }
        self.keep(cx);
        self.install(ix, window, cx);
        self.dirty = Some(std::time::Instant::now());
    }

    /// Remember the arrangement on screen as the current layout's.
    fn keep(&mut self, cx: &App) {
        self.entries[self.current].saved = Some(self.area.read(cx).dump(cx));
    }

    /// A new layout of the one on screen, which becomes current; its index.
    pub fn add(&mut self, cx: &App) -> usize {
        self.keep(cx);
        let taken = |name: &str| self.entries.iter().any(|entry| entry.name == name);
        let name = (1..)
            .map(|n| format!("Layout {n}"))
            .find(|name| !taken(name))
            .unwrap_or_default();
        let from = &self.entries[self.current];
        self.entries.push(Entry {
            name,
            base: from.base,
            custom: true,
            saved: from.saved.clone(),
        });
        self.current = self.entries.len() - 1;
        self.dirty = Some(std::time::Instant::now());
        self.current
    }

    pub fn rename(&mut self, ix: usize, name: &str) {
        let name = name.trim();
        if let Some(entry) = self.entries.get_mut(ix)
            && entry.custom
            && !name.is_empty()
        {
            entry.name = name.to_owned();
            self.dirty = Some(std::time::Instant::now());
        }
    }

    /// Delete a layout the user made, showing the one before it if it was on
    /// screen.
    pub fn remove(&mut self, ix: usize, window: &mut Window, cx: &mut App) {
        if !self.entries.get(ix).is_some_and(|entry| entry.custom) {
            return;
        }
        if ix == self.current {
            self.install(ix - 1, window, cx);
        }
        self.entries.remove(ix);
        if self.current > ix {
            self.current -= 1;
        }
        self.dirty = Some(std::time::Instant::now());
    }

    /// Put the current layout back the way it ships, or for one the user
    /// made, the way the built-in it came from ships.
    pub fn reset(&mut self, window: &mut Window, cx: &mut App) {
        self.entries[self.current].saved = None;
        let current = self.entries[self.current].base;
        let shell = self.shell.clone();
        self.area.update(cx, |area, cx| {
            default(current, &shell, area, window, cx);
        });
        self.dirty = Some(std::time::Instant::now());
    }

    fn contains(&self, kind: Kind, cx: &App) -> bool {
        self.find(kind, cx).is_some()
    }

    fn find(&self, kind: Kind, cx: &App) -> Option<gpui_kit::component::dock::PanelId> {
        let area = self.area.read(cx);
        [
            DockPlacement::Center,
            DockPlacement::Left,
            DockPlacement::Right,
            DockPlacement::Bottom,
        ]
        .into_iter()
        .filter_map(|placement| area.layout(placement))
        .flat_map(|tree| tree.panels().collect::<Vec<_>>())
        .find(|id| {
            area.panel(*id)
                .is_some_and(|panel| Kind::of(panel.panel_name(cx)) == Some(kind))
        })
    }

    /// Bring a panel forward, adding it to its usual dock if this layout has
    /// none.
    pub fn show(&mut self, kind: Kind, window: &mut Window, cx: &mut App) {
        if let Some(id) = self.find(kind, cx) {
            self.area.update(cx, |area, cx| {
                area.select_panel(id, window, cx);
                let placement = [
                    DockPlacement::Left,
                    DockPlacement::Right,
                    DockPlacement::Bottom,
                ]
                .into_iter()
                .find(|placement| {
                    area.layout(*placement)
                        .is_some_and(|tree| tree.panels().any(|panel| panel == id))
                });
                if let Some(placement) = placement
                    && !area.is_dock_open(placement)
                {
                    area.toggle_dock(placement, window, cx);
                }
            });
            return;
        }
        let panel = PanelView::build(kind, &self.shell, cx);
        self.area.update(cx, |area, cx| {
            area.add_panel_view(panel, kind.home(), Some(px(260.)), window, cx);
        });
    }

    /// Write every layout once the current one has been still for a moment,
    /// since a drag changes it on every frame.
    pub fn save_when_settled(&mut self, cx: &App) {
        let Some(since) = self.dirty else {
            return;
        };
        if since.elapsed() < std::time::Duration::from_secs(1) {
            return;
        }
        self.dirty = None;
        self.keep(cx);
        let Some(file) = &self.file else {
            return;
        };
        let mut map: serde_json::Map<String, serde_json::Value> = self
            .entries
            .iter()
            .filter(|entry| !entry.custom)
            .filter_map(|entry| {
                let state = entry.saved.as_ref()?;
                Some((
                    entry.base.key().to_owned(),
                    serde_json::to_value(state).ok()?,
                ))
            })
            .collect();
        // The layouts the user made, in their order, under one key the
        // built-ins' names cannot collide with.
        let custom: Vec<serde_json::Value> = self
            .entries
            .iter()
            .filter(|entry| entry.custom)
            .filter_map(|entry| {
                Some(serde_json::json!({
                    "name": entry.name,
                    "base": entry.base.key(),
                    "state": serde_json::to_value(entry.saved.as_ref()?).ok()?,
                }))
            })
            .collect();
        if !custom.is_empty() {
            map.insert("custom".to_owned(), serde_json::Value::Array(custom));
        }
        let text = serde_json::to_string_pretty(&map).unwrap_or_default();
        if let Err(error) = std::fs::write(file, text) {
            tracing::warn!(
                "cannot save the editor layout to {}: {error}",
                file.display()
            );
        }
    }
}

/// The built-ins, each with its saved state if it has one, then the layouts
/// the user made.
fn read(file: &std::path::Path) -> Vec<Entry> {
    let map = std::fs::read_to_string(file).ok().and_then(|text| {
        let map = serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(&text);
        if map.is_err() {
            tracing::warn!(
                "ignoring the editor layout in {}: it does not parse",
                file.display()
            );
        }
        map.ok()
    });
    let map = map.unwrap_or_default();
    let mut entries: Vec<Entry> = Layout::ALL
        .into_iter()
        .map(|layout| {
            let saved = map
                .get(layout.key())
                .and_then(|value| serde_json::from_value(value.clone()).ok());
            Entry::builtin(layout, saved)
        })
        .collect();
    let custom = map.get("custom").and_then(|value| value.as_array());
    entries.extend(custom.into_iter().flatten().filter_map(|custom| {
        Some(Entry {
            name: custom.get("name")?.as_str()?.to_owned(),
            base: custom
                .get("base")
                .and_then(|base| Layout::of_key(base.as_str()?))
                .unwrap_or(Layout::Scene),
            custom: true,
            saved: serde_json::from_value(custom.get("state")?.clone()).ok(),
        })
    }));
    entries
}

fn tabs(kinds: &[Kind], shell: &Shell, cx: &mut App) -> DockLayout {
    kinds.iter().fold(DockLayout::tabs(), |tabs, &kind| {
        let panel = PanelView::build(kind, shell, cx);
        tabs.panel_view(panel, cx)
    })
}

fn dock(
    area: &mut DockArea,
    placement: DockPlacement,
    layout: DockLayout,
    size: Pixels,
    window: &mut Window,
    cx: &mut Context<DockArea>,
) {
    area.set_dock(placement, layout, window, cx);
    area.set_dock_size(placement, size, window, cx);
}

fn default(
    layout: Layout,
    workspace: &Shell,
    area: &mut DockArea,
    window: &mut Window,
    cx: &mut Context<DockArea>,
) {
    for placement in [
        DockPlacement::Left,
        DockPlacement::Right,
        DockPlacement::Bottom,
    ] {
        area.remove_dock(placement, window, cx);
    }
    match layout {
        Layout::Scene => {
            let centre = tabs(&[Kind::Viewport], workspace, cx);
            area.set_center(centre, window, cx);
            let left = tabs(&[Kind::Scene, Kind::Scenes], workspace, cx);
            dock(area, DockPlacement::Left, left, px(260.), window, cx);
            let right = tabs(&[Kind::Inspector, Kind::Render], workspace, cx);
            dock(area, DockPlacement::Right, right, px(300.), window, cx);
            let bottom = tabs(
                &[Kind::Console, Kind::Profiler, Kind::Scripts],
                workspace,
                cx,
            );
            dock(area, DockPlacement::Bottom, bottom, px(240.), window, cx);
        }
        Layout::Shading => {
            let centre = DockLayout::h_split()
                .child(tabs(&[Kind::Shader], workspace, cx), None)
                .child(tabs(&[Kind::Viewport], workspace, cx), Some(px(520.)));
            area.set_center(centre, window, cx);
            let right = tabs(&[Kind::Inspector, Kind::Render], workspace, cx);
            dock(area, DockPlacement::Right, right, px(300.), window, cx);
            let bottom = tabs(&[Kind::Console], workspace, cx);
            dock(area, DockPlacement::Bottom, bottom, px(180.), window, cx);
        }
        Layout::Assets => {
            let centre = DockLayout::v_split()
                .child(tabs(&[Kind::Viewport], workspace, cx), None)
                .child(tabs(&[Kind::Assets], workspace, cx), Some(px(340.)));
            area.set_center(centre, window, cx);
            let left = tabs(&[Kind::Scene], workspace, cx);
            dock(area, DockPlacement::Left, left, px(240.), window, cx);
            let right = tabs(&[Kind::Inspector], workspace, cx);
            dock(area, DockPlacement::Right, right, px(320.), window, cx);
        }
    }
}

impl Layouts {
    /// The least size of `placement`'s dock: the largest its panels ask for,
    /// but never more than a third of the window, which a small window could
    /// not give every dock at once.
    fn least(&self, placement: DockPlacement, window: &Window, cx: &App) -> Option<Pixels> {
        let area = self.area.read(cx);
        let bottom = matches!(placement, DockPlacement::Bottom);
        let least = area
            .layout(placement)?
            .panels()
            .filter_map(|id| Kind::of(area.panel(id)?.panel_name(cx)))
            .map(|kind| {
                if bottom {
                    kind.least().1
                } else {
                    kind.least().0
                }
            })
            .fold(0f32, f32::max);
        let window = window.viewport_size();
        let room = f32::from(if bottom { window.height } else { window.width }) / 3.;
        (least > 0.).then(|| px(least.min(room).max(100.)))
    }

    /// The open docks' sizes along their axes, and the area they sit in.
    fn edges(&self, cx: &App) -> (gpui_kit::Bounds<Pixels>, Vec<(DockPlacement, f32)>) {
        let area = self.area.read(cx);
        let sizes = SIDES
            .into_iter()
            .filter(|placement| area.is_dock_open(*placement))
            .filter_map(|placement| Some((placement, f32::from(area.dock_size(placement)?))))
            .collect();
        (area.bounds(), sizes)
    }

    /// A button went down at `at`: remember the dock whose edge it is on.
    pub fn grab(&self, limits: &mut Limits, at: gpui_kit::Point<Pixels>, cx: &App) {
        let (bounds, sizes) = self.edges(cx);
        let (x, y) = (f32::from(at.x), f32::from(at.y));
        let (left, top) = (f32::from(bounds.origin.x), f32::from(bounds.origin.y));
        let (right, bottom) = (
            left + f32::from(bounds.size.width),
            top + f32::from(bounds.size.height),
        );
        limits.dragging = sizes.into_iter().find_map(|(placement, size)| {
            let near = match placement {
                DockPlacement::Left => (x - (left + size)).abs() <= GRAB,
                DockPlacement::Right => (x - (right - size)).abs() <= GRAB,
                DockPlacement::Bottom => (y - (bottom - size)).abs() <= GRAB,
                DockPlacement::Center => false,
            };
            near.then_some(placement)
        });
    }

    pub fn release(&self, limits: &mut Limits) {
        limits.dragging = None;
    }

    /// The pointer moved to `at` with a dock's edge held: when that would
    /// make the dock smaller than its least, set it to its least instead.
    /// Whether it did, in which case the move must go no further.
    pub fn limit(
        &self,
        limits: &Limits,
        at: gpui_kit::Point<Pixels>,
        window: &mut Window,
        cx: &mut App,
    ) -> bool {
        let Some(placement) = limits.dragging else {
            return false;
        };
        let Some(least) = self.least(placement, window, cx) else {
            return false;
        };
        let bounds = self.area.read(cx).bounds();
        let wanted = match placement {
            DockPlacement::Left => at.x - bounds.origin.x,
            DockPlacement::Right => bounds.origin.x + bounds.size.width - at.x,
            DockPlacement::Bottom => bounds.origin.y + bounds.size.height - at.y,
            DockPlacement::Center => return false,
        };
        if wanted >= least {
            return false;
        }
        self.area.update(cx, |area, cx| {
            area.set_dock_size(placement, least, window, cx)
        });
        true
    }

    /// Put any open dock smaller than its least back to it; once a frame,
    /// while no button is down.
    pub fn hold_limits(&self, window: &mut Window, cx: &mut App) {
        let (_, sizes) = self.edges(cx);
        for (placement, size) in sizes {
            if let Some(least) = self.least(placement, window, cx)
                && size < f32::from(least) - 0.5
            {
                self.area.update(cx, |area, cx| {
                    area.set_dock_size(placement, least, window, cx)
                });
            }
        }
    }

    /// Where the engine's view goes this frame: the viewport's bounds while
    /// it is the tab on show in a region that is open.
    pub fn viewport(&self, cx: &App) -> Option<gpui_kit::Bounds<Pixels>> {
        let slot = &self.shell.viewport;
        if !slot.shown.get() {
            return None;
        }
        let area = self.area.read(cx);
        let id = self.find(Kind::Viewport, cx)?;
        let docked = [
            DockPlacement::Left,
            DockPlacement::Right,
            DockPlacement::Bottom,
        ]
        .into_iter()
        .find(|placement| {
            area.layout(*placement)
                .is_some_and(|tree| tree.panels().any(|panel| panel == id))
        });
        if docked.is_some_and(|placement| !area.is_dock_open(placement)) {
            return None;
        }
        slot.bounds.get()
    }

    /// Redraw the viewport's panel and nothing else.
    /// Redraw `kind`'s panel alone, if one is on show.
    pub fn notify_panel(&self, kind: Kind, cx: &mut App) {
        let view = self.shell.shown.borrow().get(kind.id()).cloned();
        if let Some(view) = view {
            let _ = view.update(cx, |_, cx| cx.notify());
        }
    }

    pub fn notify_viewport(&self, cx: &mut App) {
        let view = self.shell.viewport.view.borrow().clone();
        if let Some(view) = view {
            let _ = view.update(cx, |_, cx| cx.notify());
        }
    }

    pub fn viewport_slot(&self) -> Rc<ViewportSlot> {
        self.shell.viewport.clone()
    }
}

/// gpui-component's skin, except that a split paints nothing. It fills each
/// split with the tab bar's colour, which over the viewport would hide the
/// engine's frame: the window under the dock is transparent there and nowhere
/// else, because every panel and tab strip fills itself.
struct Skin(Rc<DockSkin>, WeakEntity<DockArea>);

impl gpui_kit::component::dock::DockAreaRenderer for Skin {
    fn frame(&self, window: &mut Window, cx: &mut App) -> gpui_kit::Stateful<gpui_kit::Div> {
        self.0.frame(window, cx)
    }

    fn center_frame(&self, window: &mut Window, cx: &mut App) -> gpui_kit::Stateful<gpui_kit::Div> {
        self.0.center_frame(window, cx)
    }

    fn render_split_handle(
        &self,
        handle: &gpui_kit::base::ResizeHandleContext,
        window: &mut Window,
        cx: &mut App,
    ) -> Option<gpui_kit::AnyElement> {
        self.0.render_split_handle(handle, window, cx)
    }

    fn closed_dock_extent(&self, placement: DockPlacement) -> Pixels {
        self.0.closed_dock_extent(placement)
    }

    fn render_dock(
        &self,
        dock: &gpui_kit::component::dock::DockContext,
        content: gpui_kit::AnyElement,
        window: &mut Window,
        cx: &mut App,
    ) -> gpui_kit::AnyElement {
        self.0.render_dock(dock, content, window, cx)
    }

    fn build_placeholder(
        &self,
        state: &gpui_kit::component::dock::PanelState,
        window: &mut Window,
        cx: &mut App,
    ) -> Option<Arc<dyn BasePanelView>> {
        self.0.build_placeholder(state, window, cx)
    }

    fn tab_group_renderer(&self) -> Rc<dyn gpui_kit::component::dock::TabGroupRenderer> {
        Rc::new(Groups(self.0.tab_group_renderer(), self.1.clone()))
    }
}

/// The skin's tab groups, with every panel on a tab of its own — so a panel
/// alone in its group closes from its tab's × like every other, as Unity
/// draws a lone window — except the viewport, which needs no name over it.
///
/// Base will not close the last panel of a dock, since that would leave the
/// dock empty, so its tab gets no ×. Unity closes the dock area with its last
/// window, so here that panel's × sits at the end of its strip and removes
/// the dock, which View brings back with the panel.
struct Groups(
    Rc<dyn gpui_kit::component::dock::TabGroupRenderer>,
    WeakEntity<DockArea>,
);

impl gpui_kit::component::dock::TabGroupRenderer for Groups {
    fn frame(
        &self,
        group: &gpui_kit::component::dock::TabGroupContext,
        window: &mut Window,
        cx: &mut App,
    ) -> gpui_kit::Stateful<gpui_kit::Div> {
        self.0.frame(group, window, cx)
    }

    fn content_frame(
        &self,
        group: &gpui_kit::component::dock::TabGroupContext,
        window: &mut Window,
        cx: &mut App,
    ) -> gpui_kit::Stateful<gpui_kit::Div> {
        self.0.content_frame(group, window, cx)
    }

    fn render_tab_bar(
        &self,
        group: &gpui_kit::component::dock::TabGroupContext,
        window: &mut Window,
        cx: &mut App,
    ) -> gpui_kit::AnyElement {
        let mut visible = group.panels().iter().filter(|panel| panel.visible(cx));
        let alone = match (visible.next(), visible.next()) {
            (Some(panel), None) => Some(panel.panel_name(cx)),
            _ => None,
        };
        if alone == Some(Kind::Viewport.id()) {
            return div().into_any_element();
        }
        let strip = self.0.render_tab_bar(group, window, cx);
        let last = group
            .panels()
            .iter()
            .find(|panel| panel.visible(cx))
            .filter(|panel| alone.is_some() && !group.is_panel_closable(panel.panel_id(cx), cx))
            .map(|panel| panel.panel_id(cx));
        let Some(last) = last else {
            return strip;
        };
        let area = self.1.clone();
        gpui_kit::component::h_flex()
            .w_full()
            .bg(crate::theme::surface())
            .border_b_1()
            .border_color(crate::theme::hairline())
            .child(div().flex_1().min_w_0().child(strip))
            .child(
                div().px_1().child(
                    gpui_kit::component::button::Button::new("close-dock")
                        .icon(gpui_kit::assets::IconName::Close)
                        .xsmall()
                        .ghost()
                        .tooltip("Close")
                        .on_click(move |_, window, cx| {
                            let _ = area.update(cx, |area, cx| {
                                let home = SIDES.into_iter().find(|placement| {
                                    area.layout(*placement)
                                        .is_some_and(|tree| tree.panels().any(|id| id == last))
                                });
                                if let Some(placement) = home {
                                    area.remove_dock(placement, window, cx);
                                }
                            });
                        }),
                ),
            )
            .into_any_element()
    }

    fn render_active_panel(
        &self,
        panel: gpui_kit::AnyView,
        group: &gpui_kit::component::dock::TabGroupContext,
        window: &mut Window,
        cx: &mut App,
    ) -> gpui_kit::AnyElement {
        self.0.render_active_panel(panel, group, window, cx)
    }

    fn render_drop_indicator(
        &self,
        indicator: gpui_kit::component::dock::DropIndicator,
        window: &mut Window,
        cx: &mut App,
    ) -> Option<gpui_kit::AnyElement> {
        self.0.render_drop_indicator(indicator, window, cx)
    }

    fn render_empty(
        &self,
        group: &gpui_kit::component::dock::TabGroupContext,
        window: &mut Window,
        cx: &mut App,
    ) -> Option<gpui_kit::AnyElement> {
        self.0.render_empty(group, window, cx)
    }
}
