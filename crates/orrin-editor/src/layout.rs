//! The window's layout: every panel is a dock panel that can be dragged into
//! a tab group, split off beside another or moved to another dock, and the
//! title bar switches between three arrangements of them — Scene for
//! building, Shading for writing a surface shader, Assets for importing — as
//! Godot's and Blender's workspaces do.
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
}

impl Kind {
    pub const ALL: [Kind; 10] = [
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
            Kind::Console | Kind::Profiler | Kind::Assets | Kind::Shader | Kind::Scripts => {
                DockPlacement::Bottom
            }
        }
    }
}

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

    fn index(self) -> usize {
        self as usize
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
    pub current: Layout,
    saved: [Option<DockAreaState>; 3],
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
                .with_renderer(Rc::new(Skin(skin)))
        });
        // Every tab but the viewport's closes from its own ×, as a browser's
        // or an IDE's does, rather than from the group's menu.
        if let Some(skin) = made {
            skin.set_close_button_visible(true, cx);
            skin.set_panel_style(gpui_kit::component::dock::PanelStyle::TabBar, cx);
        }
        let file = settings_dir.map(|dir| dir.join(FILE));
        let saved = file.as_deref().map(read).unwrap_or_default();
        let mut layouts = Self {
            area,
            shell,
            current: Layout::Scene,
            saved,
            file,
            dirty: None,
        };
        layouts.install(Layout::Scene, window, cx);
        layouts
    }

    /// Put `layout` on screen: its saved state if it has a usable one, else
    /// its default.
    fn install(&mut self, layout: Layout, window: &mut Window, cx: &mut App) {
        self.current = layout;
        let saved = self.saved[layout.index()]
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

    pub fn switch(&mut self, layout: Layout, window: &mut Window, cx: &mut App) {
        if layout == self.current {
            return;
        }
        self.saved[self.current.index()] = Some(self.area.read(cx).dump(cx));
        self.install(layout, window, cx);
        self.dirty = Some(std::time::Instant::now());
    }

    /// Put the current layout back the way it ships.
    pub fn reset(&mut self, window: &mut Window, cx: &mut App) {
        self.saved[self.current.index()] = None;
        let current = self.current;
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
        self.saved[self.current.index()] = Some(self.area.read(cx).dump(cx));
        let Some(file) = &self.file else {
            return;
        };
        let map: serde_json::Map<String, serde_json::Value> = Layout::ALL
            .into_iter()
            .filter_map(|layout| {
                let state = self.saved[layout.index()].as_ref()?;
                Some((layout.key().to_owned(), serde_json::to_value(state).ok()?))
            })
            .collect();
        let text = serde_json::to_string_pretty(&map).unwrap_or_default();
        if let Err(error) = std::fs::write(file, text) {
            tracing::warn!(
                "cannot save the editor layout to {}: {error}",
                file.display()
            );
        }
    }
}

fn read(file: &std::path::Path) -> [Option<DockAreaState>; 3] {
    let mut saved: [Option<DockAreaState>; 3] = Default::default();
    let Ok(text) = std::fs::read_to_string(file) else {
        return saved;
    };
    let Ok(map) = serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(&text) else {
        tracing::warn!(
            "ignoring the editor layout in {}: it does not parse",
            file.display()
        );
        return saved;
    };
    for layout in Layout::ALL {
        saved[layout.index()] = map
            .get(layout.key())
            .and_then(|value| serde_json::from_value(value.clone()).ok());
    }
    saved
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
struct Skin(Rc<DockSkin>);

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
        Rc::new(Groups(self.0.tab_group_renderer()))
    }
}

/// The skin's tab groups, with every panel on a tab of its own — so a panel
/// alone in its group closes from its tab's × like every other, as Unity
/// draws a lone window — except the viewport, which needs no name over it.
struct Groups(Rc<dyn gpui_kit::component::dock::TabGroupRenderer>);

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
        self.0.render_tab_bar(group, window, cx)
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
