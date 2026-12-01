//! The editor's look: a palette of a handful of named colours, and
//! gpui-component's tokens derived from it.
//!
//! A palette is four greys for surfaces, three for text, one hairline, one
//! accent, and the status hues — nothing else. Every token gpui-component
//! reads is set from those, so a component the editor has not styled yet
//! still looks like the editor rather than like the library's default.
//!
//! Which palette is a theme: a name and those colours. Three ship (Orrin Dark,
//! Catppuccin Mocha, Nord), and the user's own are one JSON file each in the
//! user folder's `themes/`, with the colours as hex, so a theme is shared by
//! sending its file and added by dropping one in or importing it — the way
//! VS Code and Zed treat theirs. Editing a built-in makes a copy to edit, so
//! the three stay what Reset would mean. Which one is in use is kept beside
//! the layouts, in `theme.json`.
//!
//! The palette is read per call from one the UI thread holds, so a change of
//! theme reaches every panel on its next draw without anything holding a
//! colour of its own.
//!
//! `background` is transparent on purpose. The window's root surface paints
//! it edge to edge, and the engine's frame is underneath that surface; panels
//! paint [`surface`] themselves, so only the viewport shows through.

use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};

use gpui_kit::assets::IconName;
use gpui_kit::component::theme::{Theme, ThemeMode};
use gpui_kit::{App, Hsla, Pixels, Rgba, px, rgb, rgba};

fn hsla(color: Rgba) -> Hsla {
    color.into()
}

/// One colour of a palette: its key in a theme file, its name, and what it
/// colours.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Role {
    Chrome,
    Surface,
    Raised,
    Pressed,
    Popover,
    Hairline,
    Text,
    Muted,
    Faint,
    Accent,
    Prefab,
    Success,
    Warning,
    Danger,
}

impl Role {
    pub const ALL: [Role; 14] = [
        Role::Chrome,
        Role::Surface,
        Role::Raised,
        Role::Pressed,
        Role::Popover,
        Role::Hairline,
        Role::Text,
        Role::Muted,
        Role::Faint,
        Role::Accent,
        Role::Prefab,
        Role::Success,
        Role::Warning,
        Role::Danger,
    ];

    pub fn key(self) -> &'static str {
        match self {
            Role::Chrome => "chrome",
            Role::Surface => "surface",
            Role::Raised => "raised",
            Role::Pressed => "pressed",
            Role::Popover => "popover",
            Role::Hairline => "hairline",
            Role::Text => "text",
            Role::Muted => "muted",
            Role::Faint => "faint",
            Role::Accent => "accent",
            Role::Prefab => "prefab",
            Role::Success => "success",
            Role::Warning => "warning",
            Role::Danger => "danger",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Role::Chrome => "Window",
            Role::Surface => "Panel",
            Role::Raised => "Raised",
            Role::Pressed => "Pressed",
            Role::Popover => "Menu",
            Role::Hairline => "Line",
            Role::Text => "Text",
            Role::Muted => "Secondary text",
            Role::Faint => "Hint",
            Role::Accent => "Accent",
            Role::Prefab => "Prefab",
            Role::Success => "Success",
            Role::Warning => "Warning",
            Role::Danger => "Error",
        }
    }

    pub fn what(self) -> &'static str {
        match self {
            Role::Chrome => "The title bar and the gaps between panels",
            Role::Surface => "Every panel's background",
            Role::Raised => "Fields, hovered rows, grouped settings",
            Role::Pressed => "A held button or a dragged field",
            Role::Popover => "Menus, the palette and pop-outs",
            Role::Hairline => "The lines between regions",
            Role::Text => "Names and values",
            Role::Muted => "Labels and secondary values",
            Role::Faint => "Hints and what is disabled",
            Role::Accent => "Selection, focus and the primary button",
            Role::Prefab => "A prefab instance in the scene tree",
            Role::Success => "A green build, an agent connected",
            Role::Warning => "Unsaved work, a slow frame",
            Role::Danger => "Errors and failed builds",
        }
    }
}

/// A theme's colours, by [`Role`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Palette([Rgba; 14]);

impl Palette {
    pub fn get(&self, role: Role) -> Rgba {
        self.0[role as usize]
    }

    pub fn set(&mut self, role: Role, colour: Rgba) {
        self.0[role as usize] = colour;
    }

    fn of(hex: [u32; 14]) -> Self {
        Self(hex.map(rgb))
    }
}

/// A named palette.
#[derive(Clone, PartialEq, Debug)]
pub struct ThemeDef {
    pub name: String,
    pub palette: Palette,
    /// One of the three that ship, which is never written or deleted.
    pub builtin: bool,
}

fn builtins() -> Vec<ThemeDef> {
    let def = |name: &str, hex| ThemeDef {
        name: name.to_owned(),
        palette: Palette::of(hex),
        builtin: true,
    };
    vec![
        def(
            "Orrin Dark",
            [
                0x0f1012, 0x151619, 0x1d1f23, 0x25282d, 0x1a1c1f, 0x222428, 0xe3e5e8, 0x8b8f97,
                0x5b5f67, 0x5b8cff, 0x7cb7ff, 0x5fb55a, 0xe8b34a, 0xff7b72,
            ],
        ),
        // Catppuccin's Mocha flavour: crust, base, surface 0 and 1, mantle,
        // text, overlay 2 and 0, mauve, sapphire, green, yellow, red.
        def(
            "Catppuccin Mocha",
            [
                0x11111b, 0x1e1e2e, 0x313244, 0x45475a, 0x181825, 0x2a2b3c, 0xcdd6f4, 0x9399b2,
                0x6c7086, 0xcba6f7, 0x74c7ec, 0xa6e3a1, 0xf9e2af, 0xf38ba8,
            ],
        ),
        // Nord's polar night, snow storm and frost, its aurora for status.
        def(
            "Nord",
            [
                0x272c36, 0x2e3440, 0x3b4252, 0x434c5e, 0x353b48, 0x3b4252, 0xeceff4, 0xa3acbb,
                0x616e88, 0x88c0d0, 0x81a1c1, 0xa3be8c, 0xebcb8b, 0xbf616a,
            ],
        ),
    ]
}

/// Every theme there is, which is in use, and where the user's are kept.
pub struct Library {
    pub themes: Vec<ThemeDef>,
    pub current: usize,
    dir: Option<PathBuf>,
    /// Bumped by every change, for a view that keeps fields of the colours.
    pub version: u64,
}

thread_local! {
    static PALETTE: Cell<Palette> = Cell::new(builtins()[0].palette);
    static LIBRARY: RefCell<Library> = RefCell::new(Library {
        themes: builtins(),
        current: 0,
        dir: None,
        version: 0,
    });
}

fn role(role: Role) -> Hsla {
    hsla(PALETTE.with(|palette| palette.get().get(role)))
}

/// The window behind the panels: the title strip and the gaps between them.
pub fn chrome() -> Hsla {
    role(Role::Chrome)
}
/// A panel.
pub fn surface() -> Hsla {
    role(Role::Surface)
}
/// Something raised off a panel: a field, a hovered row, a pressed button.
pub fn raised() -> Hsla {
    role(Role::Raised)
}
/// A held control, or a row the pointer is pressing.
pub fn pressed() -> Hsla {
    role(Role::Pressed)
}
/// What floats over the window: menus, the palette, dialogs.
pub fn popover() -> Hsla {
    role(Role::Popover)
}
/// The one line between regions.
pub fn hairline() -> Hsla {
    role(Role::Hairline)
}
pub fn text() -> Hsla {
    role(Role::Text)
}
/// Labels, secondary values.
pub fn muted() -> Hsla {
    role(Role::Muted)
}
/// Hints and disabled text.
pub fn faint() -> Hsla {
    role(Role::Faint)
}
pub fn accent() -> Hsla {
    role(Role::Accent)
}
/// What floats over the scene — the viewport's toolbars: the panels' raised
/// surface, a little translucent, so it reads as part of the editor rather than
/// a hole in the picture.
pub fn overlay() -> Hsla {
    raised().opacity(0.9)
}
/// Unity's prefab blue, for an instance and everything in it.
pub fn prefab() -> Hsla {
    role(Role::Prefab)
}
/// The selection's fill: the accent, quietly.
pub fn selection() -> Hsla {
    accent().opacity(0.18)
}
pub fn success() -> Hsla {
    role(Role::Success)
}
pub fn warning() -> Hsla {
    role(Role::Warning)
}
pub fn danger() -> Hsla {
    role(Role::Danger)
}

pub fn hex(colour: Rgba) -> String {
    let byte = |c: f32| (c.clamp(0., 1.) * 255.).round() as u8;
    format!(
        "#{:02x}{:02x}{:02x}",
        byte(colour.r),
        byte(colour.g),
        byte(colour.b)
    )
}

pub fn parse_hex(text: &str) -> Option<Rgba> {
    let digits = text.trim().trim_start_matches('#');
    let digits: String = match digits.len() {
        3 => digits.chars().flat_map(|c| [c, c]).collect(),
        6 => digits.to_owned(),
        _ => return None,
    };
    u32::from_str_radix(&digits, 16).ok().map(rgb)
}

fn to_json(theme: &ThemeDef) -> String {
    let colours: serde_json::Map<String, serde_json::Value> = Role::ALL
        .iter()
        .map(|role| (role.key().to_owned(), hex(theme.palette.get(*role)).into()))
        .collect();
    let value = serde_json::json!({ "name": theme.name, "colours": colours });
    serde_json::to_string_pretty(&value).unwrap_or_default()
}

/// A theme file, forgiving: a colour it leaves out or cannot parse is Orrin
/// Dark's, so a theme written for an older editor still opens.
fn from_json(text: &str) -> Result<ThemeDef, String> {
    let value: serde_json::Value = serde_json::from_str(text).map_err(|error| error.to_string())?;
    let name = value
        .get("name")
        .and_then(|name| name.as_str())
        .filter(|name| !name.trim().is_empty())
        .ok_or("it has no name")?
        .trim()
        .to_owned();
    let colours = value
        .get("colours")
        .or_else(|| value.get("colors"))
        .and_then(|colours| colours.as_object())
        .ok_or("it has no colours")?;
    let mut palette = builtins()[0].palette;
    for role in Role::ALL {
        if let Some(colour) = colours
            .get(role.key())
            .and_then(|colour| colour.as_str())
            .and_then(parse_hex)
        {
            palette.set(role, colour);
        }
    }
    Ok(ThemeDef {
        name,
        palette,
        builtin: false,
    })
}

/// A file name for a theme's name: what a person would type, kept to what
/// every file system takes.
fn file_name(name: &str) -> String {
    let stem: String = name
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    format!("{stem}.json")
}

/// Read the user's themes and which is in use, from the user folder; before
/// the first window, so it opens in them.
pub fn load(user_dir: Option<PathBuf>) {
    let mut themes = builtins();
    let dir = user_dir.as_ref().map(|dir| dir.join("themes"));
    if let Some(entries) = dir.as_deref().and_then(|dir| std::fs::read_dir(dir).ok()) {
        let mut paths: Vec<PathBuf> = entries
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
            .collect();
        paths.sort();
        for path in paths {
            match std::fs::read_to_string(&path)
                .map_err(|error| error.to_string())
                .and_then(|text| from_json(&text))
            {
                Ok(theme) if !themes.iter().any(|known| known.name == theme.name) => {
                    themes.push(theme)
                }
                Ok(_) => {}
                Err(error) => tracing::warn!("ignoring the theme {}: {error}", path.display()),
            }
        }
    }
    let chosen = user_dir
        .as_ref()
        .and_then(|dir| std::fs::read_to_string(dir.join("theme.json")).ok())
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .and_then(|value| Some(value.get("theme")?.as_str()?.to_owned()));
    let current = chosen
        .and_then(|name| themes.iter().position(|theme| theme.name == name))
        .unwrap_or(0);
    PALETTE.with(|palette| palette.set(themes[current].palette));
    LIBRARY.with(|library| {
        *library.borrow_mut() = Library {
            themes,
            current,
            dir,
            version: 0,
        }
    });
}

/// Read the themes, for the page that lists them.
pub fn with_library<R>(read: impl FnOnce(&Library) -> R) -> R {
    LIBRARY.with(|library| read(&library.borrow()))
}

/// Change the themes, then write what changed and put the one in use on
/// screen.
fn change<R>(cx: &mut App, edit: impl FnOnce(&mut Library) -> R) -> R {
    let result = LIBRARY.with(|library| {
        let mut library = library.borrow_mut();
        let result = edit(&mut library);
        library.version += 1;
        PALETTE.with(|palette| palette.set(library.themes[library.current].palette));
        result
    });
    apply(cx);
    cx.refresh_windows();
    result
}

impl Library {
    fn write(&self, ix: usize) {
        let (Some(dir), Some(theme)) = (&self.dir, self.themes.get(ix)) else {
            return;
        };
        if theme.builtin {
            return;
        }
        let written = std::fs::create_dir_all(dir)
            .and_then(|()| std::fs::write(dir.join(file_name(&theme.name)), to_json(theme)));
        if let Err(error) = written {
            tracing::warn!("cannot save the theme {}: {error}", theme.name);
        }
    }

    fn write_choice(&self) {
        let Some(home) = self.dir.as_deref().and_then(Path::parent) else {
            return;
        };
        let text = serde_json::json!({ "theme": self.themes[self.current].name }).to_string();
        if let Err(error) = std::fs::write(home.join("theme.json"), text) {
            tracing::warn!("cannot save which theme is in use: {error}");
        }
    }

    fn unique(&self, name: &str) -> String {
        let taken = |name: &str| self.themes.iter().any(|theme| theme.name == name);
        if !taken(name) {
            return name.to_owned();
        }
        (2..)
            .map(|n| format!("{name} {n}"))
            .find(|name| !taken(name))
            .unwrap_or_default()
    }

    /// A copy of theme `ix` to edit, which becomes the one in use.
    fn copy(&mut self, ix: usize) -> usize {
        let mut theme = self.themes[ix].clone();
        theme.name = self.unique(&format!("{} copy", theme.name));
        theme.builtin = false;
        self.themes.push(theme);
        self.current = self.themes.len() - 1;
        self.write(self.current);
        self.write_choice();
        self.current
    }
}

pub fn select(ix: usize, cx: &mut App) {
    change(cx, |library| {
        if ix < library.themes.len() {
            library.current = ix;
            library.write_choice();
        }
    });
}

/// Set one colour of the theme in use; a built-in is copied first, so the
/// edit lands on the user's own.
pub fn set_colour(role: Role, colour: Rgba, cx: &mut App) {
    change(cx, |library| {
        if library.themes[library.current].builtin {
            library.copy(library.current);
        }
        let current = library.current;
        library.themes[current].palette.set(role, colour);
        library.write(current);
    });
}

pub fn duplicate(cx: &mut App) {
    change(cx, |library| library.copy(library.current));
}

pub fn rename(ix: usize, name: &str, cx: &mut App) {
    change(cx, |library| {
        let name = name.trim();
        if name.is_empty() || library.themes.get(ix).is_none_or(|theme| theme.builtin) {
            return;
        }
        if library.themes[ix].name == name {
            return;
        }
        let name = library.unique(name);
        if let Some(dir) = &library.dir {
            let _ = std::fs::remove_file(dir.join(file_name(&library.themes[ix].name)));
        }
        library.themes[ix].name = name;
        library.write(ix);
        library.write_choice();
    });
}

/// Delete one of the user's themes, and its file; the theme in use falls
/// back to Orrin Dark if it was that one.
pub fn delete(ix: usize, cx: &mut App) {
    change(cx, |library| {
        if library.themes.get(ix).is_none_or(|theme| theme.builtin) {
            return;
        }
        if let Some(dir) = &library.dir {
            let _ = std::fs::remove_file(dir.join(file_name(&library.themes[ix].name)));
        }
        library.themes.remove(ix);
        if library.current == ix {
            library.current = 0;
        } else if library.current > ix {
            library.current -= 1;
        }
        library.write_choice();
    });
}

/// Write theme `ix` to `path`, the same file the themes folder holds.
pub fn export(ix: usize, path: &Path) -> Result<(), String> {
    let text = with_library(|library| library.themes.get(ix).map(to_json));
    let text = text.ok_or("no such theme")?;
    std::fs::write(path, text).map_err(|error| error.to_string())
}

/// Add the theme in `path` and put it in use; one whose name is taken is
/// added under a numbered name rather than replacing it.
pub fn import(path: &Path, cx: &mut App) -> Result<String, String> {
    let text = std::fs::read_to_string(path).map_err(|error| error.to_string())?;
    let mut theme = from_json(&text)?;
    Ok(change(cx, |library| {
        theme.name = library.unique(&theme.name);
        let name = theme.name.clone();
        library.themes.push(theme);
        library.current = library.themes.len() - 1;
        library.write(library.current);
        library.write_choice();
        name
    }))
}

/// Where the user's themes are kept, for Reveal.
pub fn folder() -> Option<PathBuf> {
    with_library(|library| library.dir.clone())
}

/// X, Y and Z: the gizmo's own three, so a red field moves along the red
/// handle.
pub fn axis(index: usize) -> Hsla {
    let [r, g, b, a] = orrin_core::editor::flat::AXIS[index.min(2)].to_array();
    hsla(gpui_kit::Rgba {
        r: f32::from(r) / 255.,
        g: f32::from(g) / 255.,
        b: f32::from(b) / 255.,
        a: f32::from(a) / 255.,
    })
}

/// One row of a list or tree, and the height of every control.
pub const ROW: Pixels = px(24.);
pub const TITLE_BAR: Pixels = px(38.);
pub const TEXT_SIZE: Pixels = px(12.5);
pub const MONO: &str = "Menlo";

pub fn apply(cx: &mut App) {
    Theme::change(ThemeMode::Dark, None, cx);
    Theme::update(cx, |theme| {
        theme.font_size = TEXT_SIZE;
        theme.mono_font_family = MONO.into();
        theme.mono_font_size = px(11.5);
        theme.radius = px(4.);
        theme.radius_lg = px(6.);
        theme.shadow = false;

        let transparent = Hsla::transparent_black();
        let c = &mut theme.colors;
        c.background = transparent;
        c.foreground = text();
        c.border = hairline();
        c.ring = accent();
        c.caret = accent();
        c.selection = selection();
        c.overlay = hsla(rgba(0x00000099));
        c.window_border = hairline();

        c.muted = raised();
        c.muted_foreground = muted();
        c.accent = raised();
        c.accent_foreground = text();
        c.primary = accent();
        let lit = accent();
        c.primary_hover = Hsla {
            l: (lit.l + 0.06).min(1.),
            ..lit
        };
        c.primary_active = Hsla {
            l: (lit.l - 0.06).max(0.),
            ..lit
        };
        c.primary_foreground = chrome();
        c.secondary = raised();
        c.secondary_hover = pressed();
        c.secondary_active = pressed();
        c.secondary_foreground = text();

        c.button = raised();
        c.button_hover = pressed();
        c.button_active = pressed();
        c.button_foreground = text();
        c.button_primary = accent();
        c.button_primary_hover = c.primary_hover;
        c.button_primary_active = c.primary_active;
        c.button_primary_foreground = c.primary_foreground;
        c.button_secondary = raised();
        c.button_secondary_hover = pressed();
        c.button_secondary_active = pressed();
        c.button_secondary_foreground = text();

        c.input = hairline();
        c.popover = popover();
        c.popover_foreground = text();

        c.list = surface();
        c.list_even = surface();
        c.list_head = surface();
        c.list_hover = raised();
        c.list_active = selection();
        c.list_active_border = transparent;
        c.table = surface();
        c.table_even = surface();
        c.table_head = surface();
        c.table_head_foreground = muted();
        c.table_hover = raised();
        c.table_active = selection();
        c.table_active_border = transparent;
        c.table_row_border = transparent;

        c.tab_bar = surface();
        c.tab = surface();
        c.tab_active = surface();
        c.tab_foreground = muted();
        c.tab_active_foreground = text();
        c.title_bar = chrome();
        c.title_bar_border = hairline();
        c.status_bar = chrome();
        c.status_bar_border = hairline();
        c.sidebar = surface();
        c.sidebar_border = hairline();
        c.sidebar_foreground = text();
        c.sidebar_accent = raised();
        c.sidebar_accent_foreground = text();

        c.scrollbar = transparent;
        c.scrollbar_thumb = hsla(rgba(0xffffff1f));
        c.scrollbar_thumb_hover = hsla(rgba(0xffffff33));
        c.slider_bar = accent();
        c.slider_thumb = text();
        c.switch = pressed();
        c.switch_thumb = text();
        c.progress_bar = accent();
        c.skeleton = raised();
        c.drag_border = accent();
        c.drop_target = selection();
        c.link = accent();
        c.link_hover = c.primary_hover;
        c.link_active = c.primary_active;

        c.success = success();
        c.warning = warning();
        c.danger = danger();
        c.info = accent();
    });
}

/// One colour per kind of thing, shared by the scene tree, the create menu
/// and Add component, so a light reads as a light wherever it is offered.
pub mod tint {
    use gpui_kit::{Hsla, rgb};

    pub fn mesh() -> Hsla {
        rgb(0x7fa7e8).into()
    }
    pub fn light() -> Hsla {
        rgb(0xe2b655).into()
    }
    pub fn camera() -> Hsla {
        rgb(0x6cc4b8).into()
    }
    pub fn script() -> Hsla {
        rgb(0xb193f0).into()
    }
    pub fn ui() -> Hsla {
        rgb(0xe88f9c).into()
    }
    pub fn physics() -> Hsla {
        rgb(0x8cc97a).into()
    }
    pub fn audio() -> Hsla {
        rgb(0xe89c5c).into()
    }
}

/// One icon and one tint per kind of entity, on the icon and nowhere else: a
/// row's text stays neutral, so a tree of a thousand lights does not read as a
/// warning.
pub fn kind(kind: orrin_core::editor::kind::Kind) -> (gpui_kit::assets::IconName, Hsla) {
    use gpui_kit::assets::IconName as I;
    use orrin_core::editor::kind::Kind as K;
    let (mesh, light, camera, script, ui) = (
        tint::mesh(),
        tint::light(),
        tint::camera(),
        tint::script(),
        tint::ui(),
    );
    match kind {
        K::Folder => (I::Folder, muted()),
        K::Group => (I::CircleDot, muted()),
        K::Mesh => (I::Box, mesh),
        K::Light => (I::Lightbulb, light),
        K::Sun => (I::Sun, light),
        K::Camera => (I::Video, camera),
        K::Script => (I::FileCode, script),
        K::Canvas => (I::LayoutTemplate, ui),
        K::UiElement => (I::Square, ui),
        K::Image => (I::Image, ui),
        K::Text => (I::Type, ui),
        K::Button => (I::MousePointerClick, ui),
        K::ScrollFrame => (I::ScrollText, ui),
    }
}

/// A component's icon, as the egui editor's catalogue gave each one: beside
/// its card's title and its row in Add component. A component this does not
/// know — a game's own — takes its group's.
pub fn component_icon(
    id: &orrin_registry::ComponentId,
    group: orrin_core::editor::catalog::Group,
) -> IconName {
    use orrin_core::editor::catalog::Group;
    use orrin_core::scene::registry as id;
    let known: &[(orrin_registry::ComponentId, IconName)] = &[
        (id::TRANSFORM, IconName::Move3d),
        (id::NAME, IconName::TextCursorInput),
        (id::TAG, IconName::Tag),
        (id::LOCKED, IconName::Lock),
        (id::FOLDER, IconName::Folder),
        (id::SPIN, IconName::RefreshCw),
        (id::MESH, IconName::Box),
        (id::MATERIAL, IconName::Palette),
        (id::LIGHT, IconName::Lightbulb),
        (id::MESH_LIGHTING, IconName::Lightbulb),
        (id::CAMERA, IconName::Video),
        (id::RENDER_SETTINGS, IconName::SlidersHorizontal),
        (id::ANIMATOR, IconName::PersonStanding),
        (id::BONE_ATTACHMENT, IconName::Bone),
        (id::COLLIDER, IconName::SquareDashed),
        (id::RIGID_BODY, IconName::Circle),
        (id::PHYSICS_SETTINGS, IconName::Globe),
        (id::AUDIO_SOURCE, IconName::Volume2),
        (id::AUDIO_LISTENER, IconName::Ear),
        (id::CANVAS, IconName::LayoutTemplate),
        (id::RECT_TRANSFORM, IconName::Scan),
        (id::IMAGE, IconName::Image),
        (id::TEXT, IconName::Type),
        (id::BUTTON, IconName::MousePointerClick),
        (id::GRADIENT, IconName::Blend),
        (id::CORNER, IconName::SquareRoundCorner),
        (id::STROKE, IconName::PenLine),
        (id::SHADOW, IconName::Layers),
        (id::SCROLL_FRAME, IconName::ScrollText),
    ];
    known
        .iter()
        .find(|(known, _)| known == id)
        .map(|(_, icon)| *icon)
        .unwrap_or(match group {
            Group::General => IconName::Square,
            Group::Rendering => IconName::Box,
            Group::Physics => IconName::SquareDashed,
            Group::Audio => IconName::Volume2,
            Group::Ui => IconName::LayoutTemplate,
            Group::Scripts => IconName::FileCode,
        })
}

/// A component's colour, by what it is: a light's is a light's in the tree
/// too. What has no colour of its own — a transform, a name — stays muted.
pub fn component_tint(
    id: &orrin_registry::ComponentId,
    group: orrin_core::editor::catalog::Group,
) -> Hsla {
    use orrin_core::editor::catalog::Group;
    use orrin_core::scene::registry as id;
    if [id::LIGHT, id::MESH_LIGHTING].contains(id) {
        return tint::light();
    }
    if *id == id::CAMERA {
        return tint::camera();
    }
    match group {
        Group::General => muted(),
        Group::Rendering => tint::mesh(),
        Group::Physics => tint::physics(),
        Group::Audio => tint::audio(),
        Group::Ui => tint::ui(),
        Group::Scripts => tint::script(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_theme_survives_its_file_and_a_file_missing_colours_still_opens() {
        let mut theme = builtins()[1].clone();
        theme.builtin = false;
        theme.name = "Mine".to_owned();
        assert_eq!(from_json(&to_json(&theme)), Ok(theme));

        let partial = from_json(r##"{"name": "Bare", "colors": {"accent": "#ff0000"}}"##).unwrap();
        assert_eq!(partial.palette.get(Role::Accent), rgb(0xff0000));
        assert_eq!(
            partial.palette.get(Role::Surface),
            builtins()[0].palette.get(Role::Surface)
        );
        assert!(from_json(r#"{"colours": {}}"#).is_err());
    }
}
