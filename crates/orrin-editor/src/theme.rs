//! The editor's one look: a dark, quiet palette, and gpui-component's tokens
//! derived from it.
//!
//! A palette is a handful of named colours and nothing else: four greys for
//! surfaces, three for text, one hairline, one accent, and the status hues.
//! Every token gpui-component reads is set from those, so a component the
//! editor has not styled yet still looks like the editor rather than like the
//! library's default.
//!
//! `background` is transparent on purpose. The window's root surface paints
//! it edge to edge, and the engine's frame is underneath that surface; panels
//! paint [`surface`] themselves, so only the viewport shows through.

use gpui_kit::assets::IconName;
use gpui_kit::component::theme::{Theme, ThemeMode};
use gpui_kit::{App, Hsla, Pixels, Rgba, px, rgb, rgba};

fn hsla(color: Rgba) -> Hsla {
    color.into()
}

/// The window behind the panels: the title strip and the gaps between them.
pub fn chrome() -> Hsla {
    hsla(rgb(0x0f1012))
}
/// A panel.
pub fn surface() -> Hsla {
    hsla(rgb(0x151619))
}
/// Something raised off a panel: a field, a hovered row, a pressed button.
pub fn raised() -> Hsla {
    hsla(rgb(0x1d1f23))
}
/// A held control, or a row the pointer is pressing.
pub fn pressed() -> Hsla {
    hsla(rgb(0x25282d))
}
/// What floats over the window: menus, the palette, dialogs.
pub fn popover() -> Hsla {
    hsla(rgb(0x1a1c1f))
}
/// The one line between regions.
pub fn hairline() -> Hsla {
    hsla(rgb(0x222428))
}
pub fn text() -> Hsla {
    hsla(rgb(0xe3e5e8))
}
/// Labels, secondary values.
pub fn muted() -> Hsla {
    hsla(rgb(0x8b8f97))
}
/// Hints and disabled text.
pub fn faint() -> Hsla {
    hsla(rgb(0x5b5f67))
}
pub fn accent() -> Hsla {
    hsla(rgb(0x5b8cff))
}
/// What floats over the scene — the viewport's toolbars: the panels' raised
/// surface, a little translucent, so it reads as part of the editor rather than
/// a hole in the picture.
pub fn overlay() -> Hsla {
    hsla(rgb(0x1d1f23)).opacity(0.9)
}
/// Unity's prefab blue, for an instance and everything in it.
pub fn prefab() -> Hsla {
    hsla(rgb(0x7cb7ff))
}
/// The selection's fill: the accent, quietly.
pub fn selection() -> Hsla {
    hsla(rgba(0x5b8cff2e))
}
pub fn success() -> Hsla {
    hsla(rgb(0x5fb55a))
}
pub fn warning() -> Hsla {
    hsla(rgb(0xe8b34a))
}
pub fn danger() -> Hsla {
    hsla(rgb(0xff7b72))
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
        c.primary_hover = hsla(rgb(0x6f9bff));
        c.primary_active = hsla(rgb(0x4c7de8));
        c.primary_foreground = hsla(rgb(0x0b0c0e));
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

/// One icon and one tint per kind of entity, on the icon and nowhere else: a
/// row's text stays neutral, so a tree of a thousand lights does not read as a
/// warning.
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
