//! The hub's look: the editor's palette, so stepping from the launcher into a
//! project changes the window and nothing else.
//!
//! A copy of `orrin-editor`'s `theme.rs` rather than a shared crate, because
//! the two are separate binaries and a crate for twelve colours costs more to
//! keep than to copy. The one difference is `background`: the editor's is
//! transparent so its viewport shows through, and the hub has no viewport, so
//! its window paints [`chrome`] edge to edge.
//!
//! Colour is kept for state: the accent for the thing to do and for
//! selection, green and red for an outcome, amber for a star.

use std::borrow::Cow;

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
/// What floats over the window: menus, dialogs.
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

pub const TEXT_SIZE: Pixels = px(12.5);
/// Bundled rather than named from the system, because the hub runs on three
/// systems and no monospace family is on all of them.
pub const MONO: &str = "JetBrains Mono";

pub fn apply(cx: &mut App) {
    let mono: &'static [u8] = include_bytes!("../../core/assets/fonts/JetBrainsMono-Regular.ttf");
    if let Err(error) = cx.text_system().add_fonts(vec![Cow::Borrowed(mono)]) {
        eprintln!("orrin-hub: the bundled monospace font did not load: {error}");
    }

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
        c.background = chrome();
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

        c.title_bar = chrome();
        c.title_bar_border = transparent;

        c.scrollbar = transparent;
        c.scrollbar_thumb = hsla(rgba(0xffffff1f));
        c.scrollbar_thumb_hover = hsla(rgba(0xffffff33));
        c.switch = pressed();
        c.switch_thumb = text();
        c.progress_bar = accent();
        c.link = accent();
        c.link_hover = c.primary_hover;
        c.link_active = c.primary_active;

        c.success = success();
        c.warning = warning();
        c.danger = danger();
        c.info = accent();
    });
}
