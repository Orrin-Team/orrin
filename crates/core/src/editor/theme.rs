//! The editor's whole look, in one place: nine base greys plus an accent, the
//! diagnostic hues, and the values derived from them.
//!
//! A *theme* is exactly those nine colours — everything else in [`Visuals`] is
//! derived from them, which is what keeps a user theme to ten lines of TOML
//! instead of a copy of egui's style tree.
//!
//! The token set is complete by design rather than by use — a `scripting`-less
//! build consumes fewer of them, and a token that exists only so panels stop
//! hand-rolling it is doing its job even when one build configuration doesn't
//! reach it.
#![allow(dead_code)]

use std::path::Path;

use egui::{Color32, CornerRadius, Stroke, Visuals};
use serde::{Deserialize, Serialize};

/// Saturated hue carries meaning here and nowhere else: a build state, a log
/// severity, a profiler lane. These are deliberately *not* part of a [`Theme`] —
/// green means a good build in every theme, and a palette that could recolour
/// them could break what they say.
pub const OK: Color32 = Color32::from_rgb(0x5F, 0xB5, 0x5A);
pub const PENDING: Color32 = Color32::from_rgb(0xE8, 0xB3, 0x4A);
pub const ERROR: Color32 = Color32::from_rgb(0xFF, 0x7B, 0x72);
pub const LOG_TRACE: Color32 = Color32::from_gray(95);
pub const LOG_DEBUG: Color32 = Color32::from_gray(138);
pub const LOG_INFO: Color32 = Color32::from_rgb(201, 203, 209);
pub const LOG_WARN: Color32 = PENDING;
pub const LOG_ERROR: Color32 = ERROR;
pub const CPU: Color32 = Color32::from_rgb(120, 200, 255);
pub const GPU: Color32 = Color32::from_rgb(255, 170, 80);

/// X, Y and Z, wherever an axis is drawn — a vector field's chips and the
/// gizmo's handles alike, so a red handle moves the red number. Owned by the
/// registry's inspector, which draws vectors for components the engine has
/// never heard of, and repeated here under the theme's name for the panels.
pub const AXIS: [Color32; 3] = orrin_registry::inspect::AXIS;

impl From<Color32> for super::flat::Colour {
    fn from(colour: Color32) -> Self {
        let [r, g, b, a] = colour.to_srgba_unmultiplied();
        Self::from_rgba_unmultiplied(r, g, b, a)
    }
}

/// One tint per kind of entity, on its icon and nowhere else: the row's text
/// stays neutral, so a tree of a thousand lights does not read as a warning.
pub const KIND_MESH: Color32 = Color32::from_rgb(0x7F, 0xA7, 0xE8);
pub const KIND_LIGHT: Color32 = Color32::from_rgb(0xE2, 0xB6, 0x55);
pub const KIND_CAMERA: Color32 = Color32::from_rgb(0x6C, 0xC4, 0xB8);
pub const KIND_SCRIPT: Color32 = Color32::from_rgb(0xB1, 0x93, 0xF0);
pub const KIND_UI: Color32 = Color32::from_rgb(0xE8, 0x8F, 0x9C);
pub const KIND_PHYSICS: Color32 = Color32::from_rgb(0x8C, 0xCB, 0x74);
pub const KIND_AUDIO: Color32 = Color32::from_rgb(0xF0, 0x9A, 0x5E);
/// The viewport's own two: a listener sits beside the speakers it hears, so
/// it takes a colour of its own rather than theirs, and an empty is the
/// gizmo's neutral.
pub const KIND_LISTENER: Color32 = Color32::from_rgb(0xD8, 0x8C, 0xEC);
pub const KIND_EMPTY: Color32 = Color32::from_rgb(220, 222, 228);
/// What belongs to a prefab instance, and what an instance overrides. A text
/// colour rather than an icon tint, so it reads alongside an entity's kind.
pub const PREFAB: Color32 = Color32::from_rgb(0x5E, 0xB8, 0xF2);
pub const GUIDE_60: Color32 = Color32::from_rgb(60, 120, 60);
pub const GUIDE_30: Color32 = Color32::from_rgb(130, 95, 40);

/// Zebra wash for list rows. Far weaker than the faint fill, which at this
/// density reads as two separate lists rather than one striped one. Premultiplied
/// so it darkens whatever surface it lands on, in any theme.
pub const ROW_BAND: Color32 = Color32::from_rgba_premultiplied(5, 5, 5, 5);

pub const BUILT_IN: &str = "orrin-dark";

/// One editor palette. Serialised as the `*.toml` a user drops in the
/// `themes/` beside their settings or in `<project>/.orrin/themes/`, so every
/// field is a plain `[r, g, b]` triple.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Theme {
    pub name: String,
    pub text: [u8; 3],
    pub panel: [u8; 3],
    pub window: [u8; 3],
    pub extreme: [u8; 3],
    pub faint: [u8; 3],
    pub widget: [u8; 3],
    pub widget_hover: [u8; 3],
    pub outline: [u8; 3],
    pub accent: [u8; 3],
}

impl Default for Theme {
    fn default() -> Self {
        Self {
            name: BUILT_IN.to_owned(),
            text: [213, 215, 220],
            panel: [20, 21, 25],
            window: [26, 27, 32],
            extreme: [15, 16, 19],
            faint: [24, 25, 30],
            widget: [31, 33, 38],
            widget_hover: [42, 44, 51],
            outline: [35, 37, 43],
            accent: [77, 141, 255],
        }
    }
}

fn rgb([r, g, b]: [u8; 3]) -> Color32 {
    Color32::from_rgb(r, g, b)
}

impl Theme {
    pub fn accent(&self) -> Color32 {
        rgb(self.accent)
    }

    /// Selected row / active tab.
    ///
    /// Opaque, and most of the way to the panel: a tint of the accent rather
    /// than the accent itself, which outshouted everything beside it.
    pub fn select_fill(&self) -> Color32 {
        rgb(self.panel).lerp_to_gamma(self.accent(), 0.32)
    }

    /// Pressed widget / held mode.
    pub fn widget_active(&self) -> Color32 {
        self.accent().linear_multiply(0.70)
    }

    /// Hover lifts in grey. The accent is kept for what is selected, focused
    /// or pressed; a blue ring on whatever the pointer crossed made every
    /// control look selected for an instant.
    pub fn hover_stroke(&self) -> Stroke {
        Stroke::new(
            1.0_f32,
            rgb(self.widget_hover).lerp_to_gamma(rgb(self.text), 0.18),
        )
    }

    /// The faint outline an idle control keeps, so an unchecked box or an
    /// empty field still has an edge against a surface of its own value.
    pub fn idle_stroke(&self) -> Stroke {
        Stroke::new(1.0_f32, rgb(self.widget_hover))
    }

    /// The menu and status bars: between the panel and the field wells, so the
    /// window's frame recedes behind the tools without reading as an input.
    /// Derived rather than a tenth theme colour, so every existing theme file
    /// still parses.
    pub fn bar_rgb(&self) -> [u8; 3] {
        let mix = |a: u8, b: u8| ((a as u16 + b as u16) / 2) as u8;
        [
            mix(self.panel[0], self.extreme[0]),
            mix(self.panel[1], self.extreme[1]),
            mix(self.panel[2], self.extreme[2]),
        ]
    }

    pub fn bar(&self) -> Color32 {
        rgb(self.bar_rgb())
    }

    pub fn visuals(&self) -> Visuals {
        // Dark as the base even for a light theme: every value this system cares
        // about is overridden below, and the leftovers (shadows, code hues) read
        // better dark than egui's light defaults do against these fills.
        let mut v = Visuals::dark();

        v.override_text_color = Some(rgb(self.text));
        v.panel_fill = rgb(self.panel);
        v.window_fill = rgb(self.window);
        v.window_stroke = Stroke::new(1.0_f32, FLOATING_EDGE);
        v.extreme_bg_color = rgb(self.extreme);
        v.faint_bg_color = rgb(self.faint);
        v.hyperlink_color = self.accent();

        v.window_corner_radius = CornerRadius::same(8);
        v.menu_corner_radius = CornerRadius::same(6);

        v.selection.bg_fill = self.select_fill();
        v.selection.stroke = Stroke::new(1.0_f32, self.accent());

        let radius = CornerRadius::same(5);

        // egui's per-state widget styling. Note `noninteractive` = panels/labels,
        // `inactive` = idle interactive controls (the two are easy to confuse).
        v.widgets.noninteractive.bg_fill = rgb(self.panel);
        v.widgets.noninteractive.weak_bg_fill = rgb(self.panel);
        // Every hairline inside a panel — separators, a well's edge, a section's
        // foot — at half the outline's step from the panel: there to divide,
        // not to be looked at.
        v.widgets.noninteractive.bg_stroke = Stroke::new(
            1.0_f32,
            rgb(self.panel).lerp_to_gamma(rgb(self.outline), 0.5),
        );
        v.widgets.noninteractive.corner_radius = radius;

        v.widgets.inactive.bg_fill = rgb(self.widget);
        v.widgets.inactive.weak_bg_fill = rgb(self.widget);
        v.widgets.inactive.bg_stroke = self.idle_stroke();
        v.widgets.inactive.corner_radius = radius;

        v.widgets.hovered.bg_fill = rgb(self.widget_hover);
        v.widgets.hovered.weak_bg_fill = rgb(self.widget_hover);
        v.widgets.hovered.bg_stroke = self.hover_stroke();
        v.widgets.hovered.corner_radius = radius;

        v.widgets.active.bg_fill = self.widget_active();
        v.widgets.active.weak_bg_fill = self.widget_active();
        v.widgets.active.bg_stroke = Stroke::new(1.0_f32, self.accent());
        v.widgets.active.corner_radius = radius;

        v.widgets.open.bg_fill = rgb(self.widget);
        v.widgets.open.weak_bg_fill = rgb(self.widget);
        v.widgets.open.corner_radius = radius;

        // The dark base emphasises text, and lifts a hovered or pressed
        // control's, towards white; on a light panel that is towards the
        // panel, so a light theme takes the same step towards black.
        if luma(rgb(self.text)) < luma(rgb(self.panel)) {
            let strong = rgb(self.text).lerp_to_gamma(Color32::BLACK, 0.6);
            v.widgets.hovered.fg_stroke.color = strong;
            v.widgets.active.fg_stroke.color = strong;
            v.widgets.open.fg_stroke.color = strong;
            v.widgets.inactive.fg_stroke.color = rgb(self.text);
            // A pressed control's dark text then needs a light press.
            let pressed = rgb(self.panel).lerp_to_gamma(self.accent(), 0.35);
            v.widgets.active.bg_fill = pressed;
            v.widgets.active.weak_bg_fill = pressed;
        }

        v
    }
}

fn luma(c: Color32) -> f32 {
    0.2126 * c.r() as f32 + 0.7152 * c.g() as f32 + 0.0722 * c.b() as f32
}

/// WCAG's contrast ratio between two opaque colours.
fn contrast(a: Color32, b: Color32) -> f32 {
    let linear = |c: Color32| {
        let channel = |v: u8| {
            let v = v as f32 / 255.0;
            if v <= 0.04045 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        };
        0.2126 * channel(c.r()) + 0.7152 * channel(c.g()) + 0.0722 * channel(c.b())
    };
    let (a, b) = (linear(a), linear(b));
    (a.max(b) + 0.05) / (a.min(b) + 0.05)
}

/// Every theme this session can switch between: the built-in first, then the
/// user's own, then whatever `<project>/.orrin/themes/` holds.
pub struct ThemeSet {
    themes: Vec<Theme>,
    active: usize,
}

impl Default for ThemeSet {
    fn default() -> Self {
        Self {
            themes: vec![Theme::default()],
            active: 0,
        }
    }
}

impl ThemeSet {
    /// Read `*.toml` themes from each of `dirs`, in filename order so two
    /// machines list them the same way. A theme that fails to parse is named on
    /// stderr and skipped — one bad file must not cost the user the rest of
    /// their set. A later directory's theme replaces an earlier one's of the
    /// same name, so the project's, read last, is the narrower scope that wins.
    pub fn load<P: AsRef<Path>>(dirs: impl IntoIterator<Item = P>) -> Self {
        let mut set = Self::default();
        for dir in dirs {
            set.load_dir(dir.as_ref());
        }
        set
    }

    fn load_dir(&mut self, dir: &Path) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        let mut paths: Vec<_> = entries
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "toml"))
            .collect();
        paths.sort();

        for path in paths {
            match std::fs::read_to_string(&path).map(|text| toml::from_str::<Theme>(&text)) {
                Ok(Ok(theme)) => match self.themes[1..]
                    .iter_mut()
                    .find(|loaded| loaded.name == theme.name)
                {
                    Some(loaded) => *loaded = theme,
                    None => self.themes.push(theme),
                },
                Ok(Err(e)) => tracing::warn!("{} is not a theme: {e}", path.display()),
                Err(e) => tracing::warn!("cannot read {}: {e}", path.display()),
            }
        }
    }

    pub fn active(&self) -> &Theme {
        &self.themes[self.active]
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.themes.iter().map(|theme| theme.name.as_str())
    }

    /// Selects by name, returning whether anything changed. A name that no
    /// longer exists (a theme file deleted since it was last chosen) leaves the
    /// current selection alone rather than resetting it.
    pub fn select(&mut self, name: &str) -> bool {
        match self.themes.iter().position(|theme| theme.name == name) {
            Some(index) if index != self.active => {
                self.active = index;
                true
            }
            _ => false,
        }
    }
}

/// Applies `theme` to every style variant, so it sticks regardless of the OS
/// preference.
pub fn apply(ctx: &egui::Context, theme: &Theme) {
    ctx.all_styles_mut(|style| {
        style.visuals = theme.visuals();
        style.spacing.item_spacing = egui::vec2(6.0, 4.0);
        style.spacing.button_padding = egui::vec2(8.0, 3.0);
        // Every control is one height, so a row of mixed widgets lines up and a
        // field is a comfortable target rather than egui's 18px default.
        style.spacing.interact_size.y = CONTROL_HEIGHT;
        // Bars float over the content, invisible until the pointer nears them
        // and thin when it does: a list that is not being scrolled should not
        // carry a track down its side.
        style.spacing.scroll = egui::style::ScrollStyle {
            bar_width: 6.0,
            ..egui::style::ScrollStyle::floating()
        };
        style.spacing.window_margin = egui::Margin::same(8);
        style.spacing.indent = INDENT;
        style.text_styles = text_styles();
        style.animation_time = COLLAPSE_SECONDS;
    });
}

/// The colours code is set in, one per [`Class`](super::glsl::Class).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Syntax {
    pub text: Color32,
    pub comment: Color32,
    pub keyword: Color32,
    pub kind: Color32,
    pub number: Color32,
    pub preprocessor: Color32,
    pub engine: Color32,
    pub param: Color32,
}

impl Syntax {
    /// Derived from the theme rather than added to it, so every theme file
    /// still parses and a user theme recolours code too. Plain text and
    /// comments are the theme's two text colours; the rest are the accent
    /// turned round the hue circle, held to one strength and pulled a quarter
    /// of the way to the text colour, so that no class outshouts the code and
    /// each reads on the field in a dark theme or a light one.
    pub fn of(visuals: &Visuals) -> Self {
        let text = visuals.text_color();
        let field = visuals.extreme_bg_color;
        let light = luma(text) < luma(field);
        let turned = |turn: f32| {
            let mut hsva = egui::ecolor::Hsva::from(visuals.selection.stroke.color);
            hsva.h = (hsva.h + turn).rem_euclid(1.0);
            hsva.s = hsva.s.clamp(0.4, 0.65);
            hsva.v = if light {
                hsva.v.min(0.55)
            } else {
                hsva.v.max(0.9)
            };
            // A hue that is pale at any strength (yellow on white) goes on
            // towards the text until it reads at WCAG AA.
            let mut colour = Color32::from(hsva).lerp_to_gamma(text, 0.25);
            let mut toward = 0.25;
            while contrast(colour, field) < 4.6 && toward < 1.0 {
                toward += 0.05;
                colour = Color32::from(hsva).lerp_to_gamma(text, toward);
            }
            colour
        };
        Self {
            text,
            comment: visuals.weak_text_color(),
            keyword: turned(0.0),
            kind: turned(-0.12),
            number: turned(0.46),
            preprocessor: turned(0.36),
            engine: turned(0.2),
            param: turned(-0.3),
        }
    }

    pub fn of_class(&self, class: super::glsl::Class) -> Color32 {
        use super::glsl::Class;
        match class {
            Class::Text => self.text,
            Class::Comment => self.comment,
            Class::Keyword => self.keyword,
            Class::Type => self.kind,
            Class::Number => self.number,
            Class::Preprocessor => self.preprocessor,
            Class::Engine => self.engine,
            Class::Param => self.param,
        }
    }
}

/// The rim of anything floating: a faint light line rather than a border drawn
/// around it.
pub const FLOATING_EDGE: Color32 = Color32::from_rgba_premultiplied(18, 18, 20, 18);

/// Disclosure triangles, and nothing else — hover, press and selection are
/// instant fill swaps, because a frame-accurate instrument must not lag the
/// pointer. egui's default is 83ms; the design system asks for 120.
const COLLAPSE_SECONDS: f32 = 0.120;

/// Disclosure bodies indent by this much.
const INDENT: f32 = 14.0;

/// The height of every button, field and toggle.
pub const CONTROL_HEIGHT: f32 = 22.0;

/// Four sizes, no more: weight and colour do the emphasis work, size never
/// does. Monospace sits a step below body because JetBrains Mono runs wider and
/// taller than the proportional face at the same nominal size.
fn text_styles() -> std::collections::BTreeMap<egui::TextStyle, egui::FontId> {
    use egui::{FontFamily::Monospace, FontFamily::Proportional, FontId, TextStyle};
    [
        (TextStyle::Small, FontId::new(10.5, Proportional)),
        (TextStyle::Body, FontId::new(12.5, Proportional)),
        (TextStyle::Button, FontId::new(12.5, Proportional)),
        (TextStyle::Monospace, FontId::new(11.5, Monospace)),
        (TextStyle::Heading, FontId::new(15.0, Proportional)),
    ]
    .into()
}

const MONO_FONT: &str = "JetBrainsMono";

/// Every figure, path and log line is set in JetBrains Mono (OFL, vendored
/// under `assets/fonts/`). Only the regular weight is embedded: the editor's
/// emphasis is colour, and each extra weight is another 270 KB parsed at start.
///
/// Placed first in the monospace family rather than replacing it, so a glyph
/// the face lacks still falls back to egui's own Hack and emoji fonts.
pub fn install_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    super::icons::add_font(&mut fonts);
    fonts.font_data.insert(
        MONO_FONT.to_owned(),
        std::sync::Arc::new(egui::FontData::from_static(include_bytes!(
            "../../assets/fonts/JetBrainsMono-Regular.ttf"
        ))),
    );
    fonts
        .families
        .entry(egui::FontFamily::Monospace)
        .or_default()
        .insert(0, MONO_FONT.to_owned());
    ctx.set_fonts(fonts);
}

#[cfg(test)]
mod tests {
    use super::*;

    const VOID: &str = r#"
name = "Void"
text = [220, 224, 230]
panel = [16, 16, 18]
window = [22, 22, 25]
extreme = [10, 10, 12]
faint = [28, 28, 32]
widget = [38, 38, 44]
widget_hover = [50, 50, 58]
outline = [44, 44, 50]
accent = [140, 120, 255]
"#;

    #[test]
    fn a_theme_is_ten_lines_of_toml() {
        let theme: Theme = toml::from_str(VOID).expect("parses");
        assert_eq!(theme.name, "Void");
        assert_eq!(theme.accent(), Color32::from_rgb(140, 120, 255));
    }

    const PAPER: &str = r#"
name = "Paper"
text = [36, 38, 44]
panel = [238, 239, 242]
window = [246, 246, 248]
extreme = [252, 252, 253]
faint = [230, 231, 235]
widget = [226, 228, 232]
widget_hover = [214, 216, 222]
outline = [206, 208, 214]
accent = [38, 104, 220]
"#;

    /// WCAG's contrast ratio, with a translucent colour first laid over `on`.
    fn contrast(colour: Color32, on: Color32) -> f32 {
        let over = |c: u8, b: u8| {
            let a = colour.a() as f32 / 255.0;
            c as f32 + b as f32 * (1.0 - a)
        };
        let lum = |r: f32, g: f32, b: f32| {
            let lin = |c: f32| {
                let c = c / 255.0;
                if c <= 0.04045 {
                    c / 12.92
                } else {
                    ((c + 0.055) / 1.055).powf(2.4)
                }
            };
            0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)
        };
        let a = lum(
            over(colour.r(), on.r()),
            over(colour.g(), on.g()),
            over(colour.b(), on.b()),
        );
        let b = lum(on.r() as f32, on.g() as f32, on.b() as f32);
        (a.max(b) + 0.05) / (a.min(b) + 0.05)
    }

    /// Every class of code reads on the code's field to WCAG AA in a dark
    /// theme and a light one; comments, which are meant to recede, to the
    /// large-text bar.
    #[test]
    fn code_colours_meet_contrast_in_either_theme() {
        let paper: Theme = toml::from_str(PAPER).unwrap();
        for theme in [Theme::default(), paper] {
            let v = theme.visuals();
            let field = v.extreme_bg_color;
            let syntax = Syntax::of(&v);
            for (name, colour) in [
                ("text", syntax.text),
                ("keyword", syntax.keyword),
                ("type", syntax.kind),
                ("number", syntax.number),
                ("preprocessor", syntax.preprocessor),
                ("engine", syntax.engine),
                ("param", syntax.param),
            ] {
                let ratio = contrast(colour, field);
                assert!(ratio >= 4.5, "{} {name} {colour:?}: {ratio}", theme.name);
            }
            let ratio = contrast(syntax.comment, field);
            assert!(ratio >= 3.0, "{} comment: {ratio}", theme.name);
        }
    }

    #[test]
    fn selecting_an_absent_theme_keeps_the_current_one() {
        let mut set = ThemeSet::default();
        assert!(!set.select("Nothing By That Name"));
        assert_eq!(set.active().name, BUILT_IN);
    }

    #[test]
    fn a_missing_themes_directory_still_gives_the_built_in() {
        let set = ThemeSet::load([std::path::Path::new("this/does/not/exist")]);
        assert_eq!(set.names().collect::<Vec<_>>(), [BUILT_IN]);
    }

    fn theme_file(dir: &std::path::Path, file: &str, name: &str, accent: [u8; 3]) {
        std::fs::create_dir_all(dir).unwrap();
        let theme = Theme {
            name: name.to_owned(),
            accent,
            ..Theme::default()
        };
        std::fs::write(dir.join(file), toml::to_string(&theme).unwrap()).unwrap();
    }

    /// The user's directory is read first and the project's second, and on a
    /// shared name the project's wins: the narrower scope decides, as an
    /// environment variable does over a setting.
    #[test]
    fn the_users_themes_and_the_projects_load_together_and_the_project_wins_a_clash() {
        let root = std::env::temp_dir().join(format!("orrin-theme-dirs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (user, project) = (root.join("user"), root.join("project"));
        theme_file(&user, "mine.toml", "Mine", [1, 1, 1]);
        theme_file(&user, "shared.toml", "Shared", [2, 2, 2]);
        theme_file(&project, "shared.toml", "Shared", [3, 3, 3]);
        theme_file(&project, "theirs.toml", "Theirs", [4, 4, 4]);

        let mut set = ThemeSet::load([&user, &project]);
        assert_eq!(
            set.names().collect::<Vec<_>>(),
            [BUILT_IN, "Mine", "Shared", "Theirs"]
        );
        assert!(set.select("Shared"));
        assert_eq!(set.active().accent, [3, 3, 3]);
        let _ = std::fs::remove_dir_all(&root);
    }
}
