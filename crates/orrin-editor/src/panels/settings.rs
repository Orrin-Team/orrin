//! Cmd+,: how this person likes Orrin, in every project, as a Preferences
//! window of its own — Unity's — rather than a dialog over the work, so it can
//! stay open beside the scene while a setting is tried.
//!
//! Each page is laid out for what it holds rather than drawn from the
//! settings' serialised shape: speeds carry their units, a choice among a few
//! is a row of them, and the slow ones say what they do. Every control writes
//! straight into `EditorState::settings`, which the session's settle applies
//! and keeps as it does every other change, so the window holds nothing of its
//! own but which page is open and its text fields. A search over the page
//! list keeps only the pages that hold a matching setting, as Unity's
//! Preferences search does, and opens the first of them. The keys are not
//! here, as they want an editor of their own.
//!
//! Appearance is the themes (`theme`): pick one by its swatches, edit any
//! colour by its hex — editing a built-in makes a copy, so it is never lost —
//! and import or export one as the file the themes folder holds. Plugins is a
//! page with nothing working on it yet, greyed out, holding the place of what
//! is coming.

use std::collections::HashMap;

use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::switch::Switch;
use gpui_kit::component::{Disableable, Selectable, Sizable, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, App, AppContext as _, Bounds, ClickEvent, Context, Entity, FocusHandle, Focusable,
    FontWeight, InteractiveElement, IntoElement, ParentElement, Render, SharedString,
    StatefulInteractiveElement, Styled, Subscription, TitlebarOptions, WeakEntity, Window,
    WindowBounds, WindowOptions, div, point, px, size,
};
use orrin_core::editor::settings::{
    AUTOSAVE_SECS, BOOST, Backend, ExternalEditor, FLY_SPEED, LogFloor, SCROLL_SPEED, SENSITIVITY,
    SWAPCHAIN_IMAGES, Settings, Validation,
};
use orrin_core::scene::VsyncMode;
use orrin_remote::permissions::{Capabilities, Preset};

use crate::theme;
use crate::workspace::Workspace;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Page {
    Appearance,
    Viewport,
    Saving,
    Display,
    Scripting,
    Blender,
    Agents,
    Startup,
    Plugins,
}

/// What each page holds, for the search: its settings' names and the words
/// someone looking for them would type.
fn words(page: Page) -> &'static [&'static str] {
    match page {
        Page::Appearance => &[
            "theme",
            "colour",
            "color",
            "dark",
            "catppuccin",
            "nord",
            "import",
            "export",
            "accent",
        ],
        Page::Plugins => &["plugin", "extension", "add-on"],
        Page::Viewport => &[
            "fly camera",
            "speed",
            "boost",
            "look sensitivity",
            "scroll",
            "mouse",
        ],
        Page::Saving => &["autosave", "every", "crash", "backup", "copy"],
        Page::Display => &[
            "sync",
            "vsync",
            "drawables",
            "present",
            "latency",
            "tearing",
        ],
        Page::Scripting => &[
            "open scripts in",
            "external editor",
            "vs code",
            "rider",
            "zed",
            "command",
            "reload",
            "rebuild",
        ],
        Page::Blender => &["blender", "executable", "live link", "port"],
        Page::Agents => &["remote", "agents", "mcp", "access", "permissions"],
        Page::Startup => &[
            "graphics",
            "backend",
            "metal",
            "vulkan",
            "worker threads",
            "validation",
            "log level",
            "restart",
        ],
    }
}

const PAGES: [(Page, &str); 9] = [
    (Page::Appearance, "Appearance"),
    (Page::Viewport, "Viewport"),
    (Page::Saving, "Saving"),
    (Page::Display, "Display"),
    (Page::Scripting, "Scripting"),
    (Page::Blender, "Blender"),
    (Page::Agents, "Agents"),
    (Page::Startup, "Startup"),
    (Page::Plugins, "Plugins"),
];

/// Open the Preferences window, or bring it forward if it is open.
pub fn open(workspace: &mut Workspace, cx: &mut Context<Workspace>) {
    open_on(workspace, None, cx);
}

/// Open Preferences on Agents, where the remote agents reach is set up.
pub fn open_agents(workspace: &mut Workspace, cx: &mut Context<Workspace>) {
    open_on(workspace, Some(Page::Agents), cx);
}

fn open_on(workspace: &mut Workspace, page: Option<Page>, cx: &mut Context<Workspace>) {
    if let Some(handle) = workspace
        .preferences
        .and_then(|handle| handle.downcast::<Preferences>())
        && handle
            .update(cx, |view, window, cx| {
                if let Some(page) = page {
                    view.page = page;
                    cx.notify();
                }
                window.activate_window()
            })
            .is_ok()
    {
        return;
    }
    let owner = cx.entity().downgrade();
    // After this update: the new window draws at once, and its first draw
    // reads the workspace that is being updated now.
    cx.defer(move |cx| {
        let bounds = Bounds::centered(None, size(px(760.), px(540.)), cx);
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            titlebar: Some(TitlebarOptions {
                title: Some("Preferences".into()),
                appears_transparent: true,
                traffic_light_position: Some(point(px(14.), px(12.))),
            }),
            window_min_size: Some(size(px(620.), px(420.))),
            ..Default::default()
        };
        let view_owner = owner.clone();
        let handle = gpui_kit::open_window(options, cx, move |window, cx| {
            cx.new(|cx| {
                let mut view = Preferences::new(view_owner, window, cx);
                if let Some(page) = page {
                    view.page = page;
                }
                view
            })
        })
        .ok()
        .map(|(handle, _)| handle);
        let _ = owner.update(cx, |this, _| this.preferences = handle);
    });
}

pub struct Preferences {
    workspace: WeakEntity<Workspace>,
    page: Page,
    fields: HashMap<&'static str, Entity<InputState>>,
    /// The Appearance page's fields — a hex for each colour and the theme's
    /// name — and the themes' version they show, after which they are made
    /// again from the theme now in use.
    theme_fields: HashMap<&'static str, Entity<InputState>>,
    theme_version: u64,
    search: Entity<InputState>,
    focus: FocusHandle,
    _observing: Option<Subscription>,
}

impl Preferences {
    fn new(workspace: WeakEntity<Workspace>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        // A setting changed anywhere — here, by the remote, by a reset — is
        // drawn here too.
        let observing = workspace
            .upgrade()
            .map(|entity| cx.observe(&entity, |_, _, cx| cx.notify()));
        let focus = cx.focus_handle();
        window.focus(&focus, cx);
        let search = cx.new(|cx| InputState::new(window, cx).placeholder("Search"));
        cx.subscribe(
            &search,
            |this: &mut Self, search, event: &InputEvent, cx| {
                if !matches!(event, InputEvent::Change) {
                    return;
                }
                let query = search.read(cx).value().trim().to_lowercase();
                if let Some(&(page, _)) = PAGES
                    .iter()
                    .find(|(page, title)| matches(*page, title, &query))
                {
                    this.page = page;
                }
                cx.notify();
            },
        )
        .detach();
        Self {
            workspace,
            page: Page::Viewport,
            fields: HashMap::new(),
            theme_fields: HashMap::new(),
            theme_version: u64::MAX,
            search,
            focus,
            _observing: observing,
        }
    }

    fn settings(&self, cx: &App) -> Option<Settings> {
        self.workspace
            .upgrade()
            .map(|entity| entity.read(cx).session.state.settings.clone())
    }

    /// A field kept across renders, made the first time it is drawn, which
    /// writes its text back through `apply` on Enter or when it loses the keys.
    fn field(
        &mut self,
        key: &'static str,
        initial: String,
        placeholder: &'static str,
        apply: fn(&mut Settings, String),
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Entity<InputState> {
        if let Some(field) = self.fields.get(key) {
            return field.clone();
        }
        let field = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder(placeholder)
                .default_value(initial)
        });
        let workspace = self.workspace.clone();
        cx.subscribe(&field, move |_, field, event: &InputEvent, cx| {
            if !matches!(event, InputEvent::PressEnter { .. } | InputEvent::Blur) {
                return;
            }
            let text = field.read(cx).value().trim().to_owned();
            let _ = workspace.update(cx, |this, cx| {
                apply(&mut this.session.state.settings, text);
                cx.notify();
            });
        })
        .detach();
        self.fields.insert(key, field.clone());
        field
    }
}

fn matches(page: Page, title: &str, query: &str) -> bool {
    query.is_empty()
        || title.to_lowercase().contains(query)
        || words(page).iter().any(|word| word.contains(query))
}

impl Focusable for Preferences {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

/// Change the settings the window shows, through the workspace that owns them.
fn change(workspace: &WeakEntity<Workspace>, cx: &mut App, edit: impl FnOnce(&mut Settings)) {
    let _ = workspace.update(cx, |this, cx| {
        edit(&mut this.session.state.settings);
        cx.notify();
    });
}

impl Render for Preferences {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let Some(settings) = self.settings(cx) else {
            return div().into_any_element();
        };
        let page = self.page;
        let query = self.search.read(cx).value().trim().to_lowercase();
        let shown: Vec<(Page, &str)> = PAGES
            .iter()
            .copied()
            .filter(|(of, label)| matches(*of, label, &query))
            .collect();
        let nav = v_flex()
            .w(px(176.))
            .h_full()
            .flex_none()
            .pt(px(40.))
            .px_2()
            .gap_0p5()
            .bg(theme::chrome())
            .border_r_1()
            .border_color(theme::hairline())
            .child(
                div()
                    .pb_2()
                    .child(Input::new(&self.search).small().cleanable(true)),
            )
            .when(shown.is_empty(), |this| {
                this.child(
                    div()
                        .px_2()
                        .text_color(theme::faint())
                        .child("No setting matches"),
                )
            })
            .children(shown.into_iter().map(|(of, label)| {
                let active = of == page;
                let soon = of == Page::Plugins;
                div()
                    .id(label)
                    .h(px(28.))
                    .px_2()
                    .flex()
                    .items_center()
                    .rounded(px(5.))
                    .text_color(if active {
                        theme::text()
                    } else {
                        theme::muted()
                    })
                    .when(active, |this| this.bg(theme::raised()))
                    .when(!active, |this| this.hover(|this| this.bg(theme::raised())))
                    .when(soon && !active, |this| this.text_color(theme::faint()))
                    .child(div().flex_1().child(label))
                    .when(soon, |this| {
                        this.child(
                            div()
                                .text_size(px(11.))
                                .text_color(theme::faint())
                                .child("Soon"),
                        )
                    })
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.page = of;
                        cx.notify();
                    }))
            }));
        let workspace = self.workspace.clone();
        let body = match page {
            Page::Appearance => appearance(self, window, cx),
            Page::Plugins => plugins(),
            Page::Viewport => viewport(&settings, &workspace),
            Page::Saving => saving(&settings, &workspace),
            Page::Display => display(&settings, &workspace),
            Page::Scripting => scripting(self, &settings, window, cx),
            Page::Blender => blender(self, &settings, window, cx),
            Page::Agents => agents(&settings, &workspace),
            Page::Startup => startup(&settings, &workspace, cx),
        };
        let title = PAGES
            .iter()
            .find(|(of, _)| *of == page)
            .map_or("", |(_, label)| label);
        h_flex()
            .id("preferences")
            .key_context("Settings")
            .track_focus(&self.focus)
            .on_action(
                cx.listener(|_, _: &crate::commands::CloseSettings, window, _| {
                    window.remove_window();
                }),
            )
            .size_full()
            .items_start()
            .bg(theme::surface())
            .text_size(theme::TEXT_SIZE)
            .text_color(theme::text())
            .child(nav)
            .child(
                v_flex()
                    .id("preferences-page")
                    .flex_1()
                    .h_full()
                    .min_w_0()
                    .overflow_y_scroll()
                    .px_6()
                    .pt(px(40.))
                    .pb_6()
                    .gap_5()
                    .child(
                        div()
                            .text_size(px(18.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(title),
                    )
                    .children(body),
            )
            .into_any_element()
    }
}

/// A titled group of rows.
fn group(title: &'static str, rows: Vec<AnyElement>) -> AnyElement {
    v_flex()
        .gap_1()
        .child(
            div()
                .text_color(theme::muted())
                .font_weight(FontWeight::MEDIUM)
                .pb_1()
                .child(title),
        )
        .child(
            v_flex()
                .rounded(px(8.))
                .bg(theme::raised())
                .px_3()
                .py_1()
                .children(rows),
        )
        .into_any_element()
}

/// A setting: its name and what it does on the left, its control on the right.
fn row(label: &'static str, what: Option<&'static str>, control: impl IntoElement) -> AnyElement {
    h_flex()
        .min_h(px(48.))
        .py_2()
        .gap_4()
        .items_center()
        .child(
            v_flex()
                .flex_1()
                .min_w_0()
                .child(div().child(label))
                .children(what.map(|what| {
                    div()
                        .text_size(px(11.5))
                        .text_color(theme::faint())
                        .child(what)
                })),
        )
        .child(control)
        .into_any_element()
}

/// A number stepped by its buttons: added to by `step`, or multiplied by it
/// when `times`, which suits a range that spans orders of magnitude.
#[allow(clippy::too_many_arguments)]
fn stepper(
    id: &'static str,
    value: f32,
    shown: String,
    step: f32,
    times: bool,
    range: std::ops::RangeInclusive<f32>,
    workspace: &WeakEntity<Workspace>,
    set: fn(&mut Settings, f32),
) -> AnyElement {
    let nudge = |id: SharedString, up: bool| {
        let workspace = workspace.clone();
        let range = range.clone();
        Button::new(id)
            .label(if up { "+" } else { "−" })
            .outline()
            .small()
            .on_click(move |_, _, cx| {
                let next = match (times, up) {
                    (true, true) => value * step,
                    (true, false) => value / step,
                    (false, true) => value + step,
                    (false, false) => value - step,
                };
                let next = (next * 1000.).round() / 1000.;
                let next = next.clamp(*range.start(), *range.end());
                change(&workspace, cx, |settings| set(settings, next));
            })
    };
    h_flex()
        .gap_1()
        .items_center()
        .child(nudge(SharedString::from(format!("{id}-less")), false))
        .child(
            div()
                .min_w(px(84.))
                .text_center()
                .font_family(theme::MONO)
                .text_size(px(12.))
                .child(SharedString::from(shown)),
        )
        .child(nudge(SharedString::from(format!("{id}-more")), true))
        .into_any_element()
}

/// One of a few, as a row of them.
fn choice<T: PartialEq + Clone + 'static>(
    id: &'static str,
    current: &T,
    options: Vec<(T, &'static str)>,
    enabled: bool,
    workspace: &WeakEntity<Workspace>,
    set: fn(&mut Settings, T),
) -> AnyElement {
    // Full-size targets: these are picked with a pointer across a wide page.
    h_flex()
        .gap_1()
        .p(px(3.))
        .rounded(px(7.))
        .bg(theme::surface())
        .children(options.into_iter().enumerate().map(|(ix, (value, label))| {
            let workspace = workspace.clone();
            let selected = value == *current;
            Button::new(SharedString::from(format!("{id}-{ix}")))
                .label(label)
                .ghost()
                .selected(selected)
                .disabled(!enabled)
                .on_click(move |_, _, cx| {
                    let value = value.clone();
                    change(&workspace, cx, |settings| set(settings, value));
                })
        }))
        .into_any_element()
}

fn toggle(
    id: &'static str,
    on: bool,
    workspace: &WeakEntity<Workspace>,
    set: fn(&mut Settings, bool),
) -> AnyElement {
    let workspace = workspace.clone();
    Switch::new(id)
        .checked(on)
        .small()
        .on_click(move |checked, _, cx| {
            let checked = *checked;
            change(&workspace, cx, |settings| set(settings, checked));
        })
        .into_any_element()
}

fn viewport(settings: &Settings, workspace: &WeakEntity<Workspace>) -> Vec<AnyElement> {
    let fly = &settings.viewport;
    vec![group(
        "Fly camera",
        vec![
            row(
                "Speed",
                Some("While the right button is held"),
                stepper(
                    "fly-speed",
                    fly.fly_speed,
                    format!("{:.2} m/s", fly.fly_speed),
                    1.25,
                    true,
                    FLY_SPEED,
                    workspace,
                    |s, v| s.viewport.fly_speed = v,
                ),
            ),
            row(
                "Boost",
                Some("What holding Shift multiplies the speed by"),
                stepper(
                    "boost",
                    fly.boost,
                    format!("× {:.1}", fly.boost),
                    0.5,
                    false,
                    BOOST,
                    workspace,
                    |s, v| s.viewport.boost = v,
                ),
            ),
            row(
                "Look sensitivity",
                None,
                stepper(
                    "sensitivity",
                    fly.sensitivity,
                    format!("× {:.1}", fly.sensitivity),
                    0.1,
                    false,
                    SENSITIVITY,
                    workspace,
                    |s, v| s.viewport.sensitivity = v,
                ),
            ),
            row(
                "Scroll",
                Some("How far a notch moves the camera 10 m from what it orbits"),
                stepper(
                    "scroll",
                    fly.scroll_speed,
                    format!("{:.2} m", fly.scroll_speed),
                    1.25,
                    true,
                    SCROLL_SPEED,
                    workspace,
                    |s, v| s.viewport.scroll_speed = v,
                ),
            ),
        ],
    )]
}

fn saving(settings: &Settings, workspace: &WeakEntity<Workspace>) -> Vec<AnyElement> {
    let saving = &settings.saving;
    let interval = saving
        .autosave_interval_secs
        .clamp(*AUTOSAVE_SECS.start(), *AUTOSAVE_SECS.end());
    vec![group(
        "Autosave",
        vec![
            row(
                "Keep a copy of unsaved work",
                Some("Beside the scene, never over it; offered back after a crash"),
                toggle("autosave", saving.autosave, workspace, |s, on| {
                    s.saving.autosave = on
                }),
            ),
            row(
                "Every",
                None,
                choice(
                    "autosave-every",
                    &interval,
                    vec![
                        (30, "30 s"),
                        (60, "1 min"),
                        (120, "2 min"),
                        (300, "5 min"),
                        (600, "10 min"),
                    ],
                    saving.autosave,
                    workspace,
                    |s, secs| s.saving.autosave_interval_secs = secs,
                ),
            ),
        ],
    )]
}

fn display(settings: &Settings, workspace: &WeakEntity<Workspace>) -> Vec<AnyElement> {
    let display = &settings.display;
    let what = match display.vsync {
        VsyncMode::Fifo => "Capped to the display's refresh, never tearing",
        VsyncMode::FifoRelaxed => "Capped, but a late frame is shown at once rather than held",
        VsyncMode::Mailbox => "Uncapped and never tearing, where the platform has it",
        VsyncMode::Immediate => "Uncapped and may tear: what to measure a frame in",
    };
    vec![group(
        "Presentation",
        vec![
            row(
                "Sync",
                Some(what),
                choice(
                    "vsync",
                    &display.vsync,
                    vec![
                        (VsyncMode::Fifo, "Display"),
                        (VsyncMode::FifoRelaxed, "Relaxed"),
                        (VsyncMode::Mailbox, "Fast"),
                        (VsyncMode::Immediate, "Immediate"),
                    ],
                    true,
                    workspace,
                    |s, mode| s.display.vsync = mode,
                ),
            ),
            row(
                "Drawables",
                Some("More smooths uneven frames, at a frame more of latency"),
                choice(
                    "images",
                    &display
                        .images
                        .clamp(*SWAPCHAIN_IMAGES.start(), *SWAPCHAIN_IMAGES.end()),
                    vec![(2, "2"), (3, "3"), (4, "4")],
                    true,
                    workspace,
                    |s, n| s.display.images = n,
                ),
            ),
        ],
    )]
}

fn scripting(
    view: &mut Preferences,
    settings: &Settings,
    window: &mut Window,
    cx: &mut Context<Preferences>,
) -> Vec<AnyElement> {
    let workspace = view.workspace.clone();
    let scripting = &settings.scripting;
    let custom = match &scripting.editor {
        ExternalEditor::Custom(command) => Some(command.clone()),
        _ => None,
    };
    let kind = match &scripting.editor {
        ExternalEditor::Auto => 0,
        ExternalEditor::VsCode => 1,
        ExternalEditor::Rider => 2,
        ExternalEditor::Zed => 3,
        ExternalEditor::Custom(_) => 4,
    };
    let mut rows = vec![row(
        "Open scripts in",
        Some("Where a console link and a double-clicked script go"),
        choice(
            "script-editor",
            &kind,
            vec![
                (0, "Automatic"),
                (1, "VS Code"),
                (2, "Rider"),
                (3, "Zed"),
                (4, "Custom"),
            ],
            true,
            &workspace,
            |s, kind| {
                s.scripting.editor = match kind {
                    1 => ExternalEditor::VsCode,
                    2 => ExternalEditor::Rider,
                    3 => ExternalEditor::Zed,
                    4 => ExternalEditor::Custom(String::new()),
                    _ => ExternalEditor::Auto,
                }
            },
        ),
    )];
    if let Some(command) = custom {
        let field = view.field(
            "editor-command",
            command,
            "code -g {file}:{line}",
            |s, text| s.scripting.editor = ExternalEditor::Custom(text),
            window,
            cx,
        );
        rows.push(row(
            "Command",
            Some("{file} and {line} are replaced; the file is added when nothing names it"),
            div().w(px(220.)).child(Input::new(&field).small()),
        ));
    }
    rows.push(row(
        "Reload after a successful rebuild",
        Some("A failed build changes nothing either way"),
        toggle(
            "reload-after-rebuild",
            scripting.reload_after_rebuild,
            &workspace,
            |s, on| s.scripting.reload_after_rebuild = on,
        ),
    ));
    vec![group("Scripts", rows)]
}

fn blender(
    view: &mut Preferences,
    settings: &Settings,
    window: &mut Window,
    cx: &mut Context<Preferences>,
) -> Vec<AnyElement> {
    let workspace = view.workspace.clone();
    let blender = &settings.blender;
    let path = view.field(
        "blender-path",
        blender
            .path
            .as_ref()
            .map(|path| path.display().to_string())
            .unwrap_or_default(),
        "Found automatically",
        |s, text| {
            s.blender.path = (!text.is_empty()).then(|| std::path::PathBuf::from(text));
        },
        window,
        cx,
    );
    vec![group(
        "Blender",
        vec![
            row(
                "Executable",
                Some("For .blend assets; ORRIN_BLENDER wins over this"),
                div().w(px(260.)).child(Input::new(&path).small()),
            ),
            row(
                "Live link",
                Some("Stream edits from Blender's add-on as you make them"),
                toggle("live-link", blender.live_link, &workspace, |s, on| {
                    s.blender.live_link = on
                }),
            ),
            row(
                "Port",
                Some("On 127.0.0.1; the add-on has to be told it"),
                stepper(
                    "port",
                    f32::from(blender.port),
                    blender.port.to_string(),
                    1.,
                    false,
                    1.0..=65535.0,
                    &workspace,
                    |s, v| s.blender.port = v as u16,
                ),
            ),
        ],
    )]
}

type CapabilityField = fn(&mut Capabilities) -> &mut bool;

const CAPABILITIES: [(&str, CapabilityField); 14] = [
    ("Read the scene", |c| &mut c.read_scene),
    ("Read the console", |c| &mut c.console),
    ("Take screenshots", |c| &mut c.screenshot),
    ("Read frame stats", |c| &mut c.frame_stats),
    ("Edit the scene", |c| &mut c.edit_scene),
    ("Play, pause and stop", |c| &mut c.play_control),
    ("Drive the game's input", |c| &mut c.game_input),
    ("Undo and redo", |c| &mut c.undo_redo),
    ("Change the selection", |c| &mut c.selection),
    ("Open and save scenes", |c| &mut c.scenes),
    ("Reload scripts", |c| &mut c.reload_scripts),
    ("Build scripts", |c| &mut c.build_scripts),
    ("Run tests", |c| &mut c.run_tests),
    ("Open the editor", |c| &mut c.open_editor),
];

fn agents(settings: &Settings, workspace: &WeakEntity<Workspace>) -> Vec<AnyElement> {
    let agents = &settings.agents;
    let preset = agents.allow.preset();
    let mut allow = agents.allow;
    let switches = CAPABILITIES
        .iter()
        .enumerate()
        .map(|(ix, (label, field))| {
            let on = *field(&mut allow);
            let workspace = workspace.clone();
            let field = *field;
            row(
                label,
                None,
                Switch::new(("capability", ix))
                    .checked(on)
                    .small()
                    .disabled(!agents.remote)
                    .on_click(move |checked, _, cx| {
                        let checked = *checked;
                        change(&workspace, cx, |s| *field(&mut s.agents.allow) = checked);
                    }),
            )
        })
        .collect();
    vec![
        group(
            "Remote",
            vec![
                row(
                    "Let agents reach this editor",
                    Some("Through orrin mcp, on this machine only"),
                    toggle("remote", agents.remote, workspace, |s, on| {
                        s.agents.remote = on
                    }),
                ),
                row(
                    "Access",
                    Some(if preset == Preset::Custom {
                        "Custom: the switches below match no preset"
                    } else {
                        "A preset sets every switch below"
                    }),
                    choice(
                        "access",
                        &preset,
                        vec![
                            (Preset::ReadOnly, "Read only"),
                            (Preset::EditScene, "Edit scene"),
                            (Preset::FullControl, "Full control"),
                        ],
                        agents.remote,
                        workspace,
                        |s, preset| s.agents.allow = Capabilities::of(preset),
                    ),
                ),
            ],
        ),
        group("What an agent may do", switches),
    ]
}

fn startup(
    settings: &Settings,
    workspace: &WeakEntity<Workspace>,
    cx: &mut Context<Preferences>,
) -> Vec<AnyElement> {
    let startup = &settings.startup;
    let waiting = workspace.upgrade().map_or(0, |entity| {
        let state = &entity.read(cx).session.state;
        startup.changes_from(&state.started_with, &state.environment)
    });
    let note = div()
        .text_color(if waiting > 0 {
            theme::warning()
        } else {
            theme::faint()
        })
        .child(if waiting > 0 {
            SharedString::from(format!(
                "{waiting} change{} will take effect the next time Orrin starts",
                if waiting == 1 { "" } else { "s" }
            ))
        } else {
            SharedString::from("These take effect the next time Orrin starts")
        })
        .into_any_element();
    let threads = startup.threads;
    vec![
        note,
        group(
            "Engine",
            vec![
                row(
                    "Graphics",
                    None,
                    choice(
                        "backend",
                        &startup.backend,
                        vec![
                            (Backend::Auto, "Automatic"),
                            (Backend::Metal, "Metal"),
                            (Backend::Vulkan, "Vulkan"),
                        ],
                        true,
                        workspace,
                        |s, backend| s.startup.backend = backend,
                    ),
                ),
                row(
                    "Worker threads",
                    Some("Automatic is one short of the machine, leaving the frame its own core"),
                    h_flex()
                        .gap_2()
                        .items_center()
                        .child(choice(
                            "threads-auto",
                            &threads.is_none(),
                            vec![(true, "Automatic"), (false, "Set")],
                            true,
                            workspace,
                            |s, auto| {
                                s.startup.threads = if auto {
                                    None
                                } else {
                                    Some(
                                        std::thread::available_parallelism()
                                            .map_or(4, |n| n.get() as u32)
                                            .saturating_sub(1)
                                            .max(1),
                                    )
                                }
                            },
                        ))
                        .children(threads.map(|count| {
                            stepper(
                                "threads",
                                count as f32,
                                count.to_string(),
                                1.,
                                false,
                                1.0..=256.0,
                                workspace,
                                |s, v| s.startup.threads = Some(v as u32),
                            )
                        })),
                ),
                row(
                    "Validation layers",
                    Some("Automatic is on in a debug build; slow, and only for Vulkan"),
                    choice(
                        "validation",
                        &startup.validation,
                        vec![
                            (Validation::Auto, "Automatic"),
                            (Validation::On, "On"),
                            (Validation::Off, "Off"),
                        ],
                        true,
                        workspace,
                        |s, v| s.startup.validation = v,
                    ),
                ),
                row(
                    "Log level",
                    None,
                    choice(
                        "log",
                        &startup.log,
                        vec![
                            (LogFloor::Default, "Default"),
                            (LogFloor::Trace, "Trace"),
                            (LogFloor::Debug, "Debug"),
                            (LogFloor::Info, "Info"),
                            (LogFloor::Warn, "Warn"),
                            (LogFloor::Error, "Error"),
                        ],
                        true,
                        workspace,
                        |s, v| s.startup.log = v,
                    ),
                ),
            ],
        ),
    ]
}

/// Tell the workspace the look changed: its panels are cached views, which
/// draw again only when what they follow says so.
fn restyle(workspace: &WeakEntity<Workspace>, cx: &mut App) {
    let _ = workspace.update(cx, |_, cx| cx.notify());
}

/// Appearance: the themes as cards to pick from, what can be done with the
/// one in use, and each of its colours by hex.
fn appearance(
    view: &mut Preferences,
    window: &mut Window,
    cx: &mut Context<Preferences>,
) -> Vec<AnyElement> {
    let (themes, current, version) =
        theme::with_library(|library| (library.themes.clone(), library.current, library.version));
    if view.theme_version != version {
        view.theme_fields.clear();
        view.theme_version = version;
    }
    let shown = themes[current].clone();
    let workspace = view.workspace.clone();

    let cards = h_flex()
        .flex_wrap()
        .gap_2()
        .children(themes.iter().enumerate().map(|(ix, def)| {
            let picked = ix == current;
            let workspace = workspace.clone();
            let swatch = |role: theme::Role| div().flex_1().h_full().bg(def.palette.get(role));
            v_flex()
                .id(("theme", ix))
                .w(px(180.))
                .p_1p5()
                .gap_1p5()
                .rounded(px(6.))
                .bg(theme::raised())
                .border_2()
                .border_color(if picked {
                    theme::accent()
                } else {
                    gpui_kit::transparent_black()
                })
                .cursor_pointer()
                .hover(|this| this.bg(theme::pressed()))
                .child(
                    h_flex()
                        .h(px(36.))
                        .rounded(px(4.))
                        .overflow_hidden()
                        .child(swatch(theme::Role::Chrome))
                        .child(swatch(theme::Role::Surface))
                        .child(swatch(theme::Role::Raised))
                        .child(swatch(theme::Role::Text))
                        .child(swatch(theme::Role::Accent))
                        .child(swatch(theme::Role::Success))
                        .child(swatch(theme::Role::Danger)),
                )
                .child(
                    h_flex()
                        .gap_1()
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .truncate()
                                .child(SharedString::from(def.name.clone())),
                        )
                        .when(def.builtin, |this| {
                            this.child(
                                div()
                                    .text_size(px(11.))
                                    .text_color(theme::faint())
                                    .child("Built-in"),
                            )
                        }),
                )
                .on_click(move |_, _, cx| {
                    theme::select(ix, cx);
                    restyle(&workspace, cx);
                })
        }));

    let name_field = if shown.builtin {
        None
    } else {
        Some(theme_field(
            view,
            "theme-name",
            shown.name.clone(),
            window,
            cx,
            {
                let workspace = workspace.clone();
                move |text, cx| {
                    theme::rename(current, &text, cx);
                    restyle(&workspace, cx);
                }
            },
        ))
    };
    let action =
        |id: &'static str, label: &'static str| Button::new(id).label(label).outline().small();
    let actions = h_flex()
        .gap_1()
        .flex_wrap()
        .child(action("theme-duplicate", "Duplicate").on_click({
            let workspace = workspace.clone();
            move |_, _, cx| {
                theme::duplicate(cx);
                restyle(&workspace, cx);
            }
        }))
        .child(
            action("theme-import", "Import…").on_click(cx.listener(|this, _, window, cx| {
                let picked = cx.prompt_for_paths(gpui_kit::PathPromptOptions {
                    files: true,
                    directories: false,
                    multiple: false,
                    prompt: Some("Import theme".into()),
                });
                let workspace = this.workspace.clone();
                cx.spawn_in(window, async move |_, cx| {
                    let Ok(Ok(Some(paths))) = picked.await else {
                        return;
                    };
                    let Some(path) = paths.into_iter().next() else {
                        return;
                    };
                    let _ = cx.update(|_, cx| {
                        match theme::import(&path, cx) {
                            Ok(name) => tracing::info!("imported the theme {name}"),
                            Err(error) => {
                                tracing::error!("cannot import {}: {error}", path.display())
                            }
                        }
                        restyle(&workspace, cx);
                    });
                })
                .detach();
            })),
        )
        .child(action("theme-export", "Export…").on_click(cx.listener({
            let name = shown.name.clone();
            move |_, _, window, cx| {
                let home = dirs_home();
                let picked = cx.prompt_for_new_path(&home, Some(&format!("{name}.json")));
                cx.spawn_in(window, async move |_, _| {
                    let Ok(Ok(Some(path))) = picked.await else {
                        return;
                    };
                    match theme::export(current, &path) {
                        Ok(()) => tracing::info!("exported the theme to {}", path.display()),
                        Err(error) => tracing::error!("cannot export the theme: {error}"),
                    }
                })
                .detach();
            }
        })))
        .child(action("theme-folder", "Show folder").on_click(|_, _, cx| {
            if let Some(folder) = theme::folder() {
                let _ = std::fs::create_dir_all(&folder);
                cx.reveal_path(&folder);
            }
        }))
        .child(div().flex_1())
        .child(
            Button::new("theme-delete")
                .label("Delete")
                .ghost()
                .small()
                .disabled(shown.builtin)
                .when(!shown.builtin, |this| this.text_color(theme::danger()))
                .on_click({
                    let workspace = workspace.clone();
                    move |_, _, cx| {
                        theme::delete(current, cx);
                        restyle(&workspace, cx);
                    }
                }),
        );

    let mut rows = vec![
        v_flex()
            .py_3()
            .gap_3()
            .child(cards)
            .child(actions)
            .into_any_element(),
        row(
            "Name",
            Some(if shown.builtin {
                "A built-in theme: changing a colour below makes your own copy to keep"
            } else {
                "Your theme, kept as a file in the themes folder"
            }),
            match name_field {
                Some(field) => div()
                    .w(px(200.))
                    .child(Input::new(&field).small())
                    .into_any_element(),
                None => div()
                    .text_color(theme::muted())
                    .child(SharedString::from(shown.name.clone()))
                    .into_any_element(),
            },
        ),
    ];
    for role in theme::Role::ALL {
        let colour = shown.palette.get(role);
        let field = theme_field(view, role.key(), theme::hex(colour), window, cx, {
            let workspace = workspace.clone();
            move |text, cx| {
                let Some(parsed) = theme::parse_hex(&text) else {
                    return;
                };
                if parsed
                    != theme::with_library(|library| {
                        library.themes[library.current].palette.get(role)
                    })
                {
                    theme::set_colour(role, parsed, cx);
                    restyle(&workspace, cx);
                }
            }
        });
        rows.push(row(
            role.label(),
            Some(role.what()),
            h_flex()
                .gap_2()
                .items_center()
                .child(
                    div()
                        .size(px(22.))
                        .rounded(px(4.))
                        .border_1()
                        .border_color(theme::hairline())
                        .bg(colour),
                )
                .child(
                    div()
                        .w(px(96.))
                        .font_family(theme::MONO)
                        .child(Input::new(&field).small()),
                ),
        ));
    }
    vec![group("Theme", rows)]
}

fn dirs_home() -> std::path::PathBuf {
    std::env::var_os("HOME")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("."))
}

/// A field of the Appearance page, made again whenever the themes change, so
/// it always shows the theme in use; `commit` takes its text on Enter or when
/// it loses the keys.
fn theme_field(
    view: &mut Preferences,
    key: &'static str,
    initial: String,
    window: &mut Window,
    cx: &mut Context<Preferences>,
    commit: impl Fn(String, &mut App) + 'static,
) -> Entity<InputState> {
    if let Some(field) = view.theme_fields.get(key) {
        return field.clone();
    }
    let field = cx.new(|cx| InputState::new(window, cx).default_value(initial));
    cx.subscribe(&field, move |_, field, event: &InputEvent, cx| {
        if matches!(event, InputEvent::PressEnter { .. } | InputEvent::Blur) {
            let text = field.read(cx).value().trim().to_owned();
            commit(text, cx);
        }
    })
    .detach();
    view.theme_fields.insert(key, field.clone());
    field
}

/// Plugins: nothing works here yet. The page holds the place of what is
/// coming, greyed out, so the shape is there to build into.
fn plugins() -> Vec<AnyElement> {
    let dim = |element: AnyElement| div().opacity(0.45).child(element).into_any_element();
    vec![
        div()
            .text_color(theme::muted())
            .child(
                "Plugins are coming: panels, importers and tools added to the editor, \
                 installed per project or for every project.",
            )
            .into_any_element(),
        dim(group(
            "Installed",
            vec![row(
                "No plugins installed",
                Some("What is installed will be listed here, each with its own switch"),
                Switch::new("plugins-none").checked(false).disabled(true),
            )],
        )),
        dim(group(
            "Get plugins",
            vec![
                row(
                    "Install from a folder",
                    Some("A plugin on disk, for one being written"),
                    Button::new("plugins-folder")
                        .label("Choose folder…")
                        .outline()
                        .small()
                        .disabled(true),
                ),
                row(
                    "Browse plugins",
                    Some("Plugins others have shared"),
                    Button::new("plugins-browse")
                        .label("Browse…")
                        .outline()
                        .small()
                        .disabled(true),
                ),
            ],
        )),
    ]
}
