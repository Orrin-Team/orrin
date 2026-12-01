//! The log, as Unity's Console draws it: one row a message, newest at the
//! foot, and the selected message whole underneath with every frame of its
//! stack a link into the script it names.
//!
//! Collapse folds identical messages of one level into the first of them with
//! a count, so a script that throws every frame is one row rather than a
//! screenful. Pause on error pauses a playing game the frame an error is
//! logged, as Unity's Error Pause does; it is the workspace's frame that
//! notices, because a log line can arrive while this panel is not drawn.
//!
//! Clear carries Unity's dropdown: Clear on Play, on by default as Unity has
//! it, and Clear on Recompile, which here is a script reload landing. Both are
//! the workspace frame's to act on, for the same reason as Pause on error.
//!
//! Each line carries the time it arrived, stamped by the workspace's frame as
//! it notices it — within a frame of when it was logged, and without the
//! engine's log keeping a clock it has no other use for.
//!
//! The list follows new lines while it is scrolled to the foot and stays put
//! once it is scrolled up to read something. The workspace redraws it when a
//! line arrives, which it learns by comparing the buffer's next line number
//! against the one this panel last showed.

use std::collections::HashMap;
use std::path::PathBuf;

use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::menu::{DropdownMenu as _, PopupMenuItem};
use gpui_kit::component::resizable::{resizable_panel, v_resizable};
use gpui_kit::component::{Selectable, Sizable, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, AppContext as _, Context, FontWeight, InteractiveElement, IntoElement,
    ParentElement, SharedString, StatefulInteractiveElement, Styled, UniformListScrollHandle,
    Window, div, px, uniform_list,
};
use orrin_core::scene::{LogBuffer, LogEntry, LogLevel};

use crate::theme;
use crate::workspace::Workspace;

pub struct Console {
    /// Which levels are listed, by `LogLevel as usize`.
    shown: [bool; 5],
    /// The rows listed: a buffer index and how many identical lines it
    /// stands for, rebuilt each render.
    rows: Vec<(usize, usize)>,
    /// The buffer's next line number when it was last drawn.
    pub seen: u64,
    scroll: UniformListScrollHandle,
    collapse: bool,
    pub pause_on_error: bool,
    pub clear_on_play: bool,
    pub clear_on_reload: bool,
    /// The selected line, by its number in the buffer, which survives lines
    /// arriving and leaving.
    selected: Option<u64>,
    search: Option<gpui_kit::Entity<InputState>>,
    /// When each line held arrived, by its number in the buffer.
    stamps: std::collections::VecDeque<(u64, chrono::DateTime<chrono::Local>)>,
}

impl Default for Console {
    fn default() -> Self {
        Self {
            shown: [false, false, true, true, true],
            rows: Vec::new(),
            seen: 0,
            scroll: UniformListScrollHandle::new(),
            collapse: true,
            pause_on_error: false,
            clear_on_play: true,
            clear_on_reload: false,
            selected: None,
            search: None,
            stamps: std::collections::VecDeque::new(),
        }
    }
}

impl Console {
    /// Stamp the lines that arrived since the last frame with the time now,
    /// keeping no more stamps than the buffer keeps lines.
    pub fn stamp(&mut self, log: &LogBuffer) {
        let from = self.stamps.back().map_or(0, |(number, _)| number + 1);
        let now = chrono::Local::now();
        for (number, _) in log.since(from) {
            self.stamps.push_back((number, now));
        }
        let first = log.next_number() - log.len() as u64;
        while self
            .stamps
            .front()
            .is_some_and(|(number, _)| *number < first)
        {
            self.stamps.pop_front();
        }
    }

    fn stamp_of(&self, number: u64) -> Option<SharedString> {
        let at = self
            .stamps
            .binary_search_by_key(&number, |(held, _)| *held)
            .ok()?;
        Some(self.stamps[at].1.format("%H:%M:%S").to_string().into())
    }
}

fn tint(level: LogLevel) -> gpui_kit::Hsla {
    match level {
        LogLevel::Error => theme::danger(),
        LogLevel::Warning => theme::warning(),
        LogLevel::Info => theme::muted(),
        LogLevel::Debug | LogLevel::Trace => theme::faint(),
    }
}

/// A frame of a .NET stack trace that names a file: `at T.M() in /a/b.cs:line 42`.
fn frame_source(line: &str) -> Option<(PathBuf, u32)> {
    let (_, place) = line.rsplit_once(" in ")?;
    let (file, number) = place.rsplit_once(":line ")?;
    Some((PathBuf::from(file.trim()), number.trim().parse().ok()?))
}

impl Console {
    /// Empty the log for a fresh start, as Clear on Play and Clear on
    /// Recompile do.
    pub fn clear(&mut self, log: &mut LogBuffer) {
        log.clear();
        self.selected = None;
    }
}

pub fn render(
    workspace: &mut Workspace,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let search = workspace
        .console
        .search
        .get_or_insert_with(|| {
            let field = cx.new(|cx| InputState::new(window, cx).placeholder("Search"));
            cx.subscribe(&field, |_, _, event: &InputEvent, cx| {
                if matches!(event, InputEvent::Change) {
                    cx.notify();
                }
            })
            .detach();
            field
        })
        .clone();
    let query = search.read(cx).value().trim().to_lowercase();

    let log = workspace.runtime.world.resource::<LogBuffer>();
    let console = &mut workspace.console;
    let grew = log.next_number() != console.seen;
    console.seen = log.next_number();
    console.rows.clear();
    let mut first_of: HashMap<(usize, &str), usize> = HashMap::new();
    for (index, entry) in log.iter().enumerate() {
        if !console.shown[entry.level as usize]
            || (!query.is_empty() && !entry.message.to_lowercase().contains(&query))
        {
            continue;
        }
        if console.collapse {
            if let Some(&row) = first_of.get(&(entry.level as usize, entry.message.as_str())) {
                console.rows[row].1 += 1;
                continue;
            }
            first_of.insert(
                (entry.level as usize, entry.message.as_str()),
                console.rows.len(),
            );
        }
        console.rows.push((index, 1));
    }
    let first_number = log.next_number() - log.len() as u64;
    let selected = console
        .selected
        .and_then(|number| number.checked_sub(first_number))
        .and_then(|index| log.iter().nth(index as usize))
        .map(|entry| Shown {
            message: entry.message.clone(),
            source: entry.source.to_string(),
            line: entry.line,
        });
    let counts = [LogLevel::Error, LogLevel::Warning, LogLevel::Info]
        .map(|level| log.iter().filter(|entry| entry.level == level).count());
    drop(log);
    if grew && let Some(last) = console.rows.len().checked_sub(1) {
        console
            .scroll
            .scroll_to_item(last, gpui_kit::ScrollStrategy::Bottom);
    }

    // Toggles look like what they are.
    let switch = |id: &'static str,
                  label: &'static str,
                  icon: gpui_kit::assets::IconName,
                  tip: &'static str,
                  on: bool,
                  flip: fn(&mut Console)| {
        let button = Button::new(id).label(label).icon(icon).small().tooltip(tip);
        // Filled while on, so the state reads without hovering.
        let button = if on {
            button.primary()
        } else {
            button.outline()
        };
        button.on_click(cx.listener(move |this, _, _, cx| {
            flip(&mut this.console);
            cx.notify();
        }))
    };
    let level = |id: &'static str, level: LogLevel, count: usize, shown: bool| {
        Button::new(id)
            .child(
                h_flex()
                    .gap_1()
                    .items_center()
                    .child(div().size(px(6.)).rounded_full().bg(tint(level)))
                    .child(SharedString::from(count.to_string())),
            )
            .ghost()
            .xsmall()
            .selected(shown)
            .tooltip(match level {
                LogLevel::Error => "Errors",
                LogLevel::Warning => "Warnings",
                _ => "Messages",
            })
            .on_click(cx.listener(move |this, _, _, cx| {
                let shown = &mut this.console.shown[level as usize];
                *shown = !*shown;
                // Info stands for the quieter levels too.
                if level == LogLevel::Info {
                    this.console.shown[LogLevel::Debug as usize] = *shown;
                }
                cx.notify();
            }))
    };
    let console = &workspace.console;
    let shown = console.shown;
    let header = h_flex()
        .h(px(34.))
        .flex_none()
        .px_2()
        .gap_1()
        .items_center()
        .child({
            let weak = cx.entity().downgrade();
            let (on_play, on_reload) = (console.clear_on_play, console.clear_on_reload);
            Button::new("clear-when")
                .icon(gpui_kit::assets::IconName::ChevronDown)
                .ghost()
                .small()
                .tooltip("When to clear by itself")
                .dropdown_menu(move |menu, _, _| {
                    let flip = |label: &'static str, on: bool, f: fn(&mut Console)| {
                        let weak = weak.clone();
                        PopupMenuItem::new(label)
                            .checked(on)
                            .on_click(move |_, _, cx| {
                                let _ = weak.update(cx, |this, cx| {
                                    f(&mut this.console);
                                    cx.notify();
                                });
                            })
                    };
                    menu.item(flip("Clear on play", on_play, |c| {
                        c.clear_on_play = !c.clear_on_play
                    }))
                    .item(flip("Clear on script reload", on_reload, |c| {
                        c.clear_on_reload = !c.clear_on_reload
                    }))
                })
        })
        .child(
            Button::new("clear")
                .label("Clear")
                .icon(gpui_kit::assets::IconName::Trash)
                .outline()
                .small()
                .on_click(cx.listener(|this, _, _, cx| {
                    this.runtime.world.resource_mut::<LogBuffer>().clear();
                    this.console.selected = None;
                    cx.notify();
                })),
        )
        .child(switch(
            "collapse",
            "Collapse",
            gpui_kit::assets::IconName::ListCollapse,
            "Fold repeats of one message into one row with a count",
            console.collapse,
            |console| console.collapse = !console.collapse,
        ))
        .child(switch(
            "pause-on-error",
            "Pause on error",
            gpui_kit::assets::IconName::CirclePause,
            "Pause the game the frame an error is logged",
            console.pause_on_error,
            |console| console.pause_on_error = !console.pause_on_error,
        ))
        .child(div().flex_1())
        .child(
            div()
                .w(px(180.))
                .child(Input::new(&search).xsmall().cleanable(true)),
        )
        .child(level(
            "errors",
            LogLevel::Error,
            counts[0],
            shown[LogLevel::Error as usize],
        ))
        .child(level(
            "warnings",
            LogLevel::Warning,
            counts[1],
            shown[LogLevel::Warning as usize],
        ))
        .child(level(
            "info",
            LogLevel::Info,
            counts[2],
            shown[LogLevel::Info as usize],
        ));

    let count = console.rows.len();
    let scroll = console.scroll.clone();
    let selected_number = console.selected;
    let list =
        v_flex()
            .size_full()
            .child(
                uniform_list(
                    "console",
                    count,
                    cx.processor(move |this, range: std::ops::Range<usize>, _window, cx| {
                        let log = this.runtime.world.resource::<LogBuffer>();
                        let first = log.next_number() - log.len() as u64;
                        let mut rows = Vec::with_capacity(range.len());
                        for ix in range {
                            let Some(&(index, repeats)) = this.console.rows.get(ix) else {
                                continue;
                            };
                            let Some(entry) = log.iter().nth(index) else {
                                continue;
                            };
                            let number = first + index as u64;
                            let stamp = this.console.stamp_of(number);
                            rows.push(line(
                                ix,
                                number,
                                entry,
                                repeats,
                                selected_number == Some(number),
                                stamp,
                                cx,
                            ));
                        }
                        rows
                    }),
                )
                .track_scroll(&scroll)
                .flex_1(),
            )
            .when(count == 0, |this| {
                this.child(div().px_3().pb_3().text_color(theme::faint()).child(
                    if query.is_empty() {
                        "Nothing logged at these levels"
                    } else {
                        "No message matches the search"
                    },
                ))
            });
    let body = match selected {
        // Unity's split: the list, and under it the message whole, each
        // taking what the divider gives it.
        Some(entry) => v_resizable("console-split")
            .child(resizable_panel().child(list))
            .child(
                resizable_panel()
                    .size(px(96.))
                    .size_range(px(48.)..px(480.))
                    .child(detail(&entry, cx)),
            )
            .into_any_element(),
        None => list.into_any_element(),
    };
    v_flex()
        .size_full()
        .child(header)
        .child(div().flex_1().min_h_0().child(body))
        .into_any_element()
}

fn line(
    ix: usize,
    number: u64,
    entry: &LogEntry,
    repeats: usize,
    selected: bool,
    stamp: Option<SharedString>,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let first = entry.message.lines().next().unwrap_or_default().to_owned();
    let level = entry.level;
    h_flex()
        .id(("log", ix))
        .w_full()
        .h(theme::ROW)
        .px_3()
        .gap_2()
        .items_center()
        .when(selected, |this| this.bg(theme::selection()))
        .when(!selected, |this| {
            this.hover(|this| this.bg(theme::raised()))
        })
        .on_click(cx.listener(move |this, _, _, cx| {
            this.console.selected = (this.console.selected != Some(number)).then_some(number);
            cx.notify();
        }))
        .child(
            div()
                .w(px(56.))
                .flex_none()
                .font_family(theme::MONO)
                .text_size(px(11.))
                .text_color(theme::faint())
                .children(stamp),
        )
        .child(
            div()
                .size(px(6.))
                .flex_none()
                .rounded_full()
                .bg(tint(level)),
        )
        .child(
            div()
                .flex_1()
                .min_w_0()
                .truncate()
                .text_color(if level >= LogLevel::Warning {
                    tint(level)
                } else {
                    theme::text()
                })
                .child(SharedString::from(first)),
        )
        .when(repeats > 1, |this| {
            this.child(
                div()
                    .flex_none()
                    .px_1p5()
                    .rounded(px(8.))
                    .bg(theme::raised())
                    .text_size(px(11.))
                    .font_family(theme::MONO)
                    .text_color(theme::muted())
                    .child(SharedString::from(repeats.to_string())),
            )
        })
        .into_any_element()
}

/// The selected line, copied out of the buffer the render borrowed.
struct Shown {
    message: String,
    source: String,
    line: u32,
}

/// The selected message whole, its source and each stack frame that names a
/// file as a link that opens it at that line.
fn detail(entry: &Shown, cx: &mut Context<Workspace>) -> AnyElement {
    let mut lines = Vec::new();
    let origin = (!entry.source.is_empty()).then(|| {
        if entry.line > 0 {
            format!("{}:{}", entry.source, entry.line)
        } else {
            entry.source.to_string()
        }
    });
    for (ix, text) in entry.message.lines().enumerate() {
        let element = match frame_source(text) {
            Some((file, number)) => div()
                .id(("frame", ix))
                .text_color(theme::accent())
                .cursor_pointer()
                .hover(|this| this.underline())
                .child(SharedString::from(text.to_owned()))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.session.state.request_open_source(file.clone(), number);
                    cx.notify();
                }))
                .into_any_element(),
            None => div()
                .text_color(if ix == 0 {
                    theme::text()
                } else {
                    theme::muted()
                })
                .child(SharedString::from(text.to_owned()))
                .into_any_element(),
        };
        lines.push(element);
    }
    div()
        .id("log-detail")
        .size_full()
        .border_t_1()
        .border_color(theme::hairline())
        .bg(theme::chrome())
        .overflow_y_scroll()
        .px_3()
        .py_2()
        .font_family(theme::MONO)
        .text_size(px(11.5))
        .child(
            v_flex()
                .gap_0p5()
                .children(origin.map(|origin| {
                    div()
                        .text_color(theme::faint())
                        .font_weight(FontWeight::MEDIUM)
                        .child(SharedString::from(origin))
                }))
                .children(lines),
        )
        .into_any_element()
}
