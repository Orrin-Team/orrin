//! The log: every line the engine, its scripts and the editor wrote, newest at
//! the foot, filtered by level.
//!
//! The list follows new lines while it is scrolled to the foot and stays put
//! once it is scrolled up to read something. The workspace redraws it when a
//! line arrives, which it learns by comparing the buffer's next line number
//! against the one this panel last showed.

use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::{Selectable, Sizable, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, Context, InteractiveElement, IntoElement, ParentElement, SharedString, Styled,
    UniformListScrollHandle, div, px, uniform_list,
};
use orrin_core::scene::{LogBuffer, LogLevel};

use crate::theme;
use crate::workspace::Workspace;

pub struct Console {
    /// Which levels are listed, by `LogLevel as usize`.
    shown: [bool; 5],
    /// The buffer's indices of the lines listed, rebuilt each render.
    rows: Vec<usize>,
    /// The buffer's next line number when it was last drawn.
    pub seen: u64,
    scroll: UniformListScrollHandle,
}

impl Default for Console {
    fn default() -> Self {
        Self {
            shown: [false, false, true, true, true],
            rows: Vec::new(),
            seen: 0,
            scroll: UniformListScrollHandle::new(),
        }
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

pub fn render(workspace: &mut Workspace, cx: &mut Context<Workspace>) -> AnyElement {
    let log = workspace.runtime.world.resource::<LogBuffer>();
    let console = &mut workspace.console;
    let grew = log.next_number() != console.seen;
    console.seen = log.next_number();
    console.rows.clear();
    console.rows.extend(
        log.iter()
            .enumerate()
            .filter(|(_, entry)| console.shown[entry.level as usize])
            .map(|(index, _)| index),
    );
    let errors = log.logged(LogLevel::Error);
    let warnings = log.logged(LogLevel::Warning);
    drop(log);
    if grew && let Some(last) = console.rows.len().checked_sub(1) {
        console
            .scroll
            .scroll_to_item(last, gpui_kit::ScrollStrategy::Bottom);
    }

    let filter = |id: &'static str, label: String, level: LogLevel, shown: bool| {
        Button::new(id)
            .label(label)
            .ghost()
            .xsmall()
            .selected(shown)
            .on_click(cx.listener(move |this, _, _, cx| {
                let shown = &mut this.console.shown[level as usize];
                *shown = !*shown;
                cx.notify();
            }))
    };
    let shown = console.shown;
    let header = h_flex()
        .h(px(34.))
        .flex_none()
        .px_3()
        .gap_1()
        .items_center()
        .child(
            div()
                .flex_1()
                .text_color(theme::muted())
                .font_weight(gpui_kit::FontWeight::MEDIUM)
                .child("Console"),
        )
        .child(filter(
            "errors",
            format!("Errors {errors}"),
            LogLevel::Error,
            shown[LogLevel::Error as usize],
        ))
        .child(filter(
            "warnings",
            format!("Warnings {warnings}"),
            LogLevel::Warning,
            shown[LogLevel::Warning as usize],
        ))
        .child(filter(
            "info",
            "Info".to_owned(),
            LogLevel::Info,
            shown[LogLevel::Info as usize],
        ))
        .child(filter(
            "debug",
            "Debug".to_owned(),
            LogLevel::Debug,
            shown[LogLevel::Debug as usize],
        ))
        .child(
            Button::new("clear")
                .icon(gpui_kit::assets::IconName::Trash)
                .ghost()
                .xsmall()
                .tooltip("Clear")
                .on_click(cx.listener(|this, _, _, cx| {
                    this.runtime.world.resource_mut::<LogBuffer>().clear();
                    cx.notify();
                })),
        );

    let count = console.rows.len();
    let scroll = console.scroll.clone();
    v_flex()
        .size_full()
        .child(header)
        .child(
            uniform_list(
                "console",
                count,
                cx.processor(|this, range: std::ops::Range<usize>, _window, _cx| {
                    let log = this.runtime.world.resource::<LogBuffer>();
                    let mut rows = Vec::with_capacity(range.len());
                    for ix in range {
                        let Some(&index) = this.console.rows.get(ix) else {
                            continue;
                        };
                        let Some(entry) = log.iter().nth(index) else {
                            continue;
                        };
                        rows.push(line(ix, entry.level, &entry.message));
                    }
                    rows
                }),
            )
            .track_scroll(&scroll)
            .flex_1(),
        )
        .when(count == 0, |this| {
            this.child(
                div()
                    .px_3()
                    .pb_3()
                    .text_color(theme::faint())
                    .child("Nothing logged at these levels"),
            )
        })
        .into_any_element()
}

fn line(ix: usize, level: LogLevel, message: &str) -> AnyElement {
    // One row a line: the rest of a multi-line message is a click away in a
    // later version, and a row of fixed height is what keeps the list virtual.
    let first = message.lines().next().unwrap_or_default().to_owned();
    h_flex()
        .id(("log", ix))
        .w_full()
        .h(theme::ROW)
        .px_3()
        .gap_2()
        .items_center()
        .hover(|this| this.bg(theme::raised()))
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
        .into_any_element()
}
