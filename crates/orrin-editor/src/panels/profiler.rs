//! Where a frame's time goes, two ways, switched in the panel's bar.
//!
//! The timeline is Unreal Insights' and Tracy's: a strip of recent frames to
//! pick one from, then that frame's CPU scopes and GPU passes laid out in time,
//! nested by depth, so overlap, waits and the longest chain show rather than
//! only totals. Under it the scopes and passes by average cost, as Unity's
//! Profiler lists them. Until a frame is picked it follows the newest one the
//! GPU has reported on: GPU spans arrive a frame or more late, so the newest
//! frame of all would show an empty GPU lane.
//!
//! As in Insights, a ruler in milliseconds runs over the lanes, each span says
//! its name and length when the pointer rests on it, and the frame strip has a
//! line at a 60 Hz frame's budget.
//!
//! The monitors are Godot's: a card a number, each with its recent history, for
//! what is watched rather than investigated.
//!
//! The two lanes are each drawn from their own first span: the GPU's
//! timestamps are converted to the profiler's clock, but the GPU runs a frame
//! after the CPU recorded it, so a shared origin would push the GPU lane off
//! the end. They share a scale, so a pass and a scope of one length are one
//! width.
//!
//! It redraws every frame the panel is on show, as Unity's Profiler window
//! does, and alone: the frame redraws this panel and no other. Pause is
//! Unity's Record switched off — the engine's profiler stops recording, so the
//! timeline holds the frames it had, and the monitors hold what they showed. Timing every GPU pass is a switch because the timestamps
//! around each pass make adjacent passes drain in sequence: per-pass numbers
//! can each be right and sum to more than the frame (see
//! `profile::gpu_passes_enabled`).

use std::collections::VecDeque;

use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::{Selectable, Sizable, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, ClickEvent, Context, FontWeight, Hsla, InteractiveElement, IntoElement,
    ParentElement, SharedString, StatefulInteractiveElement, Styled, div, px, relative,
};
use orrin_core::profile::{Frame, Lane, Profiler, Row, Span};
use orrin_core::stats::FrameStats;

use crate::theme;
use crate::workspace::Workspace;

const STRIP: f32 = 36.;
const LANE_ROW: f32 = 17.;
/// The strip's ceiling: two 60 Hz frames, so a hitch shows without the
/// ordinary frames flattening into the floor.
const CEILING_MS: f32 = 33.3;
const ROWS: usize = 14;
/// Samples a monitor keeps of what the engine keeps no history of.
const KEPT: usize = 60;

#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum Mode {
    #[default]
    Timeline,
    Monitors,
}

#[derive(Default)]
pub struct ProfilerPanel {
    mode: Mode,
    /// The frame picked from the strip; `None` follows the newest.
    pinned: Option<u64>,
    entities: VecDeque<f32>,
    memory: VecDeque<f32>,
    /// When `entities` and `memory` last took a sample, so drawing every
    /// frame does not squeeze their history into a second.
    sampled: Option<std::time::Instant>,
    /// While paused, the summary and the monitors as pausing found them.
    frozen: Option<(String, Vec<Card>)>,
}

/// A monitor: its title, its value now and its recent history.
type Card = (&'static str, String, Vec<f32>);

impl ProfilerPanel {
    pub fn paused(&self) -> bool {
        self.frozen.is_some()
    }
}

fn keep(ring: &mut VecDeque<f32>, value: f32) {
    if ring.len() == KEPT {
        ring.pop_front();
    }
    ring.push_back(value);
}

pub fn render(workspace: &mut Workspace, cx: &mut Context<Workspace>) -> AnyElement {
    let world = &workspace.runtime.world;
    let entities = world.entities().count() as f32;
    let stats = world.resource::<FrameStats>();
    let memory = stats.memory_bytes() as f32 / 1_048_576.;
    let summary = format!(
        "{:.0} fps · cpu {:.2} ms · gpu {}",
        stats.fps(),
        stats.frame_ms(),
        stats
            .gpu_ms()
            .map_or_else(|| "—".to_owned(), |ms| format!("{ms:.2} ms"))
    );
    drop(stats);
    let panel = &mut workspace.profiler;
    let due = panel
        .sampled
        .is_none_or(|at| at.elapsed() >= std::time::Duration::from_millis(250));
    if due && panel.frozen.is_none() {
        panel.sampled = Some(std::time::Instant::now());
        keep(&mut panel.entities, entities);
        keep(&mut panel.memory, memory);
    }
    let summary = panel
        .frozen
        .as_ref()
        .map_or(summary, |(summary, _)| summary.clone());
    let paused = panel.frozen.is_some();
    let mode = panel.mode;
    let timing_passes = orrin_core::profile::gpu_passes_enabled();

    let tab = |id: &'static str, label: &'static str, of: Mode| {
        Button::new(id)
            .label(label)
            .ghost()
            .xsmall()
            .selected(mode == of)
            .on_click(cx.listener(move |this, _, _, cx| {
                this.profiler.mode = of;
                cx.notify();
            }))
    };
    let header = h_flex()
        .h(px(34.))
        .flex_none()
        .px_2()
        .gap_3()
        .items_center()
        .child(
            h_flex()
                .gap_0p5()
                .child(tab("mode-timeline", "Timeline", Mode::Timeline))
                .child(tab("mode-monitors", "Monitors", Mode::Monitors)),
        )
        .child(
            Button::new("profiler-pause")
                .label(if paused { "Resume" } else { "Pause" })
                .icon(if paused {
                    gpui_kit::assets::IconName::Play
                } else {
                    gpui_kit::assets::IconName::Pause
                })
                .small()
                .when(paused, |this| this.primary())
                .when(!paused, |this| this.outline())
                .tooltip(if paused {
                    "Record frames again"
                } else {
                    "Stop recording and hold what is shown"
                })
                .on_click(cx.listener(|this, _, _, cx| {
                    if this.profiler.frozen.take().is_none() {
                        let summary = summary_now(this);
                        let cards = cards(this);
                        this.profiler.frozen = Some((summary, cards));
                        orrin_core::profile::set_enabled(false);
                    } else {
                        orrin_core::profile::set_enabled(true);
                    }
                    cx.notify();
                })),
        )
        .child(div().flex_1())
        .child(
            div()
                .font_family(theme::MONO)
                .text_size(px(11.))
                .text_color(theme::muted())
                .child(summary),
        )
        .child(
            h_flex()
                .id("time-passes")
                .gap_1p5()
                .items_center()
                .text_color(theme::muted())
                .child(switch(timing_passes))
                .child("Time each GPU pass")
                .on_click(cx.listener(move |_, _: &ClickEvent, _, cx| {
                    orrin_core::profile::set_gpu_passes_enabled(!timing_passes);
                    cx.notify();
                })),
        );

    let body = match mode {
        Mode::Timeline => timeline(workspace, cx),
        Mode::Monitors => monitors(workspace),
    };
    v_flex()
        .size_full()
        .child(header)
        .child(body)
        .into_any_element()
}

fn timeline(workspace: &Workspace, cx: &mut Context<Workspace>) -> AnyElement {
    let profiler = workspace.runtime.world.resource::<Profiler>();
    let frames: Vec<(u64, f32)> = profiler
        .frames()
        .map(|frame| (frame.index, frame.root_ms(Lane::Cpu)))
        .collect();
    let shown = workspace
        .profiler
        .pinned
        .and_then(|index| profiler.frame(index))
        .or_else(|| profiler.frames().rev().find(|frame| !frame.gpu.is_empty()))
        .or_else(|| profiler.latest());
    let shown_index = shown.map(|frame| frame.index);
    let lanes = shown.map(lanes);
    let cpu = top(profiler.aggregate(Lane::Cpu));
    let gpu = top(profiler.aggregate(Lane::Gpu));
    drop(profiler);

    let pinned = workspace.profiler.pinned.is_some();
    let strip = h_flex()
        .h(px(STRIP))
        .w_full()
        .relative()
        .items_end()
        .gap(px(1.))
        .child(
            div()
                .absolute()
                .left_0()
                .right_0()
                .bottom(px(16.7 / CEILING_MS * STRIP))
                .h(px(1.))
                .bg(theme::hairline()),
        )
        .children(frames.into_iter().map(|(index, ms)| {
            let height = (ms / CEILING_MS).clamp(0.04, 1.) * STRIP;
            let picked = Some(index) == shown_index;
            div()
                .id(("frame", index as usize))
                .flex_1()
                .h(px(height))
                .cursor_pointer()
                .bg(if picked {
                    theme::accent()
                } else if ms > 16.7 {
                    theme::warning()
                } else {
                    theme::pressed()
                })
                .hover(|this| this.bg(theme::muted()))
                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                    this.profiler.pinned = (this.profiler.pinned != Some(index)).then_some(index);
                    cx.notify();
                }))
        }));
    let follow = h_flex()
        .h(px(20.))
        .gap_2()
        .items_center()
        .text_size(px(11.))
        .text_color(theme::faint())
        .child(SharedString::from(match shown_index {
            Some(index) => format!("Frame {index}"),
            None => "No frames yet".to_owned(),
        }))
        .child(if pinned {
            "picked — click it again to follow the newest"
        } else {
            "following the newest the GPU has reported"
        });

    v_flex()
        .id("timeline")
        .flex_1()
        .min_h_0()
        .overflow_y_scroll()
        .px_3()
        .pb_2()
        .gap_1()
        .child(strip)
        .child(follow)
        .children(lanes)
        .child(
            h_flex()
                .pt_2()
                .gap_6()
                .items_start()
                .child(table("CPU", cpu))
                .child(table("GPU", gpu)),
        )
        .into_any_element()
}

/// A frame's two lanes on one scale.
fn lanes(frame: &Frame) -> AnyElement {
    let extent = |spans: &[Span]| {
        let start = spans.iter().map(|span| span.start_ns).min()?;
        let end = spans.iter().map(|span| span.end_ns).max()?;
        Some((start, end.saturating_sub(start)))
    };
    let cpu = extent(&frame.cpu);
    let gpu = extent(&frame.gpu);
    let scale = cpu.map_or(0, |c| c.1).max(gpu.map_or(0, |g| g.1)).max(1) as f32;
    v_flex()
        .gap_1()
        .child(ruler(scale / 1.0e6))
        .child(lane(
            "CPU",
            &frame.cpu,
            cpu.map_or(0, |c| c.0),
            scale,
            theme::accent(),
        ))
        .child(lane(
            "GPU",
            &frame.gpu,
            gpu.map_or(0, |g| g.0),
            scale,
            theme::warning(),
        ))
        .into_any_element()
}

/// Ticks every round number of milliseconds across `span_ms`, Insights' ruler.
fn ruler(span_ms: f32) -> AnyElement {
    let step = [0.05f32, 0.1, 0.25, 0.5, 1., 2., 5., 10., 20., 50.]
        .into_iter()
        .find(|step| span_ms / step <= 8.)
        .unwrap_or(100.);
    let ticks = (span_ms / step).floor() as usize;
    h_flex()
        .w_full()
        .gap_2()
        .child(div().w(px(32.)).flex_none())
        .child(
            div()
                .flex_1()
                .h(px(14.))
                .relative()
                .border_b_1()
                .border_color(theme::hairline())
                .children((0..=ticks).map(|tick| {
                    let at = tick as f32 * step;
                    div()
                        .absolute()
                        .left(relative(at / span_ms))
                        .top_0()
                        .h_full()
                        .border_l_1()
                        .border_color(theme::hairline())
                        .pl(px(3.))
                        .text_size(px(9.5))
                        .font_family(theme::MONO)
                        .text_color(theme::faint())
                        .child(SharedString::from(if step < 1. {
                            format!("{at:.2}")
                        } else {
                            format!("{at:.0} ms")
                        }))
                })),
        )
        .into_any_element()
}

fn lane(title: &'static str, spans: &[Span], origin: u64, scale: f32, tint: Hsla) -> AnyElement {
    let depth = spans
        .iter()
        .map(|span| span.depth)
        .max()
        .map_or(0, |d| d + 1);
    let height = f32::from(depth.max(1)) * LANE_ROW;
    let blocks = spans.iter().enumerate().map(|(ix, span)| {
        let left = (span.start_ns.saturating_sub(origin)) as f32 / scale;
        let width = (span.end_ns.saturating_sub(span.start_ns)) as f32 / scale;
        let label = format!("{} {:.2}", span.name, span.duration_ms());
        let tip = format!("{} — {:.3} ms", span.name, span.duration_ms());
        div()
            .id((title, ix))
            .tooltip(move |window, cx| {
                gpui_kit::component::tooltip::Tooltip::new(tip.clone()).build(window, cx)
            })
            .absolute()
            .left(relative(left))
            .w(relative(width.max(0.002)))
            .top(px(f32::from(span.depth) * LANE_ROW))
            .h(px(LANE_ROW - 2.))
            .px_1()
            .rounded(px(2.))
            .overflow_hidden()
            .whitespace_nowrap()
            .bg(tint.opacity(0.18 + 0.12 * f32::from(span.depth.min(3))))
            .border_l_1()
            .border_color(tint)
            .text_size(px(10.5))
            .text_color(theme::text())
            .child(SharedString::from(label))
    });
    h_flex()
        .w_full()
        .gap_2()
        .items_start()
        .child(
            div()
                .w(px(32.))
                .flex_none()
                .text_size(px(11.))
                .font_weight(FontWeight::MEDIUM)
                .text_color(theme::faint())
                .child(title),
        )
        .child(
            div()
                .flex_1()
                .min_w_0()
                .h(px(height))
                .relative()
                .when(spans.is_empty(), |this| {
                    this.text_size(px(11.))
                        .text_color(theme::faint())
                        .child("Nothing recorded for this frame")
                })
                .children(blocks),
        )
        .into_any_element()
}

fn summary_now(workspace: &Workspace) -> String {
    let stats = workspace.runtime.world.resource::<FrameStats>();
    format!(
        "{:.0} fps · cpu {:.2} ms · gpu {}",
        stats.fps(),
        stats.frame_ms(),
        stats
            .gpu_ms()
            .map_or_else(|| "—".to_owned(), |ms| format!("{ms:.2} ms"))
    )
}

fn monitors(workspace: &Workspace) -> AnyElement {
    let cards = match &workspace.profiler.frozen {
        Some((_, frozen)) => frozen.clone(),
        None => cards(workspace),
    };
    div()
        .id("monitors")
        .flex_1()
        .min_h_0()
        .overflow_y_scroll()
        .px_3()
        .pb_3()
        .grid()
        .grid_cols(3)
        .gap_2()
        .children(
            cards
                .into_iter()
                .map(|(title, value, history)| card(title, value, history)),
        )
        .into_any_element()
}

fn cards(workspace: &Workspace) -> Vec<Card> {
    let stats = workspace.runtime.world.resource::<FrameStats>();
    let cpu: Vec<f32> = stats.history().iter().copied().collect();
    let fps: Vec<f32> = cpu.iter().map(|ms| 1000. / ms.max(0.01)).collect();
    let gpu: Vec<f32> = stats.gpu_history().iter().copied().collect();
    let vram = stats.vram_used().map(|used| used as f32 / 1_048_576.);
    let cards = vec![
        ("Frames a second", format!("{:.0}", stats.fps()), fps),
        ("CPU frame", format!("{:.2} ms", stats.frame_ms()), cpu),
        (
            "GPU frame",
            stats
                .gpu_ms()
                .map_or_else(|| "—".to_owned(), |ms| format!("{ms:.2} ms")),
            gpu,
        ),
        (
            "Entities",
            format!(
                "{}",
                workspace.profiler.entities.back().copied().unwrap_or(0.)
            ),
            workspace.profiler.entities.iter().copied().collect(),
        ),
        (
            "Memory",
            format!(
                "{:.0} MB",
                workspace.profiler.memory.back().copied().unwrap_or(0.)
            ),
            workspace.profiler.memory.iter().copied().collect(),
        ),
        (
            "Video memory",
            vram.map_or_else(|| "—".to_owned(), |mb| format!("{mb:.0} MB")),
            Vec::new(),
        ),
    ];
    drop(stats);
    cards
}

fn card(title: &'static str, value: String, history: Vec<f32>) -> AnyElement {
    let peak = history
        .iter()
        .copied()
        .fold(0f32, f32::max)
        .max(f32::EPSILON);
    v_flex()
        .p_2()
        .gap_1()
        .rounded(px(6.))
        .bg(theme::chrome())
        .child(
            div()
                .text_size(px(11.))
                .text_color(theme::faint())
                .child(title),
        )
        .child(
            div()
                .font_family(theme::MONO)
                .text_size(px(14.))
                .text_color(theme::text())
                .child(SharedString::from(value)),
        )
        .child(
            h_flex()
                .h(px(26.))
                .items_end()
                .gap(px(1.))
                .children(history.into_iter().map(move |sample| {
                    div()
                        .flex_1()
                        .h(px((sample / peak).clamp(0.04, 1.) * 26.))
                        .bg(theme::accent())
                        .opacity(0.6)
                })),
        )
        .into_any_element()
}

fn top(mut rows: Vec<Row>) -> Vec<Row> {
    rows.sort_by(|a, b| b.avg_ms.total_cmp(&a.avg_ms));
    rows.truncate(ROWS);
    rows
}

fn table(title: &'static str, rows: Vec<Row>) -> AnyElement {
    let empty = rows.is_empty();
    v_flex()
        .flex_1()
        .min_w_0()
        .child(
            h_flex()
                .h(theme::ROW)
                .text_color(theme::faint())
                .child(div().flex_1().font_weight(FontWeight::MEDIUM).child(title))
                .child(div().w(px(64.)).text_right().child("avg"))
                .child(div().w(px(64.)).text_right().child("max")),
        )
        .when(empty, |this| {
            this.child(div().text_color(theme::faint()).child("No spans yet"))
        })
        .children(rows.into_iter().map(|row| {
            h_flex()
                .h(px(20.))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .truncate()
                        .pl(px(f32::from(row.depth) * 10.))
                        .text_color(theme::text())
                        .child(SharedString::from(row.name)),
                )
                .child(ms(row.avg_ms))
                .child(ms(row.max_ms))
        }))
        .into_any_element()
}

fn ms(value: f32) -> impl IntoElement {
    div()
        .w(px(64.))
        .text_right()
        .font_family(theme::MONO)
        .text_size(px(11.))
        .text_color(theme::muted())
        .child(format!("{value:.2}"))
}

fn switch(on: bool) -> impl IntoElement {
    div()
        .w(px(26.))
        .h(px(15.))
        .p(px(2.))
        .rounded(px(8.))
        .bg(if on {
            theme::accent()
        } else {
            theme::pressed()
        })
        .flex()
        .when(on, |this| this.justify_end())
        .child(div().size(px(11.)).rounded(px(6.)).bg(theme::text()))
}
