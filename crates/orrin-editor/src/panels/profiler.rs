//! Where a frame's time goes: the frame-time graph Godot's Monitors and
//! Unreal's `stat unit` lead with, then the CPU phases and GPU passes by their
//! average cost, as Unity's Profiler lists them under its graph.
//!
//! It redraws at the title bar's two ticks a second, so watching it costs the
//! frame nothing. Timing every GPU pass is a switch here, as in the egui
//! profiler, because the timestamps around each pass make adjacent passes
//! drain in sequence: per-pass numbers can each be right and sum to more than
//! the frame (see `profile::gpu_passes_enabled`).

use gpui_kit::component::{h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, ClickEvent, Context, FontWeight, InteractiveElement, IntoElement, ParentElement,
    SharedString, StatefulInteractiveElement, Styled, div, px,
};
use orrin_core::profile::{Lane, Profiler, Row};
use orrin_core::stats::FrameStats;

use crate::theme;
use crate::workspace::Workspace;

const GRAPH: f32 = 64.;
/// The graph's ceiling: two 60 Hz frames, so a hitch shows without the
/// ordinary frames flattening into the floor.
const CEILING_MS: f32 = 33.3;
const ROWS: usize = 14;

pub fn render(workspace: &Workspace, tabs: AnyElement, cx: &mut Context<Workspace>) -> AnyElement {
    let world = &workspace.runtime.world;
    let stats = world.resource::<FrameStats>();
    let history: Vec<f32> = stats.history().iter().copied().collect();
    let summary = format!(
        "{:.0} fps · cpu {:.2} ms · gpu {}",
        stats.fps(),
        stats.frame_ms(),
        stats
            .gpu_ms()
            .map_or_else(|| "—".to_owned(), |ms| format!("{ms:.2} ms"))
    );
    drop(stats);
    let profiler = world.resource::<Profiler>();
    let cpu = top(profiler.aggregate(Lane::Cpu));
    let gpu = top(profiler.aggregate(Lane::Gpu));
    drop(profiler);
    let timing_passes = orrin_core::profile::gpu_passes_enabled();

    let bars = h_flex()
        .h(px(GRAPH))
        .w_full()
        .items_end()
        .gap(px(1.))
        .relative()
        .children(history.iter().map(|&ms| {
            let height = (ms / CEILING_MS).clamp(0.02, 1.) * GRAPH;
            div()
                .flex_1()
                .h(px(height))
                .bg(if ms > 16.7 {
                    theme::warning()
                } else {
                    theme::accent()
                })
                .opacity(0.7)
        }))
        .child(
            div()
                .absolute()
                .left_0()
                .right_0()
                .bottom(px(16.7 / CEILING_MS * GRAPH))
                .h(px(1.))
                .bg(theme::hairline()),
        );

    let header = h_flex()
        .h(px(34.))
        .flex_none()
        .px_3()
        .gap_3()
        .items_center()
        .child(div().flex_1().child(tabs))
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

    v_flex()
        .size_full()
        .child(header)
        .child(div().px_3().pb_2().child(bars))
        .child(
            h_flex()
                .flex_1()
                .min_h_0()
                .px_3()
                .gap_6()
                .items_start()
                .child(table("CPU", cpu))
                .child(table("GPU", gpu)),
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
