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
//! line at a 60 Hz frame's budget. The wheel zooms the lanes about the pointer
//! and a drag pans them, a double-click on a span zooms to it, and Fit shows
//! the whole frame again. The search is Unity's and Insights' filter: it keeps
//! the tables to the names that match, dims every other span, and totals what
//! matched in the frame shown, nested matches counted once.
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
//! does, and alone: the frame redraws this panel and no other. Pause holds a
//! copy of the engine's frames, the summary and the monitors for as long as it
//! stays paused, while the engine goes on recording: the ring is a few seconds
//! deep, and switching the engine's profiler off instead still closed a frame
//! each tick, so the held frames were replaced by empty ones within seconds —
//! and it took the GPU frame time off the title bar with them. Timing every GPU
//! pass is a switch because the timestamps around each pass make adjacent
//! passes drain in sequence: per-pass numbers can each be right and sum to more
//! than the frame (see `profile::gpu_passes_enabled`).

use std::cell::Cell;
use std::collections::VecDeque;
use std::rc::Rc;

use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::{Disableable as _, Selectable, Sizable, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, AppContext as _, Bounds, ClickEvent, Context, DispatchPhase, Entity, FontWeight,
    Hsla, InteractiveElement, IntoElement, MouseButton, MouseDownEvent, MouseMoveEvent,
    MouseUpEvent, ParentElement, Pixels, ScrollEvent, SharedString, StatefulInteractiveElement,
    Styled, Window, canvas, div, px, relative,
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
/// The narrowest view, as a share of the frame: a 10 ms frame at a thousandth
/// is ten microseconds across the lane.
const NARROWEST: f32 = 0.001;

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
    /// While paused, what pausing found.
    frozen: Option<Frozen>,
    /// The part of the shown frame on screen, as shares of it; `None` is all
    /// of it.
    view: Option<(f32, f32)>,
    /// Where the lanes' spans were laid out, to turn the pointer into a time.
    lanes_at: Rc<Cell<Bounds<Pixels>>>,
    /// A pan in progress: where the pointer went down and the view then.
    panning: Option<(f32, (f32, f32))>,
    /// Where the overview was laid out, and whether a drag holds it.
    overview_at: Rc<Cell<Bounds<Pixels>>>,
    scrubbing: bool,
    search: Option<Entity<InputState>>,
    query: String,
}

struct Frozen {
    summary: String,
    cards: Vec<Card>,
    frames: Profiler,
}

/// A monitor: its title, its value now and its recent history.
type Card = (&'static str, String, Vec<f32>);

impl ProfilerPanel {
    pub fn paused(&self) -> bool {
        self.frozen.is_some()
    }

    fn view(&self) -> (f32, f32) {
        self.view.unwrap_or((0., 1.))
    }

    /// The view `factor` times as wide about its middle.
    fn zoom(&mut self, factor: f32) {
        let (start, end) = self.view();
        let middle = (start + end) / 2.;
        let half = ((end - start) * factor / 2.).clamp(NARROWEST / 2., 0.5);
        self.set_view((middle - half, middle + half));
    }

    /// The view moved so its middle is at `share` of the frame.
    fn centre_on(&mut self, share: f32) {
        let (start, end) = self.view();
        let half = (end - start) / 2.;
        self.set_view((share - half, share + half));
    }

    fn set_view(&mut self, (start, end): (f32, f32)) {
        let width = (end - start).clamp(NARROWEST, 1.);
        let start = start.clamp(0., 1. - width);
        self.view = (width < 1.).then_some((start, start + width));
    }
}

fn keep(ring: &mut VecDeque<f32>, value: f32) {
    if ring.len() == KEPT {
        ring.pop_front();
    }
    ring.push_back(value);
}

pub fn render(
    workspace: &mut Workspace,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let world = &workspace.runtime.world;
    let entities = world.entities().count() as f32;
    let memory = world.resource::<FrameStats>().memory_bytes() as f32 / 1_048_576.;
    let summary = summary_now(workspace);
    let panel = &mut workspace.profiler;
    let due = panel
        .sampled
        .is_none_or(|at| at.elapsed() >= std::time::Duration::from_millis(250));
    if due && panel.frozen.is_none() {
        panel.sampled = Some(std::time::Instant::now());
        keep(&mut panel.entities, entities);
        keep(&mut panel.memory, memory);
    }
    if panel.search.is_none() {
        let search = cx.new(|cx| InputState::new(window, cx).placeholder("Find a scope or pass"));
        cx.subscribe(&search, |this, search, event: &InputEvent, cx| {
            if matches!(event, InputEvent::Change) {
                this.profiler.query = search.read(cx).value().trim().to_lowercase();
                cx.notify();
            }
        })
        .detach();
        panel.search = Some(search);
    }
    let summary = panel
        .frozen
        .as_ref()
        .map_or(summary, |frozen| frozen.summary.clone());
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
        .min_h(px(34.))
        .flex_none()
        .flex_wrap()
        .px_2()
        .py_1()
        .gap_x_3()
        .gap_y_1()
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
                    "Show live frames again"
                } else {
                    "Hold these frames to inspect them"
                })
                .on_click(cx.listener(|this, _, _, cx| {
                    if this.profiler.frozen.take().is_none() {
                        let frames = this.runtime.world.resource::<Profiler>().clone();
                        // Hold the frame being shown, which following the
                        // newest would otherwise move off.
                        this.profiler.pinned = this.profiler.pinned.or_else(|| {
                            frames
                                .frames()
                                .rev()
                                .find(|frame| !frame.gpu.is_empty())
                                .map(|frame| frame.index)
                        });
                        this.profiler.frozen = Some(Frozen {
                            summary: summary_now(this),
                            cards: cards(this),
                            frames,
                        });
                    } else {
                        this.profiler.pinned = None;
                        this.profiler.view = None;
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
                .child(SharedString::from(summary)),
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
    let live;
    let profiler: &Profiler = match &workspace.profiler.frozen {
        Some(frozen) => &frozen.frames,
        None => {
            live = workspace.runtime.world.resource::<Profiler>();
            &live
        }
    };
    let panel = &workspace.profiler;
    let query = panel.query.as_str();
    let frames: Vec<(u64, f32)> = profiler
        .frames()
        .map(|frame| (frame.index, frame.root_ms(Lane::Cpu)))
        .collect();
    let shown = panel
        .pinned
        .and_then(|index| profiler.frame(index))
        .or_else(|| profiler.frames().rev().find(|frame| !frame.gpu.is_empty()))
        .or_else(|| profiler.latest());
    let shown_index = shown.map(|frame| frame.index);
    let found = shown.map(|frame| (matched_ms(&frame.cpu, query), matched_ms(&frame.gpu, query)));
    let lanes = shown.map(|frame| lanes(frame, panel, cx));
    let span_ms = shown.map(|frame| extents(frame).2 / 1.0e6);
    let cpu = top(profiler.aggregate(Lane::Cpu), query);
    let gpu = top(profiler.aggregate(Lane::Gpu), query);

    let pinned = panel.pinned.is_some();
    let zoomed = panel.view.is_some();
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
                    this.profiler.view = None;
                    cx.notify();
                }))
        }));
    let follow = h_flex()
        .h(px(24.))
        .gap_2()
        .items_center()
        .text_size(px(11.))
        .text_color(theme::faint())
        .child(SharedString::from(match shown_index {
            Some(index) => format!("Frame {index}"),
            None => "No frames yet".to_owned(),
        }))
        .child(div().flex_1().min_w_0().truncate().child(if pinned {
            "picked — click it again to follow the newest"
        } else {
            "following the newest the GPU has reported"
        }))
        .when_some(span_ms.filter(|_| zoomed), |this, span_ms| {
            let (start, end) = panel.view();
            this.child(
                div()
                    .flex_none()
                    .font_family(theme::MONO)
                    .text_color(theme::muted())
                    .child(SharedString::from(format!(
                        "{:.2}–{:.2} of {:.2} ms",
                        start * span_ms,
                        end * span_ms,
                        span_ms
                    ))),
            )
        })
        .child(
            h_flex()
                .flex_none()
                .gap_0p5()
                .child(
                    Button::new("profiler-zoom-out")
                        .icon(gpui_kit::assets::IconName::Minus)
                        .ghost()
                        .xsmall()
                        .disabled(!zoomed)
                        .tooltip("Zoom out")
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.profiler.zoom(2.);
                            cx.notify();
                        })),
                )
                .child(
                    Button::new("profiler-zoom-in")
                        .icon(gpui_kit::assets::IconName::Plus)
                        .ghost()
                        .xsmall()
                        .tooltip("Zoom in — or the wheel over the lanes")
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.profiler.zoom(0.5);
                            cx.notify();
                        })),
                )
                .child(
                    Button::new("profiler-fit")
                        .label("Fit")
                        .ghost()
                        .xsmall()
                        .disabled(!zoomed)
                        .tooltip("Show the whole frame")
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.profiler.view = None;
                            cx.notify();
                        })),
                ),
        );

    let search = h_flex()
        .pt_2()
        .flex_wrap()
        .gap_x_3()
        .gap_y_1()
        .items_center()
        .children(panel.search.as_ref().map(|search| {
            div()
                .w(px(220.))
                .max_w_full()
                .child(Input::new(search).small().cleanable(true))
        }))
        .when_some(found.filter(|_| !query.is_empty()), |this, (cpu, gpu)| {
            this.child(
                div()
                    .min_w_0()
                    .truncate()
                    .font_family(theme::MONO)
                    .text_size(px(11.))
                    .text_color(theme::muted())
                    .child(SharedString::from(format!(
                        "this frame: cpu {cpu:.3} ms · gpu {gpu:.3} ms"
                    ))),
            )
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
        .child(search)
        .child(
            h_flex()
                .pt_1()
                .flex_wrap()
                .gap_x_6()
                .gap_y_3()
                .items_start()
                .child(table("CPU", cpu, query))
                .child(table("GPU", gpu, query)),
        )
        .into_any_element()
}

/// What the spans whose names hold `query` cost, a span inside another match
/// counted as part of it rather than again.
fn matched_ms(spans: &[Span], query: &str) -> f32 {
    if query.is_empty() {
        return 0.;
    }
    let hits: Vec<&Span> = spans
        .iter()
        .filter(|span| matches(span.name, query))
        .collect();
    hits.iter()
        .filter(|span| {
            !hits.iter().any(|outer| {
                outer.depth < span.depth
                    && outer.start_ns <= span.start_ns
                    && outer.end_ns >= span.end_ns
            })
        })
        // From 0: a float `sum` starts at -0, which prints as "-0.000".
        .fold(0., |total, span| total + span.duration_ms())
}

fn matches(name: &str, query: &str) -> bool {
    query.is_empty() || name.to_lowercase().contains(query)
}

/// A frame's two lanes on one scale, through the panel's view of it.
/// Where each lane starts and how long it runs, in nanoseconds, and the
/// longer of the two, which both are drawn against.
type Extent = Option<(u64, u64)>;

fn extents(frame: &Frame) -> (Extent, Extent, f32) {
    let extent = |spans: &[Span]| {
        let start = spans.iter().map(|span| span.start_ns).min()?;
        let end = spans.iter().map(|span| span.end_ns).max()?;
        Some((start, end.saturating_sub(start)))
    };
    let cpu = extent(&frame.cpu);
    let gpu = extent(&frame.gpu);
    let scale = cpu.map_or(0, |c| c.1).max(gpu.map_or(0, |g| g.1)).max(1) as f32;
    (cpu, gpu, scale)
}

/// The whole frame in miniature, Tracy's and Insights' overview: each lane's
/// outermost spans, with the part the lanes show lit and the rest dimmed. A
/// press moves the view there and a drag carries it.
fn overview(frame: &Frame, panel: &ProfilerPanel, cx: &mut Context<Workspace>) -> AnyElement {
    let (cpu, gpu, scale) = extents(frame);
    let (start, end) = panel.view();
    let at = panel.overview_at.clone();
    let weak = cx.entity().downgrade();
    let scrubbing = panel.scrubbing;
    let share_at = |bounds: Bounds<Pixels>, x: Pixels| {
        (f32::from(x - bounds.origin.x) / f32::from(bounds.size.width).max(1.)).clamp(0., 1.)
    };
    let follow = canvas(
        move |area, _, _| at.set(area),
        move |_, _, window, _| {
            if !scrubbing {
                return;
            }
            let moved = weak.clone();
            window.on_mouse_event(move |event: &MouseMoveEvent, phase, _, cx| {
                if phase != DispatchPhase::Capture {
                    return;
                }
                let _ = moved.update(cx, |this, cx| {
                    let share = share_at(this.profiler.overview_at.get(), event.position.x);
                    this.profiler.centre_on(share);
                    cx.notify();
                });
            });
            let released = weak.clone();
            window.on_mouse_event(move |_: &MouseUpEvent, phase, _, cx| {
                if phase == DispatchPhase::Capture {
                    let _ = released.update(cx, |this, cx| {
                        this.profiler.scrubbing = false;
                        cx.notify();
                    });
                }
            });
        },
    )
    .absolute()
    .inset_0();
    let marks = |spans: &[Span], origin: Extent, top: f32, tint: Hsla| {
        let origin = origin.map_or(0, |o| o.0);
        spans
            .iter()
            .filter(|span| span.depth == 0)
            .map(|span| {
                let left = span.start_ns.saturating_sub(origin) as f32 / scale;
                let width = span.end_ns.saturating_sub(span.start_ns) as f32 / scale;
                div()
                    .absolute()
                    .top(px(top))
                    .h(px(6.))
                    .left(relative(left))
                    .w(relative(width.max(0.003)))
                    .bg(tint.opacity(0.7))
            })
            .collect::<Vec<_>>()
    };
    let shade = || {
        div()
            .absolute()
            .top_0()
            .bottom_0()
            .bg(gpui_kit::black().opacity(0.55))
    };
    let zoomed = panel.view.is_some();
    h_flex()
        .w_full()
        .gap_2()
        .child(div().w(px(32.)).flex_none())
        .child(
            div()
                .id("profiler-overview")
                .flex_1()
                .h(px(18.))
                .relative()
                .rounded(px(3.))
                .overflow_hidden()
                .bg(theme::chrome())
                .cursor_pointer()
                .children(marks(&frame.cpu, cpu, 2., theme::accent()))
                .children(marks(&frame.gpu, gpu, 10., theme::warning()))
                .when(zoomed, |this| {
                    this.child(shade().left_0().w(relative(start)))
                        .child(shade().right_0().w(relative(1. - end)))
                        .child(
                            div()
                                .absolute()
                                .top_0()
                                .bottom_0()
                                .left(relative(start))
                                .w(relative(end - start))
                                .min_w(px(3.))
                                .border_1()
                                .border_color(theme::text())
                                .rounded(px(2.)),
                        )
                })
                .child(follow)
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |this, event: &MouseDownEvent, _, cx| {
                        let share = share_at(this.profiler.overview_at.get(), event.position.x);
                        // From the whole frame, a press zooms to a tenth
                        // around it rather than panning a view that is all
                        // of it.
                        if this.profiler.view.is_none() {
                            this.profiler.set_view((share - 0.05, share + 0.05));
                        }
                        this.profiler.centre_on(share);
                        this.profiler.scrubbing = true;
                        cx.stop_propagation();
                        cx.notify();
                    }),
                ),
        )
        .into_any_element()
}

fn lanes(frame: &Frame, panel: &ProfilerPanel, cx: &mut Context<Workspace>) -> AnyElement {
    let (cpu, gpu, scale) = extents(frame);
    let view = panel.view();
    let at = panel.lanes_at.clone();
    let weak = cx.entity().downgrade();
    let panning = panel.panning.is_some();

    // While a pan holds the lanes it follows the pointer anywhere in the
    // window and ends on any release.
    let follow = canvas(
        move |area, _, _| at.set(area),
        move |_, _, window, _| {
            if !panning {
                return;
            }
            let moved = weak.clone();
            window.on_mouse_event(move |event: &MouseMoveEvent, phase, _, cx| {
                if phase != DispatchPhase::Capture {
                    return;
                }
                let _ = moved.update(cx, |this, cx| {
                    let panel = &mut this.profiler;
                    let Some((from, (start, end))) = panel.panning else {
                        return;
                    };
                    let width = f32::from(panel.lanes_at.get().size.width).max(1.);
                    let shift = (from - f32::from(event.position.x)) / width * (end - start);
                    panel.set_view((start + shift, end + shift));
                    cx.notify();
                });
            });
            let released = weak.clone();
            window.on_mouse_event(move |_: &MouseUpEvent, phase, _, cx| {
                if phase == DispatchPhase::Capture {
                    let _ = released.update(cx, |this, _| this.profiler.panning = None);
                }
            });
        },
    )
    .absolute()
    .inset_0();

    let spans = v_flex()
        .id("profiler-lanes")
        .flex_1()
        .min_w_0()
        .relative()
        .gap_1()
        .cursor_grab()
        .child(follow)
        .child(lane(
            "CPU",
            &frame.cpu,
            (cpu.map_or(0, |c| c.0), scale),
            panel,
            theme::accent(),
            cx,
        ))
        .child(lane(
            "GPU",
            &frame.gpu,
            (gpu.map_or(0, |c| c.0), scale),
            panel,
            theme::warning(),
            cx,
        ))
        .on_scroll(cx.listener(|this, event: &ScrollEvent, window, cx| {
            let delta = event.delta.pixel_delta(window.line_height());
            let (dx, dy) = (f32::from(delta.x), f32::from(delta.y));
            let panel = &mut this.profiler;
            let bounds = panel.lanes_at.get();
            let width = f32::from(bounds.size.width).max(1.);
            let (start, end) = panel.view();
            if dx.abs() > dy.abs() {
                let shift = -dx / width * (end - start);
                panel.set_view((start + shift, end + shift));
            } else {
                let share = ((f32::from(event.position.x - bounds.origin.x)) / width).clamp(0., 1.);
                let anchor = start + share * (end - start);
                let next = ((end - start) * (dy / 240.).exp()).clamp(NARROWEST, 1.);
                panel.set_view((anchor - share * next, anchor - share * next + next));
            }
            cx.stop_propagation();
            cx.notify();
        }))
        .on_mouse_down(
            MouseButton::Left,
            cx.listener(|this, event: &MouseDownEvent, _, cx| {
                let view = this.profiler.view();
                this.profiler.panning = Some((f32::from(event.position.x), view));
                // A paused panel is not redrawn by the frame, and the pan
                // follows the pointer from the next draw.
                cx.notify();
            }),
        );

    v_flex()
        .gap_1()
        .child(overview(frame, panel, cx))
        .child(ruler(
            scale / 1.0e6,
            view,
            f32::from(panel.lanes_at.get().size.width),
        ))
        .child(
            h_flex()
                .w_full()
                .gap_2()
                .items_start()
                .child(
                    v_flex()
                        .w(px(32.))
                        .flex_none()
                        .gap_1()
                        .text_size(px(11.))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(theme::faint())
                        .child(div().h(px(lane_height(&frame.cpu))).child("CPU"))
                        .child(div().h(px(lane_height(&frame.gpu))).child("GPU")),
                )
                .child(spans),
        )
        .into_any_element()
}

fn lane_height(spans: &[Span]) -> f32 {
    let depth = spans
        .iter()
        .map(|span| span.depth)
        .max()
        .map_or(0, |d| d + 1);
    f32::from(depth.max(1)) * LANE_ROW
}

/// Ticks every round number of milliseconds across the part of `span_ms` in
/// `view`, Insights' ruler, no closer than a label's width apart across
/// `width` points.
fn ruler(span_ms: f32, (start, end): (f32, f32), width: f32) -> AnyElement {
    let most = (width / 48.).clamp(2., 10.);
    let shown = span_ms * (end - start);
    let offset = span_ms * start;
    let step = [
        0.001f32, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1., 2., 5., 10., 20., 50.,
    ]
    .into_iter()
    .find(|step| shown / step <= most)
    .unwrap_or(100.);
    let first = (offset / step).ceil() as i64;
    let last = ((offset + shown) / step).floor() as i64;
    let digits = if step >= 1. {
        0
    } else if step >= 0.1 {
        2
    } else {
        3
    };
    h_flex()
        .w_full()
        .gap_2()
        .child(div().w(px(32.)).flex_none())
        .child(
            div()
                .flex_1()
                .h(px(14.))
                .relative()
                .overflow_hidden()
                .border_b_1()
                .border_color(theme::hairline())
                .children((first..=last).map(|tick| {
                    let at = tick as f32 * step;
                    div()
                        .absolute()
                        .left(relative((at - offset) / shown.max(f32::EPSILON)))
                        .top_0()
                        .h_full()
                        .border_l_1()
                        .border_color(theme::hairline())
                        .pl(px(3.))
                        .text_size(px(9.5))
                        .font_family(theme::MONO)
                        .text_color(theme::faint())
                        .whitespace_nowrap()
                        .child(SharedString::from(if digits == 0 {
                            format!("{at:.0} ms")
                        } else {
                            format!("{at:.digits$}")
                        }))
                })),
        )
        .into_any_element()
}

fn lane(
    title: &'static str,
    spans: &[Span],
    (origin, scale): (u64, f32),
    panel: &ProfilerPanel,
    tint: Hsla,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let (start, end) = panel.view();
    let query = panel.query.as_str();
    let shown = (end - start).max(f32::EPSILON);
    let blocks = spans.iter().enumerate().filter_map(|(ix, span)| {
        let from = (span.start_ns.saturating_sub(origin)) as f32 / scale;
        let to = (span.end_ns.saturating_sub(origin)) as f32 / scale;
        if to < start || from > end {
            return None;
        }
        let left = (from - start) / shown;
        let width = ((to - from) / shown).max(0.002);
        let hit = matches(span.name, query);
        let label = format!("{} {:.2}", span.name, span.duration_ms());
        let tip = format!("{} — {:.3} ms", span.name, span.duration_ms());
        Some(
            div()
                .id((title, ix))
                .tooltip(move |window, cx| {
                    gpui_kit::component::tooltip::Tooltip::new(tip.clone()).build(window, cx)
                })
                .absolute()
                .left(relative(left))
                .w(relative(width))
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
                .when(!hit, |this| this.opacity(0.25))
                .when(hit && !query.is_empty(), |this| {
                    this.border_1().border_color(theme::text())
                })
                .child(SharedString::from(label))
                .on_click(cx.listener(move |this, event: &ClickEvent, _, cx| {
                    if event.click_count() >= 2 {
                        // A little either side, so the span's edges show.
                        let margin = (to - from) * 0.05;
                        this.profiler.set_view((from - margin, to + margin));
                        cx.notify();
                    }
                })),
        )
    });
    div()
        .w_full()
        .h(px(lane_height(spans)))
        .relative()
        .overflow_hidden()
        .when(spans.is_empty(), |this| {
            this.text_size(px(11.))
                .text_color(theme::faint())
                .child("Nothing recorded for this frame")
        })
        .children(blocks)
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
        Some(frozen) => frozen.cards.clone(),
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

/// The costliest rows, or with a search every row that matches it.
fn top(mut rows: Vec<Row>, query: &str) -> Vec<Row> {
    rows.retain(|row| matches(row.name, query));
    rows.sort_by(|a, b| b.avg_ms.total_cmp(&a.avg_ms));
    rows.truncate(if query.is_empty() { ROWS } else { 64 });
    rows
}

fn table(title: &'static str, rows: Vec<Row>, query: &str) -> AnyElement {
    let empty = rows.is_empty();
    v_flex()
        .flex_1()
        .min_w(px(160.))
        .child(
            h_flex()
                .h(theme::ROW)
                .text_color(theme::faint())
                .child(div().flex_1().font_weight(FontWeight::MEDIUM).child(title))
                .child(div().w(px(52.)).text_right().child("avg"))
                .child(div().w(px(52.)).text_right().child("max")),
        )
        .when(empty, |this| {
            this.child(div().text_color(theme::faint()).child(if query.is_empty() {
                "No spans yet"
            } else {
                "Nothing matches"
            }))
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
        .w(px(52.))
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
