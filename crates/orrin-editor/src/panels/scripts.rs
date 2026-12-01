//! The Scripts panel, as the egui editor had it: what rebuild-on-save is doing,
//! a reload that swaps in the freshly built game assembly without restarting,
//! whether a green build does that by itself, and what each script type cost
//! the last second.
//!
//! The button only requests a reload: the swap destroys and re-creates managed
//! objects, so the frame runs it at the start of the next script phase rather
//! than from a click. The auto-reload switch is the user's setting, kept by the
//! session like every other.

use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::switch::Switch;
use gpui_kit::component::{Sizable, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, div, px,
};
use orrin_core::build_watcher::{BuildState, BuildStatus};

use crate::theme;
use crate::workspace::Workspace;

pub fn render(workspace: &Workspace, cx: &mut Context<Workspace>) -> AnyElement {
    let world = &workspace.runtime.world;
    let status = world.get_resource::<BuildStatus>();
    let (tone, said, diagnostics, took) = match status.as_deref() {
        None => (
            theme::faint(),
            "Scripting is off in this session".to_owned(),
            Vec::new(),
            None,
        ),
        Some(status) => {
            let (tone, said) = match &status.state {
                BuildState::Idle => (theme::success(), "Watching for changes".to_owned()),
                BuildState::Building => (theme::warning(), "Building…".to_owned()),
                BuildState::Succeeded if status.pending_reload => {
                    (theme::accent(), "Built; reload to run it".to_owned())
                }
                BuildState::Succeeded => (theme::success(), "Built and running".to_owned()),
                BuildState::Failed => (theme::danger(), "The build failed".to_owned()),
                BuildState::Unavailable(why) | BuildState::Off(why) => {
                    (theme::faint(), why.clone())
                }
            };
            (tone, said, status.diagnostics.clone(), status.last_duration)
        }
    };
    drop(status);
    let auto = workspace
        .session
        .state
        .settings
        .scripting
        .reload_after_rebuild;
    let timing = world
        .get_resource::<orrin_core::scripting::ScriptTimings>()
        .is_some_and(|timings| timings.enabled);
    let weak = cx.entity().downgrade();
    let timing_switch = {
        let weak = weak.clone();
        Switch::new("time-scripts")
            .checked(timing)
            .xsmall()
            .on_click(move |checked, _, cx| {
                let checked = *checked;
                let _ = weak.update(cx, |this, cx| {
                    if let Some(mut timings) =
                        this.runtime
                            .world
                            .get_resource_mut::<orrin_core::scripting::ScriptTimings>()
                    {
                        timings.enabled = checked;
                    }
                    cx.notify();
                });
            })
    };

    let timings: Vec<(String, f32, f32)> = world
        .get_resource::<orrin_core::scripting::ScriptTimings>()
        .map(|timings| {
            let mut rows: Vec<(String, f32, f32)> = timings
                .rows()
                .map(|row| {
                    (
                        row.type_name.clone(),
                        row.last_frame.as_secs_f32() * 1000.,
                        row.average().as_secs_f32() * 1000.,
                    )
                })
                .collect();
            rows.sort_by(|a, b| b.2.total_cmp(&a.2));
            rows
        })
        .unwrap_or_default();

    v_flex()
        .id("scripts")
        .size_full()
        .overflow_y_scroll()
        .child(
            h_flex()
                .px_3()
                .py_2()
                .gap_2()
                .items_center()
                .child(div().size(px(7.)).rounded_full().bg(tone))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .truncate()
                        .child(SharedString::from(said)),
                )
                .children(took.map(|took| {
                    div()
                        .font_family(theme::MONO)
                        .text_size(px(11.))
                        .text_color(theme::faint())
                        .child(SharedString::from(format!("{:.1} s", took.as_secs_f32())))
                }))
                .child(
                    Button::new("reload-scripts")
                        .label("Reload")
                        .ghost()
                        .xsmall()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.session.state.request_script_reload();
                            cx.notify();
                        })),
                ),
        )
        .child(
            h_flex()
                .px_3()
                .pb_2()
                .gap_2()
                .items_center()
                .child(Switch::new("auto-reload").checked(auto).xsmall().on_click(
                    move |checked, _, cx| {
                        let checked = *checked;
                        let _ = weak.update(cx, |this, cx| {
                            this.session.state.settings.scripting.reload_after_rebuild = checked;
                            cx.notify();
                        });
                    },
                ))
                .child(
                    div()
                        .text_color(theme::muted())
                        .child("Reload after a successful rebuild"),
                ),
        )
        .when(!diagnostics.is_empty(), |this| {
            this.child(
                v_flex()
                    .mx_3()
                    .mb_2()
                    .p_2()
                    .gap_0p5()
                    .rounded(px(5.))
                    .bg(theme::chrome())
                    .font_family(theme::MONO)
                    .text_size(px(11.))
                    .text_color(theme::danger())
                    .children(
                        diagnostics
                            .into_iter()
                            .map(|line| div().child(SharedString::from(line))),
                    ),
            )
        })
        .child(
            h_flex()
                .px_3()
                .pt_2()
                .pb_1()
                .border_t_1()
                .border_color(theme::hairline())
                .text_size(px(11.))
                .font_weight(FontWeight::MEDIUM)
                .text_color(theme::faint())
                .child(div().flex_1().child("Script"))
                .child(div().w(px(64.)).text_right().child("last ms"))
                .child(div().w(px(64.)).text_right().child("avg ms")),
        )
        .child(
            h_flex()
                .px_3()
                .pb_1()
                .gap_2()
                .items_center()
                .child(timing_switch)
                .child(div().text_color(theme::muted()).child("Time each script")),
        )
        .when(timings.is_empty(), |this| {
            this.child(div().px_3().text_color(theme::faint()).child(if timing {
                "Timings appear while the game plays"
            } else {
                "Off: timing costs a clock read around every call"
            }))
        })
        .children(timings.into_iter().map(|(name, last, average)| {
            h_flex()
                .h(theme::ROW)
                .px_3()
                .items_center()
                .child(div().flex_1().truncate().child(SharedString::from(name)))
                .child(figure(last))
                .child(figure(average))
        }))
        .into_any_element()
}

fn figure(ms: f32) -> impl IntoElement {
    div()
        .w(px(64.))
        .text_right()
        .font_family(theme::MONO)
        .text_size(px(11.))
        .text_color(theme::muted())
        .child(SharedString::from(format!("{ms:.3}")))
}
