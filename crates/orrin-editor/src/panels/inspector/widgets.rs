//! The inspector's hand-drawn controls, each an edit through a closure so a
//! section decides what a value means: Blender's dragged bar for a value with
//! a range, a dragged number for one without, a swatch, a row of choices or a
//! list of them, a switch and a row of channel bits. All are one control height, so a row of
//! mixed controls lines up.

use std::rc::Rc;

use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::menu::{DropdownMenu as _, PopupMenuItem};
use gpui_kit::component::switch::Switch;
use gpui_kit::component::{Selectable, Sizable, h_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, Context, CursorStyle, Hsla, InteractiveElement, IntoElement, MouseButton,
    MouseDownEvent, ParentElement, SharedString, StatefulInteractiveElement, Styled, div, px,
    relative,
};

use super::{Apply, Drag, Target};
use crate::theme;
use crate::workspace::Workspace;

/// Every control's height.
pub const HEIGHT: f32 = 20.;

/// A value dragged sideways across a bar that fills to it. With `log`, the
/// bar and the drag run on a logarithmic scale, for a quantity whose useful
/// range spans orders of magnitude — on a linear one everything dimmer than an
/// overcast day is its leftmost pixel.
pub fn slider(
    key: &str,
    value: f32,
    (min, max): (f32, f32),
    log: bool,
    unit: &str,
    apply: impl Fn(&mut Workspace, f32) + 'static,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    type Scale = fn(f32) -> f32;
    let (to, from): (Scale, Scale) = if log {
        (|v| v.max(1e-6).ln(), f32::exp)
    } else {
        (|v| v, |v| v)
    };
    let (low, high, at) = (to(min), to(max), to(value.clamp(min, max)));
    let share = ((at - low) / (high - low)).clamp(0., 1.);
    let apply: Apply = Rc::new(move |workspace, reached| apply(workspace, from(reached as f32)));
    let shown = if value.abs() >= 100. {
        format!("{value:.0}{unit}")
    } else {
        format!("{value:.2}{unit}")
    };
    div()
        .id(SharedString::from(format!("slider:{key}")))
        .relative()
        .w_full()
        .h(px(HEIGHT))
        .rounded(px(3.))
        .bg(theme::raised())
        .overflow_hidden()
        .cursor(CursorStyle::ResizeLeftRight)
        .hover(|this| this.bg(theme::pressed()))
        .child(
            div()
                .absolute()
                .left_0()
                .top_0()
                .bottom_0()
                .w(relative(share))
                .bg(theme::accent().opacity(0.35)),
        )
        .child(
            div()
                .absolute()
                .inset_0()
                .flex()
                .items_center()
                .justify_center()
                .font_family(theme::MONO)
                .text_size(px(11.))
                .text_color(theme::text())
                .child(SharedString::from(shown)),
        )
        .on_mouse_down(
            MouseButton::Left,
            cx.listener(move |this, event: &MouseDownEvent, _, cx| {
                this.inspector.drag = Some(Drag {
                    target: Target::Free {
                        range: (f64::from(low), f64::from(high)),
                        apply: apply.clone(),
                    },
                    start: f64::from(at),
                    start_x: f32::from(event.position.x),
                    // A sweep across a bar about 160 points wide is the
                    // whole range.
                    speed: f64::from(high - low) / 160.,
                });
                cx.stop_propagation();
            }),
        )
        .into_any_element()
}

/// A number dragged sideways, for what has no natural ceiling.
pub fn number(
    key: &str,
    value: f32,
    speed: f32,
    range: (f32, f32),
    axis: Option<Hsla>,
    apply: impl Fn(&mut Workspace, f32) + 'static,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let apply: Apply = Rc::new(move |workspace, reached| apply(workspace, reached as f32));
    div()
        .id(SharedString::from(format!("number:{key}")))
        .flex_1()
        .min_w_0()
        .h(px(HEIGHT))
        .px_1p5()
        .flex()
        .items_center()
        .rounded(px(3.))
        .bg(theme::raised())
        .when_some(axis, |this, axis| this.border_l_2().border_color(axis))
        .hover(|this| this.bg(theme::pressed()))
        .cursor(CursorStyle::ResizeLeftRight)
        .font_family(theme::MONO)
        .text_size(px(11.))
        .text_color(theme::text())
        .child(SharedString::from(trimmed(value)))
        .on_mouse_down(
            MouseButton::Left,
            cx.listener(move |this, event: &MouseDownEvent, _, cx| {
                this.inspector.drag = Some(Drag {
                    target: Target::Free {
                        range: (f64::from(range.0), f64::from(range.1)),
                        apply: apply.clone(),
                    },
                    start: f64::from(value),
                    start_x: f32::from(event.position.x),
                    speed: f64::from(speed),
                });
                cx.stop_propagation();
            }),
        )
        .into_any_element()
}

/// A control with its unit after it, for one that does not print its own.
pub fn suffixed(editor: AnyElement, unit: &'static str) -> AnyElement {
    h_flex()
        .w_full()
        .gap_1()
        .items_center()
        .child(editor)
        .child(
            div()
                .flex_none()
                .text_size(px(11.))
                .text_color(theme::faint())
                .child(unit),
        )
        .into_any_element()
}

/// A number as it reads best: at most two decimals, no trailing zeros.
pub fn trimmed(value: f32) -> String {
    let text = format!("{value:.2}");
    let text = text.trim_end_matches('0').trim_end_matches('.');
    if text == "-0" {
        "0".to_owned()
    } else {
        text.to_owned()
    }
}

/// A colour as its swatch, which opens the picker, and its three stored
/// channels, each dragged within 0–1.
pub fn colour(
    open: Option<&super::picker::Picking>,
    key: &str,
    rgb: [f32; 3],
    space: super::picker::Space,
    apply: impl Fn(&mut Workspace, [f32; 3]) + 'static,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let apply = Rc::new(apply);
    let picked = {
        let apply = apply.clone();
        super::picker::swatch(
            open,
            key,
            rgb,
            space,
            move |workspace, rgb| apply(workspace, rgb),
            cx,
        )
    };
    let channels: Vec<AnyElement> = (0..3)
        .map(|channel| {
            let apply = apply.clone();
            number(
                &format!("{key}:{channel}"),
                rgb[channel],
                0.005,
                (0., 1.),
                Some(theme::axis(channel)),
                move |workspace, reached| {
                    let mut next = rgb;
                    next[channel] = reached;
                    apply(workspace, next);
                },
                cx,
            )
        })
        .collect();
    h_flex()
        .w_full()
        .gap_1()
        .child(picked)
        .children(channels)
        .into_any_element()
}

/// One of a few, as a row of them.
pub fn choice<T: PartialEq + Copy + 'static>(
    key: &str,
    current: T,
    options: &[(T, &'static str)],
    pick: impl Fn(&mut Workspace, T) + 'static,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let pick = Rc::new(pick);
    h_flex()
        .gap_0p5()
        .p(px(1.))
        .rounded(px(4.))
        .bg(theme::chrome())
        .children(options.iter().enumerate().map(|(ix, &(value, label))| {
            let pick = pick.clone();
            Button::new(SharedString::from(format!("{key}:{ix}")))
                .label(label)
                .ghost()
                .xsmall()
                .selected(value == current)
                .on_click(cx.listener(move |this, _, _, cx| {
                    pick(this, value);
                    cx.notify();
                }))
        }))
        .into_any_element()
}

/// One of more than a row has room for, as a button that opens the list of
/// them.
pub fn select<T: PartialEq + Copy + 'static, L: Into<SharedString> + Clone + 'static>(
    key: &str,
    current: T,
    options: &[(T, L)],
    pick: impl Fn(&mut Workspace, T) + 'static,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let shown: SharedString = options
        .iter()
        .find(|(value, _)| *value == current)
        .map(|(_, label)| label.clone().into())
        .unwrap_or_default();
    let (pick, options) = (Rc::new(pick), options.to_vec());
    let weak = cx.entity().downgrade();
    Button::new(SharedString::from(format!("select:{key}")))
        .label(shown)
        .xsmall()
        .w_full()
        .dropdown_caret(true)
        .dropdown_menu(move |mut menu, _, _| {
            for (value, label) in &options {
                let (value, pick, weak) = (*value, pick.clone(), weak.clone());
                menu = menu.item(
                    PopupMenuItem::new(label.clone())
                        .checked(value == current)
                        .on_click(move |_, _, cx| {
                            let _ = weak.update(cx, |this, cx| {
                                pick(this, value);
                                cx.notify();
                            });
                        }),
                );
            }
            menu
        })
        .into_any_element()
}

pub fn check(
    key: &str,
    on: bool,
    flip: impl Fn(&mut Workspace, bool) + 'static,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let weak = cx.entity().downgrade();
    Switch::new(SharedString::from(format!("check:{key}")))
        .checked(on)
        .xsmall()
        .on_click(move |checked, _, cx| {
            let checked = *checked;
            let _ = weak.update(cx, |this, cx| {
                flip(this, checked);
                cx.notify();
            });
        })
        .into_any_element()
}

/// A channel mask as its first eight bits, which is as many as a scene is
/// likely to name; the rest stay as they are.
pub fn bits(
    key: &str,
    mask: u32,
    set: impl Fn(&mut Workspace, u32) + 'static,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let set = Rc::new(set);
    h_flex()
        .gap_0p5()
        .children((0..8).map(|bit| {
            let on = mask & (1 << bit) != 0;
            let set = set.clone();
            div()
                .id(SharedString::from(format!("{key}:bit{bit}")))
                .size(px(HEIGHT))
                .flex()
                .items_center()
                .justify_center()
                .rounded(px(3.))
                .text_size(px(11.))
                .font_family(theme::MONO)
                .bg(if on {
                    theme::selection()
                } else {
                    theme::raised()
                })
                .text_color(if on { theme::text() } else { theme::faint() })
                .hover(|this| this.bg(theme::pressed()))
                .child(SharedString::from((bit + 1).to_string()))
                .on_click(cx.listener(move |this, _, _, cx| {
                    set(this, mask ^ (1 << bit));
                    cx.notify();
                }))
        }))
        .into_any_element()
}
