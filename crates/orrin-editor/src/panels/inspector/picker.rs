//! The colour picker: Unity's and Godot's square of saturation against value
//! beside a hue strip, opened from a field's swatch as a pop-out, with the
//! colour it was opened on beside the one being made, as Unity's picker keeps
//! it, to go back to.
//!
//! The engine stores most colours linear and the picker works in sRGB, since
//! that is what a person judges by eye and what a hex code from any other tool
//! means. It converts at the edge, as Blender's "Hex (gamma corrected)" does,
//! so the channels beside the swatch stay the numbers the file holds. A field
//! stored as sRGB — a folder's tint, which is drawn as given — says so with
//! [`Space::Srgb`].
//!
//! While open it keeps its own hue and saturation rather than deriving them
//! from the value each frame: a colour dragged to black or to grey has no hue
//! left in it, and re-deriving would throw the hue away under the pointer.
//!
//! The pop-out occludes everything under it, so the panel's own move handler
//! never sees a drag inside it. The square and the strip each paint a canvas
//! that listens to the window while a drag holds them, which also keeps a drag
//! that leaves the pop-out going.

use std::cell::Cell;
use std::rc::Rc;

use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::{Sizable, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, AppContext as _, Bounds, ClickEvent, Context, DispatchPhase, Entity,
    InteractiveElement, IntoElement, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent,
    ParentElement, Pixels, Point, Rgba, SharedString, StatefulInteractiveElement, Styled,
    Subscription, Window, canvas, div, linear_color_stop, linear_gradient, px, relative,
};

use crate::panels::popout::popout;
use crate::theme;
use crate::workspace::Workspace;

/// How a field stores its colour.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Space {
    Linear,
    Srgb,
}

type Apply = Rc<dyn Fn(&mut Workspace, [f32; 3])>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    Square,
    Hue,
}

/// The picker that is open, and what it writes to.
pub struct Picking {
    key: String,
    space: Space,
    /// Hue, saturation and value of the sRGB colour, each 0–1.
    hsv: [f32; 3],
    /// The stored colour this picker last wrote or adopted, to tell an outside
    /// change — an undo — from its own.
    stored: [f32; 3],
    original: [f32; 3],
    apply: Apply,
    hex: Entity<InputState>,
    _hex: Subscription,
    square: Rc<Cell<Bounds<Pixels>>>,
    strip: Rc<Cell<Bounds<Pixels>>>,
    held: Option<Part>,
}

impl Picking {
    fn srgb(&self) -> [f32; 3] {
        hsv_to_rgb(self.hsv)
    }

    /// Writes the picker's colour through to the field.
    fn commit(workspace: &mut Workspace, window: &mut Window, cx: &mut Context<Workspace>) {
        let Some(picking) = &mut workspace.inspector.colour else {
            return;
        };
        let srgb = picking.srgb();
        let stored = to_space(srgb, picking.space);
        picking.stored = stored;
        let (apply, hex) = (picking.apply.clone(), picking.hex.clone());
        hex.update(cx, |input, cx| input.set_value(hex_of(srgb), window, cx));
        apply(workspace, stored);
    }

    /// The pointer is at `position` while a drag holds `part`.
    fn drag(
        workspace: &mut Workspace,
        position: Point<Pixels>,
        window: &mut Window,
        cx: &mut Context<Workspace>,
    ) {
        let Some(picking) = &mut workspace.inspector.colour else {
            return;
        };
        let along = |bounds: Bounds<Pixels>| {
            let x = (position.x - bounds.origin.x) / bounds.size.width.max(px(1.));
            let y = (position.y - bounds.origin.y) / bounds.size.height.max(px(1.));
            (x.clamp(0., 1.), y.clamp(0., 1.))
        };
        match picking.held {
            Some(Part::Square) => {
                let (x, y) = along(picking.square.get());
                picking.hsv[1] = x;
                picking.hsv[2] = 1. - y;
            }
            Some(Part::Hue) => {
                // Short of a full turn, so the far end stays red rather than
                // wrapping to the near one's.
                picking.hsv[0] = along(picking.strip.get()).0.min(0.9999);
            }
            None => return,
        }
        Self::commit(workspace, window, cx);
        cx.notify();
    }
}

/// A colour field's swatch, which opens the picker under it.
pub fn swatch(
    open: Option<&Picking>,
    key: &str,
    stored: [f32; 3],
    space: Space,
    apply: impl Fn(&mut Workspace, [f32; 3]) + 'static,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let apply: Apply = Rc::new(apply);
    let shown = from_space(stored, space);
    let is_open = open.is_some_and(|open| open.key == key);
    let id = SharedString::from(format!("swatch:{key}"));
    let owned = key.to_owned();
    let trigger = div()
        .id(id)
        .size(px(20.))
        .flex_none()
        .rounded(px(3.))
        .border_1()
        .border_color(if is_open {
            theme::accent()
        } else {
            theme::hairline()
        })
        .bg(rgba(shown))
        .cursor_pointer()
        .hover(|this| this.border_color(theme::muted()))
        .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
            let was_open = this
                .inspector
                .colour
                .as_ref()
                .is_some_and(|open| open.key == owned);
            if was_open || this.inspector.closed.just(&owned) {
                this.inspector.colour = None;
            } else {
                this.inspector.colour =
                    Some(open_on(&owned, stored, space, apply.clone(), window, cx));
            }
            cx.notify();
        }));
    div()
        .flex_none()
        .child(trigger)
        .when_some(open.filter(|_| is_open), |this, open| {
            let key = key.to_owned();
            this.child(popout(
                px(232.),
                body(open, stored, cx),
                move |this, _, _| {
                    this.inspector.colour = None;
                    this.inspector.closed.record(&key);
                },
                cx,
            ))
        })
        .into_any_element()
}

fn open_on(
    key: &str,
    stored: [f32; 3],
    space: Space,
    apply: Apply,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> Picking {
    let srgb = from_space(stored, space);
    let hex = cx.new(|cx| InputState::new(window, cx).default_value(hex_of(srgb)));
    let _hex = cx.subscribe_in(
        &hex,
        window,
        |this, input, event: &InputEvent, window, cx| {
            if !matches!(event, InputEvent::PressEnter { .. } | InputEvent::Blur) {
                return;
            }
            let Some(srgb) = parse_hex(&input.read(cx).value()) else {
                return;
            };
            let Some(picking) = &mut this.inspector.colour else {
                return;
            };
            picking.hsv = adopt(picking.hsv, srgb);
            Picking::commit(this, window, cx);
            cx.notify();
        },
    );
    Picking {
        key: key.to_owned(),
        space,
        hsv: adopt([0., 0., 0.], srgb),
        stored,
        original: stored,
        apply,
        hex,
        _hex,
        square: Rc::default(),
        strip: Rc::default(),
        held: None,
    }
}

/// The picker's contents. `stored` is the field's value now, which an undo
/// may have moved since the picker last wrote it.
fn body(open: &Picking, stored: [f32; 3], cx: &mut Context<Workspace>) -> AnyElement {
    let hsv = if close(stored, open.stored) {
        open.hsv
    } else {
        adopt(open.hsv, from_space(stored, open.space))
    };
    let [hue, saturation, value] = hsv;
    let pure = rgba(hsv_to_rgb([hue, 1., 1.]));
    let weak = cx.entity().downgrade();

    // A canvas over the part that, while a drag holds it, follows the
    // pointer anywhere in the window and lets go on any release.
    let follow = |part: Part, bounds: Rc<Cell<Bounds<Pixels>>>, held: bool| {
        let weak = weak.clone();
        canvas(
            move |area, _, _| bounds.set(area),
            move |_, _, window, _| {
                if !held {
                    return;
                }
                let moved = weak.clone();
                window.on_mouse_event(move |event: &MouseMoveEvent, phase, window, cx| {
                    if phase == DispatchPhase::Capture {
                        let _ = moved.update(cx, |this, cx| {
                            Picking::drag(this, event.position, window, cx)
                        });
                    }
                });
                let released = weak.clone();
                window.on_mouse_event(move |_: &MouseUpEvent, phase, _, cx| {
                    if phase == DispatchPhase::Capture {
                        let _ = released.update(cx, |this, cx| {
                            if let Some(picking) = &mut this.inspector.colour
                                && picking.held == Some(part)
                            {
                                picking.held = None;
                                cx.notify();
                            }
                        });
                    }
                });
            },
        )
        .absolute()
        .inset_0()
    };
    let press = |part: Part| {
        cx.listener(move |this, event: &MouseDownEvent, window, cx| {
            if let Some(picking) = &mut this.inspector.colour {
                picking.held = Some(part);
            }
            Picking::drag(this, event.position, window, cx);
            cx.stop_propagation();
        })
    };

    let square = div()
        .id("picker-square")
        .relative()
        .w_full()
        .h(px(150.))
        .rounded(px(4.))
        .overflow_hidden()
        .bg(pure)
        .cursor_crosshair()
        .child(div().absolute().inset_0().bg(linear_gradient(
            90.,
            linear_color_stop(gpui_kit::hsla(0., 0., 1., 1.), 0.),
            linear_color_stop(gpui_kit::hsla(0., 0., 1., 0.), 1.),
        )))
        .child(div().absolute().inset_0().bg(linear_gradient(
            180.,
            linear_color_stop(gpui_kit::hsla(0., 0., 0., 0.), 0.),
            linear_color_stop(gpui_kit::hsla(0., 0., 0., 1.), 1.),
        )))
        .child(
            div()
                .absolute()
                .left(relative(saturation))
                .top(relative(1. - value))
                .ml(px(-6.))
                .mt(px(-6.))
                .size(px(12.))
                .rounded_full()
                .border_2()
                .border_color(gpui_kit::white())
                .shadow_sm(),
        )
        .child(follow(
            Part::Square,
            open.square.clone(),
            open.held == Some(Part::Square),
        ))
        .on_mouse_down(MouseButton::Left, press(Part::Square));

    // Six spans of two stops each, since a gradient here has only two.
    let spans = (0..6).map(|span| {
        let from = rgba(hsv_to_rgb([span as f32 / 6., 1., 1.]));
        let to = rgba(hsv_to_rgb([((span + 1) as f32 / 6.).min(0.9999), 1., 1.]));
        div().flex_1().h_full().bg(linear_gradient(
            90.,
            linear_color_stop(from, 0.),
            linear_color_stop(to, 1.),
        ))
    });
    let strip = div()
        .id("picker-hue")
        .relative()
        .w_full()
        .h(px(14.))
        .cursor_pointer()
        .child(
            h_flex()
                .absolute()
                .inset_0()
                .rounded(px(3.))
                .overflow_hidden()
                .children(spans),
        )
        .child(
            div()
                .absolute()
                .top(px(-2.))
                .bottom(px(-2.))
                .left(relative(hue))
                .ml(px(-3.))
                .w(px(6.))
                .rounded(px(2.))
                .border_2()
                .border_color(gpui_kit::white())
                .shadow_sm(),
        )
        .child(follow(
            Part::Hue,
            open.strip.clone(),
            open.held == Some(Part::Hue),
        ))
        .on_mouse_down(MouseButton::Left, press(Part::Hue));

    let original = open.original;
    let space = open.space;
    let before = div()
        .id("picker-before")
        .flex_1()
        .h_full()
        .bg(rgba(from_space(original, space)))
        .cursor_pointer()
        .tooltip(|window, cx| {
            gpui_kit::component::tooltip::Tooltip::new("Back to the colour it was")
                .build(window, cx)
        })
        .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
            if let Some(picking) = &mut this.inspector.colour {
                picking.hsv = adopt(picking.hsv, from_space(original, space));
            }
            Picking::commit(this, window, cx);
            cx.notify();
        }));
    let compare = h_flex()
        .w(px(64.))
        .h(px(24.))
        .flex_none()
        .rounded(px(3.))
        .overflow_hidden()
        .border_1()
        .border_color(theme::hairline())
        .child(before)
        .child(div().flex_1().h_full().bg(rgba(hsv_to_rgb(hsv))));

    v_flex()
        .gap_2()
        .p_1()
        .child(square)
        .child(strip)
        .child(
            h_flex()
                .gap_2()
                .items_center()
                .child(compare)
                .child(
                    div()
                        .flex_none()
                        .text_size(px(11.))
                        .text_color(theme::faint())
                        .child("Hex"),
                )
                .child(div().flex_1().child(Input::new(&open.hex).small())),
        )
        .into_any_element()
}

fn rgba([r, g, b]: [f32; 3]) -> Rgba {
    Rgba {
        r: r.clamp(0., 1.),
        g: g.clamp(0., 1.),
        b: b.clamp(0., 1.),
        a: 1.,
    }
}

fn close(a: [f32; 3], b: [f32; 3]) -> bool {
    a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-4)
}

/// `srgb` as hue, saturation and value, keeping `was`'s hue where `srgb` has
/// none (grey) and its saturation too where it is black.
fn adopt(was: [f32; 3], srgb: [f32; 3]) -> [f32; 3] {
    let [h, s, v] = rgb_to_hsv(srgb);
    match (s > 1e-4, v > 1e-4) {
        (true, _) => [h, s, v],
        (false, true) => [was[0], s, v],
        (false, false) => [was[0], was[1], v],
    }
}

fn from_space(stored: [f32; 3], space: Space) -> [f32; 3] {
    match space {
        Space::Linear => stored.map(linear_to_srgb),
        Space::Srgb => stored,
    }
    .map(|c| c.clamp(0., 1.))
}

fn to_space(srgb: [f32; 3], space: Space) -> [f32; 3] {
    match space {
        Space::Linear => srgb.map(srgb_to_linear),
        Space::Srgb => srgb,
    }
}

fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1. / 2.4) - 0.055
    }
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.040_45 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn rgb_to_hsv([r, g, b]: [f32; 3]) -> [f32; 3] {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let delta = max - min;
    let hue = if delta <= 0. {
        0.
    } else if max == r {
        ((g - b) / delta).rem_euclid(6.)
    } else if max == g {
        (b - r) / delta + 2.
    } else {
        (r - g) / delta + 4.
    } / 6.;
    let saturation = if max <= 0. { 0. } else { delta / max };
    [hue, saturation, max]
}

fn hsv_to_rgb([h, s, v]: [f32; 3]) -> [f32; 3] {
    let sector = (h.rem_euclid(1.) * 6.).min(5.9999);
    let f = sector.fract();
    let (p, q, t) = (v * (1. - s), v * (1. - s * f), v * (1. - s * (1. - f)));
    match sector as u32 {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

fn hex_of(srgb: [f32; 3]) -> String {
    let [r, g, b] = srgb.map(|c| (c.clamp(0., 1.) * 255.).round() as u8);
    format!("#{r:02X}{g:02X}{b:02X}")
}

fn parse_hex(text: &str) -> Option<[f32; 3]> {
    let digits = text.trim().trim_start_matches('#');
    let digits: String = match digits.len() {
        3 => digits.chars().flat_map(|c| [c, c]).collect(),
        6 | 8 => digits[..6].to_owned(),
        _ => return None,
    };
    let channel = |at: usize| u8::from_str_radix(&digits[at..at + 2], 16).ok();
    Some([channel(0)?, channel(2)?, channel(4)?].map(|c| f32::from(c) / 255.))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_colour_survives_the_round_trip_through_the_picker() {
        for srgb in [
            [1., 0.5, 0.],
            [0.2, 0.4, 0.9],
            [0.5, 0.5, 0.5],
            [0., 0., 0.],
        ] {
            let back = hsv_to_rgb(rgb_to_hsv(srgb));
            assert!(close(back, srgb), "{srgb:?} came back {back:?}");
            let stored = to_space(srgb, Space::Linear);
            assert!(close(from_space(stored, Space::Linear), srgb));
        }
        assert_eq!(parse_hex("#ff8000"), Some([1., 128. / 255., 0.]));
        assert_eq!(hex_of([1., 128. / 255., 0.]), "#FF8000");
        assert_eq!(parse_hex("f80"), parse_hex("#FF8800"));
    }
}
