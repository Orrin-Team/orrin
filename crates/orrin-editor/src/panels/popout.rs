//! A list that floats over the panel it was opened from — Unity's object
//! picker and Add Component window, kept beside the field rather than in a
//! window of their own — instead of opening in the panel's flow, which pushed
//! everything under it down and fought the panel for the scroll wheel.
//!
//! It is drawn deferred, over everything else, from where it sits in layout,
//! so it opens under its trigger and is moved back inside the window when it
//! would leave it. It occludes what is under it, so the wheel scrolls the list
//! and never the panel behind. A press anywhere outside it, or Escape, puts it
//! away.
//!
//! Its trigger is outside it, so a click on the trigger of an open list first
//! puts the list away and would then open it again: [`Closed`] remembers what
//! was just put away, for the trigger to tell the two apart.

use std::time::{Duration, Instant};

use gpui_kit::{
    AnyElement, Context, InteractiveElement, IntoElement, KeyDownEvent, ParentElement, Pixels,
    Styled, Window, anchored, deferred, div, px,
};

use crate::theme;
use crate::workspace::Workspace;

/// What was last put away by a press outside it, and when.
#[derive(Default)]
pub struct Closed(Option<(String, Instant)>);

impl Closed {
    pub fn record(&mut self, key: &str) {
        self.0 = Some((key.to_owned(), Instant::now()));
    }

    /// Whether `key` was put away by the press that is now clicking its
    /// trigger, which should leave it closed.
    pub fn just(&self, key: &str) -> bool {
        self.0
            .as_ref()
            .is_some_and(|(closed, at)| closed == key && at.elapsed() < Duration::from_millis(300))
    }
}

/// `content` floating under where this element is laid out, `width` wide;
/// `close` puts it away.
pub fn popout(
    width: Pixels,
    content: AnyElement,
    close: impl Fn(&mut Workspace, &mut Window, &mut Context<Workspace>) + 'static,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let close = std::rc::Rc::new(close);
    let on_key = close.clone();
    // An anchored element is placed at the top of its container rather than
    // after what precedes it, so a box of its own in the flow is what puts it
    // under the trigger.
    div()
        .w_full()
        .child(
            deferred(
                anchored().snap_to_window_with_margin(px(8.)).child(
                    div()
                        .occlude()
                        .mt_1()
                        .w(width)
                        .p_1()
                        .rounded(px(8.))
                        .bg(theme::popover())
                        .border_1()
                        .border_color(theme::hairline())
                        .shadow_lg()
                        .on_mouse_down_out(cx.listener(move |this, _, window, cx| {
                            close(this, window, cx);
                            cx.notify();
                        }))
                        .on_key_down(cx.listener(move |this, event: &KeyDownEvent, window, cx| {
                            if event.keystroke.key == "escape" {
                                on_key(this, window, cx);
                                cx.stop_propagation();
                                cx.notify();
                            }
                        }))
                        .child(content),
                ),
            )
            .with_priority(1),
        )
        .into_any_element()
}
