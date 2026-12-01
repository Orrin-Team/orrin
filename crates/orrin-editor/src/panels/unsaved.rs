//! The one question the editor asks before it loses work: the scene has
//! unsaved changes, and something — quitting, or opening another scene — would
//! replace it. The question and its answers are `EditorState`'s
//! (`pending_close`, `pending_open`); this draws them over a dimmed window,
//! with Save the primary answer.

use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::{Sizable, h_flex, v_flex};
use gpui_kit::{
    AnyElement, Context, FontWeight, InteractiveElement, IntoElement, MouseButton, ParentElement,
    SharedString, Styled, div, px,
};
use orrin_core::editor::state::OpenChoice;

use crate::theme;
use crate::workspace::Workspace;

enum Asking {
    Close,
    Open(String),
}

pub fn render(workspace: &Workspace, cx: &mut Context<Workspace>) -> Option<AnyElement> {
    let state = &workspace.session.state;
    let asking = if state.pending_close() {
        Asking::Close
    } else {
        Asking::Open(state.pending_open()?.to_owned())
    };
    let (title, action): (SharedString, &str) = match &asking {
        Asking::Close => ("Save changes before quitting?".into(), "Quit"),
        Asking::Open(path) => {
            let name = std::path::Path::new(path)
                .file_name()
                .map_or_else(|| path.clone(), |name| name.to_string_lossy().into_owned());
            (
                format!("Save changes before opening {name}?").into(),
                "Open",
            )
        }
    };
    let closing = matches!(asking, Asking::Close);
    let answer = move |this: &mut Workspace, choice: OpenChoice| {
        if closing {
            this.session.state.resolve_close(choice);
        } else {
            this.session.state.resolve_open(choice);
        }
    };

    let card = v_flex()
        .w(px(380.))
        .p_4()
        .gap_3()
        .rounded(px(10.))
        .bg(theme::raised())
        .border_1()
        .border_color(theme::hairline())
        .child(
            div()
                .text_color(theme::text())
                .font_weight(FontWeight::MEDIUM)
                .child(title),
        )
        .child(
            div()
                .text_color(theme::muted())
                .child("The scene has changes that are not saved. Without saving, they are lost."),
        )
        .child(
            h_flex()
                .pt_1()
                .gap_2()
                .child(
                    Button::new("discard")
                        .label(format!("{action} without saving"))
                        .ghost()
                        .small()
                        .on_click(cx.listener(move |this, _, _, cx| {
                            answer(this, OpenChoice::Discard);
                            cx.notify();
                        })),
                )
                .child(div().flex_1())
                .child(
                    Button::new("cancel")
                        .label("Cancel")
                        .ghost()
                        .small()
                        .on_click(cx.listener(move |this, _, _, cx| {
                            answer(this, OpenChoice::Cancel);
                            cx.notify();
                        })),
                )
                .child(
                    Button::new("save")
                        .label("Save")
                        .primary()
                        .small()
                        .on_click(cx.listener(move |this, _, _, cx| {
                            answer(this, OpenChoice::SaveFirst);
                            cx.notify();
                        })),
                ),
        );

    Some(
        div()
            .id("unsaved")
            .absolute()
            .inset_0()
            .flex()
            .items_center()
            .justify_center()
            .bg(gpui_kit::rgba(0x0000_0080))
            .occlude()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .child(card)
            .into_any_element(),
    )
}
