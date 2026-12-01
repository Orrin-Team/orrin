//! The strip that floats over the scene's top left: the transform tool, the
//! space it works in, and snapping. These are the controls used while looking
//! at the scene, so they sit on it rather than in a row that would take its
//! height from the viewport.
//!
//! The strip occludes the scene under it and stops the press, so a click on a
//! tool never also selects, orbits or starts a marquee behind it. While the
//! game is live the scene is the game's and the strip is not drawn.

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::{Selectable, Sizable, h_flex};
use gpui_kit::{
    AnyElement, Context, InteractiveElement, IntoElement, MouseButton, ParentElement,
    StatefulInteractiveElement, Styled, div, px,
};
use orrin_core::editor::state::{GizmoMode, GizmoSpace};

use crate::theme;
use crate::workspace::Workspace;

pub fn render(workspace: &Workspace, cx: &mut Context<Workspace>) -> AnyElement {
    let state = &workspace.session.state;
    let mode = state.gizmo_mode;
    let tool = |id: &'static str, icon: IconName, tip: &'static str, of: GizmoMode| {
        Button::new(id)
            .icon(icon)
            .ghost()
            .small()
            .selected(mode == of)
            .tooltip(tip)
            .on_click(cx.listener(move |this, _, _, cx| {
                this.session.state.gizmo_mode = of;
                cx.notify();
            }))
    };
    let world = state.gizmo_space == GizmoSpace::World;
    let snap = state.snap;

    h_flex()
        .id("tools")
        .absolute()
        .top(px(8.))
        .left(px(8.))
        .p(px(3.))
        .gap(px(2.))
        .items_center()
        .rounded(px(7.))
        .bg(theme::chrome())
        .border_1()
        .border_color(theme::hairline())
        .occlude()
        .on_hover(cx.listener(|this, hovered: &bool, _, _| this.set_over_tools(*hovered)))
        .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
        .on_mouse_down(MouseButton::Right, |_, _, cx| cx.stop_propagation())
        .child(tool(
            "select",
            IconName::MousePointer2,
            "Select (Q)",
            GizmoMode::Select,
        ))
        .child(tool("move", IconName::Move3d, "Move (W)", GizmoMode::Move))
        .child(tool(
            "rotate",
            IconName::Rotate3d,
            "Rotate (E)",
            GizmoMode::Rotate,
        ))
        .child(tool(
            "scale",
            IconName::Scale3d,
            "Scale (R)",
            GizmoMode::Scale,
        ))
        .child(div().w(px(1.)).h(px(16.)).mx(px(3.)).bg(theme::hairline()))
        .child(
            Button::new("space")
                .icon(if world {
                    IconName::Globe
                } else {
                    IconName::Box
                })
                .ghost()
                .small()
                .tooltip(if world { "World space" } else { "Local space" })
                .on_click(cx.listener(|this, _, _, cx| {
                    let space = &mut this.session.state.gizmo_space;
                    *space = match space {
                        GizmoSpace::World => GizmoSpace::Local,
                        GizmoSpace::Local => GizmoSpace::World,
                    };
                    cx.notify();
                })),
        )
        .child(
            Button::new("snap")
                .icon(IconName::Magnet)
                .ghost()
                .small()
                .selected(snap)
                .tooltip("Snap")
                .on_click(cx.listener(|this, _, _, cx| {
                    this.session.state.snap = !this.session.state.snap;
                    cx.notify();
                })),
        )
        .into_any_element()
}
