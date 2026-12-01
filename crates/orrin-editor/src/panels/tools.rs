//! The strip that floats over the scene's top left: the transform tool, the
//! space it works in, and snapping. These are the controls used while looking
//! at the scene, so they sit on it rather than in a row that would take its
//! height from the viewport.
//!
//! The top right holds how the scene is drawn — shading and the gizmos — over
//! an axis gizmo that shows which way the camera faces and, clicked, looks
//! down that axis, as Unity's Scene view overlays do. The gizmo is GPUI's
//! drawing over the frame, so it costs the renderer nothing.
//!
//! Each of them occludes the scene under it and stops the press, so a click on
//! a tool never also selects, orbits or starts a marquee behind it. While the
//! game is live the scene is the game's and none of them is drawn.

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::menu::{DropdownMenu as _, PopupMenuItem};
use gpui_kit::component::{Sizable, h_flex};
use gpui_kit::{
    AnyElement, Context, FontWeight, Hsla, InteractiveElement, IntoElement, MouseButton,
    ParentElement, StatefulInteractiveElement, Styled, div, point, px,
};
use orrin_core::editor::state::{GizmoMode, GizmoSpace};
use orrin_core::gfx::vulkan::wireframe::Wireframe;
use orrin_core::scene::Camera;

use crate::theme;
use crate::workspace::Workspace;

pub fn render(workspace: &Workspace, cx: &mut Context<Workspace>) -> AnyElement {
    let state = &workspace.session.state;
    let mode = state.gizmo_mode;
    let tool = |id: &'static str, icon: IconName, tip: &'static str, of: GizmoMode| {
        // The tool in use is filled with the accent, as Unity's is: a ghost
        // button's own selected shade is the toolbar's raised grey, which
        // nobody can find at a glance.
        Button::new(id)
            .icon(icon)
            .small()
            .when(mode == of, |this| this.primary())
            .when(mode != of, |this| this.ghost())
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
        .bg(theme::overlay())
        .border_1()
        .border_color(theme::pressed())
        .occlude()
        .on_hover(cx.listener(|this, hovered: &bool, _, _| this.set_over_tools(*hovered)))
        .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
        .on_mouse_down(MouseButton::Right, |_, _, cx| cx.stop_propagation())
        .child(tool(
            "select",
            IconName::MousePointer2,
            "Select (Q or 1)",
            GizmoMode::Select,
        ))
        .child(tool(
            "move",
            IconName::Move3d,
            "Move (W or 2)",
            GizmoMode::Move,
        ))
        .child(tool(
            "rotate",
            IconName::Rotate3d,
            "Rotate (E or 3)",
            GizmoMode::Rotate,
        ))
        .child(tool(
            "scale",
            IconName::Scale3d,
            "Scale (R or 4)",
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
                .small()
                .when(snap, |this| this.primary())
                .when(!snap, |this| this.ghost())
                .tooltip("Snap")
                .on_click(cx.listener(|this, _, _, cx| {
                    this.session.state.snap = !this.session.state.snap;
                    cx.notify();
                })),
        )
        .into_any_element()
}

/// A way to the assets from the scene's foot, as Unreal's Content button is.
pub fn content_button(cx: &mut Context<Workspace>) -> AnyElement {
    div()
        .id("content-button")
        .absolute()
        .bottom(px(8.))
        .left(px(8.))
        .occlude()
        .on_hover(cx.listener(|this, hovered: &bool, _, _| this.set_over_tools(*hovered)))
        .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
        .child(
            Button::new("content")
                .icon(IconName::Folder)
                .label("Content")
                .xsmall()
                .ghost()
                .tooltip("Assets (Ctrl+Space)")
                .on_click(cx.listener(|this, _, window, cx| {
                    this.layouts.show(crate::layout::Kind::Assets, window, cx);
                    cx.notify();
                })),
        )
        .rounded(px(7.))
        .p(px(3.))
        .bg(theme::overlay())
        .border_1()
        .border_color(theme::pressed())
        .into_any_element()
}

/// Shading and gizmo menus, at the scene's top right.
pub fn view_menus(workspace: &Workspace, cx: &mut Context<Workspace>) -> AnyElement {
    let state = &workspace.session.state;
    let shading = match state.wireframe {
        None => "Lit",
        Some(Wireframe::OverShaded) => "Shaded wireframe",
        Some(Wireframe::Alone) => "Wireframe",
    };
    let weak = cx.entity().downgrade();
    let current = state.wireframe;
    let shading_menu = {
        let weak = weak.clone();
        Button::new("shading")
            .label(shading)
            .ghost()
            .xsmall()
            .dropdown_caret(true)
            .dropdown_menu_with_anchor(gpui_kit::Anchor::TopRight, move |menu, _, _| {
                let pick = |label: &'static str, mode: Option<Wireframe>| {
                    let weak = weak.clone();
                    PopupMenuItem::new(label)
                        .checked(current == mode)
                        .on_click(move |_, _, cx| {
                            let _ = weak.update(cx, |this, cx| {
                                this.session.state.wireframe = mode;
                                cx.notify();
                            });
                        })
                };
                menu.item(pick("Lit", None))
                    .item(pick("Shaded wireframe", Some(Wireframe::OverShaded)))
                    .item(pick("Wireframe", Some(Wireframe::Alone)))
            })
    };
    let (colliders, linked, steps) = (state.show_colliders, state.scale_linked, state.snap_steps);
    let gizmo_menu = Button::new("gizmos")
        .label("Gizmos")
        .ghost()
        .xsmall()
        .dropdown_caret(true)
        .dropdown_menu_with_anchor(gpui_kit::Anchor::TopRight, move |menu, _, _| {
            let flip = |label: &'static str, on: bool, f: fn(&mut Workspace)| {
                let weak = weak.clone();
                PopupMenuItem::new(label)
                    .checked(on)
                    .on_click(move |_, _, cx| {
                        let _ = weak.update(cx, |this, cx| {
                            f(this);
                            cx.notify();
                        });
                    })
            };
            menu.item(flip("Every collider's outline", colliders, |this| {
                this.session.state.show_colliders = !this.session.state.show_colliders
            }))
            .item(flip("Scale all axes together", linked, |this| {
                this.session.state.scale_linked = !this.session.state.scale_linked
            }))
            .item(PopupMenuItem::separator())
            .item(PopupMenuItem::label(format!(
                "Snap: {} m, {}°, ×{}",
                steps.translate, steps.rotate, steps.scale
            )))
        });
    h_flex()
        .id("view-menus")
        .absolute()
        .top(px(8.))
        .right(px(8.))
        .p(px(3.))
        .gap(px(2.))
        .rounded(px(7.))
        .bg(theme::overlay())
        .border_1()
        .border_color(theme::pressed())
        .occlude()
        .on_hover(cx.listener(|this, hovered: &bool, _, _| this.set_over_tools(*hovered)))
        .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
        .on_mouse_down(MouseButton::Right, |_, _, cx| cx.stop_propagation())
        .child(shading_menu)
        .child(gizmo_menu)
        .into_any_element()
}

const GIZMO: f32 = 76.;
const ARM: f32 = 26.;

/// The world's axes as the camera sees them. A coloured end is the positive
/// axis and carries its letter; a clicked end puts the camera on that side of
/// what it orbits, looking back across it.
pub fn axes(workspace: &Workspace, cx: &mut Context<Workspace>) -> AnyElement {
    let view = workspace.runtime.world.resource::<Camera>().view();
    let centre = GIZMO / 2.;
    let mut ends: Vec<(usize, f32, f32, f32, bool)> = Vec::with_capacity(6);
    for axis in 0..3 {
        let world = glam::Vec3::AXES[axis];
        for positive in [true, false] {
            let along = if positive { world } else { -world };
            let seen = view.transform_vector3(along);
            ends.push((
                axis,
                centre + seen.x * ARM,
                centre - seen.y * ARM,
                seen.z,
                positive,
            ));
        }
    }
    // Back to front, so the nearer ends draw over the farther.
    ends.sort_by(|a, b| a.3.total_cmp(&b.3));
    let lines: Vec<(f32, f32, Hsla)> = ends
        .iter()
        .filter(|end| end.4)
        .map(|&(axis, x, y, _, _)| (x, y, theme::axis(axis)))
        .collect();
    let arms = gpui_kit::canvas(
        |_, _, _| {},
        move |bounds, _, window, _| {
            let origin = bounds.origin;
            for &(x, y, colour) in &lines {
                let mut path = gpui_kit::PathBuilder::stroke(px(1.5));
                path.move_to(origin + point(px(centre), px(centre)));
                path.line_to(origin + point(px(x), px(y)));
                if let Ok(path) = path.build() {
                    window.paint_path(path, colour);
                }
            }
        },
    )
    .absolute()
    .size_full();
    let dots = ends.into_iter().map(|(axis, x, y, _, positive)| {
        let colour = theme::axis(axis);
        let size = if positive { 15. } else { 10. };
        let letter = ["X", "Y", "Z"][axis];
        div()
            .id(("axis", axis * 2 + usize::from(positive)))
            .absolute()
            .left(px(x - size / 2.))
            .top(px(y - size / 2.))
            .size(px(size))
            .rounded_full()
            .flex()
            .items_center()
            .justify_center()
            .cursor_pointer()
            .when(positive, |this| {
                this.bg(colour)
                    .text_size(px(9.))
                    .font_weight(FontWeight::BOLD)
                    .text_color(theme::chrome())
                    .child(letter)
            })
            .when(!positive, |this| {
                this.bg(theme::overlay())
                    .border_1()
                    .border_color(colour.opacity(0.7))
            })
            .hover(|this| this.border_2().border_color(theme::text()))
            .on_click(cx.listener(move |this, _, _, cx| {
                let mut side = glam::Vec3::AXES[axis];
                if !positive {
                    side = -side;
                }
                this.look_from(side);
                cx.notify();
            }))
    });
    div()
        .id("axes")
        .absolute()
        .top(px(44.))
        .right(px(8.))
        .size(px(GIZMO))
        .rounded_full()
        .hover(|this| this.bg(theme::overlay().opacity(0.5)))
        .occlude()
        .on_hover(cx.listener(|this, hovered: &bool, _, _| this.set_over_tools(*hovered)))
        .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
        .on_mouse_down(MouseButton::Right, |_, _, cx| cx.stop_propagation())
        .child(arms)
        .children(dots)
        .into_any_element()
}

use gpui_kit::prelude::FluentBuilder as _;
