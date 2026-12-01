//! A material on the renderer's own sphere, for a panel that shows one: the
//! inspector's material and the shader being written.
//!
//! The sphere is `material_preview`'s, drawn by the frame through the
//! material's own pipeline, so it is the material exactly as the scene draws
//! it. The renderer keeps the picture on the GPU; the frame reads it back at
//! most twice a second, and at once after a drag or a change of material,
//! which is what a 320² image costs to show in GPUI. A panel draws only when
//! notified, so the frame asks for the sphere each time rather than the panel.

use std::time::{Duration, Instant};

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, Context, InteractiveElement, IntoElement, MouseButton, MouseDownEvent,
    MouseMoveEvent, ParentElement, Pixels, Point, Styled, div, px,
};
use orrin_core::gfx::vulkan::VulkanRenderer;
use orrin_core::gfx::vulkan::material_preview::{self, Orbit, Subject, Viewer};
use orrin_core::scene::MaterialHandle;

use crate::previews::{self, Picture};
use crate::theme;
use crate::workspace::Workspace;

pub struct Sphere {
    viewer: Viewer,
    material: Option<MaterialHandle>,
    orbit: Orbit,
    picture: Option<Picture>,
    read_at: Option<Instant>,
    read_now: bool,
    dragging: Option<Point<Pixels>>,
    /// Whether a panel drew the sphere since the frame last asked, so one put
    /// away stops costing the renderer anything.
    wanted: bool,
}

impl Sphere {
    pub fn new(viewer: Viewer) -> Self {
        Self {
            viewer,
            material: None,
            orbit: Orbit::default(),
            picture: None,
            read_at: None,
            read_now: true,
            dragging: None,
            wanted: false,
        }
    }

    /// The material to draw, from the panel showing the sphere.
    pub fn show(&mut self, material: Option<MaterialHandle>) {
        if material != self.material {
            self.material = material;
            self.read_now = true;
        }
        self.wanted = true;
    }

    /// Stop asking for the sphere, until a panel shows it again.
    pub fn put_away(&mut self) {
        self.wanted = false;
    }

    /// What the frame asks the renderer to draw for this view.
    pub fn subject(&self) -> Option<Subject> {
        let material = self.material.filter(|_| self.wanted)?;
        Some(Subject {
            material,
            orbit: self.orbit,
        })
    }

    pub fn viewer(&self) -> Viewer {
        self.viewer
    }

    /// Read the sphere back if it is due. Whether the picture changed.
    pub fn refresh(&mut self, renderer: &mut VulkanRenderer) -> bool {
        let due = self.read_now
            || self
                .read_at
                .is_none_or(|at| at.elapsed() >= Duration::from_millis(500));
        if self.subject().is_none() || !due {
            return false;
        }
        let Some(rgba) = renderer.read_material_preview(self.viewer) else {
            return false;
        };
        self.read_now = false;
        self.read_at = Some(Instant::now());
        let side = material_preview::SIZE;
        self.picture = previews::from_rgba(rgba, side, side);
        self.picture.is_some()
    }

    /// The sphere, `side` points square, turned by dragging across it.
    /// `this` finds the sphere in the workspace for the drag to turn.
    pub fn element(
        &self,
        id: &'static str,
        side: f32,
        this: fn(&mut Workspace) -> Option<&mut Sphere>,
        cx: &mut Context<Workspace>,
    ) -> AnyElement {
        div()
            .id(id)
            .size(px(side))
            .flex_none()
            .rounded(px(6.))
            .bg(theme::chrome())
            .cursor_grab()
            .overflow_hidden()
            .map(|el| match self.picture.clone() {
                Some(picture) => el.child(gpui_kit::img(picture).size_full()),
                None => el.flex().items_center().justify_center().child(
                    div()
                        .text_size(px(11.))
                        .text_color(theme::faint())
                        .child("Drawing…"),
                ),
            })
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |workspace, event: &MouseDownEvent, _, cx| {
                    if let Some(sphere) = this(workspace) {
                        sphere.dragging = Some(event.position);
                    }
                    cx.stop_propagation();
                }),
            )
            .on_mouse_move(
                cx.listener(move |workspace, event: &MouseMoveEvent, _, cx| {
                    let Some(sphere) = this(workspace) else {
                        return;
                    };
                    let (Some(from), true) = (
                        sphere.dragging,
                        event.pressed_button == Some(MouseButton::Left),
                    ) else {
                        sphere.dragging = None;
                        return;
                    };
                    let delta = event.position - from;
                    sphere.dragging = Some(event.position);
                    sphere.orbit = sphere
                        .orbit
                        .dragged([f32::from(delta.x), f32::from(delta.y)]);
                    sphere.read_now = true;
                    cx.notify();
                }),
            )
            .into_any_element()
    }
}
