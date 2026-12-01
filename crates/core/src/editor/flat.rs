//! The 2D vocabulary of the viewport's logic: points and offsets on screen, in
//! points, as `glam::Vec2`, a rectangle of them, and a colour.
//!
//! The gizmo, picking and the rect tool are drawn by the engine's gizmo pass
//! and hosted by both the egui and the GPUI editor, so they cannot speak either
//! toolkit's types. Each host converts at its own boundary.

use glam::Vec2;

/// An axis-aligned rectangle, `min` its top left with y down.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub min: Vec2,
    pub max: Vec2,
}

impl Rect {
    pub fn from_min_size(min: Vec2, size: Vec2) -> Self {
        Self {
            min,
            max: min + size,
        }
    }

    pub fn size(&self) -> Vec2 {
        self.max - self.min
    }

    pub fn width(&self) -> f32 {
        self.max.x - self.min.x
    }

    pub fn height(&self) -> f32 {
        self.max.y - self.min.y
    }

    pub fn aspect_ratio(&self) -> f32 {
        self.width() / self.height()
    }

    /// Edges included.
    pub fn contains(&self, point: Vec2) -> bool {
        self.min.x <= point.x
            && point.x <= self.max.x
            && self.min.y <= point.y
            && point.y <= self.max.y
    }
}

/// sRGB, unpremultiplied, eight bits a channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Colour([u8; 4]);

impl Colour {
    pub const fn from_rgb(r: u8, g: u8, b: u8) -> Self {
        Self([r, g, b, 255])
    }

    pub const fn from_rgba_unmultiplied(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self([r, g, b, a])
    }

    pub const fn to_array(self) -> [u8; 4] {
        self.0
    }

    /// `t` of the way to `other`, channel by channel in sRGB as stored.
    pub fn lerp(self, other: Self, t: f32) -> Self {
        let channel = |i: usize| ((1.0 - t) * self.0[i] as f32 + t * other.0[i] as f32 + 0.5) as u8;
        Self([channel(0), channel(1), channel(2), channel(3)])
    }
}
