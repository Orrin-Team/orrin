//! The stencil volumes deferred lighting gives each point and spot light: the
//! meshes, where each light's stands, which lights the view can see, and the
//! screen rectangle a light's draws are cut to (`vulkan::deferred` draws them).
//!
//! **A volume contains its light's reach.** A point light reaches no further
//! than its range, where `attenuate` in `lights.glsl` ends, and a spot no
//! further than that inside its outer cone. Every pixel the volume does not
//! cover goes unlit by the light, so a volume that cut into the reach would be
//! a hard edge where the falloff should fade out. The meshes are therefore
//! circumscribed, never inscribed: the sphere is a subdivided icosahedron
//! pushed out until its flattest face touches the unit sphere, and the cone a
//! sixteen-sided pyramid whose sides touch the round cone it stands for. Both
//! reach a little past the light, which costs pixels the falloff gives
//! nothing to and is right there, since the light is zero at its edge.
//!
//! A spot's cone runs from the light to a base a range ahead, which holds the
//! cap of its reach: a point at the range and inside the cone is no further
//! along the axis than the range. Past a 45 degree pyramid the cone grows
//! faster than the sphere it is inside, so a wider spot takes the sphere.
//!
//! **Visibility** is the light's range sphere against the camera's frustum, as
//! the cluster binning tests it (`gfx::clusters`), over the lights the frame
//! already extracted. A light whose sphere is wholly off screen, behind the
//! near plane or past the far one draws nothing. The **rectangle** is that
//! sphere's view-space box projected, narrowed for a spot by its cone's own
//! corners; a sphere reaching the near plane claims the whole screen, since its
//! box then has corners behind the eye. Both tests are conservative: a
//! rectangle may hold pixels the light misses, never miss one it reaches.
//!
//! **Channels.** The G-buffer keeps two of an object's light channels
//! (`gbuffer.glsl`), so a light is planned with its mask narrowed to those
//! two: in neither, it lights nothing on this path and is not planned; in
//! one, its volume tests each pixel's channels (`vulkan::deferred`). Each
//! volume also says whether its light has a shadow this frame, which picks
//! the lighting variant with the lookups compiled out when it has none.
//!
//! Nothing here takes a `Device`, so the property everything rests on, that a
//! volume and a rectangle each contain the reach, is asserted in CI.

use std::ops::Range;

use glam::{Mat4, Quat, Vec3, Vec4Swizzles};

use super::punctual::LightKind;
use super::{MAX_POINT_LIGHTS, MAX_SPOT_LIGHTS, SceneLighting};

/// The light channels the G-buffer keeps: a light whose mask covers both
/// lights every pixel its volume counts.
pub const KEPT_CHANNELS: u32 = 0b11;

/// Sides of the cone's base.
const CONE_SIDES: usize = 16;

/// The widest a spot's cone may be, as the tangent of its half angle once
/// circumscribed, before the sphere is the smaller volume to draw.
const WIDEST_CONE: f32 = 1.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// A unit sphere's circumscribed mesh, at the light, scaled by its range.
    Sphere,
    /// A unit cone's: apex at the origin, base at `z = -1` around a unit
    /// circle, turned so `-z` is the spot's axis.
    Cone,
}

/// Both meshes as one triangle list, each triangle wound counter-clockwise
/// seen from outside, so the faces toward the camera are the rasteriser's
/// front faces under the camera's projection.
pub struct VolumeMeshes {
    pub vertices: Vec<[f32; 3]>,
    pub sphere: Range<u32>,
    pub cone: Range<u32>,
}

pub fn meshes() -> VolumeMeshes {
    let mut vertices = sphere();
    let sphere = 0..vertices.len() as u32;
    vertices.extend(cone());
    let cone = sphere.end..vertices.len() as u32;
    VolumeMeshes {
        vertices,
        sphere,
        cone,
    }
}

/// One visible light's volume and where its draws are cut to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightVolume {
    pub kind: LightKind,
    /// Its row in the frame's point or spot lights.
    pub index: u32,
    pub shape: Shape,
    /// The shape's mesh to world.
    pub model: Mat4,
    /// What of the view its reach can cover, as fractions of it: `[left, top,
    /// right, bottom]`, top down as the framebuffer is.
    pub rect: [f32; 4],
    /// Which of [`KEPT_CHANNELS`] it lights, never none.
    pub channels: u32,
    /// Whether it has a shadow view this frame.
    pub shadowed: bool,
}

/// This frame's visible lights, kept between frames for the allocation.
#[derive(Default)]
pub struct LightVolumes {
    pub volumes: Vec<LightVolume>,
}

impl LightVolumes {
    /// The lights of `lighting` a camera with `view` and the unjittered `proj`
    /// sees between `near` and `far`, each with its volume, leaving out those
    /// in none of [`KEPT_CHANNELS`]. `shadowed` says whether a light, by kind
    /// and row, has a shadow view this frame.
    pub fn plan(
        &mut self,
        lighting: &SceneLighting,
        view: Mat4,
        proj: Mat4,
        near: f32,
        far: f32,
        shadowed: impl Fn(LightKind, usize) -> bool,
    ) {
        self.volumes.clear();
        let camera = Camera {
            view,
            proj,
            near,
            far,
        };
        for (index, light) in lighting
            .point_lights
            .iter()
            .take(MAX_POINT_LIGHTS)
            .enumerate()
        {
            let channels = light.channels & KEPT_CHANNELS;
            if channels == 0 {
                continue;
            }
            let range = light.range.max(1e-4);
            if let Some(rect) = camera.sphere_rect(light.position, range) {
                self.volumes.push(LightVolume {
                    kind: LightKind::Point,
                    index: index as u32,
                    shape: Shape::Sphere,
                    model: Mat4::from_scale_rotation_translation(
                        Vec3::splat(range),
                        Quat::IDENTITY,
                        light.position,
                    ),
                    rect,
                    channels,
                    shadowed: shadowed(LightKind::Point, index),
                });
            }
        }
        for (index, light) in lighting
            .spot_lights
            .iter()
            .take(MAX_SPOT_LIGHTS)
            .enumerate()
        {
            let channels = light.channels & KEPT_CHANNELS;
            if channels == 0 {
                continue;
            }
            let range = light.range.max(1e-4);
            let Some(mut rect) = camera.sphere_rect(light.position, range) else {
                continue;
            };
            let cosine = light.outer_cos.clamp(-1.0, 1.0);
            let tangent = (1.0 - cosine * cosine).sqrt() / cosine;
            let (shape, model) = if cosine > 0.0 && tangent * cone_apothem_scale() <= WIDEST_CONE {
                let model = Mat4::from_scale_rotation_translation(
                    Vec3::new(range * tangent, range * tangent, range),
                    Quat::from_rotation_arc(Vec3::NEG_Z, light.direction.normalize_or(Vec3::NEG_Z)),
                    light.position,
                );
                if let Some(cone) =
                    camera.points_rect(cone_corners().map(|p| model.transform_point3(p)))
                {
                    rect = intersect(rect, cone);
                }
                (Shape::Cone, model)
            } else {
                (
                    Shape::Sphere,
                    Mat4::from_scale_rotation_translation(
                        Vec3::splat(range),
                        Quat::IDENTITY,
                        light.position,
                    ),
                )
            };
            if rect[0] >= rect[2] || rect[1] >= rect[3] {
                continue;
            }
            self.volumes.push(LightVolume {
                kind: LightKind::Spot,
                index: index as u32,
                shape,
                model,
                rect,
                channels,
                shadowed: shadowed(LightKind::Spot, index),
            });
        }
    }
}

/// `rect` in pixels of a view `extent` across, as a scissor's offset and
/// extent, or `None` where it covers no pixel. Widened by a pixel each way for
/// the subpixel jitter the frame is rasterised with and the rectangle is not.
pub fn scissor(rect: [f32; 4], extent: [u32; 2]) -> Option<([u32; 2], [u32; 2])> {
    let low = |fraction: f32, size: u32| ((fraction * size as f32).floor() - 1.0).max(0.0) as u32;
    let high = |fraction: f32, size: u32| {
        ((fraction * size as f32).ceil() + 1.0).clamp(0.0, size as f32) as u32
    };
    let (left, top) = (low(rect[0], extent[0]), low(rect[1], extent[1]));
    let (right, bottom) = (high(rect[2], extent[0]), high(rect[3], extent[1]));
    (right > left && bottom > top).then_some(([left, top], [right - left, bottom - top]))
}

struct Camera {
    view: Mat4,
    proj: Mat4,
    near: f32,
    far: f32,
}

impl Camera {
    /// The rectangle a sphere can cover, or `None` if it lies wholly off
    /// screen, behind the near plane or past the far one.
    fn sphere_rect(&self, position: Vec3, radius: f32) -> Option<[f32; 4]> {
        let center = self.view.transform_point3(position);
        let depth = -center.z;
        if depth + radius < self.near || depth - radius > self.far {
            return None;
        }
        if depth - radius <= self.near {
            return Some([0.0, 0.0, 1.0, 1.0]);
        }
        let corners = std::array::from_fn::<_, 8, _>(|corner| {
            center
                + Vec3::new(
                    if corner & 1 == 0 { -radius } else { radius },
                    if corner & 2 == 0 { -radius } else { radius },
                    if corner & 4 == 0 { -radius } else { radius },
                )
        });
        self.view_points_rect(&corners)
    }

    /// The rectangle world points' hull can cover, or `None` if any of them is
    /// not in front of the near plane, where a projection says nothing.
    fn points_rect<const N: usize>(&self, points: [Vec3; N]) -> Option<[f32; 4]> {
        let points = points.map(|p| self.view.transform_point3(p));
        if points.iter().any(|p| -p.z <= self.near) {
            return None;
        }
        Some(self.view_points_rect(&points).unwrap_or([0.0; 4]))
    }

    /// View-space points in front of the near plane, projected and boxed, or
    /// `None` if the box is wholly off screen.
    fn view_points_rect(&self, points: &[Vec3]) -> Option<[f32; 4]> {
        let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
        for &point in points {
            let clip = self.proj * point.extend(1.0);
            let ndc = clip.xy() / clip.w;
            for axis in 0..2 {
                lo[axis] = lo[axis].min(ndc[axis]);
                hi[axis] = hi[axis].max(ndc[axis]);
            }
        }
        if lo[0] > 1.0 || hi[0] < -1.0 || lo[1] > 1.0 || hi[1] < -1.0 {
            return None;
        }
        let fraction = |ndc: f32| (ndc * 0.5 + 0.5).clamp(0.0, 1.0);
        Some([
            fraction(lo[0]),
            fraction(lo[1]),
            fraction(hi[0]),
            fraction(hi[1]),
        ])
    }
}

fn intersect(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ]
}

/// How far a base corner stands from the axis for the base's sides to touch
/// the unit circle.
fn cone_apothem_scale() -> f32 {
    1.0 / (std::f32::consts::PI / CONE_SIDES as f32).cos()
}

/// The cone's apex and base corners, which its hull is.
fn cone_corners() -> [Vec3; CONE_SIDES + 1] {
    std::array::from_fn(|i| {
        if i == 0 {
            Vec3::ZERO
        } else {
            let angle = (i - 1) as f32 * std::f32::consts::TAU / CONE_SIDES as f32;
            Vec3::new(angle.cos(), angle.sin(), 0.0) * cone_apothem_scale() - Vec3::Z
        }
    })
}

/// A triangle turned, if it must be, to wind counter-clockwise seen from away
/// from `inside`.
fn outward(triangle: [Vec3; 3], inside: Vec3) -> [Vec3; 3] {
    let [a, b, c] = triangle;
    let normal = (b - a).cross(c - a);
    if normal.dot(a - inside) < 0.0 {
        [a, c, b]
    } else {
        triangle
    }
}

fn cone() -> Vec<[f32; 3]> {
    let corners = cone_corners();
    let inside = Vec3::new(0.0, 0.0, -0.5);
    let mut triangles = Vec::with_capacity(2 * CONE_SIDES - 2);
    for side in 0..CONE_SIDES {
        let next = (side + 1) % CONE_SIDES;
        triangles.push(outward(
            [corners[0], corners[1 + side], corners[1 + next]],
            inside,
        ));
    }
    for side in 1..CONE_SIDES - 1 {
        triangles.push(outward(
            [corners[1], corners[1 + side], corners[2 + side]],
            inside,
        ));
    }
    triangles
        .into_iter()
        .flatten()
        .map(|v| v.to_array())
        .collect()
}

/// An icosahedron split once, its corners on the unit sphere, then pushed out
/// until the face nearest the centre touches it.
fn sphere() -> Vec<[f32; 3]> {
    let phi = (1.0 + 5f32.sqrt()) * 0.5;
    let mut corners = Vec::with_capacity(12);
    for a in [-1.0, 1.0] {
        for b in [-phi, phi] {
            corners.push(Vec3::new(a, b, 0.0).normalize());
            corners.push(Vec3::new(0.0, a, b).normalize());
            corners.push(Vec3::new(b, 0.0, a).normalize());
        }
    }
    // A face is three corners an edge apart from one another.
    let edge = corners[0].distance(
        *corners[1..]
            .iter()
            .min_by(|p, q| {
                corners[0]
                    .distance(**p)
                    .total_cmp(&corners[0].distance(**q))
            })
            .unwrap(),
    );
    let adjacent = |p: Vec3, q: Vec3| (p.distance(q) - edge).abs() < 1e-3;
    let mut faces = Vec::with_capacity(20);
    for i in 0..12 {
        for j in i + 1..12 {
            for k in j + 1..12 {
                let (a, b, c) = (corners[i], corners[j], corners[k]);
                if adjacent(a, b) && adjacent(b, c) && adjacent(a, c) {
                    faces.push([a, b, c]);
                }
            }
        }
    }
    debug_assert_eq!(faces.len(), 20);

    let mut triangles = Vec::with_capacity(80);
    for [a, b, c] in faces {
        let (ab, bc, ca) = (
            (a + b).normalize(),
            (b + c).normalize(),
            (c + a).normalize(),
        );
        for triangle in [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]] {
            triangles.push(outward(triangle, Vec3::ZERO));
        }
    }
    let inradius = triangles
        .iter()
        .map(|[a, b, c]| (b - a).cross(c - a).normalize().dot(*a))
        .fold(f32::MAX, f32::min);
    triangles
        .into_iter()
        .flatten()
        .map(|v| (v / inradius).to_array())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx::{PointLight, SpotLight};
    use crate::scene::Camera as SceneCamera;

    const EXTENT: [u32; 2] = [1600, 900];

    struct Rng(u32);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            (self.0 % 100_000) as f32 / 100_000.0
        }
        fn range(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * self.next()
        }
        fn direction(&mut self) -> Vec3 {
            loop {
                let v = Vec3::new(
                    self.range(-1.0, 1.0),
                    self.range(-1.0, 1.0),
                    self.range(-1.0, 1.0),
                );
                if v.length_squared() > 1e-4 && v.length_squared() <= 1.0 {
                    return v.normalize();
                }
            }
        }
    }

    fn triangles(vertices: &[[f32; 3]], range: Range<u32>, model: Mat4) -> Vec<[Vec3; 3]> {
        vertices[range.start as usize..range.end as usize]
            .chunks(3)
            .map(|t| std::array::from_fn(|i| model.transform_point3(Vec3::from(t[i]))))
            .collect()
    }

    /// Inside or on every face's plane, the faces' normals taken from their
    /// winding: so this also fails for a face wound inward.
    fn contains(triangles: &[[Vec3; 3]], point: Vec3) -> bool {
        triangles.iter().all(|[a, b, c]| {
            let normal = (*b - *a).cross(*c - *a).normalize();
            normal.dot(point - *a) <= 1e-4
        })
    }

    fn spot(position: Vec3, direction: Vec3, range: f32, outer_degrees: f32) -> SpotLight {
        SpotLight {
            id: 0,
            position,
            direction: direction.normalize(),
            color: Vec3::ONE,
            candela: 100.0,
            range,
            inner_cos: (outer_degrees * 0.5).to_radians().cos(),
            outer_cos: outer_degrees.to_radians().cos(),
            casts_shadows: false,
            channels: crate::scene::ALL_CHANNELS,
            shadows: Default::default(),
        }
    }

    fn point(position: Vec3, range: f32) -> PointLight {
        PointLight {
            id: 0,
            position,
            color: Vec3::ONE,
            candela: 100.0,
            range,
            casts_shadows: false,
            channels: crate::scene::ALL_CHANNELS,
            shadows: Default::default(),
        }
    }

    /// A point of a light's reach: within its range and, for a spot, its
    /// outer cone.
    fn reach_point(rng: &mut Rng, lighting: &SceneLighting, volume: &LightVolume) -> Vec3 {
        loop {
            let (position, range) = match volume.kind {
                LightKind::Point => {
                    let light = &lighting.point_lights[volume.index as usize];
                    (light.position, light.range)
                }
                LightKind::Spot => {
                    let light = &lighting.spot_lights[volume.index as usize];
                    (light.position, light.range)
                }
            };
            // Weighted to the edge, which is where a volume too small fails.
            let p = position + rng.direction() * range * rng.next().sqrt();
            if let LightKind::Spot = volume.kind {
                let light = &lighting.spot_lights[volume.index as usize];
                if (p - position).normalize_or_zero().dot(light.direction) < light.outer_cos {
                    continue;
                }
            }
            return p;
        }
    }

    /// Every volume holds every point its light reaches, out to the edge of
    /// the range and the cone, and is wound outward: a point light, a narrow
    /// spot, one at the widest the cone takes, and one wide enough to fall
    /// back to the sphere.
    #[test]
    fn each_volume_contains_its_lights_reach() {
        let meshes = meshes();
        let camera = SceneCamera::default();
        let lighting = SceneLighting {
            point_lights: vec![point(Vec3::new(0.3, 0.2, -2.0), 3.0)],
            spot_lights: vec![
                spot(
                    Vec3::new(0.0, 2.0, -3.0),
                    Vec3::new(0.3, -1.0, 0.2),
                    6.0,
                    20.0,
                ),
                spot(
                    Vec3::new(1.0, 1.0, -2.0),
                    Vec3::new(-1.0, 0.0, -1.0),
                    4.0,
                    42.0,
                ),
                spot(
                    Vec3::new(-1.0, 1.0, -2.0),
                    Vec3::new(0.0, -1.0, -1.0),
                    4.0,
                    70.0,
                ),
            ],
            ..SceneLighting::default()
        };
        let mut volumes = LightVolumes::default();
        volumes.plan(
            &lighting,
            camera.view(),
            camera.projection(EXTENT[0] as f32 / EXTENT[1] as f32),
            camera.near,
            camera.far,
            |_, _| false,
        );
        assert_eq!(volumes.volumes.len(), 4, "every light here is in view");
        let shapes: Vec<_> = volumes.volumes.iter().map(|v| v.shape).collect();
        assert_eq!(
            shapes,
            [Shape::Sphere, Shape::Cone, Shape::Cone, Shape::Sphere]
        );

        let mut rng = Rng(0x2468_ace1);
        for volume in &volumes.volumes {
            let range = match volume.shape {
                Shape::Sphere => meshes.sphere.clone(),
                Shape::Cone => meshes.cone.clone(),
            };
            let triangles = triangles(&meshes.vertices, range, volume.model);
            for _ in 0..4000 {
                let p = reach_point(&mut rng, &lighting, volume);
                assert!(
                    contains(&triangles, p),
                    "{:?} {} reaches {p} outside its volume",
                    volume.kind,
                    volume.index
                );
            }
        }
    }

    /// A light that shares no channel with the two the G-buffer keeps is not
    /// planned, whatever higher ones it is in; one that shares one carries
    /// that one alone, for its volume to test.
    #[test]
    fn a_light_is_planned_with_the_kept_channels_it_lights() {
        let camera = SceneCamera::default();
        let at = Vec3::new(0.0, 0.0, -3.0);
        let lighting = SceneLighting {
            point_lights: vec![
                PointLight {
                    channels: 0b100,
                    ..point(at, 2.0)
                },
                PointLight {
                    channels: 0b110,
                    ..point(at, 2.0)
                },
                point(at, 2.0),
            ],
            spot_lights: vec![SpotLight {
                channels: !KEPT_CHANNELS,
                ..spot(at, Vec3::NEG_Z, 4.0, 30.0)
            }],
            ..SceneLighting::default()
        };
        let mut volumes = LightVolumes::default();
        volumes.plan(
            &lighting,
            camera.view(),
            camera.projection(EXTENT[0] as f32 / EXTENT[1] as f32),
            camera.near,
            camera.far,
            |kind, index| kind == LightKind::Point && index == 1,
        );
        let planned: Vec<_> = volumes
            .volumes
            .iter()
            .map(|v| (v.kind, v.index, v.channels, v.shadowed))
            .collect();
        assert_eq!(
            planned,
            [
                (LightKind::Point, 1, 0b10, true),
                (LightKind::Point, 2, KEPT_CHANNELS, false),
            ]
        );
    }

    /// Every point a visible light reaches lands inside its rectangle, for
    /// lights scattered through and around the view, some straddling the near
    /// plane and some half off screen; and a light the view cannot see is not
    /// planned at all.
    #[test]
    fn a_lights_rectangle_holds_every_pixel_it_reaches() {
        let camera = SceneCamera {
            position: Vec3::new(0.0, 2.0, 6.0),
            target: Vec3::new(0.0, 0.5, 0.0),
            ..SceneCamera::default()
        };
        let (view, proj) = (
            camera.view(),
            camera.projection(EXTENT[0] as f32 / EXTENT[1] as f32),
        );
        let mut rng = Rng(0x1357_9bdf);
        let mut lighting = SceneLighting::default();
        for _ in 0..120 {
            let position = Vec3::new(
                rng.range(-20.0, 20.0),
                rng.range(-5.0, 10.0),
                rng.range(-40.0, 10.0),
            );
            lighting
                .point_lights
                .push(point(position, rng.range(0.5, 8.0)));
        }
        for _ in 0..40 {
            let position = Vec3::new(
                rng.range(-20.0, 20.0),
                rng.range(-2.0, 10.0),
                rng.range(-40.0, 10.0),
            );
            let direction = rng.direction();
            lighting.spot_lights.push(spot(
                position,
                direction,
                rng.range(1.0, 12.0),
                rng.range(10.0, 60.0),
            ));
        }
        // Behind the camera, and far out to one side: neither can be seen.
        lighting
            .point_lights
            .push(point(camera.position + Vec3::new(0.0, 0.0, 20.0), 2.0));
        lighting
            .point_lights
            .push(point(Vec3::new(400.0, 0.0, 0.0), 2.0));

        let mut volumes = LightVolumes::default();
        volumes.plan(&lighting, view, proj, camera.near, camera.far, |_, _| false);
        let planned = |kind, index| {
            volumes
                .volumes
                .iter()
                .find(|v| v.kind == kind && v.index == index as u32)
        };
        let points = lighting.point_lights.len();
        assert!(planned(LightKind::Point, points - 1).is_none());
        assert!(planned(LightKind::Point, points - 2).is_none());

        let mut checked = 0;
        let lights = (0..points)
            .map(|i| (LightKind::Point, i))
            .chain((0..lighting.spot_lights.len()).map(|i| (LightKind::Spot, i)));
        for (kind, index) in lights {
            let probe = LightVolume {
                kind,
                index: index as u32,
                shape: Shape::Sphere,
                model: Mat4::IDENTITY,
                rect: [0.0; 4],
                channels: KEPT_CHANNELS,
                shadowed: false,
            };
            let found = planned(kind, index);
            for _ in 0..200 {
                let p = reach_point(&mut rng, &lighting, &probe);
                let in_view = view.transform_point3(p);
                let ndc = proj.project_point3(in_view);
                if -in_view.z < camera.near
                    || -in_view.z > camera.far
                    || ndc.x.abs() > 1.0
                    || ndc.y.abs() > 1.0
                {
                    continue;
                }
                let volume = found.unwrap_or_else(|| {
                    panic!("{kind:?} {index} reaches {p} on screen and was not planned")
                });
                let (x, y) = (ndc.x * 0.5 + 0.5, ndc.y * 0.5 + 0.5);
                let [left, top, right, bottom] = volume.rect;
                assert!(
                    (left..=right).contains(&x) && (top..=bottom).contains(&y),
                    "{kind:?} {index} reaches ({x}, {y}) outside {:?}",
                    volume.rect
                );
                checked += 1;
            }
        }
        assert!(
            checked > 3_000,
            "only {checked} visible points were checked"
        );
    }
}
