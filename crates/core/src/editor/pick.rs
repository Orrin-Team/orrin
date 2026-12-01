//! Choosing an entity by pointing at it: the cursor's ray against each mesh's
//! bounds. The same test says where on the scene a drop stands
//! ([`surface_at`]), on the face of the box it enters.
//!
//! An animated mesh's box is its pose's, as `scene::animation` measures it
//! each frame, so a figure caught mid-stride is picked where it is drawn.
//!
//! Bounds rather than an ID buffer, the open choice #60 left: no render
//! target, no GPU readback and the frame of latency it brings, and the bounds
//! already exist for culling. The price is precision on a mesh that fills
//! little of its box — an arch picks through its opening.
//!
//! Each box is tested in its mesh's own space, with the ray carried in by the
//! inverse model matrix, so a rotated box stays the box rather than growing
//! into the world-aligned one culling uses. An affine map keeps the ray's
//! parameter, so the hit distances still compare across entities.

use glam::{Mat4, Vec2, Vec3, vec2};
use orrin_ecs::{Entity, World};

use crate::editor::flat::Rect;
use crate::scene::{
    AudioListener, AudioSource, Camera, CameraComponent, Light, Locked, MeshBounds, MeshHandle,
    Parent, WorldTransform,
};

/// The ray through `ndc` (−1 to 1, y down, as the scene's projection has it):
/// its start on the near plane, and a direction reaching the far plane.
pub fn ray(camera: &Camera, aspect: f32, ndc: Vec2) -> (Vec3, Vec3) {
    let inverse = camera.view_projection(aspect).inverse();
    let near = inverse.project_point3(Vec3::new(ndc.x, ndc.y, crate::gfx::depth::NEAR));
    let far = inverse.project_point3(Vec3::new(ndc.x, ndc.y, crate::gfx::depth::FAR));
    (near, far - near)
}

/// How an entity with nothing drawn at its place is shown, and picked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Marker {
    Light(LightKind),
    /// An [`AudioSource`](crate::scene::AudioSource), and whether it is
    /// sounding.
    Audio {
        playing: bool,
    },
    /// An [`AudioListener`](crate::scene::AudioListener).
    Listener,
    /// Anything else with no mesh: a group, an anchor, a script's holder.
    Empty,
}

/// Whether `entity` is out of reach in the viewport: [`Locked`] itself, or
/// under something that is.
pub fn is_locked(world: &World, entity: Entity) -> bool {
    let mut cursor = entity;
    // Bounded: a cycle the hierarchy has not broken yet would otherwise spin.
    for _ in 0..4096 {
        if world.has::<Locked>(cursor) {
            return true;
        }
        match world.get::<Parent>(cursor).map(|parent| parent.get()) {
            Some(parent) => cursor = parent,
            None => return false,
        }
    }
    false
}

pub use crate::scene::editor_hidden::is_hidden;

/// Which of the three a light is, which its marker says at a glance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LightKind {
    Point,
    Spot,
    Sun,
}

/// How far from a marker's centre a click still picks it, in points.
pub const MARKER_REACH: f32 = 10.0;

/// Every entity shown as a marker, with where it stands: it has a place in
/// the world and no mesh to see or pick it by.
///
/// A walk over every placed entity each time it is asked. The editor asks
/// once a frame to draw them and once a click to pick them, and the cost is a
/// component check per entity; an index kept beside the world would have to
/// be kept right through every path that adds or removes a mesh.
pub fn each_marker(world: &World, mut visit: impl FnMut(Entity, Vec3, Marker)) {
    world
        .query::<&WorldTransform>()
        .for_each(|entity, transform| {
            if let Some(marker) = marker_of(world, entity)
                && !is_hidden(world, entity)
            {
                visit(entity, transform.translation(), marker);
            }
        });
}

/// What `entity` is shown as, or `None` when its mesh or camera shows it: a
/// light, then a sound, then a listener, then nothing in particular.
fn marker_of(world: &World, entity: Entity) -> Option<Marker> {
    if world.has::<MeshHandle>(entity) || world.has::<CameraComponent>(entity) {
        return None;
    }
    Some(match world.get::<Light>(entity).map(|light| *light) {
        Some(Light::Point { .. }) => Marker::Light(LightKind::Point),
        Some(Light::Spot { .. }) => Marker::Light(LightKind::Spot),
        Some(Light::Directional { .. }) => Marker::Light(LightKind::Sun),
        None if world.has::<AudioSource>(entity) => Marker::Audio {
            playing: is_sounding(world, entity),
        },
        None if world.has::<AudioListener>(entity) => Marker::Listener,
        None => Marker::Empty,
    })
}

/// Every audio icon an entity wears that its marker does not already show —
/// a sound or a listener on a mesh or a camera, a listener on a speaker, a
/// sound on a lamp — with where it stands and its place in the stack above
/// it, the sound first. Drawn only, never picked: the entity is picked by
/// what shows it. They are worn so a scene says which of its objects make a
/// sound and which one hears.
pub fn each_badge(world: &World, mut visit: impl FnMut(Entity, Vec3, Marker, usize)) {
    let worn = |entity: Entity, marker: Marker| {
        marker_of(world, entity) != Some(marker) && !is_hidden(world, entity)
    };
    world
        .query::<(&AudioSource, &WorldTransform)>()
        .for_each(|entity, (_, transform)| {
            let sound = Marker::Audio {
                playing: is_sounding(world, entity),
            };
            if worn(entity, sound) {
                visit(entity, transform.translation(), sound, 0);
            }
        });
    world
        .query::<(&AudioListener, &WorldTransform)>()
        .for_each(|entity, (_, transform)| {
            if worn(entity, Marker::Listener) {
                let below = world.has::<AudioSource>(entity)
                    && !matches!(marker_of(world, entity), Some(Marker::Audio { .. }));
                visit(
                    entity,
                    transform.translation(),
                    Marker::Listener,
                    below as usize,
                );
            }
        });
}

fn is_sounding(world: &World, entity: Entity) -> bool {
    world
        .get_resource::<crate::audio::Audio>()
        .is_some_and(|audio| audio.is_source_playing(entity))
}

/// Every camera entity drawn as its wireframe, with its world matrix, its
/// lens and whether it is the camera the game draws from.
pub fn each_camera(world: &World, mut visit: impl FnMut(Entity, Mat4, &CameraComponent, bool)) {
    let active = crate::scene::active_camera(world);
    let playing = world
        .get_resource::<crate::scene::Play>()
        .is_some_and(|play| play.is_live());
    // While the game plays the view is the active camera, so it is not drawn.
    let looked_through = active.filter(|_| playing);
    world
        .query::<(&CameraComponent, &WorldTransform)>()
        .for_each(|entity, (lens, transform)| {
            if Some(entity) != looked_through && !is_hidden(world, entity) {
                visit(entity, transform.0, lens, Some(entity) == active);
            }
        });
}

/// Where a world point lands on `screen`, in points, through `view_proj`.
pub fn to_screen(view_proj: Mat4, screen: Rect, point: Vec3) -> Vec2 {
    let ndc = view_proj.project_point3(point);
    screen.min
        + vec2(
            (ndc.x * 0.5 + 0.5) * screen.width(),
            (ndc.y * 0.5 + 0.5) * screen.height(),
        )
}

/// What is under `pointer`: the nearest of the meshes the ray from it enters,
/// the markers within [`MARKER_REACH`] of it and the cameras whose wireframe
/// is.
pub fn pick_at(world: &World, camera: &Camera, screen: Rect, pointer: Vec2) -> Option<Entity> {
    let ndc = (pointer - screen.min) / screen.size() * 2.0 - Vec2::splat(1.0);
    let (origin, direction) = ray(camera, screen.aspect_ratio(), ndc);
    let view_proj = camera.view_projection(screen.aspect_ratio());
    let mut nearest = mesh_hit(world, origin, direction);
    each_marker(world, |entity, at, _| {
        // In the ray's own units, so it compares with a mesh's entry.
        let t = (at - origin).dot(direction) / direction.length_squared();
        let reached = (to_screen(view_proj, screen, at) - pointer).length() <= MARKER_REACH;
        if t >= 0.0
            && reached
            && nearest.is_none_or(|(best, _)| t < best)
            && !is_locked(world, entity)
        {
            nearest = Some((t, entity));
        }
    });
    let forward = (camera.target - camera.position).normalize();
    let ahead = |point: Vec3| (point - camera.position).dot(forward) > camera.near;
    each_camera(world, |entity, model, lens, _| {
        let shape = crate::editor::gizmo::CameraShape::new(lens, model, screen.aspect_ratio());
        let reached = shape.edges().into_iter().any(|(a, b)| {
            ahead(a)
                && ahead(b)
                && crate::editor::gizmo::segment_distance(
                    pointer,
                    to_screen(view_proj, screen, a),
                    to_screen(view_proj, screen, b),
                ) <= MARKER_REACH
        });
        // Ordered against meshes and markers by where it stands.
        let t = (shape.eye - origin).dot(direction) / direction.length_squared();
        if reached
            && t >= 0.0
            && nearest.is_none_or(|(best, _)| t < best)
            && !is_locked(world, entity)
        {
            nearest = Some((t, entity));
        }
    });
    nearest.map(|(_, entity)| entity)
}

/// Where the ray from `pointer` first meets a mesh: the point on the nearest
/// bounds it enters, which is what a drop on the scene stands on. Markers and
/// cameras have no surface and are passed through.
pub fn surface_at(world: &World, camera: &Camera, screen: Rect, pointer: Vec2) -> Option<Vec3> {
    let ndc = (pointer - screen.min) / screen.size() * 2.0 - Vec2::splat(1.0);
    let (origin, direction) = ray(camera, screen.aspect_ratio(), ndc);
    mesh_hit(world, origin, direction).map(|(t, _)| origin + direction * t)
}

/// The nearest entity whose mesh bounds the ray from `origin` along
/// `direction` enters, and how far along the ray, in its own units.
fn mesh_hit(world: &World, origin: Vec3, direction: Vec3) -> Option<(f32, Entity)> {
    let bounds = world.get_resource::<MeshBounds>()?;
    let animation = world.get_resource::<crate::scene::animation::Animation>();
    let mut nearest: Option<(f32, Entity)> = None;
    world
        .query::<(&WorldTransform, &MeshHandle)>()
        .for_each(|entity, (model, mesh)| {
            // An animated mesh is picked by its pose's box, which is where it
            // is drawn, rather than its bind pose's.
            let posed = animation
                .as_ref()
                .and_then(|animation| animation.bounds(entity));
            let Some(aabb) = posed.or_else(|| bounds.get(*mesh)) else {
                return;
            };
            if is_locked(world, entity) || is_hidden(world, entity) {
                return;
            }
            let inverse = model.0.inverse();
            let hit = aabb.ray_entry(
                inverse.transform_point3(origin),
                inverse.transform_vector3(direction),
            );
            if let Some(t) = hit
                && nearest.is_none_or(|(best, _)| t < best)
            {
                nearest = Some((t, entity));
            }
        });
    nearest
}

#[cfg(test)]
mod tests {
    use glam::{Quat, Vec3A};

    use super::*;
    use crate::geom::Aabb;

    fn pick(world: &World, origin: Vec3, direction: Vec3) -> Option<Entity> {
        mesh_hit(world, origin, direction).map(|(_, entity)| entity)
    }

    fn world() -> World {
        let mut world = World::new();
        let mut bounds = MeshBounds::default();
        bounds.insert(
            MeshHandle(0),
            Aabb {
                min: Vec3A::splat(-0.5),
                max: Vec3A::splat(0.5),
            },
        );
        world.insert_resource(bounds);
        world
    }

    fn mesh(world: &mut World, model: Mat4) -> Entity {
        let entity = world.spawn();
        world.insert(entity, MeshHandle(0));
        world.insert(entity, WorldTransform(model));
        entity
    }

    /// The ray starts at the camera's near plane and points away from it, into
    /// the scene — whichever end of the depth range the projection puts near.
    #[test]
    fn the_ray_through_the_centre_leaves_the_camera_forwards() {
        let camera = Camera::default();
        let forward = (camera.target - camera.position).normalize();
        let (origin, direction) = ray(&camera, 16.0 / 9.0, Vec2::ZERO);
        assert!((origin - (camera.position + forward * camera.near)).length() < 1e-3);
        assert!(direction.normalize().dot(forward) > 0.999);
        assert!((direction.length() - (camera.far - camera.near)).abs() < 1.0);
    }

    #[test]
    fn the_nearest_box_along_the_ray_is_picked() {
        let mut world = world();
        let far = mesh(
            &mut world,
            Mat4::from_translation(Vec3::new(0.0, 0.0, -5.0)),
        );
        let near = mesh(
            &mut world,
            Mat4::from_translation(Vec3::new(0.0, 0.0, -2.0)),
        );
        let ray = (Vec3::new(0.0, 0.0, 3.0), Vec3::NEG_Z);
        assert_eq!(pick(&world, ray.0, ray.1), Some(near));
        world.despawn(near);
        assert_eq!(pick(&world, ray.0, ray.1), Some(far));
        assert_eq!(pick(&world, ray.0, Vec3::Z), None, "behind the ray");
    }

    /// A long thin box turned 45°: its world-aligned box covers the point the
    /// ray passes through, the box itself does not.
    #[test]
    fn a_rotated_box_is_tested_as_itself() {
        let mut world = world();
        let model = Mat4::from_scale_rotation_translation(
            Vec3::new(4.0, 0.1, 0.1),
            Quat::from_rotation_y(std::f32::consts::FRAC_PI_4),
            Vec3::ZERO,
        );
        let plank = mesh(&mut world, model);
        assert_eq!(pick(&world, Vec3::new(1.0, 5.0, 1.0), Vec3::NEG_Y), None);
        assert_eq!(
            pick(&world, Vec3::new(1.0, 5.0, -1.0), Vec3::NEG_Y),
            Some(plank)
        );
    }

    fn screen() -> Rect {
        Rect::from_min_size(Vec2::ZERO, vec2(1600.0, 900.0))
    }

    /// Where `point` lands on screen through the default camera.
    fn on_screen(point: Vec3) -> Vec2 {
        let screen = screen();
        let ndc = Camera::default()
            .view_projection(screen.aspect_ratio())
            .project_point3(point);
        vec2(
            (ndc.x * 0.5 + 0.5) * screen.width(),
            (ndc.y * 0.5 + 0.5) * screen.height(),
        )
    }

    fn light(world: &mut World, at: Vec3) -> Entity {
        let entity = world.spawn();
        world.insert(entity, crate::scene::Light::default());
        world.insert(entity, WorldTransform(Mat4::from_translation(at)));
        entity
    }

    #[test]
    fn a_light_is_picked_by_its_marker() {
        let mut world = world();
        let lamp = light(&mut world, Vec3::ZERO);
        let camera = Camera::default();
        let near = on_screen(Vec3::ZERO) + vec2(4.0, 0.0);
        assert_eq!(pick_at(&world, &camera, screen(), near), Some(lamp));
        let far = on_screen(Vec3::ZERO) + vec2(30.0, 0.0);
        assert_eq!(pick_at(&world, &camera, screen(), far), None);
    }

    /// A marker is behind or in front of a mesh like anything else: the
    /// nearer of the two along the ray is what the click meant.
    #[test]
    fn the_nearer_of_a_mesh_and_a_marker_is_picked() {
        let camera = Camera::default();
        let toward = (camera.position - camera.target).normalize();
        let middle = on_screen(Vec3::ZERO);

        let mut world = world();
        let cube = mesh(&mut world, Mat4::IDENTITY);
        let lamp = light(&mut world, toward * 2.0);
        assert_eq!(
            pick_at(&world, &camera, screen(), middle),
            Some(lamp),
            "in front"
        );

        world.despawn(lamp);
        light(&mut world, -toward * 2.0);
        assert_eq!(
            pick_at(&world, &camera, screen(), middle),
            Some(cube),
            "behind"
        );
    }

    /// A locked mesh lets the click through to what is behind it, and so does
    /// anything under it in the hierarchy, and a locked light's marker.
    #[test]
    fn a_click_passes_through_what_is_locked() {
        let camera = Camera::default();
        let toward = (camera.position - camera.target).normalize();
        let middle = on_screen(Vec3::ZERO);

        let mut world = world();
        let behind = mesh(&mut world, Mat4::from_translation(-toward * 3.0));
        let front = mesh(&mut world, Mat4::IDENTITY);
        assert_eq!(pick_at(&world, &camera, screen(), middle), Some(front));
        world.insert(front, Locked);
        assert_eq!(pick_at(&world, &camera, screen(), middle), Some(behind));

        world.remove::<Locked>(front);
        let holder = world.spawn();
        world.insert(holder, Locked);
        crate::scene::reparent(&mut world, front, Some(holder), false).unwrap();
        assert!(is_locked(&world, front));
        assert_eq!(
            pick_at(&world, &camera, screen(), middle),
            Some(behind),
            "under a lock"
        );

        world.despawn(behind);
        world.despawn(front);
        let lamp = light(&mut world, Vec3::ZERO);
        world.insert(lamp, Locked);
        assert_eq!(pick_at(&world, &camera, screen(), middle), None);
    }

    /// What the editor hides is out of reach as well as out of sight: a click
    /// lands on what is behind it, and a hidden light shows no marker.
    #[test]
    fn a_click_passes_through_what_is_hidden() {
        use crate::scene::EditorHidden;
        use orrin_registry::EntityId;

        let camera = Camera::default();
        let toward = (camera.position - camera.target).normalize();
        let middle = on_screen(Vec3::ZERO);
        // A real local transform, because the hidden set derives through the
        // hierarchy, whose rebuild strips a world transform nothing produces.
        let hide = |world: &mut World, entity: Entity| {
            for placed in world.entities().collect::<Vec<_>>() {
                if let Some(at) = world.get::<WorldTransform>(placed).map(|w| w.translation()) {
                    let local = crate::scene::Transform::from_translation(at);
                    world.insert(placed, crate::scene::LocalTransform::from(local));
                }
            }
            let id = EntityId::new();
            world.insert(entity, id);
            world.resource_mut::<EditorHidden>().toggle(id);
            crate::scene::editor_hidden::refresh(world);
            crate::scene::propagate_transforms(world);
        };

        let mut world = world();
        world.insert_resource(EditorHidden::default());
        world.insert_resource(crate::scene::Play::default());
        let behind = mesh(&mut world, Mat4::from_translation(-toward * 3.0));
        let front = mesh(&mut world, Mat4::IDENTITY);
        hide(&mut world, front);
        assert_eq!(pick_at(&world, &camera, screen(), middle), Some(behind));

        world.despawn(behind);
        let lamp = light(&mut world, Vec3::ZERO);
        hide(&mut world, lamp);
        let mut seen = Vec::new();
        each_marker(&world, |entity, _, _| seen.push(entity));
        assert!(!seen.contains(&lamp), "a hidden light's marker is drawn");
        assert_eq!(pick_at(&world, &camera, screen(), middle), None);
    }

    /// What a drop stands on: where the pointer's ray enters the nearest box,
    /// on its face rather than at its middle, or nothing when it meets none.
    #[test]
    fn the_surface_under_the_pointer_is_where_its_ray_enters_the_nearest_box() {
        let camera = Camera::default();
        let toward = (camera.position - camera.target).normalize();
        let middle = on_screen(Vec3::ZERO);
        let mut world = world();
        assert_eq!(surface_at(&world, &camera, screen(), middle), None);

        mesh(&mut world, Mat4::from_translation(-toward * 3.0));
        let front = mesh(&mut world, Mat4::IDENTITY);
        let hit = surface_at(&world, &camera, screen(), middle).expect("a box is hit");
        assert!(
            (hit.abs().max_element() - 0.5).abs() < 1e-3,
            "on the nearer box's face: {hit}"
        );
        assert!(hit.dot(toward) > 0.0, "the face toward the camera: {hit}");

        world.insert(front, Locked);
        let behind = surface_at(&world, &camera, screen(), middle).unwrap();
        assert!(
            (behind - camera.position).length() > (hit - camera.position).length() + 2.0,
            "through what is locked: {behind}"
        );
    }

    #[test]
    fn an_entity_without_measured_bounds_is_not_picked() {
        let mut world = world();
        let unknown = world.spawn();
        world.insert(unknown, MeshHandle(7));
        world.insert(unknown, WorldTransform(Mat4::IDENTITY));
        assert_eq!(pick(&world, Vec3::new(0.0, 0.0, 3.0), Vec3::NEG_Z), None);
    }

    fn camera(world: &mut World, model: Mat4) -> Entity {
        let entity = world.spawn();
        world.insert(entity, CameraComponent::default());
        world.insert(entity, WorldTransform(model));
        entity
    }

    /// Looking along +X, which the default view sees from the side.
    fn side_on() -> Mat4 {
        Mat4::from_rotation_y(-std::f32::consts::FRAC_PI_2)
    }

    /// As Blender picks one: on its lines, and not through the gaps between
    /// them, where what is behind the camera is what the click meant.
    #[test]
    fn a_camera_is_picked_by_its_wireframe_and_not_through_it() {
        let mut world = world();
        let entity = camera(&mut world, side_on());
        let shape = crate::editor::gizmo::CameraShape::new(
            &CameraComponent::default(),
            side_on(),
            screen().aspect_ratio(),
        );
        let view = Camera::default();
        let edge = on_screen((shape.frame[1] + shape.frame[2]) * 0.5);
        assert_eq!(pick_at(&world, &view, screen(), edge), Some(entity));
        let gap = on_screen((shape.eye + shape.frame[1] + shape.frame[2]) / 3.0);
        assert_eq!(pick_at(&world, &view, screen(), gap), None);
    }

    /// While the game plays, the view is the active camera: drawn, it would
    /// be a frame round the edge of the screen and a pick under every click.
    #[test]
    fn the_camera_being_looked_through_is_neither_drawn_nor_picked() {
        let mut world = world();
        let looking = camera(&mut world, Mat4::IDENTITY);
        let other = camera(&mut world, side_on());
        let seen = |world: &World| {
            let mut seen = Vec::new();
            each_camera(world, |camera, _, _, active| seen.push((camera, active)));
            seen
        };
        assert_eq!(seen(&world), [(looking, true), (other, false)]);

        let mut play = crate::scene::Play::default();
        play.set(crate::scene::PlayState::Playing);
        world.insert_resource(play);
        assert_eq!(seen(&world), [(other, false)]);
    }
}
