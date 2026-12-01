//! The skin pass, on every backend this machine has: a figure posed on the GPU
//! draws the pixels of the same figure posed on the CPU and uploaded as a
//! static mesh, shadow included, and neither is its bind pose.
//!
//! The equivalence is the strong statement: the reference is the static path,
//! with nothing of skinning in it, so a pass that wrote the wrong span, the
//! wrong stream or the wrong pose cannot agree with it. The bind-pose frame is
//! there so a pass that wrote nothing cannot pass either.
//!
//! `#[ignore]`d because it needs a GPU.
//!
//! ```text
//! cargo test -p orrin-core --test skinning -- --ignored --nocapture
//! ```

use glam::{Affine3A, Mat3, Mat4, Vec3, Vec4};
use orrin_core::capture::{self, CaptureSettings, offscreen_renderer};
use orrin_core::gfx::vulkan::VulkanRenderer;
use orrin_core::gfx::{Material, RenderBackend};
use orrin_core::scene::animation::{
    LayerSample, Pose, Rig, figure_animator, figure_mesh, install_figure,
};
use orrin_core::scene::entities::{spawn_directional_light, spawn_mesh};
use orrin_core::scene::{
    AmbientLight, BloomSettings, Camera, ContactShadowSettings, CpuMesh, DofSettings,
    EnvironmentSettings, FogSettings, HdrSettings, MaterialBlends, MeshBounds, MotionBlurSettings,
    RefractionSettings, SsaoSettings, SsrSettings, SubsurfaceSettings, TaaSettings, Transform,
    TransparencySettings,
};
use orrin_ecs::World;

const EXTENT: [u32; 2] = [320, 240];
const RUN: f32 = 0.5;
const TIME: f32 = 0.4;

#[derive(Clone, Copy)]
enum Figure {
    /// Through an `Animator`: the skin pass poses it.
    Skinned,
    /// The same pose, applied to the vertices here and uploaded rigid.
    Deformed,
    /// The skinned mesh with no `Animator`: its bind pose, through the static
    /// path.
    Bind,
}

/// The figure's palette at [`TIME`] with [`RUN`] of the run, evaluated as the
/// engine evaluates it.
fn palette(mesh: &CpuMesh) -> Vec<Affine3A> {
    let animation = mesh.animation.as_ref().unwrap();
    let rig = Rig::new(animation.skin.as_ref().unwrap());
    let mut pose = Pose::new(&rig);
    pose.begin();
    for (clip, weight) in animation.clips.iter().zip([1.0 - RUN, RUN]) {
        let binding = rig.bind(clip);
        let mut cursors = vec![0; clip.tracks.len()];
        let sample = LayerSample {
            clip,
            binding: &binding,
            time: TIME % clip.duration,
            weight,
            mask: None,
        };
        pose.accumulate(&rig, &sample, &mut cursors);
    }
    pose.finish(&rig);
    pose.palette.clone()
}

/// Linear blend skinning on the CPU, as `skin.comp` does it: sixteen-bit
/// weights renormalised, positions by the blended matrix and normals by its
/// cofactor.
fn deformed(mesh: &CpuMesh) -> CpuMesh {
    let palette = palette(mesh);
    let skin = mesh.skin().unwrap();
    let vertices = mesh
        .vertices
        .iter()
        .zip(&skin.influences)
        .map(|(vertex, influence)| {
            let weights = influence.weights.map(|w| (w * 65535.0).round() / 65535.0);
            let total: f32 = weights.iter().sum();
            let mut blended = Mat4::ZERO;
            for (&joint, &weight) in influence.joints.iter().zip(&weights) {
                blended += Mat4::from(palette[usize::from(joint)]) * (weight / total);
            }
            let linear = Mat3::from_mat4(blended);
            let cofactor = Mat3::from_cols(
                linear.y_axis.cross(linear.z_axis),
                linear.z_axis.cross(linear.x_axis),
                linear.x_axis.cross(linear.y_axis),
            );
            let mut out = *vertex;
            out.position = blended
                .transform_point3(Vec3::from(vertex.position))
                .to_array();
            out.normal = (cofactor * Vec3::from(vertex.normal))
                .normalize()
                .to_array();
            let tangent = Vec4::from(vertex.tangent);
            out.tangent = (linear * tangent.truncate())
                .normalize()
                .extend(tangent.w)
                .to_array();
            out
        })
        .collect();
    CpuMesh::new(vertices, mesh.indices.clone())
}

fn shot(make: fn([u32; 2]) -> VulkanRenderer, figure: Figure) -> Vec<u8> {
    let mut renderer = make(EXTENT);
    let mut world = World::new();
    let mut blends = MaterialBlends::default();
    let mut bounds = MeshBounds::default();
    let plane = CpuMesh::plane().uncolored();
    let plane_handle = renderer.load_mesh(&plane);
    bounds.insert(plane_handle, plane.bounds());
    let mut material = |renderer: &mut VulkanRenderer, base_color: Vec3| {
        let material = Material {
            base_color,
            metallic: 0.0,
            roughness: 0.7,
            ..Material::default()
        };
        let handle = renderer.load_material(&material);
        blends.insert(handle, material.blend);
        handle
    };
    let ground = material(&mut renderer, Vec3::splat(0.6));
    let skin = material(&mut renderer, Vec3::new(0.8, 0.4, 0.2));
    world.insert_resource(blends);
    world.insert_resource(bounds);

    spawn_mesh(
        &mut world,
        "Ground",
        Transform {
            scale: Vec3::new(8.0, 1.0, 8.0),
            ..Default::default()
        },
        plane_handle,
        ground,
    );
    let mesh = match figure {
        Figure::Skinned | Figure::Bind => install_figure(&mut world, &mut renderer),
        Figure::Deformed => {
            let mesh = deformed(&figure_mesh());
            let handle = renderer.load_mesh(&mesh);
            world
                .resource_mut::<MeshBounds>()
                .insert(handle, mesh.bounds());
            handle
        }
    };
    let entity = spawn_mesh(&mut world, "Figure", Transform::default(), mesh, skin);
    if let Figure::Skinned = figure {
        world.insert(entity, figure_animator(RUN, TIME));
    }
    spawn_directional_light(
        &mut world,
        "Sun",
        Vec3::new(-0.6, -1.0, -0.4),
        Vec3::ONE,
        20.0,
    );
    world.insert_resource(AmbientLight {
        nits: 1.0,
        ..AmbientLight::default()
    });
    world.insert_resource(Camera {
        position: Vec3::new(0.0, 1.4, 4.5),
        target: Vec3::new(0.0, 1.0, 0.0),
        ..Camera::default()
    });
    world.insert_resource(SsaoSettings::default());
    world.insert_resource(ContactShadowSettings {
        enabled: false,
        ..ContactShadowSettings::default()
    });
    world.insert_resource(SsrSettings {
        enabled: false,
        ..SsrSettings::default()
    });
    world.insert_resource(SubsurfaceSettings::default());
    world.insert_resource(TransparencySettings { enabled: true });
    world.insert_resource(RefractionSettings { enabled: true });
    world.insert_resource(TaaSettings {
        enabled: false,
        ..TaaSettings::default()
    });
    world.insert_resource(MotionBlurSettings {
        enabled: false,
        ..MotionBlurSettings::default()
    });
    world.insert_resource(DofSettings {
        enabled: false,
        ..DofSettings::default()
    });
    world.insert_resource(BloomSettings {
        enabled: false,
        ..BloomSettings::default()
    });
    world.insert_resource(HdrSettings {
        auto_exposure: false,
        manual_ev100: 3.0,
        ..HdrSettings::default()
    });
    world.insert_resource(EnvironmentSettings::default());
    world.insert_resource(FogSettings::default());

    let settings = CaptureSettings {
        extent: EXTENT,
        frames: 3,
        shadows: true,
        ..CaptureSettings::default()
    };
    capture::render(&mut world, &mut renderer, &settings).0
}

/// Pixels whose largest channel differs by more than `tolerance`.
fn differing(a: &[u8], b: &[u8], tolerance: u8) -> usize {
    a.chunks(4)
        .zip(b.chunks(4))
        .filter(|(pa, pb)| (0..3).any(|c| pa[c].abs_diff(pb[c]) > tolerance))
        .count()
}

fn a_pose_skinned_on_the_gpu_draws_what_the_cpu_deformed(
    make: fn([u32; 2]) -> VulkanRenderer,
    backend: &str,
) {
    let skinned = shot(make, Figure::Skinned);
    let deformed = shot(make, Figure::Deformed);
    let bind = shot(make, Figure::Bind);
    if let Ok(dir) = std::env::var("ORRIN_SKINNING_DUMP") {
        for (name, pixels) in [
            ("skinned", &skinned),
            ("deformed", &deformed),
            ("bind", &bind),
        ] {
            image::save_buffer(
                format!("{dir}/{backend}-{name}.png"),
                pixels,
                EXTENT[0],
                EXTENT[1],
                image::ColorType::Rgba8,
            )
            .unwrap();
        }
    }
    let pixels = (EXTENT[0] * EXTENT[1]) as usize;
    let mismatch = differing(&skinned, &deformed, 8);
    let moved = differing(&skinned, &bind, 8);
    println!(
        "{backend}: skinned against deformed {mismatch} of {pixels} pixels differ by more than \
         8; against the bind pose {moved}"
    );
    // A silhouette pixel may flip between two float paths that agree to an
    // ulp; a whole wrong pose moves thousands.
    assert!(
        mismatch * 1000 < pixels,
        "{backend}: the skinned figure is not the deformed one ({mismatch} pixels)"
    );
    assert!(
        moved * 50 > pixels,
        "{backend}: the pose barely moved the figure off its bind pose ({moved} pixels)"
    );
}

fn vulkan(extent: [u32; 2]) -> VulkanRenderer {
    offscreen_renderer(extent)
}

#[cfg(target_os = "macos")]
fn metal(extent: [u32; 2]) -> VulkanRenderer {
    VulkanRenderer::offscreen_metal(extent).expect("a Metal device")
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_skinning_matches_the_cpu() {
    a_pose_skinned_on_the_gpu_draws_what_the_cpu_deformed(vulkan, "vulkan");
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "needs a Metal device"]
fn metal_skinning_matches_the_cpu() {
    a_pose_skinned_on_the_gpu_draws_what_the_cpu_deformed(metal, "metal");
}
