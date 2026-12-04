//! Where a frame's time goes, per phase and per pass, with no window — and, in
//! [`model_load_cost`], where an import's time goes across the thread axis.
//!
//! Both are `#[ignore]`d, for the reason `offscreen.rs` is: the frame harness
//! needs a GPU and CI has none, and the load harness needs a model on disk that
//! the repository does not carry. `frame_cost` is the measuring half of the
//! `offscreen` pair — `offscreen` says the frame still looks right, this says
//! what it costs — and it exists so an optimisation is chosen against a table
//! rather than against an intuition about which pass is expensive.
//!
//! Run it with:
//!
//! ```text
//! cargo test --release -p orrin-core --test perf -- --ignored --nocapture
//! ```
//!
//! and read the two tables it prints: the CPU lane is the phases this harness
//! opens (extract, record, submit), the GPU lane is every node the compiled
//! graph ran. Environment:
//!
//! - `ORRIN_SCENE` picks the scene, exactly as the engine does.
//! - `ORRIN_STRESS` adds load, exactly as the engine does — `ORRIN_STRESS=4000`
//!   is what turns the CPU lane into a readable signal, since the built-in
//!   scenes have too few entities for extraction to show up at all.
//! - `ORRIN_PERF_FRAMES` is how many frames to average over (default 200).
//! - `ORRIN_PERF_EXTENT` is `WIDTHxHEIGHT` (default 1920x1080).
//! - `ORRIN_PERF_GPU_PASSES=0` drops the per-pass GPU rows, leaving a
//!   whole-frame time the timestamps are not themselves lengthening.
//! - `ORRIN_PERF_EMPTY=1` despawns everything with a mesh after the scene is
//!   built, leaving the camera, the lights and the environment: what the frame
//!   costs with nothing in it.
//! - `ORRIN_PERF_DECALS=0` despawns every decal, so the deferred frame takes
//!   its decal-free shape: no decal nodes, and no second normal from the
//!   basepass.
//! - `ORRIN_PERF_SSAO_HALF=0` resolves the occlusion at the full extent, which
//!   is the pair of numbers the `SsaoSettings::half_resolution` default is
//!   judged against.
//! - `ORRIN_THREADS` sizes the worker pool, exactly as the engine does, and the
//!   header names what it got. `ORRIN_THREADS=1` is a genuinely serial build
//!   (see [`orrin_core::threads`]), which is the baseline every parallel change
//!   is judged against — so a threaded change is measured by running this twice,
//!   back to back in one session, not against a number from last week.
//! - `ORRIN_ASYNC_COMPUTE=0` keeps the frame on one queue, which is the control
//!   every measurement of the split is read against. Like `ORRIN_THREADS=1`, it
//!   is one binary and one variable, so the two sides of an A/B need no rebuild
//!   between them.
//! - `ORRIN_PERF_POST=1` switches on every optical stage that ships off by
//!   default — screen-space reflections, depth of field, motion blur,
//!   subsurface scattering and volumetric fog. The frame the async-compute
//!   question is actually about: with them off, the whole compute half of the
//!   graph is a fifth of a millisecond.
//! - `ORRIN_PERF_SURFACE=1` reads every material through one surface shader
//!   with a parameter and the time in it: what the feature costs in use, from
//!   the extra classes, the twins and the parameter buffer. Needs the default
//!   `shader-compiler` feature.
//! - `ORRIN_PERF_FLAGGED=<percent>` gives that share of the `ORRIN_STRESS`
//!   cubes a material the deferred path draws as flagged content, half of
//!   them emissive and half anisotropic: the `basepass_flagged` row's load,
//!   against the `basepass` it takes from.
//! - `ORRIN_PERF_MOTION=1` plays the scene rather than photographing it: every
//!   `Spin` turns and the camera walks a circle at about walking pace. Without
//!   it nothing in the frame changes from one to the next, which is the one
//!   case anything that keeps work between frames — the instance rows, the
//!   cached shadow layers — is at its best in, and so the wrong one to quote
//!   for them alone.
//! - `ORRIN_PERF_SUN=1` turns the sun a little every frame, as a time of day
//!   does. A sun that moves is a new matrix for every one of its shadow views
//!   every frame, so none of them can keep anything: what shadows cost with
//!   nothing cached.
//! - `ORRIN_PERF_FITTED` is how many of the sun's views are fitted to the view
//!   frustum (`ShadowSettings::fitted_cascades`), which with
//!   `ORRIN_PERF_MOTION` is what a view that cannot be kept between frames
//!   costs beside one that can.
//! - `ORRIN_PERF_RAYS=1` traces the scene: the acceleration structures are
//!   built — the scene's every frame — and the instance view is drawn from one
//!   ray per pixel. What keeping a traceable scene costs, and one full-screen
//!   trace of it. Nothing on a device that cannot trace, or under
//!   `ORRIN_RAY_TRACING=0`.
//! - `ORRIN_PERF_GI=1` lights the frame with the irradiance volumes at their
//!   defaults: the four dispatches that trace and update a cascade a frame and
//!   shade the radiance cache, and every pass that lights a surface reading
//!   them. Their rows are `gi_trace`, `gi_cache_compact`, `gi_update` and
//!   `gi_cache_shade`; what reading them costs is the `forward` row against a
//!   run without. Nothing on a device that cannot trace. The final gather is
//!   off under this alone.
//! - `ORRIN_PERF_GI_GATHER=half` (or `quarter`) adds the final gather to
//!   `ORRIN_PERF_GI`, at that share of the frame each way: the rows
//!   `gi_gather`, `gi_gather_temporal`, the four `gi_gather_blur_*` and
//!   `gi_gather_upscale`, and the cells it adds to `gi_cache_shade`.
//! - `ORRIN_PERF_SKINNED=N` stands N of the engine's skinned figures in a
//!   grid in front of the camera, each blending its two clips, and plays them:
//!   the `animation` scope is their evaluation and the `skin` row their pass.
//!   A figure is 204 vertices and six joints, so N is what sets the load.
//! - `ORRIN_PERF_MSAA=1` rasterises the forward pass at four samples. The other
//!   half of the comparison `TaaSettings::msaa` exists for: multisampled, the
//!   pass writes and resolves its own targets and cannot depth-test `EQUAL`
//!   against the prepass, so it rasterises every triangle a second time.
//! - `ORRIN_PERF_DEFERRED=1` lights the opaque surfaces from a G-buffer
//!   rather than forward+ (`RenderPath::Deferred`): the `basepass`,
//!   `deferred_resolve`, `deferred_stencil`, `deferred_shadow_mask`,
//!   `deferred_lighting`, `deferred_composite` and `deferred_sky` rows in the
//!   `geometry_prepass` and `forward` rows' place, and `deferred_prepass`
//!   before the basepass where the prepass takes anything. Where a material
//!   is flagged (`cull::Variant::flagged`), as the demo scene's neon and
//!   lobes are, `deferred_prepass_motion` before the basepass and
//!   `basepass_flagged` after it, the draft's prepass steps 2/3 and 3/3 and
//!   basepass step 5/5.
//! - `ORRIN_PERF_PREPASS` is the deferred depth prepass's
//!   `DeferredSettings::prepass_size`: the share of the view's height a
//!   surface must span to be drawn into depth first, `0` for every unmasked
//!   surface and `inf` for none, which declares no prepass. Unset, the
//!   default.
//! - `ORRIN_PERF_DETAIL_DEPTH=0` keeps the deferred contact shadows and
//!   occlusion on the flat depth (`DeferredSettings::detail_depth`), so the
//!   resolve writes no detail depth.
//! - `ORRIN_PERF_DEFERRED_MSAA=1`, with `ORRIN_PERF_DEFERRED=1`, draws the
//!   G-buffer at two samples (`DeferredSettings::msaa`): the `deferred_prepass`,
//!   `basepass` and decal rows at two samples, and `deferred_msaa_resolve`
//!   copying sample 0 to the single-sample G-buffer before the
//!   `deferred_resolve` row. On a device without `Feature::DeferredMsaa` the
//!   frame is the single-sample one, and the log says so.
//! - `ORRIN_PERF_DEFERRED_SMAA=1`, with both of those, tone-maps the two
//!   samples apart and resolves them by SMAA S2x (`DeferredResolve::Smaa`): no
//!   `taa_resolve` row, and `deferred_separate`, `smaa_edges`, `smaa_weights`
//!   and `smaa_blend` before the tonemap. `=4x` resolves by SMAA 4x
//!   (`DeferredResolve::Smaa4x`), with a `tssmaa_resolve` row after them.
//! - `ORRIN_PERF_UPSCALE` is `quality`, `balanced`, `performance` or `ultra`:
//!   the scene rendered at that fraction of `ORRIN_PERF_EXTENT` and the
//!   temporal resolve bringing it up. Every pass up to the resolve is then
//!   that much smaller, and the resolve and everything after it are not.
//! - `ORRIN_PERF_UPSCALER=fsr` resolves through AMD FSR, in a build with the
//!   `fsr` feature and its runtime found (see `gfx/vulkan/upscaler.rs`); the
//!   `taa_resolve` row is then FSR's. What ran is printed with the memory.
//!
//! Per-pass GPU timing serialises adjacent nodes that would otherwise overlap
//! (see `profile::gpu_passes_enabled`), so the GPU rows are a breakdown, not a
//! frame time. The whole-frame row is the number to compare across runs.

use std::sync::Arc;

use vulkano::VulkanLibrary;
use vulkano::instance::{Instance, InstanceCreateFlags, InstanceCreateInfo};

use orrin_core::gfx::vulkan::VulkanRenderer;
use orrin_core::gfx::{DecalInstance, SceneLighting};
use orrin_core::profile::{self, Lane, Profiler};
use orrin_core::scene::entities::{SceneChoice, StressSpec, spawn_stress_scene};
use orrin_core::scene::model::{self, ImportSettings};
use orrin_core::scene::{
    BloomSettings, Camera, ContactShadowSettings, Culling, DecalSettings, DofSettings,
    EnvironmentSettings, FogSettings, HdrSettings, MeshHandle, MotionBlurSettings,
    RefractionSettings, ShadowSettings, SsaoSettings, SsrSettings, SubsurfaceSettings, TaaSettings,
    TransparencySettings, Upscaling,
};
use orrin_core::systems::{self, FrameGeometry};
use orrin_ecs::World;

#[cfg(feature = "shader-compiler")]
fn read_every_material_through_a_surface_shader(renderer: &mut VulkanRenderer) {
    use orrin_core::gfx::RenderBackend;
    use orrin_core::gfx::surface::{ParamValue, SurfaceShader, compile};
    use orrin_core::scene::MaterialHandle;
    let shader = SurfaceShader::parse(
        "param color tint = (1, 0.9, 0.8, 1);\n\
         void surface(in SurfaceIn i, inout SurfaceOut o) {\n\
         \x20   o.albedo *= tint.rgb * (0.9 + 0.1 * sin(i.time));\n\
         }\n",
    )
    .expect("the shader parses");
    let artifact = compile(&shader, "perf.oshader").expect("the shader compiles");
    let handle = renderer
        .load_surface_shader(&artifact)
        .expect("the shader loads");
    let values = [("tint".to_string(), ParamValue::Vec4([1.0, 0.95, 0.9, 1.0]))];
    let mut count = 0;
    while renderer
        .set_material_surface(MaterialHandle(count), Some((handle, &values)))
        .is_ok()
    {
        count += 1;
    }
    println!("surface shader on all {count} materials");
}

#[cfg(not(feature = "shader-compiler"))]
fn read_every_material_through_a_surface_shader(_: &mut VulkanRenderer) {
    panic!("ORRIN_PERF_SURFACE needs the shader-compiler feature");
}

/// `percent` of every hundred stress cubes moved onto a glowing clay or an
/// anisotropic one, alternately.
fn flag_stress_cubes(world: &mut World, renderer: &mut VulkanRenderer, percent: usize) {
    use orrin_core::gfx::{Material, RenderBackend};
    use orrin_core::scene::Name;
    let base = Material {
        base_color: glam::Vec3::splat(0.6),
        roughness: 0.6,
        ..Material::default()
    };
    let materials = [
        renderer.load_material(&Material {
            emissive: glam::Vec3::new(200.0, 120.0, 60.0),
            ..base
        }),
        renderer.load_material(&Material {
            anisotropy: 0.8,
            ..base
        }),
    ];
    let cubes: Vec<_> = world
        .entities()
        .filter_map(|entity| {
            let index = world
                .get::<Name>(entity)?
                .as_str()
                .strip_prefix("Stress Cube ")?
                .parse::<usize>()
                .ok()?;
            (index % 100 < percent).then_some((entity, index))
        })
        .collect();
    let count = cubes.len();
    for (entity, index) in cubes {
        world.insert(entity, materials[index % 2]);
    }
    println!("{count} stress cubes flagged");
}

/// Frames whose numbers are thrown away: the temporal resolve has no history on
/// its first, auto-exposure adapts over several, and the graph compiles on the
/// first one it sees.
const WARMUP: u64 = 30;

fn env_usize(key: &str, fallback: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|raw| raw.trim().parse().ok())
        .unwrap_or(fallback)
}

fn extent() -> [u32; 2] {
    match std::env::var("ORRIN_PERF_EXTENT") {
        Ok(raw) => {
            let (w, h) = raw
                .split_once(['x', 'X'])
                .expect("ORRIN_PERF_EXTENT is WIDTHxHEIGHT");
            [
                w.trim().parse().expect("width"),
                h.trim().parse().expect("height"),
            ]
        }
        Err(_) => [1920, 1080],
    }
}

fn headless_instance() -> Arc<Instance> {
    let library = VulkanLibrary::new().expect("failed to load vulkan library");
    Instance::new(
        library,
        InstanceCreateInfo {
            flags: InstanceCreateFlags::ENUMERATE_PORTABILITY,
            ..Default::default()
        },
    )
    .expect("failed to create a headless instance")
}

/// Counts heap allocations, on every thread, so `frame_cost` can report what a
/// frame allocates. AGENTS.md asks for none in the frame loop; this is the
/// number that says whether a frame keeps that.
struct CountingAllocator;

static ALLOCATIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

// SAFETY: every call is forwarded unchanged to the system allocator; the
// counter is a relaxed atomic increment with no other effect.
unsafe impl std::alloc::GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: forwarded with the caller's layout.
        unsafe { std::alloc::System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        // SAFETY: `ptr` came from `alloc` above, which is the system allocator's.
        unsafe { std::alloc::System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: std::alloc::Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: as above.
        unsafe { std::alloc::System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn allocations() -> u64 {
    ALLOCATIONS.load(std::sync::atomic::Ordering::Relaxed)
}

#[test]
#[ignore = "needs a GPU"]
fn frame_cost() {
    // The device and scene lines above the table are the engine's own, and
    // they are only printed once something is listening for them.
    orrin_core::logging::init(orrin_core::logging::LogConfig::for_this_build());
    // Before the scene is built: its texture decode is the first thing that
    // dispatches, and a pool built after that would not have been used for it.
    orrin_core::threads::init();
    let extent = extent();
    let frames = env_usize("ORRIN_PERF_FRAMES", 200) as u64;
    let instance = headless_instance();
    #[cfg(target_os = "macos")]
    let mut renderer = if std::env::var("ORRIN_BACKEND").as_deref() == Ok("metal") {
        VulkanRenderer::offscreen_metal(extent).expect("no Metal device")
    } else {
        VulkanRenderer::offscreen(&instance, extent)
    };
    #[cfg(not(target_os = "macos"))]
    let mut renderer = VulkanRenderer::offscreen(&instance, extent);

    let mut world = World::new();
    world.insert_resource(MotionBlurSettings::default());
    world.insert_resource(DofSettings::default());
    world.insert_resource(BloomSettings::default());
    world.insert_resource(HdrSettings::default());
    world.insert_resource(EnvironmentSettings::default());
    world.insert_resource(FogSettings::default());

    let scene = SceneChoice::from_env();
    scene.build(&mut world, &mut renderer);
    if let Some(spec) = StressSpec::from_env() {
        spawn_stress_scene(&mut world, &spec);
    }
    // The floor: every pass still runs, with nothing to draw into them. Built
    // from a real scene and then emptied rather than from an empty world,
    // because the camera, the sun and the environment are what the screen-space
    // passes cost anything at all against — a world with no sun is a frame with
    // no shadow passes, which is a different graph rather than a lighter one.
    if env_usize("ORRIN_PERF_EMPTY", 0) != 0 {
        let drawn: Vec<_> = world
            .entities()
            .filter(|&entity| world.has::<MeshHandle>(entity))
            .collect();
        for entity in drawn {
            world.despawn(entity);
        }
    }

    if env_usize("ORRIN_PERF_DECALS", 1) == 0 {
        let decals: Vec<_> = world
            .entities()
            .filter(|&entity| world.has::<orrin_core::scene::Decal>(entity))
            .collect();
        for entity in decals {
            world.despawn(entity);
        }
    }

    let flagged = env_usize("ORRIN_PERF_FLAGGED", 0);
    if flagged > 0 {
        flag_stress_cubes(&mut world, &mut renderer, flagged);
    }
    if env_usize("ORRIN_PERF_SURFACE", 0) != 0 {
        read_every_material_through_a_surface_shader(&mut renderer);
    }
    let skinned = env_usize("ORRIN_PERF_SKINNED", 0);
    if skinned > 0 {
        let figure = orrin_core::scene::animation::install_figure(&mut world, &mut renderer);
        let material = world
            .resource::<orrin_core::scene::Assets>()
            .materials()
            .map(|(_, handle)| handle)
            .min_by_key(|handle| handle.0)
            .expect("the scene loaded a material");
        let camera = *world.resource::<Camera>();
        let across = (skinned as f32).sqrt().ceil() as usize;
        let forward = (camera.target - camera.position)
            .with_y(0.0)
            .normalize_or_zero();
        let side = forward.cross(glam::Vec3::Y);
        for index in 0..skinned {
            let (row, column) = (index / across, index % across);
            let at = camera.target
                + side * (column as f32 - across as f32 * 0.5) * 0.8
                + forward * row as f32 * 0.8;
            let entity = orrin_core::scene::entities::spawn_mesh(
                &mut world,
                format!("Figure {index}"),
                orrin_core::scene::Transform::from_translation(at.with_y(0.0)),
                figure,
                material,
            );
            world.insert(
                entity,
                orrin_core::scene::animation::figure_animator(
                    (index % 5) as f32 / 4.0,
                    index as f32 * 0.1,
                ),
            );
        }
    }

    world.insert_resource(SsaoSettings {
        half_resolution: env_usize("ORRIN_PERF_SSAO_HALF", 1) != 0,
        ..SsaoSettings::default()
    });
    world.insert_resource(ContactShadowSettings::default());
    // Every stage that ships disabled, switched on together: each one is a
    // handful of compute nodes, and the frame they make between them is the one
    // a scheduling change has anything to work with.
    let post = env_usize("ORRIN_PERF_POST", 0) != 0;
    world.insert_resource(SsrSettings {
        enabled: post,
        ..SsrSettings::default()
    });
    world.insert_resource(SubsurfaceSettings {
        enabled: post,
        ..SubsurfaceSettings::default()
    });
    world.insert_resource(DofSettings {
        enabled: post,
        ..DofSettings::default()
    });
    world.insert_resource(MotionBlurSettings {
        enabled: post,
        ..MotionBlurSettings::default()
    });
    // The one that is not a boolean: fog is volumetric already and costs
    // nothing at zero density, so this is what puts the froxel grid in the
    // frame.
    world.insert_resource(FogSettings {
        density: if post { 0.02 } else { 0.0 },
        ..FogSettings::default()
    });
    world.insert_resource(DecalSettings::default());
    world.insert_resource(TransparencySettings::default());
    world.insert_resource(RefractionSettings::default());
    world.insert_resource(TaaSettings {
        msaa: env_usize("ORRIN_PERF_MSAA", 0) != 0,
        upscaling: match std::env::var("ORRIN_PERF_UPSCALE").as_deref() {
            Ok("quality") => Upscaling::Quality,
            Ok("balanced") => Upscaling::Balanced,
            Ok("performance") => Upscaling::Performance,
            Ok("ultra") => Upscaling::UltraPerformance,
            Ok(other) => panic!(
                "ORRIN_PERF_UPSCALE is quality, balanced, performance or ultra, not `{other}`"
            ),
            Err(_) => Upscaling::Native,
        },
        upscaler: match std::env::var("ORRIN_PERF_UPSCALER").as_deref() {
            Ok("fsr") => orrin_core::scene::Upscaler::Fsr,
            Ok("builtin") | Err(_) => orrin_core::scene::Upscaler::BuiltIn,
            Ok(other) => panic!("ORRIN_PERF_UPSCALER is fsr or builtin, not `{other}`"),
        },
        ..TaaSettings::default()
    });
    world.insert_resource(Culling::default());
    world.insert_resource(ShadowSettings {
        enabled: env_usize("ORRIN_PERF_SHADOWS", 1) != 0,
        fitted_cascades: env_usize("ORRIN_PERF_FITTED", 0) as u32,
        ..ShadowSettings::default()
    });

    if env_usize("ORRIN_PERF_DEFERRED", 0) != 0 {
        renderer.set_render_path(orrin_core::scene::RenderPath::Deferred);
    }
    let mut deferred = orrin_core::scene::DeferredSettings::default();
    if let Ok(size) = std::env::var("ORRIN_PERF_PREPASS") {
        deferred.prepass_size = size
            .trim()
            .parse()
            .expect("ORRIN_PERF_PREPASS is a share of the view's height, or inf");
    }
    deferred.detail_depth = env_usize("ORRIN_PERF_DETAIL_DEPTH", 1) != 0;
    deferred.msaa = env_usize("ORRIN_PERF_DEFERRED_MSAA", 0) != 0;
    deferred.resolve = match std::env::var("ORRIN_PERF_DEFERRED_SMAA").as_deref() {
        Ok("4x") => orrin_core::scene::DeferredResolve::Smaa4x,
        Ok(value) if value.trim() != "0" => orrin_core::scene::DeferredResolve::Smaa,
        _ => orrin_core::scene::DeferredResolve::Average,
    };
    renderer.set_deferred(deferred);

    if env_usize("ORRIN_PERF_RAYS", 0) != 0 {
        renderer.set_ray_tracing(orrin_core::scene::RayTracingSettings {
            debug_view: orrin_core::scene::RayDebugView::Instance,
            ..Default::default()
        });
    }

    if env_usize("ORRIN_PERF_GI", 0) != 0 {
        use orrin_core::scene::{GiGatherResolution, GiSettings};
        let gather = match std::env::var("ORRIN_PERF_GI_GATHER").as_deref() {
            Ok("half") => Some(GiGatherResolution::Half),
            Ok("quarter") => Some(GiGatherResolution::Quarter),
            _ => None,
        };
        renderer.set_gi(GiSettings {
            gather: gather.is_some(),
            gather_resolution: gather.unwrap_or_default(),
            ..GiSettings::default()
        });
    }

    let mut lighting = SceneLighting::default();
    let mut geometry = FrameGeometry::default();
    let mut decals: Vec<DecalInstance> = Vec::new();
    let aspect = extent[0] as f32 / extent[1] as f32;

    // Big enough that a GPU readback landing several frames late still finds the
    // frame it belongs to; the aggregate below reads the whole ring.
    let mut profiler = Profiler::new((frames + WARMUP) as usize + 8);
    profile::set_enabled(true);
    // The per-pass breakdown costs the overlap it measures: a timestamp around
    // every node drains passes the GPU would otherwise run together. Off, the
    // whole-frame row is what the hardware actually does, and the gap between
    // the two runs is the overlap the schedule is getting.
    let gpu_passes = env_usize("ORRIN_PERF_GPU_PASSES", 1) != 0;
    profile::set_gpu_passes_enabled(gpu_passes);

    let mut gpu_total = 0.0f64;
    let mut entities = 0usize;
    let mut draws = 0usize;
    let mut entries = 0usize;
    let (mut extract_allocations, mut render_allocations) = (0u64, 0u64);
    let motion = env_usize("ORRIN_PERF_MOTION", 0) != 0;
    let turning_sun = env_usize("ORRIN_PERF_SUN", 0) != 0;
    let start = *world.resource::<Camera>();
    for frame in 0..frames + WARMUP {
        if motion {
            systems::spin(&world, 1.0 / 60.0);
            // Six centimetres a frame: a walk, at sixty frames a second.
            let angle = frame as f32 * 0.01;
            let offset = glam::Vec3::new(angle.cos() - 1.0, 0.0, angle.sin()) * 6.0;
            let mut camera = world.resource_mut::<Camera>();
            camera.position = start.position + offset;
            camera.target = start.target + offset;
        }
        if turning_sun {
            world
                .query::<(
                    &mut orrin_core::scene::LocalTransform,
                    &orrin_core::scene::Light,
                )>()
                .for_each(|_, (transform, light)| {
                    if matches!(light, orrin_core::scene::Light::Directional { .. }) {
                        transform.0.rotation =
                            glam::Quat::from_rotation_y(0.002) * transform.0.rotation;
                    }
                });
        }
        let before_extract = allocations();
        // The engine throws its numbers away for the first few frames; so does
        // this, by restarting the profiler once the transient is over.
        if frame == WARMUP {
            profiler = Profiler::new(frames as usize + 8);
        }
        {
            let _phase = profile::scope("extract");
            if skinned > 0 {
                let _s = profile::scope("animation");
                orrin_core::scene::animation::animate(&world, 1.0 / 60.0, true);
                orrin_core::scene::animation::sync_skinning(&world, &mut renderer);
            }
            {
                let _s = profile::scope("propagate");
                orrin_core::scene::propagate_transforms(&mut world);
            }
            {
                let _s = profile::scope("lighting");
                systems::extract_lighting(&world, &mut lighting);
            }
            {
                let _s = profile::scope("decals");
                systems::extract_decals(&world, aspect, &mut decals);
            }
            {
                let _s = profile::scope("geometry");
                systems::extract_geometry(&world, aspect, &mut geometry);
            }
            entities = geometry.visible().len();
            // What the CPU actually records: one `draw_indexed` per maximal
            // (mesh, material) run, per list. The entity count says how much
            // there is to draw; this says how many commands saying so the
            // recording costs, which is the number the per-draw work scales
            // with.
            // Every entry of every list: the opaque set the dispatch is offered,
            // and the two blended orders the host still writes.
            entries = geometry.visible().len()
                + geometry.transparent().len()
                + geometry.refractive().len();
            draws = geometry.visible().runs().count()
                + geometry.transparent().runs().count()
                + geometry.refractive().runs().count();
        }

        let camera = *world.resource::<Camera>();
        let shadow_settings = *world.resource::<ShadowSettings>();
        let before_render = allocations();
        {
            let _phase = profile::scope("render submit");
            renderer.render_with_overlay(
                geometry.visible(),
                geometry.transparent(),
                geometry.refractive(),
                &decals,
                &lighting,
                &camera,
                &world.resource::<SsaoSettings>().clone(),
                &world.resource::<ContactShadowSettings>().clone(),
                &world.resource::<SsrSettings>().clone(),
                &world.resource::<SubsurfaceSettings>().clone(),
                &world.resource::<TransparencySettings>().clone(),
                &world.resource::<RefractionSettings>().clone(),
                &world.resource::<TaaSettings>().clone(),
                &world.resource::<MotionBlurSettings>().clone(),
                &world.resource::<DofSettings>().clone(),
                &world.resource::<BloomSettings>().clone(),
                &world.resource::<HdrSettings>().clone(),
                &world.resource::<EnvironmentSettings>().clone(),
                &world.resource::<FogSettings>().clone(),
                1.0 / 60.0,
                &[],
                profiler.frame_index(),
                shadow_settings.enabled.then_some(&shadow_settings),
                None,
                None,
            );
        }
        let after_render = allocations();
        renderer.drain_gpu_spans(&mut profiler);
        profiler.end_frame();
        if frame >= WARMUP {
            gpu_total += renderer.gpu_frame_ms().unwrap_or(0.0) as f64;
            extract_allocations += before_render - before_extract;
            render_allocations += after_render - before_render;
        }
    }

    println!(
        "\nscene {scene:?} at {}x{}, {frames} frames, {} worker threads, {entities} visible \
         items, {draws} recorded draws, {entries} list entries",
        extent[0],
        extent[1],
        orrin_core::threads::count(),
    );
    // The row for an optimisation that costs no frame time. Transient aliasing
    // moves this number and nothing else in this file, so without it there is no
    // table to choose it against — `ORRIN_ALIAS=0` is the other side.
    println!(
        "     {:<28} {:>9.1} extract, {:.1} render",
        "heap allocations / frame",
        extract_allocations as f64 / frames as f64,
        render_allocations as f64 / frames as f64,
    );
    println!(
        "     {:<28} {:>9.3} ms",
        "gpu frame (renderer)",
        gpu_total / frames as f64
    );
    let (used, total) = renderer.gpu_memory();
    match used {
        Some(used) => println!(
            "     {:<28} {:>9.1} MB of {:.0} MB",
            "device-local memory",
            used as f64 / 1e6,
            total as f64 / 1e6,
        ),
        None => println!(
            "     {:<28} not reported by this driver",
            "device-local memory"
        ),
    }
    let upscaler = renderer.upscaler_status();
    println!(
        "     {:<28} {:?}{}{}",
        "temporal resolve",
        upscaler.running,
        upscaler
            .provider
            .as_ref()
            .map_or(String::new(), |provider| format!(", {provider}")),
        upscaler.memory_bytes.map_or(String::new(), |bytes| format!(
            ", {:.1} MB",
            bytes as f64 / 1e6
        )),
    );
    if let Some(reason) = &upscaler.reason {
        println!("     {:<28} {reason}", "");
    }
    let traced = renderer.traced_scene_bytes();
    if traced > 0 {
        println!(
            "     {:<28} {:>9.1} MB",
            "acceleration structures",
            traced as f64 / 1e6,
        );
    }
    for lane in [Lane::Cpu, Lane::Gpu] {
        let mut rows = profiler.aggregate(lane);
        rows.sort_by(|a, b| b.avg_ms.total_cmp(&a.avg_ms));
        println!(
            "\n{lane:?}: {:<28} {:>9} {:>9} {:>7}",
            "pass", "avg ms", "max ms", "calls"
        );
        for row in rows {
            println!(
                "     {:<28} {:>9.3} {:>9.3} {:>7}",
                row.name, row.avg_ms, row.max_ms, row.calls
            );
        }
    }
}

/// What importing a model costs, at each point on the thread axis, back to back
/// in one process.
///
/// Back to back is the whole point. A load measured today against a number from
/// last week compares two machines' page caches as much as two builds, and the
/// first load of a `.gltf` pays for pulling seventy JPEGs off disk that every
/// later one finds in cache. So this loads once to warm, then loads again at
/// each setting, and prints the settings beside each other.
///
/// The phase split it reports is the one the axis can actually separate: decode
/// is the only part of an import that runs on the pool, so the row at one thread
/// is `serial + decode` and the difference from the widest row is what
/// parallelism took off the decode. Whatever does not shrink is the serial
/// remainder — glTF parse, buffer reads, and the mesh import.
///
/// ```text
/// cargo test --release -p orrin-core --test perf -- --ignored model_load --nocapture
/// ```
///
/// - `ORRIN_SPONZA` names the model, exactly as the `sponza` scene does; the
///   default is the path `scripts/fetch-sponza.sh` writes.
/// - `ORRIN_PERF_THREADS` is the axis, comma separated — the default is `1` and
///   whatever `ORRIN_THREADS` resolved to.
/// - `ORRIN_PERF_LOADS` averages each point over that many loads (default 3).
#[test]
#[ignore = "needs a model on disk"]
fn model_load_cost() {
    orrin_core::logging::init(orrin_core::logging::LogConfig::for_this_build());
    orrin_core::threads::init();

    let path = model_path();
    let settings = ImportSettings::default();
    let loads = env_usize("ORRIN_PERF_LOADS", 3).max(1);

    let axis: Vec<usize> = match std::env::var("ORRIN_PERF_THREADS") {
        Ok(raw) => raw
            .split(',')
            .filter_map(|field| field.trim().parse::<usize>().ok())
            .filter(|&threads| threads > 0)
            .collect(),
        Err(_) => {
            let widest = orrin_core::threads::count();
            if widest > 1 { vec![1, widest] } else { vec![1] }
        }
    };
    assert!(
        !axis.is_empty(),
        "ORRIN_PERF_THREADS named no valid setting"
    );

    // Warm the page cache, and fail here rather than inside the timed loop if
    // the model is missing — a first row of "file not found" would otherwise be
    // reported as a very fast import.
    let warm =
        model::load(&path, &settings).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let images = warm.images.len();
    let megapixels: f64 = warm
        .images
        .iter()
        .map(|image| f64::from(image.width) * f64::from(image.height) / 1.0e6)
        .sum();
    println!(
        "\n{}: {} primitives, {} materials, {images} images, {megapixels:.1} MP decoded, \
         best of {loads} per setting",
        path.display(),
        warm.primitives.len(),
        warm.materials.len(),
    );
    drop(warm);

    println!(
        "\n{:>7} {:>10} {:>10} {:>9} {:>8}",
        "threads", "best ms", "mean ms", "MP/s", "speedup"
    );

    let mut baseline: Option<f64> = None;
    for &threads in &axis {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("a measurement pool");
        // `threads::map` reads the pool it is *in*, so `install` is what moves
        // the axis without a fresh process per point — and at one thread it
        // takes the serial path rather than paying a pool of one.
        let samples: Vec<f64> = pool.install(|| {
            (0..loads)
                .map(|_| {
                    let start = std::time::Instant::now();
                    let model = model::load(&path, &settings).expect("the model loaded once");
                    let elapsed = start.elapsed().as_secs_f64() * 1.0e3;
                    drop(model);
                    elapsed
                })
                .collect()
        });

        let best = samples.iter().copied().fold(f64::INFINITY, f64::min);
        let mean = samples.iter().sum::<f64>() / samples.len() as f64;
        let baseline = *baseline.get_or_insert(best);
        println!(
            "{threads:>7} {best:>10.1} {mean:>10.1} {:>9.1} {:>7.2}x",
            megapixels / (best / 1.0e3),
            baseline / best,
        );
    }
}

/// The model both harnesses below measure: `ORRIN_SPONZA`, or the path
/// `scripts/fetch-sponza.sh` writes — anchored at the workspace root rather than
/// the working directory, because the engine runs from the root and a test runs
/// from its package.
///
/// The default is repeated from `sponza::DEFAULT_PATH` rather than exported:
/// measuring an import is the wrong reason for one scene's private default to
/// become public API.
fn model_path() -> std::path::PathBuf {
    const DEFAULT_MODEL: &str = "assets/sponza/Sponza.gltf";
    match std::env::var_os("ORRIN_SPONZA") {
        Some(named) => std::path::PathBuf::from(named),
        None => std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(DEFAULT_MODEL),
    }
}

/// The thread count must not be able to change a pixel.
///
/// Asserted where the change actually is rather than through a rendered frame:
/// decode is the only thing that runs on the pool, so a texture that came back
/// different — reordered, truncated, or a decoder with shared state — is the
/// only way threading could reach the screen at all. Comparing the imported
/// images directly says which image and how, where a golden PNG would only say
/// that something moved.
#[test]
#[ignore = "needs a model on disk"]
fn a_parallel_import_decodes_what_a_serial_one_does() {
    orrin_core::threads::init();
    let path = model_path();
    let settings = ImportSettings::default();

    let load = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("a measurement pool")
            .install(|| {
                model::load(&path, &settings)
                    .unwrap_or_else(|error| panic!("{}: {error}", path.display()))
            })
    };

    let serial = load(1);
    let parallel = load(orrin_core::threads::count().max(2));

    assert_eq!(
        serial.images.len(),
        parallel.images.len(),
        "the two imports disagree about how many images the model has",
    );
    for (index, (a, b)) in serial.images.iter().zip(&parallel.images).enumerate() {
        assert_eq!(
            (a.width, a.height),
            (b.width, b.height),
            "image {index} came back at a different size",
        );
        assert!(
            a.pixels == b.pixels,
            "image {index} decoded to different pixels",
        );
    }
}
