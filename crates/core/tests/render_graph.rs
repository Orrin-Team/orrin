//! The synchronisation tripwire the render graph exists to make possible (#7).
//!
//! A wrong barrier is the worst bug the renderer can have: it produces correct
//! pixels on the machine that wrote it and a race on someone else's scheduler,
//! and it survives review because nobody reads a barrier and sees it is one flag
//! too loose. The graph derives them instead, which means the derivation itself
//! can be pinned — this file renders the reference frame's plan to text and
//! compares it against a checked-in baseline.
//!
//! **What a failure means.** The plan changed. That is legitimate whenever the
//! frame's structure changed on purpose, and a regression whenever it didn't:
//! a barrier that quietly loosens, a transition that disappears, a pass that
//! moves. Read the diff before regenerating — the baseline is the review, so
//! updating it without reading it spends the whole mechanism.
//!
//! Regenerate with `ORRIN_UPDATE_GOLDEN=1 cargo test -p orrin-core --test
//! render_graph`, and put the diff in the commit.
//!
//! It runs on a GPU-less CI runner because compiling a graph takes no `Device`,
//! which is the property that made the derivation worth doing this way.

use std::fs;
use std::path::PathBuf;

use orrin_core::gfx::format::Format;
use orrin_core::gfx::graph::ImageDesc;
use orrin_core::gfx::vulkan::frame::{FrameConfig, ShotView, declare};
use orrin_core::gfx::vulkan::wireframe::Wireframe;
use orrin_core::scene::Upscaling;

/// The swapchain format the baseline is written against. Real ones vary by
/// surface; the plan does not depend on it, and pinning it keeps the file from
/// depending on whoever regenerated it.
const COLOR_FORMAT: Format = Format::Bgra8Srgb;

/// The bloom chain length the baseline is written against — what
/// `bloom::mip_count` yields for any frame from 1080p up. Pinned for the same
/// reason as the format: the plan should not depend on the window whoever
/// regenerated it happened to have open.
const BLOOM_MIPS: u8 = 6;

fn configs() -> Vec<(&'static str, FrameConfig)> {
    vec![
        // The multisampled path, which is no longer the default and so needs
        // saying explicitly. It is the one shape where the forward pass writes
        // depth: everything else in this file borrows the geometry prepass's
        // read-only, which is what the `EQUAL` test is for. Both variants are
        // here because the pair is exactly what a regression would collapse —
        // an MSAA frame that stopped resolving, or a one-sample frame that
        // started declaring a depth *write* and quietly took the prepass's
        // single-writer guarantee with it.
        (
            "editor frame, MSAA on",
            FrameConfig {
                skinning: false,
                color_format: COLOR_FORMAT,
                msaa: true,
                ssao: true,
                ssao_half_res: false,
                contact_shadows: false,
                ssr: false,
                subsurface: false,
                transparency: false,
                refraction: false,
                taa: true,
                auto_exposure: true,
                motion_blur: false,
                dof: false,
                volumetric_fog: false,
                bloom_mips: BLOOM_MIPS,
                overlay: true,
                outline: true,
                gizmo: true,
                ui: false,
                presents: true,
                shadow_atlas: 0,
                async_compute: false,
                occlusion_culling: false,
                wireframe: None,
                material_preview: false,
                screenshot: None,
                ray_tracing: false,
                ray_debug: false,
                ray_reflections: false,
                ray_path_trace: false,
                gi_probes: 0,
                gi_gather: 0,
                upscaling: Upscaling::Native,
                vendor_resolve: false,
                deferred: false,
                sun_shadow_mask: false,
                decals: false,
                decal_materials: false,
                deferred_prepass: false,
                deferred_flagged: false,
                detail_depth: false,
                deferred_msaa: false,
                smaa: false,
                smaa_temporal: false,
            },
        ),
        // MSAA with the diffusion on, which is the five-attachment forward pass:
        // two multisampled colour targets and two resolves. The one-sample frame
        // with diffusion has three attachments and so shares a count with the
        // multisampled frame without it — see `clear_values`, which is why that
        // function reads the sample count rather than counting.
        (
            "editor frame, MSAA and subsurface on",
            FrameConfig {
                skinning: false,
                color_format: COLOR_FORMAT,
                msaa: true,
                ssao: true,
                ssao_half_res: false,
                contact_shadows: false,
                ssr: false,
                subsurface: true,
                transparency: false,
                refraction: false,
                taa: true,
                auto_exposure: true,
                motion_blur: false,
                dof: false,
                volumetric_fog: false,
                bloom_mips: BLOOM_MIPS,
                overlay: true,
                outline: true,
                gizmo: true,
                ui: false,
                presents: true,
                shadow_atlas: 0,
                async_compute: false,
                occlusion_culling: false,
                wireframe: None,
                material_preview: false,
                screenshot: None,
                ray_tracing: false,
                ray_debug: false,
                ray_reflections: false,
                ray_path_trace: false,
                gi_probes: 0,
                gi_gather: 0,
                upscaling: Upscaling::Native,
                vendor_resolve: false,
                deferred: false,
                sun_shadow_mask: false,
                decals: false,
                decal_materials: false,
                deferred_prepass: false,
                deferred_flagged: false,
                detail_depth: false,
                deferred_msaa: false,
                smaa: false,
                smaa_temporal: false,
            },
        ),
        (
            "editor frame, TAA and SSAO on",
            FrameConfig {
                skinning: false,
                color_format: COLOR_FORMAT,
                msaa: false,
                ssao: true,
                ssao_half_res: false,
                contact_shadows: false,
                ssr: false,
                subsurface: false,
                transparency: false,
                refraction: false,
                taa: true,
                auto_exposure: true,
                motion_blur: false,
                dof: false,
                volumetric_fog: false,
                bloom_mips: BLOOM_MIPS,
                overlay: true,
                outline: true,
                gizmo: true,
                ui: false,
                presents: true,
                shadow_atlas: 0,
                async_compute: false,
                occlusion_culling: false,
                wireframe: None,
                material_preview: false,
                screenshot: None,
                ray_tracing: false,
                ray_debug: false,
                ray_reflections: false,
                ray_path_trace: false,
                gi_probes: 0,
                gi_gather: 0,
                upscaling: Upscaling::Native,
                vendor_resolve: false,
                deferred: false,
                sun_shadow_mask: false,
                decals: false,
                decal_materials: false,
                deferred_prepass: false,
                deferred_flagged: false,
                detail_depth: false,
                deferred_msaa: false,
                smaa: false,
                smaa_temporal: false,
            },
        ),
        // Four cascades write four layers of one image, which the graph tracks
        // as one resource — so consecutive cascades are separated by a
        // write-after-write barrier with no layout transition. That
        // serialisation is the cost of not tracking subresources in v1, and it
        // is in the baseline so that removing it later is a visible diff rather
        // than a silent one.
        (
            "editor frame, four cascades",
            FrameConfig {
                skinning: false,
                color_format: COLOR_FORMAT,
                msaa: false,
                ssao: true,
                ssao_half_res: false,
                contact_shadows: false,
                ssr: false,
                subsurface: false,
                transparency: false,
                refraction: false,
                taa: false,
                auto_exposure: true,
                motion_blur: false,
                dof: false,
                volumetric_fog: false,
                bloom_mips: BLOOM_MIPS,
                overlay: true,
                outline: true,
                gizmo: true,
                ui: false,
                presents: true,
                shadow_atlas: 4096,
                async_compute: false,
                occlusion_culling: false,
                wireframe: None,
                material_preview: false,
                screenshot: None,
                ray_tracing: false,
                ray_debug: false,
                ray_reflections: false,
                ray_path_trace: false,
                gi_probes: 0,
                gi_gather: 0,
                upscaling: Upscaling::Native,
                vendor_resolve: false,
                deferred: false,
                sun_shadow_mask: false,
                decals: false,
                decal_materials: false,
                deferred_prepass: false,
                deferred_flagged: false,
                detail_depth: false,
                deferred_msaa: false,
                smaa: false,
                smaa_temporal: false,
            },
        ),
        // SSAO off is a different graph, not a flag read at record time: the
        // three passes are never registered and the forward pass never declares
        // the read. Both shapes are baselined because both ship. Bloom is off
        // here too, which is the shape where the tonemap pass declares no bloom
        // input and samples a 1x1 black view instead.
        (
            "editor frame, SSAO off",
            FrameConfig {
                skinning: false,
                color_format: COLOR_FORMAT,
                msaa: false,
                ssao: false,
                ssao_half_res: false,
                contact_shadows: false,
                ssr: false,
                subsurface: false,
                transparency: false,
                refraction: false,
                taa: false,
                auto_exposure: true,
                motion_blur: false,
                dof: false,
                volumetric_fog: false,
                bloom_mips: 0,
                overlay: true,
                outline: true,
                gizmo: true,
                ui: false,
                presents: true,
                shadow_atlas: 0,
                async_compute: false,
                occlusion_culling: false,
                wireframe: None,
                material_preview: false,
                screenshot: None,
                ray_tracing: false,
                ray_debug: false,
                ray_reflections: false,
                ray_path_trace: false,
                gi_probes: 0,
                gi_gather: 0,
                upscaling: Upscaling::Native,
                vendor_resolve: false,
                deferred: false,
                sun_shadow_mask: false,
                decals: false,
                decal_materials: false,
                deferred_prepass: false,
                deferred_flagged: false,
                detail_depth: false,
                deferred_msaa: false,
                smaa: false,
                smaa_temporal: false,
            },
        ),
        // The shape that proves the prepass belongs to the frame rather than to
        // SSAO: nothing reads its normal target here, and it still runs, because
        // TAA needs the motion vectors that come off the same rasterisation.
        (
            "editor frame, TAA without SSAO",
            FrameConfig {
                skinning: false,
                color_format: COLOR_FORMAT,
                msaa: false,
                ssao: false,
                ssao_half_res: false,
                contact_shadows: false,
                ssr: false,
                subsurface: false,
                transparency: false,
                refraction: false,
                taa: true,
                auto_exposure: true,
                motion_blur: false,
                dof: false,
                volumetric_fog: false,
                bloom_mips: BLOOM_MIPS,
                overlay: true,
                outline: true,
                gizmo: true,
                ui: false,
                presents: true,
                shadow_atlas: 0,
                async_compute: false,
                occlusion_culling: false,
                wireframe: None,
                material_preview: false,
                screenshot: None,
                ray_tracing: false,
                ray_debug: false,
                ray_reflections: false,
                ray_path_trace: false,
                gi_probes: 0,
                gi_gather: 0,
                upscaling: Upscaling::Native,
                vendor_resolve: false,
                deferred: false,
                sun_shadow_mask: false,
                decals: false,
                decal_materials: false,
                deferred_prepass: false,
                deferred_flagged: false,
                detail_depth: false,
                deferred_msaa: false,
                smaa: false,
                smaa_temporal: false,
            },
        ),
        // Metering off is the other shape that ships. Worth baselining for one
        // thing in particular: the tonemap pass still declares its read of
        // `exposure`, an import nothing writes in this configuration. That is
        // legal where reading an unwritten *transient* is not, and it is what
        // lets one tonemap pipeline serve both modes.
        (
            "editor frame, auto exposure off",
            FrameConfig {
                skinning: false,
                color_format: COLOR_FORMAT,
                msaa: false,
                ssao: true,
                ssao_half_res: false,
                contact_shadows: false,
                ssr: false,
                subsurface: false,
                transparency: false,
                refraction: false,
                taa: false,
                auto_exposure: false,
                motion_blur: false,
                dof: false,
                volumetric_fog: false,
                bloom_mips: BLOOM_MIPS,
                overlay: true,
                outline: true,
                gizmo: true,
                ui: false,
                presents: true,
                shadow_atlas: 0,
                async_compute: false,
                occlusion_culling: false,
                wireframe: None,
                material_preview: false,
                screenshot: None,
                ray_tracing: false,
                ray_debug: false,
                ray_reflections: false,
                ray_path_trace: false,
                gi_probes: 0,
                gi_gather: 0,
                upscaling: Upscaling::Native,
                vendor_resolve: false,
                deferred: false,
                sun_shadow_mask: false,
                decals: false,
                decal_materials: false,
                deferred_prepass: false,
                deferred_flagged: false,
                detail_depth: false,
                deferred_msaa: false,
                smaa: false,
                smaa_temporal: false,
            },
        ),
        // A window too small for a real chain still gets one level, and that
        // shape has no upsample pass in it at all — so the tonemap pass
        // composites the down chain directly. It is the case where `result()`
        // takes its other branch, and nothing else in the suite reaches it.
        (
            "editor frame, one bloom level",
            FrameConfig {
                skinning: false,
                color_format: COLOR_FORMAT,
                msaa: false,
                ssao: true,
                ssao_half_res: false,
                contact_shadows: false,
                ssr: false,
                subsurface: false,
                transparency: false,
                refraction: false,
                taa: false,
                auto_exposure: true,
                motion_blur: false,
                dof: false,
                volumetric_fog: false,
                bloom_mips: 1,
                overlay: true,
                outline: true,
                gizmo: true,
                ui: false,
                presents: true,
                shadow_atlas: 0,
                async_compute: false,
                occlusion_culling: false,
                wireframe: None,
                material_preview: false,
                screenshot: None,
                ray_tracing: false,
                ray_debug: false,
                ray_reflections: false,
                ray_path_trace: false,
                gi_probes: 0,
                gi_gather: 0,
                upscaling: Upscaling::Native,
                vendor_resolve: false,
                deferred: false,
                sun_shadow_mask: false,
                decals: false,
                decal_materials: false,
                deferred_prepass: false,
                deferred_flagged: false,
                detail_depth: false,
                deferred_msaa: false,
                smaa: false,
                smaa_temporal: false,
            },
        ),
        // The froxel fog, with the cascades it exists to read. Worth baselining
        // for two things the rest of the suite cannot show. The scatter pass is
        // an *import* read and written by one pass, which is the shape the
        // reprojection needs and the only one in the frame besides TAA's. And
        // the fog is the one effect whose result a *geometry* pass consumes: the
        // forward pass declares the volume as an input, so the two dispatches
        // land ahead of shading rather than in the composite chain after it, and
        // a diff that moved them would be a diff in what the geometry can see.
        (
            "editor frame, volumetric fog with cascades",
            FrameConfig {
                skinning: false,
                color_format: COLOR_FORMAT,
                msaa: false,
                ssao: true,
                ssao_half_res: false,
                contact_shadows: false,
                ssr: false,
                subsurface: false,
                transparency: true,
                refraction: false,
                taa: true,
                auto_exposure: true,
                motion_blur: false,
                dof: false,
                volumetric_fog: true,
                bloom_mips: BLOOM_MIPS,
                overlay: true,
                outline: true,
                gizmo: true,
                ui: false,
                presents: true,
                shadow_atlas: 4096,
                async_compute: false,
                occlusion_culling: false,
                wireframe: None,
                material_preview: false,
                screenshot: None,
                ray_tracing: false,
                ray_debug: false,
                ray_reflections: false,
                ray_path_trace: false,
                gi_probes: 0,
                gi_gather: 0,
                upscaling: Upscaling::Native,
                vendor_resolve: false,
                deferred: false,
                sun_shadow_mask: false,
                decals: false,
                decal_materials: false,
                deferred_prepass: false,
                deferred_flagged: false,
                detail_depth: false,
                deferred_msaa: false,
                smaa: false,
                smaa_temporal: false,
            },
        ),
        // The whole optical chain at once: lens, then shutter, then sensor.
        // Worth baselining as one shape rather than two because the passes are
        // chained through `scene_color` — each rebinds it for the next — so the
        // barriers between them are the thing that would break if the order
        // were ever rearranged.
        (
            "editor frame, depth of field and motion blur",
            FrameConfig {
                skinning: false,
                color_format: COLOR_FORMAT,
                msaa: false,
                ssao: true,
                ssao_half_res: false,
                contact_shadows: false,
                ssr: false,
                subsurface: false,
                transparency: false,
                refraction: false,
                taa: true,
                auto_exposure: true,
                motion_blur: true,
                dof: true,
                volumetric_fog: false,
                bloom_mips: BLOOM_MIPS,
                overlay: true,
                outline: true,
                gizmo: true,
                ui: false,
                presents: true,
                shadow_atlas: 0,
                async_compute: false,
                occlusion_culling: false,
                wireframe: None,
                material_preview: false,
                screenshot: None,
                ray_tracing: false,
                ray_debug: false,
                ray_reflections: false,
                ray_path_trace: false,
                gi_probes: 0,
                gi_gather: 0,
                upscaling: Upscaling::Native,
                vendor_resolve: false,
                deferred: false,
                sun_shadow_mask: false,
                decals: false,
                decal_materials: false,
                deferred_prepass: false,
                deferred_flagged: false,
                detail_depth: false,
                deferred_msaa: false,
                smaa: false,
                smaa_temporal: false,
            },
        ),
        // The other shape that proves the prepass belongs to the frame rather
        // than to any one consumer: SSAO and TAA are both off here, and it still
        // runs, because motion blur needs the velocities and depth of field
        // needs the depth. It is also the only configuration where the chain
        // reads the forward pass's resolve directly instead of a TAA output.
        (
            "editor frame, depth of field and motion blur without TAA",
            FrameConfig {
                skinning: false,
                color_format: COLOR_FORMAT,
                msaa: false,
                ssao: false,
                ssao_half_res: false,
                contact_shadows: false,
                ssr: false,
                subsurface: false,
                transparency: false,
                refraction: false,
                taa: false,
                auto_exposure: true,
                motion_blur: true,
                dof: true,
                volumetric_fog: false,
                bloom_mips: BLOOM_MIPS,
                overlay: true,
                outline: true,
                gizmo: true,
                ui: false,
                presents: true,
                shadow_atlas: 0,
                async_compute: false,
                occlusion_culling: false,
                wireframe: None,
                material_preview: false,
                screenshot: None,
                ray_tracing: false,
                ray_debug: false,
                ray_reflections: false,
                ray_path_trace: false,
                gi_probes: 0,
                gi_gather: 0,
                upscaling: Upscaling::Native,
                vendor_resolve: false,
                deferred: false,
                sun_shadow_mask: false,
                decals: false,
                decal_materials: false,
                deferred_prepass: false,
                deferred_flagged: false,
                detail_depth: false,
                deferred_msaa: false,
                smaa: false,
                smaa_temporal: false,
            },
        ),
        // Reflections are the first thing to sit *between* shading and the
        // temporal resolve, so this shape is what pins that the resolve reads
        // the composite's output rather than the forward pass's own. It is also
        // where the depth pyramid appears: one image, one pass writing every
        // level, and the trace sampling it afterwards.
        (
            "editor frame, screen-space reflections",
            FrameConfig {
                skinning: false,
                color_format: COLOR_FORMAT,
                msaa: false,
                ssao: true,
                ssao_half_res: false,
                contact_shadows: false,
                ssr: true,
                subsurface: false,
                transparency: false,
                refraction: false,
                taa: true,
                auto_exposure: true,
                motion_blur: false,
                dof: false,
                volumetric_fog: false,
                bloom_mips: BLOOM_MIPS,
                overlay: true,
                outline: true,
                gizmo: true,
                ui: false,
                presents: true,
                shadow_atlas: 0,
                async_compute: false,
                occlusion_culling: false,
                wireframe: None,
                material_preview: false,
                screenshot: None,
                ray_tracing: false,
                ray_debug: false,
                ray_reflections: false,
                ray_path_trace: false,
                gi_probes: 0,
                gi_gather: 0,
                upscaling: Upscaling::Native,
                vendor_resolve: false,
                deferred: false,
                sun_shadow_mask: false,
                decals: false,
                decal_materials: false,
                deferred_prepass: false,
                deferred_flagged: false,
                detail_depth: false,
                deferred_msaa: false,
                smaa: false,
                smaa_temporal: false,
            },
        ),
        // And the same without a resolve behind it, which is the shape where
        // the composite's output *is* what the optical chain and the tonemap
        // read.
        (
            "editor frame, reflections without TAA",
            FrameConfig {
                skinning: false,
                color_format: COLOR_FORMAT,
                msaa: false,
                ssao: false,
                ssao_half_res: false,
                contact_shadows: false,
                ssr: true,
                subsurface: false,
                transparency: false,
                refraction: false,
                taa: false,
                auto_exposure: true,
                motion_blur: false,
                dof: false,
                volumetric_fog: false,
                bloom_mips: BLOOM_MIPS,
                overlay: true,
                outline: true,
                gizmo: true,
                ui: false,
                presents: true,
                shadow_atlas: 0,
                async_compute: false,
                occlusion_culling: false,
                wireframe: None,
                material_preview: false,
                screenshot: None,
                ray_tracing: false,
                ray_debug: false,
                ray_reflections: false,
                ray_path_trace: false,
                gi_probes: 0,
                gi_gather: 0,
                upscaling: Upscaling::Native,
                vendor_resolve: false,
                deferred: false,
                sun_shadow_mask: false,
                decals: false,
                decal_materials: false,
                deferred_prepass: false,
                deferred_flagged: false,
                detail_depth: false,
                deferred_msaa: false,
                smaa: false,
                smaa_temporal: false,
            },
        ),
        // What actually ships in the editor: the march sits between the prepass
        // and shading, and the forward pass declares a read of its mask beside
        // the one it declares of the AO. Two single-channel screen-space inputs
        // to one pass is the shape that would break if either were ever moved
        // behind it.
        (
            "editor frame, contact shadows",
            FrameConfig {
                skinning: false,
                color_format: COLOR_FORMAT,
                msaa: false,
                ssao: true,
                ssao_half_res: false,
                contact_shadows: true,
                ssr: false,
                subsurface: false,
                transparency: false,
                refraction: false,
                taa: true,
                auto_exposure: true,
                motion_blur: false,
                dof: false,
                volumetric_fog: false,
                bloom_mips: BLOOM_MIPS,
                overlay: true,
                outline: true,
                gizmo: true,
                ui: false,
                presents: true,
                shadow_atlas: 4096,
                async_compute: false,
                occlusion_culling: false,
                wireframe: None,
                material_preview: false,
                screenshot: None,
                ray_tracing: false,
                ray_debug: false,
                ray_reflections: false,
                ray_path_trace: false,
                gi_probes: 0,
                gi_gather: 0,
                upscaling: Upscaling::Native,
                vendor_resolve: false,
                deferred: false,
                sun_shadow_mask: false,
                decals: false,
                decal_materials: false,
                deferred_prepass: false,
                deferred_flagged: false,
                detail_depth: false,
                deferred_msaa: false,
                smaa: false,
                smaa_temporal: false,
            },
        ),
        // And the march on its own, which is the shape that proves it keeps the
        // geometry prepass in the frame by itself: nothing else here reads
        // depth, normals or motion, and the prepass still runs.
        (
            "editor frame, contact shadows alone",
            FrameConfig {
                skinning: false,
                color_format: COLOR_FORMAT,
                msaa: false,
                ssao: false,
                ssao_half_res: false,
                contact_shadows: true,
                ssr: false,
                subsurface: false,
                transparency: false,
                refraction: false,
                taa: false,
                auto_exposure: false,
                motion_blur: false,
                dof: false,
                volumetric_fog: false,
                bloom_mips: 0,
                overlay: true,
                outline: true,
                gizmo: true,
                ui: false,
                presents: true,
                shadow_atlas: 0,
                async_compute: false,
                occlusion_culling: false,
                wireframe: None,
                material_preview: false,
                screenshot: None,
                ray_tracing: false,
                ray_debug: false,
                ray_reflections: false,
                ray_path_trace: false,
                gi_probes: 0,
                gi_gather: 0,
                upscaling: Upscaling::Native,
                vendor_resolve: false,
                deferred: false,
                sun_shadow_mask: false,
                decals: false,
                decal_materials: false,
                deferred_prepass: false,
                deferred_flagged: false,
                detail_depth: false,
                deferred_msaa: false,
                smaa: false,
                smaa_temporal: false,
            },
        ),
        // The punctual atlas: one pass however many lights cast, because a tile
        // is a viewport rather than a node. That is the whole reason it is an
        // atlas, so the plan is where it should be pinned — six faces of eight
        // lights appearing here as forty-eight passes would be the regression.
        (
            "editor frame, punctual shadow atlas",
            FrameConfig {
                skinning: false,
                color_format: COLOR_FORMAT,
                msaa: false,
                ssao: true,
                ssao_half_res: false,
                contact_shadows: true,
                ssr: false,
                subsurface: false,
                transparency: false,
                refraction: false,
                taa: true,
                auto_exposure: true,
                motion_blur: false,
                dof: false,
                volumetric_fog: false,
                bloom_mips: BLOOM_MIPS,
                overlay: true,
                outline: true,
                gizmo: true,
                ui: false,
                presents: true,
                shadow_atlas: 4096,
                async_compute: false,
                occlusion_culling: false,
                wireframe: None,
                material_preview: false,
                screenshot: None,
                ray_tracing: false,
                ray_debug: false,
                ray_reflections: false,
                ray_path_trace: false,
                gi_probes: 0,
                gi_gather: 0,
                upscaling: Upscaling::Native,
                vendor_resolve: false,
                deferred: false,
                sun_shadow_mask: false,
                decals: false,
                decal_materials: false,
                deferred_prepass: false,
                deferred_flagged: false,
                detail_depth: false,
                deferred_msaa: false,
                smaa: false,
                smaa_temporal: false,
            },
        ),
        // And the atlas with no cascades, which is an ordinary scene: an indoor
        // one, lit by lamps with no sun. The sun and the punctual lights are
        // independent, so the frame has to hold together with either half
        // missing.
        (
            "editor frame, punctual shadows without cascades",
            FrameConfig {
                skinning: false,
                color_format: COLOR_FORMAT,
                msaa: false,
                ssao: false,
                ssao_half_res: false,
                contact_shadows: false,
                ssr: false,
                subsurface: false,
                transparency: false,
                refraction: false,
                taa: false,
                auto_exposure: true,
                motion_blur: false,
                dof: false,
                volumetric_fog: false,
                bloom_mips: BLOOM_MIPS,
                overlay: true,
                outline: true,
                gizmo: true,
                ui: false,
                presents: true,
                shadow_atlas: 2048,
                async_compute: false,
                occlusion_culling: false,
                wireframe: None,
                material_preview: false,
                screenshot: None,
                ray_tracing: false,
                ray_debug: false,
                ray_reflections: false,
                ray_path_trace: false,
                gi_probes: 0,
                gi_gather: 0,
                upscaling: Upscaling::Native,
                vendor_resolve: false,
                deferred: false,
                sun_shadow_mask: false,
                decals: false,
                decal_materials: false,
                deferred_prepass: false,
                deferred_flagged: false,
                detail_depth: false,
                deferred_msaa: false,
                smaa: false,
                smaa_temporal: false,
            },
        ),
        // What ships: transparency accumulates after the reflections and before
        // the temporal resolve, and it attaches the prepass depth read-only
        // while five other passes sample the same image. Depth ping-ponging
        // between `DepthStencilReadOnlyOptimal` and `ShaderReadOnlyOptimal` is
        // the visible cost of that, and it belongs in the baseline so that
        // narrowing it later is a diff rather than a claim.
        (
            "editor frame, transparency",
            FrameConfig {
                skinning: false,
                color_format: COLOR_FORMAT,
                msaa: false,
                ssao: true,
                ssao_half_res: false,
                contact_shadows: true,
                ssr: true,
                subsurface: false,
                transparency: true,
                refraction: false,
                taa: true,
                auto_exposure: true,
                motion_blur: false,
                dof: true,
                volumetric_fog: false,
                bloom_mips: BLOOM_MIPS,
                overlay: true,
                outline: true,
                gizmo: true,
                ui: false,
                presents: true,
                shadow_atlas: 4096,
                async_compute: false,
                occlusion_culling: false,
                wireframe: None,
                material_preview: false,
                screenshot: None,
                ray_tracing: false,
                ray_debug: false,
                ray_reflections: false,
                ray_path_trace: false,
                gi_probes: 0,
                gi_gather: 0,
                upscaling: Upscaling::Native,
                vendor_resolve: false,
                deferred: false,
                sun_shadow_mask: false,
                decals: false,
                decal_materials: false,
                deferred_prepass: false,
                deferred_flagged: false,
                detail_depth: false,
                deferred_msaa: false,
                smaa: false,
                smaa_temporal: false,
            },
        ),
        // And transparency on its own, which is the shape that proves it keeps
        // the geometry prepass in the frame by itself: nothing else here wants
        // depth, normals or motion, and the prepass still runs — because the
        // accumulation has nothing else to depth-test against.
        (
            "editor frame, transparency alone",
            FrameConfig {
                skinning: false,
                color_format: COLOR_FORMAT,
                msaa: false,
                ssao: false,
                ssao_half_res: false,
                contact_shadows: false,
                ssr: false,
                subsurface: false,
                transparency: true,
                refraction: false,
                taa: false,
                auto_exposure: false,
                motion_blur: false,
                dof: false,
                volumetric_fog: false,
                bloom_mips: 0,
                overlay: true,
                outline: true,
                gizmo: true,
                ui: false,
                presents: true,
                shadow_atlas: 0,
                async_compute: false,
                occlusion_culling: false,
                wireframe: None,
                material_preview: false,
                screenshot: None,
                ray_tracing: false,
                ray_debug: false,
                ray_reflections: false,
                ray_path_trace: false,
                gi_probes: 0,
                gi_gather: 0,
                upscaling: Upscaling::Native,
                vendor_resolve: false,
                deferred: false,
                sun_shadow_mask: false,
                decals: false,
                decal_materials: false,
                deferred_prepass: false,
                deferred_flagged: false,
                detail_depth: false,
                deferred_msaa: false,
                smaa: false,
                smaa_temporal: false,
            },
        ),
        // Both non-opaque queues at once, which is the shape that pins the
        // order between them: the refraction pass reads the frame the
        // transparency composite produced, so a change that moved it ahead of
        // that composite would show up here as glass refracting a frame with no
        // blended geometry in it.
        (
            "editor frame, transparency and refraction",
            FrameConfig {
                skinning: false,
                color_format: COLOR_FORMAT,
                msaa: false,
                ssao: true,
                ssao_half_res: false,
                contact_shadows: true,
                ssr: true,
                subsurface: false,
                transparency: true,
                refraction: true,
                taa: true,
                auto_exposure: true,
                motion_blur: false,
                dof: true,
                volumetric_fog: false,
                bloom_mips: BLOOM_MIPS,
                overlay: true,
                outline: true,
                gizmo: true,
                ui: false,
                presents: true,
                shadow_atlas: 4096,
                async_compute: false,
                occlusion_culling: false,
                wireframe: None,
                material_preview: false,
                screenshot: None,
                ray_tracing: false,
                ray_debug: false,
                ray_reflections: false,
                ray_path_trace: false,
                gi_probes: 0,
                gi_gather: 0,
                upscaling: Upscaling::Native,
                vendor_resolve: false,
                deferred: false,
                sun_shadow_mask: false,
                decals: false,
                decal_materials: false,
                deferred_prepass: false,
                deferred_flagged: false,
                detail_depth: false,
                deferred_msaa: false,
                smaa: false,
                smaa_temporal: false,
            },
        ),
        // And refraction on its own, which proves it keeps the geometry prepass
        // in the frame by itself for the same reason transparency does: the draw
        // has nothing else to depth-test against.
        (
            "editor frame, refraction alone",
            FrameConfig {
                skinning: false,
                color_format: COLOR_FORMAT,
                msaa: false,
                ssao: false,
                ssao_half_res: false,
                contact_shadows: false,
                ssr: false,
                subsurface: false,
                transparency: false,
                refraction: true,
                taa: false,
                auto_exposure: false,
                motion_blur: false,
                dof: false,
                volumetric_fog: false,
                bloom_mips: 0,
                overlay: true,
                outline: true,
                gizmo: true,
                ui: false,
                presents: true,
                shadow_atlas: 0,
                async_compute: false,
                occlusion_culling: false,
                wireframe: None,
                material_preview: false,
                screenshot: None,
                ray_tracing: false,
                ray_debug: false,
                ray_reflections: false,
                ray_path_trace: false,
                gi_probes: 0,
                gi_gather: 0,
                upscaling: Upscaling::Native,
                vendor_resolve: false,
                deferred: false,
                sun_shadow_mask: false,
                decals: false,
                decal_materials: false,
                deferred_prepass: false,
                deferred_flagged: false,
                detail_depth: false,
                deferred_msaa: false,
                smaa: false,
                smaa_temporal: false,
            },
        ),
        // Subsurface scattering is the first thing to change the *forward pass's
        // own declarations* rather than only adding passes after it: a second
        // colour attachment and a second resolve. So this shape pins two things
        // the others cannot — that the extra attachment is declared, and that
        // everything downstream reads the composite's output instead of the
        // forward pass's resolve. Reflections are on deliberately: a mirror beside
        // a scattering face should show the face as the frame will, which means
        // the trace has to be handed the diffused colour.
        (
            "editor frame, subsurface scattering",
            FrameConfig {
                skinning: false,
                color_format: COLOR_FORMAT,
                msaa: false,
                ssao: true,
                ssao_half_res: false,
                contact_shadows: true,
                ssr: true,
                subsurface: true,
                transparency: false,
                refraction: false,
                taa: true,
                auto_exposure: true,
                motion_blur: false,
                dof: false,
                volumetric_fog: false,
                bloom_mips: BLOOM_MIPS,
                overlay: true,
                outline: true,
                gizmo: true,
                ui: false,
                presents: true,
                shadow_atlas: 4096,
                async_compute: false,
                occlusion_culling: false,
                wireframe: None,
                material_preview: false,
                screenshot: None,
                ray_tracing: false,
                ray_debug: false,
                ray_reflections: false,
                ray_path_trace: false,
                gi_probes: 0,
                gi_gather: 0,
                upscaling: Upscaling::Native,
                vendor_resolve: false,
                deferred: false,
                sun_shadow_mask: false,
                decals: false,
                decal_materials: false,
                deferred_prepass: false,
                deferred_flagged: false,
                detail_depth: false,
                deferred_msaa: false,
                smaa: false,
                smaa_temporal: false,
            },
        ),
        // And on its own, which is the shape that proves the diffusion keeps the
        // geometry prepass alive by itself — the blur weights its taps by the
        // depth that pass writes, so with nothing else in the frame wanting depth
        // the prepass still has to run.
        (
            "editor frame, subsurface scattering alone",
            FrameConfig {
                skinning: false,
                color_format: COLOR_FORMAT,
                msaa: false,
                ssao: false,
                ssao_half_res: false,
                contact_shadows: false,
                ssr: false,
                subsurface: true,
                transparency: false,
                refraction: false,
                taa: false,
                auto_exposure: false,
                motion_blur: false,
                dof: false,
                volumetric_fog: false,
                bloom_mips: 0,
                overlay: true,
                outline: true,
                gizmo: true,
                ui: false,
                presents: true,
                shadow_atlas: 0,
                async_compute: false,
                occlusion_culling: false,
                wireframe: None,
                material_preview: false,
                screenshot: None,
                ray_tracing: false,
                ray_debug: false,
                ray_reflections: false,
                ray_path_trace: false,
                gi_probes: 0,
                gi_gather: 0,
                upscaling: Upscaling::Native,
                vendor_resolve: false,
                deferred: false,
                sun_shadow_mask: false,
                decals: false,
                decal_materials: false,
                deferred_prepass: false,
                deferred_flagged: false,
                detail_depth: false,
                deferred_msaa: false,
                smaa: false,
                smaa_temporal: false,
            },
        ),
        (
            "headless frame, no overlay",
            FrameConfig {
                skinning: false,
                color_format: COLOR_FORMAT,
                msaa: false,
                ssao: true,
                ssao_half_res: false,
                contact_shadows: false,
                ssr: false,
                subsurface: false,
                transparency: false,
                refraction: false,
                taa: false,
                auto_exposure: true,
                motion_blur: false,
                dof: false,
                volumetric_fog: false,
                bloom_mips: BLOOM_MIPS,
                overlay: false,
                outline: false,
                gizmo: false,
                ui: false,
                presents: true,
                shadow_atlas: 2048,
                async_compute: false,
                occlusion_culling: false,
                wireframe: None,
                material_preview: false,
                screenshot: None,
                ray_tracing: false,
                ray_debug: false,
                ray_reflections: false,
                ray_path_trace: false,
                gi_probes: 0,
                gi_gather: 0,
                upscaling: Upscaling::Native,
                vendor_resolve: false,
                deferred: false,
                sun_shadow_mask: false,
                decals: false,
                decal_materials: false,
                deferred_prepass: false,
                deferred_flagged: false,
                detail_depth: false,
                deferred_msaa: false,
                smaa: false,
                smaa_temporal: false,
            },
        ),
        // The split, on the frame the editor actually runs. Every configuration
        // above is here with one queue, so the pair is what says what the split
        // changed: the pass order, the barriers and the layouts are the same
        // text, and what is added is the three segment headers and the list of
        // resources that had to stop being exclusive to one queue family.
        // The compute-culled frame with cascades and the atlas on, because
        // those are the views the dispatch exists to cull for. Every frame is
        // compute-culled now, so what this pins in particular is the pair of
        // buffer barriers with every shadow view behind them: the
        // write-after-write between the two dispatches, and the storage write
        // that every opaque geometry pass then waits for at the draw-indirect
        // stage.
        (
            "editor frame, GPU culling",
            FrameConfig {
                skinning: false,
                color_format: COLOR_FORMAT,
                msaa: false,
                ssao: true,
                ssao_half_res: true,
                contact_shadows: false,
                ssr: false,
                subsurface: false,
                transparency: true,
                refraction: false,
                taa: true,
                auto_exposure: true,
                motion_blur: false,
                dof: false,
                volumetric_fog: false,
                bloom_mips: BLOOM_MIPS,
                overlay: true,
                outline: true,
                gizmo: true,
                ui: false,
                presents: true,
                shadow_atlas: 4096,
                async_compute: false,
                occlusion_culling: false,
                wireframe: None,
                material_preview: false,
                screenshot: None,
                ray_tracing: false,
                ray_debug: false,
                ray_reflections: false,
                ray_path_trace: false,
                gi_probes: 0,
                gi_gather: 0,
                upscaling: Upscaling::Native,
                vendor_resolve: false,
                deferred: false,
                sun_shadow_mask: false,
                decals: false,
                decal_materials: false,
                deferred_prepass: false,
                deferred_flagged: false,
                detail_depth: false,
                deferred_msaa: false,
                smaa: false,
                smaa_temporal: false,
            },
        ),
        // The same frame with the depth test on, because what it adds is a
        // second reader of the prepass depth and a *texture the cull samples* —
        // and the pyramid the cull samples is last frame's, so the plan has to
        // show the build after the cull rather than before it. A plan that put
        // them the other way round would be reading a pyramid of this frame's
        // depth to decide what this frame draws, which is the cycle the two
        // resources exist to avoid.
        (
            "editor frame, GPU culling with occlusion",
            FrameConfig {
                skinning: false,
                color_format: COLOR_FORMAT,
                msaa: false,
                ssao: true,
                ssao_half_res: true,
                contact_shadows: false,
                ssr: false,
                subsurface: false,
                transparency: true,
                refraction: false,
                taa: true,
                auto_exposure: true,
                motion_blur: false,
                dof: false,
                volumetric_fog: false,
                bloom_mips: BLOOM_MIPS,
                overlay: true,
                outline: true,
                gizmo: true,
                ui: false,
                presents: true,
                shadow_atlas: 4096,
                async_compute: false,
                occlusion_culling: true,
                wireframe: None,
                material_preview: false,
                screenshot: None,
                ray_tracing: false,
                ray_debug: false,
                ray_reflections: false,
                ray_path_trace: false,
                gi_probes: 0,
                gi_gather: 0,
                upscaling: Upscaling::Native,
                vendor_resolve: false,
                deferred: false,
                sun_shadow_mask: false,
                decals: false,
                decal_materials: false,
                deferred_prepass: false,
                deferred_flagged: false,
                detail_depth: false,
                deferred_msaa: false,
                smaa: false,
                smaa_temporal: false,
            },
        ),
        (
            "editor frame, async compute",
            FrameConfig {
                skinning: false,
                color_format: COLOR_FORMAT,
                msaa: false,
                ssao: true,
                ssao_half_res: true,
                contact_shadows: true,
                ssr: false,
                subsurface: false,
                transparency: true,
                refraction: true,
                taa: true,
                auto_exposure: true,
                motion_blur: false,
                dof: false,
                volumetric_fog: false,
                bloom_mips: BLOOM_MIPS,
                overlay: true,
                outline: true,
                gizmo: true,
                ui: false,
                presents: true,
                shadow_atlas: 4096,
                async_compute: true,
                occlusion_culling: false,
                wireframe: None,
                material_preview: false,
                screenshot: None,
                ray_tracing: false,
                ray_debug: false,
                ray_reflections: false,
                ray_path_trace: false,
                gi_probes: 0,
                gi_gather: 0,
                upscaling: Upscaling::Native,
                vendor_resolve: false,
                deferred: false,
                sun_shadow_mask: false,
                decals: false,
                decal_materials: false,
                deferred_prepass: false,
                deferred_flagged: false,
                detail_depth: false,
                deferred_msaa: false,
                smaa: false,
                smaa_temporal: false,
            },
        ),
        // And the frame the split is *for*: every optical stage on, which is
        // where two thirds of the GPU time is dispatches. The interleaved ones —
        // the depth pyramid, the fog grid, the transparency and refraction
        // composites — must stay on the graphics queue here, because each has a
        // draw after it; only the run from the last draw to the tonemap moves.
        (
            "editor frame, async compute with every optical stage",
            FrameConfig {
                skinning: false,
                color_format: COLOR_FORMAT,
                msaa: false,
                ssao: true,
                ssao_half_res: true,
                contact_shadows: true,
                ssr: true,
                subsurface: true,
                transparency: true,
                refraction: true,
                taa: true,
                auto_exposure: true,
                motion_blur: true,
                dof: true,
                volumetric_fog: true,
                bloom_mips: BLOOM_MIPS,
                overlay: false,
                outline: false,
                gizmo: false,
                ui: false,
                presents: true,
                shadow_atlas: 2048,
                async_compute: true,
                occlusion_culling: false,
                wireframe: None,
                material_preview: false,
                screenshot: None,
                ray_tracing: false,
                ray_debug: false,
                ray_reflections: false,
                ray_path_trace: false,
                gi_probes: 0,
                gi_gather: 0,
                upscaling: Upscaling::Native,
                vendor_resolve: false,
                deferred: false,
                sun_shadow_mask: false,
                decals: false,
                decal_materials: false,
                deferred_prepass: false,
                deferred_flagged: false,
                detail_depth: false,
                deferred_msaa: false,
                smaa: false,
                smaa_temporal: false,
            },
        ),
        // A frame that traces: the two builds at its head and the traced scene
        // drawn over the tonemap. On the split frame, because the scene's
        // structure is the one resource here that a build on the graphics queue
        // writes while a reader may sit on the other.
        (
            "editor frame, the traced scene drawn in place of the frame",
            FrameConfig {
                ray_tracing: true,
                ray_debug: true,
                async_compute: true,
                ..reference_config(false, true)
            },
        ),
        // The irradiance volumes' four passes behind the scene's build, and
        // every pass that lights a surface reading their atlases and their
        // probes. On a device with a second queue, which the frame declines:
        // the cache is shaded from the scene's own textures.
        (
            "editor frame, lit by the irradiance volumes",
            FrameConfig {
                ray_tracing: true,
                gi_probes: 16,
                gi_gather: 0,
                async_compute: true,
                transparency: true,
                refraction: true,
                ..reference_config(false, true)
            },
        ),
        // The final gather's five dispatches between the prepass and the
        // forward pass, its rays reading TAA's history and claiming the
        // cache's cells after the cache is shaded.
        (
            "editor frame, lit by the volumes and the final gather",
            FrameConfig {
                ray_tracing: true,
                gi_probes: 16,
                gi_gather: 1,
                async_compute: true,
                transparency: true,
                refraction: true,
                ..reference_config(false, true)
            },
        ),
        // Rendered at half the output each way and resolved up to it. The
        // passes are the frame's own; what moves is which images share memory
        // — none across the two extents — and the wireframe, which samples the
        // prepass depth under its pixels rather than attaching it.
        (
            "editor frame, upscaled, with the lens, the shutter and the wireframe",
            FrameConfig {
                dof: true,
                motion_blur: true,
                overlay: true,
                wireframe: Some(Wireframe::OverShaded),
                upscaling: Upscaling::Performance,
                vendor_resolve: false,
                ..reference_config(false, true)
            },
        ),
        // The same frame resolved by a vendor's upscaler: the node reads what
        // the engine's resolve reads and writes a transient, with no history
        // of the engine's, and the frame is not split across queues although
        // the device offers a second.
        (
            "editor frame, upscaled by a vendor's upscaler",
            FrameConfig {
                dof: true,
                motion_blur: true,
                overlay: true,
                wireframe: Some(Wireframe::OverShaded),
                upscaling: Upscaling::Performance,
                vendor_resolve: true,
                async_compute: true,
                ..reference_config(false, true)
            },
        ),
        // And with the blended queues in it: the reactive mask is drawn from
        // what both composites blended by, between them and the resolve.
        (
            "editor frame with glass, upscaled by a vendor's upscaler",
            FrameConfig {
                transparency: true,
                refraction: true,
                overlay: true,
                upscaling: Upscaling::Quality,
                vendor_resolve: true,
                ..reference_config(false, true)
            },
        ),
        // Something animating, with every kind of reader of the arena in the
        // frame: the shadows, the prepass and its last pose, both blended
        // queues, the wireframe fetching vertices, the refit of the traced
        // meshes and a reflection shading what it hit.
        (
            "editor frame, skinned, with glass, the wireframe and traced reflections",
            FrameConfig {
                skinning: true,
                shadow_atlas: 4096,
                transparency: true,
                refraction: true,
                overlay: true,
                wireframe: Some(Wireframe::OverShaded),
                ssr: true,
                ray_tracing: true,
                ray_reflections: true,
                ..reference_config(false, true)
            },
        ),
        // The deferred path: the basepass in the prepass's place, and the
        // resolve between it and everything that reads the prepass.
        (
            "editor frame, deferred",
            FrameConfig {
                deferred: true,
                ..reference_config(false, true)
            },
        ),
        // And with every kind of reader of the prepass's four images after the
        // resolve: the depth attached by the forward pass and both blended
        // queues, the normals sampled by the AO, the contact shadows and the
        // reflections, the material by the reflections, the motion by the
        // resolve and the shutter, and the arena's last pose by the basepass.
        // The sun is lit through its shadow mask, decals are stamped into the
        // G-buffer between the basepass and the resolve, the large surfaces
        // are drawn into depth before the basepass, and the resolve writes the
        // detail depth the contact shadows and the occlusion read.
        (
            "editor frame, deferred, skinned, with glass, reflections and every screen-space reader",
            FrameConfig {
                deferred: true,
                sun_shadow_mask: true,
                decals: true,
                decal_materials: false,
                deferred_prepass: true,
                detail_depth: true,
                skinning: true,
                shadow_atlas: 4096,
                contact_shadows: true,
                subsurface: true,
                transparency: true,
                refraction: true,
                ssr: true,
                motion_blur: true,
                dof: true,
                occlusion_culling: true,
                ..reference_config(false, true)
            },
        ),
        // The G-buffer at two samples: the depth prepass, the basepass and
        // both decal nodes into the two-sample targets, and the multisampled
        // resolve writing the single-sample G-buffer and the prepass's depth
        // that everything from the resolve on reads as before.
        (
            "editor frame, deferred at two samples, with decals and their materials",
            FrameConfig {
                deferred: true,
                deferred_msaa: true,
                smaa: false,
                smaa_temporal: false,
                sun_shadow_mask: true,
                decals: true,
                decal_materials: true,
                deferred_prepass: true,
                detail_depth: true,
                shadow_atlas: 4096,
                contact_shadows: true,
                ..reference_config(false, true)
            },
        ),
    ]
}

/// The deferred frame draws its geometry once, into the G-buffer and the
/// prepass's depth, after the cull; and the resolve that writes the prepass's
/// material from it runs before every pass that reads that. The passes after
/// it read the G-buffer's normal and motion in the prepass's place, so those
/// have to follow the basepass, and nothing but the basepass may write the
/// prepass's depth, nor anything but the resolve its material — a second
/// writer would be a pass that could put a depth under the blended queues'
/// test that the G-buffer does not have. The G-buffer itself has exactly these
/// writers after the basepass: the resolve, which copies the depth into the
/// depth-stencil target; the stencil and the lighting's light volumes, into
/// that target's stencil; and the lighting, onto the emissive.
#[test]
fn the_basepass_replaces_the_prepass_and_the_resolve_runs_before_its_readers() {
    use orrin_core::gfx::graph::Access;
    let frame = declare(FrameConfig {
        deferred: true,
        skinning: true,
        shadow_atlas: 4096,
        contact_shadows: true,
        subsurface: true,
        transparency: true,
        refraction: true,
        ssr: true,
        motion_blur: true,
        dof: true,
        occlusion_culling: true,
        ..reference_config(false, true)
    })
    .unwrap();
    let graph = &frame.graph;
    let order: Vec<&str> = graph
        .order()
        .iter()
        .map(|&pass| graph.pass_name(pass))
        .collect();
    let at = |name: &str| {
        order
            .iter()
            .position(|&pass| pass == name)
            .unwrap_or_else(|| panic!("{name} was not scheduled:\n{order:?}"))
    };
    assert!(!order.contains(&"geometry_prepass"), "{order:?}");
    assert!(at("cull") < at("basepass"), "{order:?}");
    assert!(at("basepass") < at("deferred_resolve"), "{order:?}");

    let prepass = frame.ids.prepass.expect("a deferred frame has a prepass");
    let gbuffer = frame.ids.gbuffer.expect("a deferred frame has a G-buffer");
    assert_eq!(prepass.normal, gbuffer.normal);
    assert_eq!(prepass.velocity, gbuffer.velocity);
    for name in ["prepass_normal", "prepass_velocity"] {
        assert!(image_desc(graph, name).is_none(), "{name} is declared");
    }

    let owned = [
        (prepass.depth, "basepass"),
        (prepass.material, "deferred_resolve"),
    ];
    let gbuffer_images = [
        gbuffer.depth,
        gbuffer.velocity,
        gbuffer.normal,
        gbuffer.albedo,
        gbuffer.surface,
        gbuffer.emissive,
        gbuffer.dual_normal,
    ];
    let mut readers = Vec::new();
    for (slot, &pass) in graph.order().iter().enumerate() {
        let name = graph.pass_name(pass);
        for &(resource, access) in graph.accesses(pass) {
            if let Some(&(_, writer)) = owned.iter().find(|(owned, _)| *owned == resource) {
                if name == writer {
                    assert!(access.is_write(), "{name} {access:?}");
                } else {
                    assert!(
                        !access.is_write(),
                        "{name} writes {}",
                        graph.resource_name(resource)
                    );
                    assert!(slot > at(writer), "{name} reads before {writer}");
                    readers.push(name);
                }
            }
            if gbuffer_images.contains(&resource) && name != "basepass" {
                let later_writer = match name {
                    "deferred_resolve" | "deferred_stencil" | "deferred_shadow_mask" => {
                        resource == gbuffer.depth
                    }
                    "deferred_lighting" => {
                        resource == gbuffer.emissive || resource == gbuffer.depth
                    }
                    _ => false,
                };
                assert!(
                    !access.is_write() || later_writer,
                    "{name} writes {}",
                    graph.resource_name(resource)
                );
                assert!(slot > at("basepass"), "{name} reads before the basepass");
            }
        }
    }
    for expected in [
        "deferred_lighting",
        "oit_accumulate",
        "refraction_draw",
        "ssao_resolve",
        "ssr_trace",
        "taa_resolve",
        "occlusion_hiz",
    ] {
        assert!(
            readers.contains(&expected),
            "{expected} does not read the prepass's images"
        );
    }

    let basepass = graph
        .order()
        .iter()
        .copied()
        .find(|&pass| graph.pass_name(pass) == "basepass")
        .unwrap();
    assert!(
        graph
            .accesses(basepass)
            .iter()
            .any(
                |&(resource, access)| graph.resource_name(resource) == "skin_previous"
                    && access == Access::StorageRead
            ),
        "the basepass does not read last frame's pose"
    );
    assert_eq!(
        image_desc(graph, "gbuffer_depth").unwrap().format,
        Format::D32FloatS8
    );

    let forward = declare(reference_config(false, true)).unwrap();
    assert!(forward.ids.gbuffer.is_none());
    assert!(
        forward
            .graph
            .order()
            .iter()
            .all(|&pass| !["basepass", "deferred_resolve"].contains(&forward.graph.pass_name(pass)))
    );
}

/// A deferred frame with decals blends them into the G-buffer's albedo and
/// normal in a node of its own, after the basepass that wrote both and the
/// depth it samples, and before the resolve and every pass that reads what
/// they leave. It attaches the two targets and samples the depth and the
/// second normal it fades by, and nothing else: a deferred frame with no
/// decal declares no such node, and neither does a forward frame, whose
/// geometry passes stamp the decals themselves.
#[test]
fn the_deferred_decals_blend_between_the_basepass_and_the_resolve() {
    use orrin_core::gfx::graph::Access;
    let frame = declare(FrameConfig {
        deferred: true,
        decals: true,
        decal_materials: false,
        deferred_prepass: false,
        ssao: true,
        ..reference_config(false, true)
    })
    .unwrap();
    let graph = &frame.graph;
    let order: Vec<&str> = graph
        .order()
        .iter()
        .map(|&pass| graph.pass_name(pass))
        .collect();
    let at = |name: &str| {
        order
            .iter()
            .position(|&pass| pass == name)
            .unwrap_or_else(|| panic!("{name} was not scheduled:\n{order:?}"))
    };
    assert!(at("basepass") < at("deferred_decals"), "{order:?}");
    assert!(at("deferred_decals") < at("deferred_resolve"), "{order:?}");
    assert!(at("deferred_decals") < at("ssao_resolve"), "{order:?}");

    let prepass = frame.ids.prepass.expect("a deferred frame has a prepass");
    let gbuffer = frame.ids.gbuffer.expect("a deferred frame has a G-buffer");
    let decals = graph.order()[at("deferred_decals")];
    let mut accesses = graph.accesses(decals).to_vec();
    accesses.sort_by_key(|&(resource, _)| graph.resource_name(resource));
    assert_eq!(
        accesses,
        vec![
            (gbuffer.albedo, Access::ColorAttachment),
            (gbuffer.dual_normal, Access::Sampled),
            (gbuffer.normal, Access::ColorAttachment),
            (prepass.depth, Access::Sampled),
        ]
    );

    for config in [
        FrameConfig {
            deferred: true,
            ..reference_config(false, true)
        },
        FrameConfig {
            decals: true,
            decal_materials: false,
            deferred_prepass: false,
            ..reference_config(false, true)
        },
    ] {
        let frame = declare(config).unwrap();
        assert!(
            frame
                .graph
                .order()
                .iter()
                .all(|&pass| frame.graph.pass_name(pass) != "deferred_decals")
        );
    }
}

/// A decal that names a material is cut into the G-buffer's integer target
/// and its second normal in a node of its own, after the
/// basepass that wrote them and before the resolve, the stencil and the
/// lighting, which read the shading model and the BRDF id from what it
/// leaves, and before the blends, which fade by the second normal it writes.
/// Not into the emissive target, whose subsurface radius the lighting writes
/// by the id. A frame whose decals name none declares no such node.
#[test]
fn a_decals_material_is_cut_in_before_the_stencil_and_the_resolve() {
    use orrin_core::gfx::graph::Access;
    let frame = declare(FrameConfig {
        deferred: true,
        decals: true,
        decal_materials: true,
        deferred_prepass: false,
        ..reference_config(false, true)
    })
    .unwrap();
    let graph = &frame.graph;
    let order: Vec<&str> = graph
        .order()
        .iter()
        .map(|&pass| graph.pass_name(pass))
        .collect();
    let at = |name: &str| {
        order
            .iter()
            .position(|&pass| pass == name)
            .unwrap_or_else(|| panic!("{name} was not scheduled:\n{order:?}"))
    };
    assert!(at("basepass") < at("deferred_decal_ids"), "{order:?}");
    for after in [
        "deferred_decals",
        "deferred_resolve",
        "deferred_stencil",
        "deferred_lighting",
    ] {
        assert!(at("deferred_decal_ids") < at(after), "{order:?}");
    }

    let prepass = frame.ids.prepass.expect("a deferred frame has a prepass");
    let gbuffer = frame.ids.gbuffer.expect("a deferred frame has a G-buffer");
    let ids = graph.order()[at("deferred_decal_ids")];
    let mut accesses = graph.accesses(ids).to_vec();
    accesses.sort_by_key(|&(resource, _)| graph.resource_name(resource));
    assert_eq!(
        accesses,
        vec![
            (gbuffer.dual_normal, Access::ColorAttachment),
            (gbuffer.surface, Access::ColorAttachment),
            (prepass.depth, Access::Sampled),
        ]
    );

    let frame = declare(FrameConfig {
        deferred: true,
        decals: true,
        decal_materials: false,
        deferred_prepass: false,
        ..reference_config(false, true)
    })
    .unwrap();
    assert!(
        frame
            .graph
            .order()
            .iter()
            .all(|&pass| frame.graph.pass_name(pass) != "deferred_decal_ids")
    );
}

/// The basepass writes the second normal only for the decals, which fade by
/// it; flagged content writes it for its own second direction, and is its
/// first writer in a frame without decals. A frame with neither has no pass
/// that touches it, so it is not allocated. At one sample and at two.
#[test]
fn the_second_normal_is_written_for_decals_and_flagged_content_alone() {
    use orrin_core::gfx::graph::Access;
    for msaa in [false, true] {
        for (decals, flagged, expected) in [
            (
                true,
                true,
                &[
                    ("basepass", Access::ColorAttachment),
                    ("basepass_flagged", Access::ColorAttachment),
                    ("deferred_decals", Access::Sampled),
                    ("deferred_lighting", Access::Sampled),
                ][..],
            ),
            (
                true,
                false,
                &[
                    ("basepass", Access::ColorAttachment),
                    ("deferred_decals", Access::Sampled),
                    ("deferred_lighting", Access::Sampled),
                ][..],
            ),
            (
                false,
                true,
                &[
                    ("basepass_flagged", Access::ColorAttachment),
                    ("deferred_lighting", Access::Sampled),
                ][..],
            ),
            (false, false, &[][..]),
        ] {
            let frame = declare(FrameConfig {
                deferred: true,
                decals,
                deferred_flagged: flagged,
                deferred_msaa: msaa,
                ..reference_config(false, true)
            })
            .unwrap();
            let graph = &frame.graph;
            let second = frame.ids.gbuffer.expect("a deferred frame").dual_normal;
            let touched: Vec<(&str, Access)> = graph
                .order()
                .iter()
                .flat_map(|&pass| {
                    graph
                        .accesses(pass)
                        .iter()
                        .filter(move |&&(resource, _)| resource == second)
                        .map(move |&(_, access)| (graph.pass_name(pass), access))
                })
                .collect();
            assert_eq!(
                touched, expected,
                "decals {decals}, flagged {flagged}, msaa {msaa}"
            );
        }
    }
}

/// Flagged content (the draft's basepass step 5/5) draws in a node of its own
/// after the basepass and before every reader of the G-buffer, and is the only
/// geometry that writes the emissive target; the basepass no longer attaches
/// it. Its motion prepass (steps 2/3 and 3/3) writes the depth and the
/// velocity between the depth prepass and the basepass. A frame with nothing
/// flagged declares neither node, and the lighting is then the emissive's
/// first writer, at one sample and at two.
#[test]
fn flagged_content_draws_after_the_basepass_and_alone_writes_the_emissive() {
    use orrin_core::gfx::graph::Access;
    for msaa in [false, true] {
        let config = FrameConfig {
            deferred: true,
            decals: true,
            decal_materials: true,
            deferred_prepass: true,
            deferred_msaa: msaa,
            ..reference_config(false, true)
        };
        let frame = declare(FrameConfig {
            deferred_flagged: true,
            ..config
        })
        .unwrap();
        let graph = &frame.graph;
        let order: Vec<&str> = graph
            .order()
            .iter()
            .map(|&pass| graph.pass_name(pass))
            .collect();
        let at = |name: &str| {
            order
                .iter()
                .position(|&pass| pass == name)
                .unwrap_or_else(|| panic!("{name} was not scheduled:\n{order:?}"))
        };
        assert!(
            at("deferred_prepass") < at("deferred_prepass_motion"),
            "{order:?}"
        );
        assert!(at("deferred_prepass_motion") < at("basepass"), "{order:?}");
        assert!(at("basepass") < at("basepass_flagged"), "{order:?}");
        for after in [
            "deferred_decal_ids",
            "deferred_decals",
            "deferred_stencil",
            "deferred_lighting",
        ] {
            assert!(at("basepass_flagged") < at(after), "{order:?}");
        }

        let gbuffer = frame.ids.gbuffer.expect("a deferred frame has a G-buffer");
        let emissive = gbuffer.emissive;
        let writers: Vec<&str> = graph
            .order()
            .iter()
            .filter(|&&pass| {
                graph
                    .accesses(pass)
                    .contains(&(emissive, Access::ColorAttachment))
            })
            .map(|&pass| graph.pass_name(pass))
            .collect();
        assert_eq!(writers, ["basepass_flagged", "deferred_lighting"], "{msaa}");

        let prepass = frame.ids.prepass.expect("a deferred frame has a prepass");
        let drawn = gbuffer.drawn(prepass.depth);
        let motion = graph.order()[at("deferred_prepass_motion")];
        for written in [
            (drawn.velocity, Access::ColorAttachment),
            (drawn.depth, Access::DepthAttachment),
        ] {
            assert!(graph.accesses(motion).contains(&written), "{msaa}");
        }
        assert_eq!(
            graph
                .accesses(motion)
                .iter()
                .filter(|(_, access)| matches!(
                    access,
                    Access::ColorAttachment | Access::DepthAttachment
                ))
                .count(),
            2,
            "the motion prepass writes the depth and the velocity alone"
        );

        let frame = declare(FrameConfig {
            deferred_flagged: false,
            ..config
        })
        .unwrap();
        let graph = &frame.graph;
        let gbuffer = frame.ids.gbuffer.expect("a deferred frame has a G-buffer");
        let emissive = gbuffer.emissive;
        let writers: Vec<&str> = graph
            .order()
            .iter()
            .filter(|&&pass| {
                graph
                    .accesses(pass)
                    .contains(&(emissive, Access::ColorAttachment))
            })
            .map(|&pass| graph.pass_name(pass))
            .collect();
        assert_eq!(writers, ["deferred_lighting"], "{msaa}");
        assert!(graph.order().iter().all(|&pass| {
            !["basepass_flagged", "deferred_prepass_motion"].contains(&graph.pass_name(pass))
        }));
    }
}

/// A deferred frame that imprints the depth bias has its resolve write the
/// detail depth beside its copy of the depth, and the contact shadows and both
/// occlusion passes sample that after it in the basepass's depth's place,
/// while the sun's mask and the lighting keep the flat depth the stencil's
/// depth test agrees with. Nothing else touches it. A frame with the bias off,
/// or with neither reader, declares no such image.
#[test]
fn only_the_contact_shadows_and_the_occlusion_read_the_detail_depth() {
    use orrin_core::gfx::graph::Access;
    let frame = declare(FrameConfig {
        deferred: true,
        detail_depth: true,
        sun_shadow_mask: true,
        shadow_atlas: 4096,
        contact_shadows: true,
        ..reference_config(false, true)
    })
    .unwrap();
    let graph = &frame.graph;
    let detail = frame
        .ids
        .gbuffer
        .and_then(|gbuffer| gbuffer.detail_depth)
        .expect("a frame with both readers declares the detail depth");
    let flat = frame
        .ids
        .prepass
        .expect("a deferred frame has a prepass")
        .depth;
    let at = |name: &str| {
        graph
            .order()
            .iter()
            .position(|&pass| graph.pass_name(pass) == name)
            .unwrap_or_else(|| panic!("{name} was not scheduled"))
    };
    let access = |name: &str, resource| {
        graph
            .accesses(graph.order()[at(name)])
            .iter()
            .find(|&&(id, _)| id == resource)
            .map(|&(_, access)| access)
    };

    let mut touching: Vec<&str> = graph
        .order()
        .iter()
        .filter(|&&pass| graph.accesses(pass).iter().any(|&(id, _)| id == detail))
        .map(|&pass| graph.pass_name(pass))
        .collect();
    touching.sort();
    assert_eq!(
        touching,
        [
            "contact_shadows",
            "deferred_resolve",
            "ssao_blur",
            "ssao_resolve"
        ]
    );
    assert_eq!(
        access("deferred_resolve", detail),
        Some(Access::ColorAttachment)
    );
    for reader in ["contact_shadows", "ssao_resolve", "ssao_blur"] {
        assert_eq!(access(reader, detail), Some(Access::Sampled), "{reader}");
        assert_eq!(access(reader, flat), None, "{reader}");
        assert!(at("deferred_resolve") < at(reader), "{reader}");
    }
    for reader in ["deferred_shadow_mask", "deferred_lighting"] {
        assert_eq!(access(reader, flat), Some(Access::Sampled), "{reader}");
    }

    for config in [
        FrameConfig {
            deferred: true,
            detail_depth: false,
            sun_shadow_mask: true,
            contact_shadows: true,
            ..reference_config(false, true)
        },
        FrameConfig {
            deferred: true,
            detail_depth: true,
            ssao: false,
            contact_shadows: false,
            ..reference_config(false, true)
        },
    ] {
        let frame = declare(config).unwrap();
        assert!(
            frame
                .ids
                .gbuffer
                .is_some_and(|gbuffer| gbuffer.detail_depth.is_none())
        );
    }
}

/// A deferred frame with a depth prepass draws its large surfaces into the
/// basepass's depth in a node of its own, after the cull whose commands it
/// draws and the skinning whose positions it reads, and before the basepass,
/// which draws over that depth rather than clearing it (`frame.ids`). It reads
/// the positions alone, the rows and the commands, and writes nothing but the
/// depth. Neither a deferred frame without one nor a forward frame declares
/// it.
#[test]
fn the_deferred_prepass_writes_the_depth_the_basepass_draws_over() {
    use orrin_core::gfx::graph::Access;
    let frame = declare(FrameConfig {
        deferred: true,
        deferred_prepass: true,
        skinning: true,
        ..reference_config(false, true)
    })
    .unwrap();
    assert!(frame.ids.deferred_prepass);
    let graph = &frame.graph;
    let order: Vec<&str> = graph
        .order()
        .iter()
        .map(|&pass| graph.pass_name(pass))
        .collect();
    let at = |name: &str| {
        order
            .iter()
            .position(|&pass| pass == name)
            .unwrap_or_else(|| panic!("{name} was not scheduled:\n{order:?}"))
    };
    for before in ["skin", "cull"] {
        assert!(at(before) < at("deferred_prepass"), "{before}: {order:?}");
    }
    assert!(at("deferred_prepass") < at("basepass"), "{order:?}");

    let mut accesses: Vec<(&str, Access)> = graph
        .accesses(graph.order()[at("deferred_prepass")])
        .iter()
        .map(|&(resource, access)| (graph.resource_name(resource), access))
        .collect();
    accesses.sort_by_key(|&(name, _)| name);
    assert_eq!(
        accesses,
        vec![
            ("draw_commands", Access::IndirectRead),
            ("geometry_positions", Access::VertexRead),
            ("instance_index", Access::StorageRead),
            ("object_transforms", Access::StorageRead),
            ("prepass_depth", Access::DepthAttachment),
        ]
    );

    for config in [
        FrameConfig {
            deferred: true,
            ..reference_config(false, true)
        },
        FrameConfig {
            deferred_prepass: true,
            ..reference_config(false, true)
        },
    ] {
        let frame = declare(config).unwrap();
        assert!(!frame.ids.deferred_prepass);
        assert!(
            frame
                .graph
                .order()
                .iter()
                .all(|&pass| frame.graph.pass_name(pass) != "deferred_prepass")
        );
    }
}

/// A deferred frame at two samples draws its geometry into two-sample
/// targets, and only the depth prepass, the basepass, both decal nodes and,
/// into the emissive, the lighting write them. The multisampled resolve runs
/// after both decal nodes, in the resolve's place, and is the first writer of
/// every single-sample image the screen-space passes read of the G-buffer and
/// the prepass, so every other pass that touches those runs after it. The
/// surface target is a UNORM one at two samples and stays integers at one; the
/// edges are one sample. A frame at one sample declares none of it.
#[test]
fn the_multisampled_resolve_runs_after_the_decals_and_before_every_single_sample_reader() {
    use orrin_core::gfx::format::SampleCount;
    let config = FrameConfig {
        deferred: true,
        deferred_msaa: true,
        smaa: false,
        smaa_temporal: false,
        decals: true,
        decal_materials: true,
        deferred_prepass: true,
        sun_shadow_mask: true,
        shadow_atlas: 4096,
        contact_shadows: true,
        detail_depth: true,
        transparency: true,
        refraction: true,
        ssr: true,
        occlusion_culling: true,
        ..reference_config(false, true)
    };
    let frame = declare(config).unwrap();
    let graph = &frame.graph;
    let order: Vec<&str> = graph
        .order()
        .iter()
        .map(|&pass| graph.pass_name(pass))
        .collect();
    let at = |name: &str| {
        order
            .iter()
            .position(|&pass| pass == name)
            .unwrap_or_else(|| panic!("{name} was not scheduled:\n{order:?}"))
    };
    for (before, after) in [
        ("deferred_prepass", "basepass"),
        ("basepass", "deferred_decals"),
        ("deferred_decals", "deferred_msaa_resolve"),
        ("deferred_decal_ids", "deferred_msaa_resolve"),
    ] {
        assert!(at(before) < at(after), "{before} {after}: {order:?}");
    }
    assert!(!order.contains(&"deferred_resolve"), "{order:?}");

    let gbuffer = frame.ids.gbuffer.expect("a deferred frame has a G-buffer");
    let prepass = frame.ids.prepass.expect("a deferred frame has a prepass");
    let msaa = gbuffer.msaa.expect("a two-sample frame has its samples");
    let samples = [
        msaa.depth,
        msaa.velocity,
        msaa.normal,
        gbuffer.albedo,
        gbuffer.surface,
        gbuffer.emissive,
        gbuffer.dual_normal,
    ];
    let single = [
        gbuffer.velocity,
        gbuffer.normal,
        msaa.edges,
        prepass.depth,
        prepass.material,
        gbuffer
            .detail_depth
            .expect("the frame imprints its detail depth"),
    ];
    let drawers = [
        "deferred_prepass",
        "basepass",
        "deferred_decals",
        "deferred_decal_ids",
    ];
    for (slot, &pass) in graph.order().iter().enumerate() {
        let name = graph.pass_name(pass);
        for &(resource, access) in graph.accesses(pass) {
            let resource_name = graph.resource_name(resource);
            if samples.contains(&resource) && access.is_write() {
                assert!(
                    drawers.contains(&name)
                        || (name == "deferred_lighting" && resource == gbuffer.emissive),
                    "{name} {access:?} {resource_name}"
                );
            }
            if single.contains(&resource) {
                if name == "deferred_msaa_resolve" {
                    assert!(access.is_write(), "{resource_name}");
                } else {
                    assert!(
                        slot > at("deferred_msaa_resolve"),
                        "{name} touches {resource_name} before the resolve writes it"
                    );
                }
            }
        }
    }

    let two = [
        gbuffer.depth,
        msaa.lit,
        frame.ids.deferred_specular.unwrap(),
    ];
    for resource in samples.into_iter().chain(two) {
        let desc = image_desc(graph, graph.resource_name(resource)).unwrap();
        assert_eq!(desc.samples, SampleCount::Sample2, "{desc:?}");
    }
    for resource in single.into_iter().chain(frame.ids.shadow_mask) {
        let desc = image_desc(graph, graph.resource_name(resource)).unwrap();
        assert_eq!(desc.samples, SampleCount::Sample1, "{desc:?}");
    }
    assert_eq!(
        image_desc(graph, "gbuffer_msaa_surface").unwrap().format,
        Format::Rgba16Unorm
    );

    let one = declare(FrameConfig {
        deferred_msaa: false,
        smaa: false,
        smaa_temporal: false,
        ..config
    })
    .unwrap();
    assert!(one.ids.gbuffer.unwrap().msaa.is_none());
    assert_eq!(
        image_desc(&one.graph, "gbuffer_surface").unwrap().format,
        Format::Rgba16Uint
    );
    for name in [
        "gbuffer_msaa_depth",
        "gbuffer_msaa_surface",
        "gbuffer_msaa_depth_stencil",
        "deferred_edges",
        "deferred_lit",
    ] {
        assert!(image_desc(&one.graph, name).is_none(), "{name}");
    }
    for name in [
        "deferred_msaa_resolve",
        "deferred_sample_depth",
        "deferred_lit_resolve",
    ] {
        assert!(
            one.graph
                .order()
                .iter()
                .all(|&pass| one.graph.pass_name(pass) != name),
            "{name}"
        );
    }
}

/// At two samples the lighting runs at two from the stencil to the sky, over
/// a depth-stencil of its own: `deferred_sample_depth` copies the basepass's
/// depth into it after the resolve, the stencil is written into it next and
/// tested by the lighting after, and the composite and the sky test it
/// read-only, the order the stencil has to be complete in before anything
/// tests it. The sun's mask stays at one sample and attaches no stencil, and
/// runs before the lighting that reads it, with a pair of terms for each
/// sample, marking the edges in a single-sample stencil of its own. The
/// stencil, the mask and the lit frame's resolve read the edges, which say
/// where a pixel's second sample is lit. The composite and the sky
/// draw into the two-sample lit frame and nothing else touches it but
/// `deferred_lit_resolve`, which is the first pass to touch the frame's colour,
/// so every reader of that runs after the sky. The subsurface diffusion runs
/// between the lighting and the composite at one sample, its first blur
/// reading the two-sample diffuse light, and the composite reads its result
/// beside that light.
#[test]
fn the_two_sample_lighting_runs_from_the_sample_depth_to_the_lit_frames_resolve() {
    use orrin_core::gfx::format::SampleCount;
    use orrin_core::gfx::graph::{Access, ImageLayout};
    let config = FrameConfig {
        deferred: true,
        deferred_msaa: true,
        smaa: false,
        smaa_temporal: false,
        sun_shadow_mask: true,
        shadow_atlas: 4096,
        contact_shadows: true,
        subsurface: true,
        transparency: true,
        refraction: true,
        ssr: true,
        volumetric_fog: true,
        ..reference_config(false, true)
    };
    let frame = declare(config).unwrap();
    let graph = &frame.graph;
    assert!(graph.culled().is_empty(), "{graph}");
    let order: Vec<&str> = graph
        .order()
        .iter()
        .map(|&pass| graph.pass_name(pass))
        .collect();
    let at = |name: &str| {
        order
            .iter()
            .position(|&pass| pass == name)
            .unwrap_or_else(|| panic!("{name} was not scheduled:\n{order:?}"))
    };
    for (before, after) in [
        ("deferred_msaa_resolve", "deferred_sample_depth"),
        ("deferred_sample_depth", "deferred_stencil"),
        ("deferred_stencil", "deferred_lighting"),
        ("deferred_shadow_mask", "deferred_lighting"),
        ("deferred_lighting", "deferred_composite"),
        ("deferred_composite", "deferred_sky"),
        ("deferred_sky", "deferred_lit_resolve"),
        ("deferred_lighting", "subsurface_blur_x"),
        ("subsurface_blur_x", "subsurface_blur_y"),
        ("subsurface_blur_y", "deferred_composite"),
    ] {
        assert!(at(before) < at(after), "{before} {after}: {order:?}");
    }

    let gbuffer = frame.ids.gbuffer.unwrap();
    let msaa = gbuffer.msaa.unwrap();
    let accesses = |name: &str| graph.accesses(graph.order()[at(name)]).to_vec();
    let sss = frame.ids.subsurface.unwrap();
    assert!(sss.output.is_none());
    assert!(accesses("subsurface_blur_x").contains(&(gbuffer.emissive, Access::Sampled)));
    for (name, samples) in [
        ("gbuffer_msaa_emissive", SampleCount::Sample2),
        ("subsurface_blur_x", SampleCount::Sample1),
        ("subsurface_blur_y", SampleCount::Sample1),
    ] {
        assert_eq!(image_desc(graph, name).unwrap().samples, samples, "{name}");
    }
    for resource in [gbuffer.emissive, sss.blurred_y] {
        assert!(accesses("deferred_composite").contains(&(resource, Access::Sampled)));
    }
    let mask = frame.ids.shadow_mask.unwrap();
    assert!(accesses("deferred_shadow_mask").contains(&(mask, Access::ColorAttachment)));
    assert!(
        !accesses("deferred_shadow_mask")
            .iter()
            .any(|&(id, _)| id == gbuffer.depth)
    );
    assert_eq!(
        image_desc(graph, "deferred_shadow_mask").unwrap().format,
        Format::Rgba8Unorm
    );
    let mask_stencil = frame.ids.shadow_mask_stencil.unwrap();
    assert!(accesses("deferred_shadow_mask").contains(&(mask_stencil, Access::DepthAttachment)));
    for (slot, &pass) in graph.order().iter().enumerate() {
        if slot != at("deferred_shadow_mask") {
            assert!(
                !graph
                    .accesses(pass)
                    .iter()
                    .any(|&(id, _)| id == mask_stencil),
                "{}",
                graph.pass_name(pass)
            );
        }
    }
    for name in [
        "deferred_stencil",
        "deferred_shadow_mask",
        "deferred_lit_resolve",
    ] {
        assert!(
            accesses(name).contains(&(msaa.edges, Access::Sampled)),
            "{name}"
        );
    }

    for (slot, &pass) in graph.order().iter().enumerate() {
        let name = graph.pass_name(pass);
        for &(resource, _) in graph.accesses(pass) {
            if resource == msaa.lit {
                assert!(
                    ["deferred_composite", "deferred_sky", "deferred_lit_resolve"].contains(&name),
                    "{name}"
                );
            }
            if resource == frame.ids.hdr_color && name != "deferred_lit_resolve" {
                assert!(slot > at("deferred_lit_resolve"), "{name}: {order:?}");
            }
        }
    }
    assert!(
        accesses("deferred_lit_resolve").contains(&(frame.ids.hdr_color, Access::ColorAttachment))
    );
    for reader in [
        "ssr_source",
        "oit_accumulate",
        "refraction_scene",
        "taa_resolve",
        "tonemap",
    ] {
        assert!(
            at("deferred_lit_resolve") < at(reader),
            "{reader}: {order:?}"
        );
    }

    let layouts: Vec<(&str, ImageLayout)> = graph
        .order()
        .iter()
        .enumerate()
        .flat_map(|(slot, &pass)| {
            graph
                .barriers_before(slot)
                .iter()
                .filter(|barrier| barrier.resource == gbuffer.depth)
                .map(move |barrier| (graph.pass_name(pass), barrier.new_layout))
        })
        .collect();
    assert_eq!(
        layouts,
        [
            (
                "deferred_sample_depth",
                ImageLayout::DepthStencilAttachmentOptimal
            ),
            (
                "deferred_stencil",
                ImageLayout::DepthReadOnlyStencilAttachmentOptimal
            ),
            (
                "deferred_lighting",
                ImageLayout::DepthReadOnlyStencilAttachmentOptimal
            ),
            (
                "deferred_composite",
                ImageLayout::DepthStencilReadOnlyOptimal
            ),
        ]
    );
}

/// A two-sample frame that tone-maps its samples apart runs no temporal
/// resolve, and `deferred_separate` reads what the picture is made of after
/// everything that makes it: the finished frame after the metering and the
/// bloom, the lit frame's two samples and the edges, the exposure, and what the
/// blended queues blended by. SMAA's three dispatches follow, the edges from
/// both separated images and the geometric edges, the weights from those and
/// the two lookup tables, which no barrier moves out of the sampled layout,
/// and the blend from both images and their weights; the tonemap and the
/// screenshot then read the blend's image and nothing else. With depth of
/// field and motion blur, the separation also reads what each kept of a
/// pixel's own colour. The averaged frame declares none of it.
#[test]
fn a_frame_that_separates_its_samples_tonemaps_only_what_smaa_resolved() {
    use orrin_core::gfx::format::SampleCount;
    use orrin_core::gfx::graph::{Access, ImageLayout};
    let averaged = FrameConfig {
        deferred: true,
        deferred_msaa: true,
        sun_shadow_mask: true,
        shadow_atlas: 4096,
        transparency: true,
        refraction: true,
        ssr: true,
        taa: false,
        screenshot: Some(ShotView::Scene),
        ..reference_config(false, true)
    };
    let frame = declare(FrameConfig {
        smaa: true,
        ..averaged
    })
    .unwrap();
    let graph = &frame.graph;
    assert!(graph.culled().is_empty(), "{graph}");
    let order: Vec<&str> = graph
        .order()
        .iter()
        .map(|&pass| graph.pass_name(pass))
        .collect();
    let at = |name: &str| {
        order
            .iter()
            .position(|&pass| pass == name)
            .unwrap_or_else(|| panic!("{name} was not scheduled:\n{order:?}"))
    };
    for name in ["taa_resolve", "reactive_mask", "upscaler_exposure"] {
        assert!(!order.contains(&name), "{name}: {order:?}");
    }
    for before in [
        "deferred_lit_resolve",
        "oit_composite",
        "refraction_composite",
        "luminance_average",
        "bloom_prefilter",
        "bloom_up_0",
    ] {
        assert!(at(before) < at("deferred_separate"), "{before}: {order:?}");
    }

    let msaa = frame.ids.gbuffer.unwrap().msaa.unwrap();
    let separated = frame.ids.smaa.unwrap().separated;
    let mut expected = vec![
        (frame.ids.scene_color, Access::Sampled),
        (msaa.lit, Access::Sampled),
        (msaa.edges, Access::Sampled),
        (frame.ids.exposure, Access::StorageRead),
        (frame.ids.bloom.unwrap().result(), Access::Sampled),
        (frame.ids.transparency.unwrap().reveal, Access::Sampled),
        (frame.ids.refraction.unwrap().accum, Access::Sampled),
        (separated[0], Access::StorageWrite),
        (separated[1], Access::StorageWrite),
    ];
    let mut separate = graph
        .accesses(graph.order()[at("deferred_separate")])
        .to_vec();
    let key = |&(id, _): &(orrin_core::gfx::graph::ResourceId, Access)| format!("{id:?}");
    expected.sort_by_key(key);
    separate.sort_by_key(key);
    assert_eq!(separate, expected);
    for name in ["deferred_sample_0", "deferred_sample_1"] {
        let desc = image_desc(graph, name).unwrap();
        assert_eq!(desc.format, Format::Rgb10A2Unorm, "{name}");
        assert_eq!(desc.samples, SampleCount::Sample1, "{name}");
    }

    let smaa = frame.ids.smaa.unwrap();
    let sorted = |mut accesses: Vec<(orrin_core::gfx::graph::ResourceId, Access)>| {
        accesses.sort_by_key(key);
        accesses
    };
    for (name, expected) in [
        (
            "smaa_edges",
            vec![
                (separated[0], Access::Sampled),
                (separated[1], Access::Sampled),
                (msaa.edges, Access::Sampled),
                (smaa.edges, Access::StorageWrite),
            ],
        ),
        (
            "smaa_weights",
            vec![
                (smaa.edges, Access::Sampled),
                (smaa.area, Access::Sampled),
                (smaa.search, Access::Sampled),
                (smaa.weights[0], Access::StorageWrite),
                (smaa.weights[1], Access::StorageWrite),
            ],
        ),
        (
            "smaa_blend",
            vec![
                (separated[0], Access::Sampled),
                (separated[1], Access::Sampled),
                (smaa.weights[0], Access::Sampled),
                (smaa.weights[1], Access::Sampled),
                (smaa.edges, Access::Sampled),
                (smaa.color, Access::StorageWrite),
            ],
        ),
    ] {
        assert_eq!(
            sorted(graph.accesses(graph.order()[at(name)]).to_vec()),
            sorted(expected),
            "{name}"
        );
    }
    for (before, after) in [
        ("deferred_separate", "smaa_edges"),
        ("smaa_edges", "smaa_weights"),
        ("smaa_weights", "smaa_blend"),
    ] {
        assert!(at(before) < at(after), "{before} {after}: {order:?}");
    }
    for (name, format) in [
        ("smaa_edges", Format::Rgba8Unorm),
        ("smaa_weights_0", Format::Rgba8Unorm),
        ("smaa_weights_1", Format::Rgba8Unorm),
        ("smaa_color", Format::Rgb10A2Unorm),
        ("smaa_area", Format::Rg8Unorm),
        ("smaa_search", Format::R8Unorm),
    ] {
        assert_eq!(image_desc(graph, name).unwrap().format, format, "{name}");
    }
    // The tables are constants: no barrier in the frame changes their layout.
    for (slot, name) in order.iter().enumerate() {
        assert!(
            graph.barriers_before(slot).iter().all(|barrier| {
                ![smaa.area, smaa.search].contains(&barrier.resource)
                    || barrier.new_layout == ImageLayout::ShaderReadOnlyOptimal
            }),
            "{name}"
        );
    }

    for (name, target) in [
        ("tonemap", frame.ids.swapchain_color),
        ("screenshot", frame.ids.screenshot.unwrap()),
    ] {
        assert_eq!(
            graph.accesses(graph.order()[at(name)]),
            [
                (smaa.color, Access::Sampled),
                (target, Access::ColorAttachment),
            ],
            "{name}"
        );
        assert!(at("smaa_blend") < at(name), "{name}: {order:?}");
        let read: Vec<_> = graph
            .barriers_before(at(name))
            .iter()
            .filter(|barrier| barrier.resource == smaa.color)
            .map(|barrier| barrier.new_layout)
            .collect();
        assert!(
            read.iter()
                .all(|&layout| layout == ImageLayout::ShaderReadOnlyOptimal),
            "{name}: {read:?}"
        );
    }
    for (slot, &pass) in graph.order().iter().enumerate() {
        let name = graph.pass_name(pass);
        if !["deferred_separate", "smaa_edges", "smaa_blend"].contains(&name) {
            assert!(
                !graph
                    .accesses(pass)
                    .iter()
                    .any(|(id, _)| separated.contains(id)),
                "{name}"
            );
        }
        if graph.accesses(pass).iter().any(|&(id, _)| id == msaa.lit) {
            assert!(
                [
                    "deferred_composite",
                    "deferred_sky",
                    "deferred_lit_resolve",
                    "deferred_separate"
                ]
                .contains(&name),
                "{name} at {slot}"
            );
        }
    }

    // With the lens, what it kept of the pixel's own colour: the composite's
    // fields and the depth it mixed by. The shutter is not in the HDR chain
    // at all but after the resolve, over the display colour: packed, dilated,
    // gathered and smoothed, the tonemap decoding the smoothed image and the
    // metering and the bloom reading the frame unblurred.
    let blurred = FrameConfig {
        dof: true,
        motion_blur: true,
        ..averaged
    };
    for temporal in [false, true] {
        let frame = declare(FrameConfig {
            smaa: true,
            smaa_temporal: temporal,
            ..blurred
        })
        .unwrap();
        let graph = &frame.graph;
        assert!(graph.culled().is_empty(), "{graph}");
        let order: Vec<&str> = graph
            .order()
            .iter()
            .map(|&pass| graph.pass_name(pass))
            .collect();
        let at = |name: &str| order.iter().position(|&pass| pass == name);
        let accesses = |name: &str| graph.accesses(graph.order()[at(name).unwrap()]).to_vec();
        let dof = frame.ids.dof.unwrap();
        for resource in [dof.near, dof.far, frame.ids.prepass.unwrap().depth] {
            assert!(
                accesses("deferred_separate").contains(&(resource, Access::Sampled)),
                "{}",
                graph.resource_name(resource)
            );
        }
        assert!(frame.ids.motion_blur.is_none());
        assert!(at("motion_blur_tile_max").is_none(), "{order:?}");
        assert_eq!(frame.ids.scene_color, dof.output);

        let smaa = frame.ids.smaa.unwrap();
        let blur = smaa.motion_blur.unwrap();
        let resolve = if temporal {
            "tssmaa_resolve"
        } else {
            "smaa_blend"
        };
        assert!(
            at(resolve).unwrap() < at("motion_blur_gather").unwrap(),
            "{order:?}"
        );
        assert!(
            at("motion_blur_pack").unwrap() < at("motion_blur_neighbour_max").unwrap(),
            "{order:?}"
        );
        assert!(
            at("motion_blur_neighbour_max").unwrap() < at("motion_blur_gather").unwrap(),
            "{order:?}"
        );
        assert!(
            at("motion_blur_gather").unwrap() < at("motion_blur_smooth").unwrap(),
            "{order:?}"
        );
        assert!(
            at("motion_blur_smooth").unwrap() < at("tonemap").unwrap(),
            "{order:?}"
        );
        assert!(accesses("motion_blur_pack").contains(&(blur.packed, Access::StorageWrite)));
        assert!(accesses("motion_blur_pack").contains(&(blur.tile, Access::StorageWrite)));
        assert!(accesses("motion_blur_gather").contains(&(smaa.resolved(), Access::Sampled)));
        assert!(accesses("motion_blur_gather").contains(&(blur.blurred, Access::StorageWrite)));
        assert!(accesses("motion_blur_smooth").contains(&(blur.blurred, Access::Sampled)));
        assert!(accesses("motion_blur_smooth").contains(&(blur.smoothed, Access::StorageWrite)));
        assert_eq!(smaa.display(), blur.smoothed);
        assert!(accesses("tonemap").contains(&(blur.smoothed, Access::Sampled)));
        // SMAA 4x's history is written once, by the blend, and never by the
        // shutter.
        for (slot, &pass) in graph.order().iter().enumerate() {
            if order[slot] != "smaa_blend" {
                assert!(
                    !graph
                        .accesses(pass)
                        .contains(&(smaa.color, Access::StorageWrite)),
                    "{}",
                    order[slot]
                );
            }
        }
        assert_eq!(
            image_desc(graph, "motion_blur_packed").unwrap().format,
            Format::Rgba16Float
        );
        for metering in ["luminance_histogram", "bloom_prefilter"] {
            if at(metering).is_some() {
                assert!(
                    accesses(metering).contains(&(dof.output, Access::Sampled)),
                    "{metering}"
                );
            }
        }
    }
    // A frame that does not separate keeps the shutter in the HDR chain.
    let unseparated = declare(blurred).unwrap();
    let chain = unseparated.ids.motion_blur.unwrap();
    assert_eq!(unseparated.ids.scene_color, chain.output);
    assert!(unseparated.ids.smaa.is_none());
    assert!(unseparated.graph.order().iter().all(|&pass| {
        !["motion_blur_pack", "motion_blur_smooth"].contains(&unseparated.graph.pass_name(pass))
    }));

    let plain = declare(averaged).unwrap();
    assert!(plain.ids.smaa.is_none());
    assert!(
        plain
            .graph
            .order()
            .iter()
            .all(|&pass| plain.graph.pass_name(pass) != "deferred_separate")
    );
    assert!(image_desc(&plain.graph, "deferred_sample_0").is_none());
}

/// The deferred frame lights its opaque surfaces in three nodes and has no
/// forward pass: the stencil is written after the basepass and before the
/// lighting that tests it; the sun's shadow mask between the two, after the
/// shadows and the contact shadows it projects, tested against the finished
/// stencil; the lighting follows everything it reads — the mask, the shadows,
/// the occlusion, the volumes and the gather; and the composite follows the
/// lighting and comes before the first pass that reads the lit frame. The
/// G-buffer's depth goes from written by the resolve's copy to
/// stencil-written by the stencil, kept so by the mask that tests it and the
/// light volumes that count in it under a read-only depth test, to a read-only
/// attachment, which is the order the stencil has to be complete in before
/// anything tests it; nothing samples it. With no mask, the lighting
/// reads no contact shadows, and nothing else in a frame with no blended queue
/// does, so they are not declared.
#[test]
fn the_deferred_lighting_runs_between_its_inputs_and_the_lit_frames_readers() {
    use orrin_core::gfx::graph::{Access, ImageLayout};
    let config = FrameConfig {
        deferred: true,
        sun_shadow_mask: true,
        shadow_atlas: 4096,
        contact_shadows: true,
        ray_tracing: true,
        gi_probes: 16,
        gi_gather: 2,
        transparency: true,
        refraction: true,
        ssr: true,
        volumetric_fog: true,
        ..reference_config(false, true)
    };
    let frame = declare(config).unwrap();
    let graph = &frame.graph;
    assert!(graph.culled().is_empty(), "{graph}");
    let order: Vec<&str> = graph
        .order()
        .iter()
        .map(|&pass| graph.pass_name(pass))
        .collect();
    let at = |name: &str| {
        order
            .iter()
            .position(|&pass| pass == name)
            .unwrap_or_else(|| panic!("{name} was not scheduled:\n{order:?}"))
    };
    assert!(!order.contains(&"forward"), "{order:?}");
    for before in [
        "basepass",
        "deferred_resolve",
        "shadows",
        "ssao_blur",
        "deferred_shadow_mask",
        "gi_update",
        "gi_gather_upscale",
    ] {
        assert!(at(before) < at("deferred_lighting"), "{before}: {order:?}");
    }
    for before in ["shadows", "contact_shadows", "deferred_stencil"] {
        assert!(
            at(before) < at("deferred_shadow_mask"),
            "{before}: {order:?}"
        );
    }
    assert!(at("basepass") < at("deferred_stencil"), "{order:?}");
    let mask = frame.ids.shadow_mask.unwrap();
    let contact = frame.ids.contact_shadows.unwrap();
    let accesses = |name: &str| graph.accesses(graph.order()[at(name)]).to_vec();
    assert!(accesses("deferred_shadow_mask").contains(&(mask, Access::ColorAttachment)));
    assert!(accesses("deferred_lighting").contains(&(mask, Access::Sampled)));
    assert!(
        !accesses("deferred_lighting")
            .iter()
            .any(|&(id, _)| id == contact)
    );
    assert!(
        at("deferred_lighting") < at("deferred_composite"),
        "{order:?}"
    );
    for after in [
        "ssr_source",
        "oit_accumulate",
        "refraction_scene",
        "taa_resolve",
        "tonemap",
    ] {
        assert!(at("deferred_composite") < at(after), "{after}: {order:?}");
    }

    let gbuffer = frame.ids.gbuffer.unwrap();
    let layouts: Vec<(&str, ImageLayout)> = graph
        .order()
        .iter()
        .enumerate()
        .flat_map(|(slot, &pass)| {
            graph
                .barriers_before(slot)
                .iter()
                .filter(|barrier| barrier.resource == gbuffer.depth)
                .map(move |barrier| (graph.pass_name(pass), barrier.new_layout))
        })
        .collect();
    assert_eq!(
        layouts,
        [
            (
                "deferred_resolve",
                ImageLayout::DepthStencilAttachmentOptimal
            ),
            (
                "deferred_stencil",
                ImageLayout::DepthReadOnlyStencilAttachmentOptimal
            ),
            (
                "deferred_shadow_mask",
                ImageLayout::DepthReadOnlyStencilAttachmentOptimal
            ),
            (
                "deferred_lighting",
                ImageLayout::DepthReadOnlyStencilAttachmentOptimal
            ),
            (
                "deferred_composite",
                ImageLayout::DepthStencilReadOnlyOptimal
            ),
        ]
    );

    let unmasked = declare(FrameConfig {
        sun_shadow_mask: false,
        transparency: false,
        refraction: false,
        ..config
    })
    .unwrap();
    assert!(unmasked.ids.shadow_mask.is_none());
    assert!(unmasked.ids.contact_shadows.is_none());
    assert!(unmasked.graph.culled().is_empty(), "{}", unmasked.graph);

    for forward in [
        reference_config(false, true),
        FrameConfig {
            deferred: false,
            ..config
        },
    ] {
        let forward = declare(forward).unwrap();
        assert!(forward.ids.deferred_specular.is_none());
        assert!(
            forward
                .graph
                .order()
                .iter()
                .all(|&pass| !forward.graph.pass_name(pass).starts_with("deferred"))
        );
    }
}

/// A deferred frame with neither decals nor flagged content leaves the second
/// normal to nothing: the basepass does not write it and the lighting does
/// not read it (`the_second_normal_is_written_for_decals_and_flagged_content_alone`
/// has the frames that do). A deferred frame that diffuses runs the two blurs between the lighting and
/// the composite, over the diffuse light alone — the emissive target the
/// lighting added it onto, never the specular — and the composite reads the
/// second blur's image in its place, with no composite of the diffusion's own
/// and the lit frame still the deferred composite's.
#[test]
fn the_deferred_diffusion_blurs_the_diffuse_light_between_lighting_and_composite() {
    use orrin_core::gfx::graph::Access;
    let config = FrameConfig {
        deferred: true,
        subsurface: true,
        ..reference_config(false, true)
    };
    let frame = declare(config).unwrap();
    let graph = &frame.graph;
    let order: Vec<&str> = graph
        .order()
        .iter()
        .map(|&pass| graph.pass_name(pass))
        .collect();
    let at = |name: &str| {
        order
            .iter()
            .position(|&pass| pass == name)
            .unwrap_or_else(|| panic!("{name} was not scheduled:\n{order:?}"))
    };
    let accesses = |name: &str| graph.accesses(graph.order()[at(name)]).to_vec();
    let gbuffer = frame.ids.gbuffer.unwrap();
    let prepass = frame.ids.prepass.unwrap();
    let specular = frame.ids.deferred_specular.unwrap();
    let sss = frame
        .ids
        .subsurface
        .expect("a deferred frame that diffuses");

    for pass in graph.order() {
        assert!(
            graph
                .accesses(*pass)
                .iter()
                .all(|&(resource, _)| resource != gbuffer.dual_normal),
            "{} touches the second normal",
            graph.pass_name(*pass)
        );
    }

    assert!(!order.contains(&"subsurface_composite"), "{order:?}");
    assert!(sss.output.is_none());
    assert_eq!(sss.diffusible, gbuffer.emissive);
    assert!(
        at("deferred_lighting") < at("subsurface_blur_x"),
        "{order:?}"
    );
    assert!(
        at("subsurface_blur_x") < at("subsurface_blur_y"),
        "{order:?}"
    );
    assert!(
        at("subsurface_blur_y") < at("deferred_composite"),
        "{order:?}"
    );
    assert_eq!(
        accesses("subsurface_blur_x"),
        [
            (gbuffer.emissive, Access::Sampled),
            (prepass.depth, Access::Sampled),
            (sss.blurred_x, Access::StorageWrite),
        ]
    );
    assert_eq!(
        accesses("subsurface_blur_y"),
        [
            (sss.blurred_x, Access::Sampled),
            (prepass.depth, Access::Sampled),
            (sss.blurred_y, Access::StorageWrite),
        ]
    );
    let composite = accesses("deferred_composite");
    assert!(
        composite.contains(&(sss.blurred_y, Access::Sampled)),
        "{composite:?}"
    );
    assert!(
        composite.contains(&(specular, Access::Sampled)),
        "{composite:?}"
    );
    assert!(
        composite
            .iter()
            .all(|&(resource, _)| resource != gbuffer.emissive),
        "{composite:?}"
    );

    let undiffused = declare(FrameConfig {
        subsurface: false,
        ..config
    })
    .unwrap();
    assert!(undiffused.ids.subsurface.is_none());
    let pass = undiffused
        .graph
        .order()
        .iter()
        .copied()
        .find(|&pass| undiffused.graph.pass_name(pass) == "deferred_composite")
        .unwrap();
    assert!(
        undiffused
            .graph
            .accesses(pass)
            .contains(&(undiffused.ids.gbuffer.unwrap().emissive, Access::Sampled))
    );
}

/// A deferred frame fogs its opaque surfaces in the composite, so the froxel
/// volume is built whenever the fog is volumetric, blended queues or none, and
/// the composite samples it after it is integrated. The sky follows the
/// composite into the lit frame and comes before every reader of it — the
/// reflections, the blended queues, the resolve and the exposure's metering,
/// which is what makes the metered frame one with a sky in it. It and the
/// composite both read the fog volume and test the G-buffer's stencil, and the
/// sky writes neither the depth nor the stencil.
#[test]
fn the_deferred_composite_fogs_and_the_sky_draws_after_it() {
    use orrin_core::gfx::graph::Access;
    let config = FrameConfig {
        deferred: true,
        shadow_atlas: 4096,
        transparency: true,
        refraction: true,
        ssr: true,
        volumetric_fog: true,
        ..reference_config(false, true)
    };
    let frame = declare(config).unwrap();
    let graph = &frame.graph;
    let order: Vec<&str> = graph
        .order()
        .iter()
        .map(|&pass| graph.pass_name(pass))
        .collect();
    let at = |name: &str| {
        order
            .iter()
            .position(|&pass| pass == name)
            .unwrap_or_else(|| panic!("{name} was not scheduled:\n{order:?}"))
    };
    assert!(at("fog_integrate") < at("deferred_composite"), "{order:?}");
    assert!(at("deferred_composite") < at("deferred_sky"), "{order:?}");
    for after in [
        "ssr_source",
        "oit_accumulate",
        "refraction_scene",
        "taa_resolve",
        "luminance_histogram",
    ] {
        assert!(at("deferred_sky") < at(after), "{after}: {order:?}");
    }

    let fog = frame.ids.fog.expect("a volumetric frame builds the volume");
    let gbuffer = frame.ids.gbuffer.unwrap();
    let accesses = |name: &str| {
        let pass = graph.order()[at(name)];
        graph.accesses(pass).to_vec()
    };
    for name in ["deferred_composite", "deferred_sky"] {
        let accesses = accesses(name);
        assert!(
            accesses.contains(&(fog.volume, Access::Sampled)),
            "{name} does not read the fog: {accesses:?}"
        );
        assert!(
            accesses.contains(&(gbuffer.depth, Access::DepthAttachmentRead)),
            "{name} does not test the stencil read-only: {accesses:?}"
        );
        assert!(accesses.contains(&(frame.ids.hdr_color, Access::ColorAttachment)));
    }

    let opaque_only = declare(FrameConfig {
        transparency: false,
        refraction: false,
        ..config
    })
    .unwrap();
    let opaque_order: Vec<&str> = opaque_only
        .graph
        .order()
        .iter()
        .map(|&pass| opaque_only.graph.pass_name(pass))
        .collect();
    for pass in ["fog_scatter", "fog_integrate", "deferred_sky"] {
        assert!(opaque_order.contains(&pass), "{pass}: {opaque_order:?}");
    }
}

/// The skin pass writes the arena's vertex streams, so it has to run before
/// every pass that reads them, and the first of those has to wait for it. A
/// frame with nothing animating has neither the node nor the declarations, and
/// a frame that skins is never split across queues: its trailing segment would
/// read the arena after the next frame's head had rewritten it.
#[test]
fn the_skin_pass_runs_before_everything_that_reads_the_arena() {
    let split = |skinning| {
        declare(FrameConfig {
            skinning,
            async_compute: true,
            ..reference_config(false, true)
        })
        .unwrap()
        .graph
        .segments()
        .len()
    };
    assert!(split(false) > 1, "the reference frame no longer splits");
    assert_eq!(split(true), 1, "a frame that skins was split");

    let arena = ["geometry_positions", "geometry_surfaces", "skin_previous"];
    let still = declare(reference_config(false, true)).unwrap();
    for &pass in still.graph.order() {
        assert_ne!(still.graph.pass_name(pass), "skin");
        for (resource, _) in still.graph.accesses(pass) {
            assert!(!arena.contains(&still.graph.resource_name(*resource)));
        }
    }

    let frame = declare(FrameConfig {
        skinning: true,
        shadow_atlas: 4096,
        transparency: true,
        ssr: true,
        ray_tracing: true,
        ray_reflections: true,
        ..reference_config(false, true)
    })
    .unwrap();
    let graph = &frame.graph;
    let slot_of = |name: &str| {
        graph
            .order()
            .iter()
            .position(|&pass| graph.pass_name(pass) == name)
            .unwrap_or_else(|| panic!("no {name} pass"))
    };
    let skin = slot_of("skin");
    let mut readers = Vec::new();
    for (slot, &pass) in graph.order().iter().enumerate() {
        if slot == skin {
            continue;
        }
        if graph
            .accesses(pass)
            .iter()
            .any(|(resource, _)| arena.contains(&graph.resource_name(*resource)))
        {
            assert!(
                slot > skin,
                "{} reads the arena before it is skinned",
                graph.pass_name(pass)
            );
            readers.push(graph.pass_name(pass));
        }
    }
    for expected in [
        "shadows",
        "geometry_prepass",
        "forward",
        "oit_accumulate",
        "ray_meshes",
    ] {
        assert!(
            readers.contains(&expected),
            "{expected} does not declare the arena: {readers:?}"
        );
    }
    let first = (skin + 1..graph.order().len())
        .find(|&slot| readers.contains(&graph.pass_name(graph.order()[slot])))
        .unwrap();
    assert!(
        graph
            .barriers_before(first)
            .iter()
            .any(|barrier| graph.resource_name(barrier.resource) == "geometry_positions"),
        "nothing waits for the skin pass before {}",
        graph.pass_name(graph.order()[first])
    );
}

/// The declared description of the image `name`, whether the graph owns it or
/// it is imported from the pass that keeps it across frames.
fn image_desc(graph: &orrin_core::gfx::graph::FrameGraph, name: &str) -> Option<ImageDesc> {
    graph
        .transient_images()
        .find(|(id, _)| graph.resource_name(*id) == name)
        .map(|(_, image)| image.desc)
        .or_else(|| {
            graph
                .imported_images()
                .find(|(id, _)| graph.resource_name(*id) == name)
                .map(|(_, desc)| *desc)
        })
}

fn golden_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/frame_graph.txt")
}

fn render() -> String {
    let mut out = String::new();
    for (label, config) in configs() {
        let frame = declare(config).expect("the reference frame must compile");
        out.push_str(&format!("=== {label} ===\n{}\n", frame.graph));
    }
    out
}

#[test]
fn the_derived_barrier_sequence_matches_the_baseline() {
    let actual = render();
    let path = golden_path();

    if std::env::var_os("ORRIN_UPDATE_GOLDEN").is_some() {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, &actual).unwrap();
        return;
    }

    let expected = fs::read_to_string(&path).unwrap_or_default();
    assert_eq!(
        actual,
        expected,
        "the frame's derived barrier plan no longer matches {}.\n\
         If the frame's structure changed on purpose, regenerate with \
         ORRIN_UPDATE_GOLDEN=1 and commit the diff. If it did not, this is a \
         synchronisation regression: a barrier has loosened or a transition has \
         gone missing.",
        path.display(),
    );
}

/// A pass's declarations and the engine code that runs it are looked up by the
/// same index, so a registration that forgets its body would silently run the
/// wrong pass.
#[test]
fn every_declared_pass_has_a_body() {
    for (label, config) in configs() {
        let frame = declare(config).unwrap();
        assert_eq!(
            frame.bodies.len(),
            frame.graph.pass_count(),
            "{label}: {} passes declared but {} bodies registered",
            frame.graph.pass_count(),
            frame.bodies.len(),
        );
    }
}

/// Nothing in the shipped frame is dead. A culled pass is a pass that recorded
/// work no one reads, which is worth noticing the moment it appears rather than
/// when someone profiles it.
#[test]
fn the_reference_frame_culls_nothing() {
    for (label, config) in configs() {
        let frame = declare(config).unwrap();
        let culled: Vec<&str> = frame
            .graph
            .culled()
            .iter()
            .map(|&id| frame.graph.pass_name(id))
            .collect();
        assert!(culled.is_empty(), "{label}: culled {culled:?}");
    }
}

/// Every shadow view is a tile of one image, however many lights cast: a tile
/// is a viewport, so the views cost the frame one barrier between them. A pass
/// per view over a shared image is serialised by write-after-write, which is
/// what the atlas exists not to pay. Two passes rather than one because a view
/// has two layers — the cached one, and the live one that is brought up to
/// date from it and therefore has to follow it.
#[test]
fn every_shadow_view_is_drawn_by_one_pass_per_layer() {
    let frame = declare(FrameConfig {
        shadow_atlas: 2048,
        ..reference_config(false, true)
    })
    .unwrap();

    for name in ["shadow_atlas", "shadow_static"] {
        let desc = image_desc(&frame.graph, name)
            .unwrap_or_else(|| panic!("the frame declared no {name}"));
        assert_eq!(
            desc.extent,
            orrin_core::gfx::graph::Extent::Fixed(orrin_core::gfx::shadow_views::atlas_extent(
                2048
            ))
        );
        assert_eq!(desc.array_layers, None, "an atlas is tiles, not layers");
    }

    let passes: Vec<&str> = frame
        .graph
        .order()
        .iter()
        .map(|&pass| frame.graph.pass_name(pass))
        .filter(|name| name.contains("shadow") && *name != "contact_shadows")
        .collect();
    assert_eq!(passes, ["shadow_static", "shadows"]);
}

/// A view that is not redrawn keeps its tile from an earlier frame, so both
/// atlases have to outlive the frame: they are imported from the shadow pass
/// rather than owned by the graph, whose transients start every frame
/// `Undefined` and would hand such a view garbage. Each is entered in the
/// layout the frame's readers leave it in, so those texels survive the
/// transition into the attachment layout and back.
#[test]
fn the_shadow_atlases_leave_the_frame_where_the_next_one_expects_them() {
    let frame = declare(FrameConfig {
        shadow_atlas: 4096,
        ..reference_config(false, true)
    })
    .unwrap();
    let plan = format!("{}", frame.graph);

    for name in ["shadow_atlas", "shadow_static"] {
        let imported = frame
            .graph
            .imported_images()
            .any(|(id, _)| frame.graph.resource_name(id) == name);
        assert!(imported, "a transient {name} loses the views a frame keeps");
        assert!(
            plan.contains(&format!(
                "{name} ShaderReadOnlyOptimal->DepthStencilAttachmentOptimal"
            )),
            "{name} must be entered from the layout it was left in, not Undefined:\n{plan}",
        );
        let closing: Vec<_> = frame
            .graph
            .final_barriers()
            .iter()
            .filter(|barrier| frame.graph.resource_name(barrier.resource) == name)
            .collect();
        assert!(closing.is_empty(), "{closing:?}");
    }
}

/// A sun view's depth is linear over a bounded range and a punctual face spends
/// its precision near the light, so sixteen bits resolve millimetres where the
/// shadows are and the other sixteen are pure bandwidth. The camera's depth is a
/// reversed perspective projection, which only works *because* it is a float —
/// the exponent is what spends precision on distance (see `gfx::depth`) — so it
/// must not be narrowed alongside them.
#[test]
fn the_shadow_atlas_is_sixteen_bit_and_the_camera_depth_is_not() {
    let frame = declare(FrameConfig {
        skinning: false,
        color_format: COLOR_FORMAT,
        msaa: false,
        ssao: true,
        ssao_half_res: false,
        contact_shadows: false,
        ssr: false,
        subsurface: false,
        transparency: false,
        refraction: false,
        taa: true,
        auto_exposure: true,
        motion_blur: false,
        dof: false,
        volumetric_fog: false,
        bloom_mips: BLOOM_MIPS,
        overlay: true,
        outline: true,
        gizmo: true,
        ui: false,
        presents: true,
        shadow_atlas: 4096,
        async_compute: false,
        occlusion_culling: false,
        wireframe: None,
        material_preview: false,
        screenshot: None,
        ray_tracing: false,
        ray_debug: false,
        ray_reflections: false,
        ray_path_trace: false,
        gi_probes: 0,
        gi_gather: 0,
        upscaling: Upscaling::Native,
        vendor_resolve: false,
        deferred: false,
        sun_shadow_mask: false,
        decals: false,
        decal_materials: false,
        deferred_prepass: false,
        deferred_flagged: false,
        detail_depth: false,
        deferred_msaa: false,
        smaa: false,
        smaa_temporal: false,
    })
    .unwrap();

    let format_of = |name: &str| {
        image_desc(&frame.graph, name)
            .map(|desc| desc.format)
            .unwrap_or_else(|| panic!("the frame declared no {name}"))
    };

    assert_eq!(format_of("shadow_atlas"), Format::D16Unorm);
    assert_eq!(format_of("prepass_depth"), Format::D32Float);
}

fn reference_config(msaa: bool, presents: bool) -> FrameConfig {
    FrameConfig {
        skinning: false,
        color_format: COLOR_FORMAT,
        msaa,
        ssao: true,
        ssao_half_res: false,
        contact_shadows: false,
        ssr: false,
        subsurface: false,
        transparency: false,
        refraction: false,
        taa: !msaa,
        auto_exposure: true,
        motion_blur: false,
        dof: false,
        volumetric_fog: false,
        bloom_mips: BLOOM_MIPS,
        overlay: false,
        outline: false,
        gizmo: false,
        ui: false,
        presents,
        shadow_atlas: 0,
        async_compute: false,
        occlusion_culling: false,
        wireframe: None,
        material_preview: false,
        screenshot: None,
        ray_tracing: false,
        ray_debug: false,
        ray_reflections: false,
        ray_path_trace: false,
        gi_probes: 0,
        gi_gather: 0,
        upscaling: Upscaling::Native,
        vendor_resolve: false,
        deferred: false,
        sun_shadow_mask: false,
        decals: false,
        decal_materials: false,
        deferred_prepass: false,
        deferred_flagged: false,
        detail_depth: false,
        deferred_msaa: false,
        smaa: false,
        smaa_temporal: false,
    }
}

/// An offscreen frame has no presentation engine to hand its image to — no
/// swapchain extension, even — and is copied out instead, so it ends in the
/// layout the readback copies from. `PresentSrc` there is a layout the device
/// was never asked to support.
#[test]
fn an_offscreen_frame_ends_ready_to_be_read_back() {
    let frame = declare(reference_config(false, false)).unwrap();
    let plan = format!("{}", frame.graph);
    assert!(
        !plan.contains("PresentSrc"),
        "an offscreen frame named PresentSrc:\n{plan}"
    );
    let closing: Vec<_> = frame
        .graph
        .final_barriers()
        .iter()
        .filter(|barrier| frame.graph.resource_name(barrier.resource) == "swapchain_color")
        .map(|barrier| format!("{barrier:?}"))
        .collect();
    assert!(
        closing.iter().any(|b| b.contains("TransferSrcOptimal")),
        "the target must end ready for the readback copy: {closing:?}"
    );

    let presenting = format!("{}", declare(reference_config(false, true)).unwrap().graph);
    assert!(presenting.contains("PresentSrc"));
}

/// A screenshot is one more reader of what the tonemap reads, into an image of
/// its own that ends sampled, where the readback expects it — for the game's
/// view with the game's UI drawn over it, and for the editor's with every mark
/// the window carries, in the window's order. Every other pass runs in the
/// order it did and every image the graph allocates keeps its usage, which is
/// what lets the frames that ask for none stay as they are.
#[test]
fn a_screenshot_adds_one_reader_and_changes_no_image_the_frame_owns() {
    use orrin_core::gfx::graph::FrameGraph;
    let passes = |graph: &FrameGraph| -> Vec<&'static str> {
        graph
            .order()
            .iter()
            .map(|&id| graph.pass_name(id))
            .filter(|&name| !name.starts_with("screenshot"))
            .collect()
    };
    let usages = |graph: &FrameGraph| {
        let mut usages: Vec<_> = graph
            .transient_images()
            .map(|(id, image)| (graph.resource_name(id), format!("{:?}", image.usage)))
            .collect();
        usages.sort();
        usages
    };
    let editor = [
        "screenshot",
        "screenshot_wireframe",
        "screenshot_ui",
        "screenshot_outline",
        "screenshot_gizmo",
    ];
    for (async_compute, view) in [
        (false, ShotView::Scene),
        (true, ShotView::Scene),
        (false, ShotView::Game),
        (true, ShotView::Game),
        (false, ShotView::Editor),
        (true, ShotView::Editor),
    ] {
        let off = FrameConfig {
            async_compute,
            ui: true,
            overlay: true,
            outline: true,
            gizmo: true,
            wireframe: Some(orrin_core::gfx::vulkan::wireframe::Wireframe::OverShaded),
            material_preview: true,
            ..reference_config(false, true)
        };
        let without = declare(off).unwrap().graph;
        let with = declare(FrameConfig {
            screenshot: Some(view),
            ray_tracing: false,
            ray_debug: false,
            ray_reflections: false,
            ray_path_trace: false,
            gi_probes: 0,
            gi_gather: 0,
            ..off
        })
        .unwrap()
        .graph;
        let shots: Vec<&str> = with
            .order()
            .iter()
            .map(|&id| with.pass_name(id))
            .filter(|name| name.starts_with("screenshot"))
            .collect();
        match view {
            ShotView::Scene => assert_eq!(shots, ["screenshot"]),
            ShotView::Game => assert_eq!(shots, ["screenshot", "screenshot_ui"]),
            ShotView::Editor => assert_eq!(shots, editor),
        }
        assert_eq!(passes(&without), passes(&with));
        assert_eq!(usages(&without), usages(&with));
        let closing: Vec<String> = with
            .final_barriers()
            .iter()
            .filter(|barrier| with.resource_name(barrier.resource) == "screenshot")
            .map(|barrier| format!("{barrier:?}"))
            .collect();
        assert!(
            closing.iter().any(|b| b.contains("ShaderReadOnlyOptimal")),
            "{closing:?}"
        );
    }
}

/// Dynamic rendering resolves into the attachment's own layout: the resolve
/// target is written as a colour attachment, so that is the layout it must be
/// in, and it needs no transfer usage at all.
#[test]
fn an_msaa_resolve_target_is_written_in_the_attachment_layout() {
    let frame = declare(reference_config(true, true)).unwrap();
    let plan = format!("{}", frame.graph);
    assert!(
        !plan.contains("hdr_color Undefined->TransferDstOptimal"),
        "{plan}"
    );
    let (_, hdr) = frame
        .graph
        .transient_images()
        .find(|(id, _)| frame.graph.resource_name(*id) == "hdr_color")
        .expect("an MSAA frame resolves into hdr_color");
    assert!(
        !hdr.usage
            .contains(orrin_core::gfx::graph::ImageUsage::TRANSFER_DST),
        "a resolve target asked for TRANSFER_DST"
    );
}

/// With nothing selected there is nothing to outline and no gizmo to draw, and
/// the outline is two full-screen passes — a mask cleared and drawn into, then
/// an edge search over all of it — that would otherwise run every frame to
/// produce nothing.
#[test]
fn an_empty_selection_runs_no_outline_and_no_gizmo() {
    let config = |outline, gizmo| FrameConfig {
        skinning: false,
        color_format: COLOR_FORMAT,
        msaa: false,
        ssao: true,
        ssao_half_res: false,
        contact_shadows: false,
        ssr: false,
        subsurface: false,
        transparency: false,
        refraction: false,
        taa: true,
        auto_exposure: true,
        motion_blur: false,
        dof: false,
        volumetric_fog: false,
        bloom_mips: BLOOM_MIPS,
        overlay: true,
        outline,
        gizmo,
        ui: false,
        presents: true,
        shadow_atlas: 0,
        async_compute: false,
        occlusion_culling: false,
        wireframe: None,
        material_preview: false,
        screenshot: None,
        ray_tracing: false,
        ray_debug: false,
        ray_reflections: false,
        ray_path_trace: false,
        gi_probes: 0,
        gi_gather: 0,
        upscaling: Upscaling::Native,
        vendor_resolve: false,
        deferred: false,
        sun_shadow_mask: false,
        decals: false,
        decal_materials: false,
        deferred_prepass: false,
        deferred_flagged: false,
        detail_depth: false,
        deferred_msaa: false,
        smaa: false,
        smaa_temporal: false,
    };
    let passes = |outline, gizmo| {
        let frame = declare(config(outline, gizmo)).unwrap();
        frame
            .graph
            .order()
            .iter()
            .map(|&pass| frame.graph.pass_name(pass))
            .collect::<Vec<_>>()
    };

    let empty = passes(false, false);
    for name in ["outline_mask", "outline", "gizmo"] {
        assert!(
            !empty.contains(&name),
            "{name} ran with nothing to draw: {empty:?}"
        );
    }
    assert!(empty.contains(&"tonemap"), "the frame itself still draws");

    let selected = passes(true, true);
    for name in ["outline_mask", "outline", "gizmo"] {
        assert!(selected.contains(&name), "{name} missing: {selected:?}");
    }
}

/// TAA ping-pongs two allocations, so the image this frame writes as `taa_color`
/// is the one next frame reads as `taa_history`. That only works if the frame
/// leaves `taa_color` in exactly the layout `taa_history` is declared to enter
/// in — otherwise every frame after the first samples an image the plan says is
/// in some other layout, and the resulting read is undefined on hardware that
/// takes the declaration seriously.
///
/// Nothing in the compiler enforces the pairing; it is a property of how the
/// executor binds the two, so it is asserted here rather than derived.
#[test]
fn the_taa_history_leaves_the_frame_where_the_next_one_expects_it() {
    let frame = declare(FrameConfig {
        skinning: false,
        color_format: COLOR_FORMAT,
        msaa: false,
        ssao: true,
        ssao_half_res: false,
        contact_shadows: false,
        ssr: false,
        subsurface: false,
        transparency: false,
        refraction: false,
        taa: true,
        auto_exposure: true,
        motion_blur: false,
        dof: false,
        volumetric_fog: false,
        bloom_mips: BLOOM_MIPS,
        overlay: true,
        outline: true,
        gizmo: true,
        ui: false,
        presents: true,
        shadow_atlas: 0,
        async_compute: false,
        occlusion_culling: false,
        wireframe: None,
        material_preview: false,
        screenshot: None,
        ray_tracing: false,
        ray_debug: false,
        ray_reflections: false,
        ray_path_trace: false,
        gi_probes: 0,
        gi_gather: 0,
        upscaling: Upscaling::Native,
        vendor_resolve: false,
        deferred: false,
        sun_shadow_mask: false,
        decals: false,
        decal_materials: false,
        deferred_prepass: false,
        deferred_flagged: false,
        detail_depth: false,
        deferred_msaa: false,
        smaa: false,
        smaa_temporal: false,
    })
    .unwrap();

    let plan = format!("{}", frame.graph);
    assert!(
        plan.contains("taa_color General->ShaderReadOnlyOptimal"),
        "the resolve's output must end the frame sampled, not left in General:\n{plan}",
    );
    // An import already in its exit layout needs no closing transition, so the
    // absence of one is the assertion: a `taa_color` line among the final
    // barriers would mean the frame is handing the next one a layout it does not
    // expect.
    let closing: Vec<_> = frame
        .graph
        .final_barriers()
        .iter()
        .filter(|barrier| {
            let name = frame.graph.resource_name(barrier.resource);
            name == "taa_color" || name == "taa_history"
        })
        .collect();
    assert!(closing.is_empty(), "{closing:?}");
}

/// SMAA 4x ping-pongs this frame's S2x with the last one's, and the speed
/// beside it, as TAA ping-pongs its history: the allocation written as
/// `smaa_color` is read as `smaa_history` next frame, so each has to leave in
/// the layout its twin enters in, and the two halves of each pair have to be
/// one shape. The resolve reads this frame's S2x after the blend writes it,
/// the history and the motion, and writes this frame's speed and the
/// picture the tonemap decodes.
#[test]
fn the_smaa_history_leaves_the_frame_where_the_next_one_expects_it() {
    use orrin_core::gfx::graph::Access;
    let frame = declare(FrameConfig {
        deferred: true,
        deferred_msaa: true,
        taa: false,
        smaa: true,
        smaa_temporal: true,
        transparency: true,
        refraction: true,
        ..reference_config(false, true)
    })
    .unwrap();
    let graph = &frame.graph;
    assert!(graph.culled().is_empty(), "{graph}");
    let plan = format!("{graph}");
    assert!(
        plan.contains("smaa_color General->ShaderReadOnlyOptimal"),
        "the S2x must be read sampled by the resolve:\n{plan}",
    );
    // The speed and the distance are written last, so the frame closes them
    // into the layout their twins enter in; nothing else of the pairs is
    // moved at the close.
    let closing: Vec<_> = graph
        .final_barriers()
        .iter()
        .filter(|barrier| graph.resource_name(barrier.resource).starts_with("smaa_"))
        .map(|barrier| (graph.resource_name(barrier.resource), barrier.new_layout))
        .collect();
    let read = orrin_core::gfx::graph::ImageLayout::ShaderReadOnlyOptimal;
    assert_eq!(closing, [("smaa_speed", read), ("smaa_depth", read)]);
    let imported = |name: &str| {
        graph
            .imported_images()
            .find(|(id, _)| graph.resource_name(*id) == name)
            .map(|(_, desc)| *desc)
            .unwrap_or_else(|| panic!("{name} is not imported"))
    };
    assert_eq!(imported("smaa_color"), imported("smaa_history"));
    assert_eq!(imported("smaa_speed"), imported("smaa_speed_history"));
    assert_eq!(imported("smaa_speed").format, Format::R8Unorm);
    assert_eq!(imported("smaa_depth"), imported("smaa_depth_history"));
    assert_eq!(imported("smaa_depth").format, Format::Rg16Float);

    let order: Vec<&str> = graph
        .order()
        .iter()
        .map(|&pass| graph.pass_name(pass))
        .collect();
    let at = |name: &str| order.iter().position(|&pass| pass == name).unwrap();
    assert!(at("smaa_blend") < at("tssmaa_resolve") && at("tssmaa_resolve") < at("tonemap"));
    let smaa = frame.ids.smaa.unwrap();
    let temporal = smaa.temporal.unwrap();
    let prepass = frame.ids.prepass.unwrap();
    let mut resolve = graph.accesses(graph.order()[at("tssmaa_resolve")]).to_vec();
    let mut expected = vec![
        (smaa.color, Access::Sampled),
        (temporal.history, Access::Sampled),
        (temporal.speed_history, Access::Sampled),
        (temporal.depth_history, Access::Sampled),
        (prepass.velocity, Access::Sampled),
        (prepass.depth, Access::Sampled),
        (
            frame.ids.gbuffer.unwrap().msaa.unwrap().depth,
            Access::Sampled,
        ),
        (frame.ids.transparency.unwrap().reveal, Access::Sampled),
        (frame.ids.refraction.unwrap().accum, Access::Sampled),
        (temporal.speed, Access::StorageWrite),
        (temporal.depth, Access::StorageWrite),
        (temporal.output, Access::StorageWrite),
    ];
    let key = |&(id, _): &(orrin_core::gfx::graph::ResourceId, Access)| format!("{id:?}");
    resolve.sort_by_key(key);
    expected.sort_by_key(key);
    assert_eq!(resolve, expected);
    assert_eq!(
        graph.accesses(graph.order()[at("tonemap")]),
        [
            (temporal.output, Access::Sampled),
            (frame.ids.swapchain_color, Access::ColorAttachment),
        ]
    );
}

/// The froxel fog ping-pongs two volumes exactly as TAA ping-pongs two images,
/// so the same round-trip has to hold: the allocation this frame writes as
/// `fog_scatter` is the one next frame's scatter pass samples as its history,
/// and the frame therefore has to leave it in the layout it is declared to enter
/// in.
///
/// Nothing in the compiler can check it — the pairing is a property of how the
/// executor binds the pair — which is why it is asserted here.
#[test]
fn the_fog_history_leaves_the_frame_where_the_next_one_expects_it() {
    let frame = declare(FrameConfig {
        skinning: false,
        color_format: COLOR_FORMAT,
        msaa: false,
        ssao: true,
        ssao_half_res: false,
        contact_shadows: false,
        ssr: false,
        subsurface: false,
        transparency: false,
        refraction: false,
        taa: false,
        auto_exposure: true,
        motion_blur: false,
        dof: false,
        volumetric_fog: true,
        bloom_mips: BLOOM_MIPS,
        overlay: true,
        outline: true,
        gizmo: true,
        ui: false,
        presents: true,
        shadow_atlas: 4096,
        async_compute: false,
        occlusion_culling: false,
        wireframe: None,
        material_preview: false,
        screenshot: None,
        ray_tracing: false,
        ray_debug: false,
        ray_reflections: false,
        ray_path_trace: false,
        gi_probes: 0,
        gi_gather: 0,
        upscaling: Upscaling::Native,
        vendor_resolve: false,
        deferred: false,
        sun_shadow_mask: false,
        decals: false,
        decal_materials: false,
        deferred_prepass: false,
        deferred_flagged: false,
        detail_depth: false,
        deferred_msaa: false,
        smaa: false,
        smaa_temporal: false,
    })
    .unwrap();

    let plan = format!("{}", frame.graph);
    // The integration reads it, which is what puts it back into the layout the
    // next frame's history binding expects — so this transition is load-bearing
    // twice over and not merely an ordering artefact.
    assert!(
        plan.contains("fog_scatter General->ShaderReadOnlyOptimal"),
        "the scatter volume must end the frame sampled, not left in General:\n{plan}",
    );
    let closing: Vec<_> = frame
        .graph
        .final_barriers()
        .iter()
        .filter(|barrier| frame.graph.resource_name(barrier.resource) == "fog_scatter")
        .collect();
    assert!(closing.is_empty(), "{closing:?}");
}

/// The fog is the one effect here whose output a *geometry* pass consumes, so
/// both dispatches have to finish before anything shades — and after the
/// cascades, which the scatter pass reads to put the shadow maps into the air.
///
/// Both halves come out of what `declare` says the passes access rather than out
/// of where they were written, which is exactly why a test is worth having: the
/// day the forward pass stops declaring the volume, the fog would still compile
/// and would silently be read a frame late.
#[test]
fn the_fog_volume_is_built_after_the_cascades_and_before_anything_shades() {
    let frame = declare(FrameConfig {
        skinning: false,
        color_format: COLOR_FORMAT,
        msaa: false,
        ssao: true,
        ssao_half_res: false,
        contact_shadows: false,
        ssr: false,
        subsurface: false,
        transparency: true,
        refraction: true,
        taa: false,
        auto_exposure: true,
        motion_blur: false,
        dof: false,
        volumetric_fog: true,
        bloom_mips: BLOOM_MIPS,
        overlay: true,
        outline: true,
        gizmo: true,
        ui: false,
        presents: true,
        shadow_atlas: 4096,
        async_compute: false,
        occlusion_culling: false,
        wireframe: None,
        material_preview: false,
        screenshot: None,
        ray_tracing: false,
        ray_debug: false,
        ray_reflections: false,
        ray_path_trace: false,
        gi_probes: 0,
        gi_gather: 0,
        upscaling: Upscaling::Native,
        vendor_resolve: false,
        deferred: false,
        sun_shadow_mask: false,
        decals: false,
        decal_materials: false,
        deferred_prepass: false,
        deferred_flagged: false,
        detail_depth: false,
        deferred_msaa: false,
        smaa: false,
        smaa_temporal: false,
    })
    .unwrap();

    let order: Vec<&str> = frame
        .graph
        .order()
        .iter()
        .map(|&pass| frame.graph.pass_name(pass))
        .collect();
    let at = |name: &str| {
        order
            .iter()
            .position(|&pass| pass == name)
            .unwrap_or_else(|| panic!("{name} was not scheduled:\n{order:?}"))
    };

    assert!(at("shadows") < at("fog_scatter"), "{order:?}");
    assert!(at("fog_scatter") < at("fog_integrate"), "{order:?}");
    for shading in ["forward", "oit_accumulate", "refraction_draw"] {
        assert!(at("fog_integrate") < at(shading), "{shading}: {order:?}");
    }
}

/// Transparency's two nodes have to land between the reflections and the
/// temporal resolve, and neither half is a preference.
///
/// After the reflections, because the prepass records only opaque surfaces: a
/// ray traces the depth and normals of the world *behind* the glass, so
/// compositing first would put the glass into a source the trace then reflects
/// as though it were a wall. Before the resolve, because the accumulation
/// rasterises with the frame's jitter like everything else, and a subpixel
/// offset nothing averages is a shimmer rather than an antialiased edge.
///
/// `compile` knows none of that — the placement is a consequence of where
/// `declare` rebinds `shaded`, so moving that block would silently reorder the
/// frame. Asserted against the derived schedule for the reason the optical
/// chain's order is.
#[test]
fn transparency_composites_after_the_reflections_and_before_the_resolve() {
    let frame = declare(FrameConfig {
        skinning: false,
        color_format: COLOR_FORMAT,
        msaa: false,
        ssao: true,
        ssao_half_res: false,
        contact_shadows: false,
        ssr: true,
        subsurface: false,
        transparency: true,
        refraction: false,
        taa: true,
        auto_exposure: true,
        motion_blur: false,
        dof: false,
        volumetric_fog: false,
        bloom_mips: BLOOM_MIPS,
        overlay: true,
        outline: true,
        gizmo: true,
        ui: false,
        presents: true,
        shadow_atlas: 0,
        async_compute: false,
        occlusion_culling: false,
        wireframe: None,
        material_preview: false,
        screenshot: None,
        ray_tracing: false,
        ray_debug: false,
        ray_reflections: false,
        ray_path_trace: false,
        gi_probes: 0,
        gi_gather: 0,
        upscaling: Upscaling::Native,
        vendor_resolve: false,
        deferred: false,
        sun_shadow_mask: false,
        decals: false,
        decal_materials: false,
        deferred_prepass: false,
        deferred_flagged: false,
        detail_depth: false,
        deferred_msaa: false,
        smaa: false,
        smaa_temporal: false,
    })
    .unwrap();

    let order: Vec<&str> = frame
        .graph
        .order()
        .iter()
        .map(|&id| frame.graph.pass_name(id))
        .collect();
    let at = |name: &str| {
        order
            .iter()
            .position(|&pass| pass == name)
            .unwrap_or_else(|| panic!("{name} is not in the frame: {order:?}"))
    };

    assert!(at("oit_accumulate") < at("oit_composite"), "{order:?}");
    assert!(at("ssr_resolve") < at("oit_composite"), "{order:?}");
    assert!(at("oit_composite") < at("taa_resolve"), "{order:?}");
}

/// The transform gizmo is editor chrome: drawn over the tonemapped frame, so
/// its colours are exact and nothing in the scene can stand in front of a
/// handle. A frame without the editor has none.
#[test]
fn the_gizmo_draws_over_the_tonemap() {
    let config = |overlay, async_compute| FrameConfig {
        skinning: false,
        color_format: COLOR_FORMAT,
        msaa: false,
        ssao: true,
        ssao_half_res: false,
        contact_shadows: false,
        ssr: false,
        subsurface: false,
        transparency: false,
        refraction: false,
        taa: true,
        auto_exposure: true,
        motion_blur: false,
        dof: false,
        volumetric_fog: false,
        bloom_mips: BLOOM_MIPS,
        overlay,
        outline: overlay,
        gizmo: overlay,
        ui: false,
        presents: true,
        shadow_atlas: 0,
        async_compute,
        occlusion_culling: false,
        wireframe: None,
        material_preview: false,
        screenshot: None,
        ray_tracing: false,
        ray_debug: false,
        ray_reflections: false,
        ray_path_trace: false,
        gi_probes: 0,
        gi_gather: 0,
        upscaling: Upscaling::Native,
        vendor_resolve: false,
        deferred: false,
        sun_shadow_mask: false,
        decals: false,
        decal_materials: false,
        deferred_prepass: false,
        deferred_flagged: false,
        detail_depth: false,
        deferred_msaa: false,
        smaa: false,
        smaa_temporal: false,
    };
    for async_compute in [false, true] {
        let frame = declare(config(true, async_compute)).unwrap();
        let order: Vec<&str> = frame
            .graph
            .order()
            .iter()
            .map(|&id| frame.graph.pass_name(id))
            .collect();
        let at = |name: &str| {
            order
                .iter()
                .position(|&pass| pass == name)
                .unwrap_or_else(|| panic!("{name} is not in the frame: {order:?}"))
        };
        assert!(at("tonemap") < at("gizmo"), "{order:?}");
    }

    let headless = declare(config(false, false)).unwrap();
    let names: Vec<&str> = headless
        .graph
        .order()
        .iter()
        .map(|&id| headless.graph.pass_name(id))
        .collect();
    assert!(!names.contains(&"gizmo"), "{names:?}");
}

/// The game's UI is part of the picture the player sees, so it goes on the
/// tonemapped frame first — under every one of the editor's marks — and it is
/// there in a shipped frame, which has no editor at all.
#[test]
fn the_game_ui_draws_over_the_tonemap_and_under_the_editor() {
    let config = |overlay, ui| FrameConfig {
        overlay,
        outline: overlay,
        gizmo: overlay,
        ui,
        ..reference_config(false, true)
    };
    let order = |config| {
        let frame = declare(config).unwrap();
        frame
            .graph
            .order()
            .iter()
            .map(|&id| frame.graph.pass_name(id).to_owned())
            .collect::<Vec<_>>()
    };
    let at = |order: &[String], name: &str| {
        order
            .iter()
            .position(|pass| pass == name)
            .unwrap_or_else(|| panic!("{name} is not in the frame: {order:?}"))
    };

    let editor = order(config(true, true));
    assert!(at(&editor, "tonemap") < at(&editor, "ui"), "{editor:?}");
    for mark in ["outline", "gizmo"] {
        assert!(at(&editor, "ui") < at(&editor, mark), "{editor:?}");
    }

    let shipped = order(config(false, true));
    assert!(at(&shipped, "tonemap") < at(&shipped, "ui"), "{shipped:?}");

    let nothing_drawn = order(config(true, false));
    assert!(
        !nothing_drawn.iter().any(|pass| pass == "ui"),
        "{nothing_drawn:?}"
    );
}

/// The selection outline is drawn from a mask of the outlined meshes, over
/// the tonemapped frame and under the gizmo, whose handles stay on top.
#[test]
fn the_selection_outline_is_masked_then_drawn_under_the_gizmo() {
    let config = |overlay| FrameConfig {
        skinning: false,
        color_format: COLOR_FORMAT,
        msaa: false,
        ssao: false,
        ssao_half_res: false,
        contact_shadows: false,
        ssr: false,
        subsurface: false,
        transparency: false,
        refraction: false,
        taa: true,
        auto_exposure: true,
        motion_blur: false,
        dof: false,
        volumetric_fog: false,
        bloom_mips: BLOOM_MIPS,
        overlay,
        outline: overlay,
        gizmo: overlay,
        ui: false,
        presents: true,
        shadow_atlas: 0,
        async_compute: false,
        occlusion_culling: false,
        wireframe: None,
        material_preview: false,
        screenshot: None,
        ray_tracing: false,
        ray_debug: false,
        ray_reflections: false,
        ray_path_trace: false,
        gi_probes: 0,
        gi_gather: 0,
        upscaling: Upscaling::Native,
        vendor_resolve: false,
        deferred: false,
        sun_shadow_mask: false,
        decals: false,
        decal_materials: false,
        deferred_prepass: false,
        deferred_flagged: false,
        detail_depth: false,
        deferred_msaa: false,
        smaa: false,
        smaa_temporal: false,
    };
    let frame = declare(config(true)).unwrap();
    let order: Vec<&str> = frame
        .graph
        .order()
        .iter()
        .map(|&id| frame.graph.pass_name(id))
        .collect();
    let at = |name: &str| {
        order
            .iter()
            .position(|&pass| pass == name)
            .unwrap_or_else(|| panic!("{name} is not in the frame: {order:?}"))
    };
    assert!(at("outline_mask") < at("outline"), "{order:?}");
    assert!(at("tonemap") < at("outline"), "{order:?}");
    assert!(at("outline") < at("gizmo"), "{order:?}");

    let headless = declare(config(false)).unwrap();
    let names: Vec<&str> = headless
        .graph
        .order()
        .iter()
        .map(|&id| headless.graph.pass_name(id))
        .collect();
    assert!(
        !names.iter().any(|name| name.starts_with("outline")),
        "{names:?}"
    );
}

/// The accumulation pass *attaches* the prepass depth rather than sampling it,
/// and read-only at that. Both halves are load-bearing.
///
/// Attached, because a fixed-function depth test is what makes a transparent
/// surface disappear behind a wall. Read-only, because the prepass must stay the
/// image's only writer — declaring a writing depth attachment would put this
/// pass ahead of every other reader of the same depth, and would fire the
/// write-after-read assertion the schedule is built to make impossible.
///
/// It also has to stay a depth *attachment* and not become a second sampled
/// read: `oit.rs` builds its render pass by hand precisely so the attachment
/// reference says `DepthStencilReadOnlyOptimal`, and that hand-written render
/// pass is only correct while this declaration is what it says it is.
#[test]
fn transparency_attaches_the_prepass_depth_read_only() {
    let frame = declare(FrameConfig {
        skinning: false,
        color_format: COLOR_FORMAT,
        msaa: false,
        ssao: false,
        ssao_half_res: false,
        contact_shadows: false,
        ssr: false,
        subsurface: false,
        transparency: true,
        refraction: false,
        taa: false,
        auto_exposure: false,
        motion_blur: false,
        dof: false,
        volumetric_fog: false,
        bloom_mips: 0,
        overlay: true,
        outline: true,
        gizmo: true,
        ui: false,
        presents: true,
        shadow_atlas: 0,
        async_compute: false,
        occlusion_culling: false,
        wireframe: None,
        material_preview: false,
        screenshot: None,
        ray_tracing: false,
        ray_debug: false,
        ray_reflections: false,
        ray_path_trace: false,
        gi_probes: 0,
        gi_gather: 0,
        upscaling: Upscaling::Native,
        vendor_resolve: false,
        deferred: false,
        sun_shadow_mask: false,
        decals: false,
        decal_materials: false,
        deferred_prepass: false,
        deferred_flagged: false,
        detail_depth: false,
        deferred_msaa: false,
        smaa: false,
        smaa_temporal: false,
    })
    .unwrap();

    let plan = format!("{}", frame.graph);
    assert!(
        plan.contains("prepass_depth DepthAttachmentRead"),
        "the accumulation must attach the prepass depth read-only:\n{plan}",
    );
    // Nothing but the prepass may write it, and the plan says so by listing
    // exactly one `DepthAttachment` line for it.
    assert_eq!(
        plan.matches("prepass_depth DepthAttachment\n").count(),
        1,
        "the geometry prepass must remain the only writer of the depth:\n{plan}",
    );
}

/// The forward pass declares a second colour attachment and a second resolve
/// exactly when the diffusion runs, and nothing downstream reads the resolve it
/// withheld the diffusible light from.
///
/// Both halves are load-bearing, and neither is checkable any other way.
///
/// The attachment, because it is what tells `PassFramebuffers` and the graph the
/// same story. The framebuffer's attachment list and the render pass it is built
/// against are assembled by hand in `resources.rs`; the graph derives the barriers
/// from these declarations. A declaration that went missing would leave the
/// framebuffer binding an image the plan says nothing about — an image created
/// without `COLOR_ATTACHMENT` usage, which is a startup panic, and if it were not,
/// an untracked write.
///
/// The chaining, because the composite is the *only* thing that puts the
/// diffusible radiance back. `forward_sss.frag` routes it out of `hdr_color`
/// deliberately, so any pass still reading `hdr_color` after the composite is
/// reading a frame with the diffuse half of every scattering surface missing —
/// which looks like a lighting bug, not like a mis-wired graph.
#[test]
fn the_diffusion_replaces_the_frame_the_forward_pass_withheld_light_from() {
    let base = FrameConfig {
        skinning: false,
        color_format: COLOR_FORMAT,
        msaa: false,
        ssao: false,
        ssao_half_res: false,
        contact_shadows: false,
        ssr: false,
        subsurface: true,
        transparency: false,
        refraction: false,
        taa: true,
        auto_exposure: false,
        motion_blur: false,
        dof: false,
        volumetric_fog: false,
        bloom_mips: 0,
        overlay: true,
        outline: true,
        gizmo: true,
        ui: false,
        presents: true,
        shadow_atlas: 0,
        async_compute: false,
        occlusion_culling: false,
        wireframe: None,
        material_preview: false,
        screenshot: None,
        ray_tracing: false,
        ray_debug: false,
        ray_reflections: false,
        ray_path_trace: false,
        gi_probes: 0,
        gi_gather: 0,
        upscaling: Upscaling::Native,
        vendor_resolve: false,
        deferred: false,
        sun_shadow_mask: false,
        decals: false,
        decal_materials: false,
        deferred_prepass: false,
        deferred_flagged: false,
        detail_depth: false,
        deferred_msaa: false,
        smaa: false,
        smaa_temporal: false,
    };

    let plan = format!("{}", declare(base).unwrap().graph);
    // At one sample there is nothing to resolve from: the forward pass writes
    // the diffusible target directly, and declaring it is the whole requirement.
    assert!(
        plan.contains("subsurface_diffusible ColorAttachment"),
        "the forward pass must declare the second target:\n{plan}",
    );
    assert!(
        !plan.contains("msaa_subsurface"),
        "a one-sample frame must not declare a multisampled second target:\n{plan}",
    );
    // Multisampled, the same target arrives by resolve instead, and both halves
    // have to be declared or the framebuffer binds an image the plan is silent
    // about.
    let multisampled = format!(
        "{}",
        declare(FrameConfig { msaa: true, ..base }).unwrap().graph
    );
    assert!(
        multisampled.contains("msaa_subsurface ColorAttachment")
            && multisampled.contains("subsurface_diffusible ResolveAttachment"),
        "a multisampled forward pass must declare the second target and its \
         resolve:\n{multisampled}",
    );
    // The temporal resolve is the next thing in this frame to read the lit
    // colour, so it is where a broken hand-over would show. It must read the
    // composite's output, never the forward pass's own.
    let taa = plan
        .split("pass taa_resolve")
        .nth(1)
        .expect("this frame resolves temporally");
    assert!(
        taa.contains("subsurface_color Sampled"),
        "the temporal resolve must read the composite's output:\n{plan}",
    );
    assert!(
        !taa.contains("hdr_color Sampled"),
        "nothing after the composite may read the frame the diffusible light was \
         withheld from:\n{plan}",
    );

    // And with the pass off, the frame is exactly what it was before any of this
    // existed: no second attachment, and the resolve reads the forward pass
    // directly again.
    let off = format!(
        "{}",
        declare(FrameConfig {
            subsurface: false,
            ..base
        })
        .unwrap()
        .graph
    );
    assert!(
        !off.contains("msaa_subsurface") && !off.contains("subsurface"),
        "a frame with the diffusion off must declare none of it:\n{off}",
    );
}

/// Refraction's three nodes have to land after the transparency composite and
/// before the temporal resolve, and both halves matter for the same reasons
/// transparency's placement does — with one more on top.
///
/// After the transparency composite, because the pyramid a refractive surface
/// samples its background out of is built from whatever `shaded` names at that
/// point: build it earlier and glass would refract a frame with the blended
/// geometry missing from it. Before the resolve, because the draw rasterises
/// with the frame's jitter like every other geometry pass.
///
/// The order inside the block is not a preference either: the pyramid is the
/// draw's input and the draw is the composite's, so a schedule that ran them in
/// any other order would be reading a target nothing had written.
#[test]
fn refraction_composites_after_the_transparency_and_before_the_resolve() {
    let frame = declare(FrameConfig {
        skinning: false,
        color_format: COLOR_FORMAT,
        msaa: false,
        ssao: true,
        ssao_half_res: false,
        contact_shadows: false,
        ssr: true,
        subsurface: false,
        transparency: true,
        refraction: true,
        taa: true,
        auto_exposure: true,
        motion_blur: false,
        dof: false,
        volumetric_fog: false,
        bloom_mips: BLOOM_MIPS,
        overlay: true,
        outline: true,
        gizmo: true,
        ui: false,
        presents: true,
        shadow_atlas: 0,
        async_compute: false,
        occlusion_culling: false,
        wireframe: None,
        material_preview: false,
        screenshot: None,
        ray_tracing: false,
        ray_debug: false,
        ray_reflections: false,
        ray_path_trace: false,
        gi_probes: 0,
        gi_gather: 0,
        upscaling: Upscaling::Native,
        vendor_resolve: false,
        deferred: false,
        sun_shadow_mask: false,
        decals: false,
        decal_materials: false,
        deferred_prepass: false,
        deferred_flagged: false,
        detail_depth: false,
        deferred_msaa: false,
        smaa: false,
        smaa_temporal: false,
    })
    .unwrap();

    let order: Vec<&str> = frame
        .graph
        .order()
        .iter()
        .map(|&id| frame.graph.pass_name(id))
        .collect();
    let at = |name: &str| {
        order
            .iter()
            .position(|&pass| pass == name)
            .unwrap_or_else(|| panic!("{name} is not in the frame: {order:?}"))
    };

    assert!(at("oit_composite") < at("refraction_scene"), "{order:?}");
    assert!(at("refraction_scene") < at("refraction_draw"), "{order:?}");
    assert!(
        at("refraction_draw") < at("refraction_composite"),
        "{order:?}"
    );
    assert!(at("refraction_composite") < at("taa_resolve"), "{order:?}");
}

/// The refraction draw attaches the prepass depth read-only, exactly as the
/// transparency accumulation does, and for the same two reasons: a
/// fixed-function depth test is what puts a pane of glass behind a wall, and
/// `refraction.rs` builds its render pass by hand precisely so the attachment
/// reference says `DepthStencilReadOnlyOptimal`.
///
/// With both queues on and MSAA off, the prepass depth is attached read-only by
/// *three* passes — the forward pass joined them — and sampled by others, which
/// is the case the widened write-after-read barrier in `step` exists for. The
/// single-writer assertion below is what says none of the three started writing
/// it: it is the guarantee the whole one-sample forward path rests on, because a
/// forward pass that wrote depth would be racing the passes that sample it.
#[test]
fn refraction_attaches_the_prepass_depth_read_only() {
    let frame = declare(FrameConfig {
        skinning: false,
        color_format: COLOR_FORMAT,
        msaa: false,
        ssao: false,
        ssao_half_res: false,
        contact_shadows: false,
        ssr: false,
        subsurface: false,
        transparency: true,
        refraction: true,
        taa: false,
        auto_exposure: false,
        motion_blur: false,
        dof: false,
        volumetric_fog: false,
        bloom_mips: 0,
        overlay: true,
        outline: true,
        gizmo: true,
        ui: false,
        presents: true,
        shadow_atlas: 0,
        async_compute: false,
        occlusion_culling: false,
        wireframe: None,
        material_preview: false,
        screenshot: None,
        ray_tracing: false,
        ray_debug: false,
        ray_reflections: false,
        ray_path_trace: false,
        gi_probes: 0,
        gi_gather: 0,
        upscaling: Upscaling::Native,
        vendor_resolve: false,
        deferred: false,
        sun_shadow_mask: false,
        decals: false,
        decal_materials: false,
        deferred_prepass: false,
        deferred_flagged: false,
        detail_depth: false,
        deferred_msaa: false,
        smaa: false,
        smaa_temporal: false,
    })
    .unwrap();

    let plan = format!("{}", frame.graph);
    assert_eq!(
        plan.matches("prepass_depth DepthAttachmentRead").count(),
        3,
        "the forward pass and both non-opaque queues must attach the prepass \
         depth read-only:\n{plan}",
    );
    assert_eq!(
        plan.matches("prepass_depth DepthAttachment\n").count(),
        1,
        "the geometry prepass must remain the only writer of the depth:\n{plan}",
    );
}

/// Light meets a lens, then a shutter, then a sensor, and the frame has to run
/// them in that order — it is what Unity and Unreal both settled on, and it is
/// not arbitrary: defocus before the shutter means the streak smears an image
/// the lens already formed, and both before the sensor means a defocused
/// highlight blooms as the wide soft thing it has become rather than as the
/// point it was.
///
/// Nothing in `compile` knows any of that. The order is a consequence of how
/// `declare` chains `scene_color` from one stage to the next, so reordering
/// those blocks would silently reorder the optics — which is why it is asserted
/// against the derived schedule rather than against the source.
#[test]
fn the_optical_chain_runs_lens_then_shutter_then_sensor() {
    let frame = declare(FrameConfig {
        skinning: false,
        color_format: COLOR_FORMAT,
        msaa: false,
        ssao: true,
        ssao_half_res: false,
        contact_shadows: false,
        ssr: false,
        subsurface: false,
        transparency: false,
        refraction: false,
        taa: true,
        auto_exposure: true,
        motion_blur: true,
        dof: true,
        volumetric_fog: false,
        bloom_mips: BLOOM_MIPS,
        overlay: true,
        outline: true,
        gizmo: true,
        ui: false,
        presents: true,
        shadow_atlas: 0,
        async_compute: false,
        occlusion_culling: false,
        wireframe: None,
        material_preview: false,
        screenshot: None,
        ray_tracing: false,
        ray_debug: false,
        ray_reflections: false,
        ray_path_trace: false,
        gi_probes: 0,
        gi_gather: 0,
        upscaling: Upscaling::Native,
        vendor_resolve: false,
        deferred: false,
        sun_shadow_mask: false,
        decals: false,
        decal_materials: false,
        deferred_prepass: false,
        deferred_flagged: false,
        detail_depth: false,
        deferred_msaa: false,
        smaa: false,
        smaa_temporal: false,
    })
    .unwrap();

    let order: Vec<&str> = frame
        .graph
        .order()
        .iter()
        .map(|&id| frame.graph.pass_name(id))
        .collect();
    let at = |name: &str| {
        order
            .iter()
            .position(|&pass| pass == name)
            .unwrap_or_else(|| panic!("{name} is not in the frame: {order:?}"))
    };

    assert!(at("taa_resolve") < at("dof_prefilter"), "{order:?}");
    assert!(at("dof_composite") < at("motion_blur_gather"), "{order:?}");
    assert!(
        at("motion_blur_gather") < at("bloom_prefilter"),
        "{order:?}"
    );
    assert!(
        at("motion_blur_gather") < at("luminance_histogram"),
        "{order:?}"
    );
    assert!(at("motion_blur_gather") < at("tonemap"), "{order:?}");

    // The dilation has to sit between the tiles and the gather that reads them,
    // or a fast object's blur stops at the tile boundary it started in.
    assert!(
        at("motion_blur_tile_max") < at("motion_blur_neighbour_max"),
        "{order:?}"
    );
    assert!(
        at("motion_blur_neighbour_max") < at("motion_blur_gather"),
        "{order:?}"
    );
}

/// The geometry prepass exists for whoever needs what it writes, and that is now
/// nine separate consumers. Each has to be able to keep it alive on its own — a
/// prepass gated on any subset of them would leave motion blur gathering along
/// velocities nobody rasterised, depth of field focusing on a depth buffer that
/// was never allocated, a reflection trace reading a material target no pass
/// wrote, or the subsurface blur weighting its taps by a depth that does not
/// exist.
/// A named feature and the flag that turns it on.
type Consumer = (&'static str, fn(&mut FrameConfig));

#[test]
fn any_single_consumer_keeps_the_geometry_prepass() {
    let base = FrameConfig {
        skinning: false,
        color_format: COLOR_FORMAT,
        // On, and it is the premise of the whole test: a one-sample forward pass
        // is itself a consumer of the prepass, so the "nothing wants it" case
        // below can only be reached with MSAA rasterising its own depth.
        msaa: true,
        ssao: false,
        ssao_half_res: false,
        contact_shadows: false,
        ssr: false,
        subsurface: false,
        transparency: false,
        refraction: false,
        taa: false,
        auto_exposure: true,
        motion_blur: false,
        dof: false,
        volumetric_fog: false,
        bloom_mips: BLOOM_MIPS,
        overlay: true,
        outline: true,
        gizmo: true,
        ui: false,
        presents: true,
        shadow_atlas: 0,
        async_compute: false,
        occlusion_culling: false,
        wireframe: None,
        material_preview: false,
        screenshot: None,
        ray_tracing: false,
        ray_debug: false,
        ray_reflections: false,
        ray_path_trace: false,
        gi_probes: 0,
        gi_gather: 0,
        upscaling: Upscaling::Native,
        vendor_resolve: false,
        deferred: false,
        sun_shadow_mask: false,
        decals: false,
        decal_materials: false,
        deferred_prepass: false,
        deferred_flagged: false,
        detail_depth: false,
        deferred_msaa: false,
        smaa: false,
        smaa_temporal: false,
    };

    let consumers: [Consumer; 10] = [
        ("ssao", |c| c.ssao = true),
        ("contact shadows", |c| c.contact_shadows = true),
        ("taa", |c| c.taa = true),
        ("motion blur", |c| c.motion_blur = true),
        ("depth of field", |c| c.dof = true),
        ("reflections", |c| c.ssr = true),
        ("transparency", |c| c.transparency = true),
        ("refraction", |c| c.refraction = true),
        ("subsurface diffusion", |c| c.subsurface = true),
        // The forward pass itself, whenever it rasterises at one sample: it has
        // no depth buffer of its own then and tests `EQUAL` against this one.
        ("one-sample shading", |c| c.msaa = false),
    ];
    for (label, enable) in consumers {
        let mut config = base;
        enable(&mut config);
        let frame = declare(config).unwrap();
        assert!(
            frame.ids.prepass.is_some(),
            "{label} alone left the frame with no geometry prepass",
        );
    }

    // And nothing wants it when none of them do, so it is genuinely gated
    // rather than always present. `base` has MSAA on for exactly this line:
    // that is the one configuration whose forward pass rasterises its own depth
    // and therefore needs nothing from this pass.
    assert!(declare(base).unwrap().ids.prepass.is_none());
}

/// The swapchain image is acquired undefined and handed back to the presentation
/// engine, so the frame owes a closing transition to `PresentSrc` whatever else
/// it does.
#[test]
fn every_configuration_leaves_the_swapchain_presentable() {
    for (label, config) in configs() {
        let frame = declare(config).unwrap();
        let closing: Vec<_> = frame
            .graph
            .final_barriers()
            .iter()
            .filter(|barrier| {
                frame.graph.resource_name(barrier.resource) == "swapchain_color"
                    && barrier.new_layout == orrin_core::gfx::graph::ImageLayout::PresentSrc
            })
            .collect();
        assert_eq!(
            closing.len(),
            1,
            "{label}: {:?}",
            frame.graph.final_barriers()
        );
    }
}

/// GPU culling puts the visible set behind a compute dispatch, and the whole of
/// its safety is one ordering: nothing may read a draw command, or the instance
/// list that command indexes, before the dispatch that wrote them.
///
/// Asserted from what `declare` says the passes access rather than from where
/// they were written, because the failure this guards against is a geometry pass
/// that quietly stops declaring the read. That pass would then draw whatever
/// counts the buffer happened to hold — last frame's, on a frame that looks
/// right until something moves.
///
/// The reset half is here for the same reason. `cull` only ever *increments* an
/// instance count, so a frame whose counts were not put back to zero first draws
/// the union of every frame since the buffer was allocated.
#[test]
fn nothing_draws_before_the_cull_pass_has_filled_the_commands() {
    let frame = declare(FrameConfig {
        skinning: false,
        color_format: COLOR_FORMAT,
        msaa: false,
        ssao: true,
        ssao_half_res: false,
        contact_shadows: false,
        ssr: false,
        subsurface: false,
        transparency: false,
        refraction: false,
        taa: true,
        auto_exposure: true,
        motion_blur: false,
        dof: false,
        volumetric_fog: false,
        bloom_mips: BLOOM_MIPS,
        overlay: true,
        outline: true,
        gizmo: true,
        ui: false,
        presents: true,
        shadow_atlas: 4096,
        async_compute: false,
        occlusion_culling: false,
        wireframe: None,
        material_preview: false,
        screenshot: None,
        ray_tracing: false,
        ray_debug: false,
        ray_reflections: false,
        ray_path_trace: false,
        gi_probes: 0,
        gi_gather: 0,
        upscaling: Upscaling::Native,
        vendor_resolve: false,
        deferred: false,
        sun_shadow_mask: false,
        decals: false,
        decal_materials: false,
        deferred_prepass: false,
        deferred_flagged: false,
        detail_depth: false,
        deferred_msaa: false,
        smaa: false,
        smaa_temporal: false,
    })
    .unwrap();

    let order: Vec<&str> = frame
        .graph
        .order()
        .iter()
        .map(|&pass| frame.graph.pass_name(pass))
        .collect();
    let at = |name: &str| {
        order
            .iter()
            .position(|&pass| pass == name)
            .unwrap_or_else(|| panic!("{name} was not scheduled:\n{order:?}"))
    };

    assert!(at("cull_reset") < at("cull"), "{order:?}");
    for geometry in ["shadows", "geometry_prepass", "forward"] {
        assert!(at("cull") < at(geometry), "{geometry}: {order:?}");
    }

    let plan = format!("{}", frame.graph);
    // The dependency has to be an *indirect* read specifically. Declared as an
    // ordinary storage read it would be waited for at the wrong stage: the
    // command is fetched by the draw-indirect stage, which runs ahead of every
    // shader stage in the pass that issues it.
    assert!(
        plan.contains("dst DrawIndirect/IndirectCommandRead"),
        "the commands must be waited for at the draw-indirect stage:\n{plan}",
    );
    // The reset and the cull between them are the only writers of the commands,
    // and the cull is the only writer of the list. A third would be a pass
    // filling in draws of its own, which is the shape the compiler exists to
    // make impossible.
    assert_eq!(
        plan.matches("draw_commands StorageWrite\n").count(),
        2,
        "the reset and the cull must be the only writers of the commands:\n{plan}",
    );
    assert_eq!(
        plan.matches("instance_index StorageWrite\n").count(),
        1,
        "the cull must be the only writer of the instance list:\n{plan}",
    );
}

/// The rows that moved are copied into `object_transforms` by a node of the
/// graph's, so the copy is ordered before every pass that reads the rows. It
/// used to be recorded at the top of the command buffer with no barrier after
/// it, and the cull read rows the copy had not finished writing.
#[test]
fn every_reader_of_the_object_rows_waits_for_their_copy() {
    use orrin_core::gfx::graph::{Access, AccessFlags};

    for (label, config) in configs() {
        let frame = declare(config).unwrap();
        let graph = &frame.graph;
        let rows = |&(resource, _): &(orrin_core::gfx::graph::ResourceId, Access)| {
            graph.resource_name(resource) == "object_transforms"
        };
        let copy = graph
            .order()
            .iter()
            .position(|&pass| graph.pass_name(pass) == "object_rows")
            .unwrap_or_else(|| panic!("{label}: the rows are never copied"));
        let writers: Vec<&str> = graph
            .order()
            .iter()
            .filter(|&&pass| {
                graph
                    .accesses(pass)
                    .iter()
                    .any(|access| rows(access) && access.1.is_write())
            })
            .map(|&pass| graph.pass_name(pass))
            .collect();
        assert_eq!(writers, ["object_rows"], "{label}");

        for (slot, &pass) in graph.order().iter().enumerate() {
            let Some(&(_, read)) = graph.accesses(pass).iter().find(|access| rows(access)) else {
                continue;
            };
            if slot == copy {
                continue;
            }
            assert!(
                copy < slot,
                "{label}: {} reads the rows before their copy",
                graph.pass_name(pass)
            );
            let made_visible = (copy + 1..=slot).any(|between| {
                graph.barriers_before(between).iter().any(|barrier| {
                    graph.resource_name(barrier.resource) == "object_transforms"
                        && barrier.src_access.contains(AccessFlags::TRANSFER_WRITE)
                        && barrier.dst_stages.contains(read.stages())
                        && barrier.dst_access.contains(read.flags())
                })
            });
            assert!(
                made_visible,
                "{label}: nothing makes the copy visible to {}",
                graph.pass_name(pass),
            );
        }
    }
}

/// The scene's acceleration structure is built over the meshes', and a frame
/// builds some of those too. Each step reads what the one before wrote on the
/// device, so each needs the previous build finished and visible: the scene's
/// build waits on the meshes' at the build stage, and a shader that traces
/// waits on the scene's.
#[test]
fn the_traced_scene_is_built_over_the_meshes_before_anything_traces_it() {
    let frame = declare(FrameConfig {
        ray_tracing: true,
        ray_debug: true,
        ..reference_config(false, true)
    })
    .unwrap();

    let order: Vec<&str> = frame
        .graph
        .order()
        .iter()
        .map(|&pass| frame.graph.pass_name(pass))
        .collect();
    let at = |name: &str| {
        order
            .iter()
            .position(|&pass| pass == name)
            .unwrap_or_else(|| panic!("{name} was not scheduled:\n{order:?}"))
    };
    assert!(at("ray_meshes") < at("ray_scene"), "{order:?}");
    assert!(at("ray_scene") < at("ray_debug"), "{order:?}");
    assert!(at("tonemap") < at("ray_debug"), "{order:?}");

    let plan = format!("{}", frame.graph);
    assert!(
        plan.contains(
            "  ! ray_meshes src AccelerationStructureBuild/AccelerationStructureWrite \
             dst AccelerationStructureBuild/AccelerationStructureRead\n"
        ),
        "the scene's build must wait for the meshes' at the build stage:\n{plan}",
    );
    assert!(
        plan.contains(
            "  ! ray_scene src AccelerationStructureBuild/AccelerationStructureWrite \
             dst VertexShader|FragmentShader|ComputeShader/AccelerationStructureRead\n"
        ),
        "a shader that traces must wait for the scene's build:\n{plan}",
    );
}

/// The reflections fall back to a traced ray in both of the passes that trace
/// one: each declares the scene it traces, and the first waits for its build.
/// A hit is shaded from the scene's own textures and geometry, which the
/// graphics queue's family owns, so the frame is not split while they trace.
#[test]
fn traced_reflections_wait_for_the_scene_in_both_passes_that_trace() {
    let frame = declare(FrameConfig {
        ssr: true,
        ray_tracing: true,
        ray_reflections: true,
        async_compute: true,
        ..reference_config(false, true)
    })
    .unwrap();
    assert!(frame.ids.ssr.unwrap().traced);
    assert_eq!(frame.graph.segments().len(), 1, "{}", frame.graph);

    let plan = format!("{}", frame.graph);
    assert_eq!(
        plan.matches("     ray_scene AccelerationStructureRead\n")
            .count(),
        2,
        "the trace and the composite must each declare the scene they trace:\n{plan}",
    );
    // Counted by what waits, because the build itself also waits, for the
    // previous frame's traces of the structure it rebuilds.
    assert_eq!(
        plan.lines()
            .filter(|line| line.starts_with("  ! ray_scene src ")
                && line.ends_with("/AccelerationStructureRead"))
            .count(),
        1,
        "the first pass to trace must wait for the scene's build, once:\n{plan}",
    );

    // Without the setting the same frame binds the screen-only pair and
    // touches no acceleration structure.
    let frame = declare(FrameConfig {
        ssr: true,
        ..reference_config(false, true)
    })
    .unwrap();
    assert!(!frame.ids.ssr.unwrap().traced);
    assert!(!format!("{}", frame.graph).contains("ray_"));
}

/// The reference stands in for the frame where it is tonemapped and nowhere
/// before: the exposure is still metered from the rasterised frame, so the two
/// are shown alike and differ only in light, and nothing of the frame is
/// culled for the reference's sake, so no history is lost to having looked.
#[test]
fn the_path_traced_reference_is_shown_at_the_exposure_of_the_frame_it_replaces() {
    let frame = declare(FrameConfig {
        ray_tracing: true,
        ray_path_trace: true,
        gi_probes: 0,
        gi_gather: 0,
        ..reference_config(false, true)
    })
    .unwrap();
    let path = frame.ids.path.expect("the reference's images");
    assert_eq!(frame.ids.scene_color, path.mean);
    assert_ne!(frame.ids.metered_color, path.mean);
    assert!(frame.graph.culled().is_empty(), "{}", frame.graph);

    let plan = format!("{}", frame.graph);
    let reads = |pass: &str| {
        let from = plan
            .find(&format!(" pass {pass} ["))
            .unwrap_or_else(|| panic!("{pass} was not scheduled:\n{plan}"));
        let rest = &plan[from + 1..];
        rest[..rest.find(" pass ").unwrap_or(rest.len())].contains("     path_mean Sampled\n")
    };
    assert!(reads("tonemap"), "{plan}");
    assert!(!reads("luminance_histogram"), "{plan}");
    assert!(
        plan.contains("     ray_scene AccelerationStructureRead\n     taa_color Sampled\n"),
        "the reference must wait for the scene and for the frame it replaces:\n{plan}",
    );
}

/// The irradiance volumes' four passes run in the one order the cache
/// allows — the probes, from last frame's rays and cells, then this frame's
/// rays, the cache's list, and the cells shaded — and each waits for the last
/// on the device: the shading for the update's volumes, its dispatch for the
/// list's count. Every pass that lights a surface reads the volumes after
/// their update, and the frame is not split, since the shading reads the
/// scene's own textures.
#[test]
fn the_irradiance_volumes_are_updated_before_anything_lights_with_them() {
    let frame = declare(FrameConfig {
        ray_tracing: true,
        gi_probes: 16,
        gi_gather: 0,
        async_compute: true,
        ssr: true,
        ray_reflections: true,
        transparency: true,
        refraction: true,
        volumetric_fog: true,
        ..reference_config(false, true)
    })
    .unwrap();
    assert!(frame.ids.gi.is_some());
    assert_eq!(frame.graph.segments().len(), 1, "{}", frame.graph);
    assert!(frame.graph.culled().is_empty(), "{}", frame.graph);

    let order: Vec<&str> = frame
        .graph
        .order()
        .iter()
        .map(|&pass| frame.graph.pass_name(pass))
        .collect();
    let at = |name: &str| {
        order
            .iter()
            .position(|&pass| pass == name)
            .unwrap_or_else(|| panic!("{name} was not scheduled:\n{order:?}"))
    };
    assert!(at("ray_scene") < at("gi_trace"), "{order:?}");
    assert!(at("gi_update") < at("gi_trace"), "{order:?}");
    assert!(at("gi_trace") < at("gi_cache_compact"), "{order:?}");
    assert!(at("gi_cache_compact") < at("gi_cache_shade"), "{order:?}");
    for reader in [
        "forward",
        "oit_accumulate",
        "refraction_draw",
        "ssr_trace",
        "ssr_resolve",
        "fog_scatter",
    ] {
        assert!(at("gi_update") < at(reader), "{reader}: {order:?}");
    }

    let plan = format!("{}", frame.graph);
    assert!(
        plan.contains(
            "  ! gi_args src VertexShader|FragmentShader|ComputeShader/ShaderStorageRead|\
             ShaderStorageWrite dst DrawIndirect/IndirectCommandRead\n"
        ),
        "the shading's dispatch must wait for the count the compaction wrote:\n{plan}",
    );
    // The outlying rays' part of the bounce tile is the update's alone.
    assert_eq!(plan.matches("     gi_outlier ").count(), 1, "{plan}");
    assert!(plan.contains("     gi_outlier StorageWrite\n"), "{plan}");

    // Off, nothing of them is declared, and the frame is the one it was.
    let off = declare(FrameConfig {
        ray_tracing: true,
        ray_debug: true,
        ..reference_config(false, true)
    })
    .unwrap();
    assert!(off.ids.gi.is_none());
    assert!(!format!("{}", off.graph).contains("gi_"));
}

/// The final gather runs after the cache is shaded, whose light its rays read
/// and whose cells they claim, and before the forward pass that reads what it
/// leaves; its accumulation is a history, so the temporal pass reads one
/// allocation and writes the other, and the cache's shading reads last
/// frame's gather rays before this frame's are written. Blended and
/// refractive surfaces keep the volumes and never wait for it.
#[test]
fn the_final_gather_runs_between_the_cache_and_the_forward_pass() {
    use orrin_core::gfx::graph::Extent;
    let frame = declare(FrameConfig {
        ray_tracing: true,
        gi_probes: 16,
        gi_gather: 2,
        async_compute: true,
        transparency: true,
        refraction: true,
        ..reference_config(false, true)
    })
    .unwrap();
    assert!(frame.ids.gather.is_some(), "the gather was asked for");
    assert_eq!(frame.graph.segments().len(), 1, "{}", frame.graph);
    assert!(frame.graph.culled().is_empty(), "{}", frame.graph);

    let order: Vec<&str> = frame
        .graph
        .order()
        .iter()
        .map(|&pass| frame.graph.pass_name(pass))
        .collect();
    let at = |name: &str| {
        order
            .iter()
            .position(|&pass| pass == name)
            .unwrap_or_else(|| {
                panic!(
                    "{name} was not scheduled:
{order:?}"
                )
            })
    };
    let chain = [
        "geometry_prepass",
        "gi_gather",
        "gi_gather_temporal",
        "gi_gather_blur_x",
        "gi_gather_blur_y",
        "gi_gather_blur_wide_x",
        "gi_gather_blur_wide_y",
        "gi_gather_upscale",
        "forward",
    ];
    for pair in chain.windows(2) {
        assert!(at(pair[0]) < at(pair[1]), "{pair:?}: {order:?}");
    }
    assert!(at("gi_cache_shade") < at("gi_gather"), "{order:?}");
    assert!(at("gi_gather") < at("taa_resolve"), "{order:?}");

    let desc = image_desc(&frame.graph, "gi_gather_raw").unwrap();
    assert_eq!(desc.extent, Extent::RenderDiv(2));
    assert_eq!(desc.array_layers, Some(4));
    let desc = image_desc(&frame.graph, "gi_gather_irradiance").unwrap();
    assert_eq!(desc.extent, Extent::Render);
    assert_eq!(desc.array_layers, Some(3));

    let plan = format!("{}", frame.graph);
    let reads = |pass: &str, line: &str| {
        let from = plan.find(&format!(" pass {pass} [")).unwrap_or_else(|| {
            panic!(
                "{pass} was not scheduled:
{plan}"
            )
        });
        let rest = &plan[from + 1..];
        rest[..rest.find(" pass ").unwrap_or(rest.len())].contains(line)
    };
    assert!(
        reads(
            "forward",
            "     gi_gather_irradiance Sampled
"
        ),
        "{plan}"
    );
    assert!(!reads("gi_gather", "taa_history"), "{plan}");
    assert!(
        reads(
            "gi_gather_temporal",
            "     gi_gather_history Sampled
"
        ),
        "{plan}"
    );
    assert!(
        reads(
            "gi_gather_temporal",
            "     gi_gather_accumulated StorageWrite
"
        ),
        "{plan}"
    );
    for pass in ["oit_accumulate", "refraction_draw"] {
        assert!(!reads(pass, "gi_gather"), "{pass}: {plan}");
    }

    // Off, nothing of it is declared, and the volumes' frame is the one it
    // was.
    let off = declare(FrameConfig {
        ray_tracing: true,
        gi_probes: 16,
        gi_gather: 0,
        ..reference_config(false, true)
    })
    .unwrap();
    assert!(off.ids.gather.is_none());
    assert!(!format!("{}", off.graph).contains("gi_gather"));
}

/// The fog's traced light reads the cache after it is shaded and after the
/// gather has claimed its cells, and the froxels read it after it is traced.
/// Without the volumes it is not declared, and the fog is the frame it was.
#[test]
fn the_fogs_traced_light_runs_between_the_cache_and_the_froxels() {
    let frame = declare(FrameConfig {
        ray_tracing: true,
        gi_probes: 16,
        gi_gather: 1,
        volumetric_fog: true,
        ..reference_config(false, true)
    })
    .unwrap();
    let light = frame
        .ids
        .fog
        .and_then(|fog| fog.light)
        .expect("the volumes are live, so the fog traces its light");
    assert!(frame.graph.culled().is_empty(), "{}", frame.graph);
    let order: Vec<&str> = frame
        .graph
        .order()
        .iter()
        .map(|&pass| frame.graph.pass_name(pass))
        .collect();
    let at = |name: &str| {
        order
            .iter()
            .position(|&pass| pass == name)
            .unwrap_or_else(|| panic!("{name} was not scheduled:\n{order:?}"))
    };
    assert!(at("gi_cache_shade") < at("fog_light"), "{order:?}");
    assert!(at("gi_gather") < at("fog_light"), "{order:?}");
    assert!(at("fog_light") < at("fog_scatter"), "{order:?}");
    assert_eq!(frame.graph.resource_name(light), "fog_light");
    let state = frame
        .ids
        .fog
        .and_then(|fog| fog.light_state)
        .expect("a traced light keeps its rays' disagreement");
    assert_eq!(frame.graph.resource_name(state), "fog_light_state");
    let plan = format!("{}", frame.graph);
    assert_eq!(
        plan.matches("     fog_light_state ").count(),
        1,
        "only the traced light touches its state: {plan}"
    );

    let off = declare(FrameConfig {
        volumetric_fog: true,
        ..reference_config(false, true)
    })
    .unwrap();
    let ids = off.ids.fog.expect("the fog was asked for");
    assert!(ids.light.is_none() && ids.light_state.is_none());
    assert!(!format!("{}", off.graph).contains("fog_light"));
}

/// A device that cannot trace, or a frame in which nothing does, declares
/// neither build: the structures cost a frame that traces nothing as much as
/// one that does.
#[test]
fn a_frame_that_traces_nothing_builds_no_acceleration_structure() {
    let frame = declare(reference_config(false, true)).unwrap();
    assert!(frame.ids.ray.is_none());
    let plan = format!("{}", frame.graph);
    assert!(!plan.contains("ray_"), "{plan}");
}

/// Occlusion culling reads a depth pyramid the frame has not built yet, and the
/// whole of its soundness is that this is deliberate: the pyramid the cull
/// samples is the *previous* frame's, because the one over this frame's depth
/// cannot exist until after the passes whose contents the cull decides.
///
/// So the two are separate resources, ping-ponged by the pass that owns them,
/// and the plan has to show it — the build after the cull, and the image the
/// cull samples never written inside the frame at all. Declared as one resource
/// it would be a write-after-read, which this compiler makes impossible by
/// ordering every reader after every writer: `compile` would put the cull after
/// the build, the build after the prepass, and the prepass after the cull, and
/// report the cycle.
#[test]
fn the_occlusion_pyramid_the_cull_reads_is_not_the_one_the_frame_builds() {
    let frame = declare(FrameConfig {
        occlusion_culling: true,
        wireframe: None,
        material_preview: false,
        screenshot: None,
        ray_tracing: false,
        ray_debug: false,
        ray_reflections: false,
        ray_path_trace: false,
        gi_probes: 0,
        gi_gather: 0,
        ..occlusion_base()
    })
    .unwrap();

    let order: Vec<&str> = frame
        .graph
        .order()
        .iter()
        .map(|&pass| frame.graph.pass_name(pass))
        .collect();
    let at = |name: &str| {
        order
            .iter()
            .position(|&pass| pass == name)
            .unwrap_or_else(|| panic!("{name} was not scheduled:\n{order:?}"))
    };

    // Last frame's pyramid, so the cull does not wait for anything this frame
    // rasterises.
    assert!(at("cull") < at("occlusion_hiz"), "{order:?}");
    // And this frame's is reduced from the depth once that depth is complete.
    assert!(at("geometry_prepass") < at("occlusion_hiz"), "{order:?}");

    let plan = format!("{}", frame.graph);
    // Read by the cull and by nothing else, and — the part that matters —
    // written by nothing. A frame that wrote it would be overwriting the
    // pyramid it is in the middle of reading.
    assert_eq!(
        plan.matches("occlusion_history Sampled\n").count(),
        1,
        "the cull must be the only reader of last frame's pyramid:\n{plan}",
    );
    assert_eq!(
        plan.matches("occlusion_history StorageWrite\n").count(),
        0,
        "last frame's pyramid must not be written this frame:\n{plan}",
    );
    assert_eq!(
        plan.matches("occlusion_hiz StorageWrite\n").count(),
        1,
        "the build must be the only writer of this frame's pyramid:\n{plan}",
    );
}

/// Switching the test off declares neither the build nor the read, rather than
/// building a pyramid nothing samples. The flag is structural, and this is what
/// that word buys.
#[test]
fn a_frame_without_occlusion_culling_builds_no_pyramid() {
    let frame = declare(occlusion_base()).unwrap();

    let plan = format!("{}", frame.graph);
    assert!(!plan.contains("occlusion"), "{plan}");
}

/// The pyramid is reduced from the geometry prepass's depth, so a frame that
/// asks for the test needs that pass whatever else it has switched off — the
/// same claim SSAO, TAA and reflections each make on it.
#[test]
fn occlusion_culling_keeps_the_prepass_alive_on_its_own() {
    let frame = declare(FrameConfig {
        msaa: true,
        ssao: false,
        taa: false,
        transparency: false,
        auto_exposure: false,
        occlusion_culling: true,
        wireframe: None,
        material_preview: false,
        screenshot: None,
        ray_tracing: false,
        ray_debug: false,
        ray_reflections: false,
        ray_path_trace: false,
        gi_probes: 0,
        gi_gather: 0,
        ..occlusion_base()
    })
    .unwrap();

    let order: Vec<&str> = frame
        .graph
        .order()
        .iter()
        .map(|&pass| frame.graph.pass_name(pass))
        .collect();
    assert!(order.contains(&"geometry_prepass"), "{order:?}");
    assert!(order.contains(&"occlusion_hiz"), "{order:?}");
}

/// The frame the three tests above vary one field of.
fn occlusion_base() -> FrameConfig {
    FrameConfig {
        skinning: false,
        color_format: COLOR_FORMAT,
        msaa: false,
        ssao: true,
        ssao_half_res: false,
        contact_shadows: false,
        ssr: false,
        subsurface: false,
        transparency: true,
        refraction: false,
        taa: true,
        auto_exposure: true,
        motion_blur: false,
        dof: false,
        volumetric_fog: false,
        bloom_mips: BLOOM_MIPS,
        overlay: true,
        outline: true,
        gizmo: true,
        ui: false,
        presents: true,
        shadow_atlas: 4096,
        async_compute: false,
        occlusion_culling: false,
        wireframe: None,
        material_preview: false,
        screenshot: None,
        ray_tracing: false,
        ray_debug: false,
        ray_reflections: false,
        ray_path_trace: false,
        gi_probes: 0,
        gi_gather: 0,
        upscaling: Upscaling::Native,
        vendor_resolve: false,
        deferred: false,
        sun_shadow_mask: false,
        decals: false,
        decal_materials: false,
        deferred_prepass: false,
        deferred_flagged: false,
        detail_depth: false,
        deferred_msaa: false,
        smaa: false,
        smaa_temporal: false,
    }
}

/// A frame that renders below its output, with every pass that can read across
/// the two extents: the whole optical chain, the blended queues, the froxels,
/// and the editor's wireframe and screenshot over it.
fn upscaled_config(upscaling: Upscaling) -> FrameConfig {
    FrameConfig {
        ssr: true,
        subsurface: true,
        transparency: true,
        refraction: true,
        volumetric_fog: true,
        motion_blur: true,
        dof: true,
        contact_shadows: true,
        overlay: true,
        outline: true,
        gizmo: true,
        wireframe: Some(Wireframe::OverShaded),
        screenshot: Some(ShotView::Editor),
        shadow_atlas: 2048,
        upscaling,
        ..reference_config(false, true)
    }
}

/// The two extents meet at the temporal resolve and nowhere else. A pass that
/// writes at the output extent reads nothing at the render extent but what the
/// resolve reads, or the prepass's depth and motion under its own pixel; a pass
/// that writes at the render extent reads nothing at the output's. An image
/// declared at the wrong one is a scene pass paying the output's cost, or a post
/// pass reading a fraction of the frame as though it were all of it.
#[test]
fn an_upscaled_frame_meets_its_two_extents_at_the_resolve() {
    use orrin_core::gfx::graph::Extent;
    let graph = declare(upscaled_config(Upscaling::Performance))
        .unwrap()
        .graph;
    assert!(graph.upscaled());
    let at_output = |id| {
        let desc = image_desc(&graph, graph.resource_name(id))?;
        Some(matches!(desc.extent, Extent::Output | Extent::OutputDiv(_)))
    };
    assert_eq!(
        at_output(
            graph
                .imported_images()
                .find(|(id, _)| graph.resource_name(*id) == "swapchain_color")
                .unwrap()
                .0
        ),
        Some(true)
    );
    let mut resolves = 0;
    for &pass in graph.order() {
        let name = graph.pass_name(pass);
        let accesses = graph.accesses(pass);
        let writes = |output: bool| {
            accesses
                .iter()
                .any(|&(id, access)| access.is_write() && at_output(id) == Some(output))
        };
        let reads = |output: bool| {
            accesses
                .iter()
                .filter(move |&&(id, access)| !access.is_write() && at_output(id) == Some(output))
                .map(|&(id, _)| graph.resource_name(id))
        };
        if writes(true) {
            for read in reads(false) {
                if name == "taa_resolve" {
                    continue;
                }
                assert!(
                    ["prepass_depth", "prepass_velocity"].contains(&read),
                    "`{name}` writes at the output extent and reads `{read}` at the render extent",
                );
            }
        }
        if writes(false) {
            let read: Vec<_> = reads(true).collect();
            assert!(
                read.is_empty(),
                "`{name}` writes at the render extent and reads {read:?} at the output extent",
            );
        }
        resolves += usize::from(name == "taa_resolve" && writes(true) && reads(false).count() > 0);
    }
    assert_eq!(
        resolves, 1,
        "the resolve is where the frame crosses to the output extent"
    );
}

/// A vendor's upscaler is handed the resolve's inputs in the layout its
/// states name and writes an output-extent image it is handed as storage,
/// and that is the whole node: the engine's history is not declared, so it is
/// neither allocated nor transitioned. Its own images belong to the queue
/// family it ran on first, so the frame stays on one queue.
#[test]
fn a_vendor_resolve_reads_the_resolves_inputs_and_keeps_no_history_of_the_engines() {
    use orrin_core::gfx::graph::{Access, Extent};
    let frame = declare(FrameConfig {
        vendor_resolve: true,
        async_compute: true,
        ..upscaled_config(Upscaling::Quality)
    })
    .unwrap();
    let graph = &frame.graph;
    let resolve = *graph
        .order()
        .iter()
        .find(|&&pass| graph.pass_name(pass) == "taa_resolve")
        .expect("the frame resolves");
    let mut declared: Vec<_> = graph
        .accesses(resolve)
        .iter()
        .map(|&(id, access)| (graph.resource_name(id), access))
        .collect();
    declared.sort_by_key(|&(name, _)| name);
    assert_eq!(
        declared,
        [
            ("prepass_depth", Access::Sampled),
            ("prepass_velocity", Access::Sampled),
            ("reactive_mask", Access::Sampled),
            ("refraction_color", Access::Sampled),
            ("taa_color", Access::StorageWrite),
            ("upscaler_exposure_history", Access::Sampled),
        ]
    );
    assert_eq!(
        image_desc(graph, "taa_color").map(|desc| desc.extent),
        Some(Extent::Output)
    );
    assert!(
        graph
            .transient_images()
            .any(|(id, _)| graph.resource_name(id) == "taa_color"),
        "the output is the frame's own, not an import"
    );
    assert!(image_desc(graph, "taa_history").is_none());
    assert_eq!(graph.segments().len(), 1, "{:?}", graph.segments());
    assert!(frame.ids.taa.is_none());
}

/// A vendor resolve is told how much of each pixel the blended queues drew,
/// from what each of the two composites present blended by, at the render
/// extent and before the resolve reads it; a frame with neither queue, or
/// one the engine resolves, draws no mask.
#[test]
fn the_reactive_mask_is_drawn_from_whichever_blended_queues_the_frame_has() {
    use orrin_core::gfx::graph::{Access, Extent};
    let frame = |transparency, refraction, vendor_resolve| {
        declare(FrameConfig {
            transparency,
            refraction,
            vendor_resolve,
            ..upscaled_config(Upscaling::Quality)
        })
        .unwrap()
    };
    for (transparency, refraction) in [(true, false), (false, true), (true, true)] {
        let frame = frame(transparency, refraction, true);
        let graph = &frame.graph;
        let slot = |name: &str| {
            graph
                .order()
                .iter()
                .position(|&pass| graph.pass_name(pass) == name)
                .unwrap_or_else(|| panic!("the frame has no {name}"))
        };
        let mask = graph.order()[slot("reactive_mask")];
        let mut declared: Vec<_> = graph
            .accesses(mask)
            .iter()
            .map(|&(id, access)| (graph.resource_name(id), access))
            .collect();
        declared.sort_by_key(|&(name, _)| name);
        let mut expected = vec![("reactive_mask", Access::ColorAttachment)];
        if refraction {
            expected.push(("refraction_accum", Access::Sampled));
            assert!(slot("refraction_draw") < slot("reactive_mask"));
        }
        if transparency {
            expected.push(("oit_reveal", Access::Sampled));
            assert!(slot("oit_accumulate") < slot("reactive_mask"));
        }
        expected.sort_by_key(|&(name, _)| name);
        assert_eq!(declared, expected, "{transparency} {refraction}");
        let resolve = graph.order()[slot("taa_resolve")];
        assert!(
            graph
                .accesses(resolve)
                .iter()
                .any(|&(id, access)| graph.resource_name(id) == "reactive_mask"
                    && access == Access::Sampled)
        );
        assert_eq!(
            image_desc(graph, "reactive_mask").map(|desc| (desc.extent, desc.format)),
            Some((Extent::Render, orrin_core::gfx::format::Format::R8Unorm))
        );
    }
    for frame in [frame(false, false, true), frame(true, true, false)] {
        assert!(image_desc(&frame.graph, "reactive_mask").is_none());
    }
}

/// The exposure a vendor resolve reads is last frame's, copied after that
/// frame's metering into the other image of a pair: so the copy follows the
/// metering, writes the image the resolve does not read, and leaves it in the
/// layout the resolve reads it in next frame. A frame the engine resolves
/// carries neither the copy nor the pair.
#[test]
fn a_vendor_resolve_reads_the_exposure_the_last_frame_copied_after_its_metering() {
    use orrin_core::gfx::graph::{Access, Extent, ImageLayout};
    let vendor = |on| {
        declare(FrameConfig {
            vendor_resolve: on,
            async_compute: true,
            ..upscaled_config(Upscaling::Quality)
        })
        .unwrap()
    };
    let frame = vendor(true);
    let graph = &frame.graph;
    let slot = |name: &str| {
        graph
            .order()
            .iter()
            .position(|&pass| graph.pass_name(pass) == name)
            .unwrap_or_else(|| panic!("the frame has no {name}"))
    };
    let copy = graph.order()[slot("upscaler_exposure")];
    let declared: Vec<_> = graph
        .accesses(copy)
        .iter()
        .map(|&(id, access)| (graph.resource_name(id), access))
        .collect();
    assert_eq!(
        declared,
        [
            ("exposure", Access::StorageRead),
            ("upscaler_exposure", Access::StorageWrite),
        ]
    );
    assert!(slot("luminance_average") < slot("upscaler_exposure"));
    for name in ["upscaler_exposure", "upscaler_exposure_history"] {
        assert!(
            graph
                .imported_images()
                .any(|(id, desc)| graph.resource_name(id) == name
                    && desc.extent == Extent::Fixed([1, 1])),
            "{name} is a 1x1 import, carried across the frame boundary"
        );
    }
    let closing: Vec<_> = graph
        .final_barriers()
        .iter()
        .filter(|barrier| {
            graph
                .resource_name(barrier.resource)
                .starts_with("upscaler_exposure")
        })
        .map(|barrier| (graph.resource_name(barrier.resource), barrier.new_layout))
        .collect();
    assert_eq!(
        closing,
        [("upscaler_exposure", ImageLayout::ShaderReadOnlyOptimal)],
        "the written image ends the frame where the next one reads it, the read one where it began"
    );

    let engine = vendor(false);
    let named = |name: &str| {
        (0..engine.graph.order().len()).any(|slot| {
            engine
                .graph
                .accesses(engine.graph.order()[slot])
                .iter()
                .any(|&(id, _)| engine.graph.resource_name(id).starts_with(name))
        })
    };
    assert!(!named("upscaler_exposure"));
    assert!(
        !engine
            .graph
            .order()
            .iter()
            .any(|&pass| engine.graph.pass_name(pass) == "upscaler_exposure")
    );
}

/// Upscaled, a render-extent and an output-extent image are different sizes,
/// so none may share an allocation; at native they are one size, and the frame
/// keeps the sharing it had. Both halves are what a wrong fold would break: the
/// first as two images of different sizes in one block, the second as a native
/// frame quietly needing more memory than it did.
#[test]
fn only_a_native_frame_shares_memory_across_the_two_extents() {
    use orrin_core::gfx::graph::Extent;
    let crosses = |upscaling| {
        let graph = declare(upscaled_config(upscaling)).unwrap().graph;
        graph.alias_groups().iter().any(|group| {
            let output = |id| {
                let desc = image_desc(&graph, graph.resource_name(id)).unwrap();
                matches!(desc.extent, Extent::Output | Extent::OutputDiv(_))
            };
            group.iter().any(|&id| output(id)) && group.iter().any(|&id| !output(id))
        })
    };
    assert!(crosses(Upscaling::Native));
    for upscaling in [
        Upscaling::Quality,
        Upscaling::Balanced,
        Upscaling::Performance,
        Upscaling::UltraPerformance,
    ] {
        assert!(
            !crosses(upscaling),
            "{upscaling:?} shares memory across the extents"
        );
    }
}

/// The whole safety condition for sharing an allocation, asserted over every
/// configuration the frame has: two images that share memory are never wanted at
/// the same time.
///
/// A violation is not a wrong pixel somewhere, it is one pass overwriting
/// another's target — so this is checked as a property of all 28 frames rather
/// than as a case, and from the lifetimes the compiler derived rather than from
/// the ones a reader would expect the post chain to have.
#[test]
fn nothing_shares_memory_with_something_still_alive() {
    for (label, config) in configs() {
        let graph = declare(config).unwrap().graph;
        for group in graph.alias_groups() {
            for pair in group.windows(2) {
                let (before, after) = (
                    graph.lifetime(pair[0]).unwrap(),
                    graph.lifetime(pair[1]).unwrap(),
                );
                assert!(
                    before.end <= after.start,
                    "{label}: {} is still live at {:?} when {} takes its memory at {:?}",
                    graph.resource_name(pair[0]),
                    before,
                    graph.resource_name(pair[1]),
                    after,
                );
            }
        }
    }
}

/// The other half of that condition, and the one a `Device` would otherwise have
/// to be asked about: images share a block only when they would have been
/// allocated identically, so the block one of them fits is the block all of them
/// fit.
#[test]
fn everything_sharing_a_block_would_have_been_allocated_alike() {
    for (label, config) in configs() {
        let graph = declare(config).unwrap().graph;
        let image = |id| {
            graph
                .transient_images()
                .find(|(other, _)| *other == id)
                .unwrap_or_else(|| panic!("{label}: an aliased resource is a transient image"))
                .1
        };
        // As the frame sizes them: a render-extent and an output-extent image
        // are one size in a frame that does not upscale.
        let sized = |desc: ImageDesc| ImageDesc {
            extent: desc.extent.folded(graph.upscaled()),
            ..desc
        };
        for group in graph.alias_groups() {
            let first = image(group[0]);
            for &member in &group[1..] {
                let member_image = image(member);
                assert_eq!(
                    (sized(first.desc), first.usage, first.concurrent),
                    (
                        sized(member_image.desc),
                        member_image.usage,
                        member_image.concurrent
                    ),
                    "{label}: {} and {} share a block without sharing a shape",
                    graph.resource_name(group[0]),
                    graph.resource_name(member),
                );
                // Lazily-allocated memory is a different memory type, and on the
                // tiler it exists for it is no allocation at all.
                assert!(!member_image.memoryless, "{label}: memoryless and aliased");
            }
        }
    }
}

/// What the frame actually gets out of it, pinned so the feature cannot quietly
/// become a no-op — a shape change upstream that stopped two stages matching
/// would show up here as nothing shared, and nowhere else.
///
/// The count rather than the arrangement, because which stage inherits which
/// target is the greedy fit's business and reshuffles legitimately whenever a
/// pass moves. How many allocations the frame ends up needing is the thing the
/// item was asked for, so it is the thing asserted.
#[test]
fn the_post_chain_hands_its_targets_down() {
    let (label, config) = configs()
        .into_iter()
        .find(|(label, _)| *label == "editor frame, async compute with every optical stage")
        .expect("the every-stage configuration is what shows the sharing off");
    let graph = declare(config).unwrap().graph;
    let groups: Vec<Vec<&str>> = graph
        .alias_groups()
        .iter()
        .map(|group| group.iter().map(|&id| graph.resource_name(id)).collect())
        .collect();
    let shared: usize = groups.iter().map(|group| group.len()).sum();
    let saved = shared - groups.len();
    assert!(
        saved >= 5,
        "{label}: sharing saved {saved} allocations out of {} transients: {groups:?}",
        graph.transient_images().count(),
    );
}

/// The block of the plan describing pass `name`: its header line and every
/// access and barrier under it.
fn pass_block(plan: &str, name: &str) -> String {
    let header = format!(" pass {name} [");
    let start = plan
        .find(&header)
        .unwrap_or_else(|| panic!("{name} is not in the plan:\n{plan}"));
    let rest = &plan[start + header.len()..];
    // The next pass's header, or the frame's closing barriers after the last.
    let next = [" pass ", "-- end of frame"]
        .into_iter()
        .filter_map(|marker| rest.find(marker))
        .min();
    let end = next.map_or(rest.len(), |at| {
        // Back up to the start of the next header's line.
        rest[..at].rfind('\n').map_or(at, |line| line + 1)
    });
    format!("{}{}", &plan[start..start + header.len()], &rest[..end])
}

/// The wireframe is the editor's: drawn onto the tonemapped frame and under
/// everything else drawn there — the game's UI, the outline and the handles
/// all stay on top of it. Over the shaded frame it hides the edges the scene
/// covers by testing the prepass depth, which it may only read; alone it
/// draws every edge and needs no depth. Plain shaded declares no node.
#[test]
fn the_wireframe_draws_after_the_tonemap_and_reads_the_depth_it_hides_edges_with() {
    let config = |wireframe| FrameConfig {
        overlay: true,
        outline: true,
        gizmo: true,
        ui: true,
        wireframe,
        ..reference_config(false, true)
    };

    let over = declare(config(Some(Wireframe::OverShaded))).unwrap();
    let order: Vec<&str> = over
        .graph
        .order()
        .iter()
        .map(|&id| over.graph.pass_name(id))
        .collect();
    let at = |name: &str| {
        order
            .iter()
            .position(|&pass| pass == name)
            .unwrap_or_else(|| panic!("{name} is not in the frame: {order:?}"))
    };
    assert!(at("tonemap") < at("wireframe"), "{order:?}");
    for later in ["ui", "outline", "gizmo"] {
        assert!(
            at("wireframe") < at(later),
            "{later} drew under the wireframe: {order:?}"
        );
    }
    let plan = format!("{}", over.graph);
    let block = pass_block(&plan, "wireframe");
    assert!(
        block.contains("prepass_depth DepthAttachmentRead"),
        "{block}"
    );
    assert!(block.contains("swapchain_color ColorAttachment"), "{block}");
    assert_eq!(
        plan.matches("prepass_depth DepthAttachment\n").count(),
        1,
        "the geometry prepass must remain the only writer of the depth:\n{plan}",
    );

    let alone = declare(config(Some(Wireframe::Alone))).unwrap();
    let block = pass_block(&format!("{}", alone.graph), "wireframe");
    assert!(!block.contains("prepass_depth"), "{block}");

    let shaded = declare(config(None)).unwrap();
    assert!(!format!("{}", shaded.graph).contains(" pass wireframe ["));
}

/// An offscreen frame handed the editor's overlay frame — which is how a
/// capture asks for the wireframe — draws the mark and still names no
/// `PresentSrc`, which an offscreen device was never asked to support.
#[test]
fn an_offscreen_frame_with_the_editor_overlay_draws_the_wireframe_and_presents_nothing() {
    let frame = declare(FrameConfig {
        overlay: true,
        wireframe: Some(Wireframe::OverShaded),
        ..reference_config(false, false)
    })
    .unwrap();
    let plan = format!("{}", frame.graph);

    assert!(plan.contains(" pass wireframe ["), "{plan}");
    assert!(!plan.contains("PresentSrc"), "{plan}");
}

/// The inspector's material sphere is drawn into targets of its own, at a size
/// of its own, and touches nothing the scene draws with — so switching it on
/// cannot reorder, re-barrier or resize anything in the frame around it. Its
/// result is an import read back after the frame, so the frame has to leave it
/// where the readback expects it; with nothing to redraw it is not in the graph
/// at all.
#[test]
fn the_material_preview_is_drawn_apart_from_the_scene_and_left_sampled() {
    use orrin_core::gfx::graph::Extent;
    use orrin_core::gfx::vulkan::material_preview;

    let config = |material_preview| FrameConfig {
        overlay: true,
        material_preview,
        ..reference_config(false, true)
    };

    let off = declare(config(false)).unwrap();
    let on = declare(config(true)).unwrap();
    let names = |frame: &orrin_core::gfx::vulkan::frame::Frame| -> Vec<&'static str> {
        frame
            .graph
            .order()
            .iter()
            .map(|&id| frame.graph.pass_name(id))
            .collect()
    };
    let (off_order, on_order) = (names(&off), names(&on));
    assert!(
        !off_order
            .iter()
            .any(|pass| pass.starts_with("material_preview")),
        "{off_order:?}"
    );
    assert!(on.graph.culled().is_empty(), "{:?}", on.graph.culled());
    let at = |name: &str| {
        on_order
            .iter()
            .position(|&pass| pass == name)
            .unwrap_or_else(|| panic!("{name} is not in the frame: {on_order:?}"))
    };
    assert!(at("material_preview") < at("material_preview_resolve"));

    let scene: Vec<&str> = on_order
        .iter()
        .copied()
        .filter(|pass| !pass.starts_with("material_preview"))
        .collect();
    assert_eq!(scene, off_order, "the preview moved the scene's passes");

    let plan = format!("{}", on.graph);
    for pass in ["material_preview", "material_preview_resolve"] {
        let block = pass_block(&plan, pass);
        for line in block.lines().skip(1) {
            let resource = line
                .trim_start()
                .trim_start_matches("! ")
                .split_whitespace()
                .next()
                .unwrap_or_default();
            assert!(
                resource.starts_with("material_preview"),
                "{pass} touches the scene's {resource}:\n{block}"
            );
        }
    }

    let closing: Vec<String> = on
        .graph
        .final_barriers()
        .iter()
        .filter(|barrier| on.graph.resource_name(barrier.resource) == "material_preview")
        .map(|barrier| format!("{barrier:?}"))
        .collect();
    assert!(
        closing.iter().any(|b| b.contains("ShaderReadOnlyOptimal")),
        "the preview is read back from sampled after the frame: {closing:?}"
    );

    let output = image_desc(&on.graph, "material_preview").expect("the preview is an import");
    assert_eq!(output.format, material_preview::OUTPUT_FORMAT);
    assert_eq!(output.extent, Extent::Fixed([material_preview::SIZE; 2]));
    let shaded = image_desc(&on.graph, "material_preview_hdr").expect("a target of its own");
    assert_eq!(
        shaded.extent,
        Extent::Fixed([material_preview::SIZE * material_preview::SUPERSAMPLE; 2])
    );
}
