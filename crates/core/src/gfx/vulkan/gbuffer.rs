//! The deferred path's geometry: the basepass that rasterises every opaque
//! surface into the G-buffer, and the resolve that hands the rest of the frame
//! the geometry prepass it expects.
//!
//! **The layout** is the Threat Interactive draft's, which the deferred path
//! follows wherever it and this engine's own habits disagree. One sample in this
//! milestone; `shaders/gbuffer.glsl` is the packing, once, for every pass that
//! writes or reads it.
//!
//! | target | format | holds |
//! |---|---|---|
//! | `gbuffer_depth` | D32 float + S8 | the resolve's copy of the basepass's reversed depth (`gfx::depth`), for the passes that test the stencil beside it; the stencil is cleared to zero there, carries the shading model in its high nibble once `deferred_stencil` has run, and in its low one the sun's mark and then a light volume's count while `deferred_lighting` draws |
//! | `gbuffer_velocity` | RGBA16 float | `rg` the prepass's UV-space motion, `ba` reserved |
//! | `gbuffer_normal` | RGB10A2 | `rgb` the view-space normal in the prepass's own encoding, `a` the object's first two light channels |
//! | `gbuffer_albedo` | RGBA8 sRGB | `rgb` albedo after decals, `a` perceptual roughness |
//! | `gbuffer_surface` | RGBA16 uint | `r` the BRDF id, `g` a 12-bit depth bias under the 4-bit shading model, `b` metallic over reflectance at 8 bits each, `a` the roughness widened for specular antialiasing |
//! | `gbuffer_emissive` | RGBA16 float | `rgb` emitted radiance in the units the forward pass adds it in, `a` the subsurface radius in metres |
//! | `gbuffer_dual_normal` | RGB10A2 | `rgb` the model's second view-space direction in the normal's encoding — the clear coat's own normal, or the tangent an anisotropic highlight stretches along — and the zero vector for the other models; `a` the subsurface mask |
//!
//! The formats are the draft's except the surface target's, which it leaves
//! open: unsigned integers, because every field in it is an index or a packed
//! bit field that a filter or a blend could only corrupt. The **BRDF id** is the
//! material's row in the material table, so lighting reads every per-material
//! constant — the lobes' colours and strengths, the scattering tint — from the
//! table rather than from more G-buffer bits, and a 16-bit row is why the table
//! refuses a material it has no row for. The emissive target is radiance rather
//! than a factor so deferred lighting can add diffuse light into it in place,
//! and its alpha is the radius the subsurface diffusion masks by.
//!
//! **The second normal** is the draft's "dual normal and skin mask". It is
//! where a per-pixel *direction* reaches lighting: the basepass reads the
//! coat's normal map, or the anisotropy direction map, exactly as
//! `read_surface` does, and stores what it resolves. The coat's normal is a
//! surface of its own even with no map, since it is the interpolated normal
//! where the base's is normal-mapped and decalled. The mask is two bits for
//! the draft's skin; nothing reads it yet, because the radius above is
//! already the diffusion's mask. Six colour targets are 36 bytes a pixel,
//! within the eight attachments Vulkan and Metal offer and the 64 bytes an
//! Apple GPU's tile memory holds per pixel.
//!
//! **The basepass** draws what the prepass would: the same vertex shader (with
//! the light channels passed on), the same surface reading, the same decals,
//! the same unmasked-then-masked draws of the cull's commands, through the
//! prepass's pipeline layout so the descriptor sets the renderer already builds
//! for the prepass bind to it unchanged. A surface shader draws here through a
//! twin of its own ([`Twin::Basepass`]), which binds the prepass twins' set 5.
//!
//! **The resolve** exists because the rest of the frame was written against the
//! prepass, and it is cheaper to hand that over than to teach every reader a
//! second source. Two of the prepass's four images are the G-buffer's own:
//! normal and motion are read by sampling `rgb` and `rg`, so the wider formats
//! read the same values at better precision, and the frame names those
//! G-buffer images in their place. The other two cannot be: the depth is
//! attached by the transparency and refraction passes, which need the D32
//! format their pipelines were built for, and the material target is `f0`,
//! which nothing here stores. So the basepass draws into the prepass's own
//! depth, and a full-screen draw writes the material target and copies that
//! depth into the G-buffer's depth-stencil target through `gl_FragDepth`, to
//! the bit. The copy runs that way round because the stencil beside it is
//! written after the resolve, by each light's volume (`vulkan::deferred`), and
//! the render graph orders every read of an image after every write to it: a
//! depth the resolve sampled could take no stencil written later.
//!
//! Built on the first frame that asks for the deferred path, so a session that
//! never does compiles none of it.

use crate::gfx::format::{Format, SampleCount};
use crate::gfx::rhi::{
    BindGroupId, Binding, BindingResource, Blend, BufferId, ColorWrites, CullMode, DepthCompare,
    DepthTest, Device, Encoder, GraphicsPipelineDesc, PipelineId, TextureViewId, Topology,
    Viewport,
};
use crate::gfx::shaders::ShaderId;
use crate::gfx::{PositionVertex, SurfaceVertex};

use super::cull::{Draws, Surface};
use super::prepass::{GeometryPrepass, MATERIAL_FORMAT};
use super::surface::{Surfaces, Twin};
use super::swapchain::DEPTH_FORMAT as PREPASS_DEPTH_FORMAT;

pub(super) const DEPTH_FORMAT: Format = Format::D32FloatS8;
pub(super) const VELOCITY_FORMAT: Format = Format::Rgba16Float;
pub(super) const NORMAL_FORMAT: Format = Format::Rgb10A2Unorm;
pub(super) const ALBEDO_FORMAT: Format = Format::Rgba8Srgb;
pub(super) const SURFACE_FORMAT: Format = Format::Rgba16Uint;
pub(super) const EMISSIVE_FORMAT: Format = Format::Rgba16Float;
pub(super) const DUAL_NORMAL_FORMAT: Format = Format::Rgb10A2Unorm;

/// In the order `gbuffer.frag` declares its outputs.
const COLOR_FORMATS: [Format; 6] = [
    VELOCITY_FORMAT,
    NORMAL_FORMAT,
    ALBEDO_FORMAT,
    SURFACE_FORMAT,
    EMISSIVE_FORMAT,
    DUAL_NORMAL_FORMAT,
];

/// The sets the prepass's layout holds, which a twin lifts before its own.
const PREPASS_SETS: u32 = 4;

/// The basepass pipeline, built-in or a surface shader's twin of it.
fn pipeline_desc(
    fragment: crate::gfx::rhi::ShaderRef,
    cull: CullMode,
) -> GraphicsPipelineDesc<'static> {
    GraphicsPipelineDesc {
        vertex: ShaderId::GbufferVert.into(),
        fragment,
        color_formats: &COLOR_FORMATS,
        depth_format: Some(PREPASS_DEPTH_FORMAT),
        vertex_streams: &[PositionVertex::STREAM, SurfaceVertex::STREAM],
        cull,
        depth_test: Some(DepthTest {
            write: true,
            compare: crate::gfx::depth::NEARER,
        }),
        stencil: None,
        partial_texture_set: Some(PREPASS_SETS - 1),
        dynamic_depth_bias: false,
        samples: SampleCount::Sample1,
        alpha_to_coverage: false,
        immutable_samplers: &[],
        blend: Blend::None,
        topology: Topology::Triangles,
        color_writes: ColorWrites::All,
        attachment_blends: &[],
        layout_from: None,
        layout_prefix_from: None,
    }
}

pub(super) struct GbufferPass {
    pipeline: PipelineId,
    /// Two-sided with a cut, for the reason the prepass has its own pair.
    masked_pipeline: PipelineId,
    resolve: PipelineId,
}

impl GbufferPass {
    pub fn new(device: &Device, prepass: &GeometryPrepass) -> Self {
        let pipeline = |fragment: ShaderId, cull| {
            device.create_graphics_pipeline(&GraphicsPipelineDesc {
                layout_from: Some(prepass.layout_source()),
                ..pipeline_desc(fragment.into(), cull)
            })
        };
        let resolve = device.create_graphics_pipeline(&GraphicsPipelineDesc {
            depth_format: Some(DEPTH_FORMAT),
            depth_test: Some(DepthTest {
                write: true,
                compare: DepthCompare::Always,
            }),
            ..GraphicsPipelineDesc::fullscreen(
                ShaderId::FullscreenVert,
                ShaderId::DeferredResolveFrag,
                &[MATERIAL_FORMAT],
            )
        });
        Self {
            pipeline: pipeline(ShaderId::GbufferFrag, CullMode::Back),
            masked_pipeline: pipeline(ShaderId::GbufferFragMasked, CullMode::None),
            resolve,
        }
    }

    /// A surface shader's twin of the plain or the masked pipeline: the same
    /// state with `fragment`, the prepass's four sets lifted, and set 5 for
    /// the parameters.
    pub(super) fn build_twin(
        &self,
        device: &Device,
        masked: bool,
        fragment: crate::gfx::rhi::ShaderModuleId,
    ) -> Result<PipelineId, String> {
        let (built_in, cull) = if masked {
            (self.masked_pipeline, CullMode::None)
        } else {
            (self.pipeline, CullMode::Back)
        };
        device.try_create_graphics_pipeline(&GraphicsPipelineDesc {
            layout_prefix_from: Some((built_in, PREPASS_SETS)),
            ..pipeline_desc(fragment.into(), cull)
        })
    }

    /// Draw the camera view's opaque commands into the G-buffer, binding the
    /// sets the renderer built for the prepass. `frame` is the prepass's
    /// camera block and `decals` the block every surface reader binds.
    #[allow(
        clippy::too_many_arguments,
        reason = "a pass records from the frame's bindings; a params struct only renames the list"
    )]
    pub(super) fn record(
        &self,
        device: &Device,
        encoder: &mut Encoder,
        draws: Draws<'_>,
        extent: [u32; 2],
        frame: BufferId,
        decals: BufferId,
        object_set: BindGroupId,
        material_set: BindGroupId,
        texture_set: BindGroupId,
        surfaces: Surfaces<'_>,
    ) {
        let frame_set = device.create_transient_bind_group(
            self.pipeline,
            0,
            &[
                Binding {
                    binding: 0,
                    resource: BindingResource::UniformBuffer(frame),
                },
                Binding {
                    binding: 1,
                    resource: BindingResource::StorageBuffer(decals),
                },
            ],
        );

        encoder.set_viewport(Viewport {
            origin: [0.0, 0.0],
            extent: [extent[0] as f32, extent[1] as f32],
            depth_range: [0.0, 1.0],
        });

        let sets = [frame_set, object_set, material_set, texture_set];
        let bind_all = |encoder: &mut Encoder, pipeline: PipelineId| {
            encoder.bind_pipeline(pipeline);
            for (set, group) in sets.iter().enumerate() {
                encoder.bind_group(set as u32, *group);
            }
        };

        encoder.bind_geometry(false);

        for region in draws.regions_by_surface_shader() {
            let masked = region.variant.masked;
            let twin = match region.variant.surface {
                Surface::Custom(slot) => surfaces.for_slot(slot, Twin::Basepass { masked }),
                _ => None,
            };
            match twin {
                Some((pipeline, group)) => {
                    bind_all(encoder, pipeline);
                    encoder.bind_group(crate::gfx::surface::PARAMS_BINDING.0, group);
                }
                None => bind_all(
                    encoder,
                    if masked {
                        self.masked_pipeline
                    } else {
                        self.pipeline
                    },
                ),
            }
            encoder.draw_indexed_indirect(region.commands, region.range);
        }
    }

    /// The full-screen draw that writes the prepass's material target from the
    /// G-buffer and the G-buffer's depth from `depth`, the basepass's.
    pub(super) fn record_resolve(
        &self,
        device: &Device,
        encoder: &mut Encoder,
        extent: [u32; 2],
        depth: TextureViewId,
        albedo: TextureViewId,
        surface: TextureViewId,
    ) {
        let group = device.create_bind_group(
            self.resolve,
            0,
            &[
                Binding {
                    binding: 0,
                    resource: BindingResource::Texture(depth),
                },
                Binding {
                    binding: 1,
                    resource: BindingResource::Texture(albedo),
                },
                Binding {
                    binding: 2,
                    resource: BindingResource::Texture(surface),
                },
            ],
        );
        encoder.set_viewport(Viewport {
            origin: [0.0, 0.0],
            extent: [extent[0] as f32, extent[1] as f32],
            depth_range: [0.0, 1.0],
        });
        encoder.bind_pipeline(self.resolve);
        encoder.bind_group(0, group);
        encoder.draw(3, 1, 0, 0);
    }
}
