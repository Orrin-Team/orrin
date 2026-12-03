//! The deferred path's lighting: what lights the G-buffer `gbuffer` describes,
//! in the stages the Threat Interactive draft draws between its basepass and
//! its blended geometry.
//!
//! **The pre-lighting resolve** (`deferred_stencil`) writes each pixel's
//! shading model into the high nibble of the G-buffer's stencil, so that every
//! later draw that is about one model is cut to its pixels by an early stencil
//! test rather than by a branch in its shader. One full-screen triangle per
//! model, each discarding the pixels of the others under a pipeline that
//! `REPLACE`s with the model as its reference; a single draw exporting the value
//! from the shader would do it in one, but shader stencil export is not
//! available everywhere. The low nibble is left for a light volume's count, and
//! the sky keeps the zero the resolve cleared to.
//!
//! **Lighting** (`deferred_lighting`) is first one full-screen triangle per
//! model for the ambient light, the irradiance volumes' and the sun,
//! stencil-tested `EQUAL` against it, reading only the G-buffer, the shadow
//! atlas and the frame's screen-space terms. Its diffuse radiance is added onto
//! the emissive target in place, which is why the basepass writes emission as
//! radiance; its specular radiance goes to a target of its own. They are kept
//! apart because the draft keeps them apart — what reads diffuse light alone,
//! a subsurface diffusion, must not spread a highlight with it. The depth the
//! lighting reconstructs positions from is the basepass's own, the prepass's
//! image, since the G-buffer's copy is attached for the stencil test.
//!
//! **Each point and spot light** is then lit through a stencil volume of its
//! own, as the draft draws it; `gfx::light_volumes` is the geometry. The
//! volume is drawn with no colour, both faces, depth-tested and not written,
//! over the pixels whose model is not the sky's, and counts depth failures
//! into the stencil's low nibble: up behind a back face, down behind a front
//! one. A surface inside the volume ends at one and every other at zero
//! wherever the camera stands, the camera inside included, whose front faces
//! the near plane cuts away. Then one full-screen triangle per model,
//! scissored to the light's rectangle, tests `EQUAL` against the model and a
//! count of one, adds that light onto both targets after the unblended draws
//! above, and takes the count back to zero as it passes, so nothing is cleared
//! between lights. All five run for every light whether or not the frame has
//! a pixel of the model, since each is what returns its own pixels' count; the
//! sky's are never counted. The light is the forward loop's own, with the same
//! falloff, cone, shadow lookup, channel test and lobe functions, picked by a
//! push constant. Its channel mask is tested against the two channels the
//! G-buffer keeps, so an object in none but the higher channels is lit here
//! by no light.
//!
//! A light costs one volume draw and five triangles. A pixel pays only for the
//! lights whose reach it is inside, with no list to walk and no light tested
//! and rejected, which is where this beats the forward pass's cluster loop;
//! with hundreds of lights the draws and their state changes cost more than
//! the loop does. The clustered lists are still built every frame, for the
//! transparency and the refraction, which light through `shading.glsl`; only
//! the deferred opaque lighting stops reading them.
//!
//! **Each model is a variant** of `deferred_light.frag`, its row of
//! [`DeferredPass::lighting`], and runs only its own lobe, so a pixel pays for
//! the lobe it has and for no test of the others. A variant reads its lobe's
//! constants from the material table by the BRDF id — the coat's strength and
//! roughness, the sheen's colour and roughness, the anisotropy's strength, the
//! scattering tint, mean free path, forward power and thickness — and the
//! direction it needs, the coat's normal or the stretch's tangent, from the
//! G-buffer's second normal. It sums each light through the forward pass's
//! own lobe functions: `brdf_split` beside the standard `brdf` for the first
//! four models, and `brdf` itself for the subsurface one, whose diffusible
//! half is all of its diffuse light and whose direct half is then specular.
//! The foliage's thin translucency is that model's transmitted lobe, as it is
//! forward.
//!
//! That is the draft's ID-based lighting, and it costs two things the forward
//! pass keeps. A lobe's scalar and colour maps — coat strength and roughness,
//! sheen colour and roughness, anisotropy strength, scattering tint and
//! thickness — do not reach lighting, which reads each as the material's
//! constant; only the two direction maps survive, through the second normal.
//! And a material with several lobes is lit as one model, the first of
//! subsurface, clear coat, anisotropy and sheen (`gbuffer.glsl`), dropping the
//! rest.
//!
//! **The subsurface diffusion** runs where the draft draws it, over the
//! diffuse light alone and at the frame's own resolution: `subsurface.rs`'s
//! two blurs, unchanged, over the emissive target the lighting added diffuse
//! light onto, whose alpha is the radius they mask by. Their second image is
//! what the composite reads as diffuse light, so no composite of their own
//! follows. A frame that diffuses lights the subsurface model through a
//! variant whose wrap gives way to the blur, as `forward_sss.frag`'s does.
//! The emission of a scattering surface is blurred with its light here,
//! where forward keeps it out; no built-in material has both.
//!
//! **The composite** (`deferred_composite`) sums the two into the lit frame,
//! stencil-tested off the sky, which it clears to the background the forward
//! pass clears to. The frame's colour stays the packed `HDR_FORMAT` the forward
//! pass writes: the light was summed at sixteen bits in the two targets, and
//! what the frame carries on from here is one sum per pixel, as it was.
//!
//! The composite is where the draft shades the fog, so it applies the forward
//! pass's own `fog_term` to the sum, at the position the basepass's depth gives
//! back, and the shadow debug views after it as `shading.glsl` does. It lifts
//! the forward layout's sets as the lighting does, which is what hands it the
//! medium, the froxel volume, the cascades and the atlas at the bindings the
//! forward pass reads them from. Fogging the sum is exact: the in-scatter is
//! added once and the transmittance taken off light that is already one value.
//!
//! **The sky** (`deferred_sky`) follows the composite, as the draft orders it:
//! the forward pass's skybox, fogged by its own shader, drawn where the
//! stencil's model is zero and nowhere else, so sky shading is never paid for
//! under a surface. The depth is attached read-only and untested — the stencil
//! already says where the sky is. The debug lines draw in the same node after
//! it, tested against the G-buffer's depth as the forward pass tests them
//! against the prepass's, which holds the same values. The draft also writes a
//! new stencil value for the sky; nothing after this node reads the stencil,
//! and the sky's is the zero the resolve cleared to, so none is written.
//!
//! Built with the basepass, on the first frame that asks for the deferred path.

use std::ops::Range;

use glam::Mat4;

use crate::gfx::format::Format;
use crate::gfx::graph::BufferUsage;
use crate::gfx::light_volumes::{self, LightVolume, Shape};
use crate::gfx::punctual::LightKind;
use crate::gfx::rhi::{
    BindGroupId, Binding, BindingResource, Blend, BufferDesc, BufferId, ColorWrites, DepthTest,
    Device, Encoder, GraphicsPipelineDesc, MemoryLocation, PipelineId, StencilCompare, StencilFace,
    StencilOp, StencilTest, TextureViewId, VertexAttribute, VertexFormat, VertexStream, Viewport,
};
use crate::gfx::shaders::ShaderId;

use super::forward::{ForwardPass, ForwardSets};
use super::gbuffer::{DEPTH_FORMAT, EMISSIVE_FORMAT};
use super::hdr::HDR_FORMAT;
use super::{environment, line};

pub(super) const SPECULAR_FORMAT: Format = Format::Rgba16Float;

/// Shading models 1 to 5 of `gbuffer.glsl`; zero is the sky.
const MODELS: usize = 5;

/// The models whose lighting reads the G-buffer's second normal: the coat's
/// and the anisotropic tangent's.
const CLEAR_COAT: usize = 2;
const ANISOTROPY: usize = 4;
const SUBSURFACE: usize = 5;

/// Each model's variant of `deferred_light.frag`, in model order.
const LIGHTING: [ShaderId; MODELS] = [
    ShaderId::DeferredLightFrag,
    ShaderId::DeferredLightFragClearCoat,
    ShaderId::DeferredLightFragSheen,
    ShaderId::DeferredLightFragAnisotropy,
    ShaderId::DeferredLightFragSubsurface,
];

/// Each model's variant that adds one point or spot light, in model order.
const LOCAL_LIGHTING: [ShaderId; MODELS] = [
    ShaderId::DeferredLightFragLocal,
    ShaderId::DeferredLightFragLocalClearCoat,
    ShaderId::DeferredLightFragLocalSheen,
    ShaderId::DeferredLightFragLocalAnisotropy,
    ShaderId::DeferredLightFragLocalSubsurface,
];

/// The stencil's high nibble is the model, the low one a light volume's.
const MODEL_MASK: u8 = 0xF0;
const VOLUME_MASK: u8 = 0x0F;

/// A light volume's vertex: `light_volumes::meshes`' positions.
const VOLUME_STREAM: VertexStream = VertexStream {
    stride: 12,
    per_instance: false,
    attributes: &[VertexAttribute {
        name: "position",
        format: VertexFormat::Float3,
        offset: 0,
    }],
};

fn model_reference(model: usize) -> u8 {
    (model as u8) << 4
}

/// The sets the forward layout holds, which the lighting and the composite
/// lift before their own.
const FORWARD_SETS: u32 = 5;

/// Where `deferred_light.frag` declares the G-buffer, and
/// `deferred_composite.frag` its own inputs.
const GBUFFER_SET: u32 = 5;

/// The views the lighting reads of the G-buffer and the resolve.
pub(super) struct GbufferViews {
    /// The basepass's depth.
    pub depth: TextureViewId,
    pub normal: TextureViewId,
    pub albedo: TextureViewId,
    pub surface: TextureViewId,
    pub dual_normal: TextureViewId,
}

pub(super) struct DeferredPass {
    stencil: PipelineId,
    /// Indexed by shading model less one: each model's own variant.
    lighting: [PipelineId; MODELS],
    /// The subsurface model's, in a frame that diffuses its diffuse light
    /// afterwards, whose wrap gives way to the diffusion as the forward
    /// pass's does.
    subsurface_diffused: PipelineId,
    /// A light's volume, counted into the stencil's low nibble.
    volume: PipelineId,
    /// Indexed as `lighting`: each model's lighting by one light, inside its
    /// volume.
    local: [PipelineId; MODELS],
    local_subsurface_diffused: PipelineId,
    volume_vertices: BufferId,
    sphere: Range<u32>,
    cone: Range<u32>,
    composite: PipelineId,
    sky: PipelineId,
    lines: PipelineId,
}

impl DeferredPass {
    pub fn new(device: &Device, forward: &ForwardPass) -> Self {
        let stencil = device.create_graphics_pipeline(&GraphicsPipelineDesc {
            depth_format: Some(DEPTH_FORMAT),
            stencil: Some(StencilTest::both(
                StencilFace {
                    compare: StencilCompare::Always,
                    pass: StencilOp::Replace,
                    fail: StencilOp::Keep,
                    depth_fail: StencilOp::Keep,
                },
                0,
                MODEL_MASK,
            )),
            ..GraphicsPipelineDesc::fullscreen(
                ShaderId::FullscreenVert,
                ShaderId::DeferredStencilFrag,
                &[],
            )
        });
        let tested = |compare| {
            StencilTest::both(
                StencilFace {
                    compare,
                    pass: StencilOp::Keep,
                    fail: StencilOp::Keep,
                    depth_fail: StencilOp::Keep,
                },
                MODEL_MASK,
                0,
            )
        };
        let lighting = |shader: ShaderId| {
            device.create_graphics_pipeline(&GraphicsPipelineDesc {
                depth_format: Some(DEPTH_FORMAT),
                stencil: Some(tested(StencilCompare::Equal)),
                attachment_blends: &[Blend::Additive, Blend::None],
                layout_prefix_from: Some((forward.layout_source(), FORWARD_SETS)),
                ..GraphicsPipelineDesc::fullscreen(
                    ShaderId::FullscreenVert,
                    shader,
                    &[EMISSIVE_FORMAT, SPECULAR_FORMAT],
                )
            })
        };
        // Depth-fail counting: a face behind the surface at a pixel adds one
        // seen from inside and takes one away seen from outside, so a surface
        // inside the volume ends at one and any other at zero, wherever the
        // camera is. Never the sky's pixels, whose model is zero.
        let counted = |depth_fail| StencilFace {
            compare: StencilCompare::NotEqual,
            pass: StencilOp::Keep,
            fail: StencilOp::Keep,
            depth_fail,
        };
        let volume = device.create_graphics_pipeline(&GraphicsPipelineDesc {
            depth_format: Some(DEPTH_FORMAT),
            depth_test: Some(DepthTest {
                write: false,
                compare: crate::gfx::depth::NEARER,
            }),
            stencil: Some(StencilTest {
                front: counted(StencilOp::DecrementWrap),
                back: counted(StencilOp::IncrementWrap),
                compare_mask: MODEL_MASK,
                write_mask: VOLUME_MASK,
            }),
            vertex_streams: &[VOLUME_STREAM],
            color_writes: ColorWrites::None,
            ..GraphicsPipelineDesc::fullscreen(
                ShaderId::LightVolumeVert,
                ShaderId::LightVolumeFrag,
                &[EMISSIVE_FORMAT, SPECULAR_FORMAT],
            )
        });
        // A model's pixels inside the volume, each taken back to zero as it
        // is lit, so the next light's volume counts from nothing. Added onto
        // both targets, which the draws above wrote.
        let local = |shader: ShaderId| {
            device.create_graphics_pipeline(&GraphicsPipelineDesc {
                depth_format: Some(DEPTH_FORMAT),
                stencil: Some(StencilTest::both(
                    StencilFace {
                        compare: StencilCompare::Equal,
                        pass: StencilOp::DecrementWrap,
                        fail: StencilOp::Keep,
                        depth_fail: StencilOp::Keep,
                    },
                    MODEL_MASK | VOLUME_MASK,
                    VOLUME_MASK,
                )),
                attachment_blends: &[Blend::Additive, Blend::Additive],
                layout_prefix_from: Some((forward.layout_source(), FORWARD_SETS)),
                ..GraphicsPipelineDesc::fullscreen(
                    ShaderId::FullscreenVert,
                    shader,
                    &[EMISSIVE_FORMAT, SPECULAR_FORMAT],
                )
            })
        };
        let meshes = light_volumes::meshes();
        let bytes: &[u8] = bytemuck::cast_slice(&meshes.vertices);
        let volume_vertices = device.create_buffer_bytes(
            BufferDesc {
                size: bytes.len() as u64,
                usage: BufferUsage::VERTEX_BUFFER,
                location: MemoryLocation::GpuOnly,
            },
            bytes,
        );
        let composite = device.create_graphics_pipeline(&GraphicsPipelineDesc {
            depth_format: Some(DEPTH_FORMAT),
            stencil: Some(tested(StencilCompare::NotEqual)),
            layout_prefix_from: Some((forward.layout_source(), FORWARD_SETS)),
            ..GraphicsPipelineDesc::fullscreen(
                ShaderId::FullscreenVert,
                ShaderId::DeferredCompositeFrag,
                &[HDR_FORMAT],
            )
        });
        let sky = device.create_graphics_pipeline(&GraphicsPipelineDesc {
            depth_format: Some(DEPTH_FORMAT),
            stencil: Some(tested(StencilCompare::Equal)),
            ..environment::skybox_desc(&[HDR_FORMAT])
        });
        let lines = device.create_graphics_pipeline(&line::line_desc(&[HDR_FORMAT], DEPTH_FORMAT));
        Self {
            stencil,
            lighting: LIGHTING.map(lighting),
            subsurface_diffused: lighting(ShaderId::DeferredLightFragSubsurfaceDiffused),
            volume,
            local: LOCAL_LIGHTING.map(local),
            local_subsurface_diffused: local(ShaderId::DeferredLightFragLocalSubsurfaceDiffused),
            volume_vertices,
            sphere: meshes.sphere,
            cone: meshes.cone,
            composite,
            sky,
            lines,
        }
    }

    /// The skybox over the pixels whose model is zero, for
    /// `EnvironmentPass::record_skybox` once the stencil reference is the
    /// sky's ([`Self::begin_sky`]).
    pub(super) fn sky_pipeline(&self) -> PipelineId {
        self.sky
    }

    /// The debug lines against the G-buffer's depth, for `LinePass::record`.
    pub(super) fn line_pipeline(&self) -> PipelineId {
        self.lines
    }

    /// The sky's model as the stencil reference: the skybox's recording binds
    /// its pipeline and draws, and knows nothing of a stencil.
    pub(super) fn begin_sky(&self, encoder: &mut Encoder) {
        encoder.set_stencil_reference(model_reference(0));
    }

    /// Each model's reference into the stencil over that model's pixels.
    pub(super) fn record_stencil(
        &self,
        device: &Device,
        encoder: &mut Encoder,
        extent: [u32; 2],
        surface: TextureViewId,
    ) {
        let group = device.create_bind_group(
            self.stencil,
            0,
            &[Binding {
                binding: 0,
                resource: BindingResource::Texture(surface),
            }],
        );
        set_viewport(encoder, extent);
        encoder.bind_pipeline(self.stencil);
        encoder.bind_group(0, group);
        for model in 1..=MODELS {
            encoder.set_stencil_reference(model_reference(model));
            encoder.push_constants(&[model as u32]);
            encoder.draw(3, 1, 0, 0);
        }
    }

    /// Every model's pixels lit, into the emissive and specular targets: the
    /// ambient light and the sun, then each of `volumes` through its stencil
    /// volume. `sets` are the forward pass's, whose first five sets this
    /// layout lifts, `frame` the prepass's camera block, `view_proj` the
    /// jittered matrix the basepass was drawn with, and `diffused` whether the
    /// subsurface diffusion runs over the emissive target after this.
    #[allow(
        clippy::too_many_arguments,
        reason = "a pass records from the frame's bindings; a params struct only renames the list"
    )]
    pub(super) fn record_lighting(
        &self,
        device: &Device,
        encoder: &mut Encoder,
        extent: [u32; 2],
        sets: &ForwardSets,
        frame: BufferId,
        gbuffer: GbufferViews,
        diffused: bool,
        volumes: &[LightVolume],
        view_proj: Mat4,
    ) {
        let texture = |binding, view| Binding {
            binding,
            resource: BindingResource::Texture(view),
        };
        let bindings = [
            Binding {
                binding: 0,
                resource: BindingResource::UniformBuffer(frame),
            },
            texture(1, gbuffer.depth),
            texture(2, gbuffer.normal),
            texture(3, gbuffer.albedo),
            texture(4, gbuffer.surface),
            texture(5, gbuffer.dual_normal),
        ];
        // A group of each variant's own, since a variant that does not read
        // the second normal has no binding for it.
        let gbuffer_group = |pipeline, model| {
            let reads_dual_normal = model == CLEAR_COAT || model == ANISOTROPY;
            device.create_transient_bind_group(
                pipeline,
                GBUFFER_SET,
                &bindings[..if reads_dual_normal { 6 } else { 5 }],
            )
        };
        let bind = |encoder: &mut Encoder, pipeline, group| {
            encoder.bind_pipeline(pipeline);
            for (set, forward) in sets.groups().iter().enumerate() {
                encoder.bind_group(set as u32, *forward);
            }
            encoder.bind_group(GBUFFER_SET, group);
        };
        set_viewport(encoder, extent);
        for (index, &pipeline) in self.lighting.iter().enumerate() {
            let model = index + 1;
            let pipeline = if model == SUBSURFACE && diffused {
                self.subsurface_diffused
            } else {
                pipeline
            };
            bind(encoder, pipeline, gbuffer_group(pipeline, model));
            encoder.set_stencil_reference(model_reference(model));
            encoder.draw(3, 1, 0, 0);
        }

        if volumes.is_empty() {
            return;
        }
        let local: [(PipelineId, BindGroupId); MODELS] = std::array::from_fn(|index| {
            let model = index + 1;
            let pipeline = if model == SUBSURFACE && diffused {
                self.local_subsurface_diffused
            } else {
                self.local[index]
            };
            (pipeline, gbuffer_group(pipeline, model))
        });
        for volume in volumes {
            let Some((offset, size)) = light_volumes::scissor(volume.rect, extent) else {
                continue;
            };
            // Every model's draw, whether or not the frame has a pixel of it:
            // each is what returns its own pixels' count to zero.
            encoder.set_scissor(offset, size);
            encoder.bind_pipeline(self.volume);
            encoder.bind_vertex_buffer(self.volume_vertices);
            encoder.push_constants(&matrix_words(view_proj * volume.model));
            encoder.set_stencil_reference(0);
            let vertices = match volume.shape {
                Shape::Sphere => &self.sphere,
                Shape::Cone => &self.cone,
            };
            encoder.draw(vertices.end - vertices.start, 1, vertices.start, 0);
            let light = [volume.index, u32::from(volume.kind == LightKind::Spot)];
            for (index, &(pipeline, group)) in local.iter().enumerate() {
                bind(encoder, pipeline, group);
                encoder.set_stencil_reference(model_reference(index + 1) | 1);
                encoder.push_constants(&light);
                encoder.draw(3, 1, 0, 0);
            }
        }
    }

    /// The diffuse and specular light summed into the frame's colour and
    /// fogged. `sets` and `frame` are what [`Self::record_lighting`] takes, and
    /// `depth` the basepass's.
    #[allow(
        clippy::too_many_arguments,
        reason = "a pass records from the frame's bindings; a params struct only renames the list"
    )]
    pub(super) fn record_composite(
        &self,
        device: &Device,
        encoder: &mut Encoder,
        extent: [u32; 2],
        sets: &ForwardSets,
        frame: BufferId,
        depth: TextureViewId,
        diffuse: TextureViewId,
        specular: TextureViewId,
    ) {
        let texture = |binding, view| Binding {
            binding,
            resource: BindingResource::Texture(view),
        };
        let group = device.create_transient_bind_group(
            self.composite,
            GBUFFER_SET,
            &[
                Binding {
                    binding: 0,
                    resource: BindingResource::UniformBuffer(frame),
                },
                texture(1, depth),
                texture(2, diffuse),
                texture(3, specular),
            ],
        );
        set_viewport(encoder, extent);
        encoder.bind_pipeline(self.composite);
        for (set, forward) in sets.groups().iter().enumerate() {
            encoder.bind_group(set as u32, *forward);
        }
        encoder.bind_group(GBUFFER_SET, group);
        encoder.set_stencil_reference(model_reference(0));
        encoder.draw(3, 1, 0, 0);
    }
}

fn matrix_words(matrix: Mat4) -> [u32; 16] {
    matrix.to_cols_array().map(f32::to_bits)
}

fn set_viewport(encoder: &mut Encoder, extent: [u32; 2]) {
    encoder.set_viewport(Viewport {
        origin: [0.0, 0.0],
        extent: [extent[0] as f32, extent[1] as f32],
        depth_range: [0.0, 1.0],
    });
}
