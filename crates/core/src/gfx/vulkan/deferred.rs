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
//! the sky keeps the zero the basepass cleared to.
//!
//! **Lighting** (`deferred_lighting`) is one full-screen triangle per model,
//! stencil-tested `EQUAL` against it, reading only the G-buffer, the shadow
//! atlas and the frame's screen-space terms. Its diffuse radiance is added onto
//! the emissive target in place, which is why the basepass writes emission as
//! radiance; its specular radiance goes to a target of its own. They are kept
//! apart because the draft keeps them apart — what reads diffuse light alone,
//! a subsurface diffusion, must not spread a highlight with it. The depth the
//! lighting reconstructs positions from is the resolve's copy, since the
//! G-buffer's own is attached for the stencil test.
//!
//! The light loop is the forward pass's clustered one, and it is a stepping
//! stone: the draft gives each light a stencil volume and a draw of its own,
//! and those take this loop's place. Every model is lit as the standard one;
//! a model's own lobes are read from the material table by the BRDF id, and its
//! pipeline is its row of [`DeferredPass::lighting`]. A light's channel mask is
//! tested against the two channels the G-buffer keeps, so an object in none
//! but the higher channels is lit here by no light.
//!
//! **The composite** (`deferred_composite`) sums the two into the lit frame,
//! stencil-tested off the sky, which it clears to the background the forward
//! pass clears to. The frame's colour stays the packed `HDR_FORMAT` the forward
//! pass writes: the light was summed at sixteen bits in the two targets, and
//! what the frame carries on from here is one sum per pixel, as it was.
//!
//! The composite is where the draft shades the fog, so it applies the forward
//! pass's own `fog_term` to the sum, at the position the resolve's depth gives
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
//! and the sky's is the zero the basepass cleared to, so none is written.
//!
//! Built with the basepass, on the first frame that asks for the deferred path.

use crate::gfx::format::Format;
use crate::gfx::rhi::{
    Binding, BindingResource, Blend, BufferId, Device, Encoder, GraphicsPipelineDesc, PipelineId,
    StencilCompare, StencilOp, StencilTest, TextureViewId, Viewport,
};
use crate::gfx::shaders::ShaderId;

use super::forward::{ForwardPass, ForwardSets};
use super::gbuffer::{DEPTH_FORMAT, EMISSIVE_FORMAT};
use super::hdr::HDR_FORMAT;
use super::{environment, line};

pub(super) const SPECULAR_FORMAT: Format = Format::Rgba16Float;

/// Shading models 1 to 5 of `gbuffer.glsl`; zero is the sky.
const MODELS: usize = 5;

/// The stencil's high nibble is the model, the low one a light volume's.
const MODEL_MASK: u8 = 0xF0;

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
    /// The resolve's copy of the depth.
    pub depth: TextureViewId,
    pub normal: TextureViewId,
    pub albedo: TextureViewId,
    pub surface: TextureViewId,
}

pub(super) struct DeferredPass {
    stencil: PipelineId,
    /// Indexed by shading model less one. Every row is the standard model's
    /// pipeline, which lights every model's pixels as a standard surface.
    lighting: [PipelineId; MODELS],
    composite: PipelineId,
    sky: PipelineId,
    lines: PipelineId,
}

impl DeferredPass {
    pub fn new(device: &Device, forward: &ForwardPass) -> Self {
        let stencil = device.create_graphics_pipeline(&GraphicsPipelineDesc {
            depth_format: Some(DEPTH_FORMAT),
            stencil: Some(StencilTest {
                compare: StencilCompare::Always,
                pass: StencilOp::Replace,
                fail: StencilOp::Keep,
                depth_fail: StencilOp::Keep,
                compare_mask: 0,
                write_mask: MODEL_MASK,
            }),
            ..GraphicsPipelineDesc::fullscreen(
                ShaderId::FullscreenVert,
                ShaderId::DeferredStencilFrag,
                &[],
            )
        });
        let tested = |compare| StencilTest {
            compare,
            pass: StencilOp::Keep,
            fail: StencilOp::Keep,
            depth_fail: StencilOp::Keep,
            compare_mask: MODEL_MASK,
            write_mask: 0,
        };
        let standard = device.create_graphics_pipeline(&GraphicsPipelineDesc {
            depth_format: Some(DEPTH_FORMAT),
            stencil: Some(tested(StencilCompare::Equal)),
            attachment_blends: &[Blend::Additive, Blend::None],
            layout_prefix_from: Some((forward.layout_source(), FORWARD_SETS)),
            ..GraphicsPipelineDesc::fullscreen(
                ShaderId::FullscreenVert,
                ShaderId::DeferredLightFrag,
                &[EMISSIVE_FORMAT, SPECULAR_FORMAT],
            )
        });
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
            lighting: [standard; MODELS],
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

    /// Every model's pixels lit, into the emissive and specular targets.
    /// `sets` are the forward pass's, whose first five sets this layout lifts,
    /// and `frame` the prepass's camera block.
    pub(super) fn record_lighting(
        &self,
        device: &Device,
        encoder: &mut Encoder,
        extent: [u32; 2],
        sets: &ForwardSets,
        frame: BufferId,
        gbuffer: GbufferViews,
    ) {
        let texture = |binding, view| Binding {
            binding,
            resource: BindingResource::Texture(view),
        };
        let group = device.create_transient_bind_group(
            self.lighting[0],
            GBUFFER_SET,
            &[
                Binding {
                    binding: 0,
                    resource: BindingResource::UniformBuffer(frame),
                },
                texture(1, gbuffer.depth),
                texture(2, gbuffer.normal),
                texture(3, gbuffer.albedo),
                texture(4, gbuffer.surface),
            ],
        );
        set_viewport(encoder, extent);
        for (index, &pipeline) in self.lighting.iter().enumerate() {
            encoder.bind_pipeline(pipeline);
            for (set, forward) in sets.groups().iter().enumerate() {
                encoder.bind_group(set as u32, *forward);
            }
            encoder.bind_group(GBUFFER_SET, group);
            encoder.set_stencil_reference(model_reference(index + 1));
            encoder.draw(3, 1, 0, 0);
        }
    }

    /// The diffuse and specular light summed into the frame's colour and
    /// fogged. `sets` and `frame` are what [`Self::record_lighting`] takes, and
    /// `depth` the resolve's copy.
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

fn set_viewport(encoder: &mut Encoder, extent: [u32; 2]) {
    encoder.set_viewport(Viewport {
        origin: [0.0, 0.0],
        extent: [extent[0] as f32, extent[1] as f32],
        depth_range: [0.0, 1.0],
    });
}
