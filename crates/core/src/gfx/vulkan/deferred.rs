//! The deferred path's lighting: what lights the G-buffer `gbuffer` describes,
//! in the three stages the Threat Interactive draft draws between its basepass
//! and its fog.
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
//! stencil-tested off the sky, which it clears to black. The frame's colour
//! stays the packed `HDR_FORMAT` the forward pass writes: the light was summed
//! at sixteen bits in the two targets, and what the frame carries on from here
//! is one sum per pixel, as it was.
//!
//! The forward pass draws the sky, its fog and the debug lines inside its own
//! render pass. A deferred frame draws none of them here, and does not fog its
//! opaque surfaces.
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

pub(super) const SPECULAR_FORMAT: Format = Format::Rgba16Float;

/// Shading models 1 to 5 of `gbuffer.glsl`; zero is the sky.
const MODELS: usize = 5;

/// The stencil's high nibble is the model, the low one a light volume's.
const MODEL_MASK: u8 = 0xF0;

fn model_reference(model: usize) -> u8 {
    (model as u8) << 4
}

/// The sets the forward layout holds, which the lighting lifts before its own.
const FORWARD_SETS: u32 = 5;

/// Where `deferred_light.frag` declares the G-buffer.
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
            ..GraphicsPipelineDesc::fullscreen(
                ShaderId::FullscreenVert,
                ShaderId::DeferredCompositeFrag,
                &[HDR_FORMAT],
            )
        });
        Self {
            stencil,
            lighting: [standard; MODELS],
            composite,
        }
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

    /// The diffuse and specular light summed into the frame's colour.
    pub(super) fn record_composite(
        &self,
        device: &Device,
        encoder: &mut Encoder,
        extent: [u32; 2],
        diffuse: TextureViewId,
        specular: TextureViewId,
    ) {
        let group = device.create_bind_group(
            self.composite,
            0,
            &[
                Binding {
                    binding: 0,
                    resource: BindingResource::Texture(diffuse),
                },
                Binding {
                    binding: 1,
                    resource: BindingResource::Texture(specular),
                },
            ],
        );
        set_viewport(encoder, extent);
        encoder.bind_pipeline(self.composite);
        encoder.bind_group(0, group);
        encoder.set_stencil_reference(0);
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
