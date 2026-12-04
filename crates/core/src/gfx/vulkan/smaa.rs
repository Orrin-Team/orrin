//! The two-sample deferred frame's samples tone-mapped apart: the Threat
//! Interactive draft's MSAA separation, which its SMAA S2x antialiases, behind
//! [`DeferredResolve::Smaa`].
//!
//! **Why apart.** An edge pixel averaged in linear light and tone-mapped after
//! is a bright sample's light spread over the pixel and then compressed: a lit
//! silhouette against shadow comes out nearly as bright as the lit side, and
//! the step it was meant to soften is still there. Tone-mapped first and then
//! averaged, each sample is a displayed colour and the mean lands half way, as
//! a coverage should. That is the draft's order, and why its SMAA works on two
//! tone-mapped images rather than on the frame's radiance.
//!
//! **What stays at one sample.** Everything after `deferred_lit_resolve` reads
//! the single-sample frame as before — the reflections, the blended queues,
//! the refraction, the lens and the shutter, the metering and the bloom — since
//! each needs one radiance per pixel to sample, march or meter. So the samples
//! are rebuilt at the end rather than carried through: `deferred_separate`,
//! after the bloom, takes the finished frame `F` and, where `deferred_edges`
//! marks a pixel, moves it by each sample's share of the difference between
//! the two lit samples:
//!
//! `sample_i = display(max(F + T * (lit_i - (lit_0 + lit_1) / 2), 0))`
//!
//! Every stage after the lit resolve is affine in the opaque colour at a
//! pixel — a reflection adds what it found elsewhere, the blended queue mixes
//! by its transmittance, the refraction puts its coverage over — so `T`, the
//! share of the opaque colour that reaches `F`, makes that exact: the
//! transparency's revealage times what the refraction left uncovered, one
//! where the frame has neither. The lens and the shutter are affine too, but
//! their `T` is not taken yet, so an edge inside a defocused or blurred region
//! keeps its sharp samples' fringe over the blur. Where the edges leave a pixel
//! clear, both samples are `F`, and the lit frame's second sample, which was
//! never lit there, is not read.
//!
//! **The display transform** is the tonemap's own, `shaders/tonemap.glsl`, so
//! the frame's exposure, bloom and curve are applied here once and the tonemap
//! node only decodes (`tonemap.frag`'s `ORRIN_ENCODED` variant), showing the
//! mean of the two. Each image is RGB10A2 holding the square root of the
//! display colour: gamma 2 spends the ten bits where a difference is seen,
//! which is where the edge search that will read them looks, at half the bytes
//! of a sixteen-bit float. Not a storage format Vulkan mandates, hence
//! `Feature::DeferredSmaa`.
//!
//! **In place of the temporal resolve.** A frame that separates runs no TAA,
//! no vendor upscaler and no jitter: the samples are the antialiasing, and a
//! jittered frame with no resolve would shake. So it is taken only at native
//! resolution, with the engine's own resolve asked for and no path-traced
//! reference; anything else falls back to the averaged frame with one warning.
//!
//! Built on the first frame that separates, so a session that never does
//! builds none of it.
//!
//! [`DeferredResolve::Smaa`]: crate::scene::DeferredResolve::Smaa

use crate::gfx::format::Format;
use crate::gfx::rhi::{
    Binding, BindingResource, BufferId, ComputePipelineDesc, Device, Encoder, GraphicsPipelineDesc,
    PipelineId, SamplerDesc, SamplerId, TextureViewId, Viewport,
};
use crate::gfx::shaders::ShaderId;

/// What each sample is stored in once displayed: `sqrt` of the display colour.
pub(crate) const SEPARATED_FORMAT: Format = Format::Rgb10A2Unorm;

/// Side of the separation's compute workgroup.
const TILE: u32 = 8;

/// Which of the blended queues drew the frame: `deferred_separate.comp`'s
/// `queues` bits.
const BLENDED: u32 = 1;
const REFRACTED: u32 = 2;

/// What `deferred_separate` reads, as `declare` said it would.
pub(super) struct SeparateInputs {
    pub frame: TextureViewId,
    pub lit: TextureViewId,
    pub edges: TextureViewId,
    pub exposure: BufferId,
    pub bloom: TextureViewId,
    pub reveal: Option<TextureViewId>,
    pub refraction: Option<TextureViewId>,
}

/// The tonemap's three values, which the separation applies in its place.
pub(super) struct Display {
    pub manual_exposure: f32,
    pub auto_exposure: bool,
    pub bloom_strength: f32,
}

pub struct SmaaPass {
    separate: PipelineId,
    /// The tonemap's decoding variant, into the window's format.
    display: PipelineId,
    /// Linear and clamped, as the tonemap samples the bloom.
    linear: SamplerId,
    nearest: SamplerId,
}

impl SmaaPass {
    pub fn new(device: &Device, swapchain_format: Format) -> Self {
        let separate = device.create_compute_pipeline(&ComputePipelineDesc {
            shader: ShaderId::DeferredSeparateComp.into(),
        });
        let display = device.create_graphics_pipeline(&GraphicsPipelineDesc::fullscreen(
            ShaderId::FullscreenVert,
            ShaderId::TonemapFragEncoded,
            &[swapchain_format],
        ));
        let sampler = |linear| {
            device.create_sampler(SamplerDesc {
                linear,
                mipmap_linear: false,
                repeat: false,
                compare: false,
                anisotropy: None,
                max_lod: Some(if linear { 1.0 } else { 0.0 }),
                lod_bias: 0.0,
            })
        };
        Self {
            separate,
            display,
            linear: sampler(true),
            nearest: sampler(false),
        }
    }

    /// Each sample displayed into `targets`. A frame with neither blended
    /// queue binds the edges in their place, unread.
    pub(super) fn record_separate(
        &self,
        device: &Device,
        encoder: &mut Encoder,
        inputs: &SeparateInputs,
        display: &Display,
        targets: [TextureViewId; 2],
    ) {
        let texture = |binding, view| Binding {
            binding,
            resource: BindingResource::Texture(view),
        };
        let storage = |binding, view| Binding {
            binding,
            resource: BindingResource::StorageTexture(view),
        };
        let set = device.create_bind_group(
            self.separate,
            0,
            &[
                texture(0, inputs.frame),
                texture(1, inputs.lit),
                texture(2, inputs.edges),
                Binding {
                    binding: 3,
                    resource: BindingResource::StorageBuffer(inputs.exposure),
                },
                Binding {
                    binding: 4,
                    resource: BindingResource::SampledTexture {
                        view: inputs.bloom,
                        sampler: self.linear,
                    },
                },
                texture(5, inputs.reveal.unwrap_or(inputs.edges)),
                texture(6, inputs.refraction.unwrap_or(inputs.edges)),
                storage(7, targets[0]),
                storage(8, targets[1]),
            ],
        );
        let queues = if inputs.reveal.is_some() { BLENDED } else { 0 }
            | if inputs.refraction.is_some() {
                REFRACTED
            } else {
                0
            };

        encoder.bind_pipeline(self.separate);
        encoder.bind_group(0, set);
        encoder.push_constants(&[
            display.manual_exposure.to_bits(),
            display.auto_exposure as u32,
            display.bloom_strength.to_bits(),
            queues,
        ]);
        let extent = device.view_extent(targets[0]);
        encoder.dispatch([extent[0].div_ceil(TILE), extent[1].div_ceil(TILE), 1]);
    }

    /// The two decoded and averaged into the tonemap's target.
    pub(super) fn record_display(
        &self,
        device: &Device,
        encoder: &mut Encoder,
        extent: [u32; 2],
        separated: [TextureViewId; 2],
    ) {
        let sampled = |binding, view| Binding {
            binding,
            resource: BindingResource::SampledTexture {
                view,
                sampler: self.nearest,
            },
        };
        let set = device.create_bind_group(
            self.display,
            0,
            &[sampled(0, separated[0]), sampled(1, separated[1])],
        );
        encoder.set_viewport(Viewport {
            origin: [0.0, 0.0],
            extent: [extent[0] as f32, extent[1] as f32],
            depth_range: [0.0, 1.0],
        });
        encoder.bind_pipeline(self.display);
        encoder.bind_group(0, set);
        encoder.draw(3, 1, 0, 0);
    }
}
