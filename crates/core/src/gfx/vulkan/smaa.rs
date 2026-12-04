//! The two-sample deferred frame's samples tone-mapped apart and resolved by
//! SMAA S2x: the Threat Interactive draft's MSAA separation and the SMAA over
//! it, behind [`DeferredResolve::Smaa`].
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
//! by its transmittance, the refraction puts its coverage over, the lens mixes
//! its two fields over the sharp frame, the shutter averages taps along a
//! streak — so `T`, the share of the pixel's own opaque colour that reaches
//! `F`, makes that exact: the transparency's revealage, times what the
//! refraction left uncovered, times what the depth-of-field composite kept of
//! the sharp frame, times the motion-blur gather's weight on the pixel's own
//! tap; one for each pass the frame does not run. The composite's share is
//! recomputed from what it mixed by (`shaders/dof_weights.glsl`); the gather's
//! depends on every tap, so the gather writes it beside its result
//! (`ORRIN_SHARP_SHARE`) in a frame that separates. A sample's colour does reach
//! its neighbours' fields and taps too; that light is blurred, and a sharp
//! difference blurred away is what the factor stands for. Where the edges leave
//! a pixel clear, both samples are `F`, and the lit frame's second sample,
//! which was never lit there, is not read.
//!
//! **The display transform** is the tonemap's own, `shaders/tonemap.glsl`, so
//! the frame's exposure, bloom and curve are applied here once and the tonemap
//! node only decodes (`tonemap.frag`'s `ORRIN_ENCODED` variant) what SMAA
//! resolved. Each image is RGB10A2 holding the square root of the display
//! colour: gamma 2 spends the ten bits where a difference is seen, which is
//! where SMAA's edge detection, written for gamma-encoded colour, looks, at
//! half the bytes of a sixteen-bit float. Not a storage format Vulkan
//! mandates, hence `Feature::DeferredSmaa`.
//!
//! **SMAA S2x** is the reference's (`shaders/smaa.glsl` is a port of
//! `SMAA.hlsl`, MIT, iryoku/smaa, at its HIGH preset): SMAA 1x run on each
//! separated sample and the two results averaged. Three dispatches, each over
//! both samples, rather than the reference's three draws per sample: its
//! edge pass `discard`s where a stencil would then skip the weights, which
//! compute cannot do and does not need, and one dispatch reads each input once
//! for the pair. `smaa_edges` packs the two samples' edges into one RGBA8,
//! `smaa_weights` runs a layer of its dispatch per sample, and `smaa_blend`
//! blends each sample by its own weights and averages them into `smaa_color`.
//!
//! - **Predication.** The colour threshold drops to 0.4 of itself across a
//!   pixel edge with a pixel `deferred_edges` marks on either side, the
//!   reference's predicated thresholding with an exact geometric mask in place
//!   of its light buffer: a silhouette between two surfaces of nearly one
//!   displayed colour, deep in shadow or blown out, is still found, while
//!   texture inside a surface keeps the reference's threshold.
//! - **Subsample indices.** The reference gives S2x's rows for D3D's standard
//!   two-sample pattern: sample 0 a quarter pixel right of and below the
//!   centre, sample 1 left and above. Vulkan's standard pattern has the same
//!   samples in the same order, (0.75, 0.75) and (0.25, 0.25) with y down,
//!   so the rows are taken as written; swapping them was measured to pull a
//!   capture's edges away from forward's four samples. The lookup tables are
//!   the reference's, rows top first, as a Vulkan image and the reference's
//!   texture coordinates both are, so nothing is flipped.
//! - **Blending decodes first.** The reference mixes a pixel with a neighbour
//!   by one bilinear fetch of the gamma-encoded image; here the two texels
//!   are decoded and mixed in linear display light, and so is the mean of the
//!   samples, so a coverage is a coverage of light on the display.
//!
//! The two lookup tables are embedded and uploaded on the first frame that
//! needs them, shared by both queue families since `smaa_weights` may run on
//! the async queue, and imported into the graph as images that enter and
//! leave sampled.
//!
//! **In place of the temporal resolve.** A frame that separates runs no TAA,
//! no vendor upscaler and no jitter: the samples are the antialiasing, and a
//! jittered frame with no resolve would shake. So it is taken only at native
//! resolution, with the engine's own resolve asked for and no path-traced
//! reference; anything else falls back to the averaged frame with one warning.
//!
//! Built on the first frame that separates, so a session that never does
//! builds none of it and uploads no table.
//!
//! [`DeferredResolve::Smaa`]: crate::scene::DeferredResolve::Smaa

use crate::gfx::format::Format;
use crate::gfx::rhi::{
    Binding, BindingResource, BufferId, ComputePipelineDesc, Device, Encoder, GraphicsPipelineDesc,
    PipelineId, SamplerDesc, SamplerId, TextureViewId, Viewport,
};
use crate::gfx::shaders::ShaderId;

/// What each sample is stored in once displayed, and the resolved frame:
/// `sqrt` of the display colour.
pub(crate) const SEPARATED_FORMAT: Format = Format::Rgb10A2Unorm;

/// Both samples' edges, two channels each, exactly zero or one.
pub(crate) const EDGES_FORMAT: Format = Format::Rgba8Unorm;
pub(crate) const WEIGHTS_FORMAT: Format = Format::Rgba8Unorm;

/// The reference's lookup tables, rows top first as a Vulkan image is.
pub(crate) const AREA_FORMAT: Format = Format::Rg8Unorm;
pub(crate) const AREA_EXTENT: [u32; 2] = [160, 560];
pub(crate) const SEARCH_FORMAT: Format = Format::R8Unorm;
pub(crate) const SEARCH_EXTENT: [u32; 2] = [64, 16];
const AREA: &[u8] = include_bytes!("../../../assets/smaa/area.bin");
const SEARCH: &[u8] = include_bytes!("../../../assets/smaa/search.bin");

/// Each sample's `subsampleIndices`: the reference's S2x rows, which it gives
/// for D3D's standard two-sample pattern, sample 0 a quarter pixel right and
/// down of the centre and sample 1 left and up. Vulkan's standard pattern
/// puts its samples in that order at those places, (0.75, 0.75) and (0.25,
/// 0.25) with y down, so the rows are taken as they are.
const SUBSAMPLE_INDICES: [[f32; 4]; 2] = [[1.0, 1.0, 1.0, 0.0], [2.0, 2.0, 2.0, 0.0]];

/// Side of the compute workgroups.
const TILE: u32 = 8;

/// What a frame that resolves by SMAA shows in place of the picture, as a
/// debug view: the first sample's edges or weights, over its colour dimmed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SmaaView {
    #[default]
    Picture = 0,
    /// Red where a pixel has an edge on its left, green on its top.
    Edges = 1,
    /// Red for the weights of the edge on its top, green on its left.
    Weights = 2,
}

/// Which of the passes that mix the opaque frame ran: `deferred_separate.comp`'s
/// `queues` bits.
const BLENDED: u32 = 1;
const REFRACTED: u32 = 2;
const FOCUSED: u32 = 4;
const SHUTTERED: u32 = 8;

/// What `deferred_separate` reads, as `declare` said it would.
pub(super) struct SeparateInputs {
    pub frame: TextureViewId,
    pub lit: TextureViewId,
    pub edges: TextureViewId,
    pub exposure: BufferId,
    pub bloom: TextureViewId,
    pub reveal: Option<TextureViewId>,
    pub refraction: Option<TextureViewId>,
    pub dof: Option<DofInputs>,
    /// The motion-blur gather's sharp share.
    pub shutter: Option<TextureViewId>,
}

/// What the depth-of-field composite mixed by: the depth, its two fields and
/// its push constants.
pub(super) struct DofInputs {
    pub depth: TextureViewId,
    pub near: TextureViewId,
    pub far: TextureViewId,
    pub constants: [u32; 4],
}

/// The tonemap's three values, which the separation applies in its place.
pub(super) struct Display {
    pub manual_exposure: f32,
    pub auto_exposure: bool,
    pub bloom_strength: f32,
}

pub struct SmaaPass {
    separate: PipelineId,
    edges: PipelineId,
    weights: PipelineId,
    blend: PipelineId,
    /// The tonemap's decoding variant, into the window's format.
    display: PipelineId,
    /// Linear and clamped, as the tonemap samples the bloom and SMAA its
    /// edges and area table.
    linear: SamplerId,
    nearest: SamplerId,
    area: TextureViewId,
    search: TextureViewId,
}

impl SmaaPass {
    pub fn new(device: &Device, swapchain_format: Format) -> Self {
        let compute = |shader: ShaderId| {
            device.create_compute_pipeline(&ComputePipelineDesc {
                shader: shader.into(),
            })
        };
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
        let table = |bytes: &[u8], extent: [u32; 2], format| {
            device.create_lookup_texture(bytes, extent, format)
        };
        Self {
            separate: compute(ShaderId::DeferredSeparateComp),
            edges: compute(ShaderId::SmaaEdgesComp),
            weights: compute(ShaderId::SmaaWeightsComp),
            blend: compute(ShaderId::SmaaBlendComp),
            display,
            linear: sampler(true),
            nearest: sampler(false),
            area: table(AREA, AREA_EXTENT, AREA_FORMAT),
            search: table(SEARCH, SEARCH_EXTENT, SEARCH_FORMAT),
        }
    }

    /// The two lookup tables, for the frame to register as the images it
    /// imports by those names.
    pub(super) fn tables(&self) -> (TextureViewId, TextureViewId) {
        (self.area, self.search)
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
                texture(9, inputs.dof.as_ref().map_or(inputs.edges, |dof| dof.depth)),
                self.sampled(
                    10,
                    inputs.dof.as_ref().map_or(inputs.edges, |dof| dof.near),
                    true,
                ),
                self.sampled(
                    11,
                    inputs.dof.as_ref().map_or(inputs.edges, |dof| dof.far),
                    true,
                ),
                texture(12, inputs.shutter.unwrap_or(inputs.edges)),
            ],
        );
        let queues = [
            (inputs.reveal.is_some(), BLENDED),
            (inputs.refraction.is_some(), REFRACTED),
            (inputs.dof.is_some(), FOCUSED),
            (inputs.shutter.is_some(), SHUTTERED),
        ]
        .into_iter()
        .filter(|(ran, _)| *ran)
        .fold(0, |bits, (_, bit)| bits | bit);
        let [coc_scale, focus_distance, near, far] =
            inputs.dof.as_ref().map_or([0; 4], |dof| dof.constants);

        encoder.bind_pipeline(self.separate);
        encoder.bind_group(0, set);
        encoder.push_constants(&[
            display.manual_exposure.to_bits(),
            display.auto_exposure as u32,
            display.bloom_strength.to_bits(),
            queues,
            coc_scale,
            focus_distance,
            near,
            far,
        ]);
        Self::dispatch(device, encoder, targets[0], 1);
    }

    fn sampled(&self, binding: u32, view: TextureViewId, linear: bool) -> Binding {
        Binding {
            binding,
            resource: BindingResource::SampledTexture {
                view,
                sampler: if linear { self.linear } else { self.nearest },
            },
        }
    }

    fn dispatch(device: &Device, encoder: &mut Encoder, target: TextureViewId, depth: u32) {
        let extent = device.view_extent(target);
        encoder.dispatch([extent[0].div_ceil(TILE), extent[1].div_ceil(TILE), depth]);
    }

    /// Both samples' edges, the threshold lowered across the geometric edges.
    pub(super) fn record_edges(
        &self,
        device: &Device,
        encoder: &mut Encoder,
        separated: [TextureViewId; 2],
        geometric: TextureViewId,
        edges: TextureViewId,
    ) {
        let set = device.create_bind_group(
            self.edges,
            0,
            &[
                self.sampled(0, separated[0], false),
                self.sampled(1, separated[1], false),
                self.sampled(2, geometric, false),
                Binding {
                    binding: 3,
                    resource: BindingResource::StorageTexture(edges),
                },
            ],
        );
        encoder.bind_pipeline(self.edges);
        encoder.bind_group(0, set);
        Self::dispatch(device, encoder, edges, 1);
    }

    /// Both samples' blending weights, one layer of the dispatch each.
    pub(super) fn record_weights(
        &self,
        device: &Device,
        encoder: &mut Encoder,
        edges: TextureViewId,
        weights: [TextureViewId; 2],
    ) {
        let set = device.create_bind_group(
            self.weights,
            0,
            &[
                self.sampled(0, edges, true),
                self.sampled(1, self.area, true),
                self.sampled(2, self.search, false),
                Binding {
                    binding: 3,
                    resource: BindingResource::StorageTexture(weights[0]),
                },
                Binding {
                    binding: 4,
                    resource: BindingResource::StorageTexture(weights[1]),
                },
            ],
        );
        encoder.bind_pipeline(self.weights);
        encoder.bind_group(0, set);
        let indices: [u32; 8] =
            std::array::from_fn(|word| SUBSAMPLE_INDICES[word / 4][word % 4].to_bits());
        encoder.push_constants(&indices);
        Self::dispatch(device, encoder, weights[0], 2);
    }

    /// Each sample blended by its weights and the two averaged into `color`,
    /// or the debug view `view` in their place.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_blend(
        &self,
        device: &Device,
        encoder: &mut Encoder,
        separated: [TextureViewId; 2],
        weights: [TextureViewId; 2],
        edges: TextureViewId,
        color: TextureViewId,
        view: SmaaView,
    ) {
        let set = device.create_bind_group(
            self.blend,
            0,
            &[
                self.sampled(0, separated[0], false),
                self.sampled(1, separated[1], false),
                self.sampled(2, weights[0], false),
                self.sampled(3, weights[1], false),
                self.sampled(4, edges, false),
                Binding {
                    binding: 5,
                    resource: BindingResource::StorageTexture(color),
                },
            ],
        );
        encoder.bind_pipeline(self.blend);
        encoder.bind_group(0, set);
        encoder.push_constants(&[view as u32]);
        Self::dispatch(device, encoder, color, 1);
    }

    /// The resolved frame decoded into the tonemap's target.
    pub(super) fn record_display(
        &self,
        device: &Device,
        encoder: &mut Encoder,
        extent: [u32; 2],
        color: TextureViewId,
    ) {
        let set = device.create_bind_group(self.display, 0, &[self.sampled(0, color, false)]);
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
