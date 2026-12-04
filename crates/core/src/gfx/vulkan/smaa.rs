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
//! the refraction, the lens, the metering and the bloom — since each needs one
//! radiance per pixel to sample, march or meter. So the samples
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
//! its two fields over the sharp frame — so `T`, the share of the pixel's own
//! opaque colour that reaches `F`, makes that exact: the transparency's
//! revealage, times what the refraction left uncovered, times what the
//! depth-of-field composite kept of the sharp frame, recomputed from what it
//! mixed by (`shaders/dof_weights.glsl`); one for each pass the frame does not
//! run. A sample's colour does reach its neighbours' fields too; that light is
//! blurred, and a sharp difference blurred away is what the factor stands for.
//! Where the edges leave a pixel clear, both samples are `F`, and the lit
//! frame's second sample, which was never lit there, is not read.
//!
//! **The shutter** is not among those stages. In a frame that separates, the
//! motion blur runs after the resolve, the draft's order, over the resolved
//! display colour rather than over radiance (`vulkan::motion_blur` has the
//! passes and the trade), and the tonemap decodes its smoothed output in
//! place of the resolve's. It writes images of its own: the S2x it would
//! otherwise overwrite is SMAA 4x's next history.
//!
//! **The display transform** is the tonemap's own, `shaders/tonemap.glsl`, so
//! the frame's exposure, bloom and curve are applied here once, through the
//! separation's variant for the curve the tonemap would have used, and the
//! tonemap node only decodes (`tonemap.frag`'s `ORRIN_ENCODED` variant, which
//! has no curve to vary) what SMAA resolved. Each image is RGB10A2 holding the square root of the display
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
//! **SMAA 4x** (`DeferredResolve::Smaa4x`, a new scene's) is the reference's
//! S2x over time, the draft's TSSMAA: the projection is jittered over two
//! phases even though the temporal resolve is off, and `tssmaa_resolve`
//! blends this frame's S2x half and half with the last frame's, reprojected,
//! so a pixel is resolved from four sample positions.
//!
//! - **The jitters** are the reference's 4x table. Its camera jitters, (0.125,
//!   0.125) and then (-0.125, -0.125) with y up, move the samples a pixel
//!   holds, so with y down phase 0 puts them an eighth right and up and phase
//!   1 left and down (`taa::SMAA_4X_SHIFT`); the projection moves the geometry
//!   the other way. Each phase's samples take that phase's rows of the table,
//!   (5, 3, 1, 3) and (4, 6, 2, 3), then (3, 5, 1, 4) and (6, 4, 2, 4).
//! - **Not recursive.** The history is the last frame's S2x, not the last
//!   resolve, the draft's "no wide resolve": a pixel is two frames old at
//!   most, so nothing smears beyond one frame and no clamp is needed to stop
//!   it. The resolve is the reference's: the history is fetched at the
//!   motion's reprojection and weighed down by how much the pixel's speed
//!   changed between the frames, which is what rejects a surface moving over
//!   another. The speed is kept beside the S2x in an R8 image, as the
//!   reference keeps it in the colour's alpha, which RGB10A2's two bits
//!   cannot hold.
//! - **Rejections.** The sky, which the prepass gave no motion, is
//!   reprojected through both views; where the blended queues drew, whose
//!   motion nothing recorded, the current frame is kept alone; and off-screen
//!   history is ignored. A camera cut, a resize, a first frame and a frame
//!   after one that did not resolve over time all start the history over:
//!   that frame shows its own S2x.
//! - **Hidden history.** The speed is a magnitude, so two surfaces sliding
//!   apart at one speed — either side of the point a turning camera looks at
//!   — leave it unchanged, and what one uncovers would take an echo of the
//!   other. So the draft's depth is kept beside the speed: each pixel's
//!   distance along the view axis, of the farther of its two samples, its
//!   sign set where the pixel was responsive, and of the nearer. An RG16F of
//!   its own rather than one image with the speed, so the speed stays the
//!   reference's eight bits; half precision is a step of 0.05%.
//!   The resolve takes the pixel's nearer sample through the last view, where
//!   it was had it held still, and drops the history if that is more than 2%
//!   farther than the farthest kept in the 3x3 around the reprojected texel:
//!   the surface was behind something there. Only farther: a nearer surface's
//!   reprojection follows it. Nearer now, farther kept and a pixel round
//!   because the phases move silhouettes and alpha-tested gaps a quarter
//!   pixel between frames, and a still frame must blend them all; with one
//!   sample's depth at each end, two pixels of foliage in a still capture
//!   were rejected. A moving surface is judged as if still: one receding by
//!   2% of its distance a frame loses its history to its S2x, never the
//!   reverse. The sky is farther than anything rather than at the far plane,
//!   whose distance a turn changes. A responsive history is dropped unless a
//!   responsive pixel is still within one, so a pane that moved leaves no
//!   edge behind and a still one keeps its 4x.
//! - **Echoes.** The farther kept and the pixel round let through the line
//!   where an uncovering edge was: the old edge's own pixel, whose farther
//!   sample is what is uncovered, and the one inside it, whose neighbour is.
//!   So a history whose nearer sample is more than 2% nearer than the pixel's
//!   is kept only if a nearer sample within a pixel now, through the last
//!   view, is as near: a still edge, a quarter pixel away, keeps its 4x, and
//!   one that moved on leaves nothing. It runs only where the history shows
//!   an edge the pixel does not. What is left is SMAA's own blend: the S2x
//!   mixed the old edge's colour into the pixel beyond it, whose depth is the
//!   uncovered surface's alone, a fainter line that depth cannot tell, and
//!   the draft clamps nothing. Testing the 3x3's nearest instead catches it,
//!   but a still frame then needs a 5x5 round the pixel to keep its 4x,
//!   which lets the line back wherever the edge moved two pixels or less.
//! - The contact shadows' dither cycles over the two phases in such a frame,
//!   since the resolve averages two frames and no more, and holds still in an
//!   S2x frame, which averages none.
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

use std::sync::atomic::{AtomicBool, Ordering};

use crate::gfx::format::{Format, SampleCount};
use crate::gfx::graph::ImageUsage;
use crate::gfx::rhi::{
    Binding, BindingResource, BufferId, ComputePipelineDesc, Device, Encoder, GraphicsPipelineDesc,
    PipelineId, SamplerDesc, SamplerId, TextureDesc, TextureDimension, TextureViewId, Viewport,
};
use crate::gfx::shaders::ShaderId;
use crate::scene::ToneCurve;

use super::taa::FrameView;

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

/// The same for each of SMAA 4x's two phases (`taa::SMAA_4X_SHIFT`): the
/// reference's 4x rows, frame 0's samples 0 and 1 and then frame 1's.
const SUBSAMPLE_INDICES_4X: [[[f32; 4]; 2]; 2] = [
    [[5.0, 3.0, 1.0, 3.0], [4.0, 6.0, 2.0, 3.0]],
    [[3.0, 5.0, 1.0, 4.0], [6.0, 4.0, 2.0, 4.0]],
];

/// How fast a pixel moved, as the reference packs it beside the colour:
/// `sqrt(5 * |velocity|)` in UV units, which saturates where the history is
/// useless anyway.
pub(crate) const SPEED_FORMAT: Format = Format::R8Unorm;

/// Each pixel's distance from the camera along its view axis, its farther
/// sample's negative where it was responsive and its nearer sample's: what
/// the next frame's resolve tells a hidden surface and an old edge by.
pub(crate) const DEPTH_FORMAT: Format = Format::Rg16Float;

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
}

/// What the depth-of-field composite mixed by: the depth, its two fields and
/// its push constants.
pub(super) struct DofInputs {
    pub depth: TextureViewId,
    pub near: TextureViewId,
    pub far: TextureViewId,
    pub constants: [u32; 4],
}

/// What `tssmaa_resolve` reads, as `declare` said it would.
pub(super) struct ResolveInputs {
    pub color: TextureViewId,
    pub history: TextureViewId,
    pub speed_history: TextureViewId,
    pub depth_history: TextureViewId,
    pub velocity: TextureViewId,
    pub depth: TextureViewId,
    /// The G-buffer's depth at both samples.
    pub samples: TextureViewId,
    pub reveal: Option<TextureViewId>,
    pub refraction: Option<TextureViewId>,
}

/// The tonemap's values, which the separation applies in its place.
pub(super) struct Display {
    pub manual_exposure: f32,
    pub auto_exposure: bool,
    pub bloom_strength: f32,
    pub curve: ToneCurve,
}

pub struct SmaaPass {
    separate: PipelineId,
    /// The separation through [`ToneCurve::GranTurismo`], built on the first
    /// frame that asks for it, as the tonemap's is.
    separate_gran_turismo: Option<PipelineId>,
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
    resolve: PipelineId,
    /// SMAA 4x's three pairs, allocated on the first frame that resolves over
    /// time and dropped when one does not.
    history: Option<History>,
    /// Which allocation of each pair this frame writes.
    flip: usize,
    /// Asked for by a camera cut; taken by the next frame over time.
    reset: AtomicBool,
    /// Whether the frame recording now ignores its history.
    reset_now: bool,
}

/// The S2x and the speed and distance beside it, each a pair whose halves
/// swap every frame.
struct History {
    color: [TextureViewId; 2],
    speed: [TextureViewId; 2],
    depth: [TextureViewId; 2],
    extent: [u32; 2],
}

impl History {
    fn views(self) -> impl Iterator<Item = TextureViewId> {
        self.color.into_iter().chain(self.speed).chain(self.depth)
    }
}

/// What SMAA 4x writes this frame and reads from the last.
pub(super) struct TemporalViews {
    pub color: TextureViewId,
    pub history: TextureViewId,
    pub speed: TextureViewId,
    pub speed_history: TextureViewId,
    pub depth: TextureViewId,
    pub depth_history: TextureViewId,
    pub extent: [u32; 2],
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
            separate_gran_turismo: None,
            edges: compute(ShaderId::SmaaEdgesComp),
            weights: compute(ShaderId::SmaaWeightsComp),
            blend: compute(ShaderId::SmaaBlendComp),
            display,
            linear: sampler(true),
            nearest: sampler(false),
            area: table(AREA, AREA_EXTENT, AREA_FORMAT),
            search: table(SEARCH, SEARCH_EXTENT, SEARCH_FORMAT),
            resolve: compute(ShaderId::TssmaaResolveComp),
            history: None,
            flip: 0,
            reset: AtomicBool::new(true),
            reset_now: true,
        }
    }

    /// Builds the separation through `curve` if it is not yet built.
    pub(super) fn build_curve(&mut self, device: &Device, curve: ToneCurve) {
        if curve == ToneCurve::GranTurismo && self.separate_gran_turismo.is_none() {
            self.separate_gran_turismo =
                Some(device.create_compute_pipeline(&ComputePipelineDesc {
                    shader: ShaderId::DeferredSeparateCompGt.into(),
                }));
        }
    }

    /// Drop the history at the next frame over time, for a camera cut.
    pub(super) fn reset(&self) {
        self.reset.store(true, Ordering::Relaxed);
    }

    /// Brings SMAA 4x's pairs up to date for a frame at `extent`, or frees
    /// them for a frame that does not resolve over time. A pair freshly
    /// allocated, a resize, a frame after one that did not resolve over time
    /// and a camera cut each start the history over: that frame shows its own
    /// S2x alone.
    pub(super) fn begin_frame(
        &mut self,
        device: &Device,
        temporal: bool,
        extent: [u32; 2],
    ) -> Option<TemporalViews> {
        if !temporal {
            for view in self.history.take().into_iter().flat_map(History::views) {
                device.destroy_texture(view);
            }
            self.reset.store(true, Ordering::Relaxed);
            return None;
        }
        if self.history.as_ref().is_none_or(|h| h.extent != extent) {
            for view in self.history.take().into_iter().flat_map(History::views) {
                device.destroy_texture(view);
            }
            let allocate = |format| {
                std::array::from_fn(|_| {
                    let texture = device.create_texture(&TextureDesc {
                        format,
                        dimension: TextureDimension::D2,
                        extent: [extent[0], extent[1], 1],
                        mip_levels: 1,
                        array_layers: 1,
                        samples: SampleCount::Sample1,
                        usage: ImageUsage::STORAGE | ImageUsage::SAMPLED,
                        memoryless: false,
                    });
                    // The layout the history is imported entering.
                    device.initialise_sampled(texture);
                    texture
                })
            };
            self.history = Some(History {
                color: allocate(SEPARATED_FORMAT),
                speed: allocate(SPEED_FORMAT),
                depth: allocate(DEPTH_FORMAT),
                extent,
            });
            self.reset.store(true, Ordering::Relaxed);
        }
        self.flip ^= 1;
        self.reset_now = self.reset.swap(false, Ordering::Relaxed);
        let history = self.history.as_ref().expect("allocated above");
        let (written, read) = (self.flip, self.flip ^ 1);
        Some(TemporalViews {
            color: history.color[written],
            history: history.color[read],
            speed: history.speed[written],
            speed_history: history.speed[read],
            depth: history.depth[written],
            depth_history: history.depth[read],
            extent,
        })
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
        let separate = match display.curve {
            ToneCurve::Aces => self.separate,
            ToneCurve::GranTurismo => self
                .separate_gran_turismo
                .expect("build_curve builds the curve's separation"),
        };
        let set = device.create_bind_group(
            separate,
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
            ],
        );
        let queues = [
            (inputs.reveal.is_some(), BLENDED),
            (inputs.refraction.is_some(), REFRACTED),
            (inputs.dof.is_some(), FOCUSED),
        ]
        .into_iter()
        .filter(|(ran, _)| *ran)
        .fold(0, |bits, (_, bit)| bits | bit);
        let [coc_scale, focus_distance, near, far] =
            inputs.dof.as_ref().map_or([0; 4], |dof| dof.constants);

        encoder.bind_pipeline(separate);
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
        phase: Option<usize>,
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
        let rows = phase.map_or(&SUBSAMPLE_INDICES, |phase| &SUBSAMPLE_INDICES_4X[phase]);
        let indices: [u32; 8] = std::array::from_fn(|word| rows[word / 4][word % 4].to_bits());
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

    /// SMAA 4x: this frame's S2x `color` blended with last frame's reprojected,
    /// into `output`, and this frame's speed and distance into `kept`'s two for
    /// the next.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_resolve(
        &self,
        device: &Device,
        encoder: &mut Encoder,
        view: &FrameView,
        inputs: &ResolveInputs,
        kept: [TextureViewId; 2],
        output: TextureViewId,
    ) {
        let [speed, depth] = kept;
        let mut words = [0u32; 40];
        let matrices = [
            view.unjittered_view_proj.inverse().to_cols_array_2d(),
            view.prev_view_proj.to_cols_array_2d(),
        ];
        for (word, float) in words.iter_mut().zip(matrices.iter().flatten().flatten()) {
            *word = float.to_bits();
        }
        words[32] = self.reset_now as u32;
        words[33] = if inputs.reveal.is_some() { BLENDED } else { 0 }
            | if inputs.refraction.is_some() {
                REFRACTED
            } else {
                0
            };
        words[36] = view.jitter.x.to_bits();
        words[37] = view.jitter.y.to_bits();
        let uniforms = device.upload_uniform(&words);
        let texture = |binding, view| Binding {
            binding,
            resource: BindingResource::Texture(view),
        };
        let set = device.create_bind_group(
            self.resolve,
            0,
            &[
                texture(0, inputs.color),
                self.sampled(1, inputs.history, false),
                self.sampled(2, inputs.speed_history, false),
                texture(3, inputs.velocity),
                texture(4, inputs.depth),
                texture(5, inputs.reveal.unwrap_or(inputs.speed_history)),
                texture(6, inputs.refraction.unwrap_or(inputs.speed_history)),
                Binding {
                    binding: 7,
                    resource: BindingResource::StorageTexture(output),
                },
                Binding {
                    binding: 8,
                    resource: BindingResource::StorageTexture(speed),
                },
                Binding {
                    binding: 9,
                    resource: BindingResource::UniformBuffer(uniforms),
                },
                texture(10, inputs.depth_history),
                texture(12, inputs.samples),
                Binding {
                    binding: 11,
                    resource: BindingResource::StorageTexture(depth),
                },
            ],
        );
        encoder.bind_pipeline(self.resolve);
        encoder.bind_group(0, set);
        Self::dispatch(device, encoder, output, 1);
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
