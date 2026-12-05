//! Motion blur: a tile-max velocity pyramid, then a reconstruction gather.
//!
//! The two tile passes exist to answer one question cheaply — "is anything near
//! this pixel moving fast?" — because the honest answer is what separates blur
//! that bleeds past a silhouette from blur that stops dead at one. A pixel of
//! still background beside a fast object has no motion of its own, so a gather
//! driven by per-pixel velocity leaves it sharp and the object cut out against
//! it. Driving the gather by the neighbourhood's strongest motion instead, and
//! letting each tap argue for itself, is the reconstruction of McGuire et al.
//! (2012) that both Unreal and HDRP ship.
//!
//! They cost almost nothing: the first pass reads each velocity texel once
//! across the whole frame, and the second runs over an image a two-hundred-and-
//! fifty-sixth the size.
//!
//! **Where it runs.** In every frame but one kind, the three passes sit in the
//! HDR chain after the lens and before the metering and the bloom, and blur
//! radiance. A deferred frame that separates its samples (`vulkan::smaa`)
//! follows the Threat Interactive draft instead, and blurs after the
//! antialiasing, over the resolved display colour:
//!
//! - `motion_blur_pack` computes each pixel's blur vector as the tile pass
//!   does, applies the draft's depth rule, and writes it with the pixel's
//!   distance into one RGBA16F image while it takes the tile maxima of the
//!   same vectors, so the gathers never follow a tile vector no pixel holds.
//!   The rule: a pixel whose motion is within half a pixel of what the camera
//!   alone gives its depth is not moving on its own, and is blurred less the
//!   farther it is, fully to half [`MotionBlurSettings::depth_limit`] and not
//!   at all past it, the sky never. RGBA16F rather than the draft's
//!   R11G11B10: those floats have no sign, so a vector would need a bias that
//!   costs the short ones their direction, and a ten-bit float steps a
//!   distance by 3% of it, a third of a metre at ten, where the gathers tell
//!   foreground from background over a tenth. It is also the storage format
//!   every device has, where RG16F is optional.
//! - `motion_blur_neighbour_max`, as everywhere.
//! - `motion_blur_gather` walks the dominant vector in four mirrored pairs of
//!   uniform taps with no noise, the draft's "noiseless sampling", weighed by
//!   Jimenez's improved sample contribution (`motion_blur_display.comp`), and
//!   `motion_blur_smooth` runs it again over that output across one of its
//!   tap spacings, so the two sample a streak at sixty-four positions. Both
//!   decode the square-root colour, blend in linear display light and encode
//!   again; a pixel with nothing near it moving half a pixel copies its texel,
//!   so a frame at rest is the frame SMAA resolved. Each writes an image of
//!   its own, where the draft overwrites the S2x, because SMAA 4x reads that
//!   as the next frame's history.
//!
//! The trade is the draft's. Blurred after the curve, a streaked highlight is
//! spread as the display shows it, already compressed, and comes out dimmer
//! than a streak of radiance would before the curve, and the metering and the
//! bloom see the frame unblurred. What it buys is that the samples are
//! separated, displayed and resolved from a sharp frame, so SMAA finds every
//! edge before the shutter softens it, and no sample's difference has to be
//! carried through a gather of radiance.

use crate::gfx::format::Format;
use crate::gfx::rhi::{
    Binding, BindingResource, BufferId, ComputePipelineDesc, Device, Encoder, PipelineId,
    SamplerDesc, SamplerId, TextureViewId,
};
use crate::gfx::shaders::ShaderId;
use crate::scene::{Camera, MotionBlurSettings};

use super::taa::FrameView;

/// Side of the compute workgroup for every pass here.
const TILE: u32 = 8;

/// How many times the frame is halved to reach the tile grid, so a tile is 16
/// pixels across.
///
/// A shift because that is how the graph sizes an image, and 16 rather than the
/// 20 the paper uses for the same reason: the level has to land on exactly the
/// size successive halvings produce, or the tile a pixel computes for itself is
/// not the texel it reads.
pub(super) const TILE_SHIFT: u32 = 4;

/// The longest streak the reconstruction will draw, in pixels.
///
/// Twice a tile, and that factor is load-bearing rather than generous: the
/// gather spreads a vector half its length either side of centre, so a
/// two-tile vector reaches exactly one tile — which is precisely the ring the
/// neighbour-max pass dilates over. Raising this without widening that dilation
/// would let a fast object's blur cross into a tile that never heard about it,
/// and the tile grid would print itself on the frame.
const MAX_BLUR_PIXELS: f32 = (2 << TILE_SHIFT) as f32;

/// The uniforms both the tile pass and the gather bind, as the words of their
/// std140 block: `inv_view_proj`, `prev_view_proj`, then `params` — x = shutter
/// fraction, y = max blur radius in pixels, z = near, w = far — and the output
/// extent and the depth limit. A buffer rather than push constants because two
/// mat4s alone fill the guaranteed 128-byte push range.
const UBO_WORDS: usize = 40;

/// Each pixel's blur vector in pixels and its distance in metres, in a frame
/// that blurs after its antialiasing.
pub(super) const PACKED_FORMAT: Format = Format::Rgba16Float;

#[derive(Clone, Copy)]
struct DisplayPipelines {
    pack: PipelineId,
    gather: PipelineId,
}

pub struct MotionBlurPass {
    tile_max_pipeline: PipelineId,
    neighbour_max_pipeline: PipelineId,
    gather_pipeline: PipelineId,
    /// The packing pass and the gather over display colour, built on the
    /// first frame that blurs after its antialiasing.
    display: Option<DisplayPipelines>,
    /// Nearest throughout. Velocity and depth interpolated across a silhouette
    /// describe a surface that is not there, and a tile maximum averaged with
    /// its neighbour is no longer a maximum.
    nearest_clamp: SamplerId,
    settings: MotionBlurSettings,
    near: f32,
    far: f32,
    extent: [u32; 2],
}

impl MotionBlurPass {
    pub fn new(device: &Device) -> Self {
        let pipeline = |shader: ShaderId| {
            device.create_compute_pipeline(&ComputePipelineDesc {
                shader: shader.into(),
            })
        };
        let tile_max_pipeline = pipeline(ShaderId::MotionBlurTileMaxComp);
        let neighbour_max_pipeline = pipeline(ShaderId::MotionBlurNeighbourMaxComp);
        let gather_pipeline = pipeline(ShaderId::MotionBlurGatherComp);

        let nearest_clamp = device.create_sampler(SamplerDesc {
            linear: false,
            mipmap_linear: false,
            repeat: false,
            compare: false,
            anisotropy: None,
            max_lod: Some(0.0),
            lod_bias: 0.0,
        });

        Self {
            tile_max_pipeline,
            neighbour_max_pipeline,
            gather_pipeline,
            display: None,
            nearest_clamp,
            settings: MotionBlurSettings::default(),
            near: 0.1,
            far: 1000.0,
            extent: [1, 1],
        }
    }

    /// `extent` is the output's, which the blur is measured across whatever
    /// extent the motion vectors were drawn at.
    pub fn begin_frame(
        &mut self,
        settings: &MotionBlurSettings,
        camera: &Camera,
        extent: [u32; 2],
    ) {
        self.settings = *settings;
        self.extent = extent;
        self.near = camera.near;
        self.far = camera.far;
    }

    /// The uniforms both the tile pass and the gather bind.
    ///
    /// One description of the frame's motion, allocated per pass rather than
    /// shared, because the two record at different points in the frame — but
    /// derived from the same [`FrameView`], so they cannot disagree about where
    /// the sky went.
    fn uniforms(&self, device: &Device, view: &FrameView) -> BufferId {
        // Unjittered, so the sky's reprojection agrees with the motion vectors the
        // prepass wrote — those are unjittered too.
        let matrices = [
            view.unjittered_view_proj.inverse().to_cols_array_2d(),
            view.prev_view_proj.to_cols_array_2d(),
        ];
        let params = [
            self.settings.shutter_fraction(),
            MAX_BLUR_PIXELS,
            self.near,
            self.far,
            self.extent[0] as f32,
            self.extent[1] as f32,
            // Above zero, which `smoothstep` cannot take as both its edges.
            self.settings.depth_limit.clamp(0.01, f32::MAX),
            0.0,
        ];
        let mut words = [0u32; UBO_WORDS];
        for (word, float) in words
            .iter_mut()
            .zip(matrices.iter().flatten().flatten().chain(&params))
        {
            *word = float.to_bits();
        }
        device.upload_uniform(&words)
    }

    pub(super) fn record_tile_max(
        &self,
        device: &Device,
        builder: &mut Encoder,
        view: &FrameView,
        velocity: TextureViewId,
        depth: TextureViewId,
        target: TextureViewId,
    ) {
        let sampled = |binding, view| Binding {
            binding,
            resource: BindingResource::SampledTexture {
                view,
                sampler: self.nearest_clamp,
            },
        };
        let set = device.create_transient_bind_group(
            self.tile_max_pipeline,
            0,
            &[
                sampled(0, velocity),
                sampled(1, depth),
                Binding {
                    binding: 2,
                    resource: BindingResource::StorageTexture(target),
                },
                Binding {
                    binding: 3,
                    resource: BindingResource::UniformBuffer(self.uniforms(device, view)),
                },
            ],
        );

        builder.bind_pipeline(self.tile_max_pipeline);
        builder.bind_group(0, set);
        // One group per tile — see the shader — where every other pass here is
        // one invocation per texel of its target.
        let tiles = device.view_extent(target);
        builder.dispatch([tiles[0], tiles[1], 1]);
    }

    pub fn record_neighbour_max(
        &self,
        device: &Device,
        builder: &mut Encoder,
        tiles: TextureViewId,
        target: TextureViewId,
    ) {
        let set = device.create_bind_group(
            self.neighbour_max_pipeline,
            0,
            &[
                Binding {
                    binding: 0,
                    resource: BindingResource::SampledTexture {
                        view: tiles,
                        sampler: self.nearest_clamp,
                    },
                },
                Binding {
                    binding: 1,
                    resource: BindingResource::StorageTexture(target),
                },
            ],
        );

        builder.bind_pipeline(self.neighbour_max_pipeline);
        builder.bind_group(0, set);
        dispatch_over(device, builder, target);
    }

    /// Builds the passes that blur after the antialiasing, once.
    pub(super) fn build_display(&mut self, device: &Device) {
        if self.display.is_none() {
            let pipeline = |shader: ShaderId| {
                device.create_compute_pipeline(&ComputePipelineDesc {
                    shader: shader.into(),
                })
            };
            self.display = Some(DisplayPipelines {
                pack: pipeline(ShaderId::MotionBlurPackComp),
                gather: pipeline(ShaderId::MotionBlurDisplayComp),
            });
        }
    }

    fn display_pipelines(&self) -> DisplayPipelines {
        self.display
            .expect("a frame that blurs after its antialiasing builds its passes")
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_gather(
        &self,
        device: &Device,
        builder: &mut Encoder,
        view: &FrameView,
        color: TextureViewId,
        velocity: TextureViewId,
        depth: TextureViewId,
        neighbour: TextureViewId,
        target: TextureViewId,
    ) {
        let sampled = |binding, view| Binding {
            binding,
            resource: BindingResource::SampledTexture {
                view,
                sampler: self.nearest_clamp,
            },
        };
        let set = device.create_transient_bind_group(
            self.gather_pipeline,
            0,
            &[
                sampled(0, color),
                sampled(1, velocity),
                sampled(2, depth),
                sampled(3, neighbour),
                Binding {
                    binding: 4,
                    resource: BindingResource::StorageTexture(target),
                },
                Binding {
                    binding: 5,
                    resource: BindingResource::UniformBuffer(self.uniforms(device, view)),
                },
            ],
        );

        builder.bind_pipeline(self.gather_pipeline);
        builder.bind_group(0, set);
        dispatch_over(device, builder, target);
    }

    /// Each pixel's vector and distance into `packed`, and the tile maxima of
    /// those vectors into `tiles`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_pack(
        &self,
        device: &Device,
        builder: &mut Encoder,
        view: &FrameView,
        velocity: TextureViewId,
        depth: TextureViewId,
        packed: TextureViewId,
        tiles: TextureViewId,
    ) {
        let pipeline = self.display_pipelines().pack;
        let sampled = |binding, view| Binding {
            binding,
            resource: BindingResource::SampledTexture {
                view,
                sampler: self.nearest_clamp,
            },
        };
        let set = device.create_transient_bind_group(
            pipeline,
            0,
            &[
                sampled(0, velocity),
                sampled(1, depth),
                Binding {
                    binding: 2,
                    resource: BindingResource::StorageTexture(tiles),
                },
                Binding {
                    binding: 3,
                    resource: BindingResource::UniformBuffer(self.uniforms(device, view)),
                },
                Binding {
                    binding: 4,
                    resource: BindingResource::StorageTexture(packed),
                },
            ],
        );

        builder.bind_pipeline(pipeline);
        builder.bind_group(0, set);
        let tiles = device.view_extent(tiles);
        builder.dispatch([tiles[0], tiles[1], 1]);
    }

    /// The gather over the resolved display colour `color` into `target`, or
    /// with `smoothing`, the pass over the gather's output.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_display(
        &self,
        device: &Device,
        builder: &mut Encoder,
        color: TextureViewId,
        packed: TextureViewId,
        neighbour: TextureViewId,
        target: TextureViewId,
        smoothing: bool,
    ) {
        let pipeline = self.display_pipelines().gather;
        let texture = |binding, view| Binding {
            binding,
            resource: BindingResource::Texture(view),
        };
        let set = device.create_transient_bind_group(
            pipeline,
            0,
            &[
                texture(0, color),
                texture(1, packed),
                texture(2, neighbour),
                Binding {
                    binding: 3,
                    resource: BindingResource::StorageTexture(target),
                },
            ],
        );

        builder.bind_pipeline(pipeline);
        builder.bind_group(0, set);
        builder.push_constants(&[smoothing as u32]);
        dispatch_over(device, builder, target);
    }
}

fn dispatch_over(device: &Device, builder: &mut Encoder, target: TextureViewId) {
    let extent = device.view_extent(target);
    builder.dispatch([extent[0].div_ceil(TILE), extent[1].div_ceil(TILE), 1]);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tile shift, the blur cap and the shader's `TILE` are one fact spread
    /// across three files, and the reconstruction is only seamless while they
    /// agree: the gather reaches half a vector, so the cap has to be exactly the
    /// two tiles the neighbour-max pass dilates one ring over.
    #[test]
    fn the_blur_cap_reaches_exactly_the_dilated_ring() {
        let tile = (1u32 << TILE_SHIFT) as f32;
        assert_eq!(tile, 16.0, "the shaders declare a 16-pixel tile");
        assert_eq!(MAX_BLUR_PIXELS * 0.5, tile);
    }
}
