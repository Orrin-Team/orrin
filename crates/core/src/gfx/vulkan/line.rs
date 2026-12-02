//! Debug-line overlay pass.
//!
//! Draws the engine's per-frame [`DebugLine`] buffer as GPU line primitives into
//! the forward (HDR) render pass, right after the scene geometry. Sharing that
//! subpass is deliberate: the pass reuses the existing depth buffer, so debug
//! lines are correctly *occluded* by scene geometry, and it reuses the camera
//! view-projection. The one accepted cost is colour: the forward target is HDR
//! and tonemapped downstream, so a line's on-screen colour drifts from the exact
//! RGBA the script requested. Drawing post-tonemap would fix the colour but lose
//! depth occlusion — see the design notes on the issue.
//!
//! A deferred frame has no forward pass. It draws the lines in its sky's node,
//! after the sky and against the G-buffer's depth, which is the depth the
//! forward pass would have tested them against (`vulkan::deferred`).

use crate::gfx::format::{Format, SampleCount};
use crate::gfx::rhi::{
    CullMode, DepthTest, Device, Encoder, GraphicsPipelineDesc, PipelineId, Topology,
    VertexAttribute, VertexFormat, VertexStream, Viewport,
};
use crate::gfx::shaders::ShaderId;
use crate::scene::DebugLine;

use super::MSAA_SAMPLES;
use super::forward::ForwardTargets;
use super::swapchain::DEPTH_FORMAT;
use super::taa::FrameView;

/// One endpoint of a debug line: world-space position + RGBA colour. Two of
/// these make a segment, drawn with `PrimitiveTopology::LineList`.
#[derive(Clone, Copy)]
#[cfg_attr(
    test,
    derive(
        vulkano::buffer::BufferContents,
        vulkano::pipeline::graphics::vertex_input::Vertex
    )
)]
#[repr(C)]
pub struct LineVertex {
    #[cfg_attr(test, format(R32G32B32_SFLOAT))]
    pub position: [f32; 3],
    #[cfg_attr(test, format(R32G32B32A32_SFLOAT))]
    pub color: [f32; 4],
}

impl LineVertex {
    /// This stream as the RHI describes it; a test holds it against the layout
    /// the `Vertex` derive produces.
    pub const STREAM: VertexStream = VertexStream {
        stride: 28,
        per_instance: false,
        attributes: &[
            VertexAttribute {
                name: "position",
                format: VertexFormat::Float3,
                offset: 0,
            },
            VertexAttribute {
                name: "color",
                format: VertexFormat::Float4,
                offset: 12,
            },
        ],
    };
}

pub struct LinePass {
    /// Indexed `[msaa][subsurface]`, matching the four shapes of
    /// [`ForwardTargets`]: two sample counts, each with and without the
    /// diffusible colour target.
    pipelines: [[PipelineId; 2]; 2],
}

impl LinePass {
    /// Build one line pipeline per forward target shape.
    pub fn new(device: &Device, targets: &ForwardTargets) -> Self {
        let pipeline = |msaa: bool, subsurface: bool| {
            device.create_graphics_pipeline(&GraphicsPipelineDesc {
                // A description carries formats, not a sample count, and a
                // pipeline whose count disagrees with the attachments it is used
                // with is invalid. The two travel together from `ForwardTargets`.
                samples: if msaa {
                    MSAA_SAMPLES
                } else {
                    SampleCount::Sample1
                },
                // Masked past the first attachment: this shader declares one
                // output, and the subsurface target shape has two. See
                // `GraphicsPipelineDesc::mask_extra_attachments`.
                mask_extra_attachments: true,
                ..line_desc(&targets.colors(msaa, subsurface), DEPTH_FORMAT)
            })
        };
        Self {
            pipelines: [
                [pipeline(false, false), pipeline(false, true)],
                [pipeline(true, false), pipeline(true, true)],
            ],
        }
    }

    /// The lines against the forward pass's target shape, whichever one the
    /// executor opened the rendering instance with.
    pub fn pipeline(&self, msaa: bool, subsurface: bool) -> PipelineId {
        self.pipelines[msaa as usize][subsurface as usize]
    }

    /// Record the lines with `pipeline`: one of [`Self::pipeline`], or the
    /// deferred frame's, built from [`line_desc`] against its depth.
    pub fn record(
        &self,
        device: &Device,
        builder: &mut Encoder,
        pipeline: PipelineId,
        lines: &[DebugLine],
        view: &FrameView,
        extent: [u32; 2],
    ) {
        if lines.is_empty() {
            return;
        }

        // Flatten each segment into its two endpoints for `LineList` topology.
        let mut bytes = Vec::with_capacity(lines.len() * 2 * LineVertex::STREAM.stride as usize);
        for line in lines {
            for end in [line.from, line.to] {
                for float in end.to_array().iter().chain(&line.color) {
                    bytes.extend_from_slice(&float.to_ne_bytes());
                }
            }
        }
        let buffer = device.upload_vertices(&bytes);

        // The frame's jittered view-projection, so a line lands on the same
        // subpixel as the geometry it is drawn against.
        let mut words = [0u32; 16];
        for (word, float) in words
            .iter_mut()
            .zip(view.view_proj.to_cols_array_2d().iter().flatten())
        {
            *word = float.to_bits();
        }

        builder.set_viewport(Viewport {
            origin: [0.0, 0.0],
            extent: [extent[0] as f32, extent[1] as f32],
            depth_range: [0.0, 1.0],
        });
        builder.bind_pipeline(pipeline);
        builder.push_constants(&words);
        builder.bind_vertex_buffer(buffer);
        builder.draw(lines.len() as u32 * 2, 1, 0, 0);
    }
}

/// The lines over `colors`, tested against a `depth_format` depth and never
/// writing it: what each target shape adds its sample state to.
pub(super) fn line_desc(colors: &[Format], depth_format: Format) -> GraphicsPipelineDesc<'_> {
    GraphicsPipelineDesc {
        vertex_streams: &[LineVertex::STREAM],
        cull: CullMode::None,
        // Tested against the scene, never written.
        depth_test: Some(DepthTest {
            write: false,
            compare: crate::gfx::depth::NEARER,
        }),
        depth_format: Some(depth_format),
        topology: Topology::Lines,
        ..GraphicsPipelineDesc::fullscreen(ShaderId::LineVert, ShaderId::LineFrag, colors)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vulkano::pipeline::graphics::vertex_input::Vertex as _;

    #[test]
    fn the_line_stream_matches_its_derived_layout() {
        let derived = LineVertex::per_vertex();
        assert_eq!(LineVertex::STREAM.stride, derived.stride);
        for attribute in LineVertex::STREAM.attributes {
            assert_eq!(
                derived.members[attribute.name].offset, attribute.offset,
                "{}",
                attribute.name
            );
        }
        assert_eq!(LineVertex::STREAM.attributes.len(), derived.members.len());
    }
}
