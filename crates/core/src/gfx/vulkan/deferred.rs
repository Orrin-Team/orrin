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
//! model for the ambient light and the irradiance volumes',
//! stencil-tested `EQUAL` against it, reading only the G-buffer and the
//! frame's screen-space terms. Its diffuse radiance is added onto
//! the emissive target in place, which is why the basepass writes emission as
//! radiance; its specular radiance goes to a target of its own. They are kept
//! apart because the draft keeps them apart — what reads diffuse light alone,
//! a subsurface diffusion, must not spread a highlight with it. The depth the
//! lighting reconstructs positions from is the basepass's own, the prepass's
//! image, since the G-buffer's copy is attached for the stencil test; and the
//! flat one rather than the detail depth (`vulkan::gbuffer`), since the shadow
//! maps hold the flat geometry.
//!
//! **The sun** follows, as the draft lights its directional light: its shadow
//! projected first into a screen-space mask at the frame's resolution
//! (`deferred_shadow_mask`), then one full-screen triangle per model adding
//! the sun through the same lobe functions, reading the mask where it would
//! have made the lookups. The mask's red is the shadow on a surface, the
//! cascades times the contact shadows as the forward pass takes it, drawn over
//! every surface pixel; its green is the shadow behind a scattering one, which
//! the subsurface model transmits through, added by a second draw tested to
//! that model, which reads the thickness from the material table — the
//! draft's several draws. Eight bits a channel are the draft's, and enough: a
//! penumbra is a ramp the tonemapped frame crosses in a few dozen steps, and a
//! sixteen-bit mask was measured to give the same picture. The mask is zero
//! on every surface the sun adds nothing to: on a face turned from it,
//! whose lobes it leaves dark whatever the mask says, and where its channels
//! miss. Off the surfaces it is not cleared and holds nothing defined, since
//! every draw that reads it is stencil-tested to them. The mask's node attaches the stencil as one that writes it, though
//! it only tests: the graph orders an image's reads after all of its writes,
//! and the light volumes write it after.
//!
//! That zero keeps the sun's draws off a pixel in full shadow, as the draft
//! suggests. A full-screen draw marks every surface pixel whose mask is not
//! zero with a count of one in the stencil's low nibble, and the sun's draws
//! test `EQUAL` against the model and that count and take it back to zero as a
//! light's draws do, so the volumes after them count from nothing. Measured on
//! the stress scene at 1080p on an integrated Radeon, against the same draws
//! tested on the model alone, the mark took 0.8 ms off the frame. A sun with no shadow and in both
//! kept channels is drawn by variants that read no mask, with neither the mask
//! nor the mark; one with no light or in neither channel is not drawn
//! ([`SunDraw`]). The draft's Crysis 3 mask, a pass per cascade cut to that
//! cascade's depths, is not done: the lookup here picks its view by radial
//! distance, blends across the seam and searches outward from it for the
//! caster's height, so one pixel reads several views whichever draw it is in.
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
//! falloff, cone, shadow lookup and lobe functions, picked by a push constant.
//! A light with no shadow this frame is lit by variants with the lookups
//! compiled out, as the draft splits shadowed lights from the rest.
//!
//! **A light's channels are tested by its volume**, where the draft would have
//! them. The G-buffer keeps two of an object's channels, beside its normal. A
//! light in neither is not drawn at all, and one in both counts every pixel
//! its volume covers; one in only one is drawn through a volume whose shader
//! reads those two bits and discards the pixels of an object it does not
//! light, so they are never counted, no lighting draw touches them, and none
//! is left to take back. The discard keeps the stencil as it was only because
//! the tests then run after the shader, which is the only cost: a restricted
//! light's volume loses early depth and stencil testing. The sun's are tested
//! by its mask under the same rule: in both, it lights every surface; in only
//! one, the mask reads the two bits and leaves the pixels it does not light at
//! zero. An object in neither kept channel, whose pixels say nothing of the
//! higher ones it is in, is lit by every light in both and by no other, where
//! forward lights it by any light it shares a channel with.
//!
//! A light costs one volume draw and five triangles. A pixel pays only for the
//! lights whose reach it is inside, with no list to walk and no light tested
//! and rejected, which is where this beats the forward pass's cluster loop;
//! with hundreds of lights the draws and their state changes cost more than
//! the loop does. The clustered lists are still built every frame, for the
//! transparency and the refraction, which light through `shading.glsl`; only
//! the deferred opaque lighting stops reading them.
//!
//! So the state a light changes is kept to what must change. Every pipeline
//! that lights shares one layout, the coat's local variant's, which holds all
//! seven G-buffer bindings and the light's push constants, and every variant is
//! built against it whether or not it reads all of it; the mask's pass takes
//! it too. A layout holds what its shaders read and none reads both the mask
//! and a light, so the G-buffer set is lifted from the coat's sun variant,
//! built for that alone. The six sets are then
//! bound once a pass: Vulkan keeps a set bound across pipelines whose layouts
//! are compatible, which they are by being one, and binding a volume's
//! pipeline between them disturbs nothing it does not bind. Only a channel
//! tested volume binds a set of its own, after which the next light's draws
//! bind the six again. What is left per light is a pipeline and a stencil
//! reference per model, one push of the light and the volume's draw. The five
//! draws are not skipped for a model the frame has no pixel of, for the reason
//! above.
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
//! pass clears to when no skybox will draw there. The frame's colour stays the packed `HDR_FORMAT` the forward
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
//! In a frame drawn at two samples it also reads the edges the multisampled
//! resolve found (`vulkan::gbuffer`), for a debug view that paints them.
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
//! **Clears** are the draft's: only what a later pass reads where no draw
//! wrote it. The specular target and the sun's mask are written over every
//! surface pixel by an unblended full-screen draw before anything adds to
//! them and are read only through the stencil, so neither is cleared and
//! the sky's pixels in both are undefined; the frame's colour is cleared only
//! for a sky with no skybox. `vulkan::rendering` gives each attachment's
//! reason.
//!
//! Built with the basepass, on the first frame that asks for the deferred path.

use std::ops::Range;

use glam::Mat4;

use crate::gfx::DirectionalLight;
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

const SUBSURFACE: usize = 5;

/// Each model's ambient variant of `deferred_light.frag`, in model order.
const LIGHTING: [ShaderId; MODELS] = [
    ShaderId::DeferredLightFrag,
    ShaderId::DeferredLightFragClearCoat,
    ShaderId::DeferredLightFragSheen,
    ShaderId::DeferredLightFragAnisotropy,
    ShaderId::DeferredLightFragSubsurface,
];

/// Each model's variant that adds the sun, in model order: for a sun with no
/// mask this frame, then for one with.
const SUN_LIGHTING: [[ShaderId; MODELS]; 2] = [
    [
        ShaderId::DeferredLightFragSunUnshadowed,
        ShaderId::DeferredLightFragSunClearCoatUnshadowed,
        ShaderId::DeferredLightFragSunSheenUnshadowed,
        ShaderId::DeferredLightFragSunAnisotropyUnshadowed,
        ShaderId::DeferredLightFragSunSubsurfaceUnshadowed,
    ],
    [
        ShaderId::DeferredLightFragSun,
        ShaderId::DeferredLightFragSunClearCoat,
        ShaderId::DeferredLightFragSunSheen,
        ShaderId::DeferredLightFragSunAnisotropy,
        ShaderId::DeferredLightFragSunSubsurface,
    ],
];
const SUN_SUBSURFACE_DIFFUSED: [ShaderId; 2] = [
    ShaderId::DeferredLightFragSunSubsurfaceDiffusedUnshadowed,
    ShaderId::DeferredLightFragSunSubsurfaceDiffused,
];

/// Each model's variant that adds one point or spot light, in model order:
/// for a light with no shadow this frame, then for one with.
const LOCAL_LIGHTING: [[ShaderId; MODELS]; 2] = [
    [
        ShaderId::DeferredLightFragLocalUnshadowed,
        ShaderId::DeferredLightFragLocalClearCoatUnshadowed,
        ShaderId::DeferredLightFragLocalSheenUnshadowed,
        ShaderId::DeferredLightFragLocalAnisotropyUnshadowed,
        ShaderId::DeferredLightFragLocalSubsurfaceUnshadowed,
    ],
    [
        ShaderId::DeferredLightFragLocal,
        ShaderId::DeferredLightFragLocalClearCoat,
        ShaderId::DeferredLightFragLocalSheen,
        ShaderId::DeferredLightFragLocalAnisotropy,
        ShaderId::DeferredLightFragLocalSubsurface,
    ],
];
const LOCAL_SUBSURFACE_DIFFUSED: [ShaderId; 2] = [
    ShaderId::DeferredLightFragLocalSubsurfaceDiffusedUnshadowed,
    ShaderId::DeferredLightFragLocalSubsurfaceDiffused,
];

/// The variant whose layout every lighting draw shares: it reads six of the
/// G-buffer set's seven bindings and the light's push constants, and takes
/// the set itself from [`SET_SOURCE`].
const LAYOUT_SOURCE: ShaderId = ShaderId::DeferredLightFragLocalClearCoat;

/// The variant that reads all seven of the G-buffer set's bindings, the
/// shadow mask with the rest, and pushes nothing.
const SET_SOURCE: ShaderId = ShaderId::DeferredLightFragSunClearCoat;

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

/// The sun's shadow mask: `r` its shadow on a surface, `g` behind a
/// scattering one, as `deferred_light.frag`'s `ORRIN_SHADOW_MASK` writes them.
pub(super) const SHADOW_MASK_FORMAT: Format = Format::Rg8Unorm;

fn model_reference(model: usize) -> u8 {
    (model as u8) << 4
}

/// How the deferred lighting adds the sun this frame.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum SunDraw {
    /// It adds nothing: no light, or in neither of the G-buffer's channels.
    None,
    /// Through its own draws with nothing to read: no shadow, and both
    /// channels.
    Unmasked,
    /// Through the shadow mask, which holds its shadow and its channel test.
    Masked,
}

impl SunDraw {
    /// `shadowed` is whether anything shadows it this frame: its cascades at
    /// a strength above zero, or the contact shadows.
    pub fn new(sun: &DirectionalLight, shadowed: bool) -> Self {
        let channels = sun.channels & light_volumes::KEPT_CHANNELS;
        if channels == 0 || sun.illuminance <= 0.0 {
            Self::None
        } else if shadowed || channels != light_volumes::KEPT_CHANNELS {
            Self::Masked
        } else {
            Self::Unmasked
        }
    }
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
    /// The sun's shadow mask, where the frame has one.
    pub shadow_mask: Option<TextureViewId>,
}

pub(super) struct DeferredPass {
    stencil: PipelineId,
    /// The layout of every pipeline below that lights.
    layout: PipelineId,
    /// Indexed by shading model less one: each model's ambient light.
    lighting: [PipelineId; MODELS],
    /// The sun's shadow on every surface, then behind a scattering one.
    shadow_mask: [PipelineId; 2],
    /// Indexed by whether the frame has a shadow mask, then as `lighting`:
    /// each model's sun.
    sun: [[PipelineId; MODELS]; 2],
    /// The subsurface model's, in a frame that diffuses its diffuse light
    /// afterwards, whose wrap gives way to the diffusion as the forward
    /// pass's does.
    sun_subsurface_diffused: [PipelineId; 2],
    /// Marks the pixels the mask leaves the sun any light on.
    sun_mark: PipelineId,
    /// A light's volume, counted into the stencil's low nibble.
    volume: PipelineId,
    /// The volume of a light in one of the G-buffer's two channels, which
    /// leaves the pixels of the other uncounted.
    volume_channels: PipelineId,
    /// Indexed by whether the light has a shadow this frame, then as
    /// `lighting`: each model's lighting by one light, inside its volume.
    local: [[PipelineId; MODELS]; 2],
    local_subsurface_diffused: [PipelineId; 2],
    volume_vertices: BufferId,
    sphere: Range<u32>,
    cone: Range<u32>,
    composite: PipelineId,
    /// The composite that paints a two-sample frame's edges, built on the
    /// first such frame.
    composite_edges: Option<PipelineId>,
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
        // A model's pixels inside the volume, each taken back to zero as it
        // is lit, so the next light's volume counts from nothing. Added onto
        // both targets, which the ambient draws wrote.
        let local_desc = |shader: ShaderId| GraphicsPipelineDesc {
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
        };
        // Compatible layouts need the same push constant ranges as well as
        // the same sets, so even the ambient variants, which push nothing,
        // take this one. A layout holds what its shaders read, and no one
        // variant reads both the mask and a light, so the set comes from one
        // that reads the mask, built for nothing else.
        let set_source = device.create_graphics_pipeline(&GraphicsPipelineDesc {
            layout_prefix_from: Some((forward.layout_source(), FORWARD_SETS)),
            ..GraphicsPipelineDesc::fullscreen(
                ShaderId::FullscreenVert,
                SET_SOURCE,
                &[EMISSIVE_FORMAT, SPECULAR_FORMAT],
            )
        });
        let layout = device.create_graphics_pipeline(&GraphicsPipelineDesc {
            layout_prefix_from: Some((set_source, GBUFFER_SET + 1)),
            ..local_desc(LAYOUT_SOURCE)
        });
        device.destroy_pipeline(set_source);
        let local = |shader: ShaderId| {
            if shader == LAYOUT_SOURCE {
                return layout;
            }
            device.create_graphics_pipeline(&GraphicsPipelineDesc {
                layout_from: Some(layout),
                layout_prefix_from: None,
                ..local_desc(shader)
            })
        };
        let model_tested = |shader: ShaderId, specular: Blend| {
            device.create_graphics_pipeline(&GraphicsPipelineDesc {
                depth_format: Some(DEPTH_FORMAT),
                stencil: Some(tested(StencilCompare::Equal)),
                attachment_blends: &[Blend::Additive, specular],
                layout_from: Some(layout),
                ..GraphicsPipelineDesc::fullscreen(
                    ShaderId::FullscreenVert,
                    shader,
                    &[EMISSIVE_FORMAT, SPECULAR_FORMAT],
                )
            })
        };
        let lighting = |shader| model_tested(shader, Blend::None);
        // Unmasked, a model's pixels, added onto the ambient draws. Masked,
        // only those the mark left at one, each taken back to zero as a local
        // light's are.
        let sun = |masked: usize| {
            move |shader| {
                if masked == 1 {
                    local(shader)
                } else {
                    model_tested(shader, Blend::Additive)
                }
            }
        };
        let mask = |shader, compare, blend| {
            device.create_graphics_pipeline(&GraphicsPipelineDesc {
                depth_format: Some(DEPTH_FORMAT),
                stencil: Some(tested(compare)),
                attachment_blends: &[blend],
                layout_from: Some(layout),
                ..GraphicsPipelineDesc::fullscreen(
                    ShaderId::FullscreenVert,
                    shader,
                    &[SHADOW_MASK_FORMAT],
                )
            })
        };
        // Every surface's pixels, then the subsurface model's adding the
        // second channel onto the zero the first draw left in it.
        let shadow_mask = [
            mask(
                ShaderId::DeferredLightFragShadowMask,
                StencilCompare::NotEqual,
                Blend::None,
            ),
            mask(
                ShaderId::DeferredLightFragShadowMaskSubsurface,
                StencilCompare::Equal,
                Blend::Additive,
            ),
        ];
        // Any surface's pixel the shader keeps, its count set to one.
        let sun_mark = device.create_graphics_pipeline(&GraphicsPipelineDesc {
            depth_format: Some(DEPTH_FORMAT),
            stencil: Some(StencilTest::both(
                StencilFace {
                    compare: StencilCompare::NotEqual,
                    pass: StencilOp::Replace,
                    fail: StencilOp::Keep,
                    depth_fail: StencilOp::Keep,
                },
                MODEL_MASK,
                VOLUME_MASK,
            )),
            color_writes: ColorWrites::None,
            layout_from: Some(layout),
            ..GraphicsPipelineDesc::fullscreen(
                ShaderId::FullscreenVert,
                ShaderId::DeferredLightFragSunMark,
                &[EMISSIVE_FORMAT, SPECULAR_FORMAT],
            )
        });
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
        let volume = |fragment| {
            device.create_graphics_pipeline(&GraphicsPipelineDesc {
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
                    fragment,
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
        let composite = device
            .create_graphics_pipeline(&composite_desc(forward, ShaderId::DeferredCompositeFrag));
        let sky = device.create_graphics_pipeline(&GraphicsPipelineDesc {
            depth_format: Some(DEPTH_FORMAT),
            stencil: Some(tested(StencilCompare::Equal)),
            ..environment::skybox_desc(&[HDR_FORMAT])
        });
        let lines = device.create_graphics_pipeline(&line::line_desc(&[HDR_FORMAT], DEPTH_FORMAT));
        Self {
            stencil,
            layout,
            lighting: LIGHTING.map(lighting),
            shadow_mask,
            sun: [0, 1].map(|masked| SUN_LIGHTING[masked].map(sun(masked))),
            sun_subsurface_diffused: [0, 1]
                .map(|masked| sun(masked)(SUN_SUBSURFACE_DIFFUSED[masked])),
            sun_mark,
            volume: volume(ShaderId::LightVolumeFrag),
            volume_channels: volume(ShaderId::LightVolumeFragChannels),
            local: LOCAL_LIGHTING.map(|models| models.map(local)),
            local_subsurface_diffused: LOCAL_SUBSURFACE_DIFFUSED.map(local),
            volume_vertices,
            sphere: meshes.sphere,
            cone: meshes.cone,
            composite,
            composite_edges: None,
            sky,
            lines,
        }
    }

    /// Build the composite's edge view, if no frame has yet.
    pub(super) fn build_edges_view(&mut self, device: &Device, forward: &ForwardPass) {
        if self.composite_edges.is_none() {
            self.composite_edges = Some(device.create_graphics_pipeline(&composite_desc(
                forward,
                ShaderId::DeferredCompositeFragEdges,
            )));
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

    /// The G-buffer set every lighting pipeline's layout holds. A frame with
    /// no shadow mask binds the normal in its place, which no variant that
    /// reads the mask is drawn with.
    fn gbuffer_group(
        &self,
        device: &Device,
        frame: BufferId,
        gbuffer: &GbufferViews,
    ) -> BindGroupId {
        let texture = |binding, view| Binding {
            binding,
            resource: BindingResource::Texture(view),
        };
        device.create_transient_bind_group(
            self.layout,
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
                texture(5, gbuffer.dual_normal),
                texture(6, gbuffer.shadow_mask.unwrap_or(gbuffer.normal)),
            ],
        )
    }

    /// The sun's shadow mask, over the pixels the stencil says are a surface.
    /// `gbuffer` has no mask, since this is what writes it; the rest is what
    /// [`Self::record_lighting`] takes.
    pub(super) fn record_shadow_mask(
        &self,
        device: &Device,
        encoder: &mut Encoder,
        extent: [u32; 2],
        sets: &ForwardSets,
        frame: BufferId,
        gbuffer: GbufferViews,
    ) {
        let group = self.gbuffer_group(device, frame, &gbuffer);
        set_viewport(encoder, extent);
        for (index, &pipeline) in self.shadow_mask.iter().enumerate() {
            encoder.bind_pipeline(pipeline);
            if index == 0 {
                for (set, forward) in sets.groups().iter().enumerate() {
                    encoder.bind_group(set as u32, *forward);
                }
                encoder.bind_group(GBUFFER_SET, group);
                encoder.set_stencil_reference(model_reference(0));
            } else {
                encoder.set_stencil_reference(model_reference(SUBSURFACE));
            }
            encoder.draw(3, 1, 0, 0);
        }
    }

    /// Every model's pixels lit, into the emissive and specular targets: the
    /// ambient light, then the sun as `sun` says, then each of `volumes`
    /// through its stencil volume. `sets` are the forward pass's, whose first
    /// five sets this layout lifts, `frame` the prepass's camera block,
    /// `view_proj` the jittered matrix the basepass was drawn with, and
    /// `diffused` whether the subsurface diffusion runs over the emissive
    /// target after this.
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
        sun: SunDraw,
        volumes: &[LightVolume],
        view_proj: Mat4,
    ) {
        let texture = |binding, view| Binding {
            binding,
            resource: BindingResource::Texture(view),
        };
        debug_assert_eq!(sun == SunDraw::Masked, gbuffer.shadow_mask.is_some());
        let group = self.gbuffer_group(device, frame, &gbuffer);
        // Only a channel-tested volume, binding a set of its own, makes these
        // be bound again.
        let bind_sets = |encoder: &mut Encoder| {
            for (set, forward) in sets.groups().iter().enumerate() {
                encoder.bind_group(set as u32, *forward);
            }
            encoder.bind_group(GBUFFER_SET, group);
        };
        let models =
            |rows: &[[PipelineId; MODELS]; 2], diffused_row: &[PipelineId; 2], row: usize| {
                let mut models = rows[row];
                if diffused {
                    models[SUBSURFACE - 1] = diffused_row[row];
                }
                models
            };
        set_viewport(encoder, extent);
        for (index, &pipeline) in self.lighting.iter().enumerate() {
            encoder.bind_pipeline(pipeline);
            if index == 0 {
                bind_sets(encoder);
            }
            encoder.set_stencil_reference(model_reference(index + 1));
            encoder.draw(3, 1, 0, 0);
        }

        if sun != SunDraw::None {
            let masked = sun == SunDraw::Masked;
            if masked {
                encoder.bind_pipeline(self.sun_mark);
                encoder.set_stencil_reference(1);
                encoder.draw(3, 1, 0, 0);
            }
            // Every model's draw, for the reason a light's are.
            let pipelines = models(
                &self.sun,
                &self.sun_subsurface_diffused,
                usize::from(masked),
            );
            for (index, &pipeline) in pipelines.iter().enumerate() {
                encoder.bind_pipeline(pipeline);
                encoder.set_stencil_reference(model_reference(index + 1) | u8::from(masked));
                encoder.draw(3, 1, 0, 0);
            }
        }

        if volumes.is_empty() {
            return;
        }
        let local: [[PipelineId; MODELS]; 2] = std::array::from_fn(|shadowed| {
            models(&self.local, &self.local_subsurface_diffused, shadowed)
        });
        let channels_group = volumes
            .iter()
            .any(|volume| volume.channels != light_volumes::KEPT_CHANNELS)
            .then(|| {
                device.create_transient_bind_group(
                    self.volume_channels,
                    0,
                    &[texture(0, gbuffer.normal)],
                )
            });
        encoder.bind_vertex_buffer(self.volume_vertices);
        let mut sets_bound = true;
        for volume in volumes {
            let Some((offset, size)) = light_volumes::scissor(volume.rect, extent) else {
                continue;
            };
            encoder.set_scissor(offset, size);
            let matrix = matrix_words(view_proj * volume.model);
            match channels_group {
                Some(channels) if volume.channels != light_volumes::KEPT_CHANNELS => {
                    encoder.bind_pipeline(self.volume_channels);
                    encoder.bind_group(0, channels);
                    let mut words = [0; 17];
                    words[..16].copy_from_slice(&matrix);
                    words[16] = volume.channels;
                    encoder.push_constants(&words);
                    sets_bound = false;
                }
                _ => {
                    encoder.bind_pipeline(self.volume);
                    encoder.push_constants(&matrix);
                }
            }
            encoder.set_stencil_reference(0);
            let vertices = match volume.shape {
                Shape::Sphere => &self.sphere,
                Shape::Cone => &self.cone,
            };
            encoder.draw(vertices.end - vertices.start, 1, vertices.start, 0);
            // Every model's draw, whether or not the frame has a pixel of it:
            // each is what returns its own pixels' count to zero.
            let light = [volume.index, u32::from(volume.kind == LightKind::Spot)];
            for (index, &pipeline) in local[usize::from(volume.shadowed)].iter().enumerate() {
                encoder.bind_pipeline(pipeline);
                if index == 0 {
                    if !sets_bound {
                        bind_sets(encoder);
                        sets_bound = true;
                    }
                    encoder.push_constants(&light);
                }
                encoder.set_stencil_reference(model_reference(index + 1) | 1);
                encoder.draw(3, 1, 0, 0);
            }
        }
    }

    /// The diffuse and specular light summed into the frame's colour and
    /// fogged. `sets` and `frame` are what [`Self::record_lighting`] takes,
    /// `depth` the basepass's, and `edges` a two-sample frame's, to paint.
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
        edges: Option<TextureViewId>,
    ) {
        let texture = |binding, view| Binding {
            binding,
            resource: BindingResource::Texture(view),
        };
        let pipeline = match edges {
            Some(_) => self
                .composite_edges
                .expect("a two-sample frame builds the edge view"),
            None => self.composite,
        };
        let bindings = [
            Binding {
                binding: 0,
                resource: BindingResource::UniformBuffer(frame),
            },
            texture(1, depth),
            texture(2, diffuse),
            texture(3, specular),
            texture(4, edges.unwrap_or(specular)),
        ];
        let count = if edges.is_some() { 5 } else { 4 };
        let group = device.create_transient_bind_group(pipeline, GBUFFER_SET, &bindings[..count]);
        set_viewport(encoder, extent);
        encoder.bind_pipeline(pipeline);
        for (set, forward) in sets.groups().iter().enumerate() {
            encoder.bind_group(set as u32, *forward);
        }
        encoder.bind_group(GBUFFER_SET, group);
        encoder.set_stencil_reference(model_reference(0));
        encoder.draw(3, 1, 0, 0);
    }
}

/// The composite or its edge view: the sum over every surface pixel, with the
/// forward layout's sets lifted.
fn composite_desc(forward: &ForwardPass, fragment: ShaderId) -> GraphicsPipelineDesc<'static> {
    GraphicsPipelineDesc {
        depth_format: Some(DEPTH_FORMAT),
        stencil: Some(StencilTest::both(
            StencilFace {
                compare: StencilCompare::NotEqual,
                pass: StencilOp::Keep,
                fail: StencilOp::Keep,
                depth_fail: StencilOp::Keep,
            },
            MODEL_MASK,
            0,
        )),
        layout_prefix_from: Some((forward.layout_source(), FORWARD_SETS)),
        ..GraphicsPipelineDesc::fullscreen(ShaderId::FullscreenVert, fragment, &[HDR_FORMAT])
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
