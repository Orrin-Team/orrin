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
//! radiance (its flagged node, the one geometry that writes it); its specular
//! radiance goes to a target of its own. They are kept
//! apart because the draft keeps them apart — what reads diffuse light alone,
//! a subsurface diffusion, must not spread a highlight with it. The subsurface
//! model's ambient draw also adds the radius that diffusion masks by into the
//! emissive target's alpha, which the basepass leaves at zero: it runs on
//! every lit sample of the model, so the radius is that of the material the
//! id names there, a decal's included. The depth the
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
//! already says where the sky is — but at two samples, for a reason given
//! below. The debug lines draw in the same node after it, tested against the
//! G-buffer's depth as the forward pass tests them against the prepass's,
//! which holds the same values. The draft also writes a new stencil value for
//! the sky; nothing after this node reads the stencil, and the sky's is the
//! zero the resolve cleared to, so none is written.
//!
//! **Clears** are the draft's: only what a later pass reads where no draw
//! wrote it. The specular target and the sun's mask are written over every
//! surface pixel by an unblended full-screen draw before anything adds to
//! them and are read only through the stencil, so neither is cleared and
//! the sky's pixels in both are undefined; the frame's colour is cleared only
//! for a sky with no skybox. The emissive target is cleared by its first
//! writer, flagged content's node or else this lighting, since no other
//! surface writes it (`vulkan::gbuffer`). `vulkan::rendering` gives each
//! attachment's reason.
//!
//! **Two samples** are the draft's sample-frequency lighting, behind
//! [`DeferredSettings::msaa`]: from the stencil to the sky, every node above
//! runs at the G-buffer's two samples (`vulkan::gbuffer`), and lights a
//! pixel's second sample only where its two are different surfaces. The
//! stencil-tested passes attach a two-sample depth-stencil of their own, which
//! `deferred_sample_depth` fills with the basepass's two-sample depth through
//! `gl_FragDepth`, a sample at a time, with the stencil cleared beside it: the
//! two depths are the two above, for the same reason.
//!
//! What reads the G-buffer runs once a sample: the stencil's draws, a
//! channel-tested volume, every lighting variant and the composite are
//! `ORRIN_MSAA` variants that read their inputs at `gl_SampleID`, which by the
//! Vulkan spec enables sample shading at a minimum of one for a fragment
//! shader that statically uses it, so no pipeline asks for it, and each
//! sample keeps, discards or lights itself. The plain volume and the sun's
//! mark run once a pixel, since what they read is the same for both samples
//! or nothing, and the depth and stencil tests they count and mark by are
//! each sample's own anyway. The stencil and the channel test would be a
//! pixel's cost rather than two by writing `gl_SampleMask` for the samples
//! they keep, but vulkano 0.35's pipeline creation panics on any shader
//! that declares it, reading the variable's pointer type as its array type.
//!
//! A sample that lights is positioned at its own location, which is what
//! `gl_FragCoord` holds under sample shading, and the neighbours the
//! surface's plane is taken across are read at the same sample. The two
//! families share the one layout: a set layout names a sampled image, not
//! whether it is multisampled, so the two-sample pipelines are built against
//! the very layout the single-sample ones are, and its sets stay bound across
//! them as they do across those.
//!
//! **The repeat mark** is the draft's "sky / sample 0 only" value. Where
//! `deferred_edges` leaves a pixel clear its two samples are one surface and
//! the second repeats the first, so the stencil's draws discard it before
//! they read anything and it keeps the sky's zero: every stencil test after
//! passes it by as it passes the sky. No volume counts it, neither the mark
//! nor a model's draw lights it, the composite does not write it, and an
//! interior pixel is shaded once, at its first sample's location rather than
//! at its centre. The sky tells such a sample from its own by depth, as the
//! forward pass's skybox is tested, since a repeat keeps its surface's depth
//! and the sky lies at the far plane; and `deferred_lit_resolve` takes the
//! first sample alone where the edges are clear and the mean of the two where
//! they are set. The debug lines, drawn after the sky at two samples, show on
//! an interior pixel only where they cover its first sample.
//!
//! Measured on the stress scene at 1080p on an integrated Radeon, the mark
//! took the two-sample frame from 51 to 47 ms of GPU wait, and from 70 to 63
//! with 256 lights: the lighting fell from 13.0 to 9.4 ms against 6.4 at one
//! sample, the composite from 1.9 to 1.2, while the stencil's draws, which
//! still run once a sample, cost the 4.8 ms they did. Drawing each model's
//! first samples once a pixel, which writes both, and then only the second
//! samples, behind a mark of their own, measured 5.9.
//!
//! The sun's mask stays at one sample, as the draft draws it, so it can no
//! longer share a pass with the two-sample stencil: one draw over every pixel
//! does what the two draws above do, branching on the model the stencil would
//! have tested, and writes both samples' terms into the one texel, the first
//! sample's in `rg` and the second's in `ba`. A first draw marks the edges in
//! a single-sample stencil of the pass's own, a second writes the first pair
//! twice over every other pixel, and a third both pairs over the edges, so
//! the second sample's lookups run on the edges alone rather than holding
//! every wave an edge is in to them. Its contact shadow is the texel of a
//! neighbour whose first sample is its surface, since the contact shadows are
//! traced from the first sample's depth at an edge. Each sample's draws read
//! their own pair, so a silhouette crossing a shadow's edge behind it shades
//! each side by its own shadow. On the stress scene that costs the mask 2.3
//! ms of its 9.5, where a branch in one draw cost 2.9 and both pairs at
//! every pixel 9.1. The mark still runs once a pixel and marks
//! both samples where either pair is not zero: at the few edge pixels where
//! one sample is dark and the other not, the dark one is drawn and adds
//! nothing, where a mark that told them apart would run once a sample.
//!
//! The composite writes each sample it lights into `deferred_lit`, the draft's
//! two-sample RGBA16, which the sky and the debug lines draw over at two
//! samples, and `deferred_lit_resolve` resolves it into the frame's colour,
//! which every pass after reads as before. A draw rather than an attachment's
//! resolve, since the two formats differ and a repeated sample holds nothing.
//! Where `DeferredSettings::resolve` asks, the picture is then made from each
//! sample tone-mapped apart, rebuilt at the end of the frame from that colour
//! and, at the edges, from the two samples again (`vulkan::smaa`).
//!
//! The subsurface diffusion stays at one sample, the draft's two draws at the
//! frame's resolution: the first blur reads the first sample of the diffuse
//! light, which every surface pixel lights, and the composite takes the result
//! for each sample whose surface scatters where the first's does too, the
//! subsurface model lit by the diffusion's variants as at one sample. A sample
//! that scatters behind an edge whose first does not keeps its own light, as a
//! sample that does not scatter does: the blur holds nothing of its surface,
//! and one sample at a silhouette undiffused is not seen where a second blur
//! at two samples would cost the pair again.
//!
//! Built with the basepass, on the first frame that asks for the deferred
//! path; the two-sample pipelines on the first frame drawn at two, so a
//! session that never is builds none of them.
//!
//! [`DeferredSettings::msaa`]: crate::scene::DeferredSettings::msaa

use std::ops::Range;

use glam::Mat4;

use crate::gfx::DirectionalLight;
use crate::gfx::format::{Format, SampleCount};
use crate::gfx::graph::BufferUsage;
use crate::gfx::light_volumes::{self, LightVolume, Shape as VolumeShape};
use crate::gfx::punctual::LightKind;
use crate::gfx::rhi::{
    BindGroupId, Binding, BindingResource, Blend, BufferDesc, BufferId, ColorWrites, DepthCompare,
    DepthTest, Device, Encoder, GraphicsPipelineDesc, MemoryLocation, PipelineId, StencilCompare,
    StencilFace, StencilOp, StencilTest, TextureViewId, VertexAttribute, VertexFormat,
    VertexStream, Viewport,
};
use crate::gfx::shaders::ShaderId;

use super::forward::{ForwardPass, ForwardSets};
use super::gbuffer::{DEPTH_FORMAT, EMISSIVE_FORMAT, MSAA_SAMPLES};
use super::hdr::HDR_FORMAT;
use super::{environment, line};

pub(super) const SPECULAR_FORMAT: Format = Format::Rgba16Float;

/// The lit frame at two samples: the draft's RGBA16, which
/// `deferred_lit_resolve` averages into the frame's packed colour.
pub(super) const LIT_FORMAT: Format = Format::Rgba16Float;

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

/// What differs between the lighting at one sample and at two.
struct Shape {
    samples: SampleCount,
    /// The composite's and the sky's target.
    lit: [Format; 1],
    stencil: ShaderId,
    lighting: [ShaderId; MODELS],
    sun: [[ShaderId; MODELS]; 2],
    local: [[ShaderId; MODELS]; 2],
    sun_diffused: [ShaderId; 2],
    local_diffused: [ShaderId; 2],
    volume_channels: ShaderId,
    sun_mark: ShaderId,
    composite: ShaderId,
    /// The sky's depth test, beside its stencil test.
    sky_depth: Option<DepthTest>,
}

const ONE_SAMPLE: Shape = Shape {
    samples: SampleCount::Sample1,
    lit: [HDR_FORMAT],
    stencil: ShaderId::DeferredStencilFrag,
    lighting: LIGHTING,
    sun: SUN_LIGHTING,
    local: LOCAL_LIGHTING,
    sun_diffused: SUN_SUBSURFACE_DIFFUSED,
    local_diffused: LOCAL_SUBSURFACE_DIFFUSED,
    volume_channels: ShaderId::LightVolumeFragChannels,
    sun_mark: ShaderId::DeferredLightFragSunMark,
    composite: ShaderId::DeferredCompositeFrag,
    sky_depth: None,
};

const TWO_SAMPLES: Shape = Shape {
    samples: MSAA_SAMPLES,
    lit: [LIT_FORMAT],
    stencil: ShaderId::DeferredStencilFragMsaa,
    lighting: [
        ShaderId::DeferredLightFragMsaa,
        ShaderId::DeferredLightFragClearCoatMsaa,
        ShaderId::DeferredLightFragSheenMsaa,
        ShaderId::DeferredLightFragAnisotropyMsaa,
        ShaderId::DeferredLightFragSubsurfaceMsaa,
    ],
    sun: [
        [
            ShaderId::DeferredLightFragSunUnshadowedMsaa,
            ShaderId::DeferredLightFragSunClearCoatUnshadowedMsaa,
            ShaderId::DeferredLightFragSunSheenUnshadowedMsaa,
            ShaderId::DeferredLightFragSunAnisotropyUnshadowedMsaa,
            ShaderId::DeferredLightFragSunSubsurfaceUnshadowedMsaa,
        ],
        [
            ShaderId::DeferredLightFragSunMsaa,
            ShaderId::DeferredLightFragSunClearCoatMsaa,
            ShaderId::DeferredLightFragSunSheenMsaa,
            ShaderId::DeferredLightFragSunAnisotropyMsaa,
            ShaderId::DeferredLightFragSunSubsurfaceMsaa,
        ],
    ],
    local: [
        [
            ShaderId::DeferredLightFragLocalUnshadowedMsaa,
            ShaderId::DeferredLightFragLocalClearCoatUnshadowedMsaa,
            ShaderId::DeferredLightFragLocalSheenUnshadowedMsaa,
            ShaderId::DeferredLightFragLocalAnisotropyUnshadowedMsaa,
            ShaderId::DeferredLightFragLocalSubsurfaceUnshadowedMsaa,
        ],
        [
            ShaderId::DeferredLightFragLocalMsaa,
            ShaderId::DeferredLightFragLocalClearCoatMsaa,
            ShaderId::DeferredLightFragLocalSheenMsaa,
            ShaderId::DeferredLightFragLocalAnisotropyMsaa,
            ShaderId::DeferredLightFragLocalSubsurfaceMsaa,
        ],
    ],
    sun_diffused: [
        ShaderId::DeferredLightFragSunSubsurfaceDiffusedUnshadowedMsaa,
        ShaderId::DeferredLightFragSunSubsurfaceDiffusedMsaa,
    ],
    local_diffused: [
        ShaderId::DeferredLightFragLocalSubsurfaceDiffusedUnshadowedMsaa,
        ShaderId::DeferredLightFragLocalSubsurfaceDiffusedMsaa,
    ],
    volume_channels: ShaderId::LightVolumeFragChannelsMsaa,
    sun_mark: ShaderId::DeferredLightFragSunMarkMsaa,
    composite: ShaderId::DeferredCompositeFragMsaa,
    // A repeated sample has the sky's model and a surface's depth, and the
    // sky lies at the far plane, as the forward pass's is tested.
    sky_depth: Some(DepthTest {
        write: false,
        compare: crate::gfx::depth::NEARER_OR_EQUAL,
    }),
};

/// The stencil's high nibble is the model, the low one a light volume's.
const MODEL_MASK: u8 = 0xF0;
const VOLUME_MASK: u8 = 0x0F;

/// An edge, in the stencil of a two-sample frame's mask.
const EDGE_MARK: u8 = 1;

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

/// The mask in a frame drawn at two samples: the first sample's pair in `rg`,
/// the second's in `ba`.
pub(super) const MSAA_SHADOW_MASK_FORMAT: Format = Format::Rgba8Unorm;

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

/// The views the lighting reads of the G-buffer and the resolve, at the
/// frame's samples but for the mask, which is always at one.
pub(super) struct GbufferViews {
    /// The basepass's depth.
    pub depth: TextureViewId,
    pub normal: TextureViewId,
    pub albedo: TextureViewId,
    pub surface: TextureViewId,
    pub dual_normal: TextureViewId,
    /// The sun's shadow mask, where the frame has one.
    pub shadow_mask: Option<TextureViewId>,
    /// A two-sample frame's edges, which its mask's pass reads where the
    /// draws after it read the mask.
    pub edges: Option<TextureViewId>,
}

/// The pipelines that draw at the frame's samples, from the stencil to the
/// sky: one set at one sample, and one at two.
struct Pipelines {
    stencil: PipelineId,
    /// Indexed by shading model less one: each model's ambient light.
    lighting: [PipelineId; MODELS],
    /// Indexed by whether the frame has a shadow mask, then as `lighting`:
    /// each model's sun.
    sun: [[PipelineId; MODELS]; 2],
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
    /// The subsurface model's sun and local light, in a frame that diffuses
    /// its diffuse light afterwards, whose wrap gives way to the diffusion
    /// as the forward pass's does; indexed as `sun` and `local` are.
    sun_diffused: [PipelineId; 2],
    local_diffused: [PipelineId; 2],
    composite: PipelineId,
    sky: PipelineId,
    lines: PipelineId,
}

/// What only a frame drawn at two samples draws.
struct TwoSamples {
    pipelines: Pipelines,
    /// The sun's shadow mask at one sample: the edges marked in its stencil,
    /// then every other pixel's one pair, then the edges' two.
    shadow_mask: [PipelineId; 3],
    /// The composite that paints the edges.
    composite_edges: PipelineId,
    /// The composite that takes the diffusion's result, then its edge view.
    composite_diffused: [PipelineId; 2],
    sample_depth: PipelineId,
    lit_resolve: PipelineId,
}

pub(super) struct DeferredPass {
    /// The layout of every pipeline below that lights, at either sample
    /// count.
    layout: PipelineId,
    one: Pipelines,
    /// The sun's shadow on every surface, then behind a scattering one.
    shadow_mask: [PipelineId; 2],
    /// Built on the first frame drawn at two samples.
    two: Option<TwoSamples>,
    volume_vertices: BufferId,
    sphere: Range<u32>,
    cone: Range<u32>,
}

/// A test of the stencil's model against the reference, writing nothing.
fn tested(compare: StencilCompare) -> StencilTest {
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
}

/// A model's pixels inside the volume, each taken back to zero as it is lit,
/// so the next light's volume counts from nothing. Added onto both targets,
/// which the ambient draws wrote.
fn local_desc(
    forward: &ForwardPass,
    shader: ShaderId,
    samples: SampleCount,
) -> GraphicsPipelineDesc<'static> {
    GraphicsPipelineDesc {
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
        samples,
        ..GraphicsPipelineDesc::fullscreen(
            ShaderId::FullscreenVert,
            shader,
            &[EMISSIVE_FORMAT, SPECULAR_FORMAT],
        )
    }
}

/// The pipelines `shape` draws with, every one that lights against `layout`.
fn pipelines(
    device: &Device,
    forward: &ForwardPass,
    layout: PipelineId,
    shape: &'static Shape,
) -> Pipelines {
    let samples = shape.samples;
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
        samples,
        ..GraphicsPipelineDesc::fullscreen(ShaderId::FullscreenVert, shape.stencil, &[])
    });
    let local = |shader: ShaderId| {
        if shader == LAYOUT_SOURCE {
            return layout;
        }
        device.create_graphics_pipeline(&GraphicsPipelineDesc {
            layout_from: Some(layout),
            layout_prefix_from: None,
            ..local_desc(forward, shader, samples)
        })
    };
    let model_tested = |shader: ShaderId, specular: Blend| {
        device.create_graphics_pipeline(&GraphicsPipelineDesc {
            depth_format: Some(DEPTH_FORMAT),
            stencil: Some(tested(StencilCompare::Equal)),
            attachment_blends: &[Blend::Additive, specular],
            layout_from: Some(layout),
            samples,
            ..GraphicsPipelineDesc::fullscreen(
                ShaderId::FullscreenVert,
                shader,
                &[EMISSIVE_FORMAT, SPECULAR_FORMAT],
            )
        })
    };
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
    // Any surface's pixel the shader keeps, its count set to one. Once a
    // pixel at two samples too, since both samples read one texel of the
    // mask, and the stencil test is a sample's own.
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
        samples,
        ..GraphicsPipelineDesc::fullscreen(
            ShaderId::FullscreenVert,
            shape.sun_mark,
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
            samples,
            ..GraphicsPipelineDesc::fullscreen(
                ShaderId::LightVolumeVert,
                fragment,
                &[EMISSIVE_FORMAT, SPECULAR_FORMAT],
            )
        })
    };
    Pipelines {
        stencil,
        lighting: shape
            .lighting
            .map(|shader| model_tested(shader, Blend::None)),
        sun: [0, 1].map(|masked| shape.sun[masked].map(sun(masked))),
        sun_mark,
        volume: volume(ShaderId::LightVolumeFrag),
        volume_channels: volume(shape.volume_channels),
        local: shape.local.map(|models| models.map(local)),
        sun_diffused: [0, 1].map(|masked| sun(masked)(shape.sun_diffused[masked])),
        local_diffused: shape.local_diffused.map(local),
        composite: device.create_graphics_pipeline(&composite_desc(
            forward,
            shape,
            shape.composite,
        )),
        sky: device.create_graphics_pipeline(&GraphicsPipelineDesc {
            depth_format: Some(DEPTH_FORMAT),
            stencil: Some(tested(StencilCompare::Equal)),
            depth_test: shape.sky_depth,
            samples,
            ..environment::skybox_desc(&shape.lit)
        }),
        lines: device.create_graphics_pipeline(&GraphicsPipelineDesc {
            samples,
            ..line::line_desc(&shape.lit, DEPTH_FORMAT)
        }),
    }
}

impl DeferredPass {
    pub fn new(device: &Device, forward: &ForwardPass) -> Self {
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
            ..local_desc(forward, LAYOUT_SOURCE, SampleCount::Sample1)
        });
        device.destroy_pipeline(set_source);
        let one = pipelines(device, forward, layout, &ONE_SAMPLE);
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
        Self {
            layout,
            one,
            shadow_mask,
            two: None,
            volume_vertices,
            sphere: meshes.sphere,
            cone: meshes.cone,
        }
    }

    /// Build what a frame drawn at two samples draws, if no frame has yet.
    pub(super) fn build_msaa(&mut self, device: &Device, forward: &ForwardPass) {
        if self.two.is_some() {
            return;
        }
        let layout = self.layout;
        self.two = Some(TwoSamples {
            pipelines: pipelines(device, forward, layout, &TWO_SAMPLES),
            // Every pixel between the two that write, whatever is there: no
            // stencil at one sample says which are surfaces, and the mask's
            // own says only which are edges.
            shadow_mask: [
                (
                    ShaderId::DeferredLightFragShadowMaskMsaaEdgeMark,
                    StencilCompare::Always,
                    StencilOp::Replace,
                    ColorWrites::None,
                ),
                (
                    ShaderId::DeferredLightFragShadowMaskMsaa,
                    StencilCompare::NotEqual,
                    StencilOp::Keep,
                    ColorWrites::All,
                ),
                (
                    ShaderId::DeferredLightFragShadowMaskMsaaEdge,
                    StencilCompare::Equal,
                    StencilOp::Keep,
                    ColorWrites::All,
                ),
            ]
            .map(|(shader, compare, pass, color_writes)| {
                device.create_graphics_pipeline(&GraphicsPipelineDesc {
                    depth_format: Some(DEPTH_FORMAT),
                    stencil: Some(StencilTest::both(
                        StencilFace {
                            compare,
                            pass,
                            fail: StencilOp::Keep,
                            depth_fail: StencilOp::Keep,
                        },
                        EDGE_MARK,
                        EDGE_MARK,
                    )),
                    color_writes,
                    layout_from: Some(layout),
                    ..GraphicsPipelineDesc::fullscreen(
                        ShaderId::FullscreenVert,
                        shader,
                        &[MSAA_SHADOW_MASK_FORMAT],
                    )
                })
            }),
            composite_edges: device.create_graphics_pipeline(&composite_desc(
                forward,
                &TWO_SAMPLES,
                ShaderId::DeferredCompositeFragMsaaEdges,
            )),
            composite_diffused: [
                ShaderId::DeferredCompositeFragMsaaDiffused,
                ShaderId::DeferredCompositeFragMsaaEdgesDiffused,
            ]
            .map(|shader| {
                device.create_graphics_pipeline(&composite_desc(forward, &TWO_SAMPLES, shader))
            }),
            sample_depth: device.create_graphics_pipeline(&GraphicsPipelineDesc {
                depth_format: Some(DEPTH_FORMAT),
                depth_test: Some(DepthTest {
                    write: true,
                    compare: DepthCompare::Always,
                }),
                samples: MSAA_SAMPLES,
                ..GraphicsPipelineDesc::fullscreen(
                    ShaderId::FullscreenVert,
                    ShaderId::DeferredSampleDepthFrag,
                    &[],
                )
            }),
            lit_resolve: device.create_graphics_pipeline(&GraphicsPipelineDesc::fullscreen(
                ShaderId::FullscreenVert,
                ShaderId::DeferredLitResolveFrag,
                &[HDR_FORMAT],
            )),
        });
    }

    fn two(&self) -> &TwoSamples {
        self.two
            .as_ref()
            .expect("a frame drawn at two samples builds its pipelines")
    }

    fn pipelines(&self, msaa: bool) -> &Pipelines {
        if msaa {
            &self.two().pipelines
        } else {
            &self.one
        }
    }

    /// The skybox over the pixels whose model is zero, for
    /// `EnvironmentPass::record_skybox` once the stencil reference is the
    /// sky's ([`Self::begin_sky`]).
    pub(super) fn sky_pipeline(&self, msaa: bool) -> PipelineId {
        self.pipelines(msaa).sky
    }

    /// The debug lines against the G-buffer's depth, for `LinePass::record`.
    pub(super) fn line_pipeline(&self, msaa: bool) -> PipelineId {
        self.pipelines(msaa).lines
    }

    /// The sky's model as the stencil reference: the skybox's recording binds
    /// its pipeline and draws, and knows nothing of a stencil.
    pub(super) fn begin_sky(&self, encoder: &mut Encoder) {
        encoder.set_stencil_reference(model_reference(0));
    }

    /// The two-sample basepass's `depth` into the depth-stencil attached,
    /// sample by sample.
    pub(super) fn record_sample_depth(
        &self,
        device: &Device,
        encoder: &mut Encoder,
        extent: [u32; 2],
        depth: TextureViewId,
    ) {
        let pipeline = self.two().sample_depth;
        let group = device.create_bind_group(
            pipeline,
            0,
            &[Binding {
                binding: 0,
                resource: BindingResource::Texture(depth),
            }],
        );
        set_viewport(encoder, extent);
        encoder.bind_pipeline(pipeline);
        encoder.bind_group(0, group);
        encoder.draw(3, 1, 0, 0);
    }

    /// Each model's reference into the stencil over that model's pixels, or
    /// at two samples over its samples but the second of a pixel `edges`
    /// does not mark.
    pub(super) fn record_stencil(
        &self,
        device: &Device,
        encoder: &mut Encoder,
        extent: [u32; 2],
        surface: TextureViewId,
        edges: Option<TextureViewId>,
    ) {
        let texture = |binding, view| Binding {
            binding,
            resource: BindingResource::Texture(view),
        };
        let pipeline = self.pipelines(edges.is_some()).stencil;
        let bindings = [texture(0, surface), texture(1, edges.unwrap_or(surface))];
        let count = if edges.is_some() { 2 } else { 1 };
        let group = device.create_bind_group(pipeline, 0, &bindings[..count]);
        set_viewport(encoder, extent);
        encoder.bind_pipeline(pipeline);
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
                texture(
                    6,
                    gbuffer
                        .shadow_mask
                        .or(gbuffer.edges)
                        .unwrap_or(gbuffer.normal),
                ),
            ],
        )
    }

    /// The sun's shadow mask, over the pixels the stencil says are a surface,
    /// or at two samples over every pixel in one draw. `gbuffer` has no mask,
    /// since this is what writes it; the rest is what
    /// [`Self::record_lighting`] takes.
    #[allow(
        clippy::too_many_arguments,
        reason = "a pass records from the frame's bindings; a params struct only renames the list"
    )]
    pub(super) fn record_shadow_mask(
        &self,
        device: &Device,
        encoder: &mut Encoder,
        extent: [u32; 2],
        sets: &ForwardSets,
        frame: BufferId,
        gbuffer: GbufferViews,
        msaa: bool,
    ) {
        let group = self.gbuffer_group(device, frame, &gbuffer);
        set_viewport(encoder, extent);
        let bind_sets = |encoder: &mut Encoder| {
            for (set, forward) in sets.groups().iter().enumerate() {
                encoder.bind_group(set as u32, *forward);
            }
            encoder.bind_group(GBUFFER_SET, group);
        };
        if msaa {
            for (index, &pipeline) in self.two().shadow_mask.iter().enumerate() {
                encoder.bind_pipeline(pipeline);
                if index == 0 {
                    bind_sets(encoder);
                    encoder.set_stencil_reference(EDGE_MARK);
                }
                encoder.draw(3, 1, 0, 0);
            }
            return;
        }
        for (index, &pipeline) in self.shadow_mask.iter().enumerate() {
            encoder.bind_pipeline(pipeline);
            if index == 0 {
                bind_sets(encoder);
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
    /// `view_proj` the jittered matrix the basepass was drawn with,
    /// `diffused` whether the subsurface diffusion runs over the emissive
    /// target after this, and `msaa` whether the frame is drawn at two
    /// samples.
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
        msaa: bool,
        sun: SunDraw,
        volumes: &[LightVolume],
        view_proj: Mat4,
    ) {
        let texture = |binding, view| Binding {
            binding,
            resource: BindingResource::Texture(view),
        };
        debug_assert_eq!(sun == SunDraw::Masked, gbuffer.shadow_mask.is_some());
        let pipelines = self.pipelines(msaa);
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
        for (index, &pipeline) in pipelines.lighting.iter().enumerate() {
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
                encoder.bind_pipeline(pipelines.sun_mark);
                encoder.set_stencil_reference(1);
                encoder.draw(3, 1, 0, 0);
            }
            // Every model's draw, for the reason a light's are.
            let row = models(&pipelines.sun, &pipelines.sun_diffused, usize::from(masked));
            for (index, &pipeline) in row.iter().enumerate() {
                encoder.bind_pipeline(pipeline);
                encoder.set_stencil_reference(model_reference(index + 1) | u8::from(masked));
                encoder.draw(3, 1, 0, 0);
            }
        }

        if volumes.is_empty() {
            return;
        }
        let local: [[PipelineId; MODELS]; 2] = std::array::from_fn(|shadowed| {
            models(&pipelines.local, &pipelines.local_diffused, shadowed)
        });
        let channels_group = volumes
            .iter()
            .any(|volume| volume.channels != light_volumes::KEPT_CHANNELS)
            .then(|| {
                device.create_transient_bind_group(
                    pipelines.volume_channels,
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
                    encoder.bind_pipeline(pipelines.volume_channels);
                    encoder.bind_group(0, channels);
                    let mut words = [0; 17];
                    words[..16].copy_from_slice(&matrix);
                    words[16] = volume.channels;
                    encoder.push_constants(&words);
                    sets_bound = false;
                }
                _ => {
                    encoder.bind_pipeline(pipelines.volume);
                    encoder.push_constants(&matrix);
                }
            }
            encoder.set_stencil_reference(0);
            let vertices = match volume.shape {
                VolumeShape::Sphere => &self.sphere,
                VolumeShape::Cone => &self.cone,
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

    /// The diffuse and specular light summed into the lit frame and fogged.
    /// `sets` and `frame` are what [`Self::record_lighting`] takes, `depth`
    /// the basepass's, `diffused` the diffusion's result read beside a
    /// two-sample frame's `diffuse`, and `edges` a two-sample frame's, to
    /// paint.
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
        diffused: Option<TextureViewId>,
        specular: TextureViewId,
        msaa: bool,
        edges: Option<TextureViewId>,
    ) {
        let texture = |binding, view| Binding {
            binding,
            resource: BindingResource::Texture(view),
        };
        debug_assert!(msaa || (diffused.is_none() && edges.is_none()));
        let pipeline = match (diffused, edges) {
            (Some(_), _) => self.two().composite_diffused[usize::from(edges.is_some())],
            (None, Some(_)) => self.two().composite_edges,
            (None, None) => self.pipelines(msaa).composite,
        };
        let mut bindings = [
            Binding {
                binding: 0,
                resource: BindingResource::UniformBuffer(frame),
            },
            texture(1, depth),
            texture(2, diffuse),
            texture(3, specular),
            texture(4, specular),
            texture(5, specular),
        ];
        let mut count = 4;
        for binding in [
            edges.map(|edges| texture(4, edges)),
            diffused.map(|diffused| texture(5, diffused)),
        ]
        .into_iter()
        .flatten()
        {
            bindings[count] = binding;
            count += 1;
        }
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

    /// The two-sample `lit` frame into the frame's colour: averaged where
    /// `edges` marks the pixel, its first sample elsewhere.
    pub(super) fn record_lit_resolve(
        &self,
        device: &Device,
        encoder: &mut Encoder,
        extent: [u32; 2],
        lit: TextureViewId,
        edges: TextureViewId,
    ) {
        let pipeline = self.two().lit_resolve;
        let texture = |binding, view| Binding {
            binding,
            resource: BindingResource::Texture(view),
        };
        let group = device.create_bind_group(pipeline, 0, &[texture(0, lit), texture(1, edges)]);
        set_viewport(encoder, extent);
        encoder.bind_pipeline(pipeline);
        encoder.bind_group(0, group);
        encoder.draw(3, 1, 0, 0);
    }
}

/// The composite or its edge view: the sum over every surface pixel, at
/// `shape`'s samples, with the forward layout's sets lifted.
fn composite_desc(
    forward: &ForwardPass,
    shape: &'static Shape,
    fragment: ShaderId,
) -> GraphicsPipelineDesc<'static> {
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
        samples: shape.samples,
        ..GraphicsPipelineDesc::fullscreen(ShaderId::FullscreenVert, fragment, &shape.lit)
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
