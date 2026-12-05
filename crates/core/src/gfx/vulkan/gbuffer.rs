//! The deferred path's geometry: the basepass that rasterises every opaque
//! surface into the G-buffer, the decals blended into it after, and the
//! resolve that hands the rest of the frame the geometry prepass it expects.
//!
//! **The layout** is the Threat Interactive draft's, which the deferred path
//! follows wherever it and this engine's own habits disagree. One sample, or
//! the draft's two where [`DeferredSettings::msaa`] asks (below);
//! `shaders/gbuffer.glsl` is the packing, once, for every pass that writes or
//! reads it.
//!
//! | target | format | holds |
//! |---|---|---|
//! | `gbuffer_depth` | D32 float + S8 | the resolve's copy of the basepass's reversed depth (`gfx::depth`), for the passes that test the stencil beside it; the stencil is cleared to zero there, carries the shading model in its high nibble once `deferred_stencil` has run, and in its low one the sun's mark and then a light volume's count while `deferred_lighting` draws |
//! | `gbuffer_velocity` | RGBA16 float | `rg` the prepass's UV-space motion, `ba` reserved |
//! | `gbuffer_normal` | RGB10A2 | `rgb` the view-space normal in the prepass's own encoding, shorter than unit where a decal tilted it, `a` the object's first two light channels |
//! | `gbuffer_albedo` | RGBA8 sRGB | `rgb` albedo after decals, `a` perceptual roughness |
//! | `gbuffer_surface` | RGBA16 uint | `r` the BRDF id, `g` the parallax march's 12-bit depth bias under the 4-bit shading model, `b` metallic over reflectance at 8 bits each, `a` what specular antialiasing widens the squared roughness by, over its ceiling |
//! | `gbuffer_emissive` | RGBA16 float | `rgb` emitted radiance in the units the forward pass adds it in, `a` the subsurface radius in metres |
//! | `gbuffer_dual_normal` | RGB10A2 | `rgb` the model's second view-space direction in the normal's encoding — the clear coat's own normal, or the tangent an anisotropic highlight stretches along — and for the other models the shading normal before the decals; `a` which: 0 a normal, ⅓ the tangent, 1 the shading normal under the subsurface mask; written for an unflagged surface only in a frame with decals (below) |
//! | `deferred_detail_depth` | R32 float | the resolve's copy of the depth again, each pixel moved back along its ray by its depth bias, for the contact shadows and the ambient occlusion alone; declared where the bias is imprinted and one of those runs |
//!
//! The formats are the draft's except the surface target's, which it leaves
//! open: unsigned integers, because every field in it is an index or a packed
//! bit field that a filter or a blend could only corrupt. The **BRDF id** is the
//! material's row in the material table, so lighting reads every per-material
//! constant — the lobes' colours and strengths, the scattering tint — from the
//! table rather than from more G-buffer bits, and a 16-bit row is why the table
//! refuses a material it has no row for. The emissive target is radiance rather
//! than a factor so deferred lighting can add diffuse light into it in place,
//! and its alpha is the radius the subsurface diffusion masks by. The basepass
//! leaves that alpha at zero and the subsurface model's ambient draw
//! (`vulkan::deferred`) adds the radius onto it, from the material its BRDF id
//! names, over every sample the diffusion and the composite read; a two-sample
//! pixel's repeated second sample keeps the zero, and nothing reads it there.
//! So a surface is a writer of this target for its emission alone, and a
//! decal's material brings its radius with its id.
//!
//! **The sky** is what the basepass's clears leave, and only the targets read
//! there are cleared: the velocity, normal, albedo and surface, which
//! screen-space passes, the resolve and the stencil read at every pixel, and
//! the emissive in a frame whose diffusion blurs across the silhouette. The
//! second normal, and the emissive in a frame without diffusion, keep
//! whatever the image held, since only draws stencil-tested to the surfaces
//! read them, and the decals, which discard the sky by its depth first.
//! The emissive is now cleared in every frame, by whichever of
//! `basepass_flagged` and the lighting writes it first (below).
//!
//! **The second normal** is the draft's "dual normal and skin mask". It is
//! where a per-pixel *direction* reaches lighting: the basepass reads the
//! coat's normal map, or the anisotropy direction map, exactly as
//! `read_surface` does, and stores what it resolves. The coat's normal is a
//! surface of its own even with no map, since it is the interpolated normal
//! where the base's is normal-mapped and decalled. A model with neither
//! keeps its shading normal there before any decal tilts it, the draft's
//! "scene normals in dual normal", for the decals to fade by. The two alpha
//! bits say which the `rgb` is, and their 1 is the draft's skin mask, the
//! shading normal of a subsurface surface; nothing reads the mask yet,
//! because the radius above is already the diffusion's mask. Six colour
//! targets are 36 bytes a pixel, within the eight attachments Vulkan and
//! Metal offer and the 64 bytes an Apple GPU's tile memory holds per pixel.
//!
//! Only the decals read an unflagged surface's second normal, so the basepass
//! attaches it only in a frame with decals, and otherwise writes the draft's
//! four targets through the `ORRIN_GBUFFER_FOUR` variants, which have no
//! output for it. Not the one MAIN shader for both with that output left
//! unattached: Vulkan discards it, but the validation layer warns of it on
//! every draw and Metal's handling of it is its own; the price is three more
//! manifest rows and three more variants in every surface shader's artifact.
//! Flagged content writes it either way, and
//! where the basepass did not, clears it first to a normal facing the camera,
//! whose kind is never a direction. A frame with neither has no writer, and
//! the lighting, which reads it only for the coat and anisotropy, binds the
//! normal in its place.
//!
//! **The basepass** draws what the prepass would: the same vertex shader (with
//! the light channels passed on), the same surface reading, the same
//! unmasked-then-masked draws of the cull's commands, through the prepass's
//! pipeline layout so the descriptor sets the renderer already builds for the
//! prepass bind to it unchanged. A surface shader draws here through a twin of
//! its own ([`Twin::Basepass`]), which binds the prepass twins' set 5. It
//! stores the roughness it read, and beside it only the kernel specular
//! antialiasing widens that by, since a decal may change the roughness after
//! it and lighting widens what the decals left.
//!
//! **The draft's steps** map onto five nodes. Its three prepass steps are
//! `deferred_prepass` (1/3, the large surfaces' depth) and
//! `deferred_prepass_motion` (2/3 and 3/3, the flagged surfaces' depth and
//! motion: one node, since the two steps' outputs are the same and only the
//! artist's two flags tell them apart, which here are one class bit). Its
//! five basepass steps are `basepass` (1/5 to 4/5, the draft's four targets,
//! and the second normal where decals read it) and `basepass_flagged` (5/5,
//! all six). The draft splits them to stay under a pixel shader's output
//! limit; six targets are under every device's eight here, so what the split
//! is kept for is the cost of the shader every unflagged surface runs, which
//! has no emissive output and no second direction to read, and the flagged
//! surfaces' depth ahead of everything they hide. Each node is described
//! below; the flag (`cull::Variant::flagged`) is set by a material's record
//! emitting or its model being the coat or anisotropy, or by a surface
//! function that may write emission, and only on this path.
//!
//! **The prepass and the order** are the draft's partial prepass and its
//! alternated basepass. The cull divides the camera into two views by size
//! (`cull::Split`): a surface is large when the longest side of its bounds
//! spans [`DeferredSettings::prepass_size`] of the view's height at its depth,
//! or when its mesh is marked `always_prepass`. `deferred_prepass` draws the
//! large unmasked surfaces into the basepass's depth alone, from the position
//! stream alone, through the basepass's own transform (`prepass.vert` built
//! with `ORRIN_DEPTH_ONLY`, its `gl_Position` invariant), so the two agree to
//! the bit. Skinned meshes are in it, since both read the pose the arena
//! holds, and so are surface shaders, which can neither move a vertex nor
//! discard. Cutouts are not: a depth-only cut samples and discards, which
//! costs the early test the pass exists for. The basepass then draws the
//! large cutouts, the small surfaces and the small cutouts, nearer-tested and
//! written as before, and last the prepassed surfaces under an equal test
//! with no depth write, so their G-buffer texels are written once a pixel and
//! everything they hide is rejected before it shades. A frame whose prepass
//! would be empty declares no node and culls one camera view, and a size of
//! zero culls one view all of it large.
//!
//! Nothing is sorted front to back. A multi-draw draws its batches in their
//! order and each batch's instances in the order the cull appended them, and
//! a coarser order would be a camera view per depth bin: another row of the
//! dispatch and block of commands apiece. What it could save is little, since
//! the prepass's own overdraw writes depth alone and the equal draws have
//! none; only the small surfaces overdraw each other unsorted, and they are
//! the cheap ones. Order does decide exact ties, which the prepass moves: two
//! prepassed surfaces at one depth both pass the equal test and the later
//! wins, and a small surface at a prepassed one's depth fails the nearer test
//! and loses, where in one pass the earlier drawn won either way.
//!
//! So the rule for an exact tie, with every node in: whatever is in depth
//! first wins against what is drawn nearer-tested after it, and of two drawn
//! equal-tested the later wins. Flagged unmasked surfaces are in depth after
//! the large ones and before everything else, and are redrawn equal-tested
//! last but for the flagged cutouts, which are nearer-tested and lose every
//! tie; where a flagged surface ties an unflagged prepassed one, the flagged
//! one's G-buffer wins and the unflagged one's motion stays. Ties are where
//! the deferred path's pictures differ from one drawn in a single pass.
//!
//! **Flagged content** is the draft's basepass step 5/5, for the materials
//! its artist flags "Allow Emissive" or "Allow Dual Normal": here those whose
//! record emits or whose model keeps a direction in the second normal, or
//! whose surface function may write emission (`cull::Variant::flagged`, set
//! on this path alone). The basepass draws the rest through the
//! `ORRIN_GBUFFER_MAIN` variant of `gbuffer.frag`, with no emissive output and
//! no coat or anisotropy branch, into four or five targets (above);
//! `basepass_flagged` then
//! draws the flagged, cutouts first, nearer-tested and written, into all six,
//! clearing the emissive as it attaches it, since no other surface writes it.
//! A frame where nothing loaded is flagged declares no such node, and the
//! lighting clears the emissive instead. Its unmasked part is drawn first by
//! the motion prepass below, and here again under the equal test with the
//! velocity masked off; its cutouts, which no prepass takes, draw their motion
//! here. The split is the draft's way of keeping the main
//! basepass to the fewest outputs; this engine's six are under every
//! device's limit, so what it buys is the shader the common surface runs.
//! Its one visible effect is the order of exact ties between a flagged and an
//! unflagged surface, which the later node's nearer test gives the earlier;
//! the motion prepass below then turns that round (the tie rule above).
//!
//! **The motion prepass** (`deferred_prepass_motion`) is the draft's prepass
//! steps 2/3 and 3/3 as one node, since their outputs are the same: after the
//! depth prepass, the flagged unmasked surfaces of both camera halves into
//! the depth and the velocity, through `prepass.vert` built with
//! `ORRIN_MOTION_ONLY` (the position stream, the invariant `gl_Position` and
//! the two clip positions) and `gbuffer_motion.frag`, which samples nothing
//! and writes the motion as `gbuffer.frag` does. It clears the velocity, which
//! the basepass then loads. Surface shaders are in it as they are in the
//! depth prepass, since a function can neither move a vertex nor discard, and
//! no function changes the motion. What it buys is that everything a flagged
//! surface hides is rejected by depth before the basepass shades it, as the
//! first step does for the large surfaces. It moves exact ties again: there
//! a flagged unmasked surface now beats an unflagged one drawn nearer-tested.
//!
//! **The decals** are the draft's direct G-buffer decal pass
//! (`deferred_decals`), in place of the basepass stamping them: no D-buffer
//! and no target of their own, each decal blended straight into the albedo
//! and the normal, so the basepass pays nothing for them and a decal only for
//! the pixels its box covers. A decal draws its box with the front faces
//! culled, so the back faces reach every pixel the box holds a surface at,
//! the camera inside it too, and `gbuffer_decal.frag` puts the basepass's
//! depth back into the world and discards outside the box; the test is in the
//! shader because a pass may not both sample the depth and attach it. The
//! angle fade tests the shading normal the second normal holds, as forward's
//! tests its own. They draw in the order the frame extracted them, which is
//! the order `apply_decals` loops in, and a frame with none declares no node.
//!
//! What lands is `apply_decals` for one decal, each target taking it by a
//! blend, since nothing here can read the target it writes. The albedo is
//! blended over by the coverage, in linear light through the sRGB target, as
//! forward mixes it. The roughness is the same target's alpha, so a decal
//! that authors one draws twice: the first draw fades the alpha by one less
//! the coverage, and the second adds the decal's roughness times it, which
//! together are forward's mix. The normal target holds `n/2 + 1/2`, and
//! forward adds the decal's tilt `t` to `n` and normalises. Every reader
//! normalises what it decodes, so only the direction of `n + t` has to land,
//! not its length: the first draw blends the target over by `a = m / (1 + m)`
//! toward the encoding of `t / m`, `m` the tilt's largest component, which
//! decodes to `(n + t) / (1 + m)`, forward's direction with every component
//! inside the target's range, under a mask that leaves the light channels in
//! the alpha alone. Not an addition of the tilt in the encoding, which clamps
//! wherever `n + t` leaves the unit cube: on ground seen from above that is
//! the encoded `y` over most of a crater, and the highlight across it goes
//! narrow and dim. The price is length: under a tilt of `m` the stored vector
//! is `1 / (1 + m)` of a unit one at best, so its direction is resolved
//! about `1 + m` times as coarsely, a quarter of a degree at `m = 1`. That is
//! exact for one decal. Where decals overlap, the later tilt is weighed
//! against the earlier result's shortened length rather than forward's unit
//! one: `(1 + m) / |n + t|` times forward's weight, from about one to the
//! root of two for a tilt across the surface at a strength of at most one.
//!
//! **A decal's material** is the draft's flag for a decal that writes a new
//! BRDF id: one that names a material makes the surface that material where
//! it lands rather than tinting the one it had — a puddle's coat, blood's
//! scattering, bare metal. A node of its own ahead of the blends,
//! `deferred_decal_ids`, draws each such box and writes what the
//! stencil, the resolve and the lighting take with the id and so must agree
//! with it: the integer target's id, shading model, metallic and reflectance
//! (the depth bias as zero, so no imprint where it cuts), the second normal and
//! its subsurface mask; the radius follows the id, being the lighting's to
//! write. It is a **cutout** where
//! the coverage reaches a half, by design: an id blended is some other row's
//! id, so blending is off, as Vulkan requires of an integer target anyway, and
//! the edge is hard. Its own node rather than two more attachments of the
//! blends, because the cutout discards pixels the blends must still draw, so
//! it is a draw of its own either way, and a frame with no such decal then
//! attaches nothing more. The metallic is the decal's where it authors a
//! surface, as forward takes it, and the material's factor otherwise, since it
//! shares a channel with the reflectance; colour, roughness and normal stay
//! the blends', and the specular kernel and the emission the receiver's. The
//! coat's normal is the receiver's plane from the depth, as is the shading
//! normal it writes for a model with no second direction, since the
//! basepass's is under its own attachment, and an anisotropic stretch runs
//! along the decal's axes: no map of the material is read, since lighting
//! reads its constants by the id. Ahead of the blends because they read the
//! second normal it writes, and a pass may not sample what it attaches; so
//! a blend under a material's cut fades by that plane. The forward path
//! ignores it.
//!
//! What a decal cannot do here is read the surface under it. Its **metallic**
//! is applied only by a decal that names a material: it is in the integer
//! target, which no blend reaches, so for any other decal the resolve's `f0`
//! and the lighting see the basepass's. Its angle fade
//! tests the **normal before every decal**, from the second normal, where
//! forward's later decals test the normal the earlier ones tilted; and where
//! the second normal is no shading normal it tests something else: the
//! coat's own normal on a coat, and on an anisotropic surface, or under a
//! material's cut, the **plane the depth gives**, which at a contact line
//! takes the facing of the surface standing in the decal. The steps to the
//! nearer neighbour that give that plane stand in for the derivatives, the
//! texture's gradients included. And the specular antialiasing kernel is the
//! basepass's, so a decal's own normal map does not widen the highlight
//! across it as forward's does. That is the lesser gap, and not carried: a
//! kernel of the tilt added into the velocity target's reserved alpha moves a
//! few dozen pixels a capture and costs a read in every lighting draw.
//!
//! **The resolve** exists because the rest of the frame was written against the
//! prepass, and it is cheaper to hand that over than to teach every reader a
//! second source. Two of the prepass's four images are the G-buffer's own:
//! normal and motion are read by sampling `rgb` and `rg`, so the wider formats
//! read the same values at better precision, and the frame names those
//! G-buffer images in their place. The other two cannot be: the depth is
//! attached by the transparency and refraction passes, which need the D32
//! format their pipelines were built for, and the material target is `f0`,
//! which nothing here stores. So the basepass draws into the prepass's own
//! depth, and a full-screen draw writes the material target and copies that
//! depth into the G-buffer's depth-stencil target through `gl_FragDepth`, to
//! the bit. The copy runs that way round because the stencil beside it is
//! written after the resolve, by each light's volume (`vulkan::deferred`), and
//! the render graph orders every read of an image after every write to it: a
//! depth the resolve sampled could take no stencil written later.
//!
//! **The depth bias** is the draft's detail-biased depth: a surface the
//! basepass parallax-maps is shaded at a point behind its geometry, and the
//! basepass stores how far behind, along the view ray, in the surface
//! target's twelve bits (`gbuffer.glsl` has the step and the range). It is
//! exactly zero on every surface that does not march and where the march
//! stays at the top of the field, so those pixels' depth is never touched. The
//! resolve imprints it into a depth of its own, `deferred_detail_depth`,
//! moving each biased pixel back along its ray, and copies the rest to the
//! bit; the contact shadows and the ambient occlusion read that instead of
//! the basepass's, so the joints of a brick wall shadow and occlude as joints.
//!
//! Its own image, an R32 float target of the resolve's, rather than the draft's
//! transfer back into the depth the frame tests, for two reasons. The
//! G-buffer's depth-stencil cannot be it: its stencil is written by the light
//! volumes after the contact shadows and the occlusion run, the graph orders
//! every read of an image after every write, and the contact shadows feed the
//! sun's mask that writes it too; and a pass may not sample the depth it
//! stencil-tests. The basepass's depth cannot either: the blended queues and
//! the prepassed surfaces' equal test need it as rasterised. What it costs is
//! four bytes a pixel and one more target written by a draw that runs anyway.
//!
//! The rest of the frame keeps the flat depth, on purpose. The sun's mask and
//! the lighting reconstruct positions for shadow lookups into maps drawn
//! from the flat geometry, where a point moved behind it would shadow itself,
//! and the plane they derive from neighbouring depths would follow the bricks'
//! edges; the light volumes' depth test must agree with those positions; the
//! decals run before the resolve; and the reflections, the motion, the lens
//! and the fog gain nothing from centimetres. A material decal zeroes the bias
//! where it cuts, and the shadow maps and the forward path never see it, so a
//! parallax surface differs from forward exactly by its contact shadows and
//! occlusion. [`DeferredSettings::detail_depth`] turns it off, which is that
//! forward picture.
//!
//! **Two samples** are the draft's: every G-buffer target and the basepass's
//! depth at two, behind [`DeferredSettings::msaa`], on in a new scene, and
//! `Feature::DeferredMsaa`.
//! The depth prepass, the basepass and both decal nodes draw into two-sample
//! twins of their targets, through pipelines built at two samples from the same
//! descriptions, so the prepass's equal test holds sample by sample. The
//! surface target is a sixteen-bit UNORM at two samples: an integer target
//! multisampled needs `framebufferIntegerColorSampleCounts` above one, which
//! many drivers do not report, and the UNORM carries the same integers exactly
//! (`gbuffer.glsl`), so every writer of it at two samples is a variant that
//! stores them so, a surface shader's twin included.
//!
//! A cutout spends its two samples on its coverage, as the forward pass's
//! multisampled cutouts spend four, rather than being cut by a test: its
//! pipeline turns alpha to coverage on over the plain shader, which writes
//! forward's `mask_coverage` into output 0's alpha, the velocity target's
//! reserved one, masked off the target so the zero stays; the draft's
//! alpha-tested content on alpha to coverage. A cutout's partly covered pixel
//! holds two surfaces, which the edges mark, so its samples are lit apart. Not
//! a coverage of its own per sample from the alpha's derivatives: without
//! `gl_SampleMask` that is a shader run once a sample, which the basepass's
//! cutouts would pay on every pixel they cover.
//!
//! Both decal nodes draw a sample at a time, their variants reading the
//! depth, and the blends the second normal, at `gl_SampleID`, so each sample
//! is put back at its own location, tested against the box and stamped or
//! left on its own, by its own facing: a decal on the ground
//! reaches the ground's sample behind a silhouette and not the other. The
//! per-pixel draw that writes both samples through `gl_SampleMask` would be a
//! pixel's cost rather than two, but a pipeline whose shader declares it is one
//! vulkano 0.35 panics on.
//!
//! Then `deferred_msaa_resolve`, after both decal nodes and in the resolve's
//! place, hands the passes that read the G-buffer at one sample what they
//! were written against, from sample 0: the normal and the motion the
//! screen-space passes take, into single-sample targets of their own; the
//! prepass's material, as the resolve derives it, and the detail depth. It
//! marks in `deferred_edges` the pixels whose two samples are different
//! surfaces (another BRDF id or shading model, normals more than about 26
//! degrees apart, or view distances more than 2% apart), the only pixels
//! whose second sample is lit (`vulkan::deferred`), and writes the
//! prepass's depth: the mean of the two where they are one surface, which is
//! the pixel centre's depth on a plane and so what one sample rasterises, and
//! sample 0's at an edge. The albedo, the surface, the emissive and the second
//! normal are never resolved: only the lighting reads them, and it reads them
//! a sample at a time (`vulkan::deferred`). Nor is the G-buffer's
//! depth-stencil: `deferred_sample_depth` copies the two-sample depth into a
//! two-sample one, sample by sample, for the reason the resolve copies it at
//! one.
//!
//! Built on the first frame that asks for the deferred path, so a session that
//! never does compiles none of it; the two-sample pass on the first frame
//! drawn at two.
//!
//! [`DeferredSettings::prepass_size`]: crate::scene::DeferredSettings::prepass_size
//! [`DeferredSettings::detail_depth`]: crate::scene::DeferredSettings::detail_depth
//! [`DeferredSettings::msaa`]: crate::scene::DeferredSettings::msaa

use glam::{Mat4, Vec3};

use crate::gfx::format::{Format, SampleCount};
use crate::gfx::rhi::{
    BindGroupId, Binding, BindingResource, Blend, BufferId, ColorMask, ColorWrites, CullMode,
    DepthCompare, DepthTest, Device, Encoder, GraphicsPipelineDesc, PipelineId, TextureViewId,
    Topology, Viewport,
};
use crate::gfx::shaders::ShaderId;
use crate::gfx::{DecalInstance, MAX_DECALS, PositionVertex, SurfaceVertex};

use super::cull::{DrawRegion, Draws, Surface};
use super::prepass::{GeometryPrepass, MATERIAL_FORMAT};
use super::surface::{Surfaces, Twin};
use super::swapchain::DEPTH_FORMAT as PREPASS_DEPTH_FORMAT;

pub(super) const DEPTH_FORMAT: Format = Format::D32FloatS8;
pub(super) const VELOCITY_FORMAT: Format = Format::Rgba16Float;
pub(super) const NORMAL_FORMAT: Format = Format::Rgb10A2Unorm;
pub(super) const ALBEDO_FORMAT: Format = Format::Rgba8Srgb;
pub(super) const SURFACE_FORMAT: Format = Format::Rgba16Uint;
pub(super) const EMISSIVE_FORMAT: Format = Format::Rgba16Float;
pub(super) const DUAL_NORMAL_FORMAT: Format = Format::Rgb10A2Unorm;
/// The detail depth: a colour target, since the resolve's one depth
/// attachment is the copy, and the depth's own 32-bit float.
pub(super) const DETAIL_DEPTH_FORMAT: Format = Format::R32Float;

/// The draft's two samples.
pub(super) const MSAA_SAMPLES: SampleCount = SampleCount::Sample2;
/// The surface target's format at two samples: the integers, carried exactly.
pub(super) const MSAA_SURFACE_FORMAT: Format = Format::Rgba16Unorm;
/// The basepass's depth at two samples, in its own format.
pub(super) const MSAA_DEPTH_FORMAT: Format = PREPASS_DEPTH_FORMAT;
/// Marks a pixel whose two samples are different surfaces.
pub(super) const EDGES_FORMAT: Format = Format::R8Unorm;

/// In the order `gbuffer.frag` declares its outputs.
const COLOR_FORMATS: [Format; 6] = [
    VELOCITY_FORMAT,
    NORMAL_FORMAT,
    ALBEDO_FORMAT,
    SURFACE_FORMAT,
    EMISSIVE_FORMAT,
    DUAL_NORMAL_FORMAT,
];

/// The same at two samples.
pub(super) const MSAA_COLOR_FORMATS: [Format; 6] = [
    VELOCITY_FORMAT,
    NORMAL_FORMAT,
    ALBEDO_FORMAT,
    MSAA_SURFACE_FORMAT,
    EMISSIVE_FORMAT,
    DUAL_NORMAL_FORMAT,
];

/// What unflagged content writes, in the order the `ORRIN_GBUFFER_MAIN`
/// variant declares its outputs: all but the emissive target.
const MAIN_FORMATS: [Format; 5] = [
    VELOCITY_FORMAT,
    NORMAL_FORMAT,
    ALBEDO_FORMAT,
    SURFACE_FORMAT,
    DUAL_NORMAL_FORMAT,
];

/// The same at two samples.
const MSAA_MAIN_FORMATS: [Format; 5] = [
    VELOCITY_FORMAT,
    NORMAL_FORMAT,
    ALBEDO_FORMAT,
    MSAA_SURFACE_FORMAT,
    DUAL_NORMAL_FORMAT,
];

/// A two-sample cutout's writes, the velocity's reserved alpha masked off, for
/// as many targets as its pipeline has.
const COVERAGE_WRITES: [ColorMask; 6] = [
    ColorMask::Rgb,
    ColorMask::All,
    ColorMask::All,
    ColorMask::All,
    ColorMask::All,
    ColorMask::All,
];

/// What `deferred_msaa_resolve.frag` writes, in its order; the last only in
/// the variant that writes the detail depth.
const MSAA_RESOLVE_FORMATS: [Format; 5] = [
    VELOCITY_FORMAT,
    NORMAL_FORMAT,
    MATERIAL_FORMAT,
    EDGES_FORMAT,
    DETAIL_DEPTH_FORMAT,
];

/// The sets the prepass's layout holds, which a twin lifts before its own.
const PREPASS_SETS: u32 = 4;

/// The material textures' set, in the prepass's layout.
const TEXTURE_SET: u32 = PREPASS_SETS - 1;

/// Where `gbuffer_decal.frag` declares the basepass's depth and its second
/// normal, after the prepass's sets it lifts.
const DECAL_DEPTH_SET: u32 = PREPASS_SETS;

/// The targets a decal blends into, in the order `gbuffer_decal.frag`
/// declares its outputs.
const DECAL_FORMATS: [Format; 2] = [ALBEDO_FORMAT, NORMAL_FORMAT];

/// The material table's set, in the prepass's layout.
const MATERIAL_SET: u32 = 2;

/// What the prepass drew into depth is drawn last by the basepass, under this
/// test and with the depth left as the prepass wrote it.
const PREPASSED_DEPTH: DepthTest = DepthTest {
    write: false,
    compare: DepthCompare::Equal,
};

/// Flagged content's writes under [`PREPASSED_DEPTH`]: every target but the
/// velocity, which its motion prepass wrote.
const PREPASSED_FLAGGED_WRITES: [ColorMask; 6] = [
    ColorMask::None,
    ColorMask::All,
    ColorMask::All,
    ColorMask::All,
    ColorMask::All,
    ColorMask::All,
];

/// What differs between the geometry drawn at one sample and at two.
struct Shape {
    samples: SampleCount,
    /// Flagged content's targets, then the rest's.
    color_formats: &'static [Format; 6],
    main_formats: &'static [Format; 5],
    /// The targets a decal's material is cut into, in the order the
    /// `ORRIN_DECAL_ID` variant declares its outputs.
    decal_id_formats: [Format; 2],
    basepass: ShaderId,
    /// The cutouts': at two samples the plain shader, which writes the
    /// coverage alpha to coverage spends instead of testing.
    masked: ShaderId,
    /// The two above for unflagged content.
    main: ShaderId,
    main_masked: ShaderId,
    /// The same without the second normal, for a frame without decals.
    four: ShaderId,
    four_masked: ShaderId,
    decal: ShaderId,
    decal_id: ShaderId,
}

const ONE_SAMPLE: Shape = Shape {
    samples: SampleCount::Sample1,
    color_formats: &COLOR_FORMATS,
    main_formats: &MAIN_FORMATS,
    decal_id_formats: [SURFACE_FORMAT, DUAL_NORMAL_FORMAT],
    basepass: ShaderId::GbufferFrag,
    masked: ShaderId::GbufferFragMasked,
    main: ShaderId::GbufferFragMain,
    main_masked: ShaderId::GbufferFragMainMasked,
    four: ShaderId::GbufferFragMainFour,
    four_masked: ShaderId::GbufferFragMainFourMasked,
    decal: ShaderId::GbufferDecalFrag,
    decal_id: ShaderId::GbufferDecalFragId,
};

const TWO_SAMPLES: Shape = Shape {
    samples: MSAA_SAMPLES,
    color_formats: &MSAA_COLOR_FORMATS,
    main_formats: &MSAA_MAIN_FORMATS,
    decal_id_formats: [MSAA_SURFACE_FORMAT, DUAL_NORMAL_FORMAT],
    basepass: ShaderId::GbufferFragMsaa,
    masked: ShaderId::GbufferFragMsaa,
    main: ShaderId::GbufferFragMainMsaa,
    main_masked: ShaderId::GbufferFragMainMsaa,
    four: ShaderId::GbufferFragMainFourMsaa,
    four_masked: ShaderId::GbufferFragMainFourMsaa,
    decal: ShaderId::GbufferDecalFragMsaa,
    decal_id: ShaderId::GbufferDecalFragIdMsaa,
};

/// The basepass pipeline, built-in or a surface shader's twin of it; a
/// `masked` one is two-sided, for the reason the prepass has its own pair,
/// and a `flagged` one writes every target. An unflagged one writes the main
/// four, and the second normal as well where `second_normal`.
fn pipeline_desc(
    shape: &'static Shape,
    fragment: crate::gfx::rhi::ShaderRef,
    masked: bool,
    flagged: bool,
    second_normal: bool,
) -> GraphicsPipelineDesc<'static> {
    // At two samples a cutout spends them by the coverage its shader writes
    // into the velocity's reserved alpha, which is masked off the target so
    // the reserved zero stays.
    let coverage = masked && shape.samples != SampleCount::Sample1;
    let color_formats: &'static [Format] = if flagged {
        shape.color_formats
    } else if second_normal {
        shape.main_formats
    } else {
        &shape.main_formats[..4]
    };
    GraphicsPipelineDesc {
        vertex: ShaderId::GbufferVert.into(),
        fragment,
        color_formats,
        depth_format: Some(PREPASS_DEPTH_FORMAT),
        vertex_streams: &[PositionVertex::STREAM, SurfaceVertex::STREAM],
        cull: if masked {
            CullMode::None
        } else {
            CullMode::Back
        },
        depth_test: Some(DepthTest {
            write: true,
            compare: crate::gfx::depth::NEARER,
        }),
        stencil: None,
        partial_texture_set: Some(PREPASS_SETS - 1),
        dynamic_depth_bias: false,
        samples: shape.samples,
        alpha_to_coverage: coverage,
        immutable_samplers: &[],
        blend: Blend::None,
        topology: Topology::Triangles,
        color_writes: if coverage {
            ColorWrites::Masked(&COVERAGE_WRITES[..color_formats.len()])
        } else {
            ColorWrites::All
        },
        attachment_blends: &[],
        layout_from: None,
        layout_prefix_from: None,
    }
}

/// What the basepass draws, by the camera's halves (`cull::Split`): the small
/// surfaces, drawn as they come, and the large, whose unmasked part the
/// prepass drew into depth first. A frame with no prepass has the small half
/// alone, which is then the undivided camera; one where every surface is
/// large has the large alone.
#[derive(Clone, Copy)]
pub(super) struct BasepassDraws<'a> {
    pub small: Option<Draws<'a>>,
    pub large: Option<Draws<'a>>,
}

/// A camera half's regions of one side of the flag.
fn flag_regions(view: Option<Draws<'_>>, flagged: bool) -> impl Iterator<Item = DrawRegion> + '_ {
    view.into_iter()
        .flat_map(Draws::regions_by_surface_shader)
        .filter(move |region| region.variant.flagged == flagged)
}

pub(super) struct GbufferPass {
    shape: &'static Shape,
    /// The three below are indexed by whether they attach the second normal,
    /// which only a frame with decals does.
    pipeline: [PipelineId; 2],
    /// Two-sided with a cut, or at two samples with alpha to coverage.
    masked_pipeline: [PipelineId; 2],
    /// The unmasked pipeline under [`PREPASSED_DEPTH`].
    prepassed: [PipelineId; 2],
    /// The first two for flagged content, writing every target.
    flagged: [PipelineId; 2],
    /// The third for flagged content, but for the velocity.
    flagged_prepassed: PipelineId,
    /// The prepass's: positions in, depth out, through the basepass's own
    /// transform so the two agree to the bit.
    depth: PipelineId,
    /// The motion prepass's: the same, and the velocity beside the depth.
    motion: PipelineId,
    /// A decal's first draw, indexed by whether it authors a roughness: the
    /// albedo target's alpha is then faded under it rather than kept.
    decal_first: [PipelineId; 2],
    /// A decal's second draw, for one with a roughness.
    decal_second: PipelineId,
    /// The draw that cuts a decal's material in, in a node of its own.
    decal_id: PipelineId,
    resolve: PipelineId,
    /// The resolve that also writes the detail depth.
    resolve_detail: PipelineId,
    /// At two samples, the draw that writes what the single-sample passes
    /// read from them, then the same with the detail depth.
    msaa_resolve: Option<[PipelineId; 2]>,
}

impl GbufferPass {
    /// The basepass and everything after it to the resolve, at two samples
    /// where `msaa` asks: each sample count is a pass of its own, built on the
    /// first frame drawn at it.
    pub fn new(device: &Device, prepass: &GeometryPrepass, msaa: bool) -> Self {
        let shape = if msaa { &TWO_SAMPLES } else { &ONE_SAMPLE };
        let pipeline = |fragment: ShaderId, masked, flagged, second_normal| {
            device.create_graphics_pipeline(&GraphicsPipelineDesc {
                layout_from: Some(prepass.layout_source()),
                ..pipeline_desc(shape, fragment.into(), masked, flagged, second_normal)
            })
        };
        let resolve_desc = |fragment, formats, depth_format| GraphicsPipelineDesc {
            depth_format: Some(depth_format),
            depth_test: Some(DepthTest {
                write: true,
                compare: DepthCompare::Always,
            }),
            ..GraphicsPipelineDesc::fullscreen(ShaderId::FullscreenVert, fragment, formats)
        };
        let resolve = device.create_graphics_pipeline(&resolve_desc(
            ShaderId::DeferredResolveFrag,
            &[MATERIAL_FORMAT],
            DEPTH_FORMAT,
        ));
        let resolve_detail = device.create_graphics_pipeline(&resolve_desc(
            ShaderId::DeferredResolveFragDetail,
            &[MATERIAL_FORMAT, DETAIL_DEPTH_FORMAT],
            DEPTH_FORMAT,
        ));
        let msaa_resolve = msaa.then(|| {
            [
                (ShaderId::DeferredMsaaResolveFrag, 4),
                (ShaderId::DeferredMsaaResolveFragDetail, 5),
            ]
            .map(|(fragment, targets)| {
                device.create_graphics_pipeline(&resolve_desc(
                    fragment,
                    &MSAA_RESOLVE_FORMATS[..targets],
                    PREPASS_DEPTH_FORMAT,
                ))
            })
        });
        // Front faces culled, no depth: the box's back faces reach every pixel
        // it holds a surface at, and the shader tests the depth it samples,
        // since a pass may not both sample an image and attach it.
        let decal_desc = |blends, writes| GraphicsPipelineDesc {
            cull: CullMode::Front,
            partial_texture_set: Some(TEXTURE_SET),
            attachment_blends: blends,
            color_writes: writes,
            samples: shape.samples,
            ..GraphicsPipelineDesc::fullscreen(
                ShaderId::GbufferDecalVert,
                shape.decal,
                &DECAL_FORMATS,
            )
        };
        let decal_id_desc = GraphicsPipelineDesc {
            fragment: shape.decal_id.into(),
            color_formats: &shape.decal_id_formats,
            // Unblended, as an integer target must be, and masked to what
            // follows from the material.
            ..decal_desc(&[], ColorWrites::Masked(&[ColorMask::Rgb, ColorMask::All]))
        };
        const FIRST: &[Blend] = &[Blend::Coverage, Blend::Alpha];
        let decal_first = device.create_graphics_pipeline(&GraphicsPipelineDesc {
            layout_prefix_from: Some((prepass.layout_source(), PREPASS_SETS)),
            ..decal_desc(
                FIRST,
                ColorWrites::Masked(&[ColorMask::Rgb, ColorMask::Rgb]),
            )
        });
        let decal_layout = |blends, writes| {
            device.create_graphics_pipeline(&GraphicsPipelineDesc {
                layout_from: Some(decal_first),
                ..decal_desc(blends, writes)
            })
        };
        // The shadow pass's empty fragment shader, for the reason it has one.
        let depth = device.create_graphics_pipeline(&GraphicsPipelineDesc {
            vertex: ShaderId::PrepassVertDepth.into(),
            color_formats: &[],
            vertex_streams: &[PositionVertex::STREAM],
            layout_from: Some(prepass.layout_source()),
            ..pipeline_desc(shape, ShaderId::ShadowFrag.into(), false, false, false)
        });
        let motion = device.create_graphics_pipeline(&GraphicsPipelineDesc {
            vertex: ShaderId::GbufferVertMotion.into(),
            color_formats: &[VELOCITY_FORMAT],
            vertex_streams: &[PositionVertex::STREAM],
            layout_from: Some(prepass.layout_source()),
            ..pipeline_desc(
                shape,
                ShaderId::GbufferMotionFrag.into(),
                false,
                false,
                false,
            )
        });
        Self {
            shape,
            pipeline: [(shape.four, false), (shape.main, true)]
                .map(|(fragment, second_normal)| pipeline(fragment, false, false, second_normal)),
            masked_pipeline: [(shape.four_masked, false), (shape.main_masked, true)]
                .map(|(fragment, second_normal)| pipeline(fragment, true, false, second_normal)),
            prepassed: [(shape.four, false), (shape.main, true)].map(
                |(fragment, second_normal)| {
                    device.create_graphics_pipeline(&GraphicsPipelineDesc {
                        layout_from: Some(prepass.layout_source()),
                        depth_test: Some(PREPASSED_DEPTH),
                        ..pipeline_desc(shape, fragment.into(), false, false, second_normal)
                    })
                },
            ),
            flagged: [
                pipeline(shape.basepass, false, true, true),
                pipeline(shape.masked, true, true, true),
            ],
            flagged_prepassed: device.create_graphics_pipeline(&GraphicsPipelineDesc {
                layout_from: Some(prepass.layout_source()),
                depth_test: Some(PREPASSED_DEPTH),
                color_writes: ColorWrites::Masked(&PREPASSED_FLAGGED_WRITES),
                ..pipeline_desc(shape, shape.basepass.into(), false, true, true)
            }),
            depth,
            motion,
            decal_first: [
                decal_first,
                decal_layout(
                    FIRST,
                    ColorWrites::Masked(&[ColorMask::All, ColorMask::Rgb]),
                ),
            ],
            decal_second: decal_layout(
                &[Blend::Additive, Blend::None],
                ColorWrites::Masked(&[ColorMask::Alpha, ColorMask::None]),
            ),
            decal_id: device.create_graphics_pipeline(&GraphicsPipelineDesc {
                layout_from: Some(decal_first),
                ..decal_id_desc
            }),
            resolve,
            resolve_detail,
            msaa_resolve,
        }
    }

    /// A surface shader's twin of the plain, the masked or the prepassed
    /// pipeline, or of a flagged one: the same state with `fragment`, the
    /// prepass's four sets lifted, and set 5 for the parameters.
    pub(super) fn build_twin(
        &self,
        device: &Device,
        masked: bool,
        prepassed: bool,
        flagged: bool,
        second_normal: bool,
        fragment: crate::gfx::rhi::ShaderModuleId,
    ) -> Result<PipelineId, String> {
        let with = usize::from(second_normal);
        let built_in = match (flagged, masked) {
            (true, masked) => self.flagged[usize::from(masked)],
            (false, true) => self.masked_pipeline[with],
            (false, false) => self.pipeline[with],
        };
        let desc = pipeline_desc(self.shape, fragment.into(), masked, flagged, second_normal);
        device.try_create_graphics_pipeline(&GraphicsPipelineDesc {
            layout_prefix_from: Some((built_in, PREPASS_SETS)),
            depth_test: if prepassed {
                Some(PREPASSED_DEPTH)
            } else {
                desc.depth_test
            },
            color_writes: if prepassed && flagged {
                ColorWrites::Masked(&PREPASSED_FLAGGED_WRITES)
            } else {
                desc.color_writes
            },
            ..desc
        })
    }

    /// Draw the large half's unmasked, unflagged commands into the
    /// basepass's depth alone. The sets are the basepass's first two, since
    /// the transform is all it reads; `frame_set` is
    /// [`frame_set`](Self::frame_set)'s.
    pub(super) fn record_prepass(
        &self,
        encoder: &mut Encoder,
        large: Draws<'_>,
        extent: [u32; 2],
        frame_set: BindGroupId,
        object_set: BindGroupId,
    ) {
        encoder.set_viewport(Viewport {
            origin: [0.0, 0.0],
            extent: [extent[0] as f32, extent[1] as f32],
            depth_range: [0.0, 1.0],
        });
        encoder.bind_pipeline(self.depth);
        encoder.bind_group(0, frame_set);
        encoder.bind_group(1, object_set);
        encoder.bind_geometry(true);
        for region in large
            .regions_by_flag()
            .filter(|region| !region.variant.masked && !region.variant.flagged)
        {
            encoder.draw_indexed_indirect(region.commands, region.range);
        }
    }

    /// Draw the flagged, unmasked commands of both camera halves into the
    /// basepass's depth and velocity alone, from the position stream alone,
    /// for [`record`](Self::record) to draw again under an equal test with
    /// the velocity masked off. The sets are as
    /// [`record_prepass`](Self::record_prepass)'s.
    pub(super) fn record_motion(
        &self,
        encoder: &mut Encoder,
        draws: BasepassDraws<'_>,
        extent: [u32; 2],
        frame_set: BindGroupId,
        object_set: BindGroupId,
    ) {
        encoder.set_viewport(Viewport {
            origin: [0.0, 0.0],
            extent: [extent[0] as f32, extent[1] as f32],
            depth_range: [0.0, 1.0],
        });
        encoder.bind_pipeline(self.motion);
        encoder.bind_group(0, frame_set);
        encoder.bind_group(1, object_set);
        encoder.bind_geometry(true);
        for region in [draws.large, draws.small]
            .into_iter()
            .flatten()
            .flat_map(Draws::regions_by_flag)
            .filter(|region| !region.variant.masked && region.variant.flagged)
        {
            encoder.draw_indexed_indirect(region.commands, region.range);
        }
    }

    /// Set 0 of the depth prepass and both basepass nodes: `frame` the
    /// prepass's camera block and `decals` the block its layout holds beside
    /// it, which they leave unread. Built once a frame for the three, since a
    /// transient set is a handful of allocations each.
    pub(super) fn frame_set(
        &self,
        device: &Device,
        frame: BufferId,
        decals: BufferId,
    ) -> BindGroupId {
        device.create_transient_bind_group(
            self.pipeline[1],
            0,
            &[
                Binding {
                    binding: 0,
                    resource: BindingResource::UniformBuffer(frame),
                },
                Binding {
                    binding: 1,
                    resource: BindingResource::StorageBuffer(decals),
                },
            ],
        )
    }

    /// Draw the camera's opaque commands into the G-buffer, binding the sets
    /// the renderer built for the prepass, in the draft's order: the large
    /// cutouts, the small surfaces and then the small cutouts, each tested and
    /// written as nearer, and last what the prepass drew, under an equal test.
    /// `frame_set` is [`frame_set`](Self::frame_set)'s.
    ///
    /// Unflagged content alone, into the second normal too where
    /// `second_normal`, or with `flagged` the flagged content alone, into
    /// every target: its cutouts, nearer, and then the rest, which the motion
    /// prepass drew, under the equal test with the velocity left as that
    /// wrote it.
    #[allow(
        clippy::too_many_arguments,
        reason = "a pass records from the frame's bindings; a params struct only renames the list"
    )]
    pub(super) fn record(
        &self,
        encoder: &mut Encoder,
        draws: BasepassDraws<'_>,
        flagged: bool,
        second_normal: bool,
        extent: [u32; 2],
        frame_set: BindGroupId,
        object_set: BindGroupId,
        material_set: BindGroupId,
        texture_set: BindGroupId,
        surfaces: Surfaces<'_>,
    ) {
        encoder.set_viewport(Viewport {
            origin: [0.0, 0.0],
            extent: [extent[0] as f32, extent[1] as f32],
            depth_range: [0.0, 1.0],
        });

        let sets = [frame_set, object_set, material_set, texture_set];
        let bind_all = |encoder: &mut Encoder, pipeline: PipelineId| {
            encoder.bind_pipeline(pipeline);
            for (set, group) in sets.iter().enumerate() {
                encoder.bind_group(set as u32, *group);
            }
        };

        encoder.bind_geometry(false);

        let msaa = self.shape.samples != SampleCount::Sample1;
        let second_normal = flagged || second_normal;
        let with = usize::from(second_normal);
        let draw = |encoder: &mut Encoder, region: DrawRegion, prepassed: bool| {
            let masked = region.variant.masked;
            let twin = match region.variant.surface {
                Surface::Custom(slot) => surfaces.for_slot(
                    slot,
                    if prepassed {
                        Twin::Prepassed {
                            msaa,
                            flagged,
                            second_normal,
                        }
                    } else {
                        Twin::Basepass {
                            masked,
                            msaa,
                            flagged,
                            second_normal,
                        }
                    },
                ),
                _ => None,
            };
            match twin {
                Some((pipeline, group)) => {
                    bind_all(encoder, pipeline);
                    encoder.bind_group(crate::gfx::surface::PARAMS_BINDING.0, group);
                }
                None => bind_all(
                    encoder,
                    if flagged && prepassed {
                        self.flagged_prepassed
                    } else if flagged {
                        self.flagged[usize::from(masked)]
                    } else if prepassed {
                        self.prepassed[with]
                    } else if masked {
                        self.masked_pipeline[with]
                    } else {
                        self.pipeline[with]
                    },
                ),
            }
            encoder.draw_indexed_indirect(region.commands, region.range);
        };

        let regions = |view| flag_regions(view, flagged);
        if flagged {
            for masked in [true, false] {
                for region in regions(draws.large)
                    .chain(regions(draws.small))
                    .filter(|region| region.variant.masked == masked)
                {
                    draw(encoder, region, !masked);
                }
            }
            return;
        }
        for region in regions(draws.large).filter(|region| region.variant.masked) {
            draw(encoder, region, false);
        }
        for region in regions(draws.small) {
            draw(encoder, region, false);
        }
        for region in regions(draws.large).filter(|region| !region.variant.masked) {
            draw(encoder, region, true);
        }
    }

    /// Each of `decals`, in their order, blended into the G-buffer's albedo
    /// and normal over its box. `frame` and `block` are what the basepass's
    /// set 0 holds, `texture_set` its textures, `depth` the depth it wrote,
    /// `dual_normal` its second normal after the materials were cut in, and
    /// `view_proj` the jittered matrix it was drawn with.
    #[allow(
        clippy::too_many_arguments,
        reason = "a pass records from the frame's bindings; a params struct only renames the list"
    )]
    pub(super) fn record_decals(
        &self,
        device: &Device,
        encoder: &mut Encoder,
        extent: [u32; 2],
        frame: BufferId,
        block: BufferId,
        texture_set: BindGroupId,
        depth: TextureViewId,
        dual_normal: TextureViewId,
        decals: &[DecalInstance],
        view_proj: Mat4,
    ) {
        // One layout, so the sets bound here stay bound across the three
        // pipelines.
        self.begin_decals(
            device,
            encoder,
            self.decal_first[0],
            extent,
            frame,
            block,
            texture_set,
            [depth, dual_normal],
        );
        // The upload's cap, so the index is the decal's row in the block.
        for (index, decal) in decals.iter().take(MAX_DECALS).enumerate() {
            let mut words = decal_words(decal, index, view_proj);
            let surface = decal.affects_surface;
            encoder.bind_pipeline(self.decal_first[usize::from(surface)]);
            encoder.push_constants(&words);
            encoder.draw(36, 1, 0, 0);
            if surface {
                words[17] = 1;
                encoder.bind_pipeline(self.decal_second);
                encoder.push_constants(&words);
                encoder.draw(36, 1, 0, 0);
            }
        }
    }

    /// The material of each of `decals` that names one, in their order, cut
    /// into the G-buffer's integer target and its second normal over its
    /// box; the rest as `record_decals` takes them,
    /// with `material_set` the basepass's material table. The depth is bound
    /// again where the second normal is, which this draw attaches.
    #[allow(
        clippy::too_many_arguments,
        reason = "a pass records from the frame's bindings; a params struct only renames the list"
    )]
    pub(super) fn record_decal_ids(
        &self,
        device: &Device,
        encoder: &mut Encoder,
        extent: [u32; 2],
        frame: BufferId,
        block: BufferId,
        material_set: BindGroupId,
        texture_set: BindGroupId,
        depth: TextureViewId,
        decals: &[DecalInstance],
        view_proj: Mat4,
    ) {
        self.begin_decals(
            device,
            encoder,
            self.decal_id,
            extent,
            frame,
            block,
            texture_set,
            [depth, depth],
        );
        encoder.bind_group(MATERIAL_SET, material_set);
        for (index, decal) in decals.iter().take(MAX_DECALS).enumerate() {
            let Some(material) = decal.material else {
                continue;
            };
            let mut words = decal_words(decal, index, view_proj);
            words[17] = material.0;
            encoder.push_constants(&words);
            encoder.draw(36, 1, 0, 0);
        }
    }

    /// The viewport and the sets every decal draw shares, bound with
    /// `pipeline`, whose layout all of them share; `depth_set` is set 4's
    /// depth and second normal.
    #[allow(
        clippy::too_many_arguments,
        reason = "a pass records from the frame's bindings; a params struct only renames the list"
    )]
    fn begin_decals(
        &self,
        device: &Device,
        encoder: &mut Encoder,
        pipeline: PipelineId,
        extent: [u32; 2],
        frame: BufferId,
        block: BufferId,
        texture_set: BindGroupId,
        depth_set: [TextureViewId; 2],
    ) {
        let frame_set = device.create_transient_bind_group(
            self.decal_first[0],
            0,
            &[
                Binding {
                    binding: 0,
                    resource: BindingResource::UniformBuffer(frame),
                },
                Binding {
                    binding: 1,
                    resource: BindingResource::StorageBuffer(block),
                },
            ],
        );
        let [depth, dual_normal] = depth_set.map(BindingResource::Texture);
        let depth_set = device.create_transient_bind_group(
            self.decal_first[0],
            DECAL_DEPTH_SET,
            &[
                Binding {
                    binding: 0,
                    resource: depth,
                },
                Binding {
                    binding: 1,
                    resource: dual_normal,
                },
            ],
        );
        encoder.set_viewport(Viewport {
            origin: [0.0, 0.0],
            extent: [extent[0] as f32, extent[1] as f32],
            depth_range: [0.0, 1.0],
        });
        encoder.bind_pipeline(pipeline);
        encoder.bind_group(0, frame_set);
        encoder.bind_group(TEXTURE_SET, texture_set);
        encoder.bind_group(DECAL_DEPTH_SET, depth_set);
    }

    /// The full-screen draw that writes the prepass's material target from the
    /// G-buffer and the G-buffer's depth from `depth`, the basepass's; and,
    /// given the prepass's camera `frame`, the detail depth beside them.
    #[allow(
        clippy::too_many_arguments,
        reason = "a pass records from the frame's bindings; a params struct only renames the list"
    )]
    pub(super) fn record_resolve(
        &self,
        device: &Device,
        encoder: &mut Encoder,
        extent: [u32; 2],
        depth: TextureViewId,
        albedo: TextureViewId,
        surface: TextureViewId,
        frame: Option<BufferId>,
    ) {
        let pipeline = if frame.is_some() {
            self.resolve_detail
        } else {
            self.resolve
        };
        let group = device.create_bind_group(
            pipeline,
            0,
            &[
                Binding {
                    binding: 0,
                    resource: BindingResource::Texture(depth),
                },
                Binding {
                    binding: 1,
                    resource: BindingResource::Texture(albedo),
                },
                Binding {
                    binding: 2,
                    resource: BindingResource::Texture(surface),
                },
            ],
        );
        encoder.set_viewport(Viewport {
            origin: [0.0, 0.0],
            extent: [extent[0] as f32, extent[1] as f32],
            depth_range: [0.0, 1.0],
        });
        encoder.bind_pipeline(pipeline);
        encoder.bind_group(0, group);
        if let Some(frame) = frame {
            let frame_set = device.create_transient_bind_group(
                pipeline,
                1,
                &[Binding {
                    binding: 0,
                    resource: BindingResource::UniformBuffer(frame),
                }],
            );
            encoder.bind_group(1, frame_set);
        }
        encoder.draw(3, 1, 0, 0);
    }
}

/// The views [`GbufferPass::record_msaa_resolve`] reads, each at two samples.
pub(super) struct MsaaViews {
    pub depth: TextureViewId,
    pub velocity: TextureViewId,
    pub normal: TextureViewId,
    pub albedo: TextureViewId,
    pub surface: TextureViewId,
}

impl GbufferPass {
    /// The full-screen draw that writes from the two-sample G-buffer the
    /// normal and the motion the single-sample passes read, the prepass's
    /// material, the pixels whose samples are different surfaces into the
    /// edges, and the prepass's depth; and, given the prepass's camera
    /// `frame`, the detail depth beside them.
    pub(super) fn record_msaa_resolve(
        &self,
        device: &Device,
        encoder: &mut Encoder,
        extent: [u32; 2],
        views: MsaaViews,
        frame: Option<BufferId>,
    ) {
        let pipeline = self
            .msaa_resolve
            .expect("the multisampled resolve is the two-sample pass's")
            [usize::from(frame.is_some())];
        let texture = |binding, view| Binding {
            binding,
            resource: BindingResource::Texture(view),
        };
        let group = device.create_bind_group(
            pipeline,
            0,
            &[
                texture(0, views.depth),
                texture(1, views.velocity),
                texture(2, views.normal),
                texture(3, views.albedo),
                texture(4, views.surface),
            ],
        );
        encoder.set_viewport(Viewport {
            origin: [0.0, 0.0],
            extent: [extent[0] as f32, extent[1] as f32],
            depth_range: [0.0, 1.0],
        });
        encoder.bind_pipeline(pipeline);
        encoder.bind_group(0, group);
        if let Some(frame) = frame {
            let frame_set = device.create_transient_bind_group(
                pipeline,
                1,
                &[Binding {
                    binding: 0,
                    resource: BindingResource::UniformBuffer(frame),
                }],
            );
            encoder.bind_group(1, frame_set);
        }
        encoder.draw(3, 1, 0, 0);
    }
}

/// A decal draw's push constants: its box's clip matrix, its row in the
/// block, and a last word each draw sets for itself.
fn decal_words(decal: &DecalInstance, index: usize, view_proj: Mat4) -> [u32; 18] {
    let mut model = decal.world_to_decal.inverse();
    // The unit box is its own mirror image, so a mirrored decal draws the same
    // box unmirrored, its faces still wound as the culling expects.
    if model.determinant() < 0.0 {
        model *= Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
    }
    let mut words = [0u32; 18];
    words[..16].copy_from_slice(&(view_proj * model).to_cols_array().map(f32::to_bits));
    words[16] = index as u32;
    words
}
