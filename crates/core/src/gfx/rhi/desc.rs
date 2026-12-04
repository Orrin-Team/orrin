use super::{BufferId, MeshSpan, PipelineId, SamplerId, ShaderModuleId, TextureViewId};
use crate::gfx::format::{Format, SampleCount};
use crate::gfx::graph::{BufferUsage, ImageUsage};
use crate::gfx::shaders::ShaderId;

/// The shader a pipeline stage runs: one the build embedded, or one handed to
/// [`Device::load_shader`](super::Device::load_shader) at runtime.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ShaderRef {
    BuiltIn(ShaderId),
    Loaded(ShaderModuleId),
}

impl From<ShaderId> for ShaderRef {
    fn from(shader: ShaderId) -> Self {
        ShaderRef::BuiltIn(shader)
    }
}

impl From<ShaderModuleId> for ShaderRef {
    fn from(shader: ShaderModuleId) -> Self {
        ShaderRef::Loaded(shader)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TextureDimension {
    D2,
    D2Array,
    D3,
    Cube,
}

/// What a driver needs to create a texture. `usage` is the graph's derived
/// union for graph-owned images, never hand-picked.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TextureDesc {
    pub format: Format,
    pub dimension: TextureDimension,
    pub extent: [u32; 3],
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: SampleCount,
    pub usage: ImageUsage,
    /// Never leaves a render pass, so a tiled GPU may keep it in tile memory.
    /// Only the graph's usage flags decide this.
    pub memoryless: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MemoryLocation {
    /// Device-preferred memory the CPU may write once, at creation.
    GpuOnly,
    /// Written by the CPU every frame and read by the GPU.
    Upload,
    Readback,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BufferDesc {
    pub size: u64,
    pub usage: BufferUsage,
    pub location: MemoryLocation,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct SamplerDesc {
    pub linear: bool,
    pub mipmap_linear: bool,
    pub repeat: bool,
    /// Comparison sampler for shadow lookups.
    pub compare: bool,
    pub anisotropy: Option<f32>,
    /// Upper end of the sampled mip range; `None` is unclamped.
    pub max_lod: Option<f32>,
    /// Added to every level of detail the sampler computes, held to what the
    /// device allows: negative samples finer mips. What a material sampled
    /// at the render extent is given so it is as sharp as it would be at the
    /// output's. Metal has no such state on a sampler, so there it is zero.
    pub lod_bias: f32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VertexFormat {
    Float2,
    Float3,
    Float4,
    /// Four bytes, each an unsigned-normalised channel.
    Unorm8x4,
    /// Two signed-normalised 16-bit channels.
    Snorm16x2,
    /// Four signed-normalised 16-bit channels.
    Snorm16x4,
}

/// One attribute of a vertex stream. Matched to the shader by name, as the
/// vertex shaders declare their inputs by the names of the structs' fields.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct VertexAttribute {
    pub name: &'static str,
    pub format: VertexFormat,
    pub offset: u32,
}

/// One vertex buffer binding of a pipeline. Stream `i` binds at Metal buffer
/// index `VERTEX_STREAM_BASE + i`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct VertexStream {
    pub stride: u32,
    pub per_instance: bool,
    pub attributes: &'static [VertexAttribute],
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CullMode {
    None,
    Back,
    Front,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Topology {
    Triangles,
    Lines,
}

/// How a draw combines with what is already in every colour attachment.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Blend {
    None,
    /// Source-alpha over.
    Alpha,
    /// Per-channel maximum, for a mask where overlapping draws must not take a
    /// channel back down.
    Max,
    /// Plain addition of source and destination, which is commutative — the
    /// property order-independent transparency rests on.
    Additive,
    /// `dst = dst * (1 - src)`: a running product, commutative for the same
    /// reason, and why the target it multiplies into is cleared to one.
    Revealage,
    /// Premultiplied `over`: the fragment already composited its background, so
    /// what accumulates is radiance that replaced what was behind it.
    Premultiplied,
    /// Source-alpha `over` on colour, and on alpha the destination scaled by
    /// one minus the source's with nothing added: a value kept in alpha faded
    /// by what the draw covers, for an additive draw after it to lay its own
    /// share onto. One draw cannot do both, since its alpha would have to be
    /// the weight and the value at once.
    Coverage,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DepthCompare {
    /// Forward-Z, which only the shadow maps still use. See [`crate::gfx::depth`].
    Less,
    /// Against a depth another pass already wrote, which is how a one-sample
    /// forward pass gets perfect early-Z from the geometry prepass.
    Equal,
    /// For geometry that sits exactly on the far plane, which the depth clear
    /// would otherwise reject.
    LessOrEqual,
    /// The camera's reversed-Z convention, [`crate::gfx::depth::NEARER`].
    Greater,
    /// [`crate::gfx::depth::NEARER_OR_EQUAL`].
    GreaterOrEqual,
    /// Every fragment passes, for a draw whose whole purpose is the depth it
    /// writes.
    Always,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DepthTest {
    pub write: bool,
    pub compare: DepthCompare,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StencilCompare {
    Always,
    /// Against the reference, under the compare mask: how a pass runs over
    /// the pixels of one shading model and no other.
    Equal,
    /// Against the reference, under the compare mask: how a pass skips the
    /// pixels nothing was rasterised into, whose model is zero.
    NotEqual,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StencilOp {
    Keep,
    /// Write the reference, under the write mask.
    Replace,
    /// Add one, wrapping to zero past the top, under the write mask: a write
    /// mask of the low bits makes them a counter that wraps within itself.
    IncrementWrap,
    /// Take one away, wrapping to the top below zero, under the write mask.
    DecrementWrap,
}

/// What one face's stencil test compares and does.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StencilFace {
    pub compare: StencilCompare,
    /// Both tests passed.
    pub pass: StencilOp,
    /// The stencil test failed.
    pub fail: StencilOp,
    /// The stencil test passed and the depth test failed.
    pub depth_fail: StencilOp,
}

/// The stencil test: a face of its own for front- and back-facing triangles,
/// which a volume counted by its depth failures needs, under masks both share.
/// The reference is not part of it: it is set per draw with
/// [`Encoder::set_stencil_reference`], so one pipeline serves every value it
/// is compared against or writes.
///
/// [`Encoder::set_stencil_reference`]: super::Encoder::set_stencil_reference
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StencilTest {
    pub front: StencilFace,
    pub back: StencilFace,
    /// The bits the comparison reads.
    pub compare_mask: u8,
    /// The bits a write may change.
    pub write_mask: u8,
}

impl StencilTest {
    /// The same test on both faces.
    pub fn both(face: StencilFace, compare_mask: u8, write_mask: u8) -> Self {
        Self {
            front: face,
            back: face,
            compare_mask,
            write_mask,
        }
    }
}

/// Which colour attachments a pipeline writes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ColorWrites<'a> {
    All,
    /// Only the first. For a pass that shares a render pass whose later
    /// attachments belong to someone else and whose shader declares one
    /// output: an undeclared output left unmasked is undefined data.
    First,
    /// None, for a draw whose whole purpose is the stencil it writes in a pass
    /// whose colour attachments its neighbours draw into.
    None,
    /// The channels of each attachment in turn, for a draw that blends some
    /// of a target's channels and must leave the others as they are.
    Masked(&'a [ColorMask]),
}

/// The channels of one colour attachment a pipeline writes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ColorMask {
    All,
    Rgb,
    Alpha,
    None,
}

impl ColorWrites<'_> {
    /// What attachment `index` of the pipeline writes.
    pub fn mask(&self, index: usize) -> ColorMask {
        match self {
            ColorWrites::All => ColorMask::All,
            ColorWrites::First if index == 0 => ColorMask::All,
            ColorWrites::First | ColorWrites::None => ColorMask::None,
            ColorWrites::Masked(masks) => masks.get(index).copied().unwrap_or(ColorMask::None),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Viewport {
    pub origin: [f32; 2],
    pub extent: [f32; 2],
    pub depth_range: [f32; 2],
}

/// A graphics pipeline as the pilot passes need it: two shaders, the formats
/// they render into, and fixed-function state at its defaults. It grows with the
/// passes that need more, never ahead of them.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct GraphicsPipelineDesc<'a> {
    pub vertex: ShaderRef,
    pub fragment: ShaderRef,
    pub color_formats: &'a [Format],
    pub depth_format: Option<Format>,
    pub vertex_streams: &'a [VertexStream],
    pub cull: CullMode,
    pub depth_test: Option<DepthTest>,
    /// Only with a `depth_format` that has a stencil.
    pub stencil: Option<StencilTest>,
    /// The set whose binding 0 is the material texture array, to be created
    /// partially bound where the device allows it.
    pub partial_texture_set: Option<u32>,
    /// Depth bias, scissor and viewport are dynamic rather than viewport alone.
    pub dynamic_depth_bias: bool,
    pub samples: SampleCount,
    /// Spend the samples on a cutout's edge instead of testing it hard.
    pub alpha_to_coverage: bool,
    /// Samplers baked into the set layout, as `(set, binding, sampler)`. Vulkan
    /// compares immutable samplers by identity, so pipelines that must be set
    /// compatible are built around the very same `SamplerId`.
    pub immutable_samplers: &'a [(u32, u32, SamplerId)],
    pub blend: Blend,
    pub topology: Topology,
    pub color_writes: ColorWrites<'a>,
    /// Blend per colour attachment, overriding `blend` where non-empty.
    pub attachment_blends: &'a [Blend],
    /// Use this pipeline's whole layout instead of deriving one, for a pipeline
    /// that is handed the descriptor sets another pipeline's pass bound.
    pub layout_from: Option<PipelineId>,
    /// Take the first `n` set layouts from this pipeline verbatim and derive the
    /// rest, for a pipeline that extends another's sets with its own.
    pub layout_prefix_from: Option<(PipelineId, u32)>,
}

impl<'a> GraphicsPipelineDesc<'a> {
    /// A full-screen triangle pass: no vertex input, no culling, no depth.
    pub fn fullscreen(
        vertex: impl Into<ShaderRef>,
        fragment: impl Into<ShaderRef>,
        color_formats: &'a [Format],
    ) -> Self {
        Self {
            vertex: vertex.into(),
            fragment: fragment.into(),
            color_formats,
            depth_format: None,
            vertex_streams: &[],
            cull: CullMode::None,
            depth_test: None,
            stencil: None,
            partial_texture_set: None,
            dynamic_depth_bias: false,
            samples: SampleCount::Sample1,
            alpha_to_coverage: false,
            immutable_samplers: &[],
            blend: Blend::None,
            topology: Topology::Triangles,
            color_writes: ColorWrites::All,
            attachment_blends: &[],
            layout_from: None,
            layout_prefix_from: None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ComputePipelineDesc {
    pub shader: ShaderRef,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BindingResource {
    SampledTexture {
        view: TextureViewId,
        sampler: SamplerId,
    },
    StorageBuffer(BufferId),
    StorageTexture(TextureViewId),
    /// A texture bound apart from its sampler, as the shader declares them.
    Texture(TextureViewId),
    Sampler(SamplerId),
    UniformBuffer(BufferId),
    /// One of the shared geometry's buffers as a read-only storage buffer, for
    /// a shader that fetches its own vertices. Named rather than handed over as
    /// a `BufferId` because the driver owns the arena and replaces its buffers
    /// when they grow: each group resolves whichever one is current.
    Geometry(GeometryStream),
    /// The scene's acceleration structure as this frame builds it, for a
    /// shader that traces ray queries. Named for the reason the geometry is:
    /// the driver owns it, and which one is current changes every frame.
    SceneAccel,
}

/// One thing a ray can hit: a mesh, where it stands, and what a hit on it
/// reports.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct RayInstance {
    pub span: MeshSpan,
    /// Object to world, as the top three rows of the matrix.
    pub transform: [[f32; 4]; 3],
    /// What a shader reads back from a hit. Twenty-four bits.
    pub id: u32,
    /// Whether every triangle stops a ray outright. False for a cutout, whose
    /// hits the tracing shader tests against the material's alpha itself.
    pub opaque: bool,
}

/// Which of the shared geometry's buffers a [`BindingResource::Geometry`] is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GeometryStream {
    /// `PositionVertex`es.
    Positions,
    /// `u32`s, relative to a mesh's `vertex_offset`.
    Indices,
    /// `SurfaceVertex`es, beside the positions vertex for vertex.
    Surfaces,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Binding {
    pub binding: u32,
    pub resource: BindingResource,
}

/// What a render pass does with an attachment's contents on the way in.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum LoadOp {
    /// Keep what an earlier pass left there.
    Load,
    Clear,
    /// Every texel is about to be written, or nothing will read the rest.
    DontCare,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StoreOp {
    Store,
    /// Nothing reads it after the pass, so a tiled GPU need never write it out.
    DontCare,
}

/// One colour attachment of a render pass.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ColorAttachment {
    pub target: TextureViewId,
    pub load: LoadOp,
    pub store: StoreOp,
    pub clear: [f32; 4],
    /// A single-sample texture the samples are resolved into at the end.
    pub resolve: Option<TextureViewId>,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct DepthAttachment {
    pub target: TextureViewId,
    pub load: LoadOp,
    pub store: StoreOp,
    pub clear: f32,
    /// Tested against and never written: a depth another pass wrote, borrowed.
    pub read_only: bool,
    /// `Some` exactly when the target's format has a stencil, which a pipeline
    /// built for that format expects attached whether or not it tests it.
    pub stencil: Option<StencilAttachment>,
}

/// The stencil half of a depth target that has one.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct StencilAttachment {
    pub load: LoadOp,
    pub store: StoreOp,
    pub clear: u8,
    /// Tested against and never written, as the depth's `read_only` is. A
    /// stencil written under a read-only depth is the one combination with a
    /// layout of its own, which [`Access::StencilAttachment`] declares.
    ///
    /// [`Access::StencilAttachment`]: crate::gfx::graph::Access::StencilAttachment
    pub read_only: bool,
}

/// What a graphics pass renders into, stated once for every driver.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct RenderTargets {
    pub colors: Vec<ColorAttachment>,
    pub depth: Option<DepthAttachment>,
}

/// Something a device may or may not be able to do, asked before a pass
/// commits to a path that needs it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Feature {
    /// Sampling block-compressed (BC5, BC7) textures.
    BlockCompression,
    /// Tracing rays against the scene from a shader: acceleration structures
    /// built on the device and ray queries against them. False on Metal until
    /// that driver builds acceleration structures of its own.
    RayTracing,
    /// A [`Format::D32FloatS8`] target: rendered into with a stencil test and
    /// its depth sampled. Vulkan mandates one of two depth-stencil formats, not
    /// this one, though every desktop driver has it.
    Stencil,
    /// The deferred G-buffer at two samples: every target and the depth
    /// attached and sampled at two, the standard sample locations, and
    /// sample-rate shading (`vulkan::gbuffer`). False on Metal until its
    /// driver draws one.
    DeferredMsaa,
    /// A two-sample deferred frame's samples tone-mapped apart: RGB10A2, R8 and
    /// RG16F images written as storage and sampled (`vulkan::smaa`), which
    /// Vulkan does not mandate. False on Metal until its driver draws one.
    DeferredSmaa,
}

/// Which kind of buffer a per-frame block is bound as.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BlockKind {
    Uniform,
    Storage,
    Index,
    /// Host-visible source for a copy into a buffer that is not itself
    /// host-visible; bound as nothing.
    Staging,
}

/// One run of bytes in a buffer-to-buffer copy.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BufferCopy {
    pub src_offset: u64,
    pub dst_offset: u64,
    pub size: u64,
}
