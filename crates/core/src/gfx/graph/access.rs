use super::sync::{AccessFlags, BufferUsage, ImageLayout, ImageUsage, PipelineStages};

/// What one pass does with one resource.
///
/// This enum is the entire vocabulary a pass author has, and everything the
/// compiler derives comes out of it: execution order, image layouts, barriers,
/// and the `ImageUsage`/`BufferUsage` the resource is created with. That is the
/// point of the graph — a pass cannot write an incorrect barrier, only an
/// incorrect *declaration*, and a wrong declaration fails at compile time
/// (missing usage flag, read before write) rather than as a driver-specific
/// artifact on someone else's GPU.
///
/// Shader accesses are deliberately imprecise about *which* shader stage: they
/// widen to vertex | fragment | compute. Over-synchronising costs a few
/// pipeline bubbles; under-synchronising is a race that reproduces on one
/// vendor. Narrowing this is a later optimisation, and one that shows up as a
/// diff in the golden barrier plan.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Access {
    ColorAttachment,
    /// The 1-sample destination of an MSAA resolve.
    ///
    /// In the attachment layout, with attachment usage: under dynamic rendering
    /// the resolve writes the image as a colour attachment at
    /// colour-attachment-output, in the layout its `RenderingAttachmentResolveInfo`
    /// names, which is `ColorAttachmentOptimal`. It used to claim
    /// `TransferDstOptimal` and `TRANSFER_DST` because vulkano's
    /// `single_pass_renderpass!` referenced a resolve target that way; with that
    /// macro gone the claim described nothing the frame did, and the validation
    /// layer reported every resolve. Kept a variant of its own because a resolve
    /// is still a different act from drawing — it reads the multisampled
    /// attachment, not the pipeline's output.
    ResolveAttachment,
    /// Depth tested *and* written.
    DepthAttachment,
    /// Depth tested only. A read-only depth attachment can stay in
    /// `DepthStencilReadOnlyOptimal`, so a later sampling pass needs no
    /// transition.
    DepthAttachmentRead,
    /// Depth tested only, stencil tested and written: a pass that marks
    /// pixels by what is already in front of them. A layout of its own, so
    /// the depth stays read-only for a sampler while the stencil changes.
    StencilAttachment,
    Sampled,
    UniformRead,
    StorageRead,
    StorageWrite,
    /// Vertex or index buffer read by the input assembler.
    VertexRead,
    IndirectRead,
    TransferRead,
    TransferWrite,
    /// An acceleration structure built on the device this frame.
    AccelerationStructureBuild,
    /// An acceleration structure read by the build of the one that instances
    /// it: the meshes' structures, as the scene's is built over them.
    AccelerationStructureInput,
    /// An acceleration structure a shader traces a ray query against.
    AccelerationStructureRead,
    /// A buffer an acceleration structure is built from: the arena's
    /// positions, which the skin pass may have just written.
    BuildInput,
}

impl Access {
    /// The layout the resource must be in for this access. Meaningless for
    /// buffers, which have no layout; the compiler skips layout tracking for
    /// them entirely.
    pub fn layout(self) -> ImageLayout {
        match self {
            Access::ColorAttachment => ImageLayout::ColorAttachmentOptimal,
            Access::ResolveAttachment => ImageLayout::ColorAttachmentOptimal,
            Access::DepthAttachment => ImageLayout::DepthStencilAttachmentOptimal,
            Access::DepthAttachmentRead => ImageLayout::DepthStencilReadOnlyOptimal,
            Access::StencilAttachment => ImageLayout::DepthReadOnlyStencilAttachmentOptimal,
            Access::Sampled => ImageLayout::ShaderReadOnlyOptimal,
            // A storage image is readable and writable in the same layout, and
            // `General` is the only layout that allows both.
            Access::StorageRead | Access::StorageWrite => ImageLayout::General,
            Access::TransferRead => ImageLayout::TransferSrcOptimal,
            Access::TransferWrite => ImageLayout::TransferDstOptimal,
            // Never reached for an image: a buffer's accesses, and an
            // acceleration structure's.
            Access::UniformRead
            | Access::VertexRead
            | Access::IndirectRead
            | Access::AccelerationStructureBuild
            | Access::AccelerationStructureInput
            | Access::AccelerationStructureRead
            | Access::BuildInput => ImageLayout::Undefined,
        }
    }

    pub fn stages(self) -> PipelineStages {
        let shader = PipelineStages::VERTEX_SHADER
            | PipelineStages::FRAGMENT_SHADER
            | PipelineStages::COMPUTE_SHADER;
        match self {
            Access::ColorAttachment | Access::ResolveAttachment => {
                PipelineStages::COLOR_ATTACHMENT_OUTPUT
            }
            // Depth is touched by both test stages: the early test before the
            // fragment shader, the late test after it (and by the render pass's
            // own load/store operations, which Vulkan attributes to the same
            // two stages).
            Access::DepthAttachment | Access::DepthAttachmentRead | Access::StencilAttachment => {
                PipelineStages::EARLY_FRAGMENT_TESTS | PipelineStages::LATE_FRAGMENT_TESTS
            }
            Access::Sampled
            | Access::UniformRead
            | Access::StorageRead
            | Access::StorageWrite
            | Access::AccelerationStructureRead => shader,
            Access::AccelerationStructureBuild
            | Access::AccelerationStructureInput
            | Access::BuildInput => PipelineStages::ACCELERATION_STRUCTURE_BUILD,
            Access::VertexRead => PipelineStages::VERTEX_INPUT,
            Access::IndirectRead => PipelineStages::DRAW_INDIRECT,
            Access::TransferRead | Access::TransferWrite => PipelineStages::ALL_TRANSFER,
        }
    }

    pub fn flags(self) -> AccessFlags {
        match self {
            // Blending reads the attachment, and the graph can't see whether a
            // pipeline blends, so a color write always claims the read too.
            Access::ColorAttachment => {
                AccessFlags::COLOR_ATTACHMENT_READ | AccessFlags::COLOR_ATTACHMENT_WRITE
            }
            Access::ResolveAttachment => AccessFlags::COLOR_ATTACHMENT_WRITE,
            Access::DepthAttachment | Access::StencilAttachment => {
                AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                    | AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
            }
            Access::DepthAttachmentRead => AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ,
            Access::Sampled => AccessFlags::SHADER_SAMPLED_READ,
            Access::UniformRead => AccessFlags::UNIFORM_READ,
            Access::StorageRead => AccessFlags::SHADER_STORAGE_READ,
            Access::StorageWrite => {
                AccessFlags::SHADER_STORAGE_READ | AccessFlags::SHADER_STORAGE_WRITE
            }
            Access::VertexRead => AccessFlags::VERTEX_ATTRIBUTE_READ | AccessFlags::INDEX_READ,
            Access::IndirectRead => AccessFlags::INDIRECT_COMMAND_READ,
            Access::TransferRead => AccessFlags::TRANSFER_READ,
            Access::TransferWrite => AccessFlags::TRANSFER_WRITE,
            Access::AccelerationStructureBuild => AccessFlags::ACCELERATION_STRUCTURE_WRITE,
            Access::AccelerationStructureInput | Access::AccelerationStructureRead => {
                AccessFlags::ACCELERATION_STRUCTURE_READ
            }
            // A build reads its inputs as storage, the pairing the arena's own
            // upload barrier already makes.
            Access::BuildInput => AccessFlags::SHADER_STORAGE_READ,
        }
    }

    pub fn is_write(self) -> bool {
        matches!(
            self,
            Access::ColorAttachment
                | Access::ResolveAttachment
                | Access::DepthAttachment
                | Access::StencilAttachment
                | Access::StorageWrite
                | Access::TransferWrite
                | Access::AccelerationStructureBuild
        )
    }

    /// True for the accesses only an acceleration structure takes, which are
    /// also the only ones it takes.
    pub fn is_acceleration_structure(self) -> bool {
        matches!(
            self,
            Access::AccelerationStructureBuild
                | Access::AccelerationStructureInput
                | Access::AccelerationStructureRead
        )
    }

    /// True for accesses that happen inside a render pass as an attachment.
    /// An image touched *only* this way never leaves the render pass that wrote
    /// it, so the compiler can mark it transient and let the driver keep it in
    /// tile memory.
    pub fn is_attachment(self) -> bool {
        matches!(
            self,
            Access::ColorAttachment
                | Access::ResolveAttachment
                | Access::DepthAttachment
                | Access::DepthAttachmentRead
                | Access::StencilAttachment
        )
    }

    pub fn image_usage(self) -> ImageUsage {
        match self {
            Access::ColorAttachment => ImageUsage::COLOR_ATTACHMENT,
            Access::ResolveAttachment => ImageUsage::COLOR_ATTACHMENT,
            Access::DepthAttachment | Access::DepthAttachmentRead | Access::StencilAttachment => {
                ImageUsage::DEPTH_STENCIL_ATTACHMENT
            }
            Access::Sampled => ImageUsage::SAMPLED,
            Access::StorageRead | Access::StorageWrite => ImageUsage::STORAGE,
            Access::TransferRead => ImageUsage::TRANSFER_SRC,
            Access::TransferWrite => ImageUsage::TRANSFER_DST,
            Access::UniformRead
            | Access::VertexRead
            | Access::IndirectRead
            | Access::AccelerationStructureBuild
            | Access::AccelerationStructureInput
            | Access::AccelerationStructureRead
            | Access::BuildInput => ImageUsage::empty(),
        }
    }

    pub fn buffer_usage(self) -> BufferUsage {
        match self {
            Access::UniformRead => BufferUsage::UNIFORM_BUFFER,
            Access::StorageRead | Access::StorageWrite => BufferUsage::STORAGE_BUFFER,
            Access::VertexRead => BufferUsage::VERTEX_BUFFER | BufferUsage::INDEX_BUFFER,
            Access::IndirectRead => BufferUsage::INDIRECT_BUFFER,
            Access::TransferRead => BufferUsage::TRANSFER_SRC,
            Access::TransferWrite => BufferUsage::TRANSFER_DST,
            _ => BufferUsage::empty(),
        }
    }
}
