mod accel;
mod bloom;
mod contact_shadows;
mod context;
mod convert;
mod cull;
mod deferred;
mod descriptors;
#[cfg(all(feature = "dlss", windows))]
mod dlss;
mod dof;
pub mod driver;
mod environment;
mod exposure;
mod fog;
mod forward;
pub mod frame;
#[cfg(all(feature = "fsr", windows))]
mod fsr;
mod gbuffer;
mod gi;
mod gi_gather;
pub(crate) mod gizmo;
pub(crate) mod hdr;
mod instances;
mod line;
pub mod material_preview;
mod mesh;
mod motion_blur;
mod occlusion;
mod oit;
mod outline;
mod parallel;
mod pipeline_cache;
mod prepass;
mod raytrace;
mod record;
mod refraction;
mod rendering;
mod resources;
mod shadow;
mod skin;
mod smaa;
mod ssao;
mod ssr;
mod subsurface;
mod surface;
mod swapchain;
mod taa;
mod texture;
mod timestamps;
mod ui;
mod ui_window;
mod upload;
mod upscaler;
mod vendor;
pub mod wireframe;

use std::ops::Range;
use std::sync::Arc;

use vulkano::buffer::{Buffer, BufferCreateInfo, BufferUsage};
use vulkano::command_buffer::CopyImageToBufferInfo;
use vulkano::device::Queue;
use vulkano::format::Format;
use vulkano::image::Image;
use vulkano::image::view::ImageView;
use vulkano::instance::Instance;
use vulkano::memory::allocator::{AllocationCreateInfo, MemoryTypeFilter};
use vulkano::swapchain::{
    AcquireNextImageInfo, PresentInfo, SemaphorePresentInfo, Surface, SwapchainPresentInfo,
};
use vulkano::sync::semaphore::Semaphore;
use vulkano::{Validated, VulkanError};

use crate::geom::{Aabb, Frustum};
use crate::gfx::DecalInstance;
use crate::gfx::shadow_casters::CasterTracker;
use crate::gfx::shadow_views::{
    ATLAS_PAGES, CasterVolume, Layer, ShadowInputs, ShadowPlan, ShadowPlanner, ShadowViews,
    ViewDefaults,
};
use crate::gfx::ui::UiFrame;
use crate::scene::{
    BloomSettings, Camera, ContactShadowSettings, CpuMesh, DofSettings, EnvironmentSettings,
    FogSettings, HdrSettings, MaterialHandle, MeshHandle, MotionBlurSettings, PresentSettings,
    RefractionSettings, ShadowSettings, SsaoSettings, SsrSettings, SubsurfaceSettings, TaaSettings,
    ToneCurve, TransparencySettings,
};

use self::contact_shadows::ContactShadowPass;
use self::context::VkContext;
use self::cull::{CullPass, CullView, CullVolume, Draws};
use self::environment::EnvironmentPass;
use self::forward::{ForwardPass, GpuMaterial, GpuMesh};
use self::instances::InstanceStore;
use self::occlusion::OcclusionPass;
use self::oit::OitPass;
use self::refraction::RefractionPass;
use crate::gfx::graph::{Extents, PassKind, Queue as GraphQueue, ResourceId};

use self::bloom::BloomPass;
use self::dof::DofPass;
use self::exposure::ExposurePass;
use self::fog::FogPass;
use self::frame::{Frame, FrameConfig, PassBody};
use self::gizmo::GizmoPass;
use self::hdr::HdrPass;
use self::line::LinePass;
use self::motion_blur::MotionBlurPass;
use self::outline::OutlinePass;
use self::prepass::GeometryPrepass;
use self::record::{InFlight, Recorder, RunAhead};
use self::ui::UiPass;
use vulkano::command_buffer::CommandBuffer;

/// How far the CPU may record ahead of the GPU.
///
/// Two, which is one frame of overlap. Nothing structural holds it there any
/// more: the depth is a [`RunAhead`] bound and no *resource* is duplicated to
/// raise it. Per-frame lifetimes come from `KeepAlive`, which raw recording made
/// this crate's job; the host-visible data a frame writes comes from
/// `SubbufferAllocator`s, which recycle an arena only once every subbuffer cut
/// from it has been dropped; and the graph's images stay a single set because
/// `frame_chain` keeps the GPU executing one frame at a time whatever the CPU
/// is doing.
///
/// Three was measured, against two, interleaved, and is indistinguishable from
/// it — so two is what stays. `frame_chain` is the reason there is nothing to
/// win: with the GPU executing one frame at a time, a single frame of overlap
/// already keeps the queue fed, and a third recording ahead cannot fill a gap
/// the schedule does not have. A deeper queue is worth revisiting only alongside
/// something that lets frames overlap on the device — an async compute queue, or
/// graph images that are no longer one set.
///
/// The ceiling, should the schedule ever stop serialising, is the timestamp pool
/// rather than memory: `timestamps.rs` rotates one query slot per frame in
/// flight and resets a slot before recording into it, so a frame beyond `SLOTS`
/// would reset a pool the GPU is still writing. `SLOTS` is defined from this
/// constant so the two cannot drift apart.
const FRAMES_IN_FLIGHT: usize = 2;
use self::resources::GraphImages;
use self::shadow::ShadowPass;
use self::ssao::SsaoPass;
use self::ssr::SsrPass;
use self::subsurface::SubsurfacePass;
use self::swapchain::SwapchainState;
use self::taa::TaaPass;
use self::timestamps::GpuTimestamps;

use self::convert::{engine_format, vk_format};
use self::driver::{VkDriver, VkEncoder};
use super::surface::{
    Ignored, ParamTable, ParamValue, SurfaceArtifact, SurfaceShaderError, SurfaceShaderHandle,
};
use super::{
    DrawList, MAX_TEXTURES, Material, RenderBackend, SceneLighting, TextureHandle, TextureLevels,
};
use crate::gfx::format::Format as EngineFormat;
use crate::gfx::images::ImageTable;
use crate::gfx::rhi::{
    BindGroupId, BlockKind, BufferDesc, BufferId, Device, Encoder, Feature, MemoryLocation,
    MeshSpan, TextureViewId,
};
use crate::profile::Profiler;
use crate::profile_scope;
use crate::scene::DebugLine;
use crate::threads;

/// MSAA sample count for the forward pass. One definition, because the forward
/// pipeline, its render pass attachments, and the graph's declaration of the
/// MSAA targets all have to agree or framebuffer creation fails at startup.
pub(crate) const MSAA_SAMPLES: crate::gfx::format::SampleCount =
    crate::gfx::format::SampleCount::Sample4;

/// What an offscreen render targets.
///
/// `R8G8B8A8_SRGB` rather than the `B8G8R8A8_SRGB` a macOS surface usually hands
/// back: both are universally supported as colour attachments, and this one
/// comes out of the readback in the byte order a PNG wants, so the capture path
/// has no channel swap in it to get backwards. The `_SRGB` half matters more —
/// the tonemap pass writes linear values and relies on the format to encode
/// them, exactly as it does on a window.
pub(crate) const OFFSCREEN_FORMAT: crate::gfx::format::Format =
    crate::gfx::format::Format::Rgba8Srgb;

pub use context::upscaler_instance_extensions;
pub use cull::MAX_SURFACE_SHADERS;
pub use gizmo::GizmoVertex;
pub use outline::OutlineItem;
pub use smaa::SmaaView;
pub use ui_window::UiSurface;

/// Tightly packed sRGB RGBA8 rows, and the width and height they are rows of.
pub type Pixels = (Vec<u8>, [u32; 2]);

/// A screenshot between being asked for and being read. See
/// [`VulkanRenderer::take_screenshot`].
#[derive(Clone, Copy)]
enum Screenshot {
    Asked(frame::ShotView),
    Drawn {
        view: TextureViewId,
        extent: [u32; 2],
        format: EngineFormat,
    },
}

/// What an editor hands a frame besides the scene: the marks it draws over the
/// tonemapped image and the material previews it wants redrawn. The editor's
/// panels are its own and drawn by its toolkit, never by the renderer.
#[derive(Default)]
pub struct OverlayFrame {
    /// The window's pixels per point, as the view laid its marks out at.
    pub pixels_per_point: f32,
    /// The transform gizmo's triangles, drawn by their own pass — see
    /// `vulkan::gizmo`.
    pub gizmo: Vec<GizmoVertex>,
    /// The meshes the selection outline is drawn round — see `vulkan::outline`.
    pub outline: Vec<OutlineItem>,
    /// The viewport's draw mode, when it is not plain shaded.
    pub wireframe: Option<wireframe::Wireframe>,
    /// What each view showing a material preview asks for this frame; it reads
    /// the picture back with [`VulkanRenderer::read_material_preview`].
    pub material_previews: material_preview::Subjects,
}

/// Everything the shadow pass and its readers need for one frame.
///
/// Bundled because the three travel together and are meaningless apart: the
/// views decide what the pass draws with and what the cull dispatch tests
/// against, and the settings supply the bias the maps are rendered with and
/// the width they are filtered to. `None` means nothing casts, which is what
/// makes the graph drop the pass entirely rather than run it over no views.
#[derive(Clone, Copy)]
pub(super) struct ShadowFrame<'a> {
    pub views: &'a ShadowViews,
    /// The work that brings the atlas up to date with them.
    pub plan: &'a ShadowPlan,
    pub settings: &'a ShadowSettings,
}

/// What a pass body needs of the renderer besides its own state: somewhere to
/// allocate this frame's descriptor sets, and the meshes a draw list indexes.
///
/// Narrower than the `&VulkanRenderer` the passes used to take, because a pass
/// may record on a worker and the renderer as a whole cannot cross a thread —
/// it owns the frames in flight, which are not `Send`.
pub(super) struct PassCtx<'a> {
    pub(crate) meshes: &'a [GpuMesh],
}

pub struct VulkanRenderer {
    device: Device,
    forward: ForwardPass,
    /// The per-object matrices, which live on the GPU between frames rather than
    /// being repacked into a fresh buffer every one. Owned here rather than by
    /// the forward pass because every geometry pass in the frame reads the same
    /// rows, and no one of them is the owner. See `instances`.
    instances: InstanceStore,
    /// The two dispatches that decide what each opaque view draws, and the
    /// buffers they write.
    cull: CullPass,
    /// Owns the ping-ponged depth pyramid the graph imports, and records the
    /// dispatch that fills it. Built whether or not the frame tests: the
    /// pipelines cost a compile at startup and nothing per frame.
    occlusion: OcclusionPass,
    /// Read once. The graph is compiled against it, and the pass that samples
    /// last frame's pyramid has to be the pass the plan says samples it.
    occlusion_culling: bool,
    hdr: HdrPass,
    /// Owns the histogram and exposure buffers the graph imports, and records
    /// the two dispatches that fill them.
    exposure: ExposurePass,
    /// Records the bloom chain's dispatches. The levels themselves are
    /// graph-owned transients, so this holds only pipelines and settings.
    bloom: BloomPass,
    /// The one geometry pass in front of shading, shared by SSAO and TAA.
    prepass: GeometryPrepass,
    /// The deferred path's basepass and resolve. Built on the first frame that
    /// asks for the path, so a session that never does compiles none of it.
    gbuffer: Option<gbuffer::GbufferPass>,
    /// The same at two samples, built on the first frame drawn so.
    gbuffer_msaa: Option<gbuffer::GbufferPass>,
    /// Whether a two-sample deferred frame paints the pixels it found edges
    /// at, as [`set_deferred_edges_view`](Self::set_deferred_edges_view) left it.
    deferred_edges_view: bool,
    /// The deferred path's lighting, built beside the basepass.
    deferred: Option<deferred::DeferredPass>,
    /// A two-sample deferred frame's samples tone-mapped apart, built on the
    /// first frame that separates them.
    smaa: Option<smaa::SmaaPass>,
    /// Why the last frame that asked to separate its samples could not, so
    /// that each reason is warned of once.
    smaa_refused: Option<&'static str>,
    /// Whether the last frame asked for a two-sample G-buffer the device
    /// cannot draw, so that it is warned of once.
    msaa_refused: bool,
    /// The render path the last frame was drawn on, as the log last said it.
    path_said: Option<&'static str>,
    /// What a frame that resolves by SMAA shows, as
    /// [`set_smaa_view`](Self::set_smaa_view) left it.
    smaa_view: SmaaView,
    ssao: SsaoPass,
    /// The short march toward the sun, and the visibility mask the forward pass
    /// multiplies its sun term by. Holds only a pipeline and the dither's frame
    /// counter; the mask is graph-owned.
    contact_shadows: ContactShadowPass,
    /// The air in front of the camera as a froxel grid. Owns the ping-ponged
    /// scattering history the graph imports, and the block describing the medium
    /// — which every shading pass binds whether or not the two dispatches ran,
    /// because the analytic fog past the volume is the same medium.
    fog: FogPass,
    /// The depth pyramid, the reflection rays, and the composite that swaps the
    /// environment's reflection for them. Holds only pipelines and the resolved
    /// settings; every image it works over is graph-owned.
    ssr: SsrPass,
    subsurface: SubsurfacePass,
    /// Weighted-blended transparency: the accumulation pass and the composite
    /// that puts what it gathered over the lit frame. Draws through the forward
    /// pass's own pipeline layout, so it is constructed after it.
    oit: OitPass,
    /// The inspector's material sphere. Built on the first frame that asks for
    /// one, so a game with no editor never compiles its pipelines.
    material_preview: Option<material_preview::MaterialPreviewPass>,
    /// Bumped whenever a material, a texture or the environment changes in
    /// place, which is what the preview's handle and lighting cannot see.
    preview_inputs: u64,
    /// A screenshot asked of the next frame, or one a frame drew and
    /// [`take_screenshot`](Self::take_screenshot) has not read yet. `None`
    /// is every frame nobody asked of, which is then the frame it always was.
    screenshot: Option<Screenshot>,
    /// Screen-space refraction: the scene pyramid, the sorted draw, and the
    /// composite. Built with a layout of its own — the same five descriptor sets
    /// the forward pass binds, plus a sixth for that pyramid.
    refraction: RefractionPass,
    /// Owns the ping-ponged history the graph imports, and decides the frame's
    /// subpixel jitter — which is why it is consulted before any pass records.
    taa: TaaPass,
    /// Defocus. Like bloom, it holds only pipelines and the resolved lens: the
    /// three images it works over are graph-owned transients.
    dof: DofPass,
    /// The shutter's reconstruction, and the velocity pyramid it reads.
    motion_blur: MotionBlurPass,
    shadow: ShadowPass,
    /// Lays each frame's shadow views out in the atlas, and knows what the
    /// atlas still holds from the frames before.
    shadow_planner: ShadowPlanner,
    /// Which casters are standing still, which is what a cached shadow layer
    /// holds.
    shadow_casters: CasterTracker,
    /// Every skinned mesh's sources and this frame's skinning. See `skin`.
    skin: skin::SkinPass,
    /// Mesh slots an instance gave back, for the next instance to take.
    free_instance_slots: Vec<u32>,
    /// This frame's plan, replanned in place each frame so its lists are
    /// allocated once. Shared so that a frame can read it while the renderer
    /// is borrowed mutably around it; only the frame holds the other handle,
    /// and it has let go by the time the next one plans.
    shadow_plan: Arc<ShadowPlan>,
    /// Set when the atlases were (re)allocated and hold nothing, until the
    /// frame is planned again knowing so.
    shadow_atlas_fresh: bool,
    /// Which punctual lights can reach each cluster of this frame's view, binned
    /// before the forward pass uploads them. See `gfx::clusters`.
    light_clusters: crate::gfx::clusters::LightClusters,
    /// The point and spot lights a deferred frame lights through stencil
    /// volumes, planned beside the clusters. See `gfx::light_volumes`.
    light_volumes: crate::gfx::light_volumes::LightVolumes,
    /// Debug lines, recorded into the forward pass. Fed only through
    /// `render_with_overlay`.
    line: LinePass,
    /// The transform gizmo, over the tonemapped frame. Fed only through an
    /// overlay, so a frame without the editor declares no such pass.
    gizmo: GizmoPass,
    /// The selection outline, over the tonemapped frame; fed like the gizmo.
    outline: OutlinePass,
    wireframe: wireframe::WireframePass,
    /// The game's own UI, over the tonemapped frame, editor or not.
    ui: UiPass,
    /// The environment cubemap and the skybox that draws it. Also recorded into
    /// the forward pass, for the reason its module documents.
    environment: EnvironmentPass,
    pub(crate) meshes: Vec<GpuMesh>,
    /// The geometry every [`GpuMesh`] is a span into. One allocation per stream
    /// rather than three per mesh, which is what lets a pass bind geometry once
    /// and draw every batch from one command buffer. See `mesh`.
    pub(crate) materials: Vec<GpuMaterial>,
    /// Texture views indexed by `TextureHandle`. Index 0 is a 1x1 white texture
    /// and index 1 a flat normal map; materials without a given map point here.
    pub(crate) textures: Vec<TextureViewId>,
    /// The material table, shared by both geometry passes. `None` = dirty;
    /// rebuilt lazily in `render` after a `load_material`.
    material_buffer: Option<BufferId>,
    /// Cached descriptor sets over that table and the texture array, one pair
    /// per pipeline layout. Two pairs and not one because set compatibility is
    /// a property of the layout each pipeline declares, not of the buffer
    /// written into it — the same reason the object sets are kept apart.
    material_set: Option<BindGroupId>,
    texture_set: Option<BindGroupId>,
    /// Whether some loaded material is flagged on the deferred path, kept
    /// between frames: `None` once a material or a surface shader changes,
    /// and answered again by the next frame that asks.
    any_flagged: Option<bool>,
    prepass_material_set: Option<BindGroupId>,
    prepass_texture_set: Option<BindGroupId>,
    /// The same two again for the shadow pass's cutout pipeline. A third copy
    /// rather than a shared one for the reason the prepass keeps its own: set
    /// compatibility is a property of the layout a pipeline declares, and these
    /// three declare three. The buffer and the views inside them are the same
    /// objects, which is what keeps the three passes agreeing about a material.
    shadow_material_set: Option<BindGroupId>,
    shadow_texture_set: Option<BindGroupId>,
    /// Which frame this is, counted from the first. Picks the frame's set of
    /// graph images, and nothing else.
    frame_index: u64,
    /// The structure this frame's graph was compiled for. A frame whose config
    /// still matches reuses the compiled graph — recompiling is for a change of
    /// *shape* (SSAO on or off, overlay or not), never for a change of contents.
    config: FrameConfig,
    frame: Frame,
    /// The same images by id, which is how every pass reads them.
    table: ImageTable,
    /// Everything that is Vulkan's: the context, the swapchain, the images and
    /// the submission state that run ahead of the GPU.
    backend: Backend,
    /// A second window drawing only a UI frame, while one is open. See
    /// `ui_window`.
    ui_window: Option<ui_window::UiWindow>,
    /// Every loaded surface shader, its twins, and the parameter buffer. See
    /// `surface`.
    surfaces: surface::SurfaceShaders,
    /// Each material's blend mode, by handle: which queue draws it, and so
    /// which twins a surface shader reading it needs.
    blends: Vec<crate::gfx::BlendMode>,
    /// What the frame traces rays for. `None` on a device that cannot trace,
    /// where nothing of it is built. See `raytrace`.
    raytrace: Option<raytrace::RayTracePass>,
    /// What the next frame traces, as [`set_ray_tracing`](Self::set_ray_tracing)
    /// last left it.
    ray_settings: crate::scene::RayTracingSettings,
    /// The irradiance volumes, or on a device that cannot trace their inert
    /// stand-ins alone. See `gi`.
    gi: gi::GiPass,
    /// What the next frame's volumes are, as [`set_gi`](Self::set_gi) last left
    /// them. Off until then, so a harness that never asks draws the frame it
    /// always did.
    gi_settings: crate::scene::GiSettings,
    /// How the next frame lights its opaque surfaces, as
    /// [`set_render_path`](Self::set_render_path) last left it.
    render_path: crate::scene::RenderPath,
    /// What a deferred frame draws into depth before its basepass, as
    /// [`set_deferred`](Self::set_deferred) last left it.
    deferred_settings: crate::scene::DeferredSettings,
    /// The cull's views of the camera this frame, which
    /// [`render_frame`](Self::render_frame) decides with the graph.
    camera_split: CameraSplit,
    /// The mode the material texture sets were last built for, and a sampler
    /// per mode that has been used, each with that mode's level-of-detail
    /// bias. A handful at most, and kept: a device sampler is not something
    /// the RHI frees.
    texture_bias: crate::scene::Upscaling,
    biased_samplers: Vec<(crate::scene::Upscaling, crate::gfx::rhi::SamplerId)>,
    /// What resolves the frame where a vendor's upscaler is asked for, and
    /// whether it can. See `upscaler`.
    upscaler: upscaler::VendorUpscaler,
}

/// The frame's commands as they are being recorded: a Vulkan command buffer, or
/// a Metal command buffer with its open encoder.
enum Commands {
    Vulkan(Recorder),
    #[cfg(target_os = "macos")]
    Metal(crate::gfx::metal::State),
}

impl Commands {
    /// An encoder over whatever is being recorded, for the neutral passes.
    fn encoder<'a>(&'a mut self, device: &'a Device) -> Encoder<'a> {
        match (self, device) {
            (Commands::Vulkan(recorder), Device::Vulkan(driver)) => {
                Encoder::Vulkan(VkEncoder::new(recorder, driver))
            }
            #[cfg(target_os = "macos")]
            (Commands::Metal(state), Device::Metal(driver)) => {
                Encoder::Metal(crate::gfx::metal::MtlEncoder::new(driver, state))
            }
            #[cfg(target_os = "macos")]
            _ => unreachable!("commands recorded for one driver were handed another"),
        }
    }
}

/// What the renderer is drawing with.
///
/// The passes, the tables and the frame's compiled plan are the renderer's and
/// do not change; what executes the plan and owns the images it renders into
/// does.
enum Backend {
    Vulkan(Box<VkBackend>),
    #[cfg(target_os = "macos")]
    Metal(Box<crate::gfx::metal::backend::MtlBackend>),
}

impl Backend {
    /// The Vulkan half, for the code that is only ever Vulkan's: the swapchain
    /// and submission. Reaching it on Metal is a bug in the caller.
    fn vk(&self) -> &VkBackend {
        match self {
            Backend::Vulkan(vk) => vk,
            #[cfg(target_os = "macos")]
            Backend::Metal(_) => unreachable!("a Vulkan-only path ran on the Metal backend"),
        }
    }

    fn vk_mut(&mut self) -> &mut VkBackend {
        match self {
            Backend::Vulkan(vk) => vk,
            #[cfg(target_os = "macos")]
            Backend::Metal(_) => unreachable!("a Vulkan-only path ran on the Metal backend"),
        }
    }

    /// Whether the frame's target is handed to a presentation engine rather than
    /// read back: a window rather than an offscreen capture.
    fn presents(&self) -> bool {
        match self {
            Backend::Vulkan(vk) => vk.swapchain.readback.is_empty(),
            #[cfg(target_os = "macos")]
            Backend::Metal(mtl) => mtl.windowed.is_some(),
        }
    }

    /// The window a Metal frame ends in, if it has one.
    #[cfg(target_os = "macos")]
    fn metal_window(&self) -> Option<&crate::gfx::metal::backend::Windowed> {
        match self {
            Backend::Metal(mtl) => mtl.windowed.as_ref(),
            Backend::Vulkan(_) => None,
        }
    }

    /// Whether the images were allocated at other extents than `extents`.
    fn is_stale(&self, extents: Extents) -> bool {
        match self {
            Backend::Vulkan(vk) => vk.images.is_stale(extents),
            #[cfg(target_os = "macos")]
            Backend::Metal(mtl) => mtl.is_stale(extents),
        }
    }

    /// The extent the frame is presented at: the window's, or the capture's.
    fn extent(&self) -> [u32; 2] {
        match self {
            Backend::Vulkan(vk) => vk.swapchain.extent,
            #[cfg(target_os = "macos")]
            Backend::Metal(mtl) => mtl.extent,
        }
    }

    fn format(&self) -> EngineFormat {
        match self {
            Backend::Vulkan(vk) => engine_format(vk.swapchain.format),
            #[cfg(target_os = "macos")]
            Backend::Metal(mtl) => mtl.format,
        }
    }

    /// Whether a second queue can take the compute tail. Metal's bring-up uses
    /// one.
    fn async_compute(&self) -> bool {
        match self {
            Backend::Vulkan(vk) => vk.ctx.compute_queue.is_some(),
            #[cfg(target_os = "macos")]
            Backend::Metal(_) => false,
        }
    }
}

pub(crate) struct VkBackend {
    pub(crate) ctx: Arc<VkContext>,
    swapchain: SwapchainState,
    /// Frames the GPU has not finished with, oldest first, bounded by
    /// [`FRAMES_IN_FLIGHT`]. Everything a frame named is held here until its
    /// fence signals.
    ///
    /// Their GPU work is still serialised through `frame_chain`: there is one
    /// set of graph images, so frame `n + 1` writes what frame `n` is reading.
    /// What runs ahead is the recording, not the execution.
    in_flight: RunAhead<InFlight>,
    /// Signalled when the last submitted frame finishes, and waited by the next.
    ///
    /// Only on the unsplit path. A split frame's ordering comes from the
    /// per-segment semaphores in [`PendingTail`] instead, because "the whole of
    /// the last frame" is exactly the dependency the split exists to remove.
    frame_chain: Option<Arc<Semaphore>>,
    /// The previous frame's trailing graphics segment, recorded and waiting to
    /// be submitted behind *this* frame's head. See [`PendingTail`].
    pending: Option<PendingTail>,
    /// Signalled by the trailing segment submitted last call, waited by the head
    /// submitted next call.
    ///
    /// That segment belongs to the frame two back, which is the frame that last
    /// wrote the set of graph images the next one will — so this is the only
    /// thing a head has to wait for, and the alternative is trusting a queue to
    /// execute submissions in the order they were made, which Vulkan does not
    /// promise.
    head_gate: Option<Arc<Semaphore>>,
    /// The semaphore each swapchain image was last presented behind, by image
    /// index. A present's wait is fenced by nothing, so the semaphore is only
    /// provably free once that image has been acquired again and presented
    /// once more; until then it is held here rather than returned to the pool
    /// for an acquire to be handed while the presentation engine still waits
    /// on it.
    present_waits: Vec<Option<Arc<Semaphore>>>,
    recreate_swapchain: bool,
    pending_extent: [u32; 2],
    /// What the swapchain should be built with. Changing it takes the same route
    /// a resize does — flag the recreation and let the next frame perform it —
    /// because it *is* a recreation, and doing it anywhere else would tear down
    /// images the frame in flight is still presenting from.
    present: PresentSettings,
    /// Per-pass GPU timing; `None` if the device lacks timestamp support.
    timestamps: Option<GpuTimestamps>,
    images: GraphImages,
}

impl VulkanRenderer {
    /// The class `material`'s batches draw in: its built-in one, with the
    /// surface swapped for a working surface shader that reads it, flagged
    /// only on the deferred path.
    fn variant_of(&self, material: u32) -> cull::Variant {
        self.variant_on(material, self.deferred())
    }

    /// `variant_of` as it would be on the deferred path or not.
    fn variant_on(&self, material: u32, deferred: bool) -> cull::Variant {
        let built_in = self
            .materials
            .get(material as usize)
            .map_or(cull::Variant::STANDARD, |gpu| {
                gpu.built_in_variant(deferred)
            });
        self.surfaces.variant(material, built_in, deferred)
    }

    /// Whether any loaded material is flagged on the deferred path, whichever
    /// path is drawn. Asked every deferred frame, and answered by a walk over
    /// the materials only after a change, since every change clears it.
    fn any_flagged(&mut self) -> bool {
        if let Some(any) = self.any_flagged {
            return any;
        }
        let any = (0..self.materials.len() as u32)
            .any(|material| self.variant_on(material, true).flagged);
        self.any_flagged = Some(any);
        any
    }

    /// Every material's class, for comparing across a change to `shader`.
    fn variants_of(&self, shader: SurfaceShaderHandle) -> Vec<cull::Variant> {
        self.surfaces
            .book
            .materials_using(shader)
            .map(|material| self.variant_of(material.0))
            .collect()
    }

    /// The twins a load or a replace builds before it answers: the two every
    /// opaque material reading the shader needs in the frame's current shape,
    /// which is also what proves the artifact builds at all.
    fn first_twins(&self) -> [surface::Twin; 2] {
        [
            surface::Twin::Forward {
                msaa: self.config.msaa,
                subsurface: self.config.subsurface,
                masked: false,
            },
            if self.config.deferred {
                surface::Twin::Basepass {
                    masked: false,
                    msaa: self.config.deferred_msaa,
                    flagged: false,
                    second_normal: self.config.decals,
                }
            } else {
                surface::Twin::Prepass { masked: false }
            },
        ]
    }

    /// Write each material's block start into its record, and rebuild the
    /// table only if one moved.
    fn sync_surface_bases(&mut self) {
        let mut moved = false;
        for (index, material) in self.materials.iter_mut().enumerate() {
            let base = self
                .surfaces
                .book
                .base_of(MaterialHandle(index as u32))
                .unwrap_or(0);
            moved |= material.set_surface_base(base);
        }
        if moved {
            self.invalidate_material_sets();
        }
    }

    /// The texture a surface shader's `black` parameters default to. Made when
    /// the first shader loads, so a session with none has no such slot.
    fn create_black_texture(&mut self) {
        if self.textures.len() >= MAX_TEXTURES {
            tracing::warn!(
                "texture cap reached ({MAX_TEXTURES}); a surface shader's black textures \
                 default to white"
            );
            return;
        }
        let black =
            self.device
                .create_texture_2d(&[0, 0, 0, 255], [1, 1], EngineFormat::Rgba8Unorm);
        self.surfaces.set_black(self.textures.len() as u32);
        self.textures.push(black);
        self.invalidate_texture_sets();
    }

    /// Hold `i.time` at `seconds`, or let it run again with `None`. For a
    /// capture, whose pixels must not depend on how long it warmed up.
    pub fn pin_surface_time(&mut self, seconds: Option<f32>) {
        self.surfaces.pin_time(seconds);
    }

    /// Retire the material table and every group that binds it. The device frees
    /// them once the frames still reading them are done, so an edit costs a
    /// rebuild on the next frame and nothing once it is let go.
    fn invalidate_material_sets(&mut self) {
        self.preview_inputs += 1;
        if let Some(buffer) = self.material_buffer.take() {
            self.device.destroy_buffer(buffer);
        }
        for group in [
            self.material_set.take(),
            self.prepass_material_set.take(),
            self.shadow_material_set.take(),
        ]
        .into_iter()
        .flatten()
        {
            self.device.destroy_bind_group(group);
        }
    }

    /// The same for the texture array, which a frame in flight keeps reading
    /// until it finishes, so it sees the pixels it started with.
    fn invalidate_texture_sets(&mut self) {
        self.preview_inputs += 1;
        for group in [
            self.texture_set.take(),
            self.prepass_texture_set.take(),
            self.shadow_texture_set.take(),
        ]
        .into_iter()
        .flatten()
        {
            self.device.destroy_bind_group(group);
        }
        self.ui.invalidate_textures(&self.device);
        self.ui_window_invalidate_textures();
        self.ssr.forget_textures(&self.device);
        if let Some(raytrace) = &mut self.raytrace {
            raytrace.forget_textures(&self.device);
        }
        self.gi.forget_textures(&self.device);
        self.fog.forget_textures(&self.device);
    }

    pub fn new(
        instance: &Arc<Instance>,
        surface: Arc<Surface>,
        extent: [u32; 2],
        present: PresentSettings,
    ) -> Self {
        let ctx = VkContext::new(instance, Some(&surface));
        let format = swapchain_color_format(&ctx, &surface);
        Self::build(ctx, format, extent, present, |ctx, format, extent| {
            SwapchainState::new(ctx, &surface, format, extent, present)
        })
    }

    /// A renderer that draws into an image instead of a window.
    ///
    /// Every pass, every pipeline and every descriptor set is the one the
    /// windowed renderer builds — the target is the only difference, and it has
    /// to be, because the point of rendering offscreen is to have evidence about
    /// what the window shows. A capture taken through a second, simpler path
    /// would only be evidence about that path.
    pub fn offscreen(instance: &Arc<Instance>, extent: [u32; 2]) -> Self {
        let ctx = VkContext::new(instance, None);
        // Presentation settings are inert here: there is no presentation engine
        // to hand an image to, so the default stands and nothing reads it.
        Self::build(
            ctx,
            vk_format(OFFSCREEN_FORMAT),
            extent,
            PresentSettings::default(),
            SwapchainState::offscreen,
        )
    }

    /// A renderer drawing into an image of `extent` through native Metal, or why
    /// this machine cannot be the Metal backend.
    ///
    /// The same passes, the same compiled frame and the same per-frame state as
    /// [`offscreen`](Self::offscreen); only what executes the frame and owns the
    /// images it renders into differs, which is what makes a capture from here
    /// comparable to one from there.
    #[cfg(target_os = "macos")]
    pub fn offscreen_metal(extent: [u32; 2]) -> Result<Self, String> {
        let device = Device::Metal(crate::gfx::metal::MtlDriver::new()?);
        Ok(Self::assemble(
            device,
            OFFSCREEN_FORMAT,
            extent,
            false,
            |device, frame, _slots| {
                let (backend, table) = crate::gfx::metal::backend::MtlBackend::new(
                    device.metal(),
                    OFFSCREEN_FORMAT,
                    extent,
                    &frame.graph,
                );
                (Backend::Metal(Box::new(backend)), table)
            },
        ))
    }

    /// A renderer whose frames end in a window's `CAMetalLayer`.
    ///
    /// `view` is the window's `NSView`, which must outlive the renderer.
    #[cfg(target_os = "macos")]
    pub fn windowed_metal(
        view: std::ptr::NonNull<std::ffi::c_void>,
        extent: [u32; 2],
        present: PresentSettings,
    ) -> Result<Self, String> {
        let device = Device::Metal(crate::gfx::metal::MtlDriver::new()?);
        Ok(Self::assemble(
            device,
            EngineFormat::Bgra8Srgb,
            extent,
            false,
            |device, frame, _slots| {
                let (backend, table) = crate::gfx::metal::backend::MtlBackend::windowed(
                    device.metal(),
                    view,
                    extent,
                    present,
                    &frame.graph,
                );
                (Backend::Metal(Box::new(backend)), table)
            },
        ))
    }

    /// The half of construction that does not know where the frame ends up.
    fn build(
        ctx: VkContext,
        format: Format,
        extent: [u32; 2],
        present: PresentSettings,
        make_target: impl FnOnce(&VkContext, Format, [u32; 2]) -> SwapchainState,
    ) -> Self {
        let ctx = Arc::new(ctx);
        let device = Device::Vulkan(VkDriver::new(ctx.clone(), FRAMES_IN_FLIGHT as u64));
        require_gpu_culling(&ctx);
        let async_compute = ctx.compute_queue.is_some();
        Self::assemble(
            device,
            engine_format(format),
            extent,
            async_compute,
            |device, frame, slots| {
                let swapchain = make_target(&ctx, format, extent);
                let timestamps = GpuTimestamps::new(&ctx);
                let images = GraphImages::allocate(
                    &ctx.memory_allocator,
                    &ctx,
                    device.vulkan(),
                    &frame.graph,
                    Extents::native(extent),
                    slots,
                );
                let table = images.table();
                (
                    Backend::Vulkan(Box::new(VkBackend {
                        ctx,
                        swapchain,
                        in_flight: RunAhead::new(FRAMES_IN_FLIGHT),
                        frame_chain: None,
                        pending: None,
                        head_gate: None,
                        present_waits: Vec::new(),
                        recreate_swapchain: false,
                        pending_extent: extent,
                        present,
                        timestamps,
                        images,
                    })),
                    table,
                )
            },
        )
    }

    /// The passes, tables and compiled frame, which are the same whatever draws
    /// them; `backend` builds the half that is not.
    fn assemble(
        device: Device,
        format: EngineFormat,
        extent: [u32; 2],
        async_compute: bool,
        backend: impl FnOnce(&Device, &Frame, usize) -> (Backend, ImageTable),
    ) -> Self {
        let forward = ForwardPass::new(&device, hdr::HDR_FORMAT, hdr::HDR_WIDE_FORMAT);
        let hdr = HdrPass::new(&device, format);
        let gizmo = GizmoPass::new(&device, format);
        let ui = UiPass::new(&device, format);
        let outline = OutlinePass::new(&device, format);
        let wireframe = wireframe::WireframePass::new(&device, format);
        let exposure = ExposurePass::new(&device);
        let bloom = BloomPass::new(&device);
        let prepass = GeometryPrepass::new(&device);
        let ssao = SsaoPass::new(&device);
        let contact_shadows = ContactShadowPass::new(&device);
        let fog = FogPass::new(&device, device.supports(Feature::RayTracing));
        let ssr = SsrPass::new(&device);
        let subsurface = SubsurfacePass::new(&device);
        let oit = OitPass::new(&device, forward.layout_source());
        let refraction = RefractionPass::new(&device, forward.layout_source());
        let taa = TaaPass::new(&device);
        let dof = DofPass::new(&device);
        let motion_blur = MotionBlurPass::new(&device);
        let shadow = ShadowPass::new(&device);
        let line = LinePass::new(&device, &forward.targets);
        let environment = EnvironmentPass::new(&device, &forward.targets);
        let raytrace = device
            .supports(Feature::RayTracing)
            .then(|| raytrace::RayTracePass::new(&device, format));
        let gi = gi::GiPass::new(&device, raytrace.is_some());
        // Default textures so every material slot resolves to a valid view:
        // index 0 = white (a no-op multiply), index 1 = flat normal (0,0,1).
        let textures = vec![
            device.create_texture_2d(&[255, 255, 255, 255], [1, 1], EngineFormat::Rgba8Unorm),
            device.create_texture_2d(&[128, 128, 255, 255], [1, 1], EngineFormat::Rgba8Unorm),
        ];

        // Compiled for the editor's frame, which is what all but the headless
        // path uses; anything else recompiles on its first render.
        let occlusion_culling = read_occlusion_culling();
        let config = FrameConfig {
            color_format: format,
            msaa: false,
            ssao: true,
            ssao_half_res: true,
            contact_shadows: true,
            ssr: false,
            subsurface: false,
            transparency: true,
            refraction: true,
            taa: true,
            auto_exposure: true,
            volumetric_fog: false,
            motion_blur: false,
            dof: false,
            bloom_mips: bloom::mip_count(extent),
            overlay: true,
            outline: true,
            gizmo: true,
            ui: false,
            presents: true,
            shadow_atlas: 0,
            async_compute,
            occlusion_culling,
            wireframe: None,
            material_preview: false,
            screenshot: None,
            ray_tracing: false,
            ray_debug: false,
            ray_reflections: false,
            ray_path_trace: false,
            gi_probes: 0,
            gi_gather: 0,
            skinning: false,
            upscaling: crate::scene::Upscaling::Native,
            vendor_resolve: false,
            deferred: false,
            sun_shadow_mask: false,
            decals: false,
            decal_materials: false,
            deferred_prepass: false,
            deferred_flagged: false,
            detail_depth: false,
            deferred_msaa: false,
            smaa: false,
            smaa_temporal: false,
        };
        let frame = frame::declare(config).expect("the engine's frame must compile");
        let slots = image_slots(&frame.graph);
        let (backend, table) = backend(&device, &frame, slots);

        Self {
            instances: InstanceStore::new(&device),
            cull: CullPass::new(&device),
            occlusion: OcclusionPass::new(&device),
            occlusion_culling,
            forward,
            hdr,
            exposure,
            bloom,
            prepass,
            gbuffer: None,
            gbuffer_msaa: None,
            deferred_edges_view: false,
            deferred: None,
            smaa: None,
            smaa_refused: None,
            msaa_refused: false,
            path_said: None,
            smaa_view: SmaaView::Picture,
            ssao,
            contact_shadows,
            fog,
            ssr,
            subsurface,
            oit,
            material_preview: None,
            preview_inputs: 0,
            screenshot: None,
            refraction,
            taa,
            dof,
            motion_blur,
            shadow,
            shadow_planner: ShadowPlanner::default(),
            shadow_casters: CasterTracker::default(),
            skin: skin::SkinPass::new(&device),
            free_instance_slots: Vec::new(),
            shadow_plan: Arc::new(ShadowPlan::default()),
            shadow_atlas_fresh: false,
            light_clusters: Default::default(),
            light_volumes: Default::default(),
            line,
            gizmo,
            outline,
            wireframe,
            ui,
            environment,
            meshes: Vec::new(),
            materials: vec![forward::to_gpu_material(&Material::default())],
            textures,
            material_buffer: None,
            material_set: None,
            texture_set: None,
            any_flagged: None,
            prepass_material_set: None,
            prepass_texture_set: None,
            shadow_material_set: None,
            shadow_texture_set: None,
            device,
            frame_index: 0,
            config,
            frame,
            table,
            ui_window: None,
            surfaces: surface::SurfaceShaders::new(0, 1),
            blends: vec![crate::gfx::BlendMode::default()],
            raytrace,
            ray_settings: Default::default(),
            gi,
            gi_settings: crate::scene::GiSettings {
                enabled: false,
                ..Default::default()
            },
            render_path: crate::scene::RenderPath::ForwardPlus,
            deferred_settings: crate::scene::DeferredSettings::default(),
            camera_split: CameraSplit::Whole,
            texture_bias: crate::scene::Upscaling::Native,
            biased_samplers: Vec::new(),
            upscaler: upscaler::VendorUpscaler::new(),
            backend,
        }
    }

    /// Point the geometry passes' material textures at the sampler the
    /// compiled frame's upscaling mode wants: below the output's extent a
    /// texture is sampled at a finer level, by [`Upscaling::texture_lod_bias`],
    /// so it is as sharp in the resolved frame as at native. Native samples
    /// through each pass's own sampler, exactly as it did.
    ///
    /// [`Upscaling::texture_lod_bias`]: crate::scene::Upscaling::texture_lod_bias
    fn follow_texture_bias(&mut self) {
        let mode = self.config.upscaling;
        if mode == self.texture_bias {
            return;
        }
        let biased = (mode != crate::scene::Upscaling::Native).then(|| {
            match self
                .biased_samplers
                .iter()
                .find(|(other, _)| *other == mode)
            {
                Some(&(_, sampler)) => sampler,
                None => {
                    let sampler = self.device.create_sampler(crate::gfx::rhi::SamplerDesc {
                        linear: true,
                        mipmap_linear: true,
                        repeat: true,
                        compare: false,
                        anisotropy: self.device.max_anisotropy(),
                        max_lod: None,
                        lod_bias: mode.texture_lod_bias(),
                    });
                    self.biased_samplers.push((mode, sampler));
                    sampler
                }
            }
        });
        self.forward.set_texture_sampler(biased);
        self.prepass.set_texture_sampler(biased);
        self.texture_bias = mode;
        self.invalidate_texture_sets();
    }

    /// Plan this frame's shadows into `shadow_plan`, from what the tracker has
    /// just been told of the frame's casters.
    fn plan_shadows(
        &mut self,
        shadows: Option<&ShadowSettings>,
        camera: &Camera,
        lighting: &SceneLighting,
    ) {
        let extent = self.backend.extent();
        // The atlas is its pages side by side, and Vulkan promises an image no
        // wider than 4096: a page is held to what this device takes of them.
        let page = self.max_texture_side() as u32 / ATLAS_PAGES;
        let held = shadows.map(|settings| ShadowSettings {
            atlas_resolution: settings.atlas_resolution.min(page),
            ..*settings
        });
        let shadows = held.as_ref();
        let plan = Arc::get_mut(&mut self.shadow_plan)
            .expect("the last frame still holds its shadow plan");
        let sun = shadows
            .filter(|settings| settings.enabled)
            .map(|settings| settings.cascade_config());
        let atlas = shadows.map(|settings| settings.atlas_config());
        let defaults = |settings: &ShadowSettings| {
            let [softness, sharpness, lamp_softness, lamp_sharpness] = settings.filtering();
            (
                ViewDefaults {
                    filtering: [softness, sharpness],
                    bias: [settings.constant_bias, settings.slope_bias],
                },
                ViewDefaults {
                    filtering: [lamp_softness, lamp_sharpness],
                    bias: [
                        settings.punctual_constant_bias,
                        settings.punctual_slope_bias,
                    ],
                },
            )
        };
        let (sun_defaults, lamp_defaults) = shadows.map(defaults).unwrap_or_default();
        let inputs = atlas.as_ref().map(|atlas| ShadowInputs {
            camera,
            aspect: extent[0] as f32 / extent[1].max(1) as f32,
            lighting,
            cascades: sun.as_ref(),
            atlas,
            casters: &self.shadow_casters,
            viewport_height: extent[1] as f32,
            sun: sun_defaults,
            lamps: lamp_defaults,
        });
        self.shadow_planner.plan(inputs.as_ref(), plan);
    }

    /// Recompile the graph if the frame's structure changed, then (re)allocate
    /// what it owns. Also the resize path: a new extent keeps the graph and
    /// replaces only the images it sized against the old one.
    fn ensure_graph(&mut self, config: FrameConfig) {
        if self.config != config {
            self.frame = frame::declare(config).expect("the engine's frame must compile");
            self.config = config;
            if config.deferred && self.deferred.is_none() {
                self.deferred = Some(deferred::DeferredPass::new(&self.device, &self.forward));
            }
            let basepass = if config.deferred_msaa {
                &mut self.gbuffer_msaa
            } else {
                &mut self.gbuffer
            };
            if config.deferred && basepass.is_none() {
                *basepass = Some(gbuffer::GbufferPass::new(
                    &self.device,
                    &self.prepass,
                    config.deferred_msaa,
                ));
            }
            if config.deferred_msaa {
                self.deferred
                    .as_mut()
                    .expect("built above")
                    .build_msaa(&self.device, &self.forward);
                if config.subsurface {
                    self.subsurface.build_msaa(&self.device);
                }
            }
            if config.smaa && self.smaa.is_none() {
                self.smaa = Some(smaa::SmaaPass::new(&self.device, config.color_format));
            }
            if config.smaa && config.motion_blur {
                self.motion_blur.build_display(&self.device);
            }
        } else if !self.backend.is_stale(self.extents()) {
            return;
        }
        self.reallocate();
    }

    /// The frame's two extents: the output's, which is the window's, and the
    /// render's the scene is drawn at below it, which follows the compiled
    /// frame's upscaling mode.
    fn extents(&self) -> Extents {
        let output = self.backend.extent();
        Extents {
            render: self.config.upscaling.render_extent(output),
            output,
        }
    }

    /// Drop the temporal resolve's history at the next frame, for a camera cut:
    /// the frame after it shares nothing with the frames before, and the
    /// resolve would otherwise reproject the last shot over the first frames
    /// of the next. Nothing here detects a cut; the caller knows it made one.
    pub fn reset_temporal_history(&self) {
        self.taa.reset();
        if let Some(smaa) = &self.smaa {
            smaa.reset();
        }
    }

    /// What resolved the last frame, against what was asked for, and why the
    /// two differ where they do.
    pub fn upscaler_status(&self) -> &crate::scene::UpscalerStatus {
        self.upscaler.status()
    }

    /// Whether a vendor's upscaler draws its debug view over what it
    /// resolves: FSR's shows the motion it was handed and where it judged the
    /// history stale. Remakes the vendor's context, which has to be made
    /// able to draw it.
    pub fn set_upscaler_debug_view(&mut self, on: bool) {
        self.upscaler.set_debug_view(on);
    }

    /// Copy the last rendered frame back to host memory as tightly packed
    /// `R8G8B8A8_SRGB`, with the extent it was rendered at.
    ///
    /// `None` for a windowed renderer, which has no readable target: a swapchain
    /// image belongs to the presentation engine, and this exists to look at what
    /// the passes produced rather than at what a compositor did with it.
    ///
    /// Waits for the frame first. That is the whole synchronisation story —
    /// `render_frame` already signalled a fence, and the copy is submitted after
    /// it has been reached, so nothing here can read a half-written image.
    /// The material preview the last frame that redrew `viewer`'s left, as
    /// tightly packed sRGB RGBA8 rows of [`material_preview::SIZE`]. `None`
    /// before any frame has drawn one.
    pub fn read_material_preview(&mut self, viewer: material_preview::Viewer) -> Option<Vec<u8>> {
        let view = self.material_preview.as_ref()?.shown(viewer)?;
        let side = material_preview::SIZE;
        Some(self.read_sampled(view, [side, side]))
    }

    /// Ask the next frame to draw `view` into an image of its own as well,
    /// for [`take_screenshot`](Self::take_screenshot) once it has drawn: the
    /// scene, or the scene and the game's UI. Never the editor's marks.
    pub fn request_screenshot(&mut self, view: frame::ShotView) {
        self.screenshot.get_or_insert(Screenshot::Asked(view));
    }

    /// The screenshot the last frame drew, as tightly packed sRGB RGBA8 rows
    /// at the frame's extent, or why it could not be read; `None` when no
    /// frame has drawn one since the last call. Waits for that frame, as a
    /// capture does: the one frame that asked pays a GPU sync, no other does.
    pub fn take_screenshot(&mut self) -> Option<Result<Pixels, String>> {
        let Some(Screenshot::Drawn {
            view,
            extent,
            format,
        }) = self.screenshot
        else {
            return None;
        };
        self.screenshot = None;
        let mut pixels = self.read_sampled(view, extent);
        self.device.destroy_texture(view);
        Some(match format {
            EngineFormat::Rgba8Srgb => Ok((pixels, extent)),
            EngineFormat::Bgra8Srgb => {
                for texel in pixels.as_chunks_mut::<4>().0 {
                    texel.swap(0, 2);
                }
                Ok((pixels, extent))
            }
            other => Err(format!(
                "the window's format is {other:?}, which a screenshot cannot be read from"
            )),
        })
    }

    /// Tightly packed rows of a 4-byte-a-texel texture the frame left sampled,
    /// once that frame is done: `ShaderReadOnlyOptimal` to `TransferSrcOptimal`
    /// for the copy and back, in a command buffer of its own after the frame's.
    fn read_sampled(&mut self, view: TextureViewId, extent: [u32; 2]) -> Vec<u8> {
        #[cfg(target_os = "macos")]
        if let crate::gfx::rhi::Device::Metal(driver) = &self.device {
            return driver.read_texture(view);
        }
        self.flush_pending_tail();
        self.backend.vk_mut().in_flight.drain();

        let image = self.vk_view(view).image().clone();
        let buffer = Buffer::new_slice::<u8>(
            self.backend.vk().ctx.memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::TRANSFER_DST,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_HOST
                    | MemoryTypeFilter::HOST_RANDOM_ACCESS,
                ..Default::default()
            },
            u64::from(extent[0]) * u64::from(extent[1]) * 4,
        )
        .expect("failed to allocate a readback buffer");
        let transition = |old_layout, new_layout| vulkano::sync::ImageMemoryBarrier {
            src_stages: vulkano::sync::PipelineStages::ALL_COMMANDS,
            src_access: vulkano::sync::AccessFlags::MEMORY_WRITE,
            dst_stages: vulkano::sync::PipelineStages::ALL_COMMANDS,
            dst_access: vulkano::sync::AccessFlags::MEMORY_READ,
            old_layout,
            new_layout,
            subresource_range: record::whole_image(&image),
            ..vulkano::sync::ImageMemoryBarrier::image(image.clone())
        };
        use vulkano::image::ImageLayout as Layout;
        let mut builder = self.new_command_buffer();
        builder
            .image_barrier(transition(
                Layout::ShaderReadOnlyOptimal,
                Layout::TransferSrcOptimal,
            ))
            .copy_image_to_buffer(CopyImageToBufferInfo::image_buffer(
                image.clone(),
                buffer.clone(),
            ))
            .image_barrier(transition(
                Layout::TransferSrcOptimal,
                Layout::ShaderReadOnlyOptimal,
            ));
        builder.submit_and_wait(&self.backend.vk().ctx);
        buffer.read().unwrap().to_vec()
    }

    pub fn capture(&mut self) -> Option<(Vec<u8>, [u32; 2])> {
        #[cfg(target_os = "macos")]
        if let Backend::Metal(mtl) = &self.backend {
            if mtl.windowed.is_some() {
                return None;
            }
            let crate::gfx::rhi::Device::Metal(driver) = &self.device else {
                unreachable!("the Metal backend runs on the Metal device");
            };
            // The frame was committed and waited for before `render` returned.
            return Some((driver.read_texture(mtl.target), mtl.extent));
        }
        let image = self.backend.vk().swapchain.readback.first()?.clone();

        // A split frame holds its last segment back a frame on purpose, so
        // without this the readback copies the frame *before* the one the caller
        // just rendered. See [`PendingTail`].
        self.flush_pending_tail();
        self.backend.vk_mut().in_flight.drain();

        let extent = self.backend.vk().swapchain.extent;
        let buffer = Buffer::new_slice::<u8>(
            self.backend.vk().ctx.memory_allocator.clone(),
            BufferCreateInfo {
                usage: BufferUsage::TRANSFER_DST,
                ..Default::default()
            },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_HOST
                    | MemoryTypeFilter::HOST_RANDOM_ACCESS,
                ..Default::default()
            },
            u64::from(extent[0]) * u64::from(extent[1]) * 4,
        )
        .expect("failed to allocate the capture buffer");

        let mut builder = self.new_command_buffer();
        builder.copy_image_to_buffer(CopyImageToBufferInfo::image_buffer(image, buffer.clone()));
        builder.submit_and_wait(&self.backend.vk().ctx);

        let pixels = buffer.read().unwrap().to_vec();
        Some((pixels, extent))
    }

    /// Present a finished frame.
    ///
    /// Shared by both submission paths, which differ only in *when* they reach
    /// it: unsplit, the frame just submitted; split, the frame before it, whose
    /// trailing segment this call has finally sent.
    fn finish_frame(&mut self, render_finished: Option<Arc<Semaphore>>, image_index: u32) {
        let Some(swapchain) = self.backend.vk().swapchain.swapchain.clone() else {
            return;
        };
        // Raw, like the submit — but for the opposite reason: this one is
        // simply what vulkano exposes for a present that waits on a semaphore
        // the caller owns.
        let wait_semaphores = render_finished
            .iter()
            .map(|semaphore| SemaphorePresentInfo::new(semaphore.clone()))
            .collect();
        let slot = image_index as usize;
        if self.backend.vk().present_waits.len() <= slot {
            self.backend.vk_mut().present_waits.resize(slot + 1, None);
        }
        self.backend.vk_mut().present_waits[slot] = render_finished;
        let present_info = PresentInfo {
            wait_semaphores,
            swapchain_infos: vec![SwapchainPresentInfo::swapchain_image_index(
                swapchain,
                image_index,
            )],
            ..Default::default()
        };
        let result = self.backend.vk().ctx.queue.clone().with(|mut queue| {
            // SAFETY: the image was acquired from this swapchain and has not
            // been presented since; the wait semaphore is the one the frame's
            // last submission signals.
            unsafe { queue.present(&present_info) }
                .map(|results| results.into_iter().collect::<Vec<_>>())
        });
        match result.map_err(Validated::unwrap) {
            Ok(results) => {
                for result in results {
                    match result {
                        Ok(suboptimal) => self.backend.vk_mut().recreate_swapchain |= suboptimal,
                        Err(VulkanError::OutOfDate) => {
                            self.backend.vk_mut().recreate_swapchain = true
                        }
                        Err(e) => tracing::error!("failed to present: {e}"),
                    }
                }
            }
            Err(VulkanError::OutOfDate) => self.backend.vk_mut().recreate_swapchain = true,
            Err(e) => tracing::error!("failed to present: {e}"),
        }
    }

    /// Submit the trailing segment held back from the last frame, so that the
    /// GPU has the whole of it.
    ///
    /// The readback path's, and the shutdown path's: everywhere else the
    /// segment is submitted behind the next frame's head, which is the entire
    /// reason it waits. Presents nothing — a caller that wanted the image on
    /// screen would have rendered another frame.
    fn flush_pending_tail(&mut self) {
        let Some(pending) = self.backend.vk_mut().pending.take() else {
            return;
        };
        let mut waits = vec![(
            pending.compute_done,
            ash::vk::PipelineStageFlags::ALL_COMMANDS,
        )];
        if let Some(acquired) = pending.acquire {
            waits.push((
                acquired,
                ash::vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            ));
        }
        let in_flight = record::submit_frame(
            &self.backend.vk().ctx,
            &self.backend.vk().ctx.queue.clone(),
            pending.command_buffer,
            pending.keep,
            &waits,
            &[],
        );
        self.backend.vk_mut().in_flight.push(in_flight);
    }

    fn new_command_buffer(&self) -> Recorder {
        Recorder::new(&self.backend.vk().ctx)
    }

    /// The queue a segment is submitted to.
    ///
    /// The compiler plans against roles, not families; this is where a role
    /// meets the device. `AsyncCompute` can only be scheduled when there is a
    /// queue for it — `FrameConfig::async_compute` says so — so the fallback
    /// here is unreachable rather than a silent downgrade.
    fn queue_of(&self, queue: GraphQueue) -> &Arc<vulkano::device::Queue> {
        match queue {
            GraphQueue::Graphics => &self.backend.vk().ctx.queue,
            GraphQueue::AsyncCompute => self
                .backend
                .vk()
                .ctx
                .compute_queue
                .as_ref()
                .expect("the graph scheduled an async segment with no queue to put it on"),
        }
    }

    fn queue_family(&self, queue: GraphQueue) -> u32 {
        self.queue_of(queue).queue_family_index()
    }

    /// The view backing a graph resource, whoever owns the allocation.
    ///
    /// Every image in a frame is graph-owned but one: the TAA resolve's output
    /// is *imported*, because a history has to survive a frame boundary and a
    /// transient by contract does not. Anything downstream that reads the
    /// frame's colour can be handed either, depending on which optical stages
    /// the frame has — so it asks by `ResourceId` and this decides, rather than
    /// each consumer re-deriving which pass ran last.
    fn vk_view(&self, id: TextureViewId) -> Arc<ImageView> {
        let driver = self.device.vulkan();
        driver.vk_view(id)
    }

    /// [`view_of`](Self::view_of) as the device names it, which is what a pass
    /// binds.
    fn texture_of(&self, id: ResourceId) -> TextureViewId {
        if let Some(fog) = self.frame.ids.fog
            && id == fog.scatter
        {
            return self.fog.scatter_view();
        }
        if let Some(fog) = self.frame.ids.fog
            && fog.light == Some(id)
        {
            return self.fog.light_view();
        }
        if let Some(fog) = self.frame.ids.fog
            && fog.light_state == Some(id)
        {
            return self.fog.light_state_view();
        }
        if let Some(ids) = self.frame.ids.occlusion {
            if id == ids.hiz {
                return self.occlusion.hiz_view();
            }
            if id == ids.history {
                return self.occlusion.history_view();
            }
        }
        if let Some(vendor) = self.frame.ids.vendor_resolve
            && (id == vendor.exposure || id == vendor.exposure_history)
        {
            let (written, read) = self.upscaler.exposure_views();
            return if id == vendor.exposure { written } else { read };
        }
        match self.frame.ids.taa {
            Some(taa) if id == taa.output => self.taa.output_view(),
            _ => self.table.texture(id),
        }
    }

    /// Which Vulkan object one resource in the compiled plan names.
    ///
    /// The graph is device-free, so it tracks `ResourceId`s and leaves this to
    /// the renderer: graph-owned images, images imported from the pass that owns
    /// them across a frame boundary, and the swapchain image. Buffers never get
    /// here: `record::emit_plan` tells them apart by the graph's declaration.
    fn barrier_image(&self, id: ResourceId, swapchain: &Arc<ImageView>) -> Option<Arc<Image>> {
        let ids = &self.frame.ids;

        if id == ids.swapchain_color {
            return Some(swapchain.image().clone());
        }
        // Imported images: a history has to survive a frame boundary, and a
        // transient by contract does not, so the pass that ping-pongs it owns
        // the allocation.
        if let Some(fog) = ids.fog
            && id == fog.scatter
        {
            return Some(self.vk_view(self.fog.scatter_view()).image().clone());
        }
        if let Some(fog) = ids.fog
            && fog.light == Some(id)
        {
            return Some(self.vk_view(self.fog.light_view()).image().clone());
        }
        if let Some(fog) = ids.fog
            && fog.light_state == Some(id)
        {
            return Some(self.vk_view(self.fog.light_state_view()).image().clone());
        }
        if let Some(occlusion) = ids.occlusion {
            if id == occlusion.hiz {
                return Some(self.vk_view(self.occlusion.hiz_view()).image().clone());
            }
            if id == occlusion.history {
                return Some(self.vk_view(self.occlusion.history_view()).image().clone());
            }
        }
        if let Some(vendor) = ids.vendor_resolve
            && (id == vendor.exposure || id == vendor.exposure_history)
        {
            return Some(self.vk_view(self.texture_of(id)).image().clone());
        }
        if let Some(taa) = ids.taa {
            if id == taa.output {
                return Some(self.vk_view(self.taa.output_view()).image().clone());
            }
            if id == taa.history {
                return Some(self.vk_view(self.taa.history_view()).image().clone());
            }
        }
        // The graph's own images, then the imports the table answers for: the
        // shadow atlases, because they are also attachments and
        // `rendering_info` resolves attachments there, and the volumes, the
        // gather, the reference, the preview and the screenshot, which
        // `reallocate` and `render` registered beside them.
        self.backend
            .vk()
            .images
            .try_view(id)
            .map(|view| view.image().clone())
            .or_else(|| {
                self.table
                    .try_texture(id)
                    .map(|view| self.vk_view(view).image().clone())
            })
    }

    /// The view whose preview this frame redraws, if any is due, with the
    /// light it is shown in. Builds the preview's pipelines the first time one
    /// is asked for.
    fn preview_request(
        &mut self,
        overlay: Option<&OverlayFrame>,
        lighting: &SceneLighting,
        environment: &EnvironmentSettings,
        curve: ToneCurve,
    ) -> Option<(material_preview::Viewer, PreviewRequest)> {
        let subjects = overlay?.material_previews;
        let known = |subject: &material_preview::Subject| {
            (subject.material.0 as usize) < self.materials.len()
        };
        if !subjects.iter().flatten().any(known) {
            return None;
        }
        if self.material_preview.is_none() {
            self.material_preview = Some(material_preview::MaterialPreviewPass::new(
                &self.device,
                &self.forward,
            ));
        }
        let mut requests = subjects.map(|subject| {
            let subject = subject.filter(known)?;
            let ambient = lighting.ambient_color * lighting.ambient_nits;
            let irradiance = self.environment.irradiance(ambient, environment);
            let rig =
                material_preview::lighting(lighting, &irradiance, environment.yaw, subject.orbit);
            let side = material_preview::SIZE * material_preview::SUPERSAMPLE;
            Some(PreviewRequest {
                subject,
                curve,
                exposure: material_preview::exposure(
                    &rig,
                    &irradiance,
                    environment.yaw,
                    subject.orbit,
                ),
                lighting: forward::PreviewLighting::new(
                    &rig,
                    &material_preview::camera(subject.orbit),
                    [side; 2],
                    irradiance,
                    environment.yaw,
                    self.environment.specular_tint(ambient, environment),
                ),
            })
        });
        let pass = self.material_preview.as_mut().expect("built above");
        let due = material_preview::Viewer::ALL.map(|viewer| {
            requests[viewer as usize]
                .as_ref()
                .is_some_and(|request| pass.due(viewer, &request.key(self.preview_inputs)))
        });
        let viewer = pass.choose(due)?;
        pass.build_curve(&self.device, curve);
        Some((viewer, requests[viewer as usize].take()?))
    }

    fn reallocate(&mut self) {
        let extents = self.extents();
        // Rebuilt rather than replaced, so the image cache survives: a
        // structural toggle re-points `views` at allocations that already exist
        // instead of recreating every image in the frame. See `GraphImages`.
        match &mut self.backend {
            Backend::Vulkan(vk) => {
                let driver = self.device.vulkan();
                vk.images.rebuild(
                    &vk.ctx.memory_allocator,
                    &vk.ctx,
                    driver,
                    &self.frame.graph,
                    extents,
                    image_slots(&self.frame.graph),
                );
                self.table = vk.images.table();
            }
            #[cfg(target_os = "macos")]
            Backend::Metal(mtl) => {
                let crate::gfx::rhi::Device::Metal(driver) = &self.device else {
                    unreachable!("the Metal backend runs on the Metal device");
                };
                self.table = mtl.rebuild(driver, &self.frame.graph, extents.render);
            }
        }
        if let (Some(live), Some(cached)) =
            (self.frame.ids.shadow_atlas, self.frame.ids.shadow_static)
        {
            let (atlas, layers, fresh) =
                self.shadow.atlases(&self.device, self.config.shadow_atlas);
            self.shadow_atlas_fresh |= fresh;
            self.table.import(live, atlas);
            self.table.import(cached, layers);
        }
    }
}

impl RenderBackend for VulkanRenderer {
    fn load_mesh(&mut self, mesh: &CpuMesh) -> MeshHandle {
        let (span, bounds) = self.device.upload_mesh(&mesh.vertices, &mesh.indices);
        let handle = MeshHandle(self.meshes.len() as u32);
        self.meshes.push(GpuMesh {
            span,
            bounds,
            vertices: mesh.vertices.len() as u32,
        });
        self.skin.set_source(handle, mesh);
        handle
    }

    /// The span is the mesh uploaded again, from the copy the skin pass keeps
    /// of every skinned mesh: that is the one time its uvs, colours and
    /// indices are written. Its slot in the mesh table is one an earlier
    /// instance gave back where there is one.
    fn create_skin_instance(&mut self, mesh: MeshHandle) -> Option<MeshHandle> {
        let source = self.skin.source_mesh(mesh)?;
        let (span, bounds) = self
            .device
            .upload_deforming_mesh(&source.vertices, &source.indices);
        let entry = GpuMesh {
            span,
            bounds,
            vertices: source.vertices.len() as u32,
        };
        let handle = match self.free_instance_slots.pop() {
            Some(slot) => {
                self.meshes[slot as usize] = entry;
                MeshHandle(slot)
            }
            None => {
                self.meshes.push(entry);
                MeshHandle(self.meshes.len() as u32 - 1)
            }
        };
        self.skin.add_instance(handle, mesh);
        Some(handle)
    }

    fn release_skin_instance(&mut self, instance: MeshHandle) {
        let Some(slot) = self.meshes.get_mut(instance.0 as usize) else {
            return;
        };
        self.device.retire_mesh(slot.span, slot.vertices);
        *slot = GpuMesh {
            span: MeshSpan::default(),
            bounds: Aabb::EMPTY,
            vertices: 0,
        };
        self.skin.remove_instance(instance);
        self.free_instance_slots.push(instance.0);
    }

    /// Each instance's box is the pose's, which is what the cull tests and a
    /// shadow view is fitted to.
    fn skin(&mut self, frame: &crate::scene::animation::SkinFrame) {
        for job in &frame.jobs {
            if let Some(mesh) = self.meshes.get_mut(job.instance.0 as usize) {
                mesh.bounds = job.bounds;
            }
        }
        let meshes = &self.meshes;
        self.skin.prepare(&self.device, frame, |handle| {
            meshes.get(handle.0 as usize).map(|mesh| mesh.span)
        });
    }

    /// The new geometry is placed in the arena like any upload and the slot
    /// pointed at it. The old span is retired rather than freed: frames still
    /// in flight may be drawing from it, so its space takes later uploads only
    /// once they have retired. A mesh replaced many times a second therefore
    /// holds a few copies' worth of the arena rather than growing it by its
    /// size on every replace.
    fn replace_mesh(&mut self, handle: MeshHandle, mesh: &CpuMesh) {
        let Some(slot) = self.meshes.get_mut(handle.0 as usize) else {
            tracing::warn!("mesh {} was never loaded; reimport ignored", handle.0);
            return;
        };
        let (span, bounds) =
            self.device
                .replace_mesh(slot.span, slot.vertices, &mesh.vertices, &mesh.indices);
        *slot = GpuMesh {
            span,
            bounds,
            vertices: mesh.vertices.len() as u32,
        };
        self.skin.set_source(handle, mesh);
        // The same mesh handle is other geometry now, which every cached
        // shadow layer it was drawn into still holds the old shape of.
        self.shadow_casters.reset();
    }

    fn mesh_bounds(&self, mesh: MeshHandle) -> Option<Aabb> {
        self.meshes.get(mesh.0 as usize).map(|gpu| gpu.bounds)
    }

    fn load_material(&mut self, material: &Material) -> MaterialHandle {
        // The G-buffer names a material by its row in 16 bits (`gbuffer`), so
        // a row past that would light as whichever material it wraps onto.
        if self.materials.len() > usize::from(u16::MAX) {
            tracing::error!(
                "material table full ({} rows): the G-buffer names a material by a 16-bit \
                 row, so this material is refused and draws as the default one",
                self.materials.len()
            );
            return MaterialHandle(0);
        }
        let handle = MaterialHandle(self.materials.len() as u32);
        self.materials.push(forward::to_gpu_material(material));
        self.blends.push(material.blend);
        self.invalidate_material_sets();
        self.any_flagged = None;
        handle
    }

    fn update_material(&mut self, handle: MaterialHandle, material: &Material) {
        if handle.0 as usize >= self.materials.len() {
            tracing::warn!("material {} was never loaded; edit ignored", handle.0);
            return;
        }
        let before = self.variant_of(handle.0);
        let slot = &mut self.materials[handle.0 as usize];
        *slot = forward::to_gpu_material(material);
        slot.set_surface_base(self.surfaces.book.base_of(handle).unwrap_or(0));
        self.blends[handle.0 as usize] = material.blend;
        // Masking a material or giving it a lobe moves its batches to another
        // pipeline's class, which the cull's per-row cache cannot see.
        if self.variant_of(handle.0) != before {
            self.cull.forget_classes();
        }
        self.any_flagged = None;
        // The same invalidation an upload does: the buffer and the sets that
        // bind it are rebuilt on the next frame. An edit costs a rebuild per
        // frame while a slider is dragged, and nothing once it is let go.
        self.invalidate_material_sets();
        // A cutout's alpha is part of the depth it casts, and a material that
        // stops being opaque stops casting at all.
        self.shadow_casters.reset();
    }

    fn load_texture(
        &mut self,
        pixels: &[u8],
        width: u32,
        height: u32,
        srgb: bool,
    ) -> TextureHandle {
        // The shader's sampler array and `build_texture_set` only bind the first
        // MAX_TEXTURES views, so a handle past that would index out of range.
        // Clamp to the white default (handle 0) instead of handing back a slot
        // the GPU can't sample.
        if self.textures.len() >= MAX_TEXTURES {
            tracing::warn!(
                "texture cap reached ({MAX_TEXTURES}); ignoring load and using the \
                 white default — material will render untextured"
            );
            return TextureHandle(0);
        }

        // Color maps are authored in sRGB so the GPU decodes them to linear on
        // sample; data maps (normal, metallic-roughness) are already linear.
        let format = if srgb {
            EngineFormat::Rgba8Srgb
        } else {
            EngineFormat::Rgba8Unorm
        };
        let view = self
            .device
            .create_texture_mipped(pixels, [width, height], format);
        let handle = TextureHandle(self.textures.len() as u32);
        self.textures.push(view);
        self.invalidate_texture_sets();
        handle
    }

    /// A fresh image in the same array slot. The old view stays alive for as
    /// long as a recorded frame's descriptor set holds it, so a frame in
    /// flight finishes with the pixels it started with.
    fn replace_texture(&mut self, handle: TextureHandle, levels: &TextureLevels) {
        // The two defaults are what every unset material slot samples.
        let index = handle.0 as usize;
        if index < 2 || index >= self.textures.len() {
            tracing::warn!("texture {} cannot be replaced; reimport ignored", handle.0);
            return;
        }
        if levels.format.block_side() > 1 && !self.device.supports(Feature::BlockCompression) {
            tracing::warn!(
                "texture {} is {}, which this device cannot sample; reimport ignored",
                handle.0,
                levels.format.label()
            );
            return;
        }
        let old = std::mem::replace(
            &mut self.textures[index],
            self.device.create_texture_levels(levels),
        );
        self.device.destroy_texture(old);
        self.invalidate_texture_sets();
    }

    fn samples_bc(&self) -> bool {
        self.device.supports(Feature::BlockCompression)
    }

    fn load_environment(&mut self, pixels: &[f32], width: u32, height: u32) {
        self.environment
            .set_source(&self.device, pixels, [width, height]);
        self.preview_inputs += 1;
    }

    fn load_surface_shader(
        &mut self,
        artifact: &SurfaceArtifact,
    ) -> Result<SurfaceShaderHandle, SurfaceShaderError> {
        if !self.surfaces.has_black() {
            self.create_black_texture();
        }
        let first = self.first_twins();
        let passes = twin_passes!(self);
        let build = |twin, fragment| passes.build(twin, fragment);
        let handle = self.surfaces.load(&self.device, artifact, &first, &build)?;
        self.any_flagged = None;
        self.preview_inputs += 1;
        Ok(handle)
    }

    fn replace_surface_shader(
        &mut self,
        shader: SurfaceShaderHandle,
        artifact: &SurfaceArtifact,
    ) -> Result<Vec<(MaterialHandle, Ignored)>, SurfaceShaderError> {
        let first = self.first_twins();
        let before = self.variants_of(shader);
        let passes = twin_passes!(self);
        let build = |twin, fragment| passes.build(twin, fragment);
        self.surfaces
            .replace(&self.device, shader, artifact, &first, &build)?;
        let warnings = self
            .surfaces
            .book
            .replace(shader, artifact.params.clone())?;
        self.sync_surface_bases();
        if self.variants_of(shader) != before {
            self.cull.forget_classes();
        }
        self.any_flagged = None;
        self.preview_inputs += 1;
        Ok(warnings)
    }

    fn set_material_surface(
        &mut self,
        material: MaterialHandle,
        surface: Option<(SurfaceShaderHandle, &[(String, ParamValue)])>,
    ) -> Result<Vec<Ignored>, SurfaceShaderError> {
        if material.0 as usize >= self.materials.len() {
            return Err(SurfaceShaderError::UnknownMaterial(material));
        }
        let before = self.variant_of(material.0);
        let ignored = self.surfaces.book.attach(material, surface)?;
        self.sync_surface_bases();
        if self.variant_of(material.0) != before {
            self.cull.forget_classes();
        }
        self.any_flagged = None;
        self.preview_inputs += 1;
        Ok(ignored)
    }

    fn surface_params(&self, shader: SurfaceShaderHandle) -> Option<&ParamTable> {
        self.surfaces.book.table(shader)
    }

    fn resize(&mut self, extent: [u32; 2]) {
        #[cfg(target_os = "macos")]
        if let Backend::Metal(mtl) = &mut self.backend {
            mtl.resize(extent);
            return;
        }
        self.backend.vk_mut().pending_extent = extent;
        self.backend.vk_mut().recreate_swapchain = true;
    }

    fn render(
        &mut self,
        draws: DrawList<'_>,
        transparent: DrawList<'_>,
        refractive: DrawList<'_>,
        decals: &[DecalInstance],
        lighting: &SceneLighting,
        camera: &Camera,
        ssao: &SsaoSettings,
        contact_shadows: &ContactShadowSettings,
        ssr: &SsrSettings,
        subsurface: &SubsurfaceSettings,
        transparency: &TransparencySettings,
        refraction: &RefractionSettings,
        taa: &TaaSettings,
        motion_blur: &MotionBlurSettings,
        dof: &DofSettings,
        bloom: &BloomSettings,
        hdr: &HdrSettings,
        environment: &EnvironmentSettings,
        fog: &FogSettings,
        dt: f32,
    ) {
        // This path (an export, a headless render) draws no debug lines and no
        // cascades. Contact shadows are not cascades: they need no caster list
        // and no matrices, only the depth buffer, so they run here too.
        self.render_frame(
            draws,
            transparent,
            refractive,
            decals,
            lighting,
            camera,
            ssao,
            contact_shadows,
            ssr,
            subsurface,
            transparency,
            refraction,
            taa,
            motion_blur,
            dof,
            bloom,
            hdr,
            environment,
            fog,
            dt,
            &[],
            None,
            None,
            None,
            None,
        );
    }
}

impl VulkanRenderer {
    pub fn queue(&self) -> Arc<Queue> {
        self.backend.vk().ctx.queue.clone()
    }

    pub fn color_format(&self) -> Format {
        self.backend.vk().swapchain.format
    }

    /// The extent the next frame will be drawn at — the swapchain's, not the
    /// window's, which can already be a resize ahead of it. Culling has to use
    /// this one or its side planes won't be the ones on screen.
    pub fn extent(&self) -> [u32; 2] {
        self.backend.extent()
    }

    /// The largest texture side the device accepts, for the editor's texture
    /// uploads.
    pub fn max_texture_side(&self) -> usize {
        match &self.backend {
            Backend::Vulkan(vk) => {
                vk.ctx
                    .device
                    .physical_device()
                    .properties()
                    .max_image_dimension2_d as usize
            }
            // Every Apple GPU family 7 device takes 16384.
            #[cfg(target_os = "macos")]
            Backend::Metal(_) => 16384,
        }
    }

    /// Whole-frame GPU time in milliseconds, or `None` if the device doesn't
    /// support timestamp queries. Trails the displayed frame by one.
    pub fn gpu_frame_ms(&self) -> Option<f32> {
        match &self.backend {
            Backend::Vulkan(vk) => vk.timestamps.as_ref().map(GpuTimestamps::last_frame_ms),
            #[cfg(target_os = "macos")]
            Backend::Metal(mtl) => Some(mtl.gpu_ms),
        }
    }

    /// Ask for a different present mode or image count.
    ///
    /// Takes effect on the next frame, through the same recreation path a resize
    /// takes — a swapchain cannot be replaced while the frame in flight is still
    /// presenting from its images. A call that changes nothing does nothing, so
    /// the app may hand over the resource every frame without recreating one.
    /// What the frames from here on trace rays for. Inert on a device that
    /// cannot trace.
    pub fn set_ray_tracing(&mut self, settings: crate::scene::RayTracingSettings) {
        self.ray_settings = settings;
    }

    /// What the frames from here on light with the irradiance volumes. Inert
    /// on a device that cannot trace, and where ray tracing is off.
    pub fn set_gi(&mut self, settings: crate::scene::GiSettings) {
        self.gi_settings = settings;
    }

    /// How the frames from here on light their opaque surfaces.
    pub fn set_render_path(&mut self, path: crate::scene::RenderPath) {
        if path != self.render_path
            && path == crate::scene::RenderPath::Deferred
            && !self.device.supports(Feature::Stencil)
        {
            tracing::warn!(
                "this device cannot render into or sample a D32 depth with a stencil, which \
                 the G-buffer is, so the deferred path draws as forward+"
            );
        }
        let deferred = self.deferred();
        self.render_path = path;
        // The flag is a class bit only the deferred path sets.
        if self.deferred() != deferred {
            self.cull.forget_classes();
        }
    }

    /// What the deferred frames from here on draw into depth before their
    /// basepass, and at how many samples.
    pub fn set_deferred(&mut self, settings: crate::scene::DeferredSettings) {
        self.deferred_settings = settings;
    }

    /// Whether a deferred frame at two samples paints the pixels whose
    /// samples are different surfaces, over its lit frame: what the edges the
    /// multisampled resolve found look like, as a debug view.
    pub fn set_deferred_edges_view(&mut self, on: bool) {
        self.deferred_edges_view = on;
    }

    /// What a deferred frame resolved by SMAA shows: the picture, or as a
    /// debug view its first sample's edges or blending weights.
    pub fn set_smaa_view(&mut self, view: SmaaView) {
        self.smaa_view = view;
    }

    /// Whether the next frame takes the deferred path: asked for, and possible
    /// on this device. Where it is not, [`set_render_path`](Self::set_render_path)
    /// said so once.
    fn deferred(&self) -> bool {
        self.render_path == crate::scene::RenderPath::Deferred
            && self.device.supports(Feature::Stencil)
    }

    /// Whether the next frame draws its G-buffer at two samples, as
    /// `DeferredSettings::msaa` asks. Where a deferred frame asks and the
    /// device cannot, says so once, and the frame draws one.
    fn multisamples(&mut self) -> bool {
        let asked = self.deferred() && self.deferred_settings.msaa;
        let refused = asked && !self.device.supports(Feature::DeferredMsaa);
        if refused && !self.msaa_refused {
            tracing::warn!(
                "this device cannot draw the G-buffer at two samples and read each of them, \
                 so the deferred path draws at one"
            );
        }
        self.msaa_refused = refused;
        asked && !refused
    }

    /// Whether the next frame is drawn deferred at two samples and tone-maps
    /// them apart, as `DeferredSettings::resolve` asks. Where it asks and
    /// cannot, says why once, and the frame averages them.
    fn separates(&mut self, taa: &TaaSettings) -> bool {
        let asked = self.deferred()
            && self.deferred_settings.msaa
            && self.deferred_settings.resolve != crate::scene::DeferredResolve::Average
            && self.device.supports(Feature::DeferredMsaa);
        let refused = if !asked {
            None
        } else if !self.device.supports(Feature::DeferredSmaa) {
            Some("this device cannot store the separated samples")
        } else if taa.upscaling != crate::scene::Upscaling::Native {
            Some("an upscaling mode needs the temporal resolve")
        } else if taa.resolves() && taa.upscaler != crate::scene::Upscaler::BuiltIn {
            Some("a vendor's upscaler is asked to resolve the frame")
        } else if self.raytrace.is_some() && self.ray_settings.path_traces() {
            Some("the path-traced reference is shown in its place")
        } else {
            None
        };
        if refused != self.smaa_refused {
            if let Some(reason) = refused {
                tracing::warn!(
                    "the deferred frame averages its two samples rather than tone-mapping \
                     them apart: {reason}"
                );
            }
            self.smaa_refused = refused;
        }
        asked && refused.is_none()
    }

    /// Whether the next frame traces and reads the irradiance volumes.
    fn gi_live(&self) -> bool {
        self.raytrace.is_some() && self.ray_settings.enabled && self.gi_settings.enabled
    }

    pub fn set_present(&mut self, present: PresentSettings) {
        #[cfg(target_os = "macos")]
        if let Backend::Metal(mtl) = &mut self.backend {
            mtl.set_present(present);
            return;
        }
        if self.backend.vk().present != present {
            self.backend.vk_mut().present = present;
            self.backend.vk_mut().recreate_swapchain = true;
        }
    }

    /// What the surface honoured of [`set_present`](Self::set_present), or `None`
    /// offscreen. Not necessarily what was asked for — see
    /// [`SwapchainState::applied_present`].
    pub fn applied_present(&self) -> Option<String> {
        match &self.backend {
            Backend::Vulkan(vk) => vk
                .swapchain
                .applied_present()
                .map(|(mode, images)| format!("{mode:?}, {images} images")),
            #[cfg(target_os = "macos")]
            Backend::Metal(mtl) => mtl.applied_present(),
        }
    }

    /// File the GPU spans of frames that have completed since the last call.
    /// Separate from rendering because the profiler lives in the world, which
    /// the renderer deliberately can't reach.
    pub fn drain_gpu_spans(&mut self, profiler: &mut Profiler) {
        if let Backend::Vulkan(vk) = &mut self.backend
            && let Some(timestamps) = vk.timestamps.as_mut()
        {
            timestamps.drain_completed(profiler);
        }
        #[cfg(target_os = "macos")]
        if let Backend::Metal(mtl) = &mut self.backend {
            mtl.drain_spans(profiler);
        }
    }

    /// Live device-local VRAM as `(used, total)` bytes; `used` is `None` when the
    /// driver doesn't expose `VK_EXT_memory_budget`.
    pub fn gpu_memory(&self) -> (Option<u64>, u64) {
        match &self.backend {
            Backend::Vulkan(vk) => vk.ctx.vram_bytes(),
            #[cfg(target_os = "macos")]
            Backend::Metal(_) => self.device.metal().memory(),
        }
    }

    /// Bytes of that memory the acceleration structures hold: every mesh's,
    /// and the scene's. Zero on a device that cannot trace, and until a frame
    /// does.
    pub fn traced_scene_bytes(&self) -> u64 {
        self.device.ray_scene_bytes()
    }

    /// The API version the device supports and its name, for the editor's
    /// status bar: `Vulkan 1.3 · AMD Radeon RX 9070 XT`.
    pub fn device_label(&self) -> String {
        #[cfg(target_os = "macos")]
        if let Backend::Metal(_) = &self.backend {
            return format!("Metal · {}", self.device.metal().name());
        }
        let properties = self.backend.vk().ctx.device.physical_device().properties();
        let version = properties.api_version;
        format!(
            "Vulkan {}.{} · {}",
            version.major, version.minor, properties.device_name
        )
    }

    /// Like [`render`](RenderBackend::render) but with a live run's inputs:
    /// shadow cascades, debug lines, GPU timing, the game's UI and `overlay` —
    /// the editor's marks over the tonemapped image and its material previews.
    ///
    /// `overlay` is an `Option` rather than a second entry point because a game
    /// has no editor and still wants everything else this path supplies. `None`
    /// is a frame with cascades, lines and timing intact and none of the
    /// editor's passes.
    #[allow(clippy::too_many_arguments)]
    pub fn render_with_overlay(
        &mut self,
        draws: DrawList<'_>,
        transparent: DrawList<'_>,
        refractive: DrawList<'_>,
        decals: &[DecalInstance],
        lighting: &SceneLighting,
        camera: &Camera,
        ssao: &SsaoSettings,
        contact_shadows: &ContactShadowSettings,
        ssr: &SsrSettings,
        subsurface: &SubsurfaceSettings,
        transparency: &TransparencySettings,
        refraction: &RefractionSettings,
        taa: &TaaSettings,
        motion_blur: &MotionBlurSettings,
        dof: &DofSettings,
        bloom: &BloomSettings,
        hdr: &HdrSettings,
        environment: &EnvironmentSettings,
        fog: &FogSettings,
        dt: f32,
        debug_lines: &[DebugLine],
        profiler_frame: u64,
        shadows: Option<&ShadowSettings>,
        ui: Option<UiFrame<'_>>,
        overlay: Option<&OverlayFrame>,
    ) {
        self.render_frame(
            draws,
            transparent,
            refractive,
            decals,
            lighting,
            camera,
            ssao,
            contact_shadows,
            ssr,
            subsurface,
            transparency,
            refraction,
            taa,
            motion_blur,
            dof,
            bloom,
            hdr,
            environment,
            fog,
            dt,
            debug_lines,
            Some(profiler_frame),
            shadows,
            ui,
            overlay,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn render_frame(
        &mut self,
        draws: DrawList<'_>,
        transparent: DrawList<'_>,
        refractive: DrawList<'_>,
        decals: &[DecalInstance],
        lighting: &SceneLighting,
        camera: &Camera,
        ssao: &SsaoSettings,
        contact_shadows: &ContactShadowSettings,
        ssr: &SsrSettings,
        subsurface: &SubsurfaceSettings,
        transparency: &TransparencySettings,
        refraction: &RefractionSettings,
        taa: &TaaSettings,
        motion_blur: &MotionBlurSettings,
        dof: &DofSettings,
        bloom: &BloomSettings,
        hdr: &HdrSettings,
        environment: &EnvironmentSettings,
        fog: &FogSettings,
        // Seconds since the last frame, for exposure adaptation. Zero converges
        // immediately, which is what a one-shot render wants.
        dt: f32,
        debug_lines: &[DebugLine],
        profiler_frame: Option<u64>,
        shadows: Option<&ShadowSettings>,
        ui: Option<UiFrame<'_>>,
        overlay: Option<&OverlayFrame>,
    ) {
        if let Backend::Vulkan(vk) = &self.backend
            && (vk.pending_extent[0] == 0 || vk.pending_extent[1] == 0)
        {
            return;
        }
        #[cfg(target_os = "macos")]
        if let Backend::Metal(mtl) = &mut self.backend {
            if mtl.is_collapsed() {
                return;
            }
            mtl.adopt_resize(self.device.metal());
        }

        if matches!(&self.backend, Backend::Vulkan(vk) if vk.recreate_swapchain) {
            // Whatever is held back is held back against the *old* swapchain: it
            // writes an image acquired from it, and the index it was acquired at
            // means nothing in the replacement. Submitted and waited for here so
            // the images it names are finished with, and then dropped
            // unpresented — which is what a resize does to a frame anyway.
            self.flush_pending_tail();
            self.backend.vk_mut().in_flight.drain();
            // And the presents, which no fence covers: the old swapchain cannot
            // be destroyed under a present still pending on it, and the
            // semaphores those presents wait on go back to the pool the moment
            // their frames are dropped — still waited on, to be handed out again
            // as an acquire's. Idling the queue settles both, and it is a resize.
            self.backend
                .vk()
                .ctx
                .queue
                .with(|mut queue| queue.wait_idle())
                .expect("failed to idle the queue before recreating the swapchain");
            let vk = self.backend.vk_mut();
            if vk.swapchain.recreate(vk.pending_extent, vk.present) {
                vk.recreate_swapchain = false;
            } else {
                return;
            }
        }

        let curve = hdr.curve.resolve(if self.deferred() {
            crate::scene::RenderPath::Deferred
        } else {
            crate::scene::RenderPath::ForwardPlus
        });
        // Decided before the graph is, because whether the sphere is redrawn is
        // part of the frame's structure.
        let preview = self.preview_request(overlay, lighting, environment, curve);
        let preview_due = preview.is_some();

        // Laid out before the graph is declared, because whether anything casts
        // is part of the frame's structure.
        {
            let meshes = &self.meshes;
            let skin = &self.skin;
            self.shadow_casters.update(
                draws,
                |mesh| meshes.get(mesh as usize).map(|mesh| mesh.bounds),
                |mesh| skin.moved(mesh),
            );
        }
        self.plan_shadows(shadows, camera, lighting);

        // A frame that separates its samples resolves them in place of the
        // temporal resolve, so the upscaler and the jitter below are handed
        // settings that do not resolve.
        let smaa = self.separates(taa);
        let unresolved;
        let taa = if smaa {
            unresolved = TaaSettings {
                enabled: false,
                ..*taa
            };
            &unresolved
        } else {
            taa
        };

        // Whether a vendor's upscaler can resolve this frame is part of its
        // structure, so it is settled first.
        let vendor_resolve = {
            let vk = match &self.backend {
                Backend::Vulkan(vk) => Some(&*vk.ctx),
                #[cfg(target_os = "macos")]
                Backend::Metal(_) => None,
            };
            self.upscaler.prepare(
                &self.device,
                vk,
                taa,
                self.backend.extent(),
                hdr.manual_exposure(),
                dt,
            )
        };

        // The frame's structure, and the only thing that recompiles the graph.
        // Everything else about this call — how many objects, which camera, what
        // exposure — flows through the same compiled schedule.
        let deferred = self.deferred();
        let deferred_msaa = self.multisamples();
        let path = match (deferred, deferred_msaa, smaa) {
            (false, ..) => "forward+",
            (true, false, _) => "deferred, one sample",
            (true, true, false) => "deferred, two samples averaged",
            (true, true, true)
                if self.deferred_settings.resolve == crate::scene::DeferredResolve::Smaa4x =>
            {
                "deferred, two samples resolved by SMAA 4x"
            }
            (true, true, true) => "deferred, two samples resolved by SMAA S2x",
        };
        if self.path_said != Some(path) {
            tracing::info!("render path: {path}");
            self.path_said = Some(path);
        }
        // Whether a mesh is marked is asked only where the size alone leaves
        // the prepass empty.
        self.camera_split = if deferred {
            CameraSplit::deferred(self.deferred_settings.prepass_size, || {
                (0..draws.len()).any(|index| draws.item(index).always_prepass)
            })
        } else {
            CameraSplit::Whole
        };
        let sun = deferred::SunDraw::new(
            &lighting.sun,
            (self.shadow_plan.views.sun > 0 && shadows.is_some_and(|s| s.strength > 0.0))
                || contact_shadows.enabled,
        );
        let deferred_flagged = deferred && self.any_flagged();
        self.ensure_graph(FrameConfig {
            color_format: self.backend.format(),
            // The G-buffer is single-sample until it has a multisampled shape
            // of its own, so a deferred frame is too.
            msaa: taa.msaa && !deferred,
            ssao: ssao.enabled,
            ssao_half_res: ssao.half_resolution,
            contact_shadows: contact_shadows.enabled,
            ssr: ssr.enabled,
            subsurface: subsurface.enabled,
            // Emptiness is part of the frame's structure, not a flag read at
            // record time. With nothing blended and nothing refractive on
            // screen these two chains still cost two full-resolution attachment
            // clears, a seven-level half-res pyramid build, and two full-res
            // composites that are provably identity operations — around 290 MB
            // a frame, roughly a quarter of the whole budget, spent on doing
            // nothing.
            //
            // Safe to vary per frame only because `GraphImages` caches its
            // allocations: an object drifting on and off screen recompiles the
            // graph, and without that cache each crossing would drop and
            // recreate every image in the frame.
            transparency: transparency.enabled && !transparent.is_empty(),
            refraction: refraction.enabled && !refractive.is_empty(),
            // An upscaling mode implies the resolve: a frame rendered small
            // and never resolved would simply be small.
            taa: taa.resolves(),
            upscaling: taa.upscaling,
            vendor_resolve,
            auto_exposure: hdr.auto_exposure,
            motion_blur: motion_blur.enabled,
            dof: dof.enabled,
            volumetric_fog: self.fog.enabled(fog),
            // Zero when bloom is off, and also when the window is too small for
            // a chain — so a frame dragged to a sliver drops the passes rather
            // than dispatching over one-texel levels.
            bloom_mips: if bloom.enabled {
                bloom::mip_count(self.backend.extent())
            } else {
                0
            },
            overlay: overlay.is_some(),
            outline: overlay.is_some_and(|frame| !frame.outline.is_empty()),
            gizmo: overlay.is_some_and(|frame| !frame.gizmo.is_empty()),
            ui: ui.is_some_and(|frame| !frame.is_empty()),
            presents: self.backend.presents(),
            // Sourced from the fitted views rather than from the setting: a
            // frame with the sun's shadows off and every lamp opted out
            // declares no atlas rather than keeping one nothing reads.
            shadow_atlas: self.shadow_plan.views.resolution,
            // What the device turned out to have, not a preference. Whether the
            // frame is actually split is then the compiler's call — a
            // configuration with no compute tail to move gets the plan it always
            // had, on a device with two queues as much as on one.
            async_compute: self.backend.async_compute(),
            occlusion_culling: self.occlusion_culling,
            wireframe: overlay.and_then(|frame| frame.wireframe),
            material_preview: preview_due,
            screenshot: match self.screenshot {
                Some(Screenshot::Asked(view)) => Some(view),
                _ => None,
            },
            ray_tracing: self.raytrace.is_some()
                && (self.ray_settings.draws_debug_view()
                    || self.ray_settings.path_traces()
                    || self.ray_settings.traces_reflections(ssr.enabled)
                    || self.gi_live()),
            ray_path_trace: self.raytrace.is_some() && self.ray_settings.path_traces(),
            ray_debug: self.raytrace.is_some() && self.ray_settings.draws_debug_view(),
            ray_reflections: self.raytrace.is_some()
                && self.ray_settings.traces_reflections(ssr.enabled),
            gi_probes: if self.gi_live() {
                self.gi_settings.held().probes
            } else {
                0
            },
            gi_gather: if self.gi_live() && self.gi_settings.gather {
                self.gi_settings.gather_resolution.shift()
            } else {
                0
            },
            skinning: self.skin.live(),
            deferred,
            sun_shadow_mask: deferred && sun == deferred::SunDraw::Masked,
            decals: deferred && !decals.is_empty(),
            decal_materials: deferred
                && decals
                    .iter()
                    .take(crate::gfx::MAX_DECALS)
                    .any(|decal| decal.material.is_some()),
            deferred_prepass: self.camera_split != CameraSplit::Whole,
            deferred_flagged,
            detail_depth: deferred && self.deferred_settings.detail_depth,
            deferred_msaa,
            smaa,
            smaa_temporal: smaa
                && self.deferred_settings.resolve == crate::scene::DeferredResolve::Smaa4x,
        });

        self.follow_texture_bias();

        // SMAA 4x's two pairs, this frame's halves and last frame's, as the
        // images the frame imports them as.
        if let Some(pass) = self.smaa.as_mut() {
            let temporal = self.frame.ids.smaa.and_then(|ids| ids.temporal);
            let views = pass.begin_frame(&self.device, temporal.is_some(), self.backend.extent());
            if let (Some(ids), Some(views)) = (self.frame.ids.smaa, views) {
                let temporal = temporal.expect("views only for a frame over time");
                for (id, whole) in [
                    (ids.color, views.color),
                    (temporal.history, views.history),
                    (temporal.speed, views.speed),
                    (temporal.speed_history, views.speed_history),
                    (temporal.depth, views.depth),
                    (temporal.depth_history, views.depth_history),
                ] {
                    self.table.import(
                        id,
                        crate::gfx::images::ImageEntry {
                            whole,
                            levels: Vec::new(),
                            layers: Vec::new(),
                            extent: views.extent,
                            mip_levels: 1,
                        },
                    );
                }
            }
        }
        // The lookup tables the SMAA weights sample, as the images the frame
        // imports them as.
        if let (Some(ids), Some(pass)) = (self.frame.ids.smaa, self.smaa.as_ref()) {
            let (area, search) = pass.tables();
            for (id, whole, extent) in [
                (ids.area, area, smaa::AREA_EXTENT),
                (ids.search, search, smaa::SEARCH_EXTENT),
            ] {
                self.table.import(
                    id,
                    crate::gfx::images::ImageEntry {
                        whole,
                        levels: Vec::new(),
                        layers: Vec::new(),
                        extent,
                        mip_levels: 1,
                    },
                );
            }
        }

        // Atlases allocated for this frame hold nothing, whatever the plan
        // expected to find in them.
        if std::mem::take(&mut self.shadow_atlas_fresh) {
            self.shadow_planner.invalidate();
            self.plan_shadows(shadows, camera, lighting);
        }
        let shadow_plan = self.shadow_plan.clone();
        let shadows = shadows
            .filter(|_| !shadow_plan.views.views.is_empty())
            .map(|settings| ShadowFrame {
                views: &shadow_plan.views,
                plan: &shadow_plan,
                settings,
            });

        // Release what the GPU has already finished and block only if the CPU
        // is [`FRAMES_IN_FLIGHT`] frames ahead: recording raw means this crate
        // owns those lifetimes, and the bound is what caps the list.
        let (image_index, suboptimal, acquire_semaphore) =
            if matches!(self.backend, Backend::Vulkan(_)) {
                self.backend.vk_mut().in_flight.wait_for_room();
                self.ui_window_wait_for_room();

                // Split out because under Fifo this blocks until the presentation engine
                // hands back an image — a vsync wait, not work. Folded into a single
                // "render" scope it swamps the numbers and hides real regressions.
                match self.backend.vk().swapchain.swapchain.clone() {
                    Some(swapchain) => {
                        profile_scope!("acquire");
                        // The raw form, because the frame is submitted raw: the
                        // `SwapchainAcquireFuture` the safe one returns owns its
                        // semaphore privately, and nothing can read it back out to put
                        // in a `VkSubmitInfo`.
                        let semaphore = Arc::new(
                            Semaphore::from_pool(self.backend.vk().ctx.device.clone())
                                .expect("failed to create the acquire semaphore"),
                        );
                        // SAFETY: the semaphore is unsignalled and has no pending wait
                        // — it was made a line above, and the frame that ends up waiting
                        // on it holds it until its own fence signals. The previous frame
                        // may still be executing, which acquire allows: the presentation
                        // engine hands back only an image it has finished with.
                        let acquired = unsafe {
                            swapchain.acquire_next_image(&AcquireNextImageInfo {
                                semaphore: Some(semaphore.clone()),
                                ..Default::default()
                            })
                        };
                        match acquired.map_err(Validated::unwrap) {
                            Ok(acquired) => (
                                acquired.image_index,
                                acquired.is_suboptimal,
                                Some(semaphore),
                            ),
                            Err(VulkanError::OutOfDate) => {
                                self.backend.vk_mut().recreate_swapchain = true;
                                // The plan made for this frame is never drawn.
                                self.shadow_planner.invalidate();
                                return;
                            }
                            Err(e) => panic!("failed to acquire next image: {e}"),
                        }
                    }
                    // Offscreen: one image, always available, and nothing to wait on —
                    // no presentation engine owns it, so there is no hand-back to time.
                    None => (0, false, None),
                }
            } else {
                // One image, always available: Metal hands out drawables when
                // the frame is recorded, not here.
                (0, false, None)
            };
        if suboptimal {
            self.backend.vk_mut().recreate_swapchain = true;
        }

        // Which set of the graph's images this frame writes. One set unless the
        // frame was split, in which case the previous frame's compute tail is
        // still reading the other.
        #[cfg_attr(not(target_os = "macos"), allow(irrefutable_let_patterns))]
        if let Backend::Vulkan(vk) = &mut self.backend {
            vk.images.set_slot(self.frame_index);
            vk.ctx.descriptor_sets.next_frame();
        }
        self.table.set_slot(self.frame_index);
        self.frame_index = self.frame_index.wrapping_add(1);
        // A window's Metal frames overlap, and `begin_frame` is about to reuse
        // the arenas of the frame `FRAME_SLOTS` back, so that one has to finish.
        #[cfg(target_os = "macos")]
        if let Backend::Metal(mtl) = &mut self.backend {
            profile_scope!("wait");
            mtl.wait_for_room(self.frame_index);
        }
        #[cfg(target_os = "macos")]
        if matches!(self.backend, Backend::Metal(_)) {
            self.ui_window_wait_for_room();
        }
        self.device.begin_frame(self.frame_index);

        // Taken out of `self` for the duration of recording: the pass brackets
        // below interleave with calls that borrow `self` immutably, and a field
        // borrow held across them wouldn't compile. Restored before returning,
        // and only if it was taken — every early return above happens first.
        let mut timestamps = match profiler_frame {
            Some(frame) if matches!(self.backend, Backend::Vulkan(_)) => {
                let mut taken = self.backend.vk_mut().timestamps.take();
                if let Some(timestamps) = taken.as_mut() {
                    timestamps.begin_frame(frame);
                }
                taken
            }
            _ => None,
        };

        let recording = crate::profile::scope("record");
        let mut commands = match &self.device {
            Device::Vulkan(_) => Commands::Vulkan(self.new_command_buffer()),
            #[cfg(target_os = "macos")]
            Device::Metal(driver) => {
                let mut state = crate::gfx::metal::State::new(driver);
                if let Some(frame) = profiler_frame
                    && crate::profile::is_enabled()
                    && crate::profile::gpu_passes_enabled()
                    && let Backend::Metal(mtl) = &mut self.backend
                    && let Some(timing) = mtl.timing(driver, frame)
                {
                    state.time(timing);
                }
                Commands::Metal(state)
            }
        };

        // Resets are illegal inside a render pass, so they and the reserved
        // whole-frame pair go here, ahead of every pass below.
        if let (Some(timestamps), Commands::Vulkan(builder)) = (timestamps.as_mut(), &mut commands)
        {
            timestamps.record_resets(builder, self.frame.graph.segments().len());
        }

        // Textures the transfer queue has copied since the last frame, handed to
        // the graphics family — and their chains built — ahead of anything in
        // this frame that can sample them. Their semaphores join the first
        // submission's waits below. See `upload`.
        let upload_waits = match (&mut commands, &self.device) {
            (Commands::Vulkan(recorder), Device::Vulkan(driver)) => {
                driver.record_upload_acquires(recorder)
            }
            #[cfg(target_os = "macos")]
            _ => Vec::new(),
        };

        // Drive the SSAO tunables from the world resource each frame. When SSAO
        // is disabled we skip the three passes and bind a 1x1 white AO view, so
        // the forward shader samples 1.0 (no occlusion) and is otherwise unchanged.
        self.ssao.radius = ssao.radius;
        self.ssao.bias = ssao.bias;
        self.ssao.power = ssao.power;
        self.hdr.manual_exposure = hdr.manual_exposure();
        self.hdr.auto_exposure = hdr.auto_exposure;
        self.hdr.set_curve(&self.device, curve);
        if let Some(smaa) = &mut self.smaa {
            smaa.build_curve(&self.device, curve);
        }
        self.exposure.begin_frame(hdr, dt);
        self.bloom.begin_frame(bloom, hdr);
        // The scene's passes are sized to `render`, and those after the
        // resolve to the output's; see `frame` for which are which.
        let extents = self.extents();
        let render = extents.render;
        // Before anything records: this is where the frame's subpixel jitter is
        // chosen, and every pass that rasterises geometry has to be drawn with
        // the matrices it returns rather than deriving its own from `camera`.
        let view = self.taa.begin_frame(
            &self.device,
            taa,
            camera,
            extents,
            vendor_resolve,
            self.config.smaa_temporal,
        );
        let upscale = upscaler::FrameInputs {
            jitter: view.jitter_pixels.to_array(),
            render,
            output: extents.output,
            near: camera.near,
            far: camera.far,
            fov_y: camera.fov_y,
            frame_ms: dt * 1e3,
        };
        // Both resolve their optics against this frame's camera: the lens takes
        // its focal length from the field of view, and the shutter takes the
        // depth range it linearises with.
        // Beside the jitter and for the same reason: this decides which half of
        // the pyramid pair the cull reads and which the build writes, and every
        // pass that touches either has to agree. It also answers whether the
        // half being read holds anything — a freshly allocated pair does not,
        // and the cull is told to test nothing that frame.
        let occlusion_live =
            self.occlusion
                .begin_frame(&self.device, self.occlusion_culling, render);
        self.dof.begin_frame(dof, camera, self.backend.extent());
        // Resolved against the camera for the reason the lens is: the kernel's
        // width in pixels is a world length divided by a view depth, so both
        // dispatches have to be handed one projection and one depth range.
        self.subsurface.begin_frame(subsurface, camera, render);
        // Reflections resolve against the camera *and* the environment: the
        // composite subtracts the environment term the forward pass added, so
        // it has to be handed the same rotation and the same tint that pass
        // will be. The pyramid depth comes off the allocated image rather than
        // the declaration, because a window too small for six levels gets
        // fewer and the march has to stop at the last one that exists.
        if let Some(ids) = self.frame.ids.ssr {
            let ambient = lighting.ambient_color * lighting.ambient_nits;
            self.ssr.begin_frame(
                &self.device,
                ssr,
                &view,
                render,
                self.table.mip_levels(ids.hiz),
                environment.yaw,
                environment::SPECULAR_MIPS,
                self.environment.specular_tint(ambient, environment),
            );
        }
        self.motion_blur
            .begin_frame(motion_blur, camera, self.backend.extent());
        // Whether or not the two dispatches run, and that is the point: the
        // block resolved here is what every shading pass applies the fog out of,
        // and past the volume's far plane — or in a frame with no volume at all —
        // the analytic integral is described by these very same numbers. The
        // ambient is the same product the lighting block falls back to, so the
        // air and the surfaces standing in it agree about how bright the sky is.
        self.fog.begin_frame(
            &self.device,
            fog,
            self.frame.ids.fog.is_some_and(|ids| ids.light.is_some()),
            self.gi_settings.fog,
            lighting,
            shadows,
            &view,
            camera.position,
            lighting.ambient_color * lighting.ambient_nits,
            render,
        );
        // Sourced from the compiled frame, not from the setting: a window too
        // small for a chain leaves bloom enabled but unbuilt, and a non-zero
        // strength would then blend the 1x1 black stand-in into the image and
        // darken it. The same reason the cascade count comes from the cascade
        // set rather than from `ShadowSettings`.
        self.hdr.bloom_strength = match self.frame.ids.bloom {
            Some(_) => self.bloom.strength(),
            None => 0.0,
        };

        // Material table and texture array are static after asset load, so keep
        // their groups and rebuild only when invalidated (set to None).
        //
        // The material table both geometry passes read: one buffer rather than
        // one per pipeline, because the prepass writes the `f0` and roughness the
        // forward pass shades with, and two uploads of the same table are two ways
        // for one material to be described differently.
        let materials = match self.material_buffer {
            Some(buffer) => buffer,
            None => {
                let bytes: &[u8] = bytemuck::cast_slice(&self.materials);
                let buffer = self.device.create_buffer_bytes(
                    BufferDesc {
                        size: bytes.len() as u64,
                        usage: crate::gfx::graph::BufferUsage::STORAGE_BUFFER,
                        location: MemoryLocation::GpuOnly,
                    },
                    bytes,
                );
                self.material_buffer = Some(buffer);
                buffer
            }
        };
        if self.material_set.is_none() {
            self.material_set = Some(self.forward.build_material_set(&self.device, materials));
        }
        if self.texture_set.is_none() {
            self.texture_set = Some(self.forward.build_texture_set(&self.device, &self.textures));
        }
        if self.prepass_material_set.is_none() {
            self.prepass_material_set =
                Some(self.prepass.build_material_set(&self.device, materials));
        }
        if self.prepass_texture_set.is_none() {
            self.prepass_texture_set =
                Some(self.prepass.build_texture_set(&self.device, &self.textures));
        }
        if self.shadow_material_set.is_none() {
            self.shadow_material_set =
                Some(self.shadow.build_material_set(&self.device, materials));
        }
        if self.shadow_texture_set.is_none() {
            self.shadow_texture_set = Some(self.shadow.build_texture_set(
                &self.device,
                &self.textures,
                self.prepass.material_sampler(),
            ));
        }
        let material_set = self.material_set.unwrap();
        let texture_set = self.texture_set.unwrap();
        let prepass_material_set = self.prepass_material_set.unwrap();
        let prepass_texture_set = self.prepass_texture_set.unwrap();
        let shadow_material_set = self.shadow_material_set.unwrap();
        let shadow_texture_set = self.shadow_texture_set.unwrap();

        // Every twin this frame draws a material with is built here, before
        // anything records, so recording only ever looks one up — and a shader
        // that fails to build one leaves the frame drawing its materials as
        // standard rather than a pass finding a hole. In the shape the graph
        // just compiled, since that is the render pass each twin draws in.
        if self.surfaces.loaded() > 0 {
            let msaa = self.frame.ids.msaa.is_some();
            let subsurface = self.frame.ids.subsurface.is_some();
            let deferred = self.frame.ids.gbuffer.is_some();
            let deferred_msaa = self.config.deferred_msaa;
            let prepassed = self.frame.ids.deferred_prepass;
            let decals = self.frame.ids.deferred_decals;
            let previewed = preview
                .as_ref()
                .map(|(_, request)| request.subject.material.0);
            let (materials, blends) = (&self.materials, &self.blends);
            let wants = |material: u32, writes_emission: bool| {
                use crate::gfx::BlendMode;
                use surface::Twin;
                let masked = materials[material as usize].is_masked();
                // As `variant_of` flags it, on the deferred path this is.
                let flagged = materials[material as usize].is_flagged() || writes_emission;
                let second_normal = flagged || decals;
                let preview =
                    (previewed == Some(material)).then_some(Twin::MaterialPreview { masked });
                match blends[material as usize] {
                    BlendMode::Opaque | BlendMode::Masked => [
                        Some(Twin::Forward {
                            msaa,
                            subsurface,
                            masked,
                        }),
                        // Flagged and unmasked is only ever redrawn equal-tested.
                        if !deferred {
                            Some(Twin::Prepass { masked })
                        } else {
                            (masked || !flagged).then_some(Twin::Basepass {
                                masked,
                                msaa: deferred_msaa,
                                flagged,
                                second_normal,
                            })
                        },
                        // Unflagged content is redrawn equal-tested where a
                        // depth prepass ran; flagged content in every
                        // deferred frame, behind its motion prepass.
                        (!masked && if flagged { deferred } else { prepassed }).then_some(
                            Twin::Prepassed {
                                msaa: deferred_msaa,
                                flagged,
                                second_normal,
                            },
                        ),
                        preview,
                    ],
                    BlendMode::Blend => [Some(Twin::Transparency), None, None, preview],
                    BlendMode::Transmissive => [Some(Twin::Refraction), None, None, preview],
                }
            };
            let passes = twin_passes!(self);
            let build = |twin, fragment| passes.build(twin, fragment);
            if self.surfaces.ensure(wants, &build) {
                self.cull.forget_classes();
                self.any_flagged = None;
                self.preview_inputs += 1;
            }
        }
        let surface_frame = self.surfaces.begin_frame(&self.device, dt);
        // Read once, and written into the lighting block and the prepass's
        // camera block alike, so the prepass cuts where the forward pass shades.
        let surface_time = surface_frame.map_or(0.0, |frame| frame.time);

        // The output this redraw writes is named for the resolve here, and the
        // redraw counted as done: nothing past this point abandons the frame.
        let preview_frame = match (self.frame.ids.material_preview, &preview) {
            (Some(ids), Some((viewer, request))) => {
                let pass = self
                    .material_preview
                    .as_mut()
                    .expect("a frame that redraws the preview has its pass");
                let output = pass.advance(&self.device, *viewer, &request.key(self.preview_inputs));
                self.table.import(ids.output, output);
                let pass = self.material_preview.as_ref().expect("advanced above");
                let material = request.subject.material;
                let (row, entry) = material_preview::object_rows(material);
                let object_set = self.forward.build_object_set(
                    &self.device,
                    self.device
                        .upload_block(BlockKind::Storage, bytemuck::bytes_of(&row)),
                    self.device
                        .upload_block(BlockKind::Storage, bytemuck::cast_slice(&entry)),
                );
                let sets = self.forward.preview_sets(
                    &self.device,
                    &request.lighting,
                    forward::NeutralViews {
                        ao: self.ssao.white_view(),
                        contact_shadow: self.contact_shadows.lit_view(),
                        atlas: self.shadow.lit_atlas_view(),
                        env_cube: self.environment.specular_view(),
                        env_sampler: self.environment.sampler(),
                        fog_volume: self.fog.volume_or_fallback(None),
                        fog_sampler: self.fog.sampler(),
                        gi: self.gi.fallback(),
                        gathered: self.gi.gather.stand_in(),
                    },
                    pass.neutral(),
                    material_set,
                    texture_set,
                    object_set,
                    surface_time,
                );
                let variant = self.variant_of(material.0);
                let surfaces = surface::Surfaces {
                    shaders: &self.surfaces,
                    frame: surface_frame,
                };
                let twin = surface::Twin::MaterialPreview {
                    masked: variant.masked,
                };
                let camera = material_preview::camera(request.subject.orbit);
                Some(material_preview::PreviewFrame {
                    sets,
                    variant,
                    surface: surfaces
                        .for_material(material.0, twin)
                        .zip(surfaces.group(twin)),
                    view_proj: camera.projection(1.0) * camera.view(),
                    exposure: request.exposure,
                    curve: request.curve,
                })
            }
            _ => None,
        };

        // Made here, for the reason the preview's output is named here: past
        // this point the frame is not abandoned, so an image made for it is
        // drawn. One the size of the frame, made for this frame alone and
        // retired once it is read, so nothing is held between screenshots.
        if let Some(id) = self.frame.ids.screenshot
            && matches!(self.screenshot, Some(Screenshot::Asked(_)))
        {
            let extent = self.backend.extent();
            let format = self.backend.format();
            let view = self.device.create_texture(&crate::gfx::rhi::TextureDesc {
                format,
                dimension: crate::gfx::rhi::TextureDimension::D2,
                extent: [extent[0], extent[1], 1],
                mip_levels: 1,
                array_layers: 1,
                samples: crate::gfx::format::SampleCount::Sample1,
                usage: crate::gfx::graph::ImageUsage::COLOR_ATTACHMENT
                    | crate::gfx::graph::ImageUsage::SAMPLED
                    | crate::gfx::graph::ImageUsage::TRANSFER_SRC,
                memoryless: false,
            });
            self.table.import(
                id,
                crate::gfx::images::ImageEntry {
                    whole: view,
                    levels: Vec::new(),
                    layers: Vec::new(),
                    extent,
                    mip_levels: 1,
                },
            );
            self.screenshot = Some(Screenshot::Drawn {
                view,
                extent,
                format,
            });
        }

        // Every list a frame draws is an ordering over one shared `RenderItem`
        // array, so any non-empty list carries the whole of it.
        let items = [draws, transparent, refractive]
            .into_iter()
            .map(|list| list.items)
            .max_by_key(|items| items.len())
            .unwrap_or(&[]);

        // The matrices themselves, brought up to date in place: only the rows
        // whose object actually moved are written, and the copy that carries
        // them is the `object_rows` node's to record.
        {
            let skin = &self.skin;
            self.instances
                .sync(&self.device, items, |mesh| skin.offset(mesh));
        }
        {
            let mut encoder = commands.encoder(&self.device);
            if let Some(ui) = ui {
                self.ui
                    .prepare(&self.device, &mut encoder, ui, &self.textures);
            }
        }

        // After the rows are named and before anything records: the traced
        // scene is this frame's objects, and the two build passes record what
        // is decided here.
        if self.frame.ids.ray.is_some()
            && let Some(raytrace) = self.raytrace.as_mut()
        {
            profile_scope!("ray scene");
            raytrace.begin_frame(
                &self.device,
                &self.ray_settings,
                draws,
                &self.meshes,
                &self.materials,
                lighting,
                camera.position,
                view.unjittered_view_proj,
            );
        }
        if let (Some(ids), Some(raytrace)) = (self.frame.ids.path, self.raytrace.as_mut()) {
            let extent = self.backend.extent();
            // The froxel fog's medium, whether or not it is marched: the
            // analytic tail draws the same air where it is not.
            let air = if fog.density > 0.0 {
                [
                    fog.density,
                    fog.height_falloff,
                    fog.height,
                    fog.anisotropy.clamp(-0.95, 0.95),
                    fog.albedo.x,
                    fog.albedo.y,
                    fog.albedo.z,
                    0.0,
                ]
            } else {
                [0.0; 8]
            };
            let sum = raytrace.begin_path(
                &self.device,
                extent,
                camera.position,
                view.unjittered_view_proj,
                air,
                &self.textures,
                self.prepass.material_sampler(),
            );
            self.table.import(
                ids.sum,
                crate::gfx::images::ImageEntry {
                    whole: sum,
                    levels: Vec::new(),
                    layers: Vec::new(),
                    extent,
                    mip_levels: 1,
                },
            );
        }
        // Beside the traced scene and for the same reason: the four passes
        // record what is decided here, and every pass that lights a surface
        // binds what it leaves.
        {
            let ambient = lighting.ambient_color * lighting.ambient_nits;
            self.gi.begin_frame(
                &self.device,
                &self.gi_settings,
                self.frame.ids.gi.is_some(),
                self.frame.ids.gather.is_some(),
                camera.position,
                self.environment.irradiance(ambient, environment),
                environment.yaw,
            );
        }
        // The final gather beside them, and for the same reason.
        {
            let gather = self.frame.ids.gather;
            let accumulations = self.gi.gather.begin_frame(
                &self.device,
                &self.gi_settings,
                gather.map(|_| self.gi_settings.gather_resolution.shift()),
                &view,
                camera.position,
                render,
            );
            if let (Some(ids), Some((views, extent))) = (gather, accumulations) {
                for (id, view) in [(ids.history, views[0]), (ids.accumulated, views[1])] {
                    self.table.import(
                        id,
                        crate::gfx::images::ImageEntry {
                            whole: view,
                            levels: Vec::new(),
                            layers: Vec::new(),
                            extent,
                            mip_levels: 1,
                        },
                    );
                }
                self.gi.gather.prepare(
                    &self.device,
                    &self.textures,
                    self.prepass.material_sampler(),
                );
            }
        }
        if let (Some(ids), Some(([irradiance, distance, bounce, outlier], extent))) =
            (self.frame.ids.gi, self.gi.atlases())
        {
            for (id, view) in [
                (ids.irradiance, irradiance),
                (ids.distance, distance),
                (ids.bounce, bounce),
                (ids.outlier, outlier),
            ] {
                self.table.import(
                    id,
                    crate::gfx::images::ImageEntry {
                        whole: view,
                        levels: Vec::new(),
                        layers: Vec::new(),
                        extent,
                        mip_levels: 1,
                    },
                );
            }
            self.gi.prepare(
                &self.device,
                &self.textures,
                self.prepass.material_sampler(),
            );
            self.fog.prepare(
                &self.device,
                &self.textures,
                self.prepass.material_sampler(),
            );
        }
        if self.frame.ids.ssr.is_some_and(|ids| ids.traced) {
            self.ssr.prepare_traced(
                &self.device,
                &self.textures,
                self.prepass.material_sampler(),
            );
        }

        // The blended queues' draw orders, as row numbers into those rows. Still
        // per frame, because the orders are: what the camera can see is a
        // different answer every frame even when nothing moved. The opaque
        // queue's are the cull dispatch's to write.
        let objects = self
            .instances
            .upload_lists(&self.device, transparent, refractive);
        let object_rows = self.instances.rows();

        // The views the compute path culls against, in the numbering `cull.rs`
        // documents: the camera, then each caster draw of the shadow plan in
        // the plan's order. A shadow view the plan leaves alone offers the
        // dispatch nothing, so it has no block and no number.
        let cull_views: Vec<CullView> = {
            let camera_view = |split| {
                let frustum = Frustum::from_view_projection(view.unjittered_view_proj);
                if split == cull::Split::None {
                    return CullView {
                        volume: CullVolume::Frustum(frustum),
                        casters: crate::gfx::shadow_casters::FLAG_VISIBLE,
                        cutoff: [0.0; 2],
                        channels: crate::scene::ALL_CHANNELS,
                        split,
                    };
                }
                // The near plane fifth, where the cutoff's depth is measured
                // from: see `CullView::cutoff`.
                let p = frustum.planes();
                let mut planes = [glam::Vec4::ZERO; cull::MAX_PLANES];
                planes[..6].copy_from_slice(&[p[0], p[1], p[2], p[3], p[5], p[4]]);
                CullView {
                    volume: CullVolume::Planes(planes, 6),
                    casters: crate::gfx::shadow_casters::FLAG_VISIBLE,
                    cutoff: prepass_cutoff(self.deferred_settings.prepass_size, camera),
                    channels: crate::scene::ALL_CHANNELS,
                    split,
                }
            };
            let halves = self.camera_split == CameraSplit::Halves;
            let mut views = vec![camera_view(if halves {
                cull::Split::Small
            } else {
                cull::Split::None
            })];
            if let Some(shadows) = shadows {
                views.extend(shadows.plan.draws.iter().map(|draw| CullView {
                    volume: match draw.volume {
                        CasterVolume::Frustum(view_proj) => {
                            CullVolume::Frustum(Frustum::from_view_projection(view_proj))
                        }
                        CasterVolume::Sweep { light_view, bounds } => {
                            CullVolume::Sweep { light_view, bounds }
                        }
                        CasterVolume::Hull(planes, count) => CullVolume::Planes(planes, count),
                    },
                    casters: draw.casters.mask(),
                    cutoff: draw.cutoff,
                    channels: shadows.views.views[draw.view].channels,
                    split: cull::Split::None,
                }));
            }
            if halves {
                views.push(camera_view(cull::Split::Large));
            }
            views
        };
        let cull_frame = {
            let meshes = &self.meshes;
            let materials = &self.materials;
            let surfaces = &self.surfaces;
            let casters = &self.shadow_casters;
            let deferred = self.deferred();
            self.cull.prepare(
                &self.device,
                draws,
                |mesh| {
                    meshes
                        .get(mesh as usize)
                        .map(|mesh| (mesh.span, mesh.bounds))
                },
                |material| {
                    let built_in = materials
                        .get(material as usize)
                        .map_or(cull::Variant::STANDARD, |gpu| {
                            gpu.built_in_variant(deferred)
                        });
                    surfaces.variant(material, built_in, deferred)
                },
                |row| casters.flags(row),
                cull_views.len() as u32,
            )
        };

        // One set per pipeline layout per frame, rather than one per pass. The
        // buffer is a fresh subbuffer each frame so none of these can be cached
        // across frames, but every cascade binds the same buffer through the
        // same layout — so the shadow set is built once here instead of once per
        // cascade, which is where the duplication actually was. They are kept
        // separate rather than shared because set compatibility is a property of
        // the layout each pipeline declares, not of the buffer written into it.
        // The *opaque* passes index through the buffer the dispatch wrote; the
        // blended and refractive queues are CPU-culled and keep the host-written
        // one, which is why the graph names the two apart. See `blended_index`
        // in `frame::declare`.
        let opaque_indices = self.cull.indices();
        let forward_object_set =
            self.forward
                .build_object_set(&self.device, object_rows, opaque_indices);
        // One block for the whole frame, bound by the forward pass's set 0 and
        // the prepass's alike. See `ForwardPass::upload_decals`.
        let decal_block = self.forward.upload_decals(&self.device, decals);
        let shadow_rects =
            shadows.and_then(|shadows| self.shadow.upload_rects(&self.device, shadows.plan));
        let caster_sets = shadows.is_some().then(|| shadow::CasterSets {
            objects: self
                .shadow
                .build_object_set(&self.device, object_rows, opaque_indices),
            materials: shadow_material_set,
            textures: shadow_texture_set,
        });
        let prepass_object_set = self.frame.ids.prepass.map(|_| {
            self.prepass.build_object_set(
                &self.device,
                object_rows,
                opaque_indices,
                self.skin.previous_buffer(),
            )
        });

        // Uploaded once even though the prepass and the SSAO resolve both read
        // it — which is what the shared `object_transforms` declaration in
        // `frame::declare` records.
        let frame_uniforms = self
            .frame
            .ids
            .prepass
            .map(|_| self.prepass.begin_frame(&self.device, &view, surface_time));
        // The AO extent rather than the frame's: the noise tiles per AO texel,
        // so a half-res target that scaled the pattern by the window would
        // stretch the rotation across two pixels and band the result.
        let ssao_uniforms = self.frame.ids.ssao.map(|ids| {
            self.ssao.begin_frame(
                &self.device,
                self.table.extent(ids.raw_ao),
                frame_uniforms.expect("SSAO reads the geometry prepass"),
            )
        });
        // The frame's view matrix rather than the camera's, for the reason every
        // rasterising pass takes its matrices from `FrameView`: the depth this
        // marches was written under that projection's jitter.
        let contact_shadow_uniforms = self.frame.ids.contact_shadows.map(|_| {
            self.contact_shadows.begin_frame(
                &self.device,
                contact_shadows,
                &view,
                lighting.sun.direction_to_light(),
                frame_uniforms.expect("contact shadows read the geometry prepass"),
                match (self.config.smaa, self.config.smaa_temporal) {
                    (_, true) => Some(2),
                    (true, false) => Some(1),
                    (false, false) => None,
                },
            )
        });

        // With SSAO off the graph has no AO node, so the forward pass samples a
        // 1x1 white view instead: "no occlusion" with no second shader path.
        let ao_view = match self.frame.ids.ssao {
            Some(ids) => self.table.texture(ids.ao),
            None => self.ssao.white_view(),
        };

        // And again for the contact-shadow mask: with the march off there is no
        // node to read, so the forward pass samples a 1x1 white view and every
        // pixel reports "lit".
        let contact_shadow_view = match self.frame.ids.contact_shadows {
            Some(id) => self.table.texture(id),
            None => self.contact_shadows.lit_view(),
        };

        // Same trick for shadows: with nothing casting there is no atlas to
        // read, so the forward pass samples a 1x1 depth texture of 1.0 and every
        // comparison reports "lit".
        let atlas_view = match self.frame.ids.shadow_atlas {
            Some(id) => self.table.texture(id),
            None => self.shadow.lit_atlas_view(),
        };

        // What everything past shading composites: whichever image the optical
        // chain left the frame's colour in. `declare` already decided that, and
        // every pass in the chain recorded what it was handed, so nothing here
        // re-derives an order.
        let scene_color = self.texture_of(self.frame.ids.scene_color);
        let metered_color = self.texture_of(self.frame.ids.metered_color);

        // Against the unjittered projection: the bins are conservative by far
        // more than a subpixel, and the lookup reads `gl_FragCoord`, which the
        // jitter does not move.
        {
            profile_scope!("light clusters");
            let extent = self.backend.extent();
            let aspect = extent[0] as f32 / extent[1].max(1) as f32;
            self.light_clusters.bin(
                lighting,
                camera.view(),
                camera.projection(aspect),
                camera.near,
                camera.far,
            );
        }
        if self.frame.ids.gbuffer.is_some() {
            profile_scope!("light volumes");
            let extent = self.backend.extent();
            let aspect = extent[0] as f32 / extent[1].max(1) as f32;
            self.light_volumes.plan(
                lighting,
                camera.view(),
                camera.projection(aspect),
                camera.near,
                camera.far,
                |kind, index| {
                    shadows.is_some_and(|shadows| shadows.views.caster(kind, index).is_some())
                },
            );
        }

        // Built before the walk rather than inside the forward pass's body,
        // because two passes bind these five: the forward pass and the
        // transparency accumulation, which draws through the same pipeline
        // layout. Which of them the compiler scheduled first is not something
        // either may depend on.
        let forward_sets = self.forward.begin_frame(
            self,
            &self.device,
            lighting,
            camera,
            render,
            ao_view,
            contact_shadow_view,
            atlas_view,
            self.environment.specular_view(),
            self.environment.sampler(),
            shadows,
            material_set,
            texture_set,
            forward_object_set,
            decal_block,
            environment,
            // The same allocation both fog dispatches bind, and the same
            // stand-in volume when they did not run: one description of the
            // medium, three places that read it.
            self.fog.uniforms(),
            self.fog
                .volume_or_fallback(self.frame.ids.fog.map(|ids| self.table.texture(ids.volume))),
            self.fog.sampler(),
            self.gi.views(),
            match self.frame.ids.gather {
                Some(ids) => self.table.texture(ids.irradiance),
                None => self.gi.gather.stand_in(),
            },
            surface_time,
        );

        // The whole frame, in the order the compiler derived. Nothing below
        // decides what runs next, what an image's layout is, or what has to
        // finish before what — a pass that needs a different place in the frame
        // gets there by changing its declarations, not by being moved here.
        let (swapchain_view, swapchain_id) = match &self.backend {
            Backend::Vulkan(vk) => {
                let view = vk.swapchain.image_views[image_index as usize].clone();
                let id = self.device.vulkan().import_view(view.clone());
                (Some(view), id)
            }
            #[cfg(target_os = "macos")]
            Backend::Metal(mtl) => (None, mtl.target),
        };
        // One query pair per timed pass, reserved here rather than as each pass
        // records: taking a pair mutates the frame's slot, and a pass may be
        // recording on a worker.
        let tokens: Vec<Option<timestamps::PassToken>> = match timestamps.as_mut() {
            Some(timestamps) => self
                .frame
                .graph
                .order()
                .iter()
                .map(|pass| timestamps.reserve(self.frame.graph.pass_name(*pass)))
                .collect(),
            None => vec![None; self.frame.graph.order().len()],
        };

        // The blended queues index through the host-written list, not the one
        // the dispatch wrote for the opaque ones.
        let blended_sets = forward_sets.with_object_set(self.forward.build_object_set(
            &self.device,
            object_rows,
            objects.indices,
        ));

        let basepass_frame_set = self.frame.ids.gbuffer.and(frame_uniforms).map(|frame| {
            if self.config.deferred_msaa {
                self.gbuffer_msaa.as_ref()
            } else {
                self.gbuffer.as_ref()
            }
            .expect("a deferred frame builds its basepass")
            .frame_set(&self.device, frame, decal_block)
        });
        let record = FrameRecord {
            vk: match &self.backend {
                Backend::Vulkan(vk) => Some(VkFrame {
                    ctx: &vk.ctx,
                    images: &vk.images,
                    swapchain_view: swapchain_view
                        .clone()
                        .expect("a Vulkan frame has a swapchain image"),
                    timestamps: timestamps.as_ref(),
                    tokens: &tokens,
                }),
                #[cfg(target_os = "macos")]
                Backend::Metal(_) => None,
            },
            device: &self.device,
            meshes: &self.meshes,
            frame: &self.frame,
            table: &self.table,
            skin: &self.skin,
            instances: &self.instances,
            swapchain_id,
            render_extent: render,
            output_extent: extents.output,
            bloom: &self.bloom,
            contact_shadows: &self.contact_shadows,
            dof: &self.dof,
            environment: &self.environment,
            exposure: &self.exposure,
            fog: &self.fog,
            forward: &self.forward,
            hdr: &self.hdr,
            line: &self.line,
            gizmo: &self.gizmo,
            outline: &self.outline,
            wireframe: &self.wireframe,
            ui: &self.ui,
            ui_frame: ui,
            motion_blur: &self.motion_blur,
            oit: &self.oit,
            prepass: &self.prepass,
            gbuffer: if self.config.deferred_msaa {
                self.gbuffer_msaa.as_ref()
            } else {
                self.gbuffer.as_ref()
            },
            deferred_edges_view: self.deferred_edges_view,
            deferred: self.deferred.as_ref(),
            smaa: self.smaa.as_ref(),
            smaa_view: self.smaa_view,
            light_volumes: &self.light_volumes.volumes,
            deferred_sun: sun,
            refraction: &self.refraction,
            shadow: &self.shadow,
            ssao: &self.ssao,
            ssr: &self.ssr,
            raytrace: self.raytrace.as_ref(),
            ray_frame: self
                .raytrace
                .as_ref()
                .filter(|_| self.frame.ids.ray.is_some())
                .map(|pass| raytrace::RayFrame {
                    pass,
                    lights: forward_sets.lights(),
                    materials,
                    environment: self.environment.specular_view(),
                    environment_sampler: self.environment.sampler(),
                    gi: self.gi.views(),
                }),
            gi: &self.gi,
            subsurface: &self.subsurface,
            taa: &self.taa,
            view,
            upscaler: &self.upscaler,
            upscale,
            env: environment,
            draws,
            transparent,
            refractive,
            shadows,
            objects,
            cull: &self.cull,
            object_rows,
            cull_frame,
            cull_views: &cull_views,
            camera_split: self.camera_split,
            occlusion_test: self.occlusion.test(occlusion_live),
            occlusion: &self.occlusion,
            caster_sets,
            shadow_rects,
            blended_sets,
            forward_sets,
            frame_uniforms,
            ssao_uniforms,
            contact_shadow_uniforms,
            prepass_object_set,
            prepass_material_set,
            prepass_texture_set,
            basepass_frame_set,
            decal_block,
            decals,
            scene_color,
            metered_color,
            shadow_atlas_view: atlas_view,
            debug_lines,
            gizmo_strokes: overlay.map_or(&[], |frame| frame.gizmo.as_slice()),
            outline_items: overlay.map_or(&[], |frame| frame.outline.as_slice()),
            material_preview: self.material_preview.as_ref(),
            preview_frame,
            surfaces: surface::Surfaces {
                shaders: &self.surfaces,
                frame: surface_frame,
            },
        };

        #[cfg_attr(
            not(target_os = "macos"),
            allow(clippy::infallible_destructuring_match)
        )]
        let mut builder = match commands {
            Commands::Vulkan(builder) => builder,
            #[cfg(target_os = "macos")]
            Commands::Metal(mut state) => {
                let drawable;
                {
                    let mut encoder = Encoder::Metal(crate::gfx::metal::MtlEncoder::new(
                        self.device.metal(),
                        &mut state,
                    ));
                    let window = self.backend.metal_window();
                    let frame =
                        window.map(|window| window.frame(self.device.metal(), swapchain_id));
                    let target = || frame.as_ref().map_or(swapchain_id, |frame| frame.target());
                    record.walk(&mut encoder, &target);
                    drawable = frame.and_then(|frame| frame.into_drawable());
                }
                drop(recording);
                match self.backend.metal_window() {
                    Some(_) => {
                        let timing = state.take_timing();
                        let command_buffer = state.finish(drawable);
                        if let Backend::Metal(mtl) = &mut self.backend {
                            if let Some(timing) = timing {
                                mtl.timed(timing, command_buffer.clone());
                            }
                            mtl.submitted(self.frame_index, command_buffer);
                        }
                    }
                    // Offscreen, so the frame is waited for rather than presented.
                    None => {
                        let timing = state.take_timing();
                        let (seconds, command_buffer) = state.finish_blocking();
                        if let Backend::Metal(mtl) = &mut self.backend {
                            if let Some(timing) = timing {
                                mtl.timed(timing, command_buffer);
                            }
                            mtl.gpu_ms = (seconds * 1.0e3) as f32;
                        }
                    }
                }
                return;
            }
        };

        let swapchain_view = swapchain_view.expect("a Vulkan frame has a swapchain image");

        // One command buffer per compiled segment, each bound for the queue the
        // schedule put it on. One segment — the whole frame on the graphics
        // queue — is what a device with a single queue always gets, and is
        // recorded and submitted exactly as it was before the split existed.
        let ranges: Vec<(GraphQueue, Range<usize>)> = self
            .frame
            .graph
            .segments()
            .iter()
            .map(|segment| (segment.queue, segment.passes.clone()))
            .collect();

        let mut recorded: Vec<(GraphQueue, CommandBuffer, record::KeepAlive)> =
            Vec::with_capacity(ranges.len());
        for (index, (queue, range)) in ranges.iter().enumerate() {
            if index > 0 {
                let mut next =
                    Recorder::for_family(&self.backend.vk().ctx, self.queue_family(*queue));
                if let Some(timestamps) = timestamps.as_ref() {
                    timestamps.seam(&mut builder, &mut next, index);
                }
                let (commands, keep) = std::mem::replace(&mut builder, next).end();
                recorded.push((ranges[index - 1].0, commands, keep));
            }
            // Only the graphics head is worth spreading over the pool: the
            // compute tail is a handful of commands per dispatch, and a
            // secondary would have to come from the other family's pool to say
            // so. See `FrameRecord::cost`, which scores every dispatch zero.
            record.record_segment(&mut builder, range.clone(), *queue == GraphQueue::Graphics);
        }

        // Leave every import in the layout its owner expects — for the
        // swapchain image, the `PresentSrc` the presentation engine requires.
        // In the last segment, because that is where the frame ends.
        builder.barriers(&self.frame.graph, self.frame.graph.final_barriers(), |id| {
            self.barrier_image(id, &swapchain_view)
        });

        if let Some(timestamps) = timestamps.as_mut() {
            timestamps.end_frame(&mut builder);
        }
        if timestamps.is_some() {
            self.backend.vk_mut().timestamps = timestamps;
        }

        let (commands, keep) = builder.end();
        recorded.push((
            ranges
                .last()
                .expect("a compiled frame has at least one segment")
                .0,
            commands,
            keep,
        ));
        drop(recording);

        let submitting = crate::profile::scope("submit");

        // Cloned out of `self` because the submission below takes `&mut self`
        // to present, and a closure holding a field borrow across that would
        // not compile.
        let device = self.backend.vk().ctx.device.clone();
        let semaphore = move || {
            Arc::new(
                Semaphore::from_pool(device.clone()).expect("failed to create a frame semaphore"),
            )
        };

        let mut recorded = recorded;
        if recorded.len() == 1 {
            // One queue, one submission, and the frame presented before this
            // call returns — what every device without a compute-only family
            // does, and what every device did before there was a split.
            let (_, command_buffer, keep) = recorded.pop().expect("checked non-empty");

            // One signal per waiter: a binary semaphore's signal may be waited
            // exactly once, so the present and the next frame cannot share one.
            let render_finished = self
                .backend
                .vk()
                .swapchain
                .swapchain
                .is_some()
                .then(&semaphore);
            let chain = semaphore();

            let mut waits = upload_waits;
            if let Some(acquired) = acquire_semaphore {
                // The acquired image is only written by the passes that render
                // into it, and the earliest of those is the tonemap's colour
                // write. Waiting at colour-attachment output rather than
                // top-of-pipe lets every shadow, prepass, lighting and post
                // dispatch in the frame run while the presentation engine still
                // owns the image.
                waits.push((
                    acquired,
                    ash::vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                ));
            }
            if let Some(previous) = self.backend.vk_mut().frame_chain.take() {
                // What the old `GpuFuture` chain did, and for the same reason:
                // one set of graph images means this frame writes what the last
                // one is still reading. The dependency is on the GPU, so the CPU
                // does not wait for it.
                waits.push((previous, ash::vk::PipelineStageFlags::ALL_COMMANDS));
            }

            let signals: Vec<_> = render_finished
                .clone()
                .into_iter()
                .chain(Some(chain.clone()))
                .collect();

            let in_flight = record::submit_frame(
                &self.backend.vk().ctx,
                &self.backend.vk().ctx.queue.clone(),
                command_buffer,
                keep,
                &waits,
                &signals,
            );
            self.backend.vk_mut().frame_chain = Some(chain);
            self.backend.vk_mut().in_flight.push(in_flight);
            self.finish_frame(render_finished, image_index);
            drop(submitting);
            return;
        }

        // Split. Three submissions, in the one order that lets the compute tail
        // overlap anything: this frame's head first, so it is ahead of the
        // *previous* frame's trailing segment on the graphics queue and does not
        // inherit its wait; that trailing segment second; and this frame's
        // compute tail last, which is now free to run beside whatever the
        // graphics queue does next.
        let tail = recorded.pop().expect("a split frame has three segments");
        let compute = recorded.pop().expect("a split frame has three segments");
        let (_, head_commands, head_keep) =
            recorded.pop().expect("a split frame has three segments");

        // 1. The graphics head. It waits only for the frame that last used this
        //    frame's set of graph images to have finished with them — two frames
        //    back, whose trailing segment signalled this. Named explicitly
        //    rather than left to the queue's submission order, which Vulkan does
        //    not guarantee is execution order.
        let head_done = semaphore();
        let mut head_waits = upload_waits;
        if let Some(gate) = self.backend.vk_mut().head_gate.take() {
            head_waits.push((gate, ash::vk::PipelineStageFlags::ALL_COMMANDS));
        }
        let mut in_flight = record::submit_frame(
            &self.backend.vk().ctx,
            &self.backend.vk().ctx.queue.clone(),
            head_commands,
            head_keep,
            &head_waits,
            std::slice::from_ref(&head_done),
        );

        // 2. The previous frame's trailing segment, behind this frame's head.
        //    Its compute tail has had a whole frame to run.
        let (previous_tail_done, next_head_gate) = match self.backend.vk_mut().pending.take() {
            Some(pending) => {
                let render_finished = self
                    .backend
                    .vk()
                    .swapchain
                    .swapchain
                    .is_some()
                    .then(&semaphore);
                // Two, not one: a binary semaphore's signal may be waited
                // exactly once, and this segment has two waiters — this frame's
                // compute tail, and the head of the frame after it.
                let done = semaphore();
                let gate = semaphore();
                let mut waits = vec![(
                    pending.compute_done,
                    ash::vk::PipelineStageFlags::ALL_COMMANDS,
                )];
                if let Some(acquired) = pending.acquire {
                    waits.push((
                        acquired,
                        ash::vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    ));
                }
                let signals: Vec<_> = render_finished
                    .clone()
                    .into_iter()
                    .chain([done.clone(), gate.clone()])
                    .collect();
                in_flight = in_flight.and(record::submit_frame(
                    &self.backend.vk().ctx,
                    &self.backend.vk().ctx.queue.clone(),
                    pending.command_buffer,
                    pending.keep,
                    &waits,
                    &signals,
                ));
                self.finish_frame(render_finished, pending.image_index);
                (Some(done), Some(gate))
            }
            None => (None, None),
        };

        // 3. The compute tail. Behind this frame's head, and behind the previous
        //    frame's trailing segment — which is not the graphics queue leaking
        //    back in, but the one resource the two really do share: the exposure
        //    the metering dispatch overwrites is the exposure the previous
        //    frame's tonemap reads. It costs nothing, because that segment runs
        //    immediately after the compute work this one already follows.
        let compute_done = semaphore();
        let mut compute_waits = vec![(head_done, ash::vk::PipelineStageFlags::ALL_COMMANDS)];
        if let Some(previous) = previous_tail_done {
            compute_waits.push((previous, ash::vk::PipelineStageFlags::ALL_COMMANDS));
        }
        let (_, compute_commands, compute_keep) = compute;
        in_flight = in_flight.and(record::submit_frame(
            &self.backend.vk().ctx,
            &self.queue_of(GraphQueue::AsyncCompute).clone(),
            compute_commands,
            compute_keep,
            &compute_waits,
            std::slice::from_ref(&compute_done),
        ));
        self.backend.vk_mut().in_flight.push(in_flight);

        // What the *next* frame's head waits on: this call submitted the frame
        // two back's last work, so its completion is when this frame's images
        // become the next-but-one frame's to write.
        self.backend.vk_mut().head_gate = next_head_gate;

        let (_, tail_commands, tail_keep) = tail;
        self.backend.vk_mut().pending = Some(PendingTail {
            command_buffer: tail_commands,
            keep: tail_keep,
            compute_done,
            acquire: acquire_semaphore,
            image_index,
        });

        drop(submitting);
    }
}

/// The passes that own a built-in pipeline a surface shader twins, borrowed
/// apart from the shaders themselves so a twin can be built while they change.
/// A macro rather than a method because a method would borrow all of `self`.
macro_rules! twin_passes {
    ($renderer:expr) => {
        TwinPasses {
            device: &$renderer.device,
            forward: &$renderer.forward,
            prepass: &$renderer.prepass,
            gbuffer: $renderer.gbuffer.as_ref(),
            gbuffer_msaa: $renderer.gbuffer_msaa.as_ref(),
            oit: &$renderer.oit,
            refraction: &$renderer.refraction,
        }
    };
}
use twin_passes;

struct TwinPasses<'a> {
    device: &'a Device,
    forward: &'a ForwardPass,
    prepass: &'a GeometryPrepass,
    gbuffer: Option<&'a gbuffer::GbufferPass>,
    gbuffer_msaa: Option<&'a gbuffer::GbufferPass>,
    oit: &'a OitPass,
    refraction: &'a RefractionPass,
}

impl TwinPasses<'_> {
    fn basepass(&self, msaa: bool) -> Result<&gbuffer::GbufferPass, String> {
        if msaa {
            self.gbuffer_msaa
        } else {
            self.gbuffer
        }
        .ok_or_else(|| {
            "the basepass is not built: no frame has been deferred at its samples".to_string()
        })
    }

    /// Ask the pass that owns `twin`'s built-in pipeline to build it with
    /// `fragment`.
    fn build(
        &self,
        twin: surface::Twin,
        fragment: crate::gfx::rhi::ShaderModuleId,
    ) -> Result<crate::gfx::rhi::PipelineId, String> {
        use surface::Twin;
        match twin {
            Twin::Forward {
                msaa,
                subsurface,
                masked,
            } => self
                .forward
                .build_twin(self.device, msaa, subsurface, masked, fragment),
            Twin::Prepass { masked } => self.prepass.build_twin(self.device, masked, fragment),
            // A twin is asked for only in a frame shaped like it, and a
            // deferred frame builds the pass first.
            Twin::Basepass {
                masked,
                msaa,
                flagged,
                second_normal,
            } => self.basepass(msaa)?.build_twin(
                self.device,
                masked,
                false,
                flagged,
                second_normal,
                fragment,
            ),
            Twin::Prepassed {
                msaa,
                flagged,
                second_normal,
            } => self.basepass(msaa)?.build_twin(
                self.device,
                false,
                true,
                flagged,
                second_normal,
                fragment,
            ),
            Twin::Transparency => self.oit.build_twin(self.device, fragment),
            Twin::Refraction => self.refraction.build_twin(self.device, fragment),
            Twin::MaterialPreview { masked } => {
                material_preview::build_twin(self.device, self.forward, masked, fragment)
            }
        }
    }
}

/// Everything one frame records from, in a shape a worker can hold.
///
/// The passes' own state, the compiled schedule, and what this frame resolved
/// before recording opened: the jittered view, the draw orders, the descriptor
/// sets built once and bound by several passes. All of it shared — the pass
/// bodies record through `&self`, which is what lets a run of them go to a
/// worker while the main thread records another.
///
/// Not a `&VulkanRenderer` for the reason [`PassCtx`] is not: the renderer owns
/// the frames in flight, which may not cross a thread. What is here is the
/// subset that may.
/// What only the Vulkan executor reads: the context its command buffers come
/// from, the images' views for barriers, and the timestamp queries.
struct VkFrame<'a> {
    ctx: &'a VkContext,
    images: &'a GraphImages,
    swapchain_view: Arc<ImageView>,
    /// `None` when the device cannot time passes, or when profiling is off. The
    /// pairs in `tokens` were reserved before any of this recorded.
    timestamps: Option<&'a GpuTimestamps>,
    /// One entry per slot in the compiled order, `None` for a pass this frame
    /// does not time.
    tokens: &'a [Option<timestamps::PassToken>],
}

struct FrameRecord<'a> {
    /// `None` on a backend that is not Vulkan.
    vk: Option<VkFrame<'a>>,
    device: &'a Device,
    meshes: &'a [GpuMesh],
    frame: &'a Frame,
    table: &'a ImageTable,
    /// The same image as the device names it, which is what a pass binds.
    swapchain_id: TextureViewId,
    /// What the scene's passes are drawn at, up to the temporal resolve.
    render_extent: [u32; 2],
    /// What the resolve and every pass after it are drawn at.
    output_extent: [u32; 2],
    bloom: &'a BloomPass,
    contact_shadows: &'a ContactShadowPass,
    dof: &'a DofPass,
    environment: &'a EnvironmentPass,
    exposure: &'a ExposurePass,
    fog: &'a FogPass,
    forward: &'a ForwardPass,
    hdr: &'a HdrPass,
    line: &'a LinePass,
    gizmo: &'a GizmoPass,
    outline: &'a OutlinePass,
    wireframe: &'a wireframe::WireframePass,
    ui: &'a UiPass,
    ui_frame: Option<UiFrame<'a>>,
    motion_blur: &'a MotionBlurPass,
    oit: &'a OitPass,
    prepass: &'a GeometryPrepass,
    /// Built once a frame has taken the deferred path, at this frame's
    /// sample count.
    gbuffer: Option<&'a gbuffer::GbufferPass>,
    /// Whether the composite paints a two-sample frame's edges.
    deferred_edges_view: bool,
    deferred: Option<&'a deferred::DeferredPass>,
    smaa: Option<&'a smaa::SmaaPass>,
    smaa_view: SmaaView,
    /// This frame's planned volumes, in a deferred frame.
    light_volumes: &'a [crate::gfx::light_volumes::LightVolume],
    /// How a deferred frame lights the sun.
    deferred_sun: deferred::SunDraw,
    refraction: &'a RefractionPass,
    shadow: &'a ShadowPass,
    ssao: &'a SsaoPass,
    ssr: &'a SsrPass,
    raytrace: Option<&'a raytrace::RayTracePass>,
    /// What a pass that shades a ray's hits binds, in a frame that traces.
    ray_frame: Option<raytrace::RayFrame<'a>>,
    gi: &'a gi::GiPass,
    subsurface: &'a SubsurfacePass,
    taa: &'a TaaPass,
    view: taa::FrameView,
    upscaler: &'a upscaler::VendorUpscaler,
    upscale: upscaler::FrameInputs,
    /// The environment *settings*; `environment` above is the pass that draws
    /// them.
    env: &'a EnvironmentSettings,
    draws: DrawList<'a>,
    transparent: DrawList<'a>,
    refractive: DrawList<'a>,
    shadows: Option<ShadowFrame<'a>>,
    objects: instances::InstanceLists,
    cull: &'a CullPass,
    skin: &'a skin::SkinPass,
    /// Whose copy the `object_rows` node records.
    instances: &'a instances::InstanceStore,
    /// The persistent object rows, which the cull dispatch reads for the model
    /// matrix that turns a batch's object-space box into a world one.
    object_rows: BufferId,
    /// The batch table this frame was prepared with, which every opaque
    /// geometry pass draws its indirect commands through.
    cull_frame: cull::CullFrame,
    cull_views: &'a [CullView],
    camera_split: CameraSplit,
    /// The previous frame's pyramid, and whether the cull may conclude anything
    /// from it. Assembled here rather than reached for through `self` because
    /// what the cull binds when the frame does not test is a fallback the pass
    /// owns — see [`occlusion::OcclusionTest`].
    occlusion_test: occlusion::OcclusionTest,
    occlusion: &'a OcclusionPass,
    caster_sets: Option<shadow::CasterSets>,
    shadow_rects: Option<shadow::ShadowRects>,
    forward_sets: forward::ForwardSets,
    /// The same sets with the blended queues' own instance buffer bound.
    blended_sets: forward::ForwardSets,
    frame_uniforms: Option<BufferId>,
    ssao_uniforms: Option<ssao::SsaoUniforms>,
    contact_shadow_uniforms: Option<contact_shadows::ContactShadowUniforms>,
    prepass_object_set: Option<BindGroupId>,
    prepass_material_set: BindGroupId,
    prepass_texture_set: BindGroupId,
    /// Set 0 of the deferred depth prepass and both basepass nodes, in a
    /// deferred frame (`GbufferPass::frame_set`).
    basepass_frame_set: Option<BindGroupId>,
    decal_block: BufferId,
    /// What `decal_block` holds, for the deferred path's draw of each.
    decals: &'a [DecalInstance],
    scene_color: TextureViewId,
    /// What the exposure is metered from. See `FrameIds::metered_color`.
    metered_color: TextureViewId,
    shadow_atlas_view: TextureViewId,
    debug_lines: &'a [DebugLine],
    gizmo_strokes: &'a [GizmoVertex],
    outline_items: &'a [OutlineItem],
    material_preview: Option<&'a material_preview::MaterialPreviewPass>,
    preview_frame: Option<material_preview::PreviewFrame>,
    /// The twins and parameters of every loaded surface shader, for the passes
    /// that draw a material through one.
    surfaces: surface::Surfaces<'a>,
}

/// The material a view wants shown, resolved against this frame's light.
struct PreviewRequest {
    subject: material_preview::Subject,
    lighting: forward::PreviewLighting,
    exposure: f32,
    curve: ToneCurve,
}

impl PreviewRequest {
    fn key(&self, generation: u64) -> material_preview::Key<'_> {
        material_preview::Key {
            material: self.subject.material,
            orbit: self.subject.orbit,
            curve: self.curve,
            generation,
            lighting: self.lighting.bytes(),
        }
    }
}

/// A frame's trailing graphics segment, held back a frame on purpose.
///
/// The tonemap is a draw, so it belongs on the graphics queue, and it is the
/// last thing the frame does. A queue is consumed in order, so submitting it in
/// its own frame would put a wait for the compute tail *in front of* the next
/// frame's head — and that head is the work the split exists to run early. Held
/// here instead and submitted at the start of the next frame, behind that head,
/// which is the one order in which both can be true.
///
/// What it costs is a frame of latency.
struct PendingTail {
    command_buffer: vulkano::command_buffer::CommandBuffer,
    keep: record::KeepAlive,
    /// Signalled by the compute segment this waits on.
    compute_done: Arc<Semaphore>,
    /// The acquire for the image the tonemap writes, waited at colour-attachment
    /// output for the reason the unsplit path waits it there.
    acquire: Option<Arc<Semaphore>>,
    image_index: u32,
}

/// Refuse a device that cannot draw what the cull dispatch writes.
///
/// Opaque geometry is culled on the GPU and nowhere else: every view's batches
/// are one multi-draw, and a batch finds its instances through the
/// `firstInstance` the dispatch wrote into its command. A device without both
/// has no path that draws the opaque queue, so it is told so at startup rather
/// than drawing nothing. See [`VkContext::multi_draw`].
fn require_gpu_culling(ctx: &VkContext) {
    assert!(
        ctx.multi_draw,
        "this device has no multi-draw indirect with a per-draw first instance \
         (`multiDrawIndirect` and `drawIndirectFirstInstance`), which drawing the \
         GPU-culled opaque queue needs"
    );
}

/// How the cull views the camera, which on a deferred frame with a depth
/// prepass is as two halves split by size (`cull::Split`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CameraSplit {
    /// One view and no prepass: a forward frame, or a deferred one where
    /// nothing is large.
    Whole,
    /// One view, all of it large: a size of zero, which has no small half to
    /// cull or to draw.
    Large,
    /// The small half as view 0 and the large after every shadow view, so the
    /// shadow views keep their numbers.
    Halves,
}

impl CameraSplit {
    /// For a deferred frame whose prepass takes what spans `size` of the view
    /// and whatever `marked` says it has marked.
    fn deferred(size: f32, marked: impl FnOnce() -> bool) -> Self {
        if size <= 0.0 {
            CameraSplit::Large
        } else if size.is_finite() || marked() {
            CameraSplit::Halves
        } else {
            CameraSplit::Whole
        }
    }
}

/// A split camera's cutoff for surfaces spanning `size` of the view's height:
/// what that share is in metres at the near plane, and its growth per metre
/// past it.
fn prepass_cutoff(size: f32, camera: &Camera) -> [f32; 2] {
    if !size.is_finite() {
        return [f32::INFINITY, 0.0];
    }
    let per_metre = size * 2.0 * (camera.fov_y * 0.5).tan();
    [per_metre * camera.near, per_metre]
}

/// Whether the cull also drops what the previous frame's depth already covered:
/// whether the visible set it decides is allowed to be *smaller* than the
/// frustum's.
fn read_occlusion_culling() -> bool {
    std::env::var("ORRIN_OCCLUSION").is_ok_and(|value| value.trim() == "1")
}

/// How many sets of the graph's transient images the compiled frame needs.
///
/// One, unless the frame was split — with the split, this frame's compute tail
/// is still running when the next frame's graphics head starts recording into
/// the same declarations, which is the whole overlap and a race on one set.
fn image_slots(graph: &crate::gfx::graph::FrameGraph) -> usize {
    if graph.segments().len() > 1 {
        FRAMES_IN_FLIGHT
    } else {
        1
    }
}

/// How many command buffers one frame's recording is worth splitting into.
///
/// The partition has little left to give beyond this: the punctual shadow atlas
/// alone is around 40% of what a frame costs to record, so it is the floor on
/// the critical path however many workers there are, and every extra group
/// costs a secondary command buffer to begin, end and execute.
const RECORD_GROUPS: usize = 3;

impl FrameRecord<'_> {
    /// Record one of the compiled frame's segments into `builder`, in the order
    /// the compiler derived.
    ///
    /// Serially, or — where the pool has threads to spare — into one secondary
    /// command buffer per contiguous run of passes, executed by `builder` in
    /// that same order. The GPU is handed the same stream either way: a run
    /// carries the barriers the plan puts in front of its own passes, and
    /// nothing about a pass's recording depends on which buffer it lands in.
    ///
    /// A segment rather than the whole frame because a split frame is several
    /// command buffers submitted to different queues — see
    /// `gfx/graph/schedule.rs`. The partition is per segment for the same
    /// reason it is contiguous: the runs are executed in order by one primary,
    /// and there is one primary per segment.
    fn record_segment(&self, builder: &mut Recorder, segment: Range<usize>, parallel: bool) {
        // NGX takes its calls on one thread (`upscaler.rs`), so a run that
        // holds its node is split around it and the node recorded here.
        if parallel
            && self.upscaler.records_on_caller()
            && let Some(slot) = segment.clone().find(|&slot| {
                self.frame.bodies[self.frame.graph.order()[slot].index()] == PassBody::VendorResolve
            })
        {
            self.record_segment(builder, segment.start..slot, true);
            self.record_slot(builder, slot);
            self.record_segment(builder, slot + 1..segment.end, true);
            return;
        }
        let slots = segment.len();
        let groups = threads::count().min(RECORD_GROUPS);
        if !parallel || groups < 2 || slots < 2 {
            for slot in segment {
                self.record_slot(builder, slot);
            }
            return;
        }

        let costs: Vec<u32> = segment.clone().map(|slot| self.cost(slot)).collect();
        let runs = parallel::partition(&costs, groups);
        let recorded = threads::map(&runs, |run| {
            let mut secondary = Recorder::secondary(self.vk().ctx);
            for offset in run.clone() {
                self.record_slot(&mut secondary, segment.start + offset);
            }
            secondary.end()
        });
        for (commands, keep) in recorded {
            builder.execute(commands, keep);
        }
    }

    /// What the pass in `slot` costs to record, near enough to balance the runs
    /// against each other: the draws it will emit.
    ///
    /// Everything not drawing geometry is a handful of commands whatever it
    /// dispatches over, and scores zero — which
    /// [`partition`](parallel::partition) floors at one, so a run of them still
    /// spreads.
    fn cost(&self, slot: usize) -> u32 {
        let pass_id = self.frame.graph.order()[slot];
        match self.frame.bodies[pass_id.index()] {
            // A shadow view records one multi-draw per pipeline variant, which
            // the dispatch filled; its cost does not grow with what it casts.
            PassBody::GeometryPrepass
            | PassBody::DeferredPrepassMotion
            | PassBody::Basepass
            | PassBody::BasepassFlagged
            | PassBody::Forward => self.draws.len() as u32,
            PassBody::OitAccumulate => self.transparent.len() as u32,
            PassBody::RefractionDraw => self.refractive.len() as u32,
            _ => 0,
        }
    }

    /// The second normal the lighting's set binds: the normal in its place
    /// where nothing writes it, a frame with neither decals nor flagged
    /// content, since only the flagged models read it and its format is the
    /// normal's.
    fn second_normal(&self, ids: frame::LitGbuffer) -> ResourceId {
        if self.frame.ids.deferred_decals || self.frame.ids.deferred_flagged {
            ids.dual_normal
        } else {
            ids.normal
        }
    }

    /// What a pass body gets of the renderer besides its own state.
    /// What an opaque geometry pass draws for `view`: the batches the dispatch
    /// culled for it.
    ///
    /// The view numbering is `cull.rs`'s and is stated once here — the camera,
    /// then each shadow view in the plan's order, then a split camera's large
    /// half — because the dispatch wrote its blocks in that order and a pass
    /// reading the wrong one draws another view's visible set without anything
    /// failing.
    fn opaque_draws(&self, view: u32) -> Draws<'_> {
        Draws {
            frame: &self.cull_frame,
            view,
            commands: self.cull.commands(),
        }
    }

    /// The camera's halves, as the deferred prepass and basepass draw them.
    fn basepass_draws(&self) -> gbuffer::BasepassDraws<'_> {
        let camera = Some(self.opaque_draws(0));
        match self.camera_split {
            CameraSplit::Whole => gbuffer::BasepassDraws {
                small: camera,
                large: None,
            },
            CameraSplit::Large => gbuffer::BasepassDraws {
                small: None,
                large: camera,
            },
            CameraSplit::Halves => gbuffer::BasepassDraws {
                small: camera,
                large: Some(self.opaque_draws(self.cull_views.len() as u32 - 1)),
            },
        }
    }

    fn pass_ctx(&self) -> PassCtx<'_> {
        PassCtx {
            meshes: self.meshes,
        }
    }

    /// The view backing a graph resource, whoever owns the allocation.
    ///
    /// Every image in a frame is graph-owned but two: the TAA resolve's output
    /// and the fog's scattering volume are *imported*, because a history has to
    /// survive a frame boundary and a transient by contract does not. Anything
    /// downstream that reads the frame's colour can be handed either, depending
    /// on which optical stages the frame has — so it asks by `ResourceId` and
    /// this decides, rather than each consumer re-deriving which pass ran last.
    fn vk_view(&self, id: TextureViewId) -> Arc<ImageView> {
        let driver = self.device.vulkan();
        driver.vk_view(id)
    }

    fn display_motion_blur(&self) -> frame::DisplayMotionBlurIds {
        self.frame
            .ids
            .smaa
            .and_then(|smaa| smaa.motion_blur)
            .expect("the graph scheduled motion blur without its images")
    }

    fn texture_of(&self, id: ResourceId) -> TextureViewId {
        if let Some(fog) = self.frame.ids.fog
            && id == fog.scatter
        {
            return self.fog.scatter_view();
        }
        if let Some(fog) = self.frame.ids.fog
            && fog.light == Some(id)
        {
            return self.fog.light_view();
        }
        if let Some(fog) = self.frame.ids.fog
            && fog.light_state == Some(id)
        {
            return self.fog.light_state_view();
        }
        if let Some(vendor) = self.frame.ids.vendor_resolve
            && (id == vendor.exposure || id == vendor.exposure_history)
        {
            let (written, read) = self.upscaler.exposure_views();
            return if id == vendor.exposure { written } else { read };
        }
        match self.frame.ids.taa {
            Some(taa) if id == taa.output => self.taa.output_view(),
            _ => self.table.texture(id),
        }
    }

    /// Which Vulkan object one resource in the compiled plan names.
    ///
    /// The graph is device-free, so it tracks `ResourceId`s and leaves this to
    /// the renderer: graph-owned images, images imported from the pass that owns
    /// them across a frame boundary, and the swapchain image. Buffers never get
    /// here: `record::emit_plan` tells them apart by the graph's declaration.
    fn barrier_image(&self, id: ResourceId) -> Option<Arc<Image>> {
        let ids = &self.frame.ids;

        if id == ids.swapchain_color {
            return Some(self.vk().swapchain_view.image().clone());
        }
        // Imported images: a history has to survive a frame boundary, and a
        // transient by contract does not, so the pass that ping-pongs it owns
        // the allocation.
        if let Some(fog) = ids.fog
            && id == fog.scatter
        {
            return Some(self.vk_view(self.fog.scatter_view()).image().clone());
        }
        if let Some(fog) = ids.fog
            && fog.light == Some(id)
        {
            return Some(self.vk_view(self.fog.light_view()).image().clone());
        }
        if let Some(fog) = ids.fog
            && fog.light_state == Some(id)
        {
            return Some(self.vk_view(self.fog.light_state_view()).image().clone());
        }
        if let Some(occlusion) = ids.occlusion {
            if id == occlusion.hiz {
                return Some(self.vk_view(self.occlusion.hiz_view()).image().clone());
            }
            if id == occlusion.history {
                return Some(self.vk_view(self.occlusion.history_view()).image().clone());
            }
        }
        if let Some(vendor) = ids.vendor_resolve
            && (id == vendor.exposure || id == vendor.exposure_history)
        {
            return Some(self.vk_view(self.texture_of(id)).image().clone());
        }
        if let Some(taa) = ids.taa {
            if id == taa.output {
                return Some(self.vk_view(self.taa.output_view()).image().clone());
            }
            if id == taa.history {
                return Some(self.vk_view(self.taa.history_view()).image().clone());
            }
        }
        // The graph's own images, then the imports the table answers for: the
        // shadow atlases, because they are also attachments and
        // `rendering_info` resolves attachments there, and the volumes, the
        // gather, the reference, the preview and the screenshot, which
        // `reallocate` and `render` registered beside them.
        self.vk()
            .images
            .try_view(id)
            .map(|view| view.image().clone())
            .or_else(|| {
                self.table
                    .try_texture(id)
                    .map(|view| self.vk_view(view).image().clone())
            })
    }

    /// Record the pass the compiled order puts in `slot`, and the barriers the
    /// plan puts in front of it.
    fn record_slot(&self, builder: &mut Recorder, slot: usize) {
        let pass_id = self.frame.graph.order()[slot];
        let body = self.frame.bodies[pass_id.index()];

        // What this pass needs finished, and the layouts it needs — derived
        // by `gfx/graph/` from what the passes declared, rather than
        // inferred from what the commands below happen to touch.
        builder.barriers(
            &self.frame.graph,
            self.frame.graph.barriers_before(slot),
            |id| self.barrier_image(id),
        );

        let kind = self.frame.graph.pass_kind(pass_id);
        let timed = self.vk().tokens[slot];
        if let Some(timestamps) = self.vk().timestamps {
            timestamps.open(builder, timed);
        }

        // A dispatch is illegal inside a render pass, so a compute pass is
        // recorded into the same command buffer with no bracket around it.
        // That is the only thing the kind changes: ordering and barriers are
        // derived for it exactly as for a draw.
        if kind == PassKind::Compute {
            {
                let driver = self.device.vulkan();
                let mut encoder = Encoder::Vulkan(VkEncoder::new(builder, driver));
                self.record_compute(&mut encoder, body);
            }
            if let Some(timestamps) = self.vk().timestamps {
                timestamps.close(builder, timed);
            }
            return;
        }

        // The barriers above still ran: they carry an atlas through the
        // attachment layout and back, which leaves its texels where they were.
        if self.skipped(body) {
            if let Some(timestamps) = self.vk().timestamps {
                timestamps.close(builder, timed);
            }
            return;
        }

        // Attachments, load and store ops and clears together, decided
        // here rather than split between a framebuffer built at allocation
        // time and a positional clear list that had to match its order.
        let rendering = rendering::rendering_info(
            &self.frame.ids,
            self.table,
            self.swapchain_id,
            body,
            self.env.background,
            self.environment.draws_skybox(self.env),
        )
        .expect("the executor reached a graphics pass with nothing to render into");
        Encoder::Vulkan(VkEncoder::new(builder, self.device.vulkan())).begin_pass(&rendering);

        {
            let driver = self.device.vulkan();
            let mut encoder = Encoder::Vulkan(VkEncoder::new(builder, driver));
            self.record_graphics(&mut encoder, body);
        }

        builder.end_rendering();
        if let Some(timestamps) = self.vk().timestamps {
            timestamps.close(builder, timed);
        }
    }

    /// Run the whole compiled frame into one encoder, for a driver that tracks
    /// its own hazards: the plan's barriers are not consulted, and nothing is
    /// timed.
    #[cfg(target_os = "macos")]
    fn walk(&self, encoder: &mut Encoder, swapchain: &dyn Fn() -> TextureViewId) {
        for slot in 0..self.frame.graph.order().len() {
            let pass = self.frame.graph.order()[slot];
            let body = self.frame.bodies[pass.index()];
            encoder.set_pass_name(self.frame.graph.pass_name(pass));
            match self.frame.graph.pass_kind(pass) {
                PassKind::Compute => self.record_compute(encoder, body),
                _ if self.skipped(body) => {}
                _ => {
                    // Asked for only by the passes that draw into it, so a window's
                    // drawable is acquired when the first of them records and not
                    // while the shadows are still being drawn.
                    let swapchain = if matches!(
                        body,
                        PassBody::Tonemap
                            | PassBody::RayDebug
                            | PassBody::Ui
                            | PassBody::Wireframe
                            | PassBody::Outline
                            | PassBody::Gizmo
                    ) {
                        swapchain()
                    } else {
                        self.swapchain_id
                    };
                    let targets = rendering::rendering_info(
                        &self.frame.ids,
                        self.table,
                        swapchain,
                        body,
                        self.env.background,
                        self.environment.draws_skybox(self.env),
                    )
                    .expect("the executor reached a graphics pass with nothing to render into");
                    encoder.begin_pass(&targets);
                    self.record_graphics(encoder, body);
                    encoder.end_rendering();
                }
            }
        }
    }

    /// A shadow pass with nothing to draw this frame, every view of its layer
    /// keeping the texels it has: no render pass at all.
    fn skipped(&self, body: PassBody) -> bool {
        let plan = self.shadows.map(|shadows| shadows.plan);
        match body {
            PassBody::ShadowStatic => plan.is_none_or(|plan| !plan.draws_static()),
            PassBody::Shadows => plan.is_none_or(|plan| !plan.draws_live()),
            _ => false,
        }
    }

    fn vk(&self) -> &VkFrame<'_> {
        self.vk
            .as_ref()
            .expect("the Vulkan executor ran without its Vulkan parts")
    }

    /// A compute pass's body: dispatches, with no render pass around them.
    fn record_compute(&self, encoder: &mut Encoder, body: PassBody) {
        match body {
            PassBody::ObjectRows => self.instances.record_copy(encoder),
            PassBody::Skin => self.skin.record(self.device, encoder),
            PassBody::RayMeshes => encoder.build_mesh_accel(),
            PassBody::RayScene => encoder.build_scene_accel(),
            PassBody::PathTrace => {
                let ids = self
                    .frame
                    .ids
                    .path
                    .expect("the reference without its images");
                let rays = self
                    .ray_frame
                    .as_ref()
                    .expect("the graph scheduled the reference in a frame that traces nothing");
                rays.pass.record_path(
                    self.device,
                    encoder,
                    rays,
                    self.table.texture(ids.sum),
                    self.table.texture(ids.mean),
                );
            }
            PassBody::GiTrace | PassBody::GiCacheShade => {
                let rays = self
                    .ray_frame
                    .as_ref()
                    .expect("the graph scheduled the volumes in a frame that traces nothing");
                if body == PassBody::GiTrace {
                    self.gi.record_trace(self.device, encoder, rays);
                } else {
                    self.gi.record_shade(self.device, encoder, rays);
                }
            }
            PassBody::GiCacheCompact => self.gi.record_compact(self.device, encoder),
            PassBody::GiUpdate => self.gi.record_update(self.device, encoder),
            PassBody::GiGather
            | PassBody::GiGatherTemporal
            | PassBody::GiGatherBlur { .. }
            | PassBody::GiGatherUpscale => self.record_gather(encoder, body),
            PassBody::SsrHiz => {
                let ids = self
                    .frame
                    .ids
                    .ssr
                    .expect("reflections without their images");
                let prepass = self
                    .frame
                    .ids
                    .prepass
                    .expect("the graph scheduled reflections with no prepass");
                // One self.view per level, because a storage image descriptor
                // takes exactly one — the sampled self.view the trace reads
                // spans the whole pyramid instead.
                let depth = self.table.texture(prepass.depth);
                let mips = self.table.mip_textures(ids.hiz);

                self.ssr
                    .record_hiz(self.device, encoder, depth, mips, self.render_extent);
            }
            PassBody::SsrSource => {
                let ids = self
                    .frame
                    .ids
                    .ssr
                    .expect("reflections without their images");
                let source = self.texture_of(ids.source);
                let mips = self.table.mip_textures(ids.source_pyramid);

                self.ssr.record_source(self.device, encoder, source, mips);
            }
            PassBody::SsrTrace => {
                let ids = self
                    .frame
                    .ids
                    .ssr
                    .expect("reflections without their images");
                let prepass = self
                    .frame
                    .ids
                    .prepass
                    .expect("the graph scheduled reflections with no prepass");
                let hiz = self.table.texture(ids.hiz);
                let depth = self.table.texture(prepass.depth);
                let normal = self.table.texture(prepass.normal);
                let material = self.table.texture(prepass.material);
                let source_pyramid = self.table.texture(ids.source_pyramid);
                let source = self.texture_of(ids.source);
                let target = self.table.texture(ids.rays);

                self.ssr.record_trace(
                    self.device,
                    encoder,
                    hiz,
                    depth,
                    normal,
                    material,
                    source_pyramid,
                    source,
                    target,
                    self.ray_frame.as_ref().filter(|_| ids.traced),
                );
            }
            PassBody::SsrResolve => {
                let ids = self
                    .frame
                    .ids
                    .ssr
                    .expect("reflections without their images");
                let prepass = self
                    .frame
                    .ids
                    .prepass
                    .expect("the graph scheduled reflections with no prepass");
                let source = self.texture_of(ids.source);
                let rays = self.table.texture(ids.rays);
                let depth = self.table.texture(prepass.depth);
                let normal = self.table.texture(prepass.normal);
                let material = self.table.texture(prepass.material);
                let hiz = self.table.texture(ids.hiz);
                let source_pyramid = self.table.texture(ids.source_pyramid);
                let environment = self.environment.specular_view();
                let target = self.table.texture(ids.output);

                self.ssr.record_resolve(
                    self.device,
                    encoder,
                    source,
                    rays,
                    depth,
                    normal,
                    material,
                    hiz,
                    source_pyramid,
                    environment,
                    self.environment.sampler(),
                    target,
                    self.ray_frame.as_ref().filter(|_| ids.traced),
                    self.gi.views(),
                );
            }
            PassBody::FogLight => {
                let rays = self.ray_frame.as_ref().expect(
                    "the graph scheduled the fog's traced light in a frame that traces nothing",
                );
                self.fog
                    .record_light(self.device, encoder, rays, self.gi.gather_cache());
            }
            PassBody::FogScatter => {
                self.fog.record_scatter(
                    self.device,
                    encoder,
                    self.shadow_atlas_view,
                    self.gi.views(),
                );
            }
            PassBody::FogIntegrate => {
                let ids = self
                    .frame
                    .ids
                    .fog
                    .expect("fog passes without their volumes");
                let volume = self.table.texture(ids.volume);

                self.fog.record_integrate(self.device, encoder, volume);
            }
            PassBody::SubsurfaceBlurHorizontal | PassBody::SubsurfaceBlurVertical => {
                let ids = self
                    .frame
                    .ids
                    .subsurface
                    .expect("subsurface diffusion without its targets");
                let prepass = self
                    .frame
                    .ids
                    .prepass
                    .expect("the graph scheduled the diffusion with no prepass");
                let vertical = matches!(body, PassBody::SubsurfaceBlurVertical);
                // Mirrors what `declare` said each axis reads: the target
                // the forward pass resolved, then the other axis's output.
                let (source, target) = if vertical {
                    (ids.blurred_x, ids.blurred_y)
                } else {
                    (ids.diffusible, ids.blurred_x)
                };
                // A two-sample deferred frame's diffuse light is its
                // G-buffer's two-sample emissive.
                let multisampled = !vertical
                    && self
                        .frame
                        .ids
                        .gbuffer
                        .is_some_and(|gbuffer| gbuffer.msaa.is_some());
                let source = self.table.texture(source);
                let depth = self.table.texture(prepass.depth);
                let target = self.table.texture(target);

                self.subsurface.record_blur(
                    self.device,
                    encoder,
                    source,
                    depth,
                    target,
                    vertical,
                    multisampled,
                );
            }
            PassBody::SubsurfaceComposite => {
                let ids = self
                    .frame
                    .ids
                    .subsurface
                    .expect("subsurface diffusion without its targets");
                let source = self.texture_of(ids.source);
                let diffused = self.table.texture(ids.blurred_y);
                let target = self.table.texture(
                    ids.output
                        .expect("the forward path's diffusion composites into its own target"),
                );

                self.subsurface
                    .record_composite(self.device, encoder, source, diffused, target);
            }
            PassBody::DeferredSeparate => {
                let ids = self
                    .frame
                    .ids
                    .smaa
                    .expect("the graph scheduled the separation with no images");
                let msaa = self
                    .frame
                    .ids
                    .gbuffer
                    .and_then(|gbuffer| gbuffer.msaa)
                    .expect("a frame separates its samples only at two");
                let inputs = smaa::SeparateInputs {
                    frame: self.scene_color,
                    lit: self.table.texture(msaa.lit),
                    edges: self.table.texture(msaa.edges),
                    exposure: self.exposure.exposure_buffer(),
                    bloom: match self.frame.ids.bloom {
                        Some(ids) => self.table.texture(ids.result()),
                        None => self.bloom.black_view(),
                    },
                    reveal: self
                        .frame
                        .ids
                        .transparency
                        .map(|ids| self.table.texture(ids.reveal)),
                    refraction: self
                        .frame
                        .ids
                        .refraction
                        .map(|ids| self.table.texture(ids.accum)),
                    dof: self.frame.ids.dof.map(|ids| smaa::DofInputs {
                        depth: self.table.texture(
                            self.frame
                                .ids
                                .prepass
                                .expect("depth of field reads the geometry prepass")
                                .depth,
                        ),
                        near: self.table.texture(ids.near),
                        far: self.table.texture(ids.far),
                        constants: self.dof.composite_constants(),
                    }),
                };
                let display = smaa::Display {
                    manual_exposure: self.hdr.manual_exposure,
                    auto_exposure: self.hdr.auto_exposure,
                    bloom_strength: self.hdr.bloom_strength,
                    curve: self.hdr.curve(),
                };
                self.smaa
                    .expect("a frame that separates its samples builds the pass")
                    .record_separate(
                        self.device,
                        encoder,
                        &inputs,
                        &display,
                        ids.separated.map(|image| self.table.texture(image)),
                    );
            }
            PassBody::SmaaEdges
            | PassBody::SmaaWeights
            | PassBody::SmaaBlend
            | PassBody::TssmaaResolve => {
                let ids = self
                    .frame
                    .ids
                    .smaa
                    .expect("the graph scheduled SMAA with no images");
                let pass = self
                    .smaa
                    .expect("a frame that separates its samples builds the pass");
                let separated = ids.separated.map(|image| self.table.texture(image));
                let weights = ids.weights.map(|image| self.table.texture(image));
                let edges = self.table.texture(ids.edges);
                match body {
                    PassBody::SmaaEdges => {
                        let geometric = self
                            .frame
                            .ids
                            .gbuffer
                            .and_then(|gbuffer| gbuffer.msaa)
                            .expect("a frame separates its samples only at two")
                            .edges;
                        pass.record_edges(
                            self.device,
                            encoder,
                            separated,
                            self.table.texture(geometric),
                            edges,
                        );
                    }
                    PassBody::SmaaWeights => {
                        let phase = ids.temporal.map(|_| self.view.smaa_phase);
                        pass.record_weights(self.device, encoder, edges, weights, phase);
                    }
                    PassBody::TssmaaResolve => {
                        let temporal = ids.temporal.expect("the resolve over time has its images");
                        let prepass = self
                            .frame
                            .ids
                            .prepass
                            .expect("SMAA 4x reprojects by the prepass's motion");
                        let inputs = smaa::ResolveInputs {
                            color: self.table.texture(ids.color),
                            history: self.table.texture(temporal.history),
                            speed_history: self.table.texture(temporal.speed_history),
                            depth_history: self.table.texture(temporal.depth_history),
                            velocity: self.table.texture(prepass.velocity),
                            depth: self.table.texture(prepass.depth),
                            samples: self.table.texture(
                                self.frame
                                    .ids
                                    .gbuffer
                                    .and_then(|gbuffer| gbuffer.msaa)
                                    .expect("a frame separates its samples only at two")
                                    .depth,
                            ),
                            reveal: self
                                .frame
                                .ids
                                .transparency
                                .map(|ids| self.table.texture(ids.reveal)),
                            refraction: self
                                .frame
                                .ids
                                .refraction
                                .map(|ids| self.table.texture(ids.accum)),
                        };
                        pass.record_resolve(
                            self.device,
                            encoder,
                            &self.view,
                            &inputs,
                            [temporal.speed, temporal.depth].map(|image| self.table.texture(image)),
                            self.table.texture(temporal.output),
                        );
                    }
                    _ => pass.record_blend(
                        self.device,
                        encoder,
                        separated,
                        weights,
                        edges,
                        self.table.texture(ids.color),
                        self.smaa_view,
                    ),
                }
            }
            PassBody::OitComposite => {
                let ids = self
                    .frame
                    .ids
                    .transparency
                    .expect("transparency without its targets");
                let scene = self.texture_of(ids.source);
                let accum = self.table.texture(ids.accum);
                let reveal = self.table.texture(ids.reveal);
                let target = self.table.texture(ids.output);

                self.oit
                    .record_composite(self.device, encoder, scene, accum, reveal, target);
            }
            PassBody::RefractionScene => {
                let ids = self
                    .frame
                    .ids
                    .refraction
                    .expect("refraction without its images");
                let source = self.texture_of(ids.source);
                let mips = self.table.mip_textures(ids.scene);

                self.refraction
                    .record_pyramid(self.device, encoder, source, mips);
            }
            PassBody::RefractionComposite => {
                let ids = self
                    .frame
                    .ids
                    .refraction
                    .expect("refraction without its images");
                let scene = self.texture_of(ids.source);
                let accum = self.table.texture(ids.accum);
                let target = self.table.texture(ids.output);

                self.refraction
                    .record_composite(self.device, encoder, scene, accum, target);
            }
            PassBody::TaaResolve => {
                let ids = self
                    .frame
                    .ids
                    .prepass
                    .expect("the graph scheduled TAA with no prepass");
                let taa = self.frame.ids.taa.expect("TAA without its images");
                let color = self.texture_of(taa.source);
                let velocity = self.table.texture(ids.velocity);
                let depth = self.table.texture(ids.depth);

                self.taa
                    .record(self.device, encoder, &self.view, color, velocity, depth);
            }
            PassBody::VendorResolve => {
                let prepass = self
                    .frame
                    .ids
                    .prepass
                    .expect("the graph scheduled the resolve with no prepass");
                let ids = self
                    .frame
                    .ids
                    .vendor_resolve
                    .expect("a vendor resolve without its images");
                let view = |id| self.vk_view(self.texture_of(id));
                let images = upscaler::Images {
                    color: view(ids.source),
                    depth: view(prepass.depth),
                    motion: view(prepass.velocity),
                    exposure: view(ids.exposure_history),
                    reactive: ids.reactive.map(view),
                    output: view(ids.output),
                };
                self.upscaler
                    .record(encoder, &images, &self.upscale, self.taa.take_reset());
            }
            PassBody::DofPrefilter => {
                let ids = self
                    .frame
                    .ids
                    .dof
                    .expect("depth of field without its images");
                let prepass = self
                    .frame
                    .ids
                    .prepass
                    .expect("the graph scheduled depth of field with no prepass");
                let color = self.texture_of(ids.source);
                let depth = self.table.texture(prepass.depth);
                let target = self.table.texture(ids.prefiltered);

                self.dof
                    .record_prefilter(self.device, encoder, color, depth, target);
            }
            PassBody::DofTileMax => {
                let ids = self
                    .frame
                    .ids
                    .dof
                    .expect("depth of field without its images");
                let prefiltered = self.table.texture(ids.prefiltered);
                let target = self.table.texture(ids.tile);

                self.dof
                    .record_tile_max(self.device, encoder, prefiltered, target);
            }
            PassBody::DofGather => {
                let ids = self
                    .frame
                    .ids
                    .dof
                    .expect("depth of field without its images");
                let prefiltered = self.table.texture(ids.prefiltered);
                let tiles = self.table.texture(ids.tile);
                let near = self.table.texture(ids.near);
                let far = self.table.texture(ids.far);

                self.dof
                    .record_gather(self.device, encoder, prefiltered, tiles, near, far);
            }
            PassBody::DofComposite => {
                let ids = self
                    .frame
                    .ids
                    .dof
                    .expect("depth of field without its images");
                let prepass = self
                    .frame
                    .ids
                    .prepass
                    .expect("the graph scheduled depth of field with no prepass");
                let color = self.texture_of(ids.source);
                let depth = self.table.texture(prepass.depth);
                let near = self.table.texture(ids.near);
                let far = self.table.texture(ids.far);
                let target = self.table.texture(ids.output);

                self.dof
                    .record_composite(self.device, encoder, color, depth, near, far, target);
            }
            PassBody::MotionBlurTileMax => {
                let ids = self
                    .frame
                    .ids
                    .motion_blur
                    .expect("motion blur without its images");
                let prepass = self
                    .frame
                    .ids
                    .prepass
                    .expect("the graph scheduled motion blur with no prepass");
                let velocity = self.table.texture(prepass.velocity);
                let depth = self.table.texture(prepass.depth);
                let target = self.table.texture(ids.tile);

                self.motion_blur.record_tile_max(
                    self.device,
                    encoder,
                    &self.view,
                    velocity,
                    depth,
                    target,
                );
            }
            PassBody::MotionBlurNeighbourMax => {
                let (tile, neighbour) = match self.frame.ids.motion_blur {
                    Some(ids) => (ids.tile, ids.neighbour),
                    None => {
                        let ids = self.display_motion_blur();
                        (ids.tile, ids.neighbour)
                    }
                };
                let tiles = self.table.texture(tile);
                let target = self.table.texture(neighbour);

                self.motion_blur
                    .record_neighbour_max(self.device, encoder, tiles, target);
            }
            PassBody::MotionBlurGather => {
                let ids = self
                    .frame
                    .ids
                    .motion_blur
                    .expect("motion blur without its images");
                let prepass = self
                    .frame
                    .ids
                    .prepass
                    .expect("the graph scheduled motion blur with no prepass");
                let color = self.texture_of(ids.source);
                let velocity = self.table.texture(prepass.velocity);
                let depth = self.table.texture(prepass.depth);
                let neighbour = self.table.texture(ids.neighbour);
                let target = self.table.texture(ids.output);

                self.motion_blur.record_gather(
                    self.device,
                    encoder,
                    &self.view,
                    color,
                    velocity,
                    depth,
                    neighbour,
                    target,
                );
            }
            PassBody::MotionBlurPack => {
                let ids = self.display_motion_blur();
                let prepass = self
                    .frame
                    .ids
                    .prepass
                    .expect("the graph scheduled motion blur with no prepass");
                self.motion_blur.record_pack(
                    self.device,
                    encoder,
                    &self.view,
                    self.table.texture(prepass.velocity),
                    self.table.texture(prepass.depth),
                    self.table.texture(ids.packed),
                    self.table.texture(ids.tile),
                );
            }
            PassBody::MotionBlurDisplayGather | PassBody::MotionBlurSmooth => {
                let ids = self.display_motion_blur();
                let smoothing = body == PassBody::MotionBlurSmooth;
                let (source, target) = if smoothing {
                    (ids.blurred, ids.smoothed)
                } else {
                    let smaa = self.frame.ids.smaa.expect("checked by display_motion_blur");
                    (smaa.resolved(), ids.blurred)
                };
                self.motion_blur.record_display(
                    self.device,
                    encoder,
                    self.table.texture(source),
                    self.table.texture(ids.packed),
                    self.table.texture(ids.neighbour),
                    self.table.texture(target),
                    smoothing,
                );
            }
            PassBody::CullReset => {
                self.cull
                    .record_reset(self.device, encoder, &self.cull_frame);
            }
            PassBody::Cull => {
                let frame = &self.cull_frame;

                self.cull.record_cull(
                    self.device,
                    encoder,
                    self.object_rows,
                    frame,
                    self.cull_views,
                    &self.occlusion_test,
                    self.view.prev_view_proj,
                );
            }
            PassBody::OcclusionHiz => {
                let prepass = self
                    .frame
                    .ids
                    .prepass
                    .expect("the graph scheduled the occlusion pyramid with no prepass");
                let depth = self.table.texture(prepass.depth);

                self.occlusion
                    .record(self.device, encoder, depth, self.render_extent);
            }
            PassBody::LuminanceHistogram => {
                let hdr = self.metered_color;

                self.exposure
                    .record_histogram(self.device, encoder, self.output_extent, hdr);
            }
            PassBody::LuminanceAverage => {
                self.exposure
                    .record_average(self.device, encoder, self.output_extent);
            }
            PassBody::UpscalerExposure => {
                self.upscaler.record_exposure(
                    self.device,
                    encoder,
                    self.exposure.exposure_buffer(),
                    self.hdr.manual_exposure,
                    self.hdr.auto_exposure,
                );
            }
            PassBody::BloomPrefilter => {
                let ids = self.frame.ids.bloom.expect("bloom pass without levels");
                let source = self.scene_color;
                let target = self.table.texture(ids.down(0));

                self.bloom.record_prefilter(
                    self.device,
                    encoder,
                    source,
                    target,
                    self.exposure.exposure_buffer(),
                );
            }
            PassBody::BloomDownsample(level) => {
                let ids = self.frame.ids.bloom.expect("bloom pass without levels");
                let level = level as usize;
                let source = self.table.texture(ids.down(level - 1));
                let target = self.table.texture(ids.down(level));

                self.bloom
                    .record_downsample(self.device, encoder, source, target);
            }
            PassBody::BloomUpsample(level) => {
                let ids = self.frame.ids.bloom.expect("bloom pass without levels");
                let level = level as usize;
                // Mirrors what `declare` said this pass reads: an
                // up-chain level where there is one above, and the down
                // chain's last level at the top of the climb.
                let coarse = if level + 2 < ids.mips as usize {
                    ids.up(level + 1)
                } else {
                    ids.down(level + 1)
                };
                let coarse = self.table.texture(coarse);
                let same_level = self.table.texture(ids.down(level));
                let target = self.table.texture(ids.up(level));

                self.bloom
                    .record_upsample(self.device, encoder, coarse, same_level, target);
            }
            other => unreachable!("{other:?} is not a compute pass"),
        }
    }

    /// A graphics pass's body, inside the render pass its targets opened.
    fn record_graphics(&self, encoder: &mut Encoder, body: PassBody) {
        match body {
            PassBody::ShadowStatic | PassBody::Shadows => {
                let shadows = self
                    .shadows
                    .expect("the graph scheduled a shadow pass with no shadow frame");
                self.shadow.record(
                    encoder,
                    shadows.plan,
                    if body == PassBody::ShadowStatic {
                        Layer::Static
                    } else {
                        Layer::Live
                    },
                    self.shadow_rects.as_ref(),
                    (&self.cull_frame, self.cull.commands(), 1),
                    self.caster_sets
                        .as_ref()
                        .expect("the graph scheduled a shadow pass with no shadow frame"),
                );
            }
            PassBody::GeometryPrepass => {
                self.prepass.record(
                    self.device,
                    encoder,
                    self.opaque_draws(0),
                    self.render_extent,
                    self.frame_uniforms.unwrap(),
                    self.decal_block,
                    self.prepass_object_set.unwrap(),
                    self.prepass_material_set,
                    self.prepass_texture_set,
                    self.surfaces,
                );
            }
            PassBody::DeferredPrepass => {
                self.gbuffer
                    .expect("a deferred frame builds its basepass")
                    .record_prepass(
                        encoder,
                        self.basepass_draws()
                            .large
                            .expect("the graph scheduled a prepass with nothing large"),
                        self.render_extent,
                        self.basepass_frame_set.unwrap(),
                        self.prepass_object_set.unwrap(),
                    );
            }
            PassBody::DeferredPrepassMotion => {
                self.gbuffer
                    .expect("a deferred frame builds its basepass")
                    .record_motion(
                        encoder,
                        self.basepass_draws(),
                        self.render_extent,
                        self.basepass_frame_set.unwrap(),
                        self.prepass_object_set.unwrap(),
                    );
            }
            PassBody::Basepass | PassBody::BasepassFlagged => {
                self.gbuffer
                    .expect("a deferred frame builds its basepass")
                    .record(
                        encoder,
                        self.basepass_draws(),
                        matches!(body, PassBody::BasepassFlagged),
                        self.frame.ids.deferred_decals,
                        self.render_extent,
                        self.basepass_frame_set.unwrap(),
                        self.prepass_object_set.unwrap(),
                        self.prepass_material_set,
                        self.prepass_texture_set,
                        self.surfaces,
                    );
            }
            PassBody::DeferredDecals => {
                let drawn = self
                    .frame
                    .ids
                    .drawn_gbuffer()
                    .expect("a deferred frame has the basepass's depth");
                self.gbuffer
                    .expect("a deferred frame builds its basepass")
                    .record_decals(
                        self.device,
                        encoder,
                        self.render_extent,
                        self.frame_uniforms.unwrap(),
                        self.decal_block,
                        self.prepass_texture_set,
                        self.table.texture(drawn.depth),
                        self.table.texture(drawn.dual_normal),
                        self.decals,
                        self.view.view_proj,
                    );
            }
            PassBody::DeferredDecalIds => {
                let drawn = self
                    .frame
                    .ids
                    .drawn_gbuffer()
                    .expect("a deferred frame has the basepass's depth");
                self.gbuffer
                    .expect("a deferred frame builds its basepass")
                    .record_decal_ids(
                        self.device,
                        encoder,
                        self.render_extent,
                        self.frame_uniforms.unwrap(),
                        self.decal_block,
                        self.prepass_material_set,
                        self.prepass_texture_set,
                        self.table.texture(drawn.depth),
                        self.decals,
                        self.view.view_proj,
                    );
            }
            PassBody::DeferredMsaaResolve => {
                let ids = self
                    .frame
                    .ids
                    .gbuffer
                    .and_then(|gbuffer| gbuffer.msaa)
                    .expect("the graph scheduled the multisampled resolve with no samples");
                let texture = |id| self.table.texture(id);
                let gbuffer_ids = self.frame.ids.gbuffer.expect("checked above");
                self.gbuffer
                    .expect("a deferred frame builds its basepass")
                    .record_msaa_resolve(
                        self.device,
                        encoder,
                        self.render_extent,
                        gbuffer::MsaaViews {
                            depth: texture(ids.depth),
                            velocity: texture(ids.velocity),
                            normal: texture(ids.normal),
                            albedo: texture(gbuffer_ids.albedo),
                            surface: texture(gbuffer_ids.surface),
                        },
                        gbuffer_ids.detail_depth.map(|_| {
                            self.frame_uniforms
                                .expect("a deferred frame uploads the prepass's camera")
                        }),
                    );
            }
            PassBody::DeferredSampleDepth => {
                let ids = self
                    .frame
                    .ids
                    .gbuffer
                    .and_then(|gbuffer| gbuffer.msaa)
                    .expect("the graph scheduled the sample depth with no samples");
                self.deferred
                    .expect("a deferred frame builds its lighting")
                    .record_sample_depth(
                        self.device,
                        encoder,
                        self.render_extent,
                        self.table.texture(ids.depth),
                    );
            }
            PassBody::DeferredResolve => {
                let ids = self
                    .frame
                    .ids
                    .gbuffer
                    .expect("the graph scheduled the resolve with no G-buffer");
                let prepass = self
                    .frame
                    .ids
                    .prepass
                    .expect("a deferred frame has the basepass's depth");
                self.gbuffer
                    .expect("a deferred frame builds its basepass")
                    .record_resolve(
                        self.device,
                        encoder,
                        self.render_extent,
                        self.table.texture(prepass.depth),
                        self.table.texture(ids.albedo),
                        self.table.texture(ids.surface),
                        ids.detail_depth.map(|_| {
                            self.frame_uniforms
                                .expect("a deferred frame uploads the prepass's camera")
                        }),
                    );
            }
            // Both AO passes take their viewport from the target they draw
            // into rather than from the frame, because that target is the
            // one thing here that is not always the frame's size. They still
            // sample the prepass at full res: the resolve reads depth and
            // normals by UV, and picking one of four texels is what makes
            // the half-res version cheaper.
            PassBody::SsaoResolve => {
                let prepass = self.frame.ids.prepass.unwrap();
                let ids = self.frame.ids.ssao.unwrap();
                let depth = self.table.texture(self.frame.ids.detail_depth().unwrap());
                let normal = self.table.texture(prepass.normal);

                self.ssao.record_ao(
                    self.device,
                    encoder,
                    self.table.extent(ids.raw_ao),
                    self.ssao_uniforms.as_ref().unwrap(),
                    depth,
                    normal,
                );
            }
            PassBody::SsaoBlur => {
                let ids = self.frame.ids.ssao.unwrap();
                let raw_ao = self.table.texture(ids.raw_ao);
                let depth = self.table.texture(self.frame.ids.detail_depth().unwrap());

                self.ssao.record_blur(
                    self.device,
                    encoder,
                    self.table.extent(ids.ao),
                    raw_ao,
                    depth,
                    self.ssao_uniforms.as_ref().unwrap(),
                );
            }
            PassBody::ReactiveMask => {
                let reveal = self.frame.ids.transparency.map(|ids| ids.reveal);
                let refraction = self.frame.ids.refraction.map(|ids| ids.accum);
                self.upscaler.record_reactive(
                    self.device,
                    encoder,
                    reveal.map(|id| self.table.texture(id)),
                    refraction.map(|id| self.table.texture(id)),
                    self.render_extent,
                );
            }
            PassBody::ContactShadows => {
                let ids = self
                    .frame
                    .ids
                    .prepass
                    .expect("the graph scheduled contact shadows with no prepass");
                let depth = self.table.texture(self.frame.ids.detail_depth().unwrap());
                let normal = self.table.texture(ids.normal);

                self.contact_shadows.record(
                    self.device,
                    encoder,
                    self.render_extent,
                    self.contact_shadow_uniforms
                        .as_ref()
                        .expect("contact shadows without their uniforms"),
                    depth,
                    normal,
                );
            }
            PassBody::DeferredStencil => {
                let ids = self
                    .frame
                    .ids
                    .gbuffer
                    .expect("the graph scheduled the stencil with no G-buffer");
                self.deferred
                    .expect("a deferred frame builds its lighting")
                    .record_stencil(
                        self.device,
                        encoder,
                        self.render_extent,
                        self.table.texture(ids.surface),
                        ids.msaa.map(|msaa| self.table.texture(msaa.edges)),
                    );
            }
            PassBody::DeferredShadowMask => {
                let ids = self
                    .frame
                    .ids
                    .lit_gbuffer()
                    .expect("the graph scheduled the shadow mask with no G-buffer");
                self.deferred
                    .expect("a deferred frame builds its lighting")
                    .record_shadow_mask(
                        self.device,
                        encoder,
                        self.render_extent,
                        &self.forward_sets,
                        self.frame_uniforms
                            .expect("a deferred frame uploads the prepass's camera"),
                        deferred::GbufferViews {
                            depth: self.table.texture(ids.depth),
                            normal: self.table.texture(ids.normal),
                            albedo: self.table.texture(ids.albedo),
                            surface: self.table.texture(ids.surface),
                            dual_normal: self.table.texture(self.second_normal(ids)),
                            shadow_mask: None,
                            edges: self
                                .frame
                                .ids
                                .gbuffer
                                .and_then(|gbuffer| gbuffer.msaa)
                                .map(|msaa| self.table.texture(msaa.edges)),
                        },
                        self.frame
                            .ids
                            .gbuffer
                            .is_some_and(|gbuffer| gbuffer.msaa.is_some()),
                    );
            }
            PassBody::DeferredLighting => {
                let ids = self
                    .frame
                    .ids
                    .lit_gbuffer()
                    .expect("the graph scheduled the lighting with no G-buffer");
                self.deferred
                    .expect("a deferred frame builds its lighting")
                    .record_lighting(
                        self.device,
                        encoder,
                        self.render_extent,
                        &self.forward_sets,
                        self.frame_uniforms
                            .expect("a deferred frame uploads the prepass's camera"),
                        deferred::GbufferViews {
                            depth: self.table.texture(ids.depth),
                            normal: self.table.texture(ids.normal),
                            albedo: self.table.texture(ids.albedo),
                            surface: self.table.texture(ids.surface),
                            dual_normal: self.table.texture(self.second_normal(ids)),
                            shadow_mask: self
                                .frame
                                .ids
                                .shadow_mask
                                .map(|id| self.table.texture(id)),
                            edges: None,
                        },
                        self.frame.ids.subsurface.is_some(),
                        self.frame
                            .ids
                            .gbuffer
                            .is_some_and(|gbuffer| gbuffer.msaa.is_some()),
                        self.deferred_sun,
                        self.light_volumes,
                        self.view.view_proj,
                    );
            }
            PassBody::DeferredComposite => {
                let ids = self
                    .frame
                    .ids
                    .gbuffer
                    .expect("the graph scheduled the composite with no G-buffer");
                let specular = self
                    .frame
                    .ids
                    .deferred_specular
                    .expect("the composite without the specular light");
                let lit = self
                    .frame
                    .ids
                    .lit_gbuffer()
                    .expect("a deferred frame has the basepass's depth");
                let blurred = self.frame.ids.subsurface.map(|sss| sss.blurred_y);
                let (diffuse, diffused) = match (blurred, ids.msaa) {
                    (Some(blurred), None) => (blurred, None),
                    _ => (ids.emissive, blurred),
                };
                self.deferred
                    .expect("a deferred frame builds its lighting")
                    .record_composite(
                        self.device,
                        encoder,
                        self.render_extent,
                        &self.forward_sets,
                        self.frame_uniforms
                            .expect("a deferred frame uploads the prepass's camera"),
                        self.table.texture(lit.depth),
                        // What `declare` gave the composite as the diffuse
                        // light: the diffusion's, where it ran at one
                        // sample, and beside the samples' own at two.
                        self.table.texture(diffuse),
                        diffused.map(|diffused| self.table.texture(diffused)),
                        self.table.texture(specular),
                        ids.msaa.is_some(),
                        ids.msaa
                            .filter(|_| self.deferred_edges_view)
                            .map(|msaa| self.table.texture(msaa.edges)),
                    );
            }
            // What the forward pass draws after its geometry, in its order.
            PassBody::DeferredSky => {
                let deferred = self.deferred.expect("a deferred frame builds its lighting");
                deferred.begin_sky(encoder);
                let msaa = self
                    .frame
                    .ids
                    .gbuffer
                    .is_some_and(|gbuffer| gbuffer.msaa.is_some());
                self.environment.record_skybox(
                    self.device,
                    encoder,
                    deferred.sky_pipeline(msaa),
                    &self.view,
                    self.render_extent,
                    self.env,
                    self.fog.uniforms(),
                    self.fog.volume_or_fallback(
                        self.frame.ids.fog.map(|ids| self.table.texture(ids.volume)),
                    ),
                    self.fog.sampler(),
                );
                self.line.record(
                    self.device,
                    encoder,
                    deferred.line_pipeline(msaa),
                    self.debug_lines,
                    &self.view,
                    self.render_extent,
                );
            }
            PassBody::DeferredLitResolve => {
                let msaa = self
                    .frame
                    .ids
                    .gbuffer
                    .and_then(|gbuffer| gbuffer.msaa)
                    .expect("the graph scheduled the lit frame's resolve with no samples");
                self.deferred
                    .expect("a deferred frame builds its lighting")
                    .record_lit_resolve(
                        self.device,
                        encoder,
                        self.render_extent,
                        self.table.texture(msaa.lit),
                        self.table.texture(msaa.edges),
                    );
            }
            PassBody::Forward => {
                // One question, asked once: the graph decided which render
                // pass this frame opens, so the pipeline every draw inside it
                // binds follows from the same answer.
                let subsurface = self.frame.ids.subsurface.is_some();
                let msaa = self.frame.ids.msaa.is_some();

                self.forward.draw(
                    encoder,
                    self.opaque_draws(0),
                    &self.view,
                    self.render_extent,
                    &self.forward_sets,
                    subsurface,
                    msaa,
                    self.surfaces,
                );
                // Between the geometry and the lines, and it has to be:
                // after the geometry so the depth test rejects the sky
                // wherever something was drawn, and before the lines
                // because the sky passes its own test at the depth clear
                // and would otherwise paint over them.

                self.environment.record_skybox(
                    self.device,
                    encoder,
                    self.environment.skybox_pipeline(msaa, subsurface),
                    &self.view,
                    self.render_extent,
                    self.env,
                    self.fog.uniforms(),
                    self.fog.volume_or_fallback(
                        self.frame.ids.fog.map(|ids| self.table.texture(ids.volume)),
                    ),
                    self.fog.sampler(),
                );
                // Debug lines share the forward subpass: depth-tested against
                // the scene, drawn on top of it, before the pass ends.

                self.line.record(
                    self.device,
                    encoder,
                    self.line.pipeline(msaa, subsurface),
                    self.debug_lines,
                    &self.view,
                    self.render_extent,
                );
            }
            PassBody::OitAccumulate => {
                self.oit.record(
                    encoder,
                    &self.pass_ctx(),
                    self.transparent,
                    &self.blended_sets,
                    &self.view,
                    self.render_extent,
                    self.objects.transparent_base,
                    self.surfaces,
                );
            }
            PassBody::RefractionDraw => {
                let ids = self
                    .frame
                    .ids
                    .refraction
                    .expect("refraction without its images");
                let blur = self.table.texture(ids.scene);
                let sharp = self.texture_of(ids.source);

                self.refraction.record(
                    self.device,
                    encoder,
                    &self.pass_ctx(),
                    self.refractive,
                    &self.blended_sets,
                    blur,
                    sharp,
                    &self.view,
                    self.render_extent,
                    self.objects.refractive_base,
                    self.surfaces,
                );
            }
            PassBody::RayDebug => {
                self.raytrace
                    .expect("the graph scheduled a traced pass on a device that cannot trace")
                    .record_debug(self.device, encoder, self.output_extent);
            }
            PassBody::Tonemap | PassBody::Screenshot if self.frame.ids.smaa.is_some() => {
                let ids = self.frame.ids.smaa.expect("checked above");
                self.smaa
                    .expect("a frame that separates its samples builds the pass")
                    .record_display(
                        self.device,
                        encoder,
                        self.output_extent,
                        self.table.texture(ids.display()),
                    );
            }
            PassBody::Tonemap | PassBody::Screenshot => {
                // With bloom off the graph has no chain, so the tonemap
                // pass samples a 1x1 black self.view at a zero strength: "no
                // bloom" with no second shader path.
                let bloom = match self.frame.ids.bloom {
                    Some(ids) => self.table.texture(ids.result()),
                    None => self.bloom.black_view(),
                };
                let hdr = self.scene_color;
                let exposure = self.exposure.exposure_buffer();

                self.hdr.record_tonemap(
                    self.device,
                    encoder,
                    self.output_extent,
                    hdr,
                    exposure,
                    bloom,
                );
            }
            PassBody::Ui | PassBody::ScreenshotUi => {
                if let Some(frame) = self.ui_frame {
                    self.ui
                        .record(self.device, encoder, frame, self.output_extent);
                }
            }
            PassBody::Gizmo | PassBody::ScreenshotGizmo => {
                self.gizmo
                    .record(self.device, encoder, self.gizmo_strokes, self.output_extent);
            }
            PassBody::Wireframe | PassBody::ScreenshotWireframe => {
                let (mode, depth) = self
                    .frame
                    .ids
                    .wireframe
                    .expect("a wireframe pass without its mode");
                let hidden = match depth {
                    None => wireframe::Hidden::No,
                    Some(frame::EdgeDepth::Attached(_)) => wireframe::Hidden::Attached,
                    Some(frame::EdgeDepth::Sampled(depth)) => wireframe::Hidden::Sampled(
                        self.table.texture(depth),
                        [0, 1].map(|axis| {
                            self.render_extent[axis] as f32 / self.output_extent[axis] as f32
                        }),
                    ),
                };
                self.wireframe.record(
                    self.device,
                    encoder,
                    mode,
                    hidden,
                    &[self.draws, self.transparent, self.refractive],
                    self.meshes,
                    self.view.unjittered_view_proj,
                    self.output_extent,
                );
            }
            PassBody::OutlineMask => {
                self.outline.record_mask(
                    encoder,
                    self.outline_items,
                    self.meshes,
                    self.view.unjittered_view_proj,
                    self.output_extent,
                );
            }
            PassBody::Outline | PassBody::ScreenshotOutline => {
                let mask = self
                    .frame
                    .ids
                    .outline_mask
                    .expect("an outline pass without its mask");
                let mask = self.table.texture(mask);

                self.outline.record_outline(
                    self.device,
                    encoder,
                    mask,
                    self.output_extent,
                    !self.outline_items.is_empty(),
                );
            }
            PassBody::MaterialPreview => {
                let (pass, frame) = self.preview();
                pass.record_sphere(encoder, frame);
            }
            PassBody::MaterialPreviewResolve => {
                let (pass, frame) = self.preview();
                let ids = self
                    .frame
                    .ids
                    .material_preview
                    .expect("a preview resolve without its targets");
                pass.record_resolve(self.device, encoder, self.table.texture(ids.hdr), frame);
            }
            PassBody::SsrHiz
            | PassBody::SsrSource
            | PassBody::SsrTrace
            | PassBody::SsrResolve
            | PassBody::FogLight
            | PassBody::FogScatter
            | PassBody::FogIntegrate
            | PassBody::SubsurfaceBlurHorizontal
            | PassBody::SubsurfaceBlurVertical
            | PassBody::SubsurfaceComposite
            | PassBody::OitComposite
            | PassBody::DeferredSeparate
            | PassBody::SmaaEdges
            | PassBody::SmaaWeights
            | PassBody::SmaaBlend
            | PassBody::TssmaaResolve
            | PassBody::RefractionScene
            | PassBody::RefractionComposite
            | PassBody::TaaResolve
            | PassBody::VendorResolve
            | PassBody::DofPrefilter
            | PassBody::DofTileMax
            | PassBody::DofGather
            | PassBody::DofComposite
            | PassBody::MotionBlurTileMax
            | PassBody::MotionBlurNeighbourMax
            | PassBody::MotionBlurGather
            | PassBody::MotionBlurPack
            | PassBody::MotionBlurDisplayGather
            | PassBody::MotionBlurSmooth
            | PassBody::LuminanceHistogram
            | PassBody::LuminanceAverage
            | PassBody::UpscalerExposure
            | PassBody::BloomPrefilter
            | PassBody::BloomDownsample(_)
            | PassBody::BloomUpsample(_)
            | PassBody::ObjectRows
            | PassBody::Skin
            | PassBody::CullReset
            | PassBody::Cull
            | PassBody::RayMeshes
            | PassBody::RayScene
            | PassBody::PathTrace
            | PassBody::GiTrace
            | PassBody::GiCacheCompact
            | PassBody::GiUpdate
            | PassBody::GiCacheShade
            | PassBody::GiGather
            | PassBody::GiGatherTemporal
            | PassBody::GiGatherBlur { .. }
            | PassBody::GiGatherUpscale
            | PassBody::OcclusionHiz => unreachable!("handled above"),
        }
    }

    /// One of the final gather's dispatches, each bound to what
    /// `declare` said it reads and writes.
    fn record_gather(&self, encoder: &mut Encoder, body: PassBody) {
        let ids = self
            .frame
            .ids
            .gather
            .expect("the final gather without its images");
        let prepass = self
            .frame
            .ids
            .prepass
            .expect("the graph scheduled the final gather with no prepass");
        let inputs = gi_gather::Prepass {
            depth: self.table.texture(prepass.depth),
            normal: self.table.texture(prepass.normal),
            velocity: self.table.texture(prepass.velocity),
        };
        let gather = &self.gi.gather;
        let texture = |id| self.table.texture(id);
        match body {
            PassBody::GiGather => {
                let rays = self
                    .ray_frame
                    .as_ref()
                    .expect("the graph scheduled the final gather in a frame that traces nothing");
                gather.record_gather(
                    self.device,
                    encoder,
                    rays,
                    inputs,
                    self.gi.gather_cache(),
                    texture(ids.raw),
                );
            }
            PassBody::GiGatherTemporal => gather.record_temporal(
                self.device,
                encoder,
                inputs,
                texture(ids.raw),
                texture(ids.history),
                texture(ids.accumulated),
            ),
            PassBody::GiGatherBlur { vertical, wide } => {
                let (source, target) = match (vertical, wide) {
                    (false, false) => (ids.accumulated, ids.blurred_x),
                    (true, false) => (ids.blurred_x, ids.blurred),
                    (false, true) => (ids.blurred, ids.wide_x),
                    (true, true) => (ids.wide_x, ids.wide),
                };
                gather.record_blur(
                    self.device,
                    encoder,
                    inputs,
                    texture(source),
                    texture(ids.accumulated),
                    texture(target),
                    vertical,
                    wide,
                );
            }
            PassBody::GiGatherUpscale => gather.record_upscale(
                self.device,
                encoder,
                inputs,
                texture(ids.wide),
                texture(ids.irradiance),
            ),
            _ => unreachable!("not one of the gather's"),
        }
    }

    fn preview(
        &self,
    ) -> (
        &material_preview::MaterialPreviewPass,
        &material_preview::PreviewFrame,
    ) {
        self.material_preview
            .zip(self.preview_frame.as_ref())
            .expect("the graph scheduled the material preview but none was requested")
    }
}

fn swapchain_color_format(ctx: &VkContext, surface: &Arc<Surface>) -> vulkano::format::Format {
    use vulkano::format::Format;
    use vulkano::swapchain::ColorSpace;
    ctx.device
        .physical_device()
        .surface_formats(surface, Default::default())
        .unwrap()
        .into_iter()
        .find(|(f, c)| {
            matches!(f, Format::B8G8R8A8_SRGB | Format::R8G8B8A8_SRGB)
                && *c == ColorSpace::SrgbNonLinear
        })
        .map(|(f, _)| f)
        .unwrap_or(Format::B8G8R8A8_SRGB)
}
