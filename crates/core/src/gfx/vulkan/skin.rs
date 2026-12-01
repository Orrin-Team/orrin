//! Skinning: every animated instance posed once a frame, by one dispatch, into
//! a span of the shared geometry arena of its own.
//!
//! The design is `scene::animation`'s; this is the GPU half. What a frame of it
//! is:
//!
//! - **Sources**, one copy per skinned mesh asset, in one buffer that no other
//!   pass binds: the bind-pose position, normal and tangent, and four joints
//!   and weights, forty bytes a vertex. The pass reads them and never the span
//!   it writes, so it never reads and writes one resource. The buffer is
//!   rebuilt whole, from a CPU copy of each skinned mesh, when a skinned mesh
//!   arrives, is replaced or leaves — a load-time cost, and the CPU copy is
//!   also what an instance's span is first filled from.
//! - **An instance's span**, taken when its entity starts animating: its uvs,
//!   colours and indices are uploaded once and the pass overwrites positions,
//!   normals and tangents in place every frame. It is a mesh handle of its
//!   own, so extraction names it in place of the asset's and each animated
//!   instance is its own batch, culled against its posed box.
//! - **Palettes**, every instance's end to end, streamed each frame with last
//!   frame's beside them.
//! - **Last frame's pose**, which the pass also writes, twelve bytes a vertex,
//!   for the prepass's motion vectors. Nothing is kept between frames, so there
//!   is no history whose layout has to round-trip: an instance's first frame
//!   is skinned with this frame's palette twice.
//!
//! A frame with nothing animating declares no node (`FrameConfig::skinning`),
//! and everything above costs nothing until a skinned mesh is loaded.

use bytemuck::{Pod, Zeroable};

use crate::gfx::graph::BufferUsage;
use crate::gfx::rhi::{
    Binding, BindingResource, BlockKind, BufferDesc, BufferId, ComputePipelineDesc, Device,
    Encoder, GeometryStream, MemoryLocation, MeshSpan, PipelineId,
};
use crate::gfx::shaders::ShaderId;
use crate::scene::animation::SkinFrame;
use crate::scene::{CpuMesh, MeshHandle};

/// `local_size_x` in `skin.comp`.
const GROUP: u32 = 64;

/// The most workgroups a dispatch's `x` may be on every device Vulkan allows.
const MAX_ROW: u32 = 65_535;

/// One vertex as `skin.comp` reads it.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub(super) struct SourceVertex {
    position: [f32; 3],
    normal: [i16; 2],
    tangent: [i16; 4],
    joints: [u16; 4],
    weights: [u16; 4],
}

/// A mesh's skin in the shape the pass reads it. The weights are quantised
/// to sixteen bits and renormalised by the shader, so they still sum to one.
pub(super) fn source_vertices(mesh: &CpuMesh) -> Option<Vec<SourceVertex>> {
    let skin = mesh.skin()?;
    Some(
        mesh.vertices
            .iter()
            .zip(&skin.influences)
            .map(|(vertex, influence)| {
                let (_, surface) = vertex.split();
                SourceVertex {
                    position: vertex.position,
                    normal: surface.normal,
                    tangent: surface.tangent,
                    joints: influence.joints,
                    weights: influence
                        .weights
                        .map(|w| (w.clamp(0.0, 1.0) * f32::from(u16::MAX)).round() as u16),
                }
            })
            .collect(),
    )
}

/// One instance as `skin.comp`'s `Job` declares it.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct GpuJob {
    source: u32,
    dest: u32,
    palette: u32,
    previous: u32,
    count: u32,
    first_group: u32,
    joints: u32,
    _pad: u32,
}

/// A skinned mesh's place in the source buffer, and what it was made from.
struct Source {
    first: u32,
    mesh: CpuMesh,
    vertices: Vec<SourceVertex>,
}

/// What an instance handle is a pose of.
#[derive(Clone, Copy)]
struct Instance {
    source: MeshHandle,
}

pub(super) struct SkinPass {
    pipeline: PipelineId,
    /// By mesh handle; `None` for a mesh with no skin.
    sources: Vec<Option<Source>>,
    source_buffer: BufferId,
    sources_dirty: bool,
    /// By instance mesh handle.
    instances: Vec<Option<Instance>>,
    /// Last frame's pose, three floats a vertex.
    previous: BufferId,
    previous_capacity: u64,
    jobs: Vec<GpuJob>,
    groups: Vec<u32>,
    palettes: Vec<[f32; 12]>,
    /// By mesh handle: the value an object row drawing it carries in
    /// `flags.y`. Zero for anything that is not an instance skinned this frame.
    offsets: Vec<u32>,
    /// By mesh handle: whether the instance's pose changed since last frame.
    moved: Vec<bool>,
}

fn storage(device: &Device, bytes: u64) -> BufferId {
    device.create_buffer(BufferDesc {
        size: bytes.max(16),
        usage: BufferUsage::STORAGE_BUFFER,
        location: MemoryLocation::GpuOnly,
    })
}

impl SkinPass {
    pub(super) fn new(device: &Device) -> Self {
        Self {
            pipeline: device.create_compute_pipeline(&ComputePipelineDesc {
                shader: ShaderId::SkinComp.into(),
            }),
            sources: Vec::new(),
            source_buffer: storage(device, 16),
            sources_dirty: false,
            instances: Vec::new(),
            previous: storage(device, 16),
            previous_capacity: 0,
            jobs: Vec::new(),
            groups: Vec::new(),
            palettes: Vec::new(),
            offsets: Vec::new(),
            moved: Vec::new(),
        }
    }

    /// Record what an uploaded or replaced mesh carries. A mesh with no skin
    /// clears its slot.
    pub(super) fn set_source(&mut self, mesh: MeshHandle, cpu: &CpuMesh) {
        let index = mesh.0 as usize;
        if self.sources.len() <= index {
            self.sources.resize_with(index + 1, || None);
        }
        let had = self.sources[index].is_some();
        self.sources[index] = source_vertices(cpu).map(|vertices| Source {
            first: 0,
            mesh: cpu.clone(),
            vertices,
        });
        self.sources_dirty |= had || self.sources[index].is_some();
    }

    /// The mesh an instance's span is first filled from, for a mesh that has
    /// a skin.
    pub(super) fn source_mesh(&self, mesh: MeshHandle) -> Option<&CpuMesh> {
        Some(&self.sources.get(mesh.0 as usize)?.as_ref()?.mesh)
    }

    pub(super) fn add_instance(&mut self, instance: MeshHandle, source: MeshHandle) {
        let index = instance.0 as usize;
        if self.instances.len() <= index {
            self.instances.resize(index + 1, None);
        }
        self.instances[index] = Some(Instance { source });
    }

    pub(super) fn remove_instance(&mut self, instance: MeshHandle) {
        if let Some(slot) = self.instances.get_mut(instance.0 as usize) {
            *slot = None;
        }
        if let Some(offset) = self.offsets.get_mut(instance.0 as usize) {
            *offset = 0;
        }
        if let Some(moved) = self.moved.get_mut(instance.0 as usize) {
            *moved = false;
        }
    }

    /// Whether `mesh` is an instance whose pose changed since last frame,
    /// which a caster standing still with a moving pose is not.
    pub(super) fn moved(&self, mesh: u32) -> bool {
        self.moved.get(mesh as usize).copied().unwrap_or(false)
    }

    /// What an object row drawing `mesh` carries in `flags.y`.
    pub(super) fn offset(&self, mesh: u32) -> u32 {
        self.offsets.get(mesh as usize).copied().unwrap_or(0)
    }

    /// Whether this frame skins anything, which is whether the node exists.
    pub(super) fn live(&self) -> bool {
        !self.jobs.is_empty()
    }

    /// Last frame's pose, which the prepass binds whether or not anything is
    /// skinned: a rigid row never reads it.
    pub(super) fn previous_buffer(&self) -> BufferId {
        self.previous
    }

    /// Lay out this frame's jobs. `span` is where an instance's geometry sits.
    pub(super) fn prepare(
        &mut self,
        device: &Device,
        frame: &SkinFrame,
        span: impl Fn(MeshHandle) -> Option<MeshSpan>,
    ) {
        if std::mem::take(&mut self.sources_dirty) {
            self.rebuild_sources(device);
        }
        // Cleared before this frame's are set, so an instance handed no job
        // this frame reads as rigid.
        self.offsets.fill(0);
        self.moved.fill(false);
        self.jobs.clear();
        self.groups.clear();
        self.palettes.clear();
        self.palettes.extend_from_slice(&frame.palettes);

        let mut previous = 0u32;
        for job in &frame.jobs {
            let Some(Some(instance)) = self.instances.get(job.instance.0 as usize) else {
                continue;
            };
            let Some(Some(source)) = self.sources.get(instance.source.0 as usize) else {
                continue;
            };
            let Some(span) = span(job.instance) else {
                continue;
            };
            let count = source.vertices.len() as u32;
            let dest = span.vertex_offset as u32;
            // `flags.y` is the offset from a vertex's arena index to its slot
            // here, and zero means rigid, so a slot that lines up exactly is
            // moved one along.
            if previous.wrapping_sub(dest) == 0 {
                previous += 1;
            }
            let index = job.instance.0 as usize;
            if self.offsets.len() <= index {
                self.offsets.resize(index + 1, 0);
                self.moved.resize(index + 1, false);
            }
            self.offsets[index] = previous.wrapping_sub(dest);
            self.moved[index] = job.moved;
            let first_group = self.groups.len() as u32;
            let job_index = self.jobs.len() as u32;
            self.groups.extend(std::iter::repeat_n(
                job_index,
                count.div_ceil(GROUP) as usize,
            ));
            self.jobs.push(GpuJob {
                source: source.first,
                dest,
                palette: job.palette,
                previous,
                count,
                first_group,
                joints: job.joints,
                _pad: 0,
            });
            previous += count;
        }

        let needed = u64::from(previous) * 12;
        if needed > self.previous_capacity {
            device.destroy_buffer(self.previous);
            self.previous_capacity = needed.next_power_of_two();
            self.previous = storage(device, self.previous_capacity);
        }
    }

    fn rebuild_sources(&mut self, device: &Device) {
        let mut packed: Vec<SourceVertex> = Vec::new();
        for source in self.sources.iter_mut().flatten() {
            source.first = packed.len() as u32;
            packed.extend_from_slice(&source.vertices);
        }
        device.destroy_buffer(self.source_buffer);
        if packed.is_empty() {
            self.source_buffer = storage(device, 16);
            return;
        }
        self.source_buffer = device.create_buffer_bytes(
            BufferDesc {
                size: std::mem::size_of_val(packed.as_slice()) as u64,
                usage: BufferUsage::STORAGE_BUFFER,
                location: MemoryLocation::GpuOnly,
            },
            bytemuck::cast_slice(&packed),
        );
    }

    pub(super) fn record(&self, device: &Device, encoder: &mut Encoder) {
        if self.jobs.is_empty() {
            return;
        }
        let block = |bytes: &[u8]| device.upload_block(BlockKind::Storage, bytes);
        let storage = |binding, buffer| Binding {
            binding,
            resource: BindingResource::StorageBuffer(buffer),
        };
        let set = device.create_transient_bind_group(
            self.pipeline,
            0,
            &[
                storage(0, self.source_buffer),
                storage(1, block(bytemuck::cast_slice(&self.palettes))),
                storage(2, block(bytemuck::cast_slice(&self.jobs))),
                storage(3, block(bytemuck::cast_slice(&self.groups))),
                Binding {
                    binding: 4,
                    resource: BindingResource::Geometry(GeometryStream::Positions),
                },
                Binding {
                    binding: 5,
                    resource: BindingResource::Geometry(GeometryStream::Surfaces),
                },
                storage(6, self.previous),
            ],
        );
        encoder.bind_pipeline(self.pipeline);
        encoder.bind_group(0, set);
        let groups = self.groups.len() as u32;
        encoder.push_constants(&[groups]);
        encoder.dispatch([groups.min(MAX_ROW), groups.div_ceil(MAX_ROW), 1]);
    }
}
