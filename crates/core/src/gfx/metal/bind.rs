//! Bind groups as argument buffers.
//!
//! A descriptor set is one argument buffer, bound in every stage at the buffer
//! index of the set's number. `build.rs` gives every shader's struct for a set
//! the same `[[id]]` slots, filling the ones a shader does not use with
//! stand-ins, so the layout is the set's rather than a stage's and one buffer
//! serves both stages of a pipeline. Each binding is still written through the
//! argument encoder of a stage that declares it as a real resource, because
//! only that encoder knows what type sits at the id. The binding map's `index`
//! is the `[[id]]`; what a stage declares is read from its MSL.
//!
//! A resource reached only through an argument buffer is invisible to the GPU
//! unless the encoder says it is in use, so each group carries the list of what
//! it holds and the encoder declares it when the group is bound.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLArgumentEncoder, MTLBuffer, MTLDevice, MTLFunction, MTLResource, MTLResourceOptions,
    MTLResourceUsage,
};

use super::pipeline::{MtlShader, Pipe};
use super::{MtlDriver, Shared};
use crate::gfx::rhi::{
    BindGroupId, Binding, BindingResource, PipelineId, SamplerId, TextureViewId,
};
use crate::gfx::shaders::{Resource, ResourceKind, ShaderId};

/// A set's argument buffer, and what it holds. One buffer for every stage: the
/// translated shaders declare the same slots (see `build.rs`), so the layout is
/// the set's and not the reading stage's.
pub(super) struct Group {
    pub buffer: Shared<Retained<ProtocolObject<dyn MTLBuffer>>>,
    pub offset: u64,
    pub uses: Vec<Use>,
}

pub(super) struct Use {
    pub resource: Shared<Retained<ProtocolObject<dyn MTLResource>>>,
    pub usage: MTLResourceUsage,
}

/// Add `resource` to what a group declares, once however many slots hold it:
/// the material array repeats its white default in every unused slot, and each
/// entry is a `useResource` call on every bind.
fn declare(
    uses: &mut Vec<Use>,
    resource: Retained<ProtocolObject<dyn MTLResource>>,
    usage: MTLResourceUsage,
) {
    match uses
        .iter_mut()
        .find(|known| Retained::as_ptr(&known.resource.0) == Retained::as_ptr(&resource))
    {
        Some(known) => known.usage |= usage,
        None => uses.push(Use {
            resource: Shared(resource),
            usage,
        }),
    }
}

/// The `[[id]]`s a shader's translated source declares as real resources in one
/// descriptor set's struct, not counting the stand-ins that fill the ids it does
/// not use. Writing a stand-in as a resource would be a type error in Metal's
/// eyes, and an id the translator proved unused is one of them. Each id says
/// whether the stage may write it: a buffer the translator emitted `const` is
/// only read, and declaring it written makes tracked encoders wait on each
/// other for nothing.
fn declared_ids(msl: &str, set: u32) -> HashMap<u32, bool> {
    let marker = format!("struct spvDescriptorSetBuffer{set}\n");
    let Some(body) = msl.split(&marker).nth(1) else {
        return HashMap::new();
    };
    let body = body.split("};").next().unwrap_or("");
    body.lines()
        .filter(|line| !line.contains("_unused"))
        .filter_map(|line| {
            let at = line.find("[[id(")? + 5;
            let id = line[at..at + line[at..].find(')')?].parse().ok()?;
            Some((id, !line.contains("const device")))
        })
        .collect()
}

fn find_in(shader: &MtlShader, set: u32, binding: u32) -> Option<Resource> {
    shader
        .view()
        .resources
        .iter()
        .find(|resource| resource.set == set && resource.binding == binding)
        .copied()
}

/// One stage's argument encoder over a set's buffer, and the ids it declares.
struct StageWriter<'a> {
    shader: &'a MtlShader,
    encoding: Arc<(HashMap<u32, bool>, super::Held<dyn MTLArgumentEncoder>)>,
}

impl StageWriter<'_> {
    fn declared(&self) -> &HashMap<u32, bool> {
        &self.encoding.0
    }

    fn encoder(&self) -> &ProtocolObject<dyn MTLArgumentEncoder> {
        &self.encoding.1.0
    }
}

/// What a (shader, set) pair costs to work out: creating an argument encoder is
/// about 30 microseconds and the set is rebuilt many times a frame. `None` for
/// a set the shader declares nothing in.
pub(super) type Encoding = Option<Arc<(HashMap<u32, bool>, super::Held<dyn MTLArgumentEncoder>)>>;

/// The built-in shaders' encodings. A loaded shader keeps its own.
pub(super) type EncoderCache = HashMap<(ShaderId, u32), Encoding>;

impl MtlDriver {
    fn shaders_of(&self, pipeline: PipelineId) -> [Option<MtlShader>; 2] {
        self.with_pipe(pipeline, |pipe| match pipe {
            Pipe::Render(render) => [Some(render.vertex.clone()), Some(render.fragment.clone())],
            Pipe::Compute(compute) => [Some(compute.shader.clone()), None],
        })
    }

    /// `shader`'s encoding of `set`, made on first use and kept wherever the
    /// shader's kind keeps it. `cache` is the caller's, held for the whole build.
    fn encoding(&self, cache: &mut EncoderCache, shader: &MtlShader, set: u32) -> Encoding {
        let make = || {
            let declared = declared_ids(shader.view().msl, set);
            if declared.is_empty() {
                return None;
            }
            let function = self
                .function(shader)
                .expect("a pipeline's shaders compiled when it was built");
            // SAFETY: `set` is a buffer index this function declares an
            // argument buffer at, which `declared_ids` just established.
            let encoder = unsafe { function.newArgumentEncoderWithBufferIndex(set as usize) };
            Some(Arc::new((declared, super::Shared(encoder))))
        };
        match shader {
            MtlShader::BuiltIn(id) => cache.entry((*id, set)).or_insert_with(make).clone(),
            MtlShader::Loaded(loaded) => loaded
                .encoders
                .lock()
                .unwrap()
                .entry(set)
                .or_insert_with(make)
                .clone(),
        }
    }

    /// Write `bindings` into a fresh argument buffer for each stage of
    /// `pipeline` that reads `set`. A set no stage reads gets an empty group, so
    /// binding it is harmless.
    fn build_group(
        &self,
        pipeline: PipelineId,
        set: u32,
        bindings: &[Binding],
        persistent: bool,
    ) -> BindGroupId {
        let shaders = self.shaders_of(pipeline);
        // Held for the whole build: an argument encoder is not thread safe and
        // the cached ones are shared.
        let mut cache = self.encoders.lock().unwrap();
        let writers: Vec<StageWriter> = shaders
            .iter()
            .flatten()
            .filter_map(|shader| {
                Some(StageWriter {
                    shader,
                    encoding: self.encoding(&mut cache, shader, set)?,
                })
            })
            .collect();
        if writers.is_empty() {
            return self.insert_group(self.empty_group(), persistent);
        }
        // Every stage's struct has the same slots, so any encoder's length is
        // the buffer's.
        let length = writers[0].encoder().encodedLength().max(8) as u64;
        let (buffer, offset) = if persistent {
            let buffer = self
                .device
                .newBufferWithLength_options(length as usize, MTLResourceOptions::StorageModeShared)
                .expect("failed to allocate an argument buffer");
            (buffer, 0)
        } else {
            self.frame_arguments(length)
        };
        for writer in &writers {
            // SAFETY: the buffer is at least `encodedLength` bytes from `offset`,
            // at the alignment the arena and a fresh buffer both give.
            unsafe {
                writer
                    .encoder()
                    .setArgumentBuffer_offset(Some(&buffer), offset as usize)
            };
        }
        // The stage whose struct declares `id` as a real resource, which is the
        // one whose encoder knows what type to write there.
        let writer_of = |id: u32| {
            writers
                .iter()
                .find(|writer| writer.declared().contains_key(&id))
        };

        let mut uses = Vec::new();
        // Textures at one binding are an array, filled in the order given.
        let mut next_in_array: Vec<(u32, u32)> = Vec::new();
        for binding in bindings {
            let Some(resource) = writers
                .iter()
                .find_map(|writer| find_in(writer.shader, set, binding.binding))
            else {
                continue;
            };
            let slot = |counts: &mut Vec<(u32, u32)>| -> u32 {
                match counts.iter_mut().find(|(b, _)| *b == binding.binding) {
                    Some((_, n)) => {
                        *n += 1;
                        resource.index + *n
                    }
                    None => {
                        counts.push((binding.binding, 0));
                        resource.index
                    }
                }
            };
            match binding.resource {
                BindingResource::SampledTexture { view, sampler } => {
                    let index = slot(&mut next_in_array);
                    if let Some(writer) = writer_of(resource.index) {
                        self.write_texture(
                            writer.encoder(),
                            index,
                            view,
                            MTLResourceUsage::Read,
                            &mut uses,
                        );
                    }
                    let at = resource.index + resource.count;
                    if resource.kind == ResourceKind::CombinedImageSampler
                        && let Some(writer) = writer_of(at)
                    {
                        self.write_sampler(writer.encoder(), at, sampler);
                    }
                }
                BindingResource::Texture(view) => {
                    let index = slot(&mut next_in_array);
                    if let Some(writer) = writer_of(resource.index) {
                        self.write_texture(
                            writer.encoder(),
                            index,
                            view,
                            MTLResourceUsage::Read,
                            &mut uses,
                        );
                    }
                }
                BindingResource::StorageTexture(view) => {
                    let index = slot(&mut next_in_array);
                    if let Some(writer) = writer_of(resource.index) {
                        self.write_texture(
                            writer.encoder(),
                            index,
                            view,
                            MTLResourceUsage::Read | MTLResourceUsage::Write,
                            &mut uses,
                        );
                    }
                }
                BindingResource::Sampler(sampler) => {
                    if let Some(writer) = writer_of(resource.index) {
                        self.write_sampler(writer.encoder(), resource.index, sampler);
                    }
                }
                BindingResource::SceneAccel => {
                    unreachable!("Metal reports no ray tracing, so no pass binds a scene to trace")
                }
                BindingResource::Geometry(stream) => {
                    let Some(writer) = writer_of(resource.index) else {
                        continue;
                    };
                    let geometry = self
                        .geometry
                        .lock()
                        .expect("a pass panicked while using the device");
                    let buffer = match stream {
                        crate::gfx::rhi::GeometryStream::Positions => &geometry.0.positions,
                        crate::gfx::rhi::GeometryStream::Indices => &geometry.0.indices,
                        crate::gfx::rhi::GeometryStream::Surfaces => &geometry.0.surfaces,
                    };
                    // SAFETY: a live buffer, from its start.
                    unsafe {
                        writer.encoder().setBuffer_offset_atIndex(
                            Some(buffer),
                            0,
                            resource.index as usize,
                        );
                    }
                    // Written by the skin pass, and a write has to be declared
                    // as one for Metal to order the draws that read it behind it.
                    let written = writers
                        .iter()
                        .any(|writer| writer.declared().get(&resource.index) == Some(&true));
                    declare(
                        &mut uses,
                        ProtocolObject::from_retained(buffer.clone()),
                        if written {
                            MTLResourceUsage::Read | MTLResourceUsage::Write
                        } else {
                            MTLResourceUsage::Read
                        },
                    );
                }
                BindingResource::StorageBuffer(id) | BindingResource::UniformBuffer(id) => {
                    let Some(writer) = writer_of(resource.index) else {
                        continue;
                    };
                    let buf = self.buffer(id);
                    let written = writers
                        .iter()
                        .any(|writer| writer.declared().get(&resource.index) == Some(&true));
                    let usage = if written
                        && matches!(binding.resource, BindingResource::StorageBuffer(_))
                    {
                        MTLResourceUsage::Read | MTLResourceUsage::Write
                    } else {
                        MTLResourceUsage::Read
                    };
                    // SAFETY: a live buffer and an offset inside it.
                    unsafe {
                        writer.encoder().setBuffer_offset_atIndex(
                            Some(&buf.buffer.0),
                            buf.offset as usize,
                            resource.index as usize,
                        );
                    }
                    declare(
                        &mut uses,
                        ProtocolObject::from_retained(buf.buffer.0.clone()),
                        usage,
                    );
                }
            }
        }
        // The samplers the layout baked in, which no caller writes.
        for (immutable_set, binding, sampler) in self.immutable_of(pipeline) {
            if immutable_set != set {
                continue;
            }
            let Some(resource) = writers
                .iter()
                .find_map(|writer| find_in(writer.shader, set, binding))
            else {
                continue;
            };
            if let Some(writer) = writer_of(resource.index) {
                self.write_sampler(writer.encoder(), resource.index, sampler);
            }
        }
        self.insert_group(
            Group {
                buffer: Shared(buffer),
                offset,
                uses,
            },
            persistent,
        )
    }

    fn write_texture(
        &self,
        encoder: &ProtocolObject<dyn MTLArgumentEncoder>,
        index: u32,
        view: TextureViewId,
        usage: MTLResourceUsage,
        uses: &mut Vec<Use>,
    ) {
        let texture = self.texture(view);
        // SAFETY: a live texture at an index the stage declares.
        unsafe { encoder.setTexture_atIndex(Some(&texture), index as usize) };
        declare(uses, ProtocolObject::from_retained(texture), usage);
    }

    fn write_sampler(
        &self,
        encoder: &ProtocolObject<dyn MTLArgumentEncoder>,
        index: u32,
        sampler: SamplerId,
    ) {
        let sampler = self.sampler(sampler);
        // SAFETY: a live sampler built for argument buffers.
        unsafe { encoder.setSamplerState_atIndex(Some(&sampler), index as usize) };
    }

    fn empty_group(&self) -> Group {
        let buffer = self
            .device
            .newBufferWithLength_options(8, MTLResourceOptions::StorageModeShared)
            .expect("failed to allocate an argument buffer");
        Group {
            buffer: Shared(buffer),
            offset: 0,
            uses: Vec::new(),
        }
    }

    fn insert_group(&self, group: Group, persistent: bool) -> BindGroupId {
        let mut groups = self.bind_groups.lock().unwrap();
        let id = groups.insert(group);
        if !persistent {
            groups.remove(id, self.frame.load(Ordering::Relaxed));
        }
        BindGroupId(id)
    }

    /// Argument buffers that live one frame are suballocated from the frame's
    /// arena like any other per-frame block.
    fn frame_arguments(&self, length: u64) -> (Retained<ProtocolObject<dyn MTLBuffer>>, u64) {
        let slot = (self.frame.load(Ordering::Relaxed) % super::FRAME_SLOTS) as usize;
        let mut arenas = self.arenas.lock().unwrap();
        arenas[5][slot].allocate(&self.device, length)
    }

    pub fn create_persistent_bind_group(
        &self,
        pipeline: PipelineId,
        set: u32,
        bindings: &[Binding],
    ) -> BindGroupId {
        self.build_group(pipeline, set, bindings, true)
    }

    /// A group valid for the frame being recorded. Metal has no descriptor pool
    /// to cache against, and writing one is a handful of stores into an arena,
    /// so cached and transient are the same operation here.
    pub fn create_bind_group(
        &self,
        pipeline: PipelineId,
        set: u32,
        bindings: &[Binding],
    ) -> BindGroupId {
        self.build_group(pipeline, set, bindings, false)
    }

    pub fn create_transient_bind_group(
        &self,
        pipeline: PipelineId,
        set: u32,
        bindings: &[Binding],
    ) -> BindGroupId {
        self.build_group(pipeline, set, bindings, false)
    }

    /// The material texture table: `textures` as the array at binding 0 and
    /// `sampler` at binding 1, padded to the shader's array length with the
    /// first texture, which is the white default.
    pub fn create_texture_array_group(
        &self,
        pipeline: PipelineId,
        set: u32,
        textures: &[TextureViewId],
        sampler: SamplerId,
    ) -> BindGroupId {
        let shaders = self.shaders_of(pipeline);
        let length = shaders
            .into_iter()
            .flatten()
            .find_map(|shader| find_in(&shader, set, 0))
            .map_or(textures.len(), |r| r.count as usize);
        let mut bindings: Vec<Binding> = (0..length)
            .map(|i| Binding {
                binding: 0,
                resource: BindingResource::Texture(textures.get(i).copied().unwrap_or(textures[0])),
            })
            .collect();
        bindings.push(Binding {
            binding: 1,
            resource: BindingResource::Sampler(sampler),
        });
        self.build_group(pipeline, set, &bindings, true)
    }

    pub fn destroy_bind_group(&self, group: BindGroupId) {
        self.bind_groups
            .lock()
            .unwrap()
            .remove(group.0, self.frame.load(Ordering::Relaxed));
    }

    #[cfg(test)]
    pub(crate) fn declared_uses(&self, group: BindGroupId) -> usize {
        self.bind_groups
            .lock()
            .unwrap()
            .get(group.0)
            .unwrap()
            .uses
            .len()
    }

    /// Read a group in place: binding one happens every draw, so nothing it
    /// holds is retained or copied out.
    pub(super) fn with_group<R>(&self, group: BindGroupId, f: impl FnOnce(&Group) -> R) -> R {
        let groups = self.bind_groups.lock().unwrap();
        f(groups
            .get(group.0)
            .unwrap_or_else(|| panic!("bind group {} is not live", group.0)))
    }
}

#[cfg(test)]
mod declared_tests {
    use super::{MtlShader, declared_ids, find_in};
    use crate::gfx::metal::pipeline::tests::loaded;
    use crate::gfx::shaders::ShaderId;

    #[test]
    fn a_loaded_shader_declares_the_ids_and_bindings_its_built_in_twin_does() {
        let built_in = MtlShader::BuiltIn(ShaderId::ForwardFrag);
        let loaded = loaded(ShaderId::ForwardFrag);
        for set in 0..6 {
            assert_eq!(
                declared_ids(loaded.view().msl, set),
                declared_ids(built_in.view().msl, set),
                "set {set}"
            );
            for binding in 0..8 {
                assert_eq!(
                    find_in(&loaded, set, binding),
                    find_in(&built_in, set, binding)
                );
            }
        }
        assert!(!declared_ids(loaded.view().msl, 0).is_empty());
    }

    #[test]
    fn a_const_buffer_is_declared_read_only_and_a_pad_is_not_declared() {
        let msl = "struct spvDescriptorSetBuffer0\n{\n    const device A* a [[id(0)]];\n    device B* b [[id(1)]];\n    constant uint* _unused2 [[id(2)]];\n};\n";
        let ids = declared_ids(msl, 0);
        assert_eq!(ids.get(&0), Some(&false));
        assert_eq!(ids.get(&1), Some(&true));
        assert!(!ids.contains_key(&2));
    }
}
