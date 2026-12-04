use std::sync::Arc;

use ash::vk;
use vulkano::command_buffer::allocator::{
    StandardCommandBufferAllocator, StandardCommandBufferAllocatorCreateInfo,
};
use vulkano::descriptor_set::allocator::StandardDescriptorSetAllocator;
use vulkano::descriptor_set::layout::DescriptorBindingFlags;
use vulkano::device::physical::{PhysicalDevice, PhysicalDeviceType};
use vulkano::device::{
    Device, DeviceCreateInfo, DeviceExtensions, DeviceFeatures, Queue, QueueCreateInfo, QueueFlags,
};
use vulkano::instance::{Instance, InstanceExtensions};
use vulkano::memory::MemoryHeapFlags;
use vulkano::memory::allocator::StandardMemoryAllocator;
use vulkano::pipeline::cache::PipelineCache;
use vulkano::pipeline::layout::PipelineDescriptorSetLayoutCreateInfo;
use vulkano::swapchain::Surface;
use vulkano::{Version, VulkanLibrary, VulkanObject};

use super::convert::vk_format;
use super::descriptors::DescriptorCache;
use super::pipeline_cache::ShaderCache;
use super::vendor::GpuProfile;

pub struct VkContext {
    pub device: Arc<Device>,
    pub queue: Arc<Queue>,
    /// A queue from a compute-only family, when the device has one.
    ///
    /// What #64 item 8 is submitted to: the frame's compute tail goes here so
    /// that the graphics queue is free to start the *next* frame's head while
    /// it runs. `None` on a device whose only family does everything —
    /// lavapipe, and the software rasteriser CI would use — and there the frame
    /// is planned and submitted exactly as it was before this existed, which is
    /// what makes the two-driver capture comparison still an oracle.
    ///
    /// Compute-*only* rather than any second queue: a second graphics queue on
    /// AMD is the same hardware ring, so it would serialise against the first
    /// and buy nothing. Family 1 on RDNA is the asynchronous compute engine,
    /// which is a different one.
    pub compute_queue: Option<Arc<Queue>>,
    /// Where uploads are copied, off the graphics queue, so a load does not wait
    /// behind the frame or the frame behind the load. Chosen by capability — see
    /// [`transfer_slot`] — and `None` where nothing can be spared, in which case
    /// uploads go on [`queue`](Self::queue) and need no ownership transfer.
    pub transfer_queue: Option<Arc<Queue>>,
    pub memory_allocator: Arc<StandardMemoryAllocator>,
    pub command_buffer_allocator: Arc<StandardCommandBufferAllocator>,
    pub descriptor_set_allocator: Arc<StandardDescriptorSetAllocator>,
    /// Sets reused across frames while what they point at is unchanged; see
    /// [`descriptors`](super::descriptors).
    pub(super) descriptor_sets: DescriptorCache,
    /// What the device is and how its memory is shaped. Read by
    /// [`upload_mesh`](super::forward::upload_mesh) to decide whether static
    /// geometry can be written straight into video memory; reported at startup
    /// so a frame-time number has the hardware beside it.
    pub profile: GpuProfile,
    /// Whether BC5 and BC7 can be sampled, and so whether imported textures
    /// are uploaded compressed. Every desktop GPU and lavapipe have it; the
    /// asset database imports plain RGBA8 for a device that does not.
    pub samples_bc: bool,
    /// Whether `D32_SFLOAT_S8_UINT` can be rendered into and its depth
    /// sampled: [`Feature::Stencil`](crate::gfx::rhi::Feature::Stencil).
    pub depth_stencil: bool,
    /// Whether the G-buffer can be drawn at two samples and read per sample:
    /// [`Feature::DeferredMsaa`](crate::gfx::rhi::Feature::DeferredMsaa), see
    /// [`probe_deferred_msaa`].
    pub deferred_msaa: bool,
    /// Whether a two-sample deferred frame can store its samples tone-mapped:
    /// [`Feature::DeferredSmaa`](crate::gfx::rhi::Feature::DeferredSmaa).
    pub deferred_smaa: bool,
    /// The driver's compiled-shader cache, reloaded from disk and written back
    /// when this context is dropped. Passed to every pipeline constructor
    /// through [`pipeline_cache`](Self::pipeline_cache).
    ///
    /// Private because the only thing anything outside wants is the handle, and
    /// the write-back is the destructor's business.
    pipelines: ShaderCache,
    /// Whether a descriptor array may be left partly unwritten.
    ///
    /// The material texture array is [`MAX_TEXTURES`] slots wide and a scene
    /// fills a handful of them. Without this the rest have to be written with a
    /// stand-in view, and the cost of that is not the write: vulkano records a
    /// tracked resource use for every element of every array the bound pipeline
    /// declares, *per draw call*, so a frame of a hundred draws tracks nineteen
    /// thousand image uses and spends milliseconds of CPU doing it. Writing only
    /// the textures that exist is what removes them, and a partly written array
    /// is only legal with this.
    ///
    /// Vulkan 1.2 core. A device without it gets the filled array it always had
    /// — see [`VkContext::texture_array_len`].
    ///
    /// [`MAX_TEXTURES`]: crate::gfx::MAX_TEXTURES
    pub partially_bound: bool,
    /// Whether one recorded command may issue many indirect draws, each with a
    /// `firstInstance` of its own.
    ///
    /// Both halves are what GPU culling draws through: a view's batches are one
    /// multi-draw, and a batch finds its instances through the `firstInstance`
    /// the cull dispatch wrote into its command. A device without them cannot
    /// draw the opaque queue, and the renderer refuses it at startup — see
    /// `require_gpu_culling`.
    pub multi_draw: bool,
    /// Whether a shader can trace a ray against the scene: acceleration
    /// structures, built on the device, and ray queries from any stage.
    ///
    /// The one switch everything ray traced is gated on. Without it no
    /// acceleration structure is built, no pass that traces is registered, and
    /// the frame is the one this renderer drew before any of it existed — see
    /// [`probe_ray_tracing`].
    pub ray_tracing: bool,
    /// Whether the device was made with what NGX asks of it, and why not:
    /// see [`dlss_requirements`].
    #[cfg(all(feature = "dlss", windows))]
    pub(super) dlss: Result<(), Arc<str>>,
}

impl VkContext {
    /// How many elements of the material texture array to write.
    ///
    /// Every slot when the device cannot leave one unwritten, and only the
    /// textures that exist when it can. Paired with
    /// [`mark_texture_array_partial`](Self::mark_texture_array_partial): the
    /// short write is only legal on a layout that declared the binding
    /// partially bound, so the two must read the same flag, which is why
    /// neither takes it as an argument.
    pub fn texture_array_len(&self, loaded: usize) -> usize {
        if self.partially_bound {
            loaded.min(crate::gfx::MAX_TEXTURES)
        } else {
            crate::gfx::MAX_TEXTURES
        }
    }

    /// Declare `set`'s binding 0 — the material texture array, in each of the
    /// three layouts that has one — as partially bound, when the device allows
    /// it.
    ///
    /// A no-op on a pipeline whose shaders never declared the set, so the plain
    /// shadow pipeline (depth only, no material sampling) can be handed the same
    /// call as the masked one it shares a pass with.
    pub fn mark_texture_array_partial(
        &self,
        layout: &mut PipelineDescriptorSetLayoutCreateInfo,
        set: usize,
    ) {
        if !self.partially_bound {
            return;
        }
        if let Some(binding) = layout
            .set_layouts
            .get_mut(set)
            .and_then(|set_layout| set_layout.bindings.get_mut(&0))
        {
            binding.binding_flags |= DescriptorBindingFlags::PARTIALLY_BOUND;
        }
    }

    /// `surface` is `None` for an offscreen context — one that renders into an
    /// ordinary image and never presents. The only thing it changes is device
    /// selection: with no surface there is nothing to ask for presentation
    /// support, and no swapchain extension to require. Everything downstream is
    /// identical, which is the point — an offscreen render has to go through the
    /// same device, the same features and the same passes as a windowed one, or
    /// it would not be evidence about the windowed one.
    pub fn new(instance: &Arc<Instance>, surface: Option<&Arc<Surface>>) -> Self {
        let mut device_extensions = DeviceExtensions {
            khr_swapchain: surface.is_some(),
            ..DeviceExtensions::empty()
        };

        let (physical_device, queue_family_index) =
            select_physical_device(instance, surface, &device_extensions);
        let compute_family = select_compute_family(&physical_device);
        let transfer = select_transfer(&physical_device, queue_family_index, compute_family);

        let profile = GpuProfile::detect(&physical_device);
        tracing::info!(
            "Using device: {} ({:?})",
            physical_device.properties().device_name,
            physical_device.properties().device_type,
        );
        // On the same line of the log as the device it describes, because these
        // are the facts a recorded frame time is only reproducible against.
        tracing::info!("{}", profile.describe());

        let anisotropy = physical_device.supported_features().sampler_anisotropy;

        // Two features and one capability: `multi_draw_indirect` is what makes a
        // command buffer's draw count independent of the batch count, and
        // `draw_indirect_first_instance` is what lets each of those draws start
        // at its own place in the instance list. Neither is asserted, because
        // the path that needs them is optional.
        let multi_draw = physical_device.supported_features().multi_draw_indirect
            && physical_device
                .supported_features()
                .draw_indirect_first_instance;

        // Promoted to core in 1.2, and only read there: reaching it through
        // `VK_EXT_descriptor_indexing` on a 1.1 device would drag in that
        // extension's own dependencies for a device old enough that the filled
        // array is the safer shape anyway.
        let partially_bound = physical_device.api_version() >= Version::V1_2
            && physical_device
                .supported_features()
                .descriptor_binding_partially_bound;

        // Without it every attachment of a pipeline must blend identically, and
        // the transparency accumulation's two do not: one sums and the other
        // multiplies, which is exactly what makes its draw order irrelevant.
        // Universally supported on desktop and on Metal; asserted rather than
        // fallen back on, because there is no second blend equation to fall back
        // to.
        assert!(
            physical_device.supported_features().independent_blend,
            "this device cannot blend two attachments differently, which the \
             transparency pass requires",
        );

        // A portability-subset device (MoltenVK on macOS) must have the
        // extension enabled when it offers it.
        if physical_device
            .supported_extensions()
            .khr_portability_subset
        {
            device_extensions.khr_portability_subset = true;
        }

        // VK_EXT_memory_budget exposes live VRAM usage/budget per heap for the
        // performance overlay. Enable it when present; `vram_bytes` falls back to
        // reporting total heap size when it isn't.
        if physical_device.supported_extensions().ext_memory_budget {
            device_extensions.ext_memory_budget = true;
        }

        // Required to submit the graph's barrier plan as it is written. Without
        // it vulkano's `pipeline_barrier` takes its `VK_VERSION_1_0` path, which
        // narrows the 64-bit `AccessFlags2` to 32 bits with an `as u32` — and
        // every bit the plan actually uses for a shader read (`SHADER_SAMPLED_READ`,
        // `SHADER_STORAGE_READ`, `SHADER_STORAGE_WRITE`) sits at 32 or above, so
        // each would truncate to a barrier carrying no access mask at all. See
        // `Access::flags` in `gfx/graph/access.rs` for what is being emitted.
        assert!(
            physical_device.supported_features().synchronization2,
            "this device does not support synchronization2, which submitting the \
             graph's barrier plan requires",
        );
        if physical_device.api_version() < Version::V1_3 {
            device_extensions.khr_synchronization2 = true;
        }

        // Every pass renders without a render pass object; see `rendering.rs`.
        // Promoted to core in 1.3, so the extension is only needed below that —
        // vulkano reads the feature either way. Asserted rather than fallen back
        // on: there is no second recording path to fall back to, and the whole
        // of `gfx/vulkan/` is built around the dynamic form.
        assert!(
            physical_device.supported_features().dynamic_rendering,
            "this device does not support dynamic rendering, which every pass requires",
        );
        if physical_device.api_version() < Version::V1_3 {
            device_extensions.khr_dynamic_rendering = true;
        }

        let samples_bc = physical_device.supported_features().texture_compression_bc;
        let depth_stencil = physical_device
            .format_properties(vk_format(crate::gfx::format::Format::D32FloatS8))
            .is_ok_and(|properties| {
                properties.optimal_tiling_features.contains(
                    vulkano::format::FormatFeatures::DEPTH_STENCIL_ATTACHMENT
                        | vulkano::format::FormatFeatures::SAMPLED_IMAGE,
                )
            });

        let deferred_msaa = probe_deferred_msaa(&physical_device);
        if let Err(missing) = &deferred_msaa {
            tracing::info!("deferred 2xMSAA: off, the device lacks {missing}");
        }
        let deferred_msaa = deferred_msaa.is_ok();
        let deferred_smaa = probe_deferred_smaa(&physical_device);
        if !deferred_smaa {
            tracing::info!(
                "deferred SMAA: off, the device cannot store {:?}, {:?} or {:?}",
                super::smaa::SEPARATED_FORMAT,
                super::smaa::SPEED_FORMAT,
                super::smaa::DEPTH_FORMAT
            );
        }

        let ray_tracing = probe_ray_tracing(&physical_device);
        if ray_tracing {
            device_extensions.khr_acceleration_structure = true;
            device_extensions.khr_ray_query = true;
            // Never used: the builds are recorded, not deferred to host threads.
            // `VK_KHR_acceleration_structure` names it as a dependency.
            device_extensions.khr_deferred_host_operations = true;
        }
        tracing::info!(
            "ray tracing: {}",
            if ray_tracing {
                "acceleration structures and ray queries"
            } else {
                "off, the frame is rasterised alone"
            },
        );

        #[cfg(all(feature = "fsr", windows))]
        let vendor_features = {
            let (extensions, features) = upscaler_features(&physical_device);
            device_extensions = device_extensions.union(&extensions);
            features
        };
        #[cfg(not(all(feature = "fsr", windows)))]
        let vendor_features = DeviceFeatures::empty();
        #[cfg(all(feature = "dlss", windows))]
        let mut dlss = dlss_requirements(&physical_device);
        #[cfg(all(feature = "dlss", windows))]
        let ngx_extensions = dlss.as_ref().copied().unwrap_or_default();
        #[cfg(not(all(feature = "dlss", windows)))]
        let ngx_extensions = DeviceExtensions::empty();

        // Graphics first, then the compute-only family, then a transfer family
        // of its own — so `queues` yields them in that order. A transfer queue
        // in the compute family is that family's second queue, and comes out
        // right after the compute queue.
        let mut families: Vec<(u32, u32)> = vec![(queue_family_index, 1)];
        if let Some(compute) = compute_family {
            families.push((compute, 1));
        }
        if let Some((family, index)) = transfer {
            match families.iter_mut().find(|(f, _)| *f == family) {
                Some((_, count)) => *count = (*count).max(index + 1),
                None => families.push((family, 1)),
            }
        }
        let queue_create_infos: Vec<QueueCreateInfo> = families
            .iter()
            .map(|&(queue_family_index, count)| QueueCreateInfo {
                queue_family_index,
                queues: vec![1.0; count as usize],
                ..Default::default()
            })
            .collect();

        let enabled_features = DeviceFeatures {
            sampler_anisotropy: anisotropy,
            independent_blend: true,
            descriptor_binding_partially_bound: partially_bound,
            multi_draw_indirect: multi_draw,
            draw_indirect_first_instance: multi_draw,
            dynamic_rendering: true,
            synchronization2: true,
            texture_compression_bc: samples_bc,
            sample_rate_shading: deferred_msaa,
            acceleration_structure: ray_tracing,
            ray_query: ray_tracing,
            buffer_device_address: ray_tracing,
            shader_sampled_image_array_non_uniform_indexing: ray_tracing,
            ..DeviceFeatures::empty()
        }
        .union(&vendor_features);
        let create = |enabled_extensions| {
            Device::new(
                physical_device.clone(),
                DeviceCreateInfo {
                    queue_create_infos: queue_create_infos.clone(),
                    enabled_extensions,
                    enabled_features,
                    ..Default::default()
                },
            )
        };
        // NGX's extensions are not the engine's to vouch for, so a device that
        // cannot be made with them is made without, and DLSS says why.
        let (device, mut queues) = match create(device_extensions.union(&ngx_extensions)) {
            Ok(made) => made,
            Err(e) if ngx_extensions != DeviceExtensions::empty() => {
                let reason = format!("the device could not be made with NGX's extensions: {e}");
                tracing::warn!("DLSS: {reason}");
                #[cfg(all(feature = "dlss", windows))]
                {
                    dlss = Err(Arc::from(reason));
                }
                create(device_extensions).expect("failed to create device")
            }
            Err(e) => panic!("failed to create device: {e:?}"),
        };

        let queue = queues.next().unwrap();
        let compute_queue = compute_family.map(|_| {
            queues
                .next()
                .expect("a compute queue was requested but not created")
        });
        let transfer_queue = transfer.map(|_| {
            queues
                .next()
                .expect("a transfer queue was requested but not created")
        });
        match &transfer_queue {
            Some(transfer) => tracing::info!(
                "uploads: queue family {} queue {}, beside graphics family {}",
                transfer.queue_family_index(),
                transfer.queue_index(),
                queue.queue_family_index(),
            ),
            None => tracing::info!("uploads: on the graphics queue, no family to spare"),
        }
        if let Some(compute) = &compute_queue {
            tracing::info!(
                "async compute: queue family {} beside graphics family {}",
                compute.queue_family_index(),
                queue.queue_family_index(),
            );
        }
        assert_packed_color_is_storable(&device);
        let memory_allocator = Arc::new(StandardMemoryAllocator::new_default(device.clone()));
        let command_buffer_allocator = Arc::new(StandardCommandBufferAllocator::new(
            device.clone(),
            StandardCommandBufferAllocatorCreateInfo {
                // The default is zero, and a frame recorded across the pool
                // takes one secondary per group of passes. One per group per
                // frame in flight, rounded up to the pool's own reuse block.
                secondary_buffer_count: 32,
                ..Default::default()
            },
        ));
        let descriptor_set_allocator = Arc::new(StandardDescriptorSetAllocator::new(
            device.clone(),
            Default::default(),
        ));

        let pipelines = ShaderCache::load(&device);

        Self {
            device,
            queue,
            compute_queue,
            transfer_queue,
            memory_allocator,
            command_buffer_allocator,
            descriptor_set_allocator,
            descriptor_sets: DescriptorCache::default(),
            profile,
            samples_bc,
            depth_stencil,
            deferred_msaa,
            deferred_smaa,
            pipelines,
            partially_bound,
            multi_draw,
            ray_tracing,
            #[cfg(all(feature = "dlss", windows))]
            dlss: dlss.map(|_| ()),
        }
    }

    /// The queue families a resource both queues touch has to name, or empty
    /// when there is only one queue and nothing to share between.
    ///
    /// Concurrent sharing rather than a derived ownership transfer, for the
    /// reason `gfx/graph/schedule.rs` gives: ownership wraps across the frame
    /// boundary, and a release/acquire pair that falls out of balance corrupts
    /// contents rather than failing a validation check. What concurrent costs
    /// instead is colour compression, on the images the compiler names and no
    /// others.
    ///
    /// Handed back as a `Vec` for the caller to collect into whatever `Sharing`
    /// wants, so this module does not name vulkano's `SmallVec` and the crate
    /// does not take a dependency on it to say two numbers.
    pub fn shared_queue_families(&self) -> Vec<u32> {
        match &self.compute_queue {
            Some(compute) => vec![
                self.queue.queue_family_index(),
                compute.queue_family_index(),
            ],
            None => Vec::new(),
        }
    }

    /// The driver's compiled-shader cache, as every pipeline constructor wants
    /// it. `None` on a device that would not give us one, which is also what
    /// those constructors took before this existed.
    pub fn pipeline_cache(&self) -> Option<Arc<PipelineCache>> {
        self.pipelines.handle()
    }

    /// Live device-local VRAM as `(used, total)` bytes. `used` is `None` when
    /// `VK_EXT_memory_budget` isn't available (e.g. some drivers); `total` is the
    /// summed size of all device-local heaps and is always reported.
    ///
    /// On unified-memory devices (Apple Silicon) the "device-local" heap is system
    /// RAM, so `total` there is the shared pool, not a dedicated VRAM bank.
    pub fn vram_bytes(&self) -> (Option<u64>, u64) {
        let phys = self.device.physical_device();
        let mem_props = phys.memory_properties();

        // Collect device-local heap indices and their summed size up front; the
        // budget extension reports usage per heap against these same indices.
        let mut total = 0u64;
        let device_local: Vec<usize> = mem_props
            .memory_heaps
            .iter()
            .enumerate()
            .filter(|(_, h)| h.flags.intersects(MemoryHeapFlags::DEVICE_LOCAL))
            .map(|(i, h)| {
                total += h.size;
                i
            })
            .collect();

        let instance = self.device.instance();
        if !self.device.enabled_extensions().ext_memory_budget
            || instance.api_version() < Version::V1_1
        {
            return (None, total);
        }

        // Chain the budget struct onto a memory-properties2 query, mirroring how
        // vulkano makes the same call internally.
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        {
            let mut props2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
            unsafe {
                (instance.fns().v1_1.get_physical_device_memory_properties2)(
                    phys.handle(),
                    &mut props2,
                );
            }
        }

        let used = device_local.iter().map(|&i| budget.heap_usage[i]).sum();
        (Some(used), total)
    }
}

/// A queue family that computes but does not draw, or `None` under
/// `ORRIN_ASYNC_COMPUTE=0`.
///
/// The asynchronous compute engine on AMD and the compute queues on NVIDIA sit
/// in exactly such a family; a family that also has `GRAPHICS` is the same
/// hardware ring as the graphics queue on the drivers that matter, so taking one
/// would add submissions without adding concurrency. `None` when the device has
/// no such family, and the whole feature switches off with it.
fn select_compute_family(physical_device: &Arc<PhysicalDevice>) -> Option<u32> {
    // The control every A/B of the split is measured with, and the switch that
    // puts a machine back on the single-queue path without a rebuild if a driver
    // turns out to schedule the two badly. `ORRIN_THREADS=1` is the same idea
    // one layer up.
    if std::env::var("ORRIN_ASYNC_COMPUTE").is_ok_and(|value| value.trim() == "0") {
        return None;
    }
    physical_device
        .queue_family_properties()
        .iter()
        .position(|family| {
            family.queue_flags.contains(QueueFlags::COMPUTE)
                && !family.queue_flags.intersects(QueueFlags::GRAPHICS)
                && family.queue_count > 0
        })
        .map(|index| index as u32)
}

/// What FSR's shaders declare, as far as the device has it: the runtime
/// builds its pipelines on the engine's device, so the device has to have been
/// made with what they use. Half and byte arithmetic, sixteen-bit storage, a
/// fixed subgroup size, cooperative matrices and the Vulkan memory model; none
/// of the engine's own shaders uses any of them.
///
/// Not all of it: FSR 4's shaders also declare `SPV_EXT_float8` and
/// `SPV_NV_cooperative_matrix2`, whose extensions vulkano 0.35 cannot name,
/// so a device made through it cannot enable them.
#[cfg(all(feature = "fsr", windows))]
fn upscaler_features(physical_device: &PhysicalDevice) -> (DeviceExtensions, DeviceFeatures) {
    let supported = physical_device.supported_extensions();
    let extensions = DeviceExtensions {
        khr_cooperative_matrix: supported.khr_cooperative_matrix,
        ..DeviceExtensions::empty()
    };
    let wanted = DeviceFeatures {
        shader_float16: true,
        shader_int8: true,
        shader_int16: true,
        storage_buffer16_bit_access: true,
        uniform_and_storage_buffer16_bit_access: true,
        storage_buffer8_bit_access: true,
        variable_pointers: true,
        variable_pointers_storage_buffer: true,
        vulkan_memory_model: true,
        vulkan_memory_model_device_scope: true,
        subgroup_size_control: true,
        compute_full_subgroups: true,
        shader_integer_dot_product: true,
        shader_demote_to_helper_invocation: true,
        shader_storage_image_write_without_format: true,
        shader_storage_image_read_without_format: true,
        cooperative_matrix: supported.khr_cooperative_matrix,
        ..DeviceFeatures::empty()
    };
    (
        extensions,
        wanted.intersection(physical_device.supported_features()),
    )
}

/// The instance extensions a vendor's upscaler asks for, as far as the Vulkan
/// library has them: what every instance the engine draws through is made
/// with.
///
/// Only DLSS asks, and NGX has to be asked before there is an instance, so
/// before the device's vendor can be known; the query needs neither (DLSS
/// programming guide §2.3.1). What the library lacks is left out here, and
/// [`dlss_requirements`] names it when the device is made.
#[cfg_attr(not(all(feature = "dlss", windows)), allow(unused_variables))]
pub fn upscaler_instance_extensions(library: &VulkanLibrary) -> InstanceExtensions {
    #[cfg(all(feature = "dlss", windows))]
    match super::dlss::instance_extensions() {
        Ok(names) => {
            tracing::info!("DLSS: NGX asks the instance for {names:?}");
            return InstanceExtensions::from_iter(names.iter().map(String::as_str))
                .intersection(library.supported_extensions());
        }
        Err(reason) => tracing::info!("DLSS: NGX's instance query failed: {reason}"),
    }
    InstanceExtensions::empty()
}

/// The device extensions NGX asks of `physical_device` for DLSS, or why DLSS
/// cannot run on it.
///
/// NGX is asked only of an NVIDIA device; of any other the reason is the
/// vendor. The device is made through vulkano 0.35, so an extension it cannot
/// name cannot be enabled, and DLSS reports it rather than the device being
/// made some other way. The instance's half is checked here too, against what
/// the instance was made with, since an instance made without
/// [`upscaler_instance_extensions`] never asked.
#[cfg(all(feature = "dlss", windows))]
fn dlss_requirements(physical_device: &Arc<PhysicalDevice>) -> Result<DeviceExtensions, Arc<str>> {
    use super::dlss;

    let properties = physical_device.properties();
    if properties.vendor_id != dlss::NVIDIA {
        return Err(Arc::from(format!(
            "DLSS runs on NVIDIA RTX GPUs only, and this is {}",
            properties.device_name
        )));
    }
    let made_with = physical_device.instance().enabled_extensions();
    let names = dlss::instance_extensions()
        .map_err(|reason| Arc::from(format!("NGX's instance query failed: {reason}")))?;
    for name in names {
        let wanted = InstanceExtensions::from_iter([name.as_str()]);
        if wanted.is_empty() || !made_with.contains(&wanted) {
            return Err(Arc::from(format!(
                "the instance was made without {name}, which NGX asks for"
            )));
        }
    }
    let names = dlss::device_extensions(physical_device)
        .map_err(|reason| Arc::from(format!("NGX's device query failed: {reason}")))?;
    tracing::info!("DLSS: NGX asks the device for {names:?}");
    let supported = physical_device.supported_extensions();
    let mut extensions = DeviceExtensions::empty();
    for name in names {
        let wanted = DeviceExtensions::from_iter([name.as_str()]);
        if wanted.is_empty() {
            return Err(Arc::from(format!(
                "NGX asks for {name}, which vulkano 0.35 cannot enable"
            )));
        }
        if !supported.contains(&wanted) {
            return Err(Arc::from(format!(
                "NGX asks for {name}, which this device does not have"
            )));
        }
        extensions = extensions.union(&wanted);
    }
    Ok(extensions)
}

/// Whether the device can build acceleration structures and trace ray queries
/// against them, or `false` under `ORRIN_RAY_TRACING=0`.
///
/// Ray queries and not ray-tracing pipelines: a query is traced inline from the
/// compute dispatches the frame already is, with no shader binding table and no
/// recursion, so `VK_KHR_ray_tracing_pipeline` is neither asked for nor enabled.
///
/// Vulkan 1.2 is the floor because that is where buffer device addresses are
/// core, and an acceleration structure is built from addresses rather than from
/// bound buffers. A device below it, or one missing either extension — MoltenVK,
/// lavapipe, an integrated part from before 2020 — reports `false` and is drawn
/// for exactly as it was.
fn probe_ray_tracing(physical_device: &Arc<PhysicalDevice>) -> bool {
    // The control every ray-traced feature is measured against, and the way to
    // run the fallback on a machine that has the hardware.
    if std::env::var("ORRIN_RAY_TRACING").is_ok_and(|value| value.trim() == "0") {
        return false;
    }
    let extensions = physical_device.supported_extensions();
    let features = physical_device.supported_features();
    physical_device.api_version() >= Version::V1_2
        && extensions.khr_acceleration_structure
        && extensions.khr_ray_query
        && extensions.khr_deferred_host_operations
        && features.acceleration_structure
        && features.ray_query
        && features.buffer_device_address
        // A hit reads the maps of whichever material it lands on, which is a
        // different texture for every ray in a dispatch: the one place in the
        // renderer an index into the texture array is not uniform across a
        // draw.
        && features.shader_sampled_image_array_non_uniform_indexing
}

/// Whether the deferred path can put its G-buffer at two samples, or the first
/// thing it lacks.
///
/// Sample-rate shading, because lighting an edge's samples apart is what the
/// samples are for; the standard sample locations, because the resolve takes
/// the mean of two samples as the pixel centre's depth; and two samples of
/// every target in the shape the frame uses it, attached and sampled. The
/// surface target is asked in its multisampled format, a sixteen-bit UNORM:
/// the integer one would need `framebufferIntegerColorSampleCounts` above one,
/// which many drivers do not report (`vulkan::gbuffer`).
fn probe_deferred_msaa(physical_device: &Arc<PhysicalDevice>) -> Result<(), String> {
    use vulkano::image::{ImageFormatInfo, ImageUsage, SampleCounts};

    if !physical_device.supported_features().sample_rate_shading {
        return Err("sample-rate shading".into());
    }
    if !physical_device.properties().standard_sample_locations {
        return Err("the standard sample locations".into());
    }
    let two_samples = |format, usage| {
        physical_device
            .image_format_properties(ImageFormatInfo {
                format: vk_format(format),
                usage: usage | ImageUsage::SAMPLED,
                ..Default::default()
            })
            .ok()
            .flatten()
            .is_some_and(|properties| properties.sample_counts.contains(SampleCounts::SAMPLE_2))
    };
    for format in super::gbuffer::MSAA_COLOR_FORMATS {
        if !two_samples(format, ImageUsage::COLOR_ATTACHMENT) {
            return Err(format!("two samples of a {format:?} target"));
        }
    }
    let depth = super::gbuffer::MSAA_DEPTH_FORMAT;
    if !two_samples(depth, ImageUsage::DEPTH_STENCIL_ATTACHMENT) {
        return Err(format!("two samples of a {depth:?} depth"));
    }
    Ok(())
}

/// Whether the separated samples' format, and SMAA 4x's speed and distance
/// beside them, can be written as storage images and sampled, which Vulkan's
/// mandatory-format table does not promise for any of them.
fn probe_deferred_smaa(physical_device: &Arc<PhysicalDevice>) -> bool {
    use vulkano::format::FormatFeatures;
    [
        super::smaa::SEPARATED_FORMAT,
        super::smaa::SPEED_FORMAT,
        super::smaa::DEPTH_FORMAT,
    ]
    .into_iter()
    .all(|format| {
        physical_device
            .format_properties(vk_format(format))
            .is_ok_and(|properties| {
                properties
                    .optimal_tiling_features
                    .contains(FormatFeatures::STORAGE_IMAGE | FormatFeatures::SAMPLED_IMAGE)
            })
    })
}

/// The device's queue families, read for [`transfer_slot`].
fn select_transfer(
    physical_device: &Arc<PhysicalDevice>,
    graphics: u32,
    compute: Option<u32>,
) -> Option<(u32, u32)> {
    // The control the transfer path is measured against, and the way to run
    // the fallback on a device that has a family to spare — which the fallback
    // needs, since the machines that only have one family are not the ones most
    // of this is tested on.
    if std::env::var("ORRIN_TRANSFER_QUEUE").is_ok_and(|value| value.trim() == "0") {
        return None;
    }
    let families: Vec<(QueueFlags, u32)> = physical_device
        .queue_family_properties()
        .iter()
        .map(|family| (family.queue_flags, family.queue_count))
        .collect();
    transfer_slot(&families, graphics, compute)
}

/// Which family uploads go to, and which queue within it, as `(family, index)`.
///
/// By capability and never by index. A transfer-only family is a copy engine of
/// its own and is preferred. Failing that, a compute-and-transfer family without
/// graphics, on a queue the async compute tail is not using — the next one when
/// it shares the family, since one queue for both would put every upload behind
/// the frame's compute tail. `None` when nothing qualifies, which is the
/// graphics-queue fallback: one family that does everything, as MoltenVK,
/// lavapipe and most integrated parts have.
fn transfer_slot(
    families: &[(QueueFlags, u32)],
    graphics: u32,
    compute: Option<u32>,
) -> Option<(u32, u32)> {
    let candidate = |(index, &(flags, count)): (usize, &(QueueFlags, u32))| {
        let family = index as u32;
        let copies = flags.intersects(QueueFlags::TRANSFER | QueueFlags::COMPUTE);
        if family == graphics || !copies || flags.intersects(QueueFlags::GRAPHICS) {
            return None;
        }
        let queue = u32::from(compute == Some(family));
        (queue < count).then_some((family, queue))
    };
    let dedicated = families.iter().enumerate().find(|(_, (flags, _))| {
        flags.contains(QueueFlags::TRANSFER) && !flags.intersects(QueueFlags::COMPUTE)
    });
    dedicated
        .and_then(candidate)
        .or_else(|| families.iter().enumerate().find_map(candidate))
}

fn select_physical_device(
    instance: &Arc<Instance>,
    surface: Option<&Arc<Surface>>,
    extensions: &DeviceExtensions,
) -> (Arc<PhysicalDevice>, u32) {
    instance
        .enumerate_physical_devices()
        .expect("failed to enumerate physical devices")
        .filter(|p| p.supported_extensions().contains(extensions))
        .filter_map(|p| {
            p.queue_family_properties()
                .iter()
                .enumerate()
                .position(|(i, q)| {
                    q.queue_flags.intersects(QueueFlags::GRAPHICS)
                        // A graphics queue is the whole requirement offscreen.
                        // Presentation support is a property of a surface, and
                        // there is no surface to hold it against.
                        && surface.is_none_or(|surface| {
                            p.surface_support(i as u32, surface).unwrap_or(false)
                        })
                })
                .map(|i| (p, i as u32))
        })
        .min_by_key(|(p, _)| match p.properties().device_type {
            PhysicalDeviceType::DiscreteGpu => 0,
            PhysicalDeviceType::IntegratedGpu => 1,
            PhysicalDeviceType::VirtualGpu => 2,
            PhysicalDeviceType::Cpu => 3,
            _ => 4,
        })
        .expect("no suitable physical device found")
}

/// Fail at startup if the frame's packed colour format cannot back a storage
/// image on this device.
///
/// [`HDR_FORMAT`](super::hdr::HDR_FORMAT) is what most of the optical chain
/// reads and writes, and roughly half of those passes are compute passes writing
/// it as a storage image. Vulkan's mandatory-format table guarantees
/// `B10G11R11_UFLOAT_PACK32` as a sampled image and a colour attachment but *not*
/// as a storage image — in practice every desktop driver supports it, and the
/// halved bandwidth is worth more than any other single change in the frame.
///
/// Checked here, once, rather than left to surface as a descriptor-write failure
/// deep inside the first frame that runs bloom. If this ever fires on real
/// hardware the fix is to make the format a device-chosen field of `FrameConfig`
/// and compile a second set of compute shaders for the wide format — which is
/// why the assertion says so.
fn assert_packed_color_is_storable(device: &Arc<Device>) {
    let supported = device
        .physical_device()
        .format_properties(vk_format(super::hdr::HDR_FORMAT))
        .map(|properties| {
            properties
                .optimal_tiling_features
                .contains(vulkano::format::FormatFeatures::STORAGE_IMAGE)
        })
        .unwrap_or(false);

    assert!(
        supported,
        "this device cannot use {:?} as a storage image, which the frame's \
         colour chain requires. Vulkan does not mandate it, though every \
         desktop driver provides it; supporting such a device means making the \
         colour format a device-chosen `FrameConfig` field and building the \
         compute passes against both formats.",
        super::hdr::HDR_FORMAT,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const GCT: QueueFlags = QueueFlags::GRAPHICS
        .union(QueueFlags::COMPUTE)
        .union(QueueFlags::TRANSFER);
    const CT: QueueFlags = QueueFlags::COMPUTE.union(QueueFlags::TRANSFER);

    /// RDNA under RADV: one combined family, four compute-and-transfer queues.
    /// Async compute takes the first of those, so uploads take the second — the
    /// two must not share a queue, or the upload serialises behind the frame's
    /// compute tail.
    #[test]
    fn beside_async_compute_uploads_take_the_next_queue_of_its_family() {
        let families = [(GCT, 1), (CT, 4), (QueueFlags::VIDEO_DECODE, 1)];
        assert_eq!(transfer_slot(&families, 0, Some(1)), Some((1, 1)));
    }

    /// A transfer-only family is a copy engine of its own, and is preferred over
    /// a compute family even when one is free.
    #[test]
    fn a_dedicated_copy_engine_is_preferred() {
        let families = [(GCT, 1), (CT, 2), (QueueFlags::TRANSFER, 2)];
        assert_eq!(transfer_slot(&families, 0, Some(1)), Some((2, 0)));
        assert_eq!(transfer_slot(&families, 0, None), Some((2, 0)));
    }

    /// A compute family nobody else uses can carry the uploads on its first
    /// queue.
    #[test]
    fn without_async_compute_a_compute_family_carries_uploads() {
        let families = [(GCT, 1), (CT, 1)];
        assert_eq!(transfer_slot(&families, 0, None), Some((1, 0)));
    }

    /// The fallback: one family that does everything (MoltenVK, lavapipe, an
    /// iGPU), or a compute family with no queue to spare. Uploads then go on
    /// the graphics queue, which needs no ownership transfer at all.
    #[test]
    fn with_nothing_to_spare_uploads_stay_on_the_graphics_queue() {
        assert_eq!(transfer_slot(&[(GCT, 4)], 0, None), None);
        assert_eq!(transfer_slot(&[(GCT, 1), (CT, 1)], 0, Some(1)), None);
    }
}
