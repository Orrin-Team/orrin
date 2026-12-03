//! Per-object matrices that live on the GPU between frames.
//!
//! Every geometry pass reads the same two matrices per object — the model and
//! where the object stood last frame. The normal matrix is derived from the
//! model in the vertex shader (`normal_matrix.glsl`) rather than carried. The old shape wrote
//! all three into a fresh streaming buffer every frame, once per *list the object
//! appeared in*: an object the camera can see that also casts into four cascades
//! was written five times, 192 bytes each, whether or not it had moved since the
//! last frame. A static scene paid full upload bandwidth for matrices that were
//! bit-for-bit what the GPU already held.
//!
//! Here the rows are a device-local buffer indexed by *entity slot*, which is
//! stable for as long as the entity lives, so:
//!
//! - an object occupies one row no matter how many lists draw it, and
//! - a row is written only on the frames where its matrices actually changed.
//!
//! What each list carries instead is four bytes per entry — the row number — in
//! [`InstanceLists`], which is still streamed per frame because the lists
//! themselves change every frame. The vertex shaders gained one indirection for
//! it: `objects[instances[push.object_base + gl_InstanceIndex]]` rather than
//! `objects[push.object_base + gl_InstanceIndex]`.
//!
//! # Why a staged copy rather than a mapped write
//!
//! The rows outlive the frame that wrote them, so writing them in place would be
//! writing memory the previous frame may still be reading — `render_frame` only
//! calls `cleanup_finished` and never waits, so the CPU is free to record frame
//! N+1 while the GPU executes frame N. Instead the dirty rows go into a
//! per-frame staging subbuffer, which the allocator recycles only once the GPU
//! is done with it, and a `copy_buffer` moves them across. The copy is the
//! body of the graph's `object_rows` node, which declares it a transfer write
//! of `object_transforms`, so the compiler orders it after the previous
//! frame's readers of the rows and before this frame's. Recorded at the top of
//! the command buffer with no node, it was ordered against neither: position in
//! a command buffer is not synchronisation.

use bytemuck::Zeroable;
use glam::Mat4;

use crate::gfx::RenderItem;
use crate::gfx::graph::BufferUsage;
use crate::gfx::rhi::{
    BlockKind, BufferCopy, BufferDesc, BufferId, Device, Encoder, MemoryLocation,
};

/// Per-object transforms, indexed through [`InstanceLists`] from a storage
/// buffer. std430 matches this `#[repr(C)]` layout exactly because every field
/// is an array of `vec4`s.
///
/// Each matrix is its top three *rows*. A world transform is affine, so the
/// fourth row is always `(0, 0, 0, 1)` and `affine` in `object.glsl` supplies
/// it; storing columns instead would leave the translation spread across the
/// three vectors that were kept and the constant row as the one dropped, which
/// is the same 48 bytes and a transpose in every vertex shader.
#[derive(bytemuck::Pod, bytemuck::Zeroable, Clone, Copy)]
#[repr(C)]
pub(super) struct GpuObject {
    model: [[f32; 4]; 3],
    /// Last frame's `model`, for the motion vector the prepass writes. Uploaded
    /// for every pass rather than only the one that reads it: the buffer is
    /// shared, so the row's stride is shared too, and a second layout for the
    /// passes that ignore this field would be two ways for one object row to be
    /// wrong.
    prev_model: [[f32; 4]; 3],
    /// `[0]` is the light channels the object is in and `[1]` where a skinned
    /// mesh's last pose is (see `skin`). A word of its own costs
    /// the row sixteen bytes rather than four, because std430 rounds the
    /// struct up to the alignment of the vectors beside it.
    flags: [u32; 4],
}

impl GpuObject {
    /// `skinned` is where a skinned mesh's last pose is, as `prepass.vert`
    /// reads it, and zero for a rigid one.
    pub(super) fn new(model: &Mat4, prev_model: &Mat4, channels: u32, skinned: u32) -> Self {
        Self {
            model: affine_rows(model),
            prev_model: affine_rows(prev_model),
            flags: [channels, skinned, 0, 0],
        }
    }
}

fn affine_rows(m: &Mat4) -> [[f32; 4]; 3] {
    debug_assert_eq!(m.row(3), glam::Vec4::W, "an object matrix must be affine");
    [
        m.row(0).to_array(),
        m.row(1).to_array(),
        m.row(2).to_array(),
    ]
}

/// How many rows a fresh store holds before the first growth. Large enough that
/// the built-in scenes never reallocate and small enough to be noise on a device
/// that only ever draws a handful of objects.
const INITIAL_ROWS: u32 = 1024;

/// What the GPU is believed to hold for one row.
///
/// The two source matrices rather than the packed [`GpuObject`], because these
/// are what the dirty test compares and `normal_matrix` is a function of `model`
/// — if the model matrix is unchanged the inverse-transpose is too, so storing
/// it would be a third of the memory for none of the answer.
///
/// Deliberately *not* keyed by entity generation. A slot reused by a different
/// entity that happens to stand exactly where the last one did needs no upload:
/// the row's contents are fully determined by this pair, so equal pairs mean the
/// row on the GPU is already right, whoever put it there.
#[derive(Clone, Copy, PartialEq)]
struct Resident {
    model: Mat4,
    prev_model: Mat4,
    channels: u32,
    skinned: u32,
}

/// One entry of a draw order: which object row to draw, and which material to
/// draw it with.
///
/// The material rides here rather than in a push constant because a multi-draw
/// has no per-draw push — every batch of a pipeline variant is one command, and
/// the only thing that varies between them that a shader can read is what the
/// instance points at. The blended queues' host-written orders use the same
/// pairs, so that one vertex shader serves every queue. See [`cull`](super::cull).
#[derive(bytemuck::Pod, bytemuck::Zeroable, Clone, Copy)]
#[repr(C)]
pub(super) struct InstanceEntry {
    pub row: u32,
    pub material: u32,
}

/// This frame's draw-order lists, as row numbers into [`InstanceStore`], and
/// where each list's block begins.
///
/// One buffer for every geometry pass in the frame, which is what
/// `instance_index` says in the graph. The opaque camera list indexes from zero
/// and needs no base.
pub(super) struct InstanceLists {
    pub indices: BufferId,
    /// Where the blended items' indices start.
    pub transparent_base: u32,
    /// Where the refractive items' indices start.
    pub refractive_base: u32,
}

/// The persistent row buffer, plus the mirror the dirty test reads.
pub(super) struct InstanceStore {
    /// Device-local, `TRANSFER_DST`: written only by the staged copy below.
    rows: BufferId,
    /// How many rows `rows` holds. Kept alongside rather than read back off the
    /// buffer so that growth is a comparison against a `u32` slot.
    capacity: u32,
    /// What the GPU holds, per row, or `None` for a row never written. Indexed
    /// exactly as `rows` is.
    resident: Vec<Option<Resident>>,
    /// Reused each frame for the dirty rows and for the row numbers each list
    /// draws, so a frame that moves nothing allocates nothing.
    staged: Vec<GpuObject>,
    entries: Vec<InstanceEntry>,
    /// This frame's copy into `rows`: the staging block, and one region per run
    /// of dirty rows, empty when nothing moved. Decided by [`Self::sync`] and
    /// recorded by [`Self::record_copy`] where the graph schedules it.
    staging: Option<BufferId>,
    regions: Vec<BufferCopy>,
}

impl InstanceStore {
    pub(super) fn new(device: &Device) -> Self {
        Self {
            rows: allocate_rows(device, INITIAL_ROWS),
            capacity: INITIAL_ROWS,
            resident: vec![None; INITIAL_ROWS as usize],
            staged: Vec::new(),
            entries: Vec::new(),
            staging: None,
            regions: Vec::new(),
        }
    }

    /// The row buffer every geometry pass binds. Valid only after [`Self::sync`]
    /// has run for this frame, which is where a growth would have replaced it.
    pub(super) fn rows(&self) -> BufferId {
        self.rows
    }

    /// Decide what brings the GPU's rows up to date with `items`, for
    /// [`Self::record_copy`] to record.
    ///
    /// Returns how many rows had to be written, which is what the perf harness
    /// reads to tell a static scene from a moving one.
    pub(super) fn sync(
        &mut self,
        device: &Device,
        items: &[RenderItem],
        skinned: impl Fn(u32) -> u32,
    ) -> usize {
        self.staging = None;
        self.regions.clear();

        // Growth first, because the dirty test below is against the mirror this
        // may have just cleared. `+ 1` since `instance` is an index.
        let needed = items
            .iter()
            .map(|item| item.instance + 1)
            .max()
            .unwrap_or(0);
        if needed > self.capacity {
            // Next power of two, so a scene that spawns steadily reallocates a
            // logarithmic number of times rather than once per growth.
            let capacity = needed.next_power_of_two();
            device.destroy_buffer(self.rows);
            self.rows = allocate_rows(device, capacity);
            self.capacity = capacity;
            // A new buffer holds nothing, so every row is dirty again. Cleared
            // rather than resized: the old contents describe the old buffer.
            self.resident.clear();
            self.resident.resize(capacity as usize, None);
        }

        // The dirty rows, packed into the staging buffer in the order they are
        // found, each remembering which row it is bound for.
        let mut dirty: Vec<(u32, GpuObject)> = Vec::new();
        for item in items {
            let slot = item.instance as usize;
            let current = Resident {
                model: item.model,
                prev_model: item.prev_model,
                channels: item.channels,
                skinned: skinned(item.mesh.0),
            };
            if self.resident[slot] == Some(current) {
                continue;
            }
            self.resident[slot] = Some(current);
            dirty.push((
                item.instance,
                GpuObject::new(
                    &item.model,
                    &item.prev_model,
                    item.channels,
                    current.skinned,
                ),
            ));
        }

        if dirty.is_empty() {
            return 0;
        }

        // Sorted so that rows adjacent on the GPU are adjacent in the staging
        // buffer too, which is what lets the run-coalescing below turn a scene
        // that moved wholesale into one region rather than thousands.
        dirty.sort_unstable_by_key(|&(slot, _)| slot);

        self.staged.clear();
        self.staged.extend(dirty.iter().map(|&(_, row)| row));
        self.staging =
            Some(device.upload_block(BlockKind::Staging, bytemuck::cast_slice(&self.staged)));

        // One region per maximal run of consecutive rows. A frame in which
        // nothing moved records no copy at all; one in which everything moved
        // records a single region.
        let row_bytes = std::mem::size_of::<GpuObject>() as u64;
        let mut start = 0usize;
        while start < dirty.len() {
            let mut end = start + 1;
            while end < dirty.len() && dirty[end].0 == dirty[end - 1].0 + 1 {
                end += 1;
            }
            self.regions.push(BufferCopy {
                src_offset: start as u64 * row_bytes,
                dst_offset: u64::from(dirty[start].0) * row_bytes,
                size: (end - start) as u64 * row_bytes,
            });
            start = end;
        }

        dirty.len()
    }

    /// The copy [`Self::sync`] decided on, if anything moved.
    pub(super) fn record_copy(&self, encoder: &mut Encoder) {
        if let Some(staging) = self.staging {
            encoder.copy_buffer(staging, self.rows, &self.regions);
        }
    }

    /// Write this frame's blended draw orders as row numbers: the transparent
    /// list, then the refractive one, and the returned bases say where. The
    /// opaque orders are not here — the cull dispatch writes those, into a
    /// buffer of its own. One buffer for both blended lists rather than one each
    /// is what keeps `blended_instance_index` a single resource in the graph
    /// rather than a convenient fiction.
    pub(super) fn upload_lists(
        &mut self,
        device: &Device,
        transparent: crate::gfx::DrawList<'_>,
        refractive: crate::gfx::DrawList<'_>,
    ) -> InstanceLists {
        let entries = &mut self.entries;
        entries.clear();
        let push = |entries: &mut Vec<InstanceEntry>, list: &crate::gfx::DrawList<'_>| {
            for i in 0..list.len() {
                let item = list.item(i);
                entries.push(InstanceEntry {
                    row: item.instance,
                    material: item.material.0,
                });
            }
        };

        let transparent_base = entries.len() as u32;
        push(entries, &transparent);
        let refractive_base = entries.len() as u32;
        push(entries, &refractive);

        // A zero-length buffer is not one a descriptor can bind, and an empty
        // scene still needs one, so it is padded to a single unread entry.
        if entries.is_empty() {
            entries.push(InstanceEntry::zeroed());
        }
        InstanceLists {
            indices: device.upload_block(BlockKind::Storage, bytemuck::cast_slice(entries)),
            transparent_base,
            refractive_base,
        }
    }
}

/// Device-local rows, written only by the staged copy in [`InstanceStore::sync`].
fn allocate_rows(device: &Device, rows: u32) -> BufferId {
    device.create_buffer(BufferDesc {
        size: u64::from(rows) * std::mem::size_of::<GpuObject>() as u64,
        usage: BufferUsage::STORAGE_BUFFER | BufferUsage::TRANSFER_DST,
        location: MemoryLocation::GpuOnly,
    })
}

#[cfg(test)]
mod tests {
    use glam::{Mat3, Quat, Vec3};

    use super::*;
    use crate::scene::Transform;

    /// `normal_matrix` in `normal_matrix.glsl`, here so its algebra can be
    /// asserted without a GPU. The two are a lock-step pair.
    fn shader_normal_matrix(model: &Mat4) -> Mat3 {
        let m = Mat3::from_mat4(*model);
        let cofactor = Mat3::from_cols(
            m.y_axis.cross(m.z_axis),
            m.z_axis.cross(m.x_axis),
            m.x_axis.cross(m.y_axis),
        );
        cofactor * m.determinant().signum_or_zero()
    }

    trait SignumOrZero {
        fn signum_or_zero(self) -> f32;
    }

    /// GLSL's `sign`, which is zero at zero where Rust's `signum` is one.
    impl SignumOrZero for f32 {
        fn signum_or_zero(self) -> f32 {
            if self == 0.0 { 0.0 } else { self.signum() }
        }
    }

    fn assert_same_direction(a: Vec3, b: Vec3) {
        assert!(
            (a.normalize() - b.normalize()).length() < 1e-5,
            "{a} and {b} point different ways",
        );
    }

    /// The shader's matrix differs from the inverse-transpose by a positive
    /// scale only, which the shader's `normalize` removes — so wherever the
    /// `R * S^-1` closed form was valid, the lit normal is the same.
    #[test]
    fn the_normal_matrix_matches_the_closed_form_for_a_trs() {
        let transform = Transform {
            translation: Vec3::new(3.0, -2.0, 7.0),
            rotation: Quat::from_euler(glam::EulerRot::YXZ, 0.6, -1.1, 0.3),
            scale: Vec3::new(0.5, 4.0, 2.0),
        };
        let oracle =
            Mat3::from_quat(transform.rotation) * Mat3::from_diagonal(transform.scale.recip());
        let derived = shader_normal_matrix(&transform.matrix());
        for normal in [Vec3::X, Vec3::Y, Vec3::Z, Vec3::new(0.3, -0.8, 0.5)] {
            assert_same_direction(derived * normal, oracle * normal);
        }
    }

    /// The cofactor matrix is the inverse-transpose times the determinant, and
    /// a mirrored transform's determinant is negative — without the sign every
    /// normal on a mirrored object would face inward.
    #[test]
    fn a_mirrored_transform_keeps_its_normals_facing_out() {
        let mirrored = Transform {
            rotation: Quat::from_rotation_y(0.4),
            scale: Vec3::new(-1.0, 2.0, 1.0),
            ..Default::default()
        }
        .matrix();
        let oracle = Mat3::from_mat4(mirrored).inverse().transpose();
        let derived = shader_normal_matrix(&mirrored);
        for normal in [Vec3::X, Vec3::Y, Vec3::Z] {
            assert_same_direction(derived * normal, oracle * normal);
        }
    }

    /// Two affine matrices per row at three `vec4`s each, and std430 lays them
    /// out with no padding — the stride every `Object` declaration in the
    /// shaders has to agree with.
    #[test]
    fn an_object_row_is_two_affine_matrices_and_a_word_of_flags() {
        assert_eq!(std::mem::size_of::<GpuObject>(), 112);
    }

    /// `affine` in `object.glsl`, here so the packing can be asserted without a
    /// GPU. The two are a lock-step pair.
    fn shader_affine(rows: &[[f32; 4]; 3]) -> Mat4 {
        Mat4::from_cols_array_2d(&[
            [rows[0][0], rows[1][0], rows[2][0], 0.0],
            [rows[0][1], rows[1][1], rows[2][1], 0.0],
            [rows[0][2], rows[1][2], rows[2][2], 0.0],
            [rows[0][3], rows[1][3], rows[2][3], 1.0],
        ])
    }

    /// Bit for bit, not approximately: the prepass and the forward pass test
    /// depth `EQUAL` against each other, and both rebuild the matrix from this
    /// row, so the row has to be the matrix rather than a rounding of it.
    #[test]
    fn a_row_rebuilds_its_matrices_exactly() {
        let trs = Transform {
            translation: Vec3::new(3.0, -2.0, 7.0),
            rotation: Quat::from_euler(glam::EulerRot::YXZ, 0.6, -1.1, 0.3),
            scale: Vec3::new(0.5, 4.0, 2.0),
        }
        .matrix();
        let sheared = Mat4::from_cols_array_2d(&[
            [1.0, 0.0, 0.0, 0.0],
            [0.7, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [-4.0, 0.5, 9.0, 1.0],
        ]);
        let row = GpuObject::new(&trs, &sheared, 0, 0);
        assert_eq!(shader_affine(&row.model), trs);
        assert_eq!(shader_affine(&row.prev_model), sheared);
    }
}
