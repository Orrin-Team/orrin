//! Compiled artifacts on disk, named by what went into them.
//!
//! A key is a hash of the importer's name and version, the canonical import
//! settings and every byte the importer reads — the source and, for a glTF, the
//! buffers beside it. Same inputs, same file; change any of them and the key
//! moves, which is the whole of the invalidation scheme. Nothing is ever
//! overwritten in place and nothing needs deleting for correctness: the
//! directory is disposable, and removing it costs one reimport.
//!
//! **The hash is xxh3-128, not BLAKE3 or SHA-2.** Today the only writer is this
//! machine's own importer, so the key has to tell inputs apart and nothing
//! more, and xxh3 does that at memory speed with a dependency that has none of
//! its own. A shared team cache (architecture §5.1) makes the key a trust
//! boundary — a crafted collision would let one machine's artifact stand in for
//! another's — and that is when this becomes a cryptographic hash. Because the
//! cache is disposable, the switch costs one reimport and no migration.
//!
//! **A texture is a KTX2 file; a mesh is the engine's own layout; a surface
//! shader is its own checked artifact.** A texture
//! artifact holds its whole mip chain in the format the GPU samples — BC7 or
//! BC5 where the device has block compression, RGBA8 where it does not (see
//! `asset_db::texture`) — in the standard container, so it opens in KTX tools
//! (see `asset_db::ktx`). A mesh is its vertices and indices exactly as
//! [`CpuMesh`] holds them, behind a short header, and then its skin and clips
//! where it has them; no standard container is worth a parser for that. What the cache saves is the work: a decode, a mip
//! chain and a compression are tens of milliseconds to seconds where reading
//! the artifact is a copy. When a layout changes, [`FORMAT`] moves, which
//! reimports everything once. A surface shader is the
//! [`SurfaceArtifact`] an exported game loads, encoded by `gfx::surface`
//! behind its own magic, version and integrity hash; what it saves is a
//! compile, a third of a second a shader.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use xxhash_rust::xxh3::Xxh3;

use super::ktx;
use crate::geom::Aabb;
use crate::gfx::surface::SurfaceArtifact;
use crate::gfx::thumbnail::{Pixels, Thumbnail};
use crate::gfx::{TexelFormat, Vertex};
use crate::scene::CpuMesh;
use crate::scene::animation::{
    Clip, Influence, Interpolation, Joint, MeshAnimation, Property, Skeleton, Skin, Track,
};

/// The artifact layout's version, hashed into every key: bumping it makes every
/// existing artifact unreachable rather than misread.
pub const FORMAT: u32 = 2;

/// The hash of everything an artifact was built from, and its file name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CacheKey(pub u128);

impl std::fmt::Display for CacheKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:032x}", self.0)
    }
}

/// One importer: its name, and a version bumped whenever its output for the
/// same input changes.
#[derive(Clone, Copy, Debug)]
pub struct Importer {
    pub name: &'static str,
    pub version: u32,
}

/// The key for `importer` run with `settings` over `inputs`, each a name and
/// its bytes, in the order the importer reads them.
///
/// Every field is length-prefixed, so no two different input lists can hash
/// the same stream.
pub fn key(importer: Importer, settings: &str, inputs: &[(&str, &[u8])]) -> CacheKey {
    let mut hasher = Xxh3::new();
    let mut field = |bytes: &[u8]| {
        hasher.update(&(bytes.len() as u64).to_le_bytes());
        hasher.update(bytes);
    };
    field(&FORMAT.to_le_bytes());
    field(importer.name.as_bytes());
    field(&importer.version.to_le_bytes());
    field(settings.as_bytes());
    field(&(inputs.len() as u64).to_le_bytes());
    for (name, bytes) in inputs {
        field(name.as_bytes());
        field(bytes);
    }
    CacheKey(hasher.digest128())
}

/// What a thumbnail file starts with, then its edge as a `u32` and its layout.
const THUMBNAIL: &[u8; 4] = b"ORRT";
const GREY_ALPHA: u8 = 1;
const RGBA: u8 = 2;

/// What every artifact file starts with.
const MAGIC: &[u8; 4] = b"ORRA";
const MESH: u8 = 2;
/// Magic, format, kind and three bytes of padding.
const HEADER: usize = 12;
/// `f32`s per vertex: position, normal, colour, uv, tangent.
const VERTEX_FLOATS: usize = 15;

/// A texture artifact is exactly what the backend uploads.
pub type TextureArtifact = crate::gfx::TextureLevels;

/// What an importer produces and the cache stores.
#[derive(Clone)]
pub enum Artifact {
    Texture(TextureArtifact),
    Mesh(CpuMesh),
    Shader(SurfaceArtifact),
}

impl std::fmt::Debug for Artifact {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Texture(t) => write!(
                f,
                "Texture({}x{} {:?}, {} levels)",
                t.width,
                t.height,
                t.format,
                t.levels.len()
            ),
            Self::Mesh(m) => write!(
                f,
                "Mesh({} vertices, {} indices)",
                m.vertices.len(),
                m.indices.len()
            ),
            Self::Shader(s) => write!(
                f,
                "Shader({} parameters, {} variants)",
                s.params.params.len(),
                s.variants.len()
            ),
        }
    }
}

impl Artifact {
    pub fn encode(&self) -> Vec<u8> {
        let mesh = match self {
            Self::Texture(texture) => return ktx::write(texture),
            Self::Shader(shader) => return shader.encode(),
            Self::Mesh(mesh) => mesh,
        };
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&FORMAT.to_le_bytes());
        out.extend_from_slice(&[MESH, 0, 0, 0]);
        out.extend_from_slice(&(mesh.vertices.len() as u32).to_le_bytes());
        out.extend_from_slice(&(mesh.indices.len() as u32).to_le_bytes());
        out.reserve(mesh.vertices.len() * VERTEX_FLOATS * 4 + mesh.indices.len() * 4);
        for vertex in &mesh.vertices {
            for float in vertex_floats(vertex) {
                out.extend_from_slice(&float.to_le_bytes());
            }
        }
        for index in &mesh.indices {
            out.extend_from_slice(&index.to_le_bytes());
        }
        let mut animation = Vec::new();
        if let Some(clips) = &mesh.animation {
            write_animation(&mut animation, clips);
        }
        out.extend_from_slice(&(animation.len() as u32).to_le_bytes());
        out.extend_from_slice(&animation);
        out
    }

    /// Read an artifact back. A file that is short, from another layout or
    /// otherwise not one of ours is an error, never a panic: the directory is
    /// one a person can delete files from by hand.
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.starts_with(&ktx::IDENTIFIER) {
            return ktx::read(bytes).map(Self::Texture);
        }
        if bytes.starts_with(&SurfaceArtifact::MAGIC) {
            return SurfaceArtifact::decode(bytes)
                .map(Self::Shader)
                .map_err(|error| error.to_string());
        }
        if bytes.len() < 4 || &bytes[..4] != MAGIC {
            return Err("not an Orrin cache artifact".to_owned());
        }
        let mut reader = Reader { bytes, at: 4 };
        let format = reader.u32()?;
        if format != FORMAT {
            return Err(format!(
                "written by artifact format {format}, and this engine reads format {FORMAT}"
            ));
        }
        let kind = reader.take(4)?[0];
        debug_assert_eq!(reader.at, HEADER);
        let artifact = match kind {
            MESH => {
                let vertex_count = reader.u32()? as usize;
                let index_count = reader.u32()? as usize;
                let floats = reader.take(
                    vertex_count
                        .checked_mul(VERTEX_FLOATS * 4)
                        .ok_or_else(cut_short)?,
                )?;
                let vertices = floats
                    .as_chunks::<{ VERTEX_FLOATS * 4 }>()
                    .0
                    .iter()
                    .map(|chunk| {
                        let f = |i: usize| {
                            f32::from_le_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap())
                        };
                        Vertex {
                            position: [f(0), f(1), f(2)],
                            normal: [f(3), f(4), f(5)],
                            color: [f(6), f(7), f(8)],
                            uv: [f(9), f(10)],
                            tangent: [f(11), f(12), f(13), f(14)],
                        }
                    })
                    .collect();
                let indices = reader
                    .take(index_count.checked_mul(4).ok_or_else(cut_short)?)?
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|chunk| u32::from_le_bytes(*chunk))
                    .collect();
                let mut mesh = CpuMesh::new(vertices, indices);
                let animation = reader.u32()? as usize;
                if animation > 0 {
                    let mut section = Reader {
                        bytes: reader.take(animation)?,
                        at: 0,
                    };
                    mesh.animation = Some(Arc::new(read_animation(&mut section)?));
                    if section.at != section.bytes.len() {
                        return Err("has bytes past the end of its animation".to_owned());
                    }
                }
                Self::Mesh(mesh)
            }
            other => return Err(format!("holds an artifact of unknown kind {other}")),
        };
        if reader.at != bytes.len() {
            return Err("has bytes past the end of its artifact".to_owned());
        }
        Ok(artifact)
    }
}

/// The directory artifacts live in, normally `.orrin/cache/` in the project.
#[derive(Clone, Debug)]
pub struct Cache {
    dir: PathBuf,
}

impl Cache {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn path(&self, key: CacheKey) -> PathBuf {
        self.dir.join(key.to_string())
    }

    /// `None` when there is no artifact for `key`.
    pub fn load(&self, key: CacheKey) -> Option<Result<Artifact, String>> {
        match std::fs::read(self.path(key)) {
            Ok(bytes) => Some(Artifact::decode(&bytes)),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
            Err(error) => Some(Err(error.to_string())),
        }
    }

    /// Write `artifact` under `key`, through a temporary file and a rename, so
    /// a crash or a second process never leaves a half-written artifact under
    /// a name a later run would trust.
    pub fn store(&self, key: CacheKey, artifact: &Artifact) -> Result<(), String> {
        self.write(&self.path(key), &artifact.encode())
    }

    /// The thumbnail stored beside `key`'s artifact, if there is one that reads.
    pub fn load_thumbnail(&self, key: CacheKey) -> Option<Thumbnail> {
        let bytes = std::fs::read(self.thumbnail_path(key)).ok()?;
        let rest = bytes.strip_prefix(THUMBNAIL)?;
        let (size, rest) = rest.split_first_chunk::<4>()?;
        let size = u32::from_le_bytes(*size);
        let (&layout, pixels) = rest.split_first()?;
        let texels = (size as usize).checked_mul(size as usize)?;
        let pixels = match layout {
            GREY_ALPHA if pixels.len() == texels * 2 => Pixels::GreyAlpha(pixels.to_vec()),
            RGBA if pixels.len() == texels * 4 => Pixels::Rgba(pixels.to_vec()),
            _ => return None,
        };
        Some(Thumbnail { size, pixels })
    }

    /// Store `thumbnail` beside `key`'s artifact, the way [`store`](Self::store)
    /// stores the artifact.
    pub fn store_thumbnail(&self, key: CacheKey, thumbnail: &Thumbnail) -> Result<(), String> {
        let (layout, pixels) = match &thumbnail.pixels {
            Pixels::GreyAlpha(pixels) => (GREY_ALPHA, pixels),
            Pixels::Rgba(pixels) => (RGBA, pixels),
        };
        let mut bytes = Vec::with_capacity(THUMBNAIL.len() + 5 + pixels.len());
        bytes.extend_from_slice(THUMBNAIL);
        bytes.extend_from_slice(&thumbnail.size.to_le_bytes());
        bytes.push(layout);
        bytes.extend_from_slice(pixels);
        self.write(&self.thumbnail_path(key), &bytes)
    }

    /// What `key`'s artifact is, read from its header alone: a texture's is a
    /// few dozen bytes into a file of megabytes.
    pub fn summary(&self, key: CacheKey) -> Option<Summary> {
        use std::io::Read;
        let path = self.path(key);
        let bytes = std::fs::metadata(&path).ok()?.len();
        let mut head = [0u8; 48];
        std::fs::File::open(&path)
            .ok()?
            .read_exact(&mut head)
            .ok()?;
        let word = |at: usize| u32::from_le_bytes(head[at..at + 4].try_into().unwrap());
        if head.starts_with(&ktx::IDENTIFIER) {
            return Some(Summary::Texture {
                format: TexelFormat::from_vk_format(word(12))?,
                width: word(20),
                height: word(24),
                levels: word(40),
                bytes,
            });
        }
        (head.starts_with(MAGIC) && head[8] == MESH).then(|| Summary::Mesh {
            vertices: word(HEADER),
            triangles: word(HEADER + 4) / 3,
            bytes,
        })
    }

    fn thumbnail_path(&self, key: CacheKey) -> PathBuf {
        self.path(key).with_extension("thumb")
    }

    fn write(&self, path: &Path, bytes: &[u8]) -> Result<(), String> {
        static TEMPORARY: AtomicU32 = AtomicU32::new(0);
        let failed = |error: std::io::Error| {
            format!(
                "could not write to the asset cache {}: {error}",
                self.dir.display()
            )
        };
        std::fs::create_dir_all(&self.dir).map_err(failed)?;
        let temporary = self.dir.join(format!(
            ".{}.{}-{}",
            path.file_name().unwrap_or_default().to_string_lossy(),
            std::process::id(),
            TEMPORARY.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&temporary, bytes).map_err(failed)?;
        std::fs::rename(&temporary, path).map_err(|error| {
            let _ = std::fs::remove_file(&temporary);
            failed(error)
        })
    }
}

/// What an artifact is, in the numbers a person asks about it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Summary {
    Texture {
        format: TexelFormat,
        width: u32,
        height: u32,
        levels: u32,
        bytes: u64,
    },
    Mesh {
        vertices: u32,
        triangles: u32,
        bytes: u64,
    },
}

fn vertex_floats(vertex: &Vertex) -> impl Iterator<Item = f32> + '_ {
    vertex
        .position
        .into_iter()
        .chain(vertex.normal)
        .chain(vertex.color)
        .chain(vertex.uv)
        .chain(vertex.tangent)
}

fn cut_short() -> String {
    "is cut short".to_owned()
}

/// A cursor over an artifact that fails rather than panics past the end.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, len: usize) -> Result<&'a [u8], String> {
        let end = self.at.checked_add(len).ok_or_else(cut_short)?;
        let slice = self.bytes.get(self.at..end).ok_or_else(cut_short)?;
        self.at = end;
        Ok(slice)
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn floats<const N: usize>(&mut self) -> Result<[f32; N], String> {
        let mut out = [0.0; N];
        for value in &mut out {
            *value = self.f32()?;
        }
        Ok(out)
    }

    fn string(&mut self) -> Result<String, String> {
        let len = self.u32()? as usize;
        String::from_utf8(self.take(len)?.to_vec())
            .map_err(|_| "names something in text that is not UTF-8".to_owned())
    }

    /// A count of items at least `size` bytes each, refused when the rest of
    /// the file could not hold that many — so a corrupt count is an error
    /// rather than an allocation of gigabytes.
    fn count(&mut self, size: usize) -> Result<usize, String> {
        let count = self.u32()? as usize;
        if count.saturating_mul(size) > self.bytes.len() - self.at {
            return Err(cut_short());
        }
        Ok(count)
    }
}

/// A mesh's skin and clips, after its indices. Floats little-endian, names
/// length-prefixed, and every list counted, as the rest of the mesh is.
fn write_animation(out: &mut Vec<u8>, animation: &MeshAnimation) {
    let u32 = |out: &mut Vec<u8>, v: u32| out.extend_from_slice(&v.to_le_bytes());
    let f32s = |out: &mut Vec<u8>, values: &[f32]| {
        for value in values {
            out.extend_from_slice(&value.to_le_bytes());
        }
    };
    let string = |out: &mut Vec<u8>, text: &str| {
        out.extend_from_slice(&(text.len() as u32).to_le_bytes());
        out.extend_from_slice(text.as_bytes());
    };
    match &animation.skin {
        None => out.push(0),
        Some(skin) => {
            out.push(1);
            u32(out, skin.skeleton.joints.len() as u32);
            for (joint, inverse) in skin
                .skeleton
                .joints
                .iter()
                .zip(&skin.skeleton.inverse_binds)
            {
                string(out, &joint.name);
                out.extend_from_slice(&joint.parent.unwrap_or(u16::MAX).to_le_bytes());
                f32s(out, &joint.rest.translation.to_array());
                f32s(out, &joint.rest.rotation.to_array());
                f32s(out, &joint.rest.scale.to_array());
                match joint.offset {
                    None => out.push(0),
                    Some(offset) => {
                        out.push(1);
                        f32s(out, &offset.to_cols_array());
                    }
                }
                f32s(out, &inverse.to_cols_array());
            }
            u32(out, skin.influences.len() as u32);
            for influence in &skin.influences {
                for joint in influence.joints {
                    out.extend_from_slice(&joint.to_le_bytes());
                }
                f32s(out, &influence.weights);
            }
            for bounds in &skin.joint_bounds {
                f32s(out, &bounds.min.to_array());
                f32s(out, &bounds.max.to_array());
            }
        }
    }
    u32(out, animation.clips.len() as u32);
    for clip in &animation.clips {
        string(out, &clip.name);
        u32(out, clip.tracks.len() as u32);
        for track in &clip.tracks {
            string(out, &track.joint);
            out.push(match track.property {
                Property::Translation => 0,
                Property::Rotation => 1,
                Property::Scale => 2,
            });
            out.push(match track.interpolation {
                Interpolation::Step => 0,
                Interpolation::Linear => 1,
                Interpolation::CubicSpline => 2,
            });
            u32(out, track.times.len() as u32);
            f32s(out, &track.times);
            u32(out, track.values.len() as u32);
            for value in &track.values {
                f32s(out, &value.to_array());
            }
        }
    }
}

fn read_animation(reader: &mut Reader) -> Result<MeshAnimation, String> {
    use glam::{Mat4, Quat, Vec3, Vec4};
    let skin = match reader.u8()? {
        0 => None,
        _ => {
            let count = reader.count(2 + 40 + 1 + 64)?;
            let mut joints = Vec::with_capacity(count);
            let mut inverse_binds = Vec::with_capacity(count);
            for _ in 0..count {
                let name = reader.string()?;
                let parent = reader.u16()?;
                let rest = crate::scene::Transform {
                    translation: Vec3::from_array(reader.floats()?),
                    rotation: Quat::from_array(reader.floats()?),
                    scale: Vec3::from_array(reader.floats()?),
                };
                let offset = match reader.u8()? {
                    0 => None,
                    _ => Some(Mat4::from_cols_array(&reader.floats()?)),
                };
                joints.push(Joint {
                    name,
                    parent: (parent != u16::MAX).then_some(parent),
                    rest,
                    offset,
                });
                inverse_binds.push(Mat4::from_cols_array(&reader.floats()?));
            }
            let influences = (0..reader.count(24)?)
                .map(|_| {
                    Ok(Influence {
                        joints: [reader.u16()?, reader.u16()?, reader.u16()?, reader.u16()?],
                        weights: reader.floats()?,
                    })
                })
                .collect::<Result<Vec<_>, String>>()?;
            let joint_bounds = (0..count)
                .map(|_| {
                    Ok(Aabb {
                        min: glam::Vec3A::from_array(reader.floats()?),
                        max: glam::Vec3A::from_array(reader.floats()?),
                    })
                })
                .collect::<Result<Vec<_>, String>>()?;
            Some(Skin {
                skeleton: Skeleton {
                    joints,
                    inverse_binds,
                },
                influences,
                joint_bounds,
            })
        }
    };
    let clips = (0..reader.count(8)?)
        .map(|_| {
            let name = reader.string()?;
            let tracks = (0..reader.count(14)?)
                .map(|_| {
                    let joint = reader.string()?;
                    let property = match reader.u8()? {
                        0 => Property::Translation,
                        1 => Property::Rotation,
                        _ => Property::Scale,
                    };
                    let interpolation = match reader.u8()? {
                        0 => Interpolation::Step,
                        1 => Interpolation::Linear,
                        _ => Interpolation::CubicSpline,
                    };
                    let times = (0..reader.count(4)?)
                        .map(|_| reader.f32())
                        .collect::<Result<Vec<_>, String>>()?;
                    let values = (0..reader.count(16)?)
                        .map(|_| reader.floats().map(Vec4::from_array))
                        .collect::<Result<Vec<_>, String>>()?;
                    let per_key = if interpolation == Interpolation::CubicSpline {
                        3
                    } else {
                        1
                    };
                    if times.is_empty() || values.len() != times.len() * per_key {
                        return Err(format!(
                            "has a track of `{joint}` whose keys and values do not match"
                        ));
                    }
                    Ok(Track {
                        joint,
                        property,
                        interpolation,
                        times,
                        values,
                    })
                })
                .collect::<Result<Vec<_>, String>>()?;
            Ok(Clip::new(name, tracks))
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(MeshAnimation { skin, clips })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asset_db::tests::Dir;

    const PNG: Importer = Importer {
        name: "texture",
        version: 1,
    };

    #[test]
    fn a_key_is_a_function_of_every_input() {
        let base = key(PNG, "srgb=true", &[("rock.png", b"abc")]);
        assert_eq!(base, key(PNG, "srgb=true", &[("rock.png", b"abc")]));

        let others = [
            key(PNG, "srgb=true", &[("rock.png", b"abd")]),
            key(PNG, "srgb=false", &[("rock.png", b"abc")]),
            key(
                Importer { version: 2, ..PNG },
                "srgb=true",
                &[("rock.png", b"abc")],
            ),
            key(
                Importer {
                    name: "mesh",
                    ..PNG
                },
                "srgb=true",
                &[("rock.png", b"abc")],
            ),
            key(PNG, "srgb=true", &[("rock.png", b"abc"), ("rock.bin", b"")]),
        ];
        for other in others {
            assert_ne!(other, base);
        }
    }

    fn triangle() -> CpuMesh {
        let vertex = |x: f32| Vertex {
            position: [x, 1.0, -0.5],
            normal: [0.0, 0.0, 1.0],
            color: [1.0, 0.25, 0.125],
            uv: [x, 0.75],
            tangent: [1.0, 0.0, 0.0, -1.0],
        };
        CpuMesh::new(
            vec![vertex(0.0), vertex(1.0), vertex(f32::MIN_POSITIVE)],
            vec![0, 1, 2],
        )
    }

    #[test]
    fn artifacts_round_trip_bit_for_bit() {
        let texture = TextureArtifact {
            format: TexelFormat::Rgba8Srgb,
            width: 2,
            height: 1,
            levels: vec![vec![1, 2, 3, 4, 250, 251, 252, 253], vec![9, 8, 7, 6]],
        };
        let Artifact::Texture(back) =
            Artifact::decode(&Artifact::Texture(texture.clone()).encode()).unwrap()
        else {
            panic!("a texture decodes as a texture");
        };
        assert_eq!(back, texture);

        let mesh = triangle();
        let Artifact::Mesh(back) =
            Artifact::decode(&Artifact::Mesh(mesh.clone()).encode()).unwrap()
        else {
            panic!("a mesh decodes as a mesh");
        };
        assert_eq!(back.indices, mesh.indices);
        let bits = |m: &CpuMesh| -> Vec<u32> {
            m.vertices
                .iter()
                .flat_map(|v| {
                    v.position
                        .into_iter()
                        .chain(v.normal)
                        .chain(v.color)
                        .chain(v.uv)
                        .chain(v.tangent)
                })
                .map(f32::to_bits)
                .collect()
        };
        assert_eq!(bits(&back), bits(&mesh));
    }

    #[test]
    fn a_damaged_artifact_is_an_error_rather_than_a_panic() {
        let bytes = Artifact::Mesh(triangle()).encode();
        for cut in [0, 3, 8, bytes.len() - 1] {
            assert!(Artifact::decode(&bytes[..cut]).is_err(), "cut at {cut}");
        }
        let mut wrong = bytes.clone();
        wrong[4] = 99;
        assert_eq!(
            Artifact::decode(&wrong).unwrap_err(),
            "written by artifact format 99, and this engine reads format 2"
        );
        assert_eq!(
            Artifact::decode(b"PNG.............").unwrap_err(),
            "not an Orrin cache artifact"
        );
    }

    /// A thumbnail sits beside its artifact and comes back as it went in, in
    /// either pixel layout; a missing or damaged one is simply not there.
    #[test]
    fn a_thumbnail_is_stored_beside_its_artifact() {
        let dir = Dir::new("cache-thumbnail");
        let cache = Cache::new(dir.path().join("cache"));
        let rgba = Thumbnail {
            size: 2,
            pixels: Pixels::Rgba((0..16).collect()),
        };
        let grey = Thumbnail {
            size: 2,
            pixels: Pixels::GreyAlpha((0..8).collect()),
        };
        assert_eq!(cache.load_thumbnail(CacheKey(1)), None);
        cache.store_thumbnail(CacheKey(1), &rgba).unwrap();
        cache.store_thumbnail(CacheKey(2), &grey).unwrap();
        assert_eq!(cache.load_thumbnail(CacheKey(1)), Some(rgba));
        assert_eq!(cache.load_thumbnail(CacheKey(2)), Some(grey));

        let thumb = cache.path(CacheKey(1)).with_extension("thumb");
        let bytes = std::fs::read(&thumb).unwrap();
        std::fs::write(&thumb, &bytes[..bytes.len() - 1]).unwrap();
        assert_eq!(cache.load_thumbnail(CacheKey(1)), None, "cut short");
    }
}
