//! Source bytes to artifacts: PNG and JPEG textures, glTF 2.0 meshes. A
//! surface shader's import is `asset_db::shader`'s; this module only names its
//! importer and what its key hashes. A `.blend` is a mesh too: it is read here
//! as its own bytes alone, and `asset_db::blend` has Blender export those to
//! the GLB this module's mesh import is then given.
//!
//! A texture is decoded, scaled to its `max_size`, given its mip chain and
//! stored in the format its usage takes on the device's [`Target`] — the work
//! itself is `asset_db::texture`'s.
//!
//! Pure functions of their inputs, which [`read_inputs`] reads in one place so
//! that the bytes the cache key hashes are the bytes the importer is given —
//! never a second read that could see a file mid-save.
//!
//! **A glTF file is one mesh.** Every triangle primitive its default scene
//! draws is merged into one [`CpuMesh`], with node transforms applied, so the
//! asset an entity names looks the way the file does in any viewer. Materials,
//! textures, cameras and the node tree itself are not part of a mesh asset; the
//! importer that makes a file into entities is `scene::model`, and this is the
//! narrower thing a mesh slot holds. A node whose transform mirrors flips its
//! triangles' winding back, as glTF requires, so a mirrored half of a model is
//! not drawn inside out.
//!
//! A skinned primitive is the exception: glTF says a skinned mesh ignores its
//! node's transform, so it is merged in bind pose, and its skin and the file's
//! clips ride along on the [`CpuMesh`] (see `scene::animation`). In a file with
//! a skin, rigid geometry is bound to the joint it hangs under, so a sword in a
//! hand follows the hand.
//!
//! A file with clips and no skin is animated the same way: the nodes its clips
//! move become a skeleton (`scene::model::rigid_skeleton`) and its geometry is
//! bound rigidly to the joint at or above it, so a door swinging on its hinge
//! plays through the skin pass with nothing of its own. Where no geometry hangs
//! under a moving node the file is only a clip library, and stays one.

use std::path::Path;
use std::sync::Arc;

use glam::{Mat3, Mat4, Vec3, Vec4};

use super::cache::{Artifact, Importer, TextureArtifact};
use super::sidecar::{AssetKind, MeshSettings, Settings, TextureSettings};
use super::texture::{self, Target, TexelFormat};
use crate::gfx::thumbnail::Thumbnail;
use crate::scene::CpuMesh;
use crate::scene::animation::{Influence, Joint, MeshAnimation, Skin};
use crate::scene::model::{
    import_clips, import_primitive, import_skin, percent_decode, read_influences, rigid_skeleton,
};

pub const TEXTURE: Importer = Importer {
    name: "texture",
    version: 2,
};

/// Version 2 carries the skin and the clips; 3 a rigid skeleton for a file
/// with clips and no skin.
pub const MESH: Importer = Importer {
    name: "gltf-mesh",
    version: 3,
};

/// The importer for `kind`, or `None` for a kind read as it is.
pub fn importer(kind: AssetKind) -> Option<Importer> {
    match kind {
        AssetKind::Texture => Some(TEXTURE),
        AssetKind::Mesh => Some(MESH),
        AssetKind::Shader => Some(super::shader::IMPORTER),
        AssetKind::Prefab
        | AssetKind::Material
        | AssetKind::Scene
        | AssetKind::Font
        | AssetKind::AnimGraph
        | AssetKind::Audio
        | AssetKind::Folder => None,
    }
}

/// The settings as the cache key hashes them: a texture's artifact also
/// depends on what the device samples, a mesh's does not, and a surface
/// shader's depends on the engine it was compiled against.
pub fn key_settings(kind: AssetKind, settings: &Settings, target: Target) -> String {
    match kind {
        AssetKind::Texture => format!("{};target={}", settings.canonical(), target.name()),
        AssetKind::Shader => super::shader::key_settings(
            crate::gfx::shaders::SOURCES_HASH,
            crate::gfx::surface::SurfaceArtifact::FORMAT_VERSION,
        ),
        _ => settings.canonical(),
    }
}

/// Every file importing `source` reads, source first, as `(name, bytes)`. For
/// a `.gltf`, its external buffers follow, named by their URIs; a `.blend` is
/// only itself.
pub fn read_inputs(
    kind: AssetKind,
    source: &Path,
    rel: &str,
) -> Result<Vec<(String, Vec<u8>)>, String> {
    let bytes =
        std::fs::read(source).map_err(|error| format!("{rel} could not be read: {error}"))?;
    let mut inputs = Vec::new();
    if kind == AssetKind::Mesh && !super::blend::is_blend(source) {
        let document = parse_gltf(rel, &bytes)?.document;
        let base = source.parent().unwrap_or(Path::new("."));
        for buffer in document.buffers() {
            let gltf::buffer::Source::Uri(uri) = buffer.source() else {
                continue;
            };
            let name = buffer_name(rel, uri)?;
            let read = std::fs::read(base.join(&name)).map_err(|error| {
                format!("{rel} reads `{uri}`, which could not be read: {error}")
            })?;
            inputs.push((name, read));
        }
    }
    inputs.insert(0, (rel.to_owned(), bytes));
    Ok(inputs)
}

/// [`import`], with the asset browser's thumbnail made while the source is
/// still decoded: a texture's before compression, a mesh's from its vertices.
pub fn import_with_thumbnail(
    kind: AssetKind,
    rel: &str,
    settings: &Settings,
    target: Target,
    inputs: &[(String, Vec<u8>)],
) -> Result<(Artifact, Option<Thumbnail>), String> {
    match (kind, settings) {
        (AssetKind::Texture, Settings::Texture(settings)) => {
            let (texture, picture) = texture(rel, settings, target, &inputs[0].1)?;
            Ok((Artifact::Texture(texture), Some(picture)))
        }
        (AssetKind::Mesh, Settings::Mesh(settings)) => {
            let mesh = mesh(rel, settings, inputs)?;
            let picture = crate::scene::render_mesh(&mesh).thumbnail;
            Ok((Artifact::Mesh(mesh), Some(picture)))
        }
        _ => Err(format!(
            "{rel} is a {}, which is not imported",
            kind.label()
        )),
    }
}

/// Build `kind`'s artifact from what [`read_inputs`] read.
pub fn import(
    kind: AssetKind,
    rel: &str,
    settings: &Settings,
    target: Target,
    inputs: &[(String, Vec<u8>)],
) -> Result<Artifact, String> {
    import_with_thumbnail(kind, rel, settings, target, inputs).map(|(artifact, _)| artifact)
}

fn texture(
    rel: &str,
    settings: &TextureSettings,
    target: Target,
    bytes: &[u8],
) -> Result<(TextureArtifact, Thumbnail), String> {
    let decoded = image::load_from_memory(bytes)
        .map_err(|error| format!("{rel} is not a PNG or JPEG this engine can decode: {error}"))?;
    let mut rgba = decoded.to_rgba8();
    let (width, height) = rgba.dimensions();
    let longest = width.max(height);
    if settings.max_size > 0 && longest > settings.max_size {
        let fit = |side: u32| {
            ((u64::from(side) * u64::from(settings.max_size)) / u64::from(longest)).max(1) as u32
        };
        rgba = texture::resize(&rgba, fit(width), fit(height), settings.usage);
    }
    let (width, height) = rgba.dimensions();
    let format = TexelFormat::choose(settings.usage, settings.compress, target);
    let chain = texture::mip_chain(rgba, settings.usage);
    let picture = texture::thumbnail(&chain, settings.usage);
    let levels = texture::encode_chain(&chain, format, crate::threads::import_threads());
    let texture = TextureArtifact {
        format,
        width,
        height,
        levels,
    };
    Ok((texture, picture))
}

fn parse_gltf(rel: &str, bytes: &[u8]) -> Result<gltf::Gltf, String> {
    gltf::Gltf::from_slice(bytes).map_err(|error| format!("{rel} is not a glTF 2.0 file: {error}"))
}

/// The files a `.gltf` names by URI — its buffers and its images — relative
/// to its directory. A `data:` URI is not a file, and is left out.
pub fn referenced_files(rel: &str, bytes: &[u8]) -> Result<Vec<String>, String> {
    let document = parse_gltf(rel, bytes)?.document;
    let buffers = document
        .buffers()
        .filter_map(|buffer| match buffer.source() {
            gltf::buffer::Source::Uri(uri) => Some(uri),
            gltf::buffer::Source::Bin => None,
        });
    let images = document.images().filter_map(|image| match image.source() {
        gltf::image::Source::Uri { uri, .. } => Some(uri),
        gltf::image::Source::View { .. } => None,
    });
    Ok(buffers
        .chain(images)
        .filter(|uri| !uri.starts_with("data:"))
        .map(percent_decode)
        .collect())
}

/// The file a buffer URI names, relative to the glTF's directory.
fn buffer_name(rel: &str, uri: &str) -> Result<String, String> {
    if uri.starts_with("data:") {
        return Err(format!(
            "{rel} embeds a buffer as a `data:` URI, which is not supported; export it as a \
             .glb, or as a .gltf beside its .bin"
        ));
    }
    Ok(percent_decode(uri))
}

fn mesh(
    rel: &str,
    settings: &MeshSettings,
    inputs: &[(String, Vec<u8>)],
) -> Result<CpuMesh, String> {
    let gltf::Gltf { document, mut blob } = parse_gltf(rel, &inputs[0].1)?;
    let buffers = document
        .buffers()
        .map(|buffer| match buffer.source() {
            gltf::buffer::Source::Bin => blob
                .take()
                .ok_or_else(|| format!("{rel} names the GLB binary chunk, but the file has none")),
            gltf::buffer::Source::Uri(uri) => {
                let name = buffer_name(rel, uri)?;
                inputs[1..]
                    .iter()
                    .find(|(input, _)| *input == name)
                    .map(|(_, bytes)| bytes.clone())
                    .ok_or_else(|| format!("{rel} reads `{uri}`, which was not read with it"))
            }
        })
        .collect::<Result<Vec<_>, String>>()?;

    let roots: Vec<gltf::Node> = match document
        .default_scene()
        .or_else(|| document.scenes().next())
    {
        Some(scene) => scene.nodes().collect(),
        None => Vec::new(),
    };
    let skin = import_skin(&document, &buffers, settings.scale, rel);
    let clips = import_clips(&document, &buffers, settings.scale, skin.as_ref(), rel);
    let rigid = skin.is_none() && !clips.is_empty();
    let skin = match skin {
        Some(skin) => Some(skin),
        None if rigid => rigid_skeleton(&document, settings.scale, rel),
        None => None,
    };
    // Whether any geometry follows a joint: a rigid skeleton nothing hangs
    // under moves nothing, and the file is a clip library.
    let mut follows = false;

    let mut merged = CpuMesh::default();
    let mut influences: Vec<Influence> = Vec::new();
    // Geometry that follows no joint, in a skinned file, is bound to a joint
    // of its own that nothing animates, so it stays where the file put it.
    let mut needs_static_joint = false;
    let static_joint = skin
        .as_ref()
        .map_or(0, |skin| skin.skeleton.joints.len() as u16);
    let scale = Mat4::from_scale(Vec3::splat(settings.scale));
    let mut stack: Vec<(gltf::Node, Mat4, Option<u16>)> =
        roots.into_iter().map(|node| (node, scale, None)).collect();
    while let Some((node, parent, above)) = stack.pop() {
        let world = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
        let joint = skin
            .as_ref()
            .and_then(|skin| skin.joint(node.index()))
            .or(above);
        let skinned = skin
            .as_ref()
            .filter(|skin| node.skin().is_some_and(|s| s.index() == skin.index));
        if let Some(mesh) = node.mesh() {
            let name = mesh.name().unwrap_or("<unnamed>");
            for primitive in mesh.primitives() {
                if primitive.mode() != gltf::mesh::Mode::Triangles {
                    continue;
                }
                if let Some(skin) = skinned {
                    // glTF: a skinned mesh ignores its node's transform. Its
                    // vertices are in bind space, scaled like everything else.
                    let part = import_primitive(&primitive, &buffers, settings.scale);
                    let count = part.vertices.len();
                    influences.extend(
                        read_influences(&primitive, &buffers, skin, count, name)
                            .unwrap_or_else(|| vec![Influence::rigid(0); count]),
                    );
                    append(&mut merged, part, Mat4::IDENTITY);
                } else {
                    let part = import_primitive(&primitive, &buffers, 1.0);
                    if skin.is_some() {
                        follows |= joint.is_some();
                        let rigid = joint.unwrap_or_else(|| {
                            needs_static_joint = true;
                            static_joint
                        });
                        influences.extend(std::iter::repeat_n(
                            Influence::rigid(rigid),
                            part.vertices.len(),
                        ));
                    }
                    append(&mut merged, part, world);
                }
            }
        }
        stack.extend(node.children().map(|child| (child, world, joint)));
    }
    if merged.indices.is_empty() && clips.is_empty() {
        return Err(format!(
            "{rel} draws no triangles: no node in its scene has a triangle mesh"
        ));
    }

    let skin = skin
        .filter(|_| !merged.vertices.is_empty() && (!rigid || follows))
        .map(|skin| {
            let mut skeleton = skin.skeleton;
            if needs_static_joint {
                skeleton.joints.push(Joint {
                    name: STATIC_JOINT.to_owned(),
                    parent: None,
                    rest: crate::scene::Transform::default(),
                    offset: None,
                });
                skeleton.inverse_binds.push(Mat4::IDENTITY);
            }
            let joint_bounds = Skin::measure(
                merged.vertices.iter().map(|v| Vec3::from(v.position)),
                &influences,
                skeleton.joints.len(),
            );
            Skin {
                skeleton,
                influences,
                joint_bounds,
            }
        });
    if skin.is_some() || !clips.is_empty() {
        merged.animation = Some(Arc::new(MeshAnimation { skin, clips }));
    }
    Ok(merged)
}

/// The joint geometry that follows no joint is bound to, in a file that has
/// both. Nothing animates it, so its skinning matrix stays the identity.
const STATIC_JOINT: &str = "<static>";

/// Add `part`, drawn at `world`, to `into`.
fn append(into: &mut CpuMesh, mut part: CpuMesh, world: Mat4) {
    let linear = Mat3::from_mat4(world);
    let normals = linear.inverse().transpose();
    let mirrored = linear.determinant() < 0.0;
    for vertex in &mut part.vertices {
        vertex.position = world
            .transform_point3(Vec3::from(vertex.position))
            .to_array();
        vertex.normal = (normals * Vec3::from(vertex.normal))
            .normalize_or(Vec3::Y)
            .to_array();
        let tangent = Vec4::from(vertex.tangent);
        let handedness = if mirrored { -tangent.w } else { tangent.w };
        vertex.tangent = (linear * tangent.truncate())
            .normalize_or(Vec3::X)
            .extend(handedness)
            .to_array();
    }
    if mirrored {
        for triangle in part.indices.as_chunks_mut::<3>().0 {
            triangle.swap(1, 2);
        }
    }
    let base = into.vertices.len() as u32;
    into.vertices.extend(part.vertices);
    into.indices
        .extend(part.indices.into_iter().map(|index| index + base));
}

#[cfg(test)]
pub(crate) mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::asset_db::sidecar::Usage;
    use crate::asset_db::tests::Dir;
    use crate::gfx::thumbnail::Pixels;

    pub(crate) fn png(width: u32, height: u32, pixel: impl Fn(u32, u32) -> [u8; 4]) -> Vec<u8> {
        let image = image::RgbaImage::from_fn(width, height, |x, y| image::Rgba(pixel(x, y)));
        let mut bytes = Cursor::new(Vec::new());
        image.write_to(&mut bytes, image::ImageFormat::Png).unwrap();
        bytes.into_inner()
    }

    fn texture(bytes: Vec<u8>, settings: TextureSettings) -> Result<TextureArtifact, String> {
        texture_for(bytes, settings, Target::Rgba8)
    }

    fn texture_for(
        bytes: Vec<u8>,
        settings: TextureSettings,
        target: Target,
    ) -> Result<TextureArtifact, String> {
        let inputs = [("rock.png".to_owned(), bytes)];
        match import(
            AssetKind::Texture,
            "rock.png",
            &Settings::Texture(settings),
            target,
            &inputs,
        )? {
            Artifact::Texture(texture) => Ok(texture),
            other => panic!("a texture imports as a texture, not {other:?}"),
        }
    }

    const AS_IS: TextureSettings = TextureSettings {
        usage: Usage::Color,
        compress: true,
        max_size: 0,
    };

    #[test]
    fn a_png_imports_as_rgba8_from_the_top_left() {
        let bytes = png(2, 1, |x, _| {
            if x == 0 {
                [255, 0, 0, 255]
            } else {
                [0, 0, 255, 128]
            }
        });
        let texture = texture(bytes, AS_IS).unwrap();
        assert_eq!((texture.width, texture.height), (2, 1));
        assert_eq!(texture.format, TexelFormat::Rgba8Srgb);
        assert_eq!(texture.levels[0], vec![255, 0, 0, 255, 0, 0, 255, 128]);
        assert_eq!(texture.levels.len(), 2, "down to one texel");
    }

    /// What a BC device is given: the whole chain, each level compressed in
    /// the format its usage takes, unless the sidecar says not to compress.
    #[test]
    fn a_texture_for_a_bc_device_is_its_chain_compressed() {
        let bytes = png(16, 8, |x, y| [(x * 16) as u8, (y * 32) as u8, 90, 255]);
        let colour = texture_for(bytes.clone(), AS_IS, Target::Bc).unwrap();
        assert_eq!(colour.format, TexelFormat::Bc7Srgb);
        let lengths: Vec<usize> = colour.levels.iter().map(Vec::len).collect();
        assert_eq!(lengths, [8 * 16, 2 * 16, 16, 16, 16]);

        let normal = TextureSettings {
            usage: Usage::Normal,
            ..AS_IS
        };
        let normal = texture_for(bytes.clone(), normal, Target::Bc).unwrap();
        assert_eq!(normal.format, TexelFormat::Bc5Unorm);

        let plain = TextureSettings {
            compress: false,
            ..AS_IS
        };
        let plain = texture_for(bytes, plain, Target::Bc).unwrap();
        assert_eq!(plain.format, TexelFormat::Rgba8Srgb);
        assert_eq!(plain.levels[0].len(), 16 * 8 * 4);
    }

    /// A thumbnail comes with every artifact: in colour for a texture, in clay
    /// for a mesh.
    #[test]
    fn an_import_brings_its_thumbnail() {
        let bytes = png(16, 8, |_, _| [20, 200, 90, 255]);
        let inputs = [("rock.png".to_owned(), bytes)];
        let (_, picture) = import_with_thumbnail(
            AssetKind::Texture,
            "rock.png",
            &Settings::Texture(AS_IS),
            Target::Bc,
            &inputs,
        )
        .unwrap();
        let picture = picture.expect("a texture has a thumbnail");
        assert!(matches!(picture.pixels, Pixels::Rgba(_)));
        let middle = picture.size / 2;
        assert_eq!(picture.rgba(middle, middle), [20, 200, 90, 255]);

        let dir = Dir::new("import-thumbnail");
        let source = dir.write("tree.gltf", triangle_gltf("").as_bytes());
        dir.write("tri angle.bin", &triangle_bin());
        let inputs = read_inputs(AssetKind::Mesh, &source, "tree.gltf").unwrap();
        let (_, picture) = import_with_thumbnail(
            AssetKind::Mesh,
            "tree.gltf",
            &Settings::Mesh(MeshSettings { scale: 1.0 }),
            Target::Rgba8,
            &inputs,
        )
        .unwrap();
        assert!(matches!(
            picture.expect("a mesh has a thumbnail").pixels,
            Pixels::GreyAlpha(_)
        ));
    }

    #[test]
    fn only_a_texture_key_depends_on_the_target() {
        let texture = Settings::Texture(AS_IS);
        assert_ne!(
            key_settings(AssetKind::Texture, &texture, Target::Bc),
            key_settings(AssetKind::Texture, &texture, Target::Rgba8)
        );
        let mesh = Settings::Mesh(MeshSettings { scale: 1.0 });
        assert_eq!(
            key_settings(AssetKind::Mesh, &mesh, Target::Bc),
            key_settings(AssetKind::Mesh, &mesh, Target::Rgba8)
        );
    }

    #[test]
    fn a_texture_over_max_size_shrinks_to_fit_and_keeps_its_aspect() {
        let bytes = png(8, 4, |_, _| [200, 100, 50, 255]);
        let settings = TextureSettings {
            max_size: 4,
            ..AS_IS
        };
        let texture = texture(bytes.clone(), settings).unwrap();
        assert_eq!((texture.width, texture.height), (4, 2));
        // A flat colour stays that colour through the filter, in either space.
        assert!(
            texture.levels[0]
                .chunks(4)
                .all(|p| p == [200, 100, 50, 255])
        );

        let linear = texture_settings_linear(bytes);
        assert_eq!((linear.width, linear.height), (4, 2));
    }

    fn texture_settings_linear(bytes: Vec<u8>) -> TextureArtifact {
        texture(
            bytes,
            TextureSettings {
                usage: Usage::Data,
                compress: true,
                max_size: 4,
            },
        )
        .unwrap()
    }

    /// Shrinking a colour texture averages light, not encoded values: half
    /// black and half white is the sRGB code for 50% luminance, 188, where an
    /// average of the codes would give a visibly darker 128.
    #[test]
    fn a_colour_texture_is_filtered_in_linear_light() {
        let stripes = png(2, 1, |x, _| {
            if x == 0 {
                [0, 0, 0, 255]
            } else {
                [255, 255, 255, 255]
            }
        });
        let settings = TextureSettings {
            max_size: 1,
            ..AS_IS
        };
        let texture = texture(stripes, settings).unwrap();
        assert_eq!((texture.width, texture.height), (1, 1));
        assert!(
            (186..=190).contains(&texture.levels[0][0]),
            "{:?}",
            texture.levels
        );
    }

    #[test]
    fn a_file_that_is_not_an_image_says_which_file() {
        let err = texture(b"definitely not a png".to_vec(), AS_IS).unwrap_err();
        assert!(
            err.starts_with("rock.png is not a PNG or JPEG this engine can decode:"),
            "{err}"
        );
    }

    /// A triangle in an external buffer: positions, `u16` indices, then UVs.
    pub(in crate::asset_db) fn triangle_bin() -> Vec<u8> {
        let mut bin = Vec::new();
        for p in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            for c in p {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        for i in [0u16, 1, 2] {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        bin.extend_from_slice(&[0, 0]);
        for uv in [[0.0f32, 0.0], [1.0, 0.0], [0.0, 1.0]] {
            for c in uv {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        bin
    }

    /// The document for [`triangle_bin`], drawn at one node with `node` as its
    /// transform properties.
    pub(in crate::asset_db) fn triangle_gltf(node: &str) -> String {
        format!(
            r#"{{
  "asset": {{"version": "2.0"}},
  "scene": 0,
  "scenes": [{{"nodes": [0]}}],
  "nodes": [{{"mesh": 0 {node}}}],
  "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0, "TEXCOORD_0": 2}}, "indices": 1}}]}}],
  "buffers": [{{"uri": "tri%20angle.bin", "byteLength": 68}}],
  "bufferViews": [
    {{"buffer": 0, "byteOffset": 0, "byteLength": 36}},
    {{"buffer": 0, "byteOffset": 36, "byteLength": 6}},
    {{"buffer": 0, "byteOffset": 44, "byteLength": 24}}
  ],
  "accessors": [
    {{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]}},
    {{"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"}},
    {{"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2"}}
  ]
}}"#
        )
    }

    /// [`triangle_gltf`] and [`triangle_bin`] as one `.glb`.
    #[cfg(unix)]
    pub(in crate::asset_db) fn triangle_glb() -> Vec<u8> {
        let mut json = triangle_gltf("")
            .replace(r#""uri": "tri%20angle.bin", "#, "")
            .into_bytes();
        json.resize(json.len().next_multiple_of(4), b' ');
        let bin = triangle_bin();
        let mut glb = Vec::new();
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&((28 + json.len() + bin.len()) as u32).to_le_bytes());
        glb.extend_from_slice(&(json.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"JSON");
        glb.extend_from_slice(&json);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"BIN\0");
        glb.extend_from_slice(&bin);
        glb
    }

    fn mesh(dir: &Dir, node: &str, scale: f32) -> Result<CpuMesh, String> {
        let source = dir.write("tree.gltf", triangle_gltf(node).as_bytes());
        dir.write("tri angle.bin", &triangle_bin());
        let inputs = read_inputs(AssetKind::Mesh, &source, "tree.gltf")?;
        match import(
            AssetKind::Mesh,
            "tree.gltf",
            &Settings::Mesh(MeshSettings { scale }),
            Target::Rgba8,
            &inputs,
        )? {
            Artifact::Mesh(mesh) => Ok(mesh),
            other => panic!("a mesh imports as a mesh, not {other:?}"),
        }
    }

    /// A file with no skin whose clip turns a hinge: the leaf hanging under
    /// it swings with it, the floor beside it stays, and at the clip's first
    /// key — the file's own pose — nothing has moved.
    #[test]
    fn a_rigid_part_follows_the_node_its_clip_moves() {
        use crate::scene::animation::{LayerSample, Pose, Rig};
        use glam::Quat;
        let dir = Dir::new("import-rigid");
        let half = std::f32::consts::FRAC_1_SQRT_2;
        let mut bin = triangle_bin();
        for value in [0.0f32, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, half, 0.0, half] {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let gltf = triangle_gltf("")
            .replace(
                r#""scenes": [{"nodes": [0]}],
  "nodes": [{"mesh": 0 }],"#,
                r#""scenes": [{"nodes": [0, 2]}],
  "nodes": [
    {"name": "Hinge", "translation": [2, 0, 0], "children": [1]},
    {"name": "Leaf", "mesh": 0, "translation": [0, 0, 1]},
    {"name": "Floor", "mesh": 0, "translation": [0, 5, 0]}
  ],
  "animations": [{"name": "swing", "channels": [{"sampler": 0, "target": {"node": 0, "path": "rotation"}}],
    "samplers": [{"input": 3, "output": 4}]}],"#,
            )
            .replace(r#""byteLength": 68}"#, r#""byteLength": 108}"#)
            .replace(
                r#"{"buffer": 0, "byteOffset": 44, "byteLength": 24}"#,
                r#"{"buffer": 0, "byteOffset": 44, "byteLength": 24},
    {"buffer": 0, "byteOffset": 68, "byteLength": 8},
    {"buffer": 0, "byteOffset": 76, "byteLength": 32}"#,
            )
            .replace(
                r#"{"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2"}"#,
                r#"{"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2"},
    {"bufferView": 3, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0], "max": [1]},
    {"bufferView": 4, "componentType": 5126, "count": 2, "type": "VEC4"}"#,
            );
        assert!(gltf.contains("Hinge"), "the fixture was rewritten");
        let source = dir.write("door.gltf", gltf.as_bytes());
        dir.write("tri angle.bin", &bin);
        let inputs = read_inputs(AssetKind::Mesh, &source, "door.gltf").unwrap();
        let settings = Settings::Mesh(MeshSettings { scale: 1.0 });
        let Artifact::Mesh(mesh) = import(
            AssetKind::Mesh,
            "door.gltf",
            &settings,
            Target::Rgba8,
            &inputs,
        )
        .unwrap() else {
            panic!("a mesh imports as a mesh");
        };
        let animation = mesh.animation.as_deref().expect("the clip rides along");
        let skin = animation.skin.as_ref().expect("the hinge is a joint");
        let rig = Rig::new(skin);
        let clip = &animation.clips[0];
        let binding = rig.bind(clip);

        let posed = |time: f32| -> Vec<Vec3> {
            let mut pose = Pose::new(&rig);
            pose.begin();
            let sample = LayerSample {
                clip,
                binding: &binding,
                time,
                weight: 1.0,
                mask: None,
            };
            pose.accumulate(&rig, &sample, &mut vec![0; clip.tracks.len()]);
            pose.finish(&rig);
            mesh.vertices
                .iter()
                .zip(&skin.influences)
                .map(|(vertex, influence)| {
                    pose.palette[usize::from(influence.joints[0])]
                        .transform_point3(Vec3::from(vertex.position))
                })
                .collect()
        };
        let rest: Vec<Vec3> = mesh
            .vertices
            .iter()
            .map(|v| Vec3::from(v.position))
            .collect();
        for (at, expected) in posed(0.0).iter().zip(&rest) {
            assert!(at.abs_diff_eq(*expected, 1e-5), "{at} against {expected}");
        }
        let turned = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        let corners = [Vec3::ZERO, Vec3::X, Vec3::Y];
        let leaf: Vec<Vec3> = corners
            .iter()
            .map(|&p| Vec3::new(2.0, 0.0, 0.0) + turned * (Vec3::new(0.0, 0.0, 1.0) + p))
            .collect();
        let floor: Vec<Vec3> = corners
            .iter()
            .map(|&p| p + Vec3::new(0.0, 5.0, 0.0))
            .collect();
        let swung = posed(1.0);
        for expected in leaf.iter().chain(&floor) {
            assert!(
                swung.iter().any(|at| at.abs_diff_eq(*expected, 1e-5)),
                "{expected} is not among {swung:?}"
            );
        }
    }

    fn positions(mesh: &CpuMesh) -> Vec<[f32; 3]> {
        mesh.vertices.iter().map(|v| v.position).collect()
    }

    #[test]
    fn a_gltf_reads_its_buffers_as_inputs_after_itself() {
        let dir = Dir::new("import-inputs");
        let source = dir.write("tree.gltf", triangle_gltf("").as_bytes());
        dir.write("tri angle.bin", &triangle_bin());
        let inputs = read_inputs(AssetKind::Mesh, &source, "tree.gltf").unwrap();
        let names: Vec<&str> = inputs.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(names, ["tree.gltf", "tri angle.bin"]);
        assert_eq!(inputs[1].1, triangle_bin());
    }

    #[test]
    fn a_gltf_mesh_is_imported_where_its_node_puts_it() {
        let dir = Dir::new("import-node");
        let mesh = mesh(&dir, r#", "translation": [1, 0, 0]"#, 1.0).unwrap();
        assert_eq!(
            positions(&mesh),
            [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.0, 0.0]]
        );
        assert_eq!(mesh.indices, [0, 1, 2]);
        let uvs: Vec<[f32; 2]> = mesh.vertices.iter().map(|v| v.uv).collect();
        assert_eq!(uvs, [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]);
        for vertex in &mesh.vertices {
            assert_eq!(vertex.normal, [0.0, 0.0, 1.0]);
            assert_eq!(vertex.color, [1.0, 1.0, 1.0]);
        }
    }

    #[test]
    fn the_scale_setting_scales_positions_and_translations_once() {
        let dir = Dir::new("import-scale");
        let mesh = mesh(&dir, r#", "translation": [1, 0, 0]"#, 2.0).unwrap();
        assert_eq!(
            positions(&mesh),
            [[2.0, 0.0, 0.0], [4.0, 0.0, 0.0], [2.0, 2.0, 0.0]]
        );
    }

    /// Mirrored, the triangle would face away from its own normal and be
    /// back-face culled; reversing the winding keeps it facing +Z.
    #[test]
    fn a_mirroring_node_keeps_its_triangles_facing_out() {
        let dir = Dir::new("import-mirror");
        let mesh = mesh(&dir, r#", "scale": [-1, 1, 1]"#, 1.0).unwrap();
        assert_eq!(mesh.indices, [0, 2, 1]);
        let p: Vec<Vec3> = positions(&mesh).into_iter().map(Vec3::from).collect();
        let [a, b, c] = [0, 2, 1].map(|i| p[i]);
        assert!((b - a).cross(c - a).z > 0.0);
        assert_eq!(mesh.vertices[0].normal, [0.0, 0.0, 1.0]);
    }

    /// Two joints listed child first, a strip bound to them, and a clip that
    /// bends the tip and moves a node outside the skin. Imported at scale 2.
    #[test]
    fn a_skin_imports_parent_first_with_its_weights_binds_and_clip() {
        let mut bin = Vec::new();
        let floats = |bin: &mut Vec<u8>, values: &[f32]| {
            for v in values {
                bin.extend_from_slice(&v.to_le_bytes());
            }
        };
        // Positions: two at the root, two at the tip.
        floats(&mut bin, &[0., 0., 0., 1., 0., 0., 0., 1., 0., 1., 1., 0.]);
        // JOINTS_0 in the file's numbering, where 0 is the tip and 1 the root.
        for joints in [[1u16, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0]] {
            for joint in joints {
                bin.extend_from_slice(&joint.to_le_bytes());
            }
        }
        // WEIGHTS_0, the last unnormalised: it sums to four.
        floats(
            &mut bin,
            &[
                1., 0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 2., 2., 0., 0.,
            ],
        );
        for index in [0u16, 1, 3, 0, 3, 2] {
            bin.extend_from_slice(&index.to_le_bytes());
        }
        // Inverse binds, in the file's joint order: the tip's, then the root's.
        let tip = Mat4::from_translation(Vec3::new(0.0, -1.0, 0.0));
        floats(&mut bin, &tip.to_cols_array());
        floats(&mut bin, &Mat4::IDENTITY.to_cols_array());
        // The clip: a second, the tip turning a quarter about Z, and the mesh's
        // own node moving, which is outside the skin.
        floats(&mut bin, &[0., 1.]);
        let quarter = glam::Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        floats(&mut bin, &[0., 0., 0., 1.]);
        floats(&mut bin, &quarter.to_array());
        floats(&mut bin, &[0., 0., 0., 5., 0., 0.]);
        assert_eq!(bin.len(), 348);

        let gltf = r#"{
  "asset": {"version": "2.0"},
  "scene": 0,
  "scenes": [{"nodes": [0, 1]}],
  "nodes": [
    {"name": "strip", "mesh": 0, "skin": 0, "translation": [9, 9, 9]},
    {"name": "root", "children": [2]},
    {"name": "tip", "translation": [0, 1, 0]}
  ],
  "skins": [{"joints": [2, 1], "inverseBindMatrices": 4}],
  "meshes": [{"name": "strip", "primitives": [{
    "attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2}, "indices": 3
  }]}],
  "animations": [{"name": "bend",
    "samplers": [
      {"input": 5, "output": 6, "interpolation": "LINEAR"},
      {"input": 5, "output": 7, "interpolation": "LINEAR"}
    ],
    "channels": [
      {"sampler": 0, "target": {"node": 2, "path": "rotation"}},
      {"sampler": 1, "target": {"node": 0, "path": "translation"}}
    ]
  }],
  "buffers": [{"uri": "strip.bin", "byteLength": 348}],
  "bufferViews": [
    {"buffer": 0, "byteOffset": 0, "byteLength": 48},
    {"buffer": 0, "byteOffset": 48, "byteLength": 32},
    {"buffer": 0, "byteOffset": 80, "byteLength": 64},
    {"buffer": 0, "byteOffset": 144, "byteLength": 12},
    {"buffer": 0, "byteOffset": 156, "byteLength": 128},
    {"buffer": 0, "byteOffset": 284, "byteLength": 8},
    {"buffer": 0, "byteOffset": 292, "byteLength": 32},
    {"buffer": 0, "byteOffset": 324, "byteLength": 24}
  ],
  "accessors": [
    {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
    {"bufferView": 1, "componentType": 5123, "count": 4, "type": "VEC4"},
    {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC4"},
    {"bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR"},
    {"bufferView": 4, "componentType": 5126, "count": 2, "type": "MAT4"},
    {"bufferView": 5, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0], "max": [1]},
    {"bufferView": 6, "componentType": 5126, "count": 2, "type": "VEC4"},
    {"bufferView": 7, "componentType": 5126, "count": 2, "type": "VEC3"}
  ]
}"#;
        let dir = Dir::new("import-skin");
        let source = dir.write("strip.gltf", gltf.as_bytes());
        dir.write("strip.bin", &bin);
        let inputs = read_inputs(AssetKind::Mesh, &source, "strip.gltf").unwrap();
        let Artifact::Mesh(mesh) = import(
            AssetKind::Mesh,
            "strip.gltf",
            &Settings::Mesh(MeshSettings { scale: 2.0 }),
            Target::Rgba8,
            &inputs,
        )
        .unwrap() else {
            panic!("a mesh imports as a mesh");
        };
        // The artifact carries all of it, through the cache's encoding.
        let Artifact::Mesh(mesh) = Artifact::decode(&Artifact::Mesh(mesh).encode()).unwrap() else {
            panic!("a mesh decodes as a mesh");
        };

        // In bind pose and scaled, with the node's transform ignored.
        assert_eq!(mesh.vertices[3].position, [2.0, 2.0, 0.0]);
        let skin = mesh.skin().expect("the strip is skinned");
        let joints = &skin.skeleton.joints;
        let names: Vec<&str> = joints.iter().map(|j| j.name.as_str()).collect();
        assert_eq!(names, ["root", "tip"]);
        assert_eq!(joints[0].parent, None);
        assert_eq!(joints[1].parent, Some(0));
        assert_eq!(joints[1].rest.translation, Vec3::new(0.0, 2.0, 0.0));
        assert_eq!(skin.skeleton.inverse_binds[0], Mat4::IDENTITY);
        assert_eq!(
            skin.skeleton.inverse_binds[1],
            Mat4::from_translation(Vec3::new(0.0, -2.0, 0.0))
        );
        // Renumbered to the skeleton, and the last renormalised.
        assert_eq!(skin.influences[0].joints[0], 0);
        assert_eq!(skin.influences[0].weights, [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(skin.influences[3].joints[..2], [1, 0]);
        assert_eq!(skin.influences[3].weights, [0.5, 0.5, 0.0, 0.0]);

        let clips = &mesh.animation.as_ref().unwrap().clips;
        assert_eq!(clips.len(), 1);
        assert_eq!(clips[0].name, "bend");
        assert_eq!(clips[0].duration, 1.0);
        assert_eq!(
            clips[0].tracks.len(),
            1,
            "the strip's own channel is dropped"
        );
        let sampled = glam::Quat::from_vec4(clips[0].tracks[0].sample(0.5, &mut 0));
        let eighth = glam::Quat::from_rotation_z(std::f32::consts::FRAC_PI_4);
        assert!(sampled.angle_between(eighth) < 1e-5, "{sampled}");
    }

    #[test]
    fn a_gltf_missing_its_buffer_names_the_uri() {
        let dir = Dir::new("import-missing-bin");
        let source = dir.write("tree.gltf", triangle_gltf("").as_bytes());
        let err = read_inputs(AssetKind::Mesh, &source, "tree.gltf").unwrap_err();
        assert!(
            err.starts_with("tree.gltf reads `tri%20angle.bin`, which could not be read:"),
            "{err}"
        );
    }

    #[test]
    fn a_gltf_with_nothing_to_draw_is_refused() {
        let empty = r#"{"asset": {"version": "2.0"}, "scenes": [{"nodes": []}], "scene": 0}"#;
        let inputs = [("empty.gltf".to_owned(), empty.as_bytes().to_vec())];
        let err = import(
            AssetKind::Mesh,
            "empty.gltf",
            &Settings::Mesh(MeshSettings { scale: 1.0 }),
            Target::Rgba8,
            &inputs,
        )
        .unwrap_err();
        assert_eq!(
            err,
            "empty.gltf draws no triangles: no node in its scene has a triangle mesh"
        );
    }
}
