//! Thumbnails as GPUI images, made the first time each is shown and kept for
//! the session — the egui editor's `Previews`, carried over.
//!
//! The pixels come from the engine: a mesh's were rendered at import and kept
//! in `AssetPreviews`, a texture's are the import's own thumbnail, and a
//! material's are rendered here from the numbers kept for it by
//! `gfx::thumbnail`. Either way the work happens once per asset, on the first
//! frame that draws it, and every later frame is an `Arc` clone. A mesh's
//! picture is never made again, because a handle never changes meaning; a
//! material's is kept with the surface it was rendered from and made again
//! when that changes, since a material asset is edited, saved and undone in
//! place.

use std::collections::HashMap;
use std::sync::Arc;

use gpui_kit::RenderImage;
use orrin_core::asset_db::{AssetDatabase, AssetKind, CacheKey};
use orrin_core::gfx::BlendMode;
use orrin_core::gfx::thumbnail::{self, Albedo, Pixels, Surface, Thumbnail};
use orrin_core::scene::{AssetPreviews, MaterialHandle, MeshHandle};
use orrin_ecs::World;
use orrin_registry::AssetId;

pub type Picture = Arc<RenderImage>;

#[derive(Default)]
pub struct Previews {
    /// `None` is remembered too: an asset with nothing to show is asked about
    /// every time its slot is drawn.
    meshes: HashMap<u32, Option<Picture>>,
    materials: HashMap<u32, (Option<Surface>, Option<Picture>)>,
    assets: HashMap<AssetId, (Source, Picture)>,
}

/// What an asset's picture was made from, which changes when it should be
/// made again.
#[derive(Clone, Debug, PartialEq)]
enum Source {
    Imported(CacheKey),
    Material(Surface),
}

impl Previews {
    pub fn mesh(&mut self, world: &World, handle: MeshHandle) -> Option<Picture> {
        self.meshes
            .entry(handle.0)
            .or_insert_with(|| {
                let previews = world.get_resource::<AssetPreviews>()?;
                Some(picture(&previews.mesh(handle)?.thumbnail))
            })
            .clone()
    }

    pub fn material(&mut self, world: &World, handle: MaterialHandle) -> Option<Picture> {
        let previews = world.get_resource::<AssetPreviews>();
        let surface = previews
            .as_ref()
            .and_then(|previews| Some(&previews.material(handle)?.surface));
        if let Some((drawn, made)) = self.materials.get(&handle.0)
            && drawn.as_ref() == surface
        {
            return made.clone();
        }
        let made = surface.map(|surface| picture(&thumbnail::material(surface)));
        self.materials
            .insert(handle.0, (surface.cloned(), made.clone()));
        made
    }

    /// An asset's picture: a texture's or a mesh's from its import, a
    /// material rendered on a sphere from its file. `None` for a kind that has
    /// none, or one not imported yet.
    pub fn asset(&mut self, db: &AssetDatabase, id: AssetId) -> Option<Picture> {
        let source = match db.get(id)?.kind {
            AssetKind::Texture | AssetKind::Mesh => Source::Imported(db.thumbnail(id)?.0),
            AssetKind::Material => Source::Material(material_surface(db, id)?),
            _ => return None,
        };
        if let Some((drawn, made)) = self.assets.get(&id)
            && *drawn == source
        {
            return Some(made.clone());
        }
        let made = match &source {
            Source::Imported(_) => picture(db.thumbnail(id)?.1),
            Source::Material(surface) => picture(&thumbnail::material(surface)),
        };
        self.assets.insert(id, (source, made.clone()));
        Some(made)
    }
}

/// A mesh's size, for the line under its name.
pub fn mesh_summary(world: &World, handle: MeshHandle) -> Option<String> {
    let previews = world.get_resource::<AssetPreviews>()?;
    let triangles = previews.mesh(handle)?.triangles;
    Some(format!("{} triangles", grouped(triangles)))
}

/// A material's blend and finish, for the line under its name.
pub fn material_summary(world: &World, handle: MaterialHandle) -> Option<String> {
    let previews = world.get_resource::<AssetPreviews>()?;
    let preview = previews.material(handle)?;
    let finish = if preview.surface.metallic >= 0.5 {
        format!("metal {:.2}", preview.surface.metallic)
    } else {
        format!("rough {:.2}", preview.surface.roughness)
    };
    Some(format!("{} · {finish}", blend_name(preview.blend)))
}

pub fn blend_name(blend: BlendMode) -> &'static str {
    match blend {
        BlendMode::Opaque => "Opaque",
        BlendMode::Masked => "Masked",
        BlendMode::Blend => "Blended",
        _ => "Transmissive",
    }
}

/// What material `id`'s sphere shows: its file's colour and finish, and its
/// albedo texture's thumbnail reduced to the few texels a sphere can show.
fn material_surface(db: &AssetDatabase, id: AssetId) -> Option<Surface> {
    let file = db.material_file(id)?;
    let material = &file.material;
    let albedo = file
        .textures
        .albedo
        .and_then(|texture| db.thumbnail(texture))
        .and_then(|(_, picture)| Albedo::reduce(&rgba(picture), picture.size, picture.size));
    Some(Surface {
        base_color: material.base_color,
        metallic: material.metallic,
        roughness: material.roughness,
        emissive: material.emissive,
        albedo,
    })
}

fn rgba(thumbnail: &Thumbnail) -> Vec<u8> {
    match &thumbnail.pixels {
        Pixels::Rgba(rgba) => rgba.clone(),
        Pixels::GreyAlpha(la) => la
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|&[l, a]| [l, l, l, a])
            .collect(),
    }
}

/// RGBA rows as the BGRA image GPUI draws.
pub fn from_rgba(mut pixels: Vec<u8>, width: u32, height: u32) -> Option<Picture> {
    for pixel in pixels.as_chunks_mut::<4>().0 {
        pixel.swap(0, 2);
    }
    let buffer = image::RgbaImage::from_raw(width, height, pixels)?;
    Some(Arc::new(RenderImage::new(vec![image::Frame::new(buffer)])))
}

fn picture(thumbnail: &Thumbnail) -> Picture {
    let side = thumbnail.size;
    from_rgba(rgba(thumbnail), side, side).expect("a thumbnail is as large as it says")
}

/// `4812` as `4 812`: read at a glance, and a space cannot be mistaken for a
/// decimal point in any locale.
fn grouped(value: u32) -> String {
    let digits = value.to_string();
    let mut out = String::new();
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            out.push(' ');
        }
        out.push(digit);
    }
    out
}
