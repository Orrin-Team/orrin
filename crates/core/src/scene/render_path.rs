use orrin_registry::Reflect;

/// How the opaque surfaces are lit.
///
/// Forward+ lights each surface as it is rasterised, against the lights the
/// clustered grid assigns to its cell, and is the default. Deferred is the
/// option beside it rather than its replacement: the surfaces write what they
/// are to a G-buffer, and lighting is then a set of screen-space passes over
/// it, which trades bandwidth for shading cost that no longer scales with
/// overdraw or with how many lights reach one surface. Blended and refractive
/// surfaces are lit forward on either path. Structural: a change recompiles
/// the frame's graph.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Reflect)]
pub enum RenderPath {
    #[default]
    ForwardPlus,
    Deferred,
}

/// What the deferred path draws into depth before its basepass.
///
/// The Threat Interactive draft's partial prepass: a surface that covers much
/// of the screen is drawn into depth alone first, so that what it hides fails
/// the depth test before writing a G-buffer texel, and is then written once a
/// pixel under an equal test. A small one is not worth its second vertex pass
/// and is drawn once. Cutouts are never drawn into it, since a depth-only cut
/// pays the texture read the prepass exists to save. `MeshLighting::
/// always_prepass` marks a mesh large whatever its size. Read only by a
/// deferred frame. The default is the draft's frame: the G-buffer at two
/// samples, resolved by SMAA 4x.
#[derive(Clone, Copy, Debug, PartialEq, Reflect)]
pub struct DeferredSettings {
    /// The share of the view's height a surface's bounds must span to be
    /// large: zero draws every unmasked surface into the prepass, and `inf`
    /// none but the marked ones, which with none marked declares no prepass.
    pub prepass_size: f32,
    /// Whether the contact shadows and the ambient occlusion read the depth
    /// with a parallax-mapped surface's relief imprinted into it, so the
    /// grooves the march draws shadow and occlude as grooves, rather than the
    /// flat depth its geometry rasterised. Off is the forward path's picture
    /// of those surfaces.
    #[reflect(default = true)]
    pub detail_depth: bool,
    /// Whether the G-buffer is drawn at two samples, the draft's MSAA, where
    /// the device can (`Feature::DeferredMsaa`); one where it cannot, with a
    /// warning. Not the forward path's `TaaSettings::msaa`. A pixel's second
    /// sample is lit only where its two are different surfaces, and `resolve`
    /// says how the two become the picture. On in a new scene; a scene saved
    /// before it existed reads `false`, the one sample it was drawn at.
    #[reflect(default)]
    pub msaa: bool,
    /// How a frame drawn at two samples resolves them. Ignored at one.
    /// `Smaa4x` in a new scene, the draft's; a scene saved before it existed
    /// reads the type's default, `Average`.
    #[reflect(default)]
    pub resolve: DeferredResolve,
}

/// How a deferred frame at two samples turns them into the picture.
///
/// The type's default is `Average`, not the draft's `Smaa4x` that
/// `DeferredSettings::default` asks for, because `#[reflect(default)]` reads
/// it into a scene saved before the field existed, which resolved that way.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Reflect)]
pub enum DeferredResolve {
    /// The two averaged in linear light into the frame's colour, which the
    /// post chain and the temporal resolve then take as any frame's.
    #[default]
    Average,
    /// Each sample tone-mapped apart, the draft's MSAA separation, and the two
    /// resolved by SMAA S2x in place of the temporal resolve
    /// (`vulkan::smaa`): no jitter and no history.
    /// Only at native resolution, with the engine's own resolve asked for
    /// and no path-traced reference, on a device that can store the samples
    /// (`Feature::DeferredSmaa`); elsewhere `Average`, with a warning.
    Smaa,
    /// `Smaa` and its temporal half, the reference's SMAA 4x: the projection
    /// jittered over two phases, and each frame's S2x blended with the last
    /// one's reprojected, so each pixel is resolved from four positions. Costs
    /// a reprojection pass, two images kept from frame to frame, and a frame
    /// of lag where the history is rejected, as a temporal resolve does.
    /// Falls back as `Smaa` does.
    Smaa4x,
}

impl Default for DeferredSettings {
    fn default() -> Self {
        Self {
            prepass_size: 0.05,
            detail_depth: true,
            msaa: true,
            resolve: DeferredResolve::Smaa4x,
        }
    }
}
