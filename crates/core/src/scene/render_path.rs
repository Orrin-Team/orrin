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
/// deferred frame.
#[derive(Clone, Copy, Debug, PartialEq, Reflect)]
pub struct DeferredSettings {
    /// The share of the view's height a surface's bounds must span to be
    /// large: zero draws every unmasked surface into the prepass, and `inf`
    /// none but the marked ones, which with none marked declares no prepass.
    pub prepass_size: f32,
}

impl Default for DeferredSettings {
    fn default() -> Self {
        Self { prepass_size: 0.05 }
    }
}
