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
