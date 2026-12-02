// Which punctual lights reach a pixel: the lookup half of `gfx/clusters.rs`,
// which bins them. One definition shared by every pass that lights a surface
// on screen — `shading.glsl` includes it — so two passes cannot read a pixel's
// lights out of two different clusters. A ray's hit reads `light_grid.glsl`
// instead.
//
// Included after `lights.glsl`, whose `Lighting` block carries the viewport and
// the depth slicing. The includer says where the lists are bound:
//
//     #define ORRIN_CLUSTERS_SET
//     #define ORRIN_CLUSTERS_BINDING

#ifndef ORRIN_CLUSTERS_GLSL
#define ORRIN_CLUSTERS_GLSL

#ifndef ORRIN_LIGHTS_GLSL
#error "include lights.glsl before clusters.glsl"
#endif

// Lock-stepped with `TILES_X`, `TILES_Y` and `SLICES` in gfx/clusters.rs.
const uint CLUSTER_TILES_X = 16u;
const uint CLUSTER_TILES_Y = 9u;
const uint CLUSTER_SLICES = 24u;
const uint CLUSTER_COUNT = CLUSTER_TILES_X * CLUSTER_TILES_Y * CLUSTER_SLICES;

// Per cluster: (point offset, point count, spot offset, spot count) into
// `cluster_lights`.
layout(set = ORRIN_CLUSTERS_SET, binding = ORRIN_CLUSTERS_BINDING, std430) readonly buffer LightClusters {
    uvec4 cluster_ranges[CLUSTER_COUNT];
    uint cluster_lights[];
};

// The cluster a fragment reads: its screen tile and the exponential depth slice
// its view depth falls in. Mirrored by `cluster_of` in gfx/clusters.rs, whose
// tests are what hold the binning conservative against this lookup.
uint light_cluster(vec2 frag, float view_depth) {
    vec2 tiles = vec2(CLUSTER_TILES_X, CLUSTER_TILES_Y);
    uvec2 tile = uvec2(clamp(floor(frag * lighting.viewport.zw * tiles), vec2(0.0), tiles - 1.0));
    float slice = floor(log(max(view_depth, 1e-6)) * lighting.clusters.x - lighting.clusters.y);
    uint z = uint(clamp(slice, 0.0, float(CLUSTER_SLICES - 1u)));
    return (z * CLUSTER_TILES_Y + tile.y) * CLUSTER_TILES_X + tile.x;
}

#endif // ORRIN_CLUSTERS_GLSL
