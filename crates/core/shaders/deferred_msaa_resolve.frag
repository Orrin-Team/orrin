#version 460
#extension GL_EXT_samplerless_texture_functions : require

// The two-sample G-buffer handed to everything after it as the single-sample
// one it was written against (`gfx/vulkan/gbuffer.rs`): every target copied
// from sample 0, the pixels whose two samples are different surfaces marked
// in the edges, and the prepass's depth.
//
// Both samples of a pixel one fragment covered hold the same values, shaded
// at the pixel's centre, so away from an edge sample 0 is what the
// single-sample basepass writes. The depth is not: each sample has its own,
// at its own location. Depth is affine across a plane and the two standard
// locations straddle the centre, so where the samples are one surface their
// mean is the centre's depth; at an edge it is sample 0's, as the rest is.
//
// Every pixel is written on every path, sky included.

layout(set = 0, binding = 0) uniform texture2DMS u_depth;
layout(set = 0, binding = 1) uniform texture2DMS u_velocity;
layout(set = 0, binding = 2) uniform texture2DMS u_normal;
layout(set = 0, binding = 3) uniform texture2DMS u_albedo;
layout(set = 0, binding = 4) uniform texture2DMS u_surface;
layout(set = 0, binding = 5) uniform texture2DMS u_emissive;
layout(set = 0, binding = 6) uniform texture2DMS u_dual_normal;

layout(location = 0) out vec4 f_velocity;
layout(location = 1) out vec4 f_normal;
layout(location = 2) out vec4 f_albedo;
layout(location = 3) out uvec4 f_surface;
layout(location = 4) out vec4 f_emissive;
layout(location = 5) out vec4 f_dual_normal;
layout(location = 6) out float f_edge;

#include "depth.glsl"
#include "gbuffer.glsl"

// Two samples of one surface lie a fraction of a pixel apart, so their
// normals differ by little unless a crease or another object falls between
// them: about 26 degrees.
const float EDGE_NORMAL_COS = 0.9;

// The view distances' difference over the nearer, which for a reversed
// depth is `|d0 - d1| / min(d0, d1)`. Two percent: a plane seen within about
// 85 degrees of face on stays under it across the samples' spacing at a
// 60-degree field of view and 720 lines, and a separate surface behind the
// same material is further back than that.
const float EDGE_DEPTH_RATIO = 0.02;

void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    uvec4 surface = gbuffer_surface_bits(texelFetch(u_surface, pixel, 0));
    uvec4 other = gbuffer_surface_bits(texelFetch(u_surface, pixel, 1));
    float depth = texelFetch(u_depth, pixel, 0).r;
    float other_depth = texelFetch(u_depth, pixel, 1).r;

    uint model = surface.g >> 12;
    bool edge = surface.r != other.r || model != other.g >> 12;
    // Both sky, which the clears leave alike, or one surface.
    if (!edge && model != SHADING_MODEL_SKY) {
        vec4 normal = texelFetch(u_normal, pixel, 0);
        edge = dot(gbuffer_decode_normal(normal), gbuffer_decode_normal(texelFetch(u_normal, pixel, 1)))
                < EDGE_NORMAL_COS
            || abs(depth - other_depth) > EDGE_DEPTH_RATIO * depth_farthest(depth, other_depth);
    }

    f_velocity = texelFetch(u_velocity, pixel, 0);
    f_normal = texelFetch(u_normal, pixel, 0);
    f_albedo = texelFetch(u_albedo, pixel, 0);
    f_surface = surface;
    f_emissive = texelFetch(u_emissive, pixel, 0);
    f_dual_normal = texelFetch(u_dual_normal, pixel, 0);
    f_edge = edge ? 1.0 : 0.0;
    gl_FragDepth = edge ? depth : 0.5 * (depth + other_depth);
}
