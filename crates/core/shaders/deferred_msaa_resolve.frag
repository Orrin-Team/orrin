#version 460
#extension GL_EXT_samplerless_texture_functions : require

// What the single-sample passes after the two-sample G-buffer read of it
// (`gfx/vulkan/gbuffer.rs`): the normal and the motion the screen-space passes
// take, copied from sample 0; the prepass's material target, derived from
// sample 0 as `deferred_resolve.frag` derives it; the pixels whose two samples
// are different surfaces, marked in the edges; and the prepass's depth.
//
// Both samples of a pixel one fragment covered hold the same values, shaded
// at the pixel's centre, so away from an edge sample 0 is what the
// single-sample basepass writes. The depth is not: each sample has its own,
// at its own location. Depth is affine across a plane and the two standard
// locations straddle the centre, so where the samples are one surface their
// mean is the centre's depth; at an edge it is sample 0's, as the rest is.
//
// An `ORRIN_DETAIL_DEPTH` variant also writes the detail depth, from the
// depth written here and sample 0's bias.
//
// Every pixel is written on every path, sky included.

layout(set = 0, binding = 0) uniform texture2DMS u_depth;
layout(set = 0, binding = 1) uniform texture2DMS u_velocity;
layout(set = 0, binding = 2) uniform texture2DMS u_normal;
layout(set = 0, binding = 3) uniform texture2DMS u_albedo;
layout(set = 0, binding = 4) uniform texture2DMS u_surface;

layout(location = 0) out vec4 f_velocity;
layout(location = 1) out vec4 f_normal;
layout(location = 2) out vec4 f_material;
layout(location = 3) out float f_edge;

#ifdef ORRIN_DETAIL_DEPTH
// The prepass's camera block, whose jittered projection the depth was
// rasterised with.
layout(set = 1, binding = 0) uniform Frame {
    mat4 view;
    mat4 proj;
    mat4 inv_proj;
} frame;

layout(location = 4) out float f_detail_depth;
#endif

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
    vec4 albedo = texelFetch(u_albedo, pixel, 0);
    GbufferSurface s = gbuffer_decode_surface(texelFetch(u_surface, pixel, 0));
    vec3 f0 = mix(vec3(0.16 * s.reflectance * s.reflectance), albedo.rgb, s.metallic);
    f_material = vec4(f0, albedo.a);
    f_edge = edge ? 1.0 : 0.0;
    float resolved = edge ? depth : 0.5 * (depth + other_depth);
    gl_FragDepth = resolved;
#ifdef ORRIN_DETAIL_DEPTH
    f_detail_depth = gbuffer_detail_depth(
        resolved,
        s.depth_bias,
        gl_FragCoord.xy / vec2(textureSize(u_depth)),
        frame.proj,
        frame.inv_proj
    );
#endif
}
