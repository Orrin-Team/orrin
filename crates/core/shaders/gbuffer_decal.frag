#version 460
#extension GL_EXT_samplerless_texture_functions : require

// One decal blended into the G-buffer the basepass wrote, over its box's back
// faces (`gbuffer_decal.vert`): the pixel's position from the basepass's
// depth, tested against the box, then the forward pass's `apply_decals` for
// this one decal, mirrored line for line where it can be. What it cannot be,
// and how each target is blended, is `gfx/vulkan/gbuffer.rs`.
//
// Two draws a decal, told apart by `second`, since the roughness and the
// normal's signed tilt each need a blend the other draw's cannot give. The
// first lays the colour by its coverage, fades the roughness under it in a
// decal that authors one, and adds the tilt's positive half to the encoded
// normal; the second adds the decal's roughness times its coverage and takes
// the tilt's negative half away.

layout(push_constant) uniform Push {
    // After the vertex stage's matrix.
    layout(offset = 64) uint decal;
    uint second;
} push;

layout(location = 0) out vec4 f_albedo;
layout(location = 1) out vec4 f_normal;

// The prepass's camera block and its textures, at the prepass's bindings, since
// this pipeline lifts the prepass layout's sets; the depth is set 4.
layout(set = 0, binding = 0) uniform Frame {
    mat4 view;
    mat4 proj;
    mat4 inv_proj;
    mat4 prev_view_proj;
    vec4 jitter;
} frame;

// Keep in sync with MAX_TEXTURES in gfx/mod.rs.
const int MAX_TEXTURES = 192;
layout(set = 3, binding = 0) uniform texture2D u_textures[MAX_TEXTURES];
layout(set = 3, binding = 1) uniform sampler u_sampler;

layout(set = 4, binding = 0) uniform texture2D u_depth;

// The index is the decal's, uniform across the draw.
vec4 decal_sample(uint index, vec2 uv, vec2 dx, vec2 dy) {
    return textureGrad(sampler2D(u_textures[index], u_sampler), uv, dx, dy);
}
#include "decals.glsl"
#include "depth.glsl"
#define ORRIN_GBUFFER_CAMERA
#include "gbuffer.glsl"

vec3 position_at(ivec2 pixel, vec2 size) {
    return gbuffer_world_position((vec2(pixel) + 0.5) / size, texelFetch(u_depth, pixel, 0).r);
}

void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    float depth = texelFetch(u_depth, pixel, 0).r;
    if (depth_is_far(depth)) {
        discard;
    }
    ivec2 last = textureSize(u_depth, 0) - 1;
    vec2 size = vec2(last + 1);
    vec3 P = gbuffer_world_position(gl_FragCoord.xy / size, depth);

    // A thousandth of the box's own size more than forward's test, because a
    // position put back from the depth is a few millionths off where the
    // varying was exact: a surface lying in a face of the box would otherwise
    // land in it one triangle and miss it the next.
    GpuDecal d = decal_block.decals[push.decal];
    vec3 local = (d.world_to_decal * vec4(P, 1.0)).xyz;
    if (any(greaterThan(abs(local), vec3(0.5005)))) {
        discard;
    }

    // A world step to the nearer neighbour on each axis, in `dFdx`'s place:
    // across a quad the box's fragments may sit on different surfaces, and
    // the nearer neighbour is on this one. The texture's gradients and the
    // receiver's facing both come from them.
    vec3 right = position_at(min(pixel + ivec2(1, 0), last), size) - P;
    vec3 left = P - position_at(max(pixel - ivec2(1, 0), ivec2(0)), size);
    vec3 below = position_at(min(pixel + ivec2(0, 1), last), size) - P;
    vec3 above = P - position_at(max(pixel - ivec2(0, 1), ivec2(0)), size);
    vec3 ddx_world = dot(right, right) < dot(left, left) ? right : left;
    vec3 ddy_world = dot(below, below) < dot(above, above) ? below : above;

    // The receiver's plane, turned to the camera, where the forward pass reads
    // its shading normal: that normal is in the target this draw writes.
    vec3 n = cross(ddx_world, ddy_world);
    float length2 = dot(n, n);
    if (!(length2 > 1e-24 && length2 < 1e30)) {
        discard;
    }
    n *= inversesqrt(length2);
    vec3 eye = transpose(mat3(frame.view)) * -frame.view[3].xyz;
    if (dot(n, eye - P) < 0.0) {
        n = -n;
    }

    float facing = dot(n, d.axis_n.xyz);
    float fade = smoothstep(d.params.w, mix(d.params.w, 1.0, 0.25), facing);
    if (fade <= 0.0) {
        discard;
    }

    vec2 uv = vec2(local.x + 0.5, 0.5 - local.y);
    vec3 dlocal_x = mat3(d.world_to_decal) * ddx_world;
    vec3 dlocal_y = mat3(d.world_to_decal) * ddy_world;
    vec2 duv_dx = vec2(dlocal_x.x, -dlocal_x.y);
    vec2 duv_dy = vec2(dlocal_y.x, -dlocal_y.y);

    vec4 albedo_tex = decal_sample(d.tex.x, uv, duv_dx, duv_dy);
    float coverage = clamp(d.base_color.a * albedo_tex.a * fade, 0.0, 1.0);
    if (coverage <= 0.0) {
        discard;
    }

    // In view space and halved, as the target encodes a normal: added to
    // `n / 2 + 1/2` it decodes to `normalize(N + tilt)`, the forward pass's
    // sum, with no need to read the `N` under it.
    vec3 tilt = vec3(0.0);
    if ((d.tex.w & DECAL_NORMAL) != 0u) {
        vec2 tangent_xy = decal_sample(d.tex.y, uv, duv_dx, duv_dy).xy * 2.0 - 1.0;
        vec3 world_tilt = d.axis_u.xyz * tangent_xy.x - d.axis_v.xyz * tangent_xy.y;
        tilt = mat3(frame.view) * world_tilt * (coverage * d.params.z * 0.5);
    }

    if (push.second == 0u) {
        f_albedo = vec4(d.base_color.rgb * albedo_tex.rgb, coverage);
        f_normal = vec4(max(tilt, vec3(0.0)), 0.0);
    } else {
        float roughness = 0.0;
        if ((d.tex.w & DECAL_SURFACE) != 0u) {
            vec4 mr = decal_sample(d.tex.z, uv, duv_dx, duv_dy);
            roughness = clamp(d.params.y * mr.g, 0.04, 1.0);
        }
        f_albedo = vec4(0.0, 0.0, 0.0, roughness * coverage);
        f_normal = vec4(max(-tilt, vec3(0.0)), 0.0);
    }
}
