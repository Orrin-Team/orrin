#version 460
#extension GL_EXT_samplerless_texture_functions : require

// One decal blended into the G-buffer the basepass wrote, over its box's back
// faces (`gbuffer_decal.vert`): the pixel's position from the basepass's
// depth, tested against the box, then the forward pass's `apply_decals` for
// this one decal, mirrored line for line where it can be. What it cannot be,
// and how each target is blended, is `gfx/vulkan/gbuffer.rs`.
//
// One draw a decal, and a second, told apart by `second`, for one that
// authors a roughness, since fading the roughness and adding the decal's need
// two blends. The first lays the colour by its coverage, fades the roughness
// under it, and blends the encoded normal toward the tilt; the second adds the
// decal's roughness times its coverage.
//
// The `ORRIN_DECAL_ID` variant is the draw of a decal that names a material,
// in a node ahead of the others': that material cut into the integer target
// and the two it must agree with, where the coverage reaches a half.
//
// The `ORRIN_MSAA` variants draw into the G-buffer at two samples, a sample
// at a time: they read the depth at `gl_SampleID`, which by the Vulkan spec
// shades the draw once a sample, and put the position back at that sample's
// standard location, so each sample is tested against the box, stamped or
// discarded on its own. The neighbours are read at the same sample, at their
// own locations, so a step is still one pixel wide.

layout(push_constant) uniform Push {
    // After the vertex stage's matrix.
    layout(offset = 64) uint decal;
#ifdef ORRIN_DECAL_ID
    // The decal's material, its row in the material table.
    uint material;
#else
    uint second;
#endif
} push;

#ifdef ORRIN_DECAL_ID
layout(location = 1) out vec4 f_dual_normal;
layout(location = 2) out vec4 f_emissive;

#include "material.glsl"
layout(set = 2, binding = 0, std430) readonly buffer Materials {
    GpuMaterial materials[];
};
#else
layout(location = 0) out vec4 f_albedo;
layout(location = 1) out vec4 f_normal;
#endif

// The prepass's camera block and its textures, at the prepass's bindings, since
// this pipeline lifts the prepass layout's sets; the depth is set 4, and the
// second normal beside it, which the `ORRIN_DECAL_ID` variant attaches and so
// leaves unread there.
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

#ifdef ORRIN_MSAA
layout(set = 4, binding = 0) uniform texture2DMS u_depth;
#define DEPTH_SAMPLE gbuffer_sample_location(gl_SampleID)
float depth_at(ivec2 pixel) {
    return texelFetch(u_depth, pixel, gl_SampleID).r;
}
ivec2 depth_size() {
    return textureSize(u_depth);
}
#ifndef ORRIN_DECAL_ID
layout(set = 4, binding = 1) uniform texture2DMS u_dual_normal;
vec4 dual_normal_at(ivec2 pixel) {
    return texelFetch(u_dual_normal, pixel, gl_SampleID);
}
#endif
#else
layout(set = 4, binding = 0) uniform texture2D u_depth;
const vec2 DEPTH_SAMPLE = vec2(0.5);
float depth_at(ivec2 pixel) {
    return texelFetch(u_depth, pixel, 0).r;
}
ivec2 depth_size() {
    return textureSize(u_depth, 0);
}
#ifndef ORRIN_DECAL_ID
layout(set = 4, binding = 1) uniform texture2D u_dual_normal;
vec4 dual_normal_at(ivec2 pixel) {
    return texelFetch(u_dual_normal, pixel, 0);
}
#endif
#endif

// The index is the decal's, uniform across the draw.
vec4 decal_sample(uint index, vec2 uv, vec2 dx, vec2 dy) {
    return textureGrad(sampler2D(u_textures[index], u_sampler), uv, dx, dy);
}
#include "decals.glsl"
#include "depth.glsl"
#define ORRIN_GBUFFER_CAMERA
#include "gbuffer.glsl"

#ifdef ORRIN_DECAL_ID
// After the packing, which says whether the target holds integers.
layout(location = 0) out GbufferSurfaceTexel f_surface;
#endif

vec3 position_at(ivec2 pixel, vec2 size) {
    return gbuffer_world_position((vec2(pixel) + DEPTH_SAMPLE) / size, depth_at(pixel));
}

void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    float depth = depth_at(pixel);
    if (depth_is_far(depth)) {
        discard;
    }
    ivec2 last = depth_size() - 1;
    vec2 size = vec2(last + 1);
    vec3 P = gbuffer_world_position((vec2(pixel) + DEPTH_SAMPLE) / size, depth);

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
    // across a quad the box's fragments may sit on different surfaces, as may
    // a neighbour's same sample at a silhouette, and the nearer neighbour is
    // usually on this one. The texture's gradients come from them, and the
    // receiver's plane where it has no normal of its own below.
    vec3 right = position_at(min(pixel + ivec2(1, 0), last), size) - P;
    vec3 left = P - position_at(max(pixel - ivec2(1, 0), ivec2(0)), size);
    vec3 below = position_at(min(pixel + ivec2(0, 1), last), size) - P;
    vec3 above = P - position_at(max(pixel - ivec2(0, 1), ivec2(0)), size);
    vec3 ddx_world = dot(right, right) < dot(left, left) ? right : left;
    vec3 ddy_world = dot(below, below) < dot(above, above) ? below : above;

    // The receiver's plane, turned to the camera.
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

    // The forward pass fades by the shading normal, which is in the target
    // this draw writes; the basepass keeps it in the second normal too, where
    // the model has no second direction. Unflipped, as forward's. The plane
    // stands in where the second normal is a tangent: at a contact line its
    // nearer neighbour is the other surface, whose facing it takes.
#ifdef ORRIN_DECAL_ID
    vec3 receiver = n;
#else
    vec4 dual = dual_normal_at(pixel);
    vec3 receiver = gbuffer_dual_normal_kind(dual) == GBUFFER_DUAL_DIRECTION
        ? n
        : transpose(mat3(frame.view)) * gbuffer_decode_normal(dual);
#endif
    float facing = dot(receiver, d.axis_n.xyz);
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
#ifdef ORRIN_DECAL_ID
    if (coverage < 0.5) {
        discard;
    }
    GpuMaterial m = materials[push.material];
    GbufferSurface s;
    s.brdf = push.material;
    s.depth_bias = 0u;
    s.shading_model = shading_model(m.tex_flags.y);
    // The decal's own metallic where it authors a surface, as forward takes
    // it, and the material's otherwise: the two share a channel with the
    // reflectance, which is the material's.
    s.metallic = m.params.x;
    if ((d.tex.w & DECAL_SURFACE) != 0u) {
        s.metallic = clamp(d.params.x * decal_sample(d.tex.z, uv, duv_dx, duv_dy).b, 0.0, 1.0);
    }
    s.reflectance = m.params.z;
    // Masked off: the basepass's kernel stays.
    s.specular_kernel = 0.0;
    f_surface = gbuffer_encode_surface(s);

    // The coat's normal is the receiver's plane, which a puddle's surface is,
    // and so is the normal the decals after this fade by where the model has
    // no second direction: the basepass's is under this draw's attachment. An
    // anisotropic stretch runs along the decal's own axes, rotated as the
    // material's tangent frame rotates it; no lobe map is read.
    bool subsurface = s.shading_model == SHADING_MODEL_SUBSURFACE;
    vec3 second = n;
    uint kind = subsurface ? GBUFFER_DUAL_SUBSURFACE : GBUFFER_DUAL_NORMAL;
    if (s.shading_model == SHADING_MODEL_ANISOTROPY) {
        vec3 stretch = d.axis_u.xyz * m.anisotropy.y - d.axis_v.xyz * m.anisotropy.z;
        second = stretch - n * dot(n, stretch);
        float second2 = dot(second, second);
        second = second2 > 1e-12 ? second * inversesqrt(second2) : normalize(cross(n, d.axis_v.xyz));
        kind = GBUFFER_DUAL_DIRECTION;
    }
    f_dual_normal = gbuffer_encode_dual_normal(mat3(frame.view) * second, kind);

    // The radius the diffusion masks by, as the basepass writes it; the
    // emission under it is masked off and stays the receiver's.
    float scatter = 0.0;
    if (subsurface) {
        vec3 radius = max(m.subsurface_radius.rgb, vec3(1e-6));
        scatter = max(max(radius.r, radius.g), radius.b);
    }
    f_emissive = vec4(0.0, 0.0, 0.0, scatter);
#else
    if (coverage <= 0.0) {
        discard;
    }

    // Forward's tilt `t`, in view space as the target is, blended over the
    // encoded `N` with `a = m / (1 + m)` toward the encoding of `t / m`, where
    // `m` is its largest component: that decodes to `(N + t) / (1 + m)`,
    // forward's direction, with every component inside the target's range.
    // A zero alpha leaves the normal as it was.
    vec4 normal = vec4(0.5, 0.5, 0.5, 0.0);
    if ((d.tex.w & DECAL_NORMAL) != 0u) {
        vec2 tangent_xy = decal_sample(d.tex.y, uv, duv_dx, duv_dy).xy * 2.0 - 1.0;
        vec3 world_tilt = d.axis_u.xyz * tangent_xy.x - d.axis_v.xyz * tangent_xy.y;
        vec3 tilt = mat3(frame.view) * world_tilt * (coverage * d.params.z);
        float m = max(max(abs(tilt.x), abs(tilt.y)), abs(tilt.z));
        if (m > 1e-6) {
            normal = vec4(tilt / m * 0.5 + 0.5, m / (1.0 + m));
        }
    }

    if (push.second == 0u) {
        f_albedo = vec4(d.base_color.rgb * albedo_tex.rgb, coverage);
        f_normal = normal;
    } else {
        float roughness = 0.0;
        if ((d.tex.w & DECAL_SURFACE) != 0u) {
            vec4 mr = decal_sample(d.tex.z, uv, duv_dx, duv_dy);
            roughness = clamp(d.params.y * mr.g, 0.04, 1.0);
        }
        f_albedo = vec4(0.0, 0.0, 0.0, roughness * coverage);
        f_normal = vec4(0.0);
    }
#endif
}
