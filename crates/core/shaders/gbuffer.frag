#version 460

// The basepass: every opaque surface into the G-buffer (`gbuffer.glsl`), read
// exactly as `prepass.frag` reads it — the same march, the same surface
// function — because the resolve hands the rest of the frame a prepass
// derived from what this writes, and the forward pass's `EQUAL` test and
// every screen-space pass take that as the surface they shade. The decals are
// not here: they are blended into what this writes by a pass of their own
// (`gbuffer_decal.frag`) before the resolve reads it. Each declaration below
// is the prepass's, at the prepass's binding, since this pipeline draws with
// the prepass's layout and descriptor sets.
//
// The `ORRIN_GBUFFER_MAIN` variant is the basepass's for unflagged content
// (`gfx/vulkan/gbuffer.rs`): no emission and no second direction, so it has
// no emissive output and its second normal is the next location along.
// `ORRIN_GBUFFER_FOUR` with it is the same in a frame without decals, the
// only readers of an unflagged surface's second normal: the draft's four
// targets and no second-normal output at all.

layout(location = 0) in vec3 v_view_normal;
layout(location = 1) in vec3 v_view_tangent;
layout(location = 2) in vec3 v_view_bitangent;
layout(location = 3) in vec2 v_uv;
layout(location = 4) in vec3 v_color;
layout(location = 5) in vec4 v_clip;
layout(location = 6) in vec4 v_previous_clip;
layout(location = 7) in vec3 v_view_pos;
layout(location = 8) in vec3 v_world_pos;
layout(location = 9) flat in uint v_material;
layout(location = 10) flat in uint v_channels;

layout(location = 0) out vec4 f_velocity;
layout(location = 1) out vec4 f_normal;
layout(location = 2) out vec4 f_albedo;
#ifdef ORRIN_GBUFFER_MAIN
#ifndef ORRIN_GBUFFER_FOUR
layout(location = 4) out vec4 f_dual_normal;
#endif
#else
layout(location = 4) out vec4 f_emissive;
layout(location = 5) out vec4 f_dual_normal;
#endif

#include "material.glsl"
layout(set = 2, binding = 0, std430) readonly buffer Materials {
    GpuMaterial materials[];
};

#ifdef ORRIN_ALPHA_TO_COVERAGE
#include "mask_coverage.glsl"
#endif

// Keep in sync with MAX_TEXTURES in gfx/mod.rs.
const int MAX_TEXTURES = 192;
layout(set = 3, binding = 0) uniform texture2D u_textures[MAX_TEXTURES];
layout(set = 3, binding = 1) uniform sampler u_sampler;

layout(set = 0, binding = 0) uniform Frame {
    mat4 view;
    mat4 proj;
    mat4 inv_proj;
    mat4 prev_view_proj;
    vec4 jitter;
} frame;

vec4 sample_tex(uint index, vec2 uv) {
    return texture(sampler2D(u_textures[index], u_sampler), uv);
}

#ifdef ORRIN_CUSTOM_SURFACE
float surface_time() {
    return frame.jitter.z;
}
#endif

float parallax_height(uint index, vec2 uv, vec2 dx, vec2 dy) {
    return textureGrad(sampler2D(u_textures[index], u_sampler), uv, dx, dy).r;
}
#include "parallax.glsl"
#include "normal_map.glsl"
#include "surface.glsl"

#include "specular_aa.glsl"
#define ORRIN_GBUFFER_CAMERA
#include "gbuffer.glsl"

// After the packing, which says whether the target holds integers.
layout(location = 3) out GbufferSurfaceTexel f_surface;

void main() {
    GpuMaterial m = materials[v_material];

    mat3 TBN = mat3(normalize(v_view_tangent), normalize(v_view_bitangent), normalize(v_view_normal));

    vec2 uv = v_uv;
    float below = 0.0;
    if ((m.tex_flags.y & MATERIAL_PARALLAX) != 0u) {
        vec3 V = normalize(-v_view_pos);
        vec2 dx = dFdx(v_uv);
        vec2 dy = dFdy(v_uv);
        uv = parallax_occlusion_below(
            m.tex_flags.w,
            uv,
            normalize(vec3(dot(V, TBN[0]), dot(V, TBN[1]), dot(V, TBN[2]))),
            m.parallax.x,
            parallax_uv_per_metre(
                TBN[0], TBN[1], dx, dy, dFdx(v_view_pos), dFdy(v_view_pos)
            ),
            m.parallax.y,
            m.parallax.z,
            dx,
            dy,
            below
        );
    }

    SurfaceIn i;
    i.uv = uv;
    i.world_position = v_world_pos;
    i.vertex_color = v_color;
#ifdef ORRIN_CUSTOM_SURFACE
    mat3 view_to_world = transpose(mat3(frame.view));
    i.world_normal = view_to_world * TBN[2];
    i.view_dir = view_to_world * normalize(-v_view_pos);
#else
    i.world_normal = vec3(0.0);
    i.view_dir = vec3(0.0);
#endif
    SurfaceOut o = resolve_surface(m, i);

#ifdef ORRIN_ALPHA_TO_COVERAGE
    // Output 0's alpha, which the two-sample cutout pipeline's alpha to
    // coverage spends the samples by, as the forward pass's multisampled
    // cutouts do; that pipeline keeps it off the target, and every other
    // draw writes the reserved zero.
    float coverage = (m.tex_flags.y & MATERIAL_MASKED) != 0u ? mask_coverage(o.alpha) : 0.0;
#else
    const float coverage = 0.0;
#endif

    vec3 view_normal = normalize(TBN * o.normal);

    // A rotation keeps a normal's derivatives' lengths, so the view-space
    // normal's kernel is the forward pass's world-space one. Ahead of the cut
    // below, while every invocation in the quad is still running.
    float specular_kernel = specular_aa_kernel(view_normal);

    // The second direction, read from the lobe's map as `read_surface` reads
    // it, since a direction is per pixel in a way the table's constants are
    // not. Ahead of the cut for the same reason as the filter. A model with
    // none keeps the normal before the decals here, which they fade by.
    uint model = shading_model(m.tex_flags.y);
    vec3 second = view_normal;
    uint kind = model == SHADING_MODEL_SUBSURFACE ? GBUFFER_DUAL_SUBSURFACE : GBUFFER_DUAL_NORMAL;
#ifndef ORRIN_GBUFFER_MAIN
    if (model == SHADING_MODEL_CLEAR_COAT) {
        second = normalize(TBN * tangent_normal(sample_tex(m.tex_indices_ext.y, uv)));
    } else if (model == SHADING_MODEL_ANISOTROPY) {
        vec2 dir = sample_tex(m.tex_indices_ext.w, uv).rg * 2.0 - 1.0;
        if (dot(dir, dir) < ANISOTROPY_NEUTRAL) {
            dir = vec2(1.0, 0.0);
        }
        float c = m.anisotropy.y;
        float sn = m.anisotropy.z;
        vec3 stretch = TBN * vec3(dir.x * c - dir.y * sn, dir.x * sn + dir.y * c, 0.0);
        second = normalize(stretch - view_normal * dot(view_normal, stretch));
        kind = GBUFFER_DUAL_DIRECTION;
    }
#endif

#ifdef ORRIN_MASKED
    // The prepass's cut, on the same line: see `prepass.frag`.
    if (o.alpha < m.alpha.x) {
        discard;
    }
#endif

    f_normal = gbuffer_encode_normal(view_normal, v_channels);
    f_albedo = vec4(o.albedo, o.roughness);
#ifndef ORRIN_GBUFFER_FOUR
    f_dual_normal = gbuffer_encode_dual_normal(second, kind);
#endif

    GbufferSurface packed;
    packed.brdf = v_material;
    packed.depth_bias = gbuffer_encode_depth_bias(below);
    packed.shading_model = model;
    packed.metallic = o.metallic;
    packed.reflectance = m.params.z;
    packed.specular_kernel = specular_kernel;
    f_surface = gbuffer_encode_surface(packed);

#ifndef ORRIN_GBUFFER_MAIN
    // A zero alpha, which the subsurface model's ambient draw adds the
    // diffusion's radius onto, by the material its stencil says is here.
    f_emissive = vec4(o.emissive, 0.0);
#endif

    // The prepass's motion, written the prepass's way.
    if (v_previous_clip.w <= 0.0) {
        f_velocity = vec4(1e3, 1e3, 0.0, coverage);
        return;
    }
    vec2 now = (v_clip.xy / v_clip.w) * 0.5 + 0.5;
    vec2 before = (v_previous_clip.xy / v_previous_clip.w) * 0.5 + 0.5;
    f_velocity = vec4(now - before, 0.0, coverage);
}
