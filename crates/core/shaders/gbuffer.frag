#version 460

// The basepass: every opaque surface into the G-buffer (`gbuffer.glsl`), read
// exactly as `prepass.frag` reads it — the same march, the same surface
// function, the same decals — because the resolve hands the rest of the frame
// a prepass derived from what this writes, and the forward pass's `EQUAL`
// test and every screen-space pass take that as the surface they shade.
// Each declaration below is the prepass's, at the prepass's binding, since
// this pipeline draws with the prepass's layout and descriptor sets.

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
layout(location = 3) out uvec4 f_surface;
layout(location = 4) out vec4 f_emissive;
layout(location = 5) out vec4 f_dual_normal;

#include "material.glsl"
layout(set = 2, binding = 0, std430) readonly buffer Materials {
    GpuMaterial materials[];
};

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

vec4 decal_sample(uint index, vec2 uv, vec2 dx, vec2 dy) {
    return textureGrad(sampler2D(u_textures[index], u_sampler), uv, dx, dy);
}
#include "decals.glsl"
#include "specular_aa.glsl"
#define ORRIN_GBUFFER_CAMERA
#include "gbuffer.glsl"

void main() {
    GpuMaterial m = materials[v_material];

    mat3 TBN = mat3(normalize(v_view_tangent), normalize(v_view_bitangent), normalize(v_view_normal));

    vec2 uv = v_uv;
    if ((m.tex_flags.y & MATERIAL_PARALLAX) != 0u) {
        vec3 V = normalize(-v_view_pos);
        vec2 dx = dFdx(v_uv);
        vec2 dy = dFdy(v_uv);
        uv = parallax_occlusion(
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
            dy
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

    vec3  albedo     = o.albedo;
    float metallic   = o.metallic;
    float roughness  = o.roughness;

    vec3 view_normal = normalize(TBN * o.normal);
    vec3 world_normal = transpose(mat3(frame.view)) * view_normal;
    apply_decals(v_world_pos, albedo, world_normal, metallic, roughness);
    view_normal = mat3(frame.view) * world_normal;

    // A rotation keeps a normal's derivatives' lengths, so filtering the
    // view-space normal widens the roughness exactly as the forward pass's
    // world-space one does. Ahead of the cut below, while every invocation in
    // the quad is still running.
    float specular_roughness = filter_roughness(roughness * roughness, view_normal);

    // The second direction, read from the lobe's map as `read_surface` reads
    // it, since a direction is per pixel in a way the table's constants are
    // not. Ahead of the cut for the same reason as the filter.
    uint model = shading_model(m.tex_flags.y);
    vec3 second = vec3(0.0);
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
    }

#ifdef ORRIN_MASKED
    // The prepass's cut, on the same line: see `prepass.frag`.
    if (o.alpha < m.alpha.x) {
        discard;
    }
#endif

    f_normal = gbuffer_encode_normal(view_normal, v_channels);
    f_albedo = vec4(albedo, roughness);
    f_dual_normal = gbuffer_encode_dual_normal(second, model == SHADING_MODEL_SUBSURFACE);

    GbufferSurface packed;
    packed.brdf = v_material;
    packed.depth_bias = 0u;
    packed.shading_model = model;
    packed.metallic = metallic;
    packed.reflectance = m.params.z;
    packed.specular_roughness = specular_roughness;
    f_surface = gbuffer_encode_surface(packed);

    // The widest channel, as `shading.glsl` hands the diffusion its radius.
    float scatter = 0.0;
    if ((m.tex_flags.y & MATERIAL_SUBSURFACE) != 0u) {
        vec3 radius = max(m.subsurface_radius.rgb, vec3(1e-6));
        scatter = max(max(radius.r, radius.g), radius.b);
    }
    f_emissive = vec4(o.emissive, scatter);

    // The prepass's motion, written the prepass's way.
    if (v_previous_clip.w <= 0.0) {
        f_velocity = vec4(1e3, 1e3, 0.0, 0.0);
        return;
    }
    vec2 now = (v_clip.xy / v_clip.w) * 0.5 + 0.5;
    vec2 before = (v_previous_clip.xy / v_previous_clip.w) * 0.5 + 0.5;
    f_velocity = vec4(now - before, 0.0, 0.0);
}
