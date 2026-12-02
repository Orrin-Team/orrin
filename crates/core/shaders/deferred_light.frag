#version 460
#extension GL_EXT_samplerless_texture_functions : require

// Deferred lighting: a full-screen triangle over the pixels of one shading
// model, which the stencil test picks out before this runs, lit by the lights
// that reach each pixel's cluster. `gfx/vulkan/deferred.rs` is the design.
//
// The lighting is the forward pass's for an opaque surface, read from the
// G-buffer instead of the varyings: the same headers at the same bindings,
// since this pipeline lifts the forward layout's first five sets and draws
// with the descriptor sets the frame built for it. Set 5 is the G-buffer.
// What `shading.glsl` computes inline rather than in a header — the ambient
// term's irradiance and the gather's read — is mirrored below line for line,
// so a change there is a change here.
//
// Diffuse and specular radiance leave apart: the first is added onto the
// emissive the basepass wrote, the second into a target of its own, and the
// composite sums the two and fogs the sum.
//
// A model's lighting differs from another's only in `surface_at`, which says
// which of the material's lobes its `Surface` carries, read from the material
// table by the BRDF id. The standard model carries none, and every model's
// pixels are lit by it here.

const float PI = 3.14159265359;

#define ORRIN_LIGHTS_SET 0
#define ORRIN_LIGHTING_BINDING 0
#define ORRIN_POINT_LIGHTS_BINDING 2
#define ORRIN_SPOT_LIGHTS_BINDING 3
#include "lights.glsl"
#define ORRIN_CLUSTERS_SET 0
#define ORRIN_CLUSTERS_BINDING 4
#include "clusters.glsl"

#include "material.glsl"

layout(set = 3, binding = 0) uniform sampler2D u_ao;

// Keep in sync with SPECULAR_MIPS in gfx/vulkan/environment.rs.
const float SPECULAR_MIPS = 6.0;
layout(set = 3, binding = 3) uniform textureCube u_environment;
layout(set = 3, binding = 4) uniform sampler u_environment_sampler;
layout(set = 3, binding = 5) uniform sampler2D u_contact_shadow;

#include "lobes.glsl"
#include "brdf.glsl"
#include "ambient.glsl"

#define ORRIN_GI_SET 3
#define ORRIN_GI_BLOCK_BINDING 9
#define ORRIN_GI_PROBES_BINDING 10
#define ORRIN_GI_IRRADIANCE_BINDING 11
#define ORRIN_GI_DISTANCE_BINDING 12
#define ORRIN_GI_SAMPLER_BINDING 13
#include "gi.glsl"

layout(set = 3, binding = 14) uniform texture2DArray u_gathered;

// `shading.glsl`'s, by pixel.
vec3 gathered_irradiance(vec3 n) {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    vec4 r = texelFetch(u_gathered, ivec3(pixel, 0), 0);
    vec4 g = texelFetch(u_gathered, ivec3(pixel, 1), 0);
    vec4 b = texelFetch(u_gathered, ivec3(pixel, 2), 0);
    return max(vec3(r.x + dot(r.yzw, n), g.x + dot(g.yzw, n), b.x + dot(b.yzw, n)), vec3(0.0));
}

#define ORRIN_CASCADES lighting.cascades
#define ORRIN_CONTACT_HARDENING
#include "cascade_lookup.glsl"

#define ORRIN_SHADOWS_SET 3
#define ORRIN_SHADOW_ATLAS_BINDING 1
#define ORRIN_SHADOW_SAMPLER_BINDING 2
#define ORRIN_SHADOW_FACES_BINDING 6
#include "shadow_lookup.glsl"

// The prepass's camera block, for where a pixel's depth puts it; the depth is
// the resolve's copy, since the G-buffer's own is attached for the stencil.
layout(set = 5, binding = 0) uniform Frame {
    mat4 view;
    mat4 proj;
    mat4 inv_proj;
    mat4 prev_view_proj;
    vec4 jitter;
} frame;
layout(set = 5, binding = 1) uniform texture2D u_depth;
layout(set = 5, binding = 2) uniform texture2D u_normal;
layout(set = 5, binding = 3) uniform texture2D u_albedo;
layout(set = 5, binding = 4) uniform utexture2D u_surface;

#define ORRIN_GBUFFER_CAMERA
#include "gbuffer.glsl"

layout(location = 0) out vec4 f_diffuse;
layout(location = 1) out vec4 f_specular;

vec3 position_at(ivec2 pixel) {
    vec2 uv = (vec2(pixel) + 0.5) * lighting.viewport.zw;
    return gbuffer_world_position(uv, texelFetch(u_depth, pixel, 0).r);
}

// The surface's own plane, which the sun's caster search measures from and
// the forward pass takes from the interpolated vertex normal: here from the
// depth, across to whichever neighbour on each axis is nearer, so an edge
// takes the plane of the surface it is on rather than of the one behind it.
// The shading normal where both neighbours are off the surface, as at a pixel
// of sky either side.
vec3 geometric_normal(ivec2 pixel, vec3 P, vec3 N) {
    ivec2 last = ivec2(lighting.viewport.xy) - 1;
    vec3 right = position_at(min(pixel + ivec2(1, 0), last)) - P;
    vec3 left = P - position_at(max(pixel - ivec2(1, 0), ivec2(0)));
    vec3 below = position_at(min(pixel + ivec2(0, 1), last)) - P;
    vec3 above = P - position_at(max(pixel - ivec2(0, 1), ivec2(0)));
    vec3 dx = dot(right, right) < dot(left, left) ? right : left;
    vec3 dy = dot(below, below) < dot(above, above) ? below : above;
    vec3 n = cross(dx, dy);
    float length2 = dot(n, n);
    if (!(length2 > 1e-24 && length2 < 1e30)) {
        return N;
    }
    n *= inversesqrt(length2);
    return dot(n, N) < 0.0 ? -n : n;
}

// What `read_surface` resolves, from the G-buffer: everything no light
// direction changes.
Surface surface_at(vec3 P, vec3 N, vec4 albedo, GbufferSurface packed) {
    Surface s;
    s.N = N;
    s.V = normalize(lighting.camera_pos.xyz - P);
    s.uv = vec2(0.0);
    s.albedo = albedo.rgb;
    s.metallic = packed.metallic;
    s.perceptual_roughness = albedo.a;
    s.f0 = mix(vec3(0.16 * packed.reflectance * packed.reflectance), s.albedo, s.metallic);
    s.n_dot_v = max(dot(s.N, s.V), 1e-4);
    s.a = packed.specular_roughness;
    s.energy = energy_compensation(s.f0, s.perceptual_roughness, s.n_dot_v);
    s.flags = 0u;

    s.T = vec3(0.0);
    s.B = vec3(0.0);
    s.at = s.a;
    s.ab = s.a;
    s.anisotropy = 0.0;
    s.coat_N = s.N;
    s.coat = 0.0;
    s.coat_a = 0.0;
    s.coat_roughness = 0.0;
    s.sheen_color = vec3(0.0);
    s.sheen_a = 1.0;
    s.scatter_color = vec3(0.0);
    s.scatter_radius = vec3(1.0);
    s.thickness = 0.0;
    s.forward_scatter = 1.0;
    s.wrap = vec3(0.0);
    return s;
}

void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    vec2 uv = gl_FragCoord.xy * lighting.viewport.zw;

    vec3 P = gbuffer_world_position(uv, texelFetch(u_depth, pixel, 0).r);
    vec4 normal = texelFetch(u_normal, pixel, 0);
    vec3 N = transpose(mat3(frame.view)) * gbuffer_decode_normal(normal);
    // Two of the object's light channels: a light in none but the higher
    // ones misses a surface here that the forward pass would light.
    uint channels = gbuffer_channels(normal);
    Surface s = surface_at(
        P, N, texelFetch(u_albedo, pixel, 0), gbuffer_decode_surface(texelFetch(u_surface, pixel, 0))
    );

    float ao = texture(u_ao, uv).r;
    float contact = texture(u_contact_shadow, uv).r;

    // The ambient term as `shade_surface` takes it for an opaque surface.
    vec3 irradiance = sh_irradiance(s.N);
    float reflection = 1.0;
    float shown_ao = 1.0;
    if (gi_live()) {
        vec3 sky = irradiance;
        bool gathered = gi_gathered();
        vec4 local = gathered
            ? vec4(gathered_irradiance(s.N), 1.0)
            : gi_irradiance(P, s.N, s.V);
        irradiance = local.rgb + sky * (1.0 - local.a);
        if (gi.camera.w > 0.5) {
            reflection = gi_reflection_scale(irradiance, sky);
        }
        if (gathered) {
            shown_ao = max(ao, 1e-3);
            irradiance /= shown_ao;
        }
    }
    // The debug view of the light that bounced, into the specular target: the
    // diffuse one already holds the emissive, which the view leaves out.
    if (gi.frame.z == 1u) {
        f_diffuse = vec4(0.0);
        f_specular = vec4(irradiance * shown_ao, 0.0);
        return;
    }
    vec3 diffuse = irradiance * s.albedo * (1.0 - s.metallic) * ao;
    vec3 specular = specular_ibl_along(
        reflect(-s.V, s.N), s.n_dot_v, s.f0, s.perceptual_roughness, s.energy * reflection
    ) * ao;

    float view_dist = length(P - lighting.camera_pos.xyz);
    if ((floatBitsToUint(lighting.sun_direction.w) & channels) != 0u) {
        vec3 L = normalize(lighting.sun_direction.xyz);
        vec3 radiance = lighting.sun_color.rgb * lighting.sun_color.w;
        float shadow = 1.0;
        if (dot(s.N, L) > 0.0) {
            shadow = sun_shadow(P, s.N, geometric_normal(pixel, P, s.N), L, view_dist) * contact;
        }
        SplitLobes lobes = brdf_split(s, L, radiance, shadow);
        diffuse += lobes.diffuse;
        specular += lobes.specular;
    }

    // Where the draft's per-light stencil volumes go: this loop takes every
    // light the pixel's cluster lists, as the forward pass does.
    float view_depth = dot(P - lighting.camera_pos.xyz, lighting.view_forward.xyz);
    uvec4 cluster = cluster_ranges[light_cluster(gl_FragCoord.xy, view_depth)];

    for (uint k = 0u; k < cluster.y; ++k) {
        PointLight light = point_lights[cluster_lights[cluster.x + k]];
        if ((floatBitsToUint(light.shadow.z) & channels) == 0u) continue;
        vec3 to_light = light.position.xyz - P;
        float dist = length(to_light);
        float atten = attenuate(dist, light.position.w);
        if (atten <= 0.0) continue;
        vec3 L = to_light / max(dist, 1e-4);
        if (dot(s.N, L) <= 0.0) continue;
        vec3 radiance = light.color.rgb * light.color.w * atten;
        SplitLobes lobes = brdf_split(s, L, radiance, point_shadow(light, P, s.N, L));
        diffuse += lobes.diffuse;
        specular += lobes.specular;
    }

    for (uint k = 0u; k < cluster.w; ++k) {
        SpotLight light = spot_lights[cluster_lights[cluster.z + k]];
        if ((floatBitsToUint(light.params.w) & channels) == 0u) continue;
        vec3 to_light = light.position.xyz - P;
        float dist = length(to_light);
        float atten = attenuate(dist, light.position.w);
        if (atten <= 0.0) continue;
        vec3 L = to_light / max(dist, 1e-4);
        if (dot(s.N, L) <= 0.0) continue;
        atten *= cone_falloff(light, L);
        if (atten <= 0.0) continue;
        vec3 radiance = light.color.rgb * light.color.w * atten;
        int face = int(light.params.y);
        float shadow = face < 0 ? 1.0 : atlas_shadow(face, P, s.N, L);
        SplitLobes lobes = brdf_split(s, L, radiance, shadow);
        diffuse += lobes.diffuse;
        specular += lobes.specular;
    }

    // Zero alpha, so the additive blend leaves the subsurface radius the
    // basepass wrote beside the emissive as it was.
    f_diffuse = vec4(diffuse, 0.0);
    f_specular = vec4(specular, 0.0);
}
