#version 460
#extension GL_EXT_samplerless_texture_functions : require

// Deferred lighting: a full-screen triangle over the pixels of one shading
// model, which the stencil test picks out before this runs, lit by the ambient
// light; in an `ORRIN_SUN` variant by the sun, through the shadow mask; or in
// an `ORRIN_LOCAL_LIGHT` variant by the one point or spot light whose volume
// the stencil also says the pixel is inside. That light's channels were tested
// by its volume, and the sun's by the mask, so none are tested here; and an
// `ORRIN_UNSHADOWED` variant is for a light with no shadow this frame, with
// its lookups compiled out. An `ORRIN_SHADOW_MASK` variant writes the sun's
// mask instead, and `ORRIN_SUN_MARK` marks what it lights in the stencil.
// `gfx/vulkan/deferred.rs` is the design.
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
// A model's lighting differs from another's in `surface_at`, which says which
// of the material's lobes its `Surface` carries, read from the material table
// by the BRDF id, and in which lobe function a light is summed through.
// `ORRIN_SHADING_MODEL` is the model a variant lights, numbered as
// `gbuffer.glsl` numbers them, and `ORRIN_SUBSURFACE_DIFFUSION` says the frame
// diffuses the subsurface model's diffuse light after this, as `shading.glsl`'s
// `ORRIN_SUBSURFACE` says it of the forward pass.
//
// An `ORRIN_MSAA` variant reads the two-sample G-buffer. One that lights reads
// it at `gl_SampleID`, which is what runs it once a sample, and positions
// each sample where it lies in its pixel; its sun mask is still one texel a
// pixel. The mask variant runs once a pixel, with no stencil to say what is
// there: it reads the first sample's surface, or the second's where the first
// is sky, and both of the pixel's samples take what it writes.

#ifndef ORRIN_SHADING_MODEL
#define ORRIN_SHADING_MODEL 1
#endif

const float PI = 3.14159265359;

#define ORRIN_LIGHTS_SET 0
#define ORRIN_LIGHTING_BINDING 0
#define ORRIN_POINT_LIGHTS_BINDING 2
#define ORRIN_SPOT_LIGHTS_BINDING 3
#include "lights.glsl"

#ifdef ORRIN_LOCAL_LIGHT
// The light this draw adds: its row in the point or the spot lights.
layout(push_constant) uniform Push {
    uint light;
    uint spot;
} push;
#endif

#include "material.glsl"
layout(set = 1, binding = 0, std430) readonly buffer Materials {
    GpuMaterial materials[];
};

// The model's one lobe, as the feature bit `read_surface` tests, so every
// test of `Surface::flags` below folds to a constant in each variant.
#if ORRIN_SHADING_MODEL == 2
const uint MODEL_LOBE = MATERIAL_CLEARCOAT;
#elif ORRIN_SHADING_MODEL == 3
const uint MODEL_LOBE = MATERIAL_SHEEN;
#elif ORRIN_SHADING_MODEL == 4
const uint MODEL_LOBE = MATERIAL_ANISOTROPY;
#elif ORRIN_SHADING_MODEL == 5
const uint MODEL_LOBE = MATERIAL_SUBSURFACE;
#else
const uint MODEL_LOBE = 0u;
#endif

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
// the basepass's own, since the G-buffer's copy is attached for the stencil.
layout(set = 5, binding = 0) uniform Frame {
    mat4 view;
    mat4 proj;
    mat4 inv_proj;
    mat4 prev_view_proj;
    vec4 jitter;
} frame;
#ifdef ORRIN_MSAA
#define ORRIN_SURFACE_UNORM
layout(set = 5, binding = 1) uniform texture2DMS u_depth;
layout(set = 5, binding = 2) uniform texture2DMS u_normal;
layout(set = 5, binding = 3) uniform texture2DMS u_albedo;
layout(set = 5, binding = 4) uniform texture2DMS u_surface;
layout(set = 5, binding = 5) uniform texture2DMS u_dual_normal;
// The sample every G-buffer read below is of.
int gbuffer_sample = 0;
#define GBUFFER_FETCH(image, pixel) texelFetch(image, pixel, gbuffer_sample)
#define GBUFFER_SAMPLE_LOCATION gbuffer_sample_location(gbuffer_sample)
#else
layout(set = 5, binding = 1) uniform texture2D u_depth;
layout(set = 5, binding = 2) uniform texture2D u_normal;
layout(set = 5, binding = 3) uniform texture2D u_albedo;
layout(set = 5, binding = 4) uniform utexture2D u_surface;
layout(set = 5, binding = 5) uniform texture2D u_dual_normal;
#define GBUFFER_FETCH(image, pixel) texelFetch(image, pixel, 0)
#define GBUFFER_SAMPLE_LOCATION 0.5
#endif
// The sun's shadow mask: `r` its shadow on the surface, `g` behind it.
layout(set = 5, binding = 6) uniform texture2D u_sun_mask;

#define ORRIN_GBUFFER_CAMERA
#include "gbuffer.glsl"

#ifdef ORRIN_SHADOW_MASK
layout(location = 0) out vec4 f_mask;
#else
layout(location = 0) out vec4 f_diffuse;
layout(location = 1) out vec4 f_specular;
#endif

// The same sample of `pixel` as this invocation reads, where it lies.
vec3 position_at(ivec2 pixel) {
    vec2 uv = (vec2(pixel) + GBUFFER_SAMPLE_LOCATION) * lighting.viewport.zw;
    return gbuffer_world_position(uv, GBUFFER_FETCH(u_depth, pixel).r);
}

// The world step to the nearer neighbour on each axis, so a step at an edge
// stays on the surface the pixel is on.
void surface_steps(ivec2 pixel, vec3 P, out vec3 dx, out vec3 dy) {
    ivec2 last = ivec2(lighting.viewport.xy) - 1;
    vec3 right = position_at(min(pixel + ivec2(1, 0), last)) - P;
    vec3 left = P - position_at(max(pixel - ivec2(1, 0), ivec2(0)));
    vec3 below = position_at(min(pixel + ivec2(0, 1), last)) - P;
    vec3 above = P - position_at(max(pixel - ivec2(0, 1), ivec2(0)));
    dx = dot(right, right) < dot(left, left) ? right : left;
    dy = dot(below, below) < dot(above, above) ? below : above;
}

// The surface's own plane, which the sun's caster search measures from and
// the forward pass takes from the interpolated vertex normal: here from the
// depth, across to whichever neighbour on each axis is nearer, so an edge
// takes the plane of the surface it is on rather than of the one behind it.
// The shading normal where both neighbours are off the surface, as at a pixel
// of sky either side.
vec3 geometric_normal(ivec2 pixel, vec3 P, vec3 N) {
    vec3 dx;
    vec3 dy;
    surface_steps(pixel, P, dx, dy);
    vec3 n = cross(dx, dy);
    float length2 = dot(n, n);
    if (!(length2 > 1e-24 && length2 < 1e30)) {
        return N;
    }
    n *= inversesqrt(length2);
    return dot(n, N) < 0.0 ? -n : n;
}

#if ORRIN_SHADING_MODEL == 5
// `shading.glsl`'s `subsurface_wrap`, with the world size of a pixel taken
// across the same neighbours the surface's plane is, in `fwidth`'s place.
vec3 subsurface_wrap(Surface s, ivec2 pixel, vec3 P) {
    vec3 w = clamp(s.scatter_radius / max(vec3(s.thickness), s.scatter_radius), 0.0, 1.0);
#ifdef ORRIN_SUBSURFACE_DIFFUSION
    vec3 dx;
    vec3 dy;
    surface_steps(pixel, P, dx, dy);
    float pixel_world = max(length(abs(dx) + abs(dy)), 1e-9);
    float widest = max(max(s.scatter_radius.r, s.scatter_radius.g), s.scatter_radius.b);
    w *= 1.0 - smoothstep(0.5, 2.0, widest / pixel_world);
#endif
    return w;
}
#endif

// What `read_surface` resolves, from the G-buffer: everything no light
// direction changes. The model's lobe takes its material's constants where
// `read_surface` multiplies them by a map, and its direction from the second
// normal the basepass resolved from the map.
Surface surface_at(ivec2 pixel, vec3 P, vec3 N, vec4 albedo, GbufferSurface packed) {
    Surface s;
    s.N = N;
    s.V = normalize(lighting.camera_pos.xyz - P);
    s.uv = vec2(0.0);
    s.albedo = albedo.rgb;
    s.metallic = packed.metallic;
    s.perceptual_roughness = albedo.a;
    s.f0 = mix(vec3(0.16 * packed.reflectance * packed.reflectance), s.albedo, s.metallic);
    s.n_dot_v = max(dot(s.N, s.V), 1e-4);
    s.a = widen_roughness(s.perceptual_roughness * s.perceptual_roughness, packed.specular_kernel);
    s.energy = energy_compensation(s.f0, s.perceptual_roughness, s.n_dot_v);
    s.flags = MODEL_LOBE;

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

#if ORRIN_SHADING_MODEL != 1
    GpuMaterial m = materials[packed.brdf];
#endif
#if ORRIN_SHADING_MODEL == 2 || ORRIN_SHADING_MODEL == 4
    vec3 second = transpose(mat3(frame.view))
        * gbuffer_decode_normal(GBUFFER_FETCH(u_dual_normal, pixel));
#endif
#if ORRIN_SHADING_MODEL == 2
    s.coat = clamp(m.clearcoat.x, 0.0, 1.0);
    s.coat_roughness = clamp(m.clearcoat.y, 0.04, 1.0);
    s.coat_a = s.coat_roughness * s.coat_roughness;
    s.coat_N = second;
#elif ORRIN_SHADING_MODEL == 3
    s.sheen_color = m.sheen.rgb;
    s.sheen_a = clamp(m.sheen.a, 0.07, 1.0);
    s.albedo *= 1.0 - max(max(s.sheen_color.r, s.sheen_color.g), s.sheen_color.b);
#elif ORRIN_SHADING_MODEL == 4
    // Square to the normal again, which ten bits a component left it only
    // nearly.
    s.T = normalize(second - s.N * dot(s.N, second));
    s.B = normalize(cross(s.N, s.T));
    s.anisotropy = clamp(m.anisotropy.x, -1.0, 1.0);
    s.at = max(s.a * (1.0 + s.anisotropy), MIN_ANISO_ROUGHNESS);
    s.ab = max(s.a * (1.0 - s.anisotropy), MIN_ANISO_ROUGHNESS);
#elif ORRIN_SHADING_MODEL == 5
    s.scatter_color = m.subsurface.rgb;
    s.scatter_radius = max(m.subsurface_radius.rgb, vec3(1e-6));
    s.forward_scatter = max(m.subsurface.a, 1e-3);
    s.thickness = max(m.transmission.y, 0.0);
    s.wrap = subsurface_wrap(s, pixel, P);
#endif
    return s;
}

// One light into the two targets: `brdf_split` for a surface that does not
// scatter, and for one that does, `brdf`, whose diffusible half is all of its
// diffuse light and whose direct half is then only specular.
void add_light(
    Surface s, vec3 L, vec3 radiance, float shadow, float back_shadow,
    inout vec3 diffuse, inout vec3 specular
) {
#if ORRIN_SHADING_MODEL == 5
    Lobes lobes = brdf(s, L, radiance, shadow, back_shadow);
    diffuse += lobes.diffusible;
    specular += lobes.direct;
#else
    SplitLobes lobes = brdf_split(s, L, radiance, shadow);
    diffuse += lobes.diffuse;
    specular += lobes.specular;
#endif
}

#ifdef ORRIN_LOCAL_LIGHT
// The forward pass's cluster loop for one point light, as a function.
void add_point_light(
    PointLight light, Surface s, vec3 P, bool scatters, inout vec3 diffuse, inout vec3 specular
) {
    vec3 to_light = light.position.xyz - P;
    float dist = length(to_light);
    float atten = attenuate(dist, light.position.w);
    if (atten <= 0.0) return;
    vec3 L = to_light / max(dist, 1e-4);
    if (!scatters && dot(s.N, L) <= 0.0) return;
    vec3 radiance = light.color.rgb * light.color.w * atten;
#ifdef ORRIN_UNSHADOWED
    add_light(s, L, radiance, 1.0, 1.0, diffuse, specular);
#else
    float back_shadow = scatters
        ? point_shadow(light, P - s.N * s.thickness, -s.N, L)
        : 1.0;
    add_light(s, L, radiance, point_shadow(light, P, s.N, L), back_shadow, diffuse, specular);
#endif
}

// And for one spot.
void add_spot_light(
    SpotLight light, Surface s, vec3 P, bool scatters, inout vec3 diffuse, inout vec3 specular
) {
    vec3 to_light = light.position.xyz - P;
    float dist = length(to_light);
    float atten = attenuate(dist, light.position.w);
    if (atten <= 0.0) return;
    vec3 L = to_light / max(dist, 1e-4);
    if (!scatters && dot(s.N, L) <= 0.0) return;
    atten *= cone_falloff(light, L);
    if (atten <= 0.0) return;
    vec3 radiance = light.color.rgb * light.color.w * atten;
#ifdef ORRIN_UNSHADOWED
    add_light(s, L, radiance, 1.0, 1.0, diffuse, specular);
#else
    int face = int(light.params.y);
    float shadow = face < 0 ? 1.0 : atlas_shadow(face, P, s.N, L);
    float back_shadow = (face < 0 || !scatters)
        ? 1.0
        : atlas_shadow(face, P - s.N * s.thickness, -s.N, L);
    add_light(s, L, radiance, shadow, back_shadow, diffuse, specular);
#endif
}
#endif

// Whether the sun lights a surface in `channels`, of the two the G-buffer
// keeps: one in both lights every surface, as a local light in both does.
bool sun_lights(uint channels) {
    uint sun = floatBitsToUint(lighting.sun_direction.w) & 3u;
    return sun == 3u || (sun & channels) != 0u;
}

#if defined(ORRIN_SHADOW_MASK) && defined(ORRIN_MSAA)
// The two draws below in one, branching on the model where the stencil picked
// their pixels, and zero on the sky's.
void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    f_mask = vec4(0.0);
    GbufferSurface packed = gbuffer_decode_surface(GBUFFER_FETCH(u_surface, pixel));
    if (packed.shading_model == SHADING_MODEL_SKY) {
        gbuffer_sample = 1;
        packed = gbuffer_decode_surface(GBUFFER_FETCH(u_surface, pixel));
        if (packed.shading_model == SHADING_MODEL_SKY) {
            return;
        }
    }
    vec2 uv = (vec2(pixel) + GBUFFER_SAMPLE_LOCATION) * lighting.viewport.zw;
    vec3 P = gbuffer_world_position(uv, GBUFFER_FETCH(u_depth, pixel).r);
    vec4 normal = GBUFFER_FETCH(u_normal, pixel);
    if (!sun_lights(gbuffer_channels(normal))) {
        return;
    }
    vec3 N = transpose(mat3(frame.view)) * gbuffer_decode_normal(normal);
    vec3 L = normalize(lighting.sun_direction.xyz);
    float view_dist = length(P - lighting.camera_pos.xyz);
    if (dot(N, L) > 0.0) {
        f_mask.r = sun_shadow(P, N, geometric_normal(pixel, P, N), L, view_dist)
            * texture(u_contact_shadow, uv).r;
    }
    if (packed.shading_model == SHADING_MODEL_SUBSURFACE) {
        float thickness = max(materials[packed.brdf].transmission.y, 0.0);
        f_mask.g = back_sun_shadow(P, N, L, view_dist, thickness);
    }
}

#elif defined(ORRIN_SHADOW_MASK)
// The sun's shadow as the forward pass takes it, cascades and contact, and the
// back shadow the subsurface model transmits through; zero where the sun does
// not light the surface, and on a face turned from it, whose lobes the sun
// leaves dark whatever the mask says.
void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    vec2 uv = gl_FragCoord.xy * lighting.viewport.zw;
    vec3 P = gbuffer_world_position(uv, texelFetch(u_depth, pixel, 0).r);
    vec4 normal = texelFetch(u_normal, pixel, 0);
    f_mask = vec4(0.0);
    if (!sun_lights(gbuffer_channels(normal))) {
        return;
    }
    vec3 N = transpose(mat3(frame.view)) * gbuffer_decode_normal(normal);
    vec3 L = normalize(lighting.sun_direction.xyz);
    float view_dist = length(P - lighting.camera_pos.xyz);
#if ORRIN_SHADING_MODEL == 5
    GbufferSurface packed = gbuffer_decode_surface(texelFetch(u_surface, pixel, 0));
    float thickness = max(materials[packed.brdf].transmission.y, 0.0);
    f_mask.g = back_sun_shadow(P, N, L, view_dist, thickness);
#else
    if (dot(N, L) > 0.0) {
        f_mask.r = sun_shadow(P, N, geometric_normal(pixel, P, N), L, view_dist)
            * texture(u_contact_shadow, uv).r;
    }
#endif
}

#elif defined(ORRIN_SUN_MARK)
// Nothing but the stencil: a pixel the mask leaves the sun no light on is not
// marked, so the sun's draws pass it by.
void main() {
    if (texelFetch(u_sun_mask, ivec2(gl_FragCoord.xy), 0).rg == vec2(0.0)) {
        discard;
    }
}

#else
void main() {
#ifdef ORRIN_MSAA
    gbuffer_sample = gl_SampleID;
#endif
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    // A sample's own position, where this runs once a sample.
    vec2 uv = gl_FragCoord.xy * lighting.viewport.zw;

    vec3 P = gbuffer_world_position(uv, GBUFFER_FETCH(u_depth, pixel).r);
    vec4 normal = GBUFFER_FETCH(u_normal, pixel);
    vec3 N = transpose(mat3(frame.view)) * gbuffer_decode_normal(normal);
    Surface s = surface_at(
        pixel,
        P,
        N,
        GBUFFER_FETCH(u_albedo, pixel),
        gbuffer_decode_surface(GBUFFER_FETCH(u_surface, pixel))
    );
    // A scattering surface is lit through from behind, so the facing tests
    // below let its lights by, as `shade_surface`'s do.
    const bool scatters = MODEL_LOBE == MATERIAL_SUBSURFACE;

#if defined(ORRIN_LOCAL_LIGHT)
    vec3 diffuse = vec3(0.0);
    vec3 specular = vec3(0.0);
    // The debug view of the bounced light shows no direct light.
    if (gi.frame.z != 1u) {
        if (push.spot != 0u) {
            add_spot_light(spot_lights[push.light], s, P, scatters, diffuse, specular);
        } else {
            add_point_light(point_lights[push.light], s, P, scatters, diffuse, specular);
        }
    }
#elif defined(ORRIN_SUN)
    vec3 diffuse = vec3(0.0);
    vec3 specular = vec3(0.0);
    if (gi.frame.z != 1u) {
        vec3 L = normalize(lighting.sun_direction.xyz);
        vec3 radiance = lighting.sun_color.rgb * lighting.sun_color.w;
#ifdef ORRIN_UNSHADOWED
        add_light(s, L, radiance, 1.0, 1.0, diffuse, specular);
#else
        vec2 mask = texelFetch(u_sun_mask, pixel, 0).rg;
        add_light(s, L, radiance, mask.r, mask.g, diffuse, specular);
#endif
    }
#else
    float ao = texture(u_ao, uv).r;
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
        ibl_reflection(s), s.n_dot_v, s.f0, s.perceptual_roughness, s.energy * reflection
    ) * ao;
    // `shade_surface`'s environment terms for the sheen and the coat.
    if ((s.flags & MATERIAL_SHEEN) != 0u) {
        specular += specular_ibl_along(
            reflect(-s.V, s.N), s.n_dot_v, s.sheen_color, s.sheen_a, vec3(1.0)
        ) * reflection * ao;
    }
    if ((s.flags & MATERIAL_CLEARCOAT) != 0u) {
        float coat_n_dot_v = max(dot(s.coat_N, s.V), 1e-4);
        float Fc = fresnel_schlick(coat_n_dot_v, 0.04) * s.coat;
        diffuse *= 1.0 - Fc;
        specular *= 1.0 - Fc;
        specular += specular_ibl_along(
            reflect(-s.V, s.coat_N), coat_n_dot_v, vec3(0.04), s.coat_roughness, vec3(1.0)
        ) * s.coat * reflection * ao;
    }
#endif

    // Zero alpha, so the additive blend leaves the subsurface radius the
    // basepass wrote beside the emissive as it was.
    f_diffuse = vec4(diffuse, 0.0);
    f_specular = vec4(specular, 0.0);
}
#endif
