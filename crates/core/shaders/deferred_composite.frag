#version 460
#extension GL_EXT_samplerless_texture_functions : require

// The deferred frame's diffuse and specular light, summed into the lit frame
// and fogged there. The diffuse target already holds the emissive it was added
// onto; the stencil keeps this off the pixels nothing was rasterised into,
// which the sky draws over after it (`gfx/vulkan/deferred.rs`).
//
// What `shade_surface` does to an opaque surface after its light is summed,
// at the position the depth gives back in place of the varying: the fog, then
// the shadow debug views over it. The same headers at the same bindings, since
// this pipeline lifts the forward layout's first five sets as the lighting
// does; set 5 is the composite's own.
//
// An `ORRIN_MSAA` variant composites a two-sample frame's light into its
// two-sample lit frame, a sample at a time: it reads its inputs at
// `gl_SampleID`, which is what runs it once a sample, at the sample's own
// position. The `ORRIN_EDGES` variant of it is a debug view: it paints the
// pixels the multisampled resolve marked as edges a flat magenta at the
// ambient's luminance, as the shadow atlas's picture is scaled.

#define ORRIN_LIGHTS_SET 0
#define ORRIN_LIGHTING_BINDING 0
#define ORRIN_POINT_LIGHTS_BINDING 2
#define ORRIN_SPOT_LIGHTS_BINDING 3
#include "lights.glsl"

#define ORRIN_CASCADES lighting.cascades
#define ORRIN_CONTACT_HARDENING
#include "cascade_lookup.glsl"

#define ORRIN_SHADOWS_SET 3
#define ORRIN_SHADOW_ATLAS_BINDING 1
#define ORRIN_SHADOW_SAMPLER_BINDING 2
#define ORRIN_SHADOW_FACES_BINDING 6
#include "shadow_lookup.glsl"

#include "fog.glsl"
layout(set = 3, binding = 7) uniform sampler3D u_fog_volume;
layout(set = 3, binding = 8) uniform Fog {
    GpuFog f;
} u_fog;

// For the debug view alone: no atlas of the volumes is declared or read.
#define ORRIN_GI_SET 3
#define ORRIN_GI_BLOCK_BINDING 9
#define ORRIN_GI_PROBES_BINDING 10
#include "gi.glsl"

layout(set = 5, binding = 0) uniform Frame {
    mat4 view;
    mat4 proj;
    mat4 inv_proj;
    mat4 prev_view_proj;
    vec4 jitter;
} frame;
#ifdef ORRIN_MSAA
layout(set = 5, binding = 1) uniform texture2DMS u_depth;
layout(set = 5, binding = 2) uniform texture2DMS u_diffuse;
layout(set = 5, binding = 3) uniform texture2DMS u_specular;
#define LIGHT_FETCH(image, pixel) texelFetch(image, pixel, gl_SampleID)
#else
layout(set = 5, binding = 1) uniform texture2D u_depth;
layout(set = 5, binding = 2) uniform texture2D u_diffuse;
layout(set = 5, binding = 3) uniform texture2D u_specular;
#define LIGHT_FETCH(image, pixel) texelFetch(image, pixel, 0)
#endif
#ifdef ORRIN_EDGES
layout(set = 5, binding = 4) uniform texture2D u_edges;
#endif

#define ORRIN_GBUFFER_CAMERA
#include "gbuffer.glsl"

layout(location = 0) out vec4 f_color;

void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    vec3 specular = LIGHT_FETCH(u_specular, pixel).rgb;
    // The irradiance alone, which the lighting writes to the specular target
    // so the emissive under the diffuse stays out of it; unfogged, as the
    // forward pass shows it.
    if (gi.frame.z == 1u) {
        f_color = vec4(specular, 1.0);
        return;
    }
    vec3 color = LIGHT_FETCH(u_diffuse, pixel).rgb + specular;

    vec2 uv = gl_FragCoord.xy * lighting.viewport.zw;
    vec3 P = gbuffer_world_position(uv, LIGHT_FETCH(u_depth, pixel).r);
    FogTerm fog = fog_term(u_fog.f.fog, u_fog_volume, P, uv);
    color = color * fog.transmittance + fog.inscatter;

    // `shading.glsl`'s views, over the fogged colour as there.
    float debug_view = lighting.cascades.params.w;
    if (debug_view > 0.5) {
        int cascade = select_cascade(length(P - lighting.camera_pos.xyz));
        vec3 tint = cascade_debug_tint(cascade);
        if (debug_view > 3.5) {
            tint = shadow_state_tint(lighting.cascades.states[cascade]);
        } else if (debug_view > 2.5) {
            // Across the pixel's quad of the depth rather than across its
            // triangle, so a silhouette reads coarser than forward shows it.
            float footprint = length(fwidth(P)) * 0.70710678;
            tint = shadow_density_tint(lighting.cascades.texel_sizes[cascade] / max(footprint, 1e-6));
        } else if (debug_view > 1.5) {
            tint = vec3(1.0);
        }
        color *= tint;

        vec2 atlas = vec2(textureSize(sampler2DShadow(u_shadow_atlas, u_shadow_cmp), 0));
        float side = lighting.viewport.y * 0.4;
        vec2 corner = vec2(gl_FragCoord.x * atlas.y / atlas.x, lighting.viewport.y - gl_FragCoord.y)
            / side;
        if (debug_view > 1.5 && debug_view < 2.5 && all(lessThan(corner, vec2(1.0)))) {
            color = shadow_atlas_picture(vec2(corner.x, 1.0 - corner.y))
                * lighting.ambient.w * 0.12;
        }
    }

#ifdef ORRIN_EDGES
    if (texelFetch(u_edges, pixel, 0).r > 0.5) {
        color = vec3(1.0, 0.0, 1.0) * lighting.ambient.w;
    }
#endif

    f_color = vec4(color, 1.0);
}
