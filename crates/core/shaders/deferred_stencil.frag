#version 460
#extension GL_EXT_samplerless_texture_functions : require

// The pre-lighting resolve: one full-screen triangle per shading model, each
// keeping only its model's pixels, so the pipeline's `REPLACE` writes the
// model's reference into the high nibble of the stencil there and the lighting
// after it can test early rather than branch (`gfx/vulkan/deferred.rs`).
//
// The `ORRIN_MSAA` variant reads the two-sample G-buffer at `gl_SampleID`,
// which runs it once a sample, so each sample keeps or discards itself and
// its stencil takes its own model.

#ifdef ORRIN_MSAA
#define ORRIN_SURFACE_UNORM
layout(set = 0, binding = 0) uniform texture2DMS u_surface;
#else
layout(set = 0, binding = 0) uniform utexture2D u_surface;
#endif

layout(push_constant) uniform Push {
    uint model;
} push;

#include "gbuffer.glsl"

void main() {
#ifdef ORRIN_MSAA
    GbufferSurface s = gbuffer_decode_surface(
        texelFetch(u_surface, ivec2(gl_FragCoord.xy), gl_SampleID)
    );
#else
    GbufferSurface s = gbuffer_decode_surface(texelFetch(u_surface, ivec2(gl_FragCoord.xy), 0));
#endif
    if (s.shading_model != push.model) {
        discard;
    }
}
