#version 460
#extension GL_EXT_samplerless_texture_functions : require

// The pre-lighting resolve: one full-screen triangle per shading model, each
// keeping only its model's pixels, so the pipeline's `REPLACE` writes the
// model's reference into the high nibble of the stencil there and the lighting
// after it can test early rather than branch (`gfx/vulkan/deferred.rs`).

layout(set = 0, binding = 0) uniform utexture2D u_surface;

layout(push_constant) uniform Push {
    uint model;
} push;

#include "gbuffer.glsl"

void main() {
    GbufferSurface s = gbuffer_decode_surface(texelFetch(u_surface, ivec2(gl_FragCoord.xy), 0));
    if (s.shading_model != push.model) {
        discard;
    }
}
