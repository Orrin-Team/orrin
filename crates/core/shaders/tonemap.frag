#version 460

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 f_color;

#include "tonemap.glsl"

#ifdef ORRIN_ENCODED

// A two-sample deferred frame resolved by SMAA S2x (`gfx/vulkan/smaa.rs`):
// exposure, bloom and the curve are already applied, so this only decodes.
layout(set = 0, binding = 0) uniform sampler2D u_encoded;

void main() {
    f_color = vec4(display_decode(texelFetch(u_encoded, ivec2(gl_FragCoord.xy), 0).rgb), 1.0);
}

#else

layout(set = 0, binding = 0) uniform sampler2D u_hdr;

// Written by the luminance_average compute pass earlier in the frame. Read
// rather than pushed so the metered value never leaves the GPU: a readback would
// put the CPU a frame or two behind the pixels it is exposing.
layout(set = 0, binding = 1) readonly buffer Exposure {
    float exposure;
    float average_luminance;
    float ev100;
} auto_exposure;

// Already in exposure-scaled units: the bloom chain applies exposure at its
// prefilter, so this composites against the exposed scene without rescaling.
// A 1x1 black texture when bloom is off, alongside a zero strength.
layout(set = 0, binding = 2) uniform sampler2D u_bloom;

layout(push_constant) uniform Push {
    // Already includes the compensation dial; used only when metering is off, in
    // which case nothing wrote the buffer above this frame.
    float manual_exposure;
    uint use_auto;
    float bloom_strength;
} push;

void main() {
    float exposure = push.use_auto != 0 ? auto_exposure.exposure : push.manual_exposure;
    vec3 mapped = display(texture(u_hdr, v_uv).rgb, exposure, texture(u_bloom, v_uv).rgb,
                          push.bloom_strength);
    // Swapchain is an sRGB format, so the hardware applies the sRGB
    // transfer function on store -- output linear here.
    f_color = vec4(mapped, 1.0);
}

#endif
