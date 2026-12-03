#version 460

// The light volume writes no colour, only the stencil its pipeline counts
// into; the pipeline masks every colour attachment, so nothing is undefined.
//
// An `ORRIN_LIGHT_CHANNELS` variant is the volume of a light in only one of
// the two channels the G-buffer keeps, and discards the pixels of an object
// it does not light, which the stencil then never counts: so no lighting draw
// touches them. A discard keeps the stencil unwritten only because the tests
// run after this shader, so nothing here may ask for early fragment tests.
// At two samples (`ORRIN_MSAA`) it reads the channels at `gl_SampleID`,
// which runs it once a sample, so each sample is kept or discarded by its own
// object's.

#ifdef ORRIN_LIGHT_CHANNELS
#extension GL_EXT_samplerless_texture_functions : require
#include "gbuffer.glsl"

// After the vertex stage's matrix.
layout(push_constant) uniform Push {
    layout(offset = 64) uint channels;
} push;

#ifdef ORRIN_MSAA
layout(set = 0, binding = 0) uniform texture2DMS u_normal;
#else
layout(set = 0, binding = 0) uniform texture2D u_normal;
#endif
#endif

void main() {
#ifdef ORRIN_LIGHT_CHANNELS
#ifdef ORRIN_MSAA
    vec4 normal = texelFetch(u_normal, ivec2(gl_FragCoord.xy), gl_SampleID);
#else
    vec4 normal = texelFetch(u_normal, ivec2(gl_FragCoord.xy), 0);
#endif
    if ((gbuffer_channels(normal) & push.channels) == 0u) {
        discard;
    }
#endif
}
