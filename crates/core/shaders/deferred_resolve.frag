#version 460
#extension GL_EXT_samplerless_texture_functions : require

// The prepass the rest of the frame expects, from the G-buffer: its material
// target, derived as `prepass.frag` derives it, and the basepass's depth
// copied to the bit into the G-buffer's depth-stencil target, for the passes
// that test the stencil. The normal and the motion are not here, because the
// frame reads the G-buffer's own targets for those (`gfx/vulkan/gbuffer.rs`).
//
// Every pixel is written on every path, sky included: a cleared G-buffer
// decodes to a black `f0` at zero roughness, which is what the prepass clears
// its own target to.

layout(set = 0, binding = 0) uniform texture2D u_depth;
layout(set = 0, binding = 1) uniform texture2D u_albedo;
layout(set = 0, binding = 2) uniform utexture2D u_surface;

layout(location = 0) out vec4 f_material;

#include "gbuffer.glsl"

void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    // A fetch, so no filter touches it, into the depth aspect of a D32 float
    // target from a D32 float one: the stencil's users test against this as
    // the transparency tests against the basepass's own.
    gl_FragDepth = texelFetch(u_depth, pixel, 0).r;

    vec4 albedo = texelFetch(u_albedo, pixel, 0);
    GbufferSurface s = gbuffer_decode_surface(texelFetch(u_surface, pixel, 0));
    vec3 f0 = mix(vec3(0.16 * s.reflectance * s.reflectance), albedo.rgb, s.metallic);
    f_material = vec4(f0, albedo.a);
}
