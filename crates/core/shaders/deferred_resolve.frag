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
//
// An `ORRIN_DETAIL_DEPTH` variant also writes the detail depth: the same
// depth moved back along each pixel's ray by the depth bias the basepass
// stored, and to the bit the basepass's own wherever that bias is zero.

layout(set = 0, binding = 0) uniform texture2D u_depth;
layout(set = 0, binding = 1) uniform texture2D u_albedo;
layout(set = 0, binding = 2) uniform utexture2D u_surface;

layout(location = 0) out vec4 f_material;

#ifdef ORRIN_DETAIL_DEPTH
// The prepass's camera block, whose jittered projection the depth was
// rasterised with.
layout(set = 1, binding = 0) uniform Frame {
    mat4 view;
    mat4 proj;
    mat4 inv_proj;
} frame;

layout(location = 1) out float f_detail_depth;
#endif

#include "gbuffer.glsl"

void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    // A fetch, so no filter touches it, into the depth aspect of a D32 float
    // target from a D32 float one: the stencil's users test against this as
    // the transparency tests against the basepass's own.
    float depth = texelFetch(u_depth, pixel, 0).r;
    gl_FragDepth = depth;

    vec4 albedo = texelFetch(u_albedo, pixel, 0);
    GbufferSurface s = gbuffer_decode_surface(texelFetch(u_surface, pixel, 0));
    vec3 f0 = mix(vec3(0.16 * s.reflectance * s.reflectance), albedo.rgb, s.metallic);
    f_material = vec4(f0, albedo.a);

#ifdef ORRIN_DETAIL_DEPTH
    f_detail_depth = gbuffer_detail_depth(
        depth,
        s.depth_bias,
        gl_FragCoord.xy / vec2(textureSize(u_depth, 0)),
        frame.proj,
        frame.inv_proj
    );
#endif
}
