#version 460
#extension GL_EXT_samplerless_texture_functions : require

// The two-sample lit frame into the frame's colour, which every pass after it
// reads at one sample (`gfx/vulkan/deferred.rs`): the mean of the two samples
// where the edges mark the pixel, and the first alone elsewhere, whose second
// repeated it and was never lit. Every pixel is written.

layout(set = 0, binding = 0) uniform texture2DMS u_lit;
layout(set = 0, binding = 1) uniform texture2D u_edges;

layout(location = 0) out vec4 f_color;

void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    vec3 color = texelFetch(u_lit, pixel, 0).rgb;
    if (texelFetch(u_edges, pixel, 0).r > 0.5) {
        color = 0.5 * (color + texelFetch(u_lit, pixel, 1).rgb);
    }
    f_color = vec4(color, 1.0);
}
