#version 460
#extension GL_EXT_samplerless_texture_functions : require

// The two-sample lit frame averaged into the frame's colour, which every pass
// after it reads at one sample (`gfx/vulkan/deferred.rs`). Every pixel is
// written.

layout(set = 0, binding = 0) uniform texture2DMS u_lit;

layout(location = 0) out vec4 f_color;

void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    f_color = vec4(0.5 * (texelFetch(u_lit, pixel, 0).rgb + texelFetch(u_lit, pixel, 1).rgb), 1.0);
}
