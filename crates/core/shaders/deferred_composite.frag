#version 460
#extension GL_EXT_samplerless_texture_functions : require

// The deferred frame's diffuse and specular light, summed into the lit frame.
// The diffuse target already holds the emissive it was added onto; the
// stencil keeps this off the pixels nothing was rasterised into.

layout(set = 0, binding = 0) uniform texture2D u_diffuse;
layout(set = 0, binding = 1) uniform texture2D u_specular;

layout(location = 0) out vec4 f_color;

void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    vec3 diffuse = texelFetch(u_diffuse, pixel, 0).rgb;
    vec3 specular = texelFetch(u_specular, pixel, 0).rgb;
    f_color = vec4(diffuse + specular, 1.0);
}
