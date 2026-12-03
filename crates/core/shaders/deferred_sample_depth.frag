#version 460
#extension GL_EXT_samplerless_texture_functions : require

// The two-sample basepass's depth copied, a sample at a time, into the
// two-sample depth-stencil target the stencil-tested passes attach, to the
// bit (`gfx/vulkan/deferred.rs`). Reading at `gl_SampleID` is what runs this
// once a sample, so each sample's depth lands in its own sample.

layout(set = 0, binding = 0) uniform texture2DMS u_depth;

void main() {
    gl_FragDepth = texelFetch(u_depth, ivec2(gl_FragCoord.xy), gl_SampleID).r;
}
