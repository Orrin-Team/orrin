// The display transform: the frame's radiance exposed, blended with the bloom,
// and through the curve, to the linear display colour an sRGB target encodes
// on store. One function for the tonemap and for the deferred path's samples
// tone-mapped apart (`gfx/vulkan/smaa.rs`), so the two cannot disagree.

#include "aces.glsl"

// `bloom` is already in exposure-scaled units: the bloom chain applies exposure
// at its prefilter, so this composites against the exposed scene without
// rescaling.
vec3 display(vec3 radiance, float exposure, vec3 bloom, float bloom_strength) {
    vec3 exposed = radiance * exposure;

    // A blend, not an addition: bloom takes light from the scene rather than
    // adding to it, so energy is conserved and raising the strength cannot blow
    // the image out -- it only moves light around. Tonemapping happens after,
    // on the combined result, so the glow rolls off with everything else.
    vec3 combined = mix(exposed, bloom, bloom_strength);
    return aces(combined);
}

// The separated samples are stored as the square root of the display colour,
// gamma 2, so ten bits are spent where the eye and an edge search see
// differences rather than evenly in linear light.
vec3 display_encode(vec3 color) {
    return sqrt(color);
}

vec3 display_decode(vec3 encoded) {
    return encoded * encoded;
}
