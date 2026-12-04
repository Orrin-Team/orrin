// The G-buffer's layout, once: what the basepass packs and what every pass
// after it unpacks. `gfx/vulkan/gbuffer.rs` is the design record: which target
// holds what, and why each has the format it has.
//
// An includer that declares the prepass's camera block as `frame` defines
// ORRIN_GBUFFER_CAMERA before including this file and gets
// `gbuffer_world_position` with it. A pass with no camera block, like the
// resolve, has nothing to unproject with and gets the packing alone.
//
// One that reads or writes the surface target at two samples defines
// ORRIN_SURFACE_UNORM, which makes `GbufferSurfaceTexel` that target's
// sixteen-bit UNORM in place of its integers.

#ifndef ORRIN_GBUFFER_GLSL
#define ORRIN_GBUFFER_GLSL

#include "depth.glsl"
#include "material.glsl"
#include "specular_aa.glsl"

// The high nibble of `gbuffer_surface.g`, and of the stencil once lighting is
// split by model. Zero is the sky: nothing was rasterised there.
const uint SHADING_MODEL_SKY = 0u;
const uint SHADING_MODEL_STANDARD = 1u;
const uint SHADING_MODEL_CLEAR_COAT = 2u;
const uint SHADING_MODEL_SHEEN = 3u;
const uint SHADING_MODEL_ANISOTROPY = 4u;
const uint SHADING_MODEL_SUBSURFACE = 5u;

// One model per pixel, so a material with several optional lobes is lit as
// the one that changes its look most when dropped: subsurface, then clear
// coat, then anisotropy, then sheen.
uint shading_model(uint material_flags) {
    if ((material_flags & MATERIAL_SUBSURFACE) != 0u) {
        return SHADING_MODEL_SUBSURFACE;
    }
    if ((material_flags & MATERIAL_CLEARCOAT) != 0u) {
        return SHADING_MODEL_CLEAR_COAT;
    }
    if ((material_flags & MATERIAL_ANISOTROPY) != 0u) {
        return SHADING_MODEL_ANISOTROPY;
    }
    if ((material_flags & MATERIAL_SHEEN) != 0u) {
        return SHADING_MODEL_SHEEN;
    }
    return SHADING_MODEL_STANDARD;
}

// The view-space normal in the prepass normal target's own encoding, so the
// passes that read that target read this one unchanged; the two alpha bits
// carry the object's first two light channels.
vec4 gbuffer_encode_normal(vec3 view_normal, uint channels) {
    return vec4(view_normal * 0.5 + 0.5, float(channels & 3u) / 3.0);
}

vec3 gbuffer_decode_normal(vec4 texel) {
    return normalize(texel.rgb * 2.0 - 1.0);
}

uint gbuffer_channels(vec4 texel) {
    return uint(round(texel.a * 3.0));
}

// The second direction a model is lit by — the coat's own normal, or the
// anisotropic stretch's tangent — and the scene normal for a model with no
// second direction, encoded as the normal is and decoded by
// `gbuffer_decode_normal`. The two alpha bits say which: a surface's normal
// (the scene's or the coat's), a direction that is not one, or the scene
// normal of a subsurface surface, whose 1 is the draft's skin mask.
const uint GBUFFER_DUAL_NORMAL = 0u;
const uint GBUFFER_DUAL_DIRECTION = 1u;
const uint GBUFFER_DUAL_SUBSURFACE = 3u;

vec4 gbuffer_encode_dual_normal(vec3 view_direction, uint kind) {
    return vec4(view_direction * 0.5 + 0.5, float(kind) / 3.0);
}

uint gbuffer_dual_normal_kind(vec4 texel) {
    return uint(round(texel.a * 3.0));
}

// The integer target: what lighting needs of a surface beyond its colour, and
// the row that names the rest.
struct GbufferSurface {
    // The material's row in the material table, so lighting reads every
    // per-material constant from there rather than from the G-buffer.
    uint brdf;
    // How far behind the geometry, along the view ray, the parallax march put
    // the shaded point, in steps of `GBUFFER_DEPTH_BIAS_STEP`: twelve bits,
    // zero on every surface that does not march.
    uint depth_bias;
    uint shading_model;
    float metallic;
    float reflectance;
    // What specular antialiasing widens the squared roughness by
    // (`specular_aa.glsl`), rather than the widened roughness: the roughness
    // is the albedo target's alpha, which a decal blends after this is
    // written, and lighting widens what the decals left.
    float specular_kernel;
};

// The surface target's texel as a pass holds it. At two samples it is an
// RGBA16 UNORM carrying the same sixteen-bit integers, since few devices
// multisample an integer target: `n` is written as `n / 65535`, which a
// sixteen-bit UNORM stores exactly, and read back by rounding. A quarter
// step above `n` in the write, so a conversion that truncates rather than
// rounds lands on `n` too. Never blended or filtered, by every writer and
// reader alike.
#ifdef ORRIN_SURFACE_UNORM
#define GbufferSurfaceTexel vec4
vec4 gbuffer_surface_texel(uvec4 bits) {
    return (vec4(bits) + 0.25) / 65535.0;
}
uvec4 gbuffer_surface_bits(vec4 texel) {
    return uvec4(round(texel * 65535.0));
}
#else
#define GbufferSurfaceTexel uvec4
uvec4 gbuffer_surface_texel(uvec4 bits) {
    return bits;
}
uvec4 gbuffer_surface_bits(uvec4 texel) {
    return texel;
}
#endif

uint gbuffer_unorm(float value, float scale) {
    return uint(round(clamp(value, 0.0, 1.0) * scale));
}

// A tenth of a millimetre, so the twelve bits reach 409.5 mm: a 5 cm groove
// seen as steeply as the march's fade allows is 17 cm along the ray. A deeper
// one saturates there, shallower than it is shaded.
const float GBUFFER_DEPTH_BIAS_STEP = 1e-4;

uint gbuffer_encode_depth_bias(float metres) {
    return uint(round(clamp(metres / GBUFFER_DEPTH_BIAS_STEP, 0.0, 4095.0)));
}

float gbuffer_decode_depth_bias(uint bias) {
    return float(bias) * GBUFFER_DEPTH_BIAS_STEP;
}

GbufferSurfaceTexel gbuffer_encode_surface(GbufferSurface s) {
    return gbuffer_surface_texel(uvec4(
        s.brdf & 0xFFFFu,
        (s.depth_bias & 0xFFFu) | ((s.shading_model & 0xFu) << 12),
        (gbuffer_unorm(s.metallic, 255.0) << 8) | gbuffer_unorm(s.reflectance, 255.0),
        gbuffer_unorm(s.specular_kernel / SPEC_AA_KAPPA, 65535.0)));
}

GbufferSurface gbuffer_decode_surface(GbufferSurfaceTexel stored) {
    uvec4 texel = gbuffer_surface_bits(stored);
    GbufferSurface s;
    s.brdf = texel.r;
    s.depth_bias = texel.g & 0xFFFu;
    s.shading_model = texel.g >> 12;
    s.metallic = float(texel.b >> 8) / 255.0;
    s.reflectance = float(texel.b & 0xFFu) / 255.0;
    s.specular_kernel = float(texel.a) / 65535.0 * SPEC_AA_KAPPA;
    return s;
}

// The depth `depth` at `uv` moved back along its ray by the depth bias `bias`,
// under the jittered projection it was rasterised with: never nearer than the
// geometry, and never past the far plane, where it would read as sky. To the
// bit the depth itself where the bias is zero.
float gbuffer_detail_depth(float depth, uint bias, vec2 uv, mat4 proj, mat4 inv_proj) {
    if (bias == 0u) {
        return depth;
    }
    vec4 view = inv_proj * vec4(uv * 2.0 - 1.0, depth, 1.0);
    vec3 P = view.xyz / view.w;
    P *= 1.0 + gbuffer_decode_depth_bias(bias) / length(P);
    vec4 clip = proj * vec4(P, 1.0);
    float moved = min(clip.z / clip.w, depth);
    return moved > DEPTH_FAR ? moved : depth;
}

// Where in its pixel each of a two-sample target's samples lies: Vulkan's
// standard locations, which the deferred path's device probe requires.
vec2 gbuffer_sample_location(int sample_index) {
    return sample_index == 0 ? vec2(0.75) : vec2(0.25);
}

#ifdef ORRIN_GBUFFER_CAMERA
// Where in the world the surface at `uv` stands, from the depth there, under
// the jittered projection the depth was written with.
vec3 gbuffer_world_position(vec2 uv, float depth) {
    vec4 view_position = frame.inv_proj * vec4(uv * 2.0 - 1.0, depth, 1.0);
    view_position /= view_position.w;
    // `view` is rigid, so its inverse is the transposed rotation applied after
    // the translation is taken back off.
    return transpose(mat3(frame.view)) * (view_position.xyz - frame.view[3].xyz);
}
#endif

#endif
