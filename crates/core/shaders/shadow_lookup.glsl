// The shadow lookups a lit surface makes, once: the sun's through the cascades,
// a lamp's through its tiles of the atlas, and the pictures the shadow debug
// views draw. One definition shared by every pass that lights a surface —
// `shading.glsl` includes it — so a surface's shadow cannot depend on which pass
// lit it. The fog reads `cascade_lookup.glsl` directly: a point of air has no
// normal to take a surface's early-outs with.
//
// Included after `lights.glsl`, and after `cascade_lookup.glsl` compiled with
// `ORRIN_CONTACT_HARDENING`. Nothing here reads a varying; the geometric normal
// the sun's lookup needs is a parameter. The includer says where the atlas, its
// comparison sampler and the face table are bound:
//
//     #define ORRIN_SHADOWS_SET
//     #define ORRIN_SHADOW_ATLAS_BINDING
//     #define ORRIN_SHADOW_SAMPLER_BINDING
//     #define ORRIN_SHADOW_FACES_BINDING

#ifndef ORRIN_SHADOW_LOOKUP_GLSL
#define ORRIN_SHADOW_LOOKUP_GLSL

#if !defined(ORRIN_LIGHTS_GLSL) || !defined(ORRIN_CASCADE_LOOKUP_GLSL) || !defined(ORRIN_CONTACT_HARDENING)
#error "include lights.glsl, and cascade_lookup.glsl with ORRIN_CONTACT_HARDENING, before shadow_lookup.glsl"
#endif

// The shadow atlas, every light's views as tiles of one depth image, and the
// comparison sampler it is read through. Separated for the same reason the
// material texture array is: Metal allows far fewer samplers per stage than
// sampled images.
layout(set = ORRIN_SHADOWS_SET, binding = ORRIN_SHADOW_ATLAS_BINDING) uniform texture2D u_shadow_atlas;
layout(set = ORRIN_SHADOWS_SET, binding = ORRIN_SHADOW_SAMPLER_BINDING) uniform samplerShadow u_shadow_cmp;

// The table saying where in the atlas each view landed and what it was drawn
// with, indexed by the view number a punctual light carries. The sun's views
// are rows of it too, but are read out of `lighting.cascades`, which the fog
// shares.
struct ShadowFace {
    mat4 view_proj;
    vec4 rect;   // xy = atlas uv offset, zw = atlas uv scale
    vec4 params; // x = world size of a texel where clip w is one,
                 // y = penumbra width (m), z = sharpness
};
layout(set = ORRIN_SHADOWS_SET, binding = ORRIN_SHADOW_FACES_BINDING, std430) readonly buffer ShadowFaces {
    ShadowFace shadow_faces[];
};

// --- Cascaded shadow maps ---
//
// The lookup itself is in `cascades.glsl`, shared with the froxel fog. What is
// left here is the part only a surface can say: the two early-outs, and the
// nested block the shared functions are handed.

// Sun visibility for a *surface*, blended across the cascade seam.
float sun_shadow(vec3 world_pos, vec3 N, vec3 Ng, vec3 L, float view_dist) {
    // A surface facing away from the sun is already unlit by it — `brdf`
    // returns zero for n_dot_l <= 0, so whatever the maps say gets multiplied
    // into nothing. Leaving before the lookup saves the kernel this cascade
    // would cost, and the second one a fragment in the blend band would.
    if (dot(N, L) <= 0.0) {
        return 1.0;
    }

    // Strength zero is the "shadows off" slider, and the blend below collapses
    // to a constant 1.0 at it. Same taps saved, for a setting rather than for
    // the geometry.
    if (lighting.cascades.params.z <= 0.0) {
        return 1.0;
    }

    return cascade_sun_shadow_hardened(
        u_shadow_atlas,
        u_shadow_cmp,
        world_pos,
        N,
        Ng,
        L,
        view_dist
    );
}

// The sun's visibility at the *far* side of a scattering medium — whether light
// is arriving to be transmitted through it at all.
//
// Not `sun_shadow` handed an offset position, and the difference is the whole
// point: that function returns "lit" the moment the surface faces away from the
// sun, which is precisely the case this exists to answer. Skipping the maps there
// is a sound saving for a reflected lobe, whose radiance is about to be
// multiplied by a zero cosine, and it is wrong for a transmitted one — it would
// light a leaf indoors as brightly as one in a field.
//
// So the lookup is taken a thickness of medium behind this point, against the
// far face's own outward normal. Two consequences worth knowing: a thin surface
// samples essentially where it stands and reads lit, which is correct — a single
// leaf is the only thing between the sun and itself, and the normal-offset bias
// is what stops it from shadowing itself. And a closed body reads lit wherever
// its back face is, so it glows by its authored thickness rather than by the
// distance a ray would really cross. Recovering that distance means a
// transmittance depth out of the shadow map, which needs a non-comparison
// sampler this set layout does not carry.
float back_sun_shadow(vec3 world_pos, vec3 N, vec3 L, float view_dist, float thickness) {
    if (lighting.cascades.params.z <= 0.0) {
        return 1.0;
    }

    // The far face's own outward normal, which is what makes this a different
    // question rather than `sun_shadow` at an offset — and note the missing
    // `dot(N, L)` early-out, deliberately.
    return cascade_sun_shadow(
        u_shadow_atlas,
        u_shadow_cmp,
        world_pos - N * thickness,
        -N,
        L,
        view_dist
    );
}

// Distinct tint per cascade, for checking that the splits land where intended.
vec3 cascade_debug_tint(int cascade) {
    if (cascade == 0) return vec3(1.0, 0.4, 0.4);
    if (cascade == 1) return vec3(0.4, 1.0, 0.4);
    if (cascade == 2) return vec3(0.4, 0.6, 1.0);
    return vec3(1.0, 1.0, 0.4);
}

// What a frame did to a view, as a colour: grey for nothing, green for its
// moving casters redrawn, blue for a strip scrolled in, yellow for its cached
// layer redrawn, red for drawn whole. `ViewWork`'s order, in shadow_views.rs.
vec3 shadow_state_tint(float state) {
    if (state < 0.5) return vec3(0.55);
    if (state < 1.5) return vec3(0.4, 1.0, 0.4);
    if (state < 2.5) return vec3(0.4, 0.6, 1.0);
    if (state < 3.5) return vec3(1.0, 1.0, 0.4);
    return vec3(1.0, 0.4, 0.4);
}

// How a shadow texel compares with the pixel it shades: green at one for one,
// toward red at four times coarser, toward blue at four times finer.
vec3 shadow_density_tint(float ratio) {
    float stops = clamp(log2(max(ratio, 1e-6)) * 0.5, -1.0, 1.0);
    vec3 even = vec3(0.4, 1.0, 0.4);
    return stops > 0.0
        ? mix(even, vec3(1.0, 0.4, 0.4), stops)
        : mix(even, vec3(0.4, 0.6, 1.0), -stops);
}

// The atlas at `uv`: black where nothing was drawn, and where something was, its
// depth as a grey under the tint of the sun view whose tile it is — a lamp's
// tiles stay untinted. Depth is read the only way this stage can read it,
// through the comparison sampler, as how many of a ladder of depths it is
// nearer than; the ladder crowds both ends, because an orthographic view keeps
// its casters in a sliver of its range and a perspective face keeps nearly all
// of its depth at the far plane.
vec3 shadow_atlas_picture(vec2 uv) {
    const float ladder[12] = float[12](
        0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.6, 0.9, 0.97, 0.99, 0.997, 0.9995
    );
    float nearer = 0.0;
    for (int i = 0; i < 12; ++i) {
        nearer += textureLod(sampler2DShadow(u_shadow_atlas, u_shadow_cmp), vec3(uv, ladder[i]), 0.0);
    }
    if (nearer > 11.5) return vec3(0.0);

    vec3 tint = vec3(1.0);
    int count = int(lighting.cascades.params.x);
    for (int i = 0; i < count; ++i) {
        vec4 rect = lighting.cascades.rects[i];
        vec2 local = (uv - rect.xy) / rect.zw;
        if (all(greaterThanEqual(local, vec2(0.0))) && all(lessThan(local, vec2(1.0)))) {
            tint = cascade_debug_tint(i);
        }
    }
    return tint * mix(1.0, 0.3, nearer / 12.0);
}

// --- Punctual shadows: a tile of the atlas per face ---

// Which cube face a direction belongs to, in the order `gfx/punctual.rs` builds
// them: +X, -X, +Y, -Y, +Z, -Z. That order is the contract between the two — the
// matrices carry every other convention, so this is the only thing that has to
// agree.
int cube_face(vec3 d) {
    vec3 a = abs(d);
    if (a.x >= a.y && a.x >= a.z) return d.x > 0.0 ? 0 : 1;
    if (a.y >= a.z)               return d.y > 0.0 ? 2 : 3;
    return d.z > 0.0 ? 4 : 5;
}

// Filtered visibility from one of a punctual light's views. 1.0 is lit.
float atlas_shadow(int face_index, vec3 world_pos, vec3 N, vec3 L) {
    ShadowFace face = shadow_faces[face_index];
    return shadow_view_visibility(
        u_shadow_atlas,
        u_shadow_cmp,
        face.view_proj,
        face.rect,
        face.params.x,
        vec3(face.params.yz, SHADOW_KERNEL_MIN),
        world_pos,
        N,
        L
    );
}

// Visibility for a point light: pick the face its direction falls on, then the
// lookup above. `first_face` is negative for a light the atlas had no room for,
// which is the unshadowed path.
float point_shadow(PointLight light, vec3 world_pos, vec3 N, vec3 L) {
    int first_face = int(light.shadow.x);
    if (first_face < 0) {
        return 1.0;
    }
    // The direction *from* the light, which is what the faces were built around.
    int face = cube_face(world_pos - light.position.xyz);
    return atlas_shadow(first_face + face, world_pos, N, L);
}

#endif // ORRIN_SHADOW_LOOKUP_GLSL
