// Specular antialiasing, once: the forward family filters a surface's
// roughness with it before lighting, and the basepass stores the kernel it
// widens by in the G-buffer, for the deferred lighting to widen the roughness
// the decals left with it, so a surface is filtered alike whichever path
// lights it.

#ifndef ORRIN_SPECULAR_AA_GLSL
#define ORRIN_SPECULAR_AA_GLSL

// Specular antialiasing: widen linear roughness `a` to cover the normal
// variance inside this pixel, which the single-sample BRDF below cannot see.
// MSAA cannot do this — it supersamples coverage, not shader inputs.
// sigma = 0.5 px, the standard deviation of the pixel filter kernel in image
// space; the shader wants its square.
const float SPEC_AA_SIGMA2 = 0.25;

// Clamping threshold, from Kaplanyan et al. 2016.
const float SPEC_AA_KAPPA = 0.18;

// What the variance inside this pixel adds to the squared roughness, which
// `widen_roughness` takes, never more than SPEC_AA_KAPPA.
float specular_aa_kernel(vec3 N) {
    vec3 dndu = dFdx(N);
    vec3 dndv = dFdy(N);
    float variance = SPEC_AA_SIGMA2 * (dot(dndu, dndu) + dot(dndv, dndv));
    // Dropping the 2.0 gives the paper's less conservative variant: less
    // overfiltering, at the risk of underfiltering.
    return min(2.0 * variance, SPEC_AA_KAPPA);
}

// The paper works in squared roughness, so square, widen, and root back.
float widen_roughness(float a, float kernel_roughness2) {
    return sqrt(clamp(a * a + kernel_roughness2, 0.0, 1.0));
}

// Specular antialiasing, Tokuyoshi & Kaplanyan 2019 listing 2: widen the linear
// roughness to cover the normal variance inside this pixel, which the
// single-sample BRDF below cannot see. MSAA does not help — it supersamples
// coverage, not shader inputs. Filtering off the normal rather than the
// halfvector costs the same regardless of light count and needs no tangent
// frame, so it holds up on meshes with degenerate tangents.
//
// The two functions above written out rather than called: the forward family
// keeps instructions of its own, which a driver could otherwise contract
// differently once it inlined the calls.
float filter_roughness(float a, vec3 N) {
    vec3 dndu = dFdx(N);
    vec3 dndv = dFdy(N);
    float variance = SPEC_AA_SIGMA2 * (dot(dndu, dndu) + dot(dndv, dndv));
    // Dropping the 2.0 gives the paper's less conservative variant: less
    // overfiltering, at the risk of underfiltering.
    float kernel_roughness2 = min(2.0 * variance, SPEC_AA_KAPPA);
    // The paper works in squared roughness, so square, widen, and root back.
    return sqrt(clamp(a * a + kernel_roughness2, 0.0, 1.0));
}

#endif
