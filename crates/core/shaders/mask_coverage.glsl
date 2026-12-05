// What a cutout spends a multisampled pixel's samples on, once, for the
// forward pass's four samples and the deferred basepass's two. The includer
// declares the material table as `materials` and the draw's row as
// `v_material` before including this file.

#ifndef ORRIN_MASK_COVERAGE_GLSL
#define ORRIN_MASK_COVERAGE_GLSL

// The coverage an alpha-to-coverage cutout writes into its first colour target.
//
// Not a comparison. A hard `alpha < cutoff` resolves through MSAA to the same
// four-level staircase a cutout has always had, because every sample in the
// pixel takes the same branch — the fragment is what varies, not the sample. So
// this measures how far the pixel's alpha sits from the cutoff *in units of how
// fast alpha changes across the pixel*, which turns the step into a ramp one
// pixel wide and lets the rasteriser quantise it into the four samples the frame
// is already rasterising. That is the whole cost of the feature: one `fwidth`
// and a divide, on the foliage pipeline only.
//
// Called from `main` rather than from inside `shade_surface` for the reason
// `parallax.glsl` takes its gradients before the march: `fwidth` is a
// quad-differencing operation and belongs where the control flow is plainly
// uniform, not somewhere a reader has to prove that it is.
//
// One for a material that is not masked, so the plain pipeline — which has
// alpha to coverage off and ignores this — is never handed a number that would
// mean something if it were switched on.
float mask_coverage(float alpha) {
    GpuMaterial m = materials[v_material];
    if ((m.tex_flags.y & MATERIAL_MASKED) == 0u) {
        return 1.0;
    }
    // Floored, not just guarded against zero: where alpha is constant across
    // the quad — the interior of a leaf, or a whole card at a distance where
    // the map has mipped to a flat value — there is no edge to resolve and the
    // ramp collapses back to the hard test it is a smoothing of.
    float footprint = max(fwidth(alpha), 1e-5);
    return clamp((alpha - m.alpha.x) / footprint + 0.5, 0.0, 1.0);
}

#endif
