// How the depth-of-field composite mixes the two fields over a pixel's sharp
// colour, for `dof_composite.comp` and for what reads back how much of the
// sharp colour it kept (`deferred_separate.comp`). Macros rather than
// functions, so the composite compiles to what it always did.

// The signed circle of confusion at a linear depth, the prefilter's.
#define DOF_COC(depth, coc_scale, focus_distance) \
    ((coc_scale) * (1.0 - (focus_distance) / max(depth, 1e-4)))

// The far field is admitted by its coverage and this pixel's own defocus, the
// near field by its coverage alone (`dof_composite.comp` says why).
#define DOF_FAR_WEIGHT(far_coverage, coc) (clamp(far_coverage, 0.0, 1.0) * clamp(coc, 0.0, 1.0))
#define DOF_NEAR_WEIGHT(near_coverage) clamp(near_coverage, 0.0, 1.0)
