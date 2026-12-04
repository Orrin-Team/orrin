// Hajime Uchimura's Gran Turismo curve (CEDEC 2017, "HDR theory and
// practice"), at its published parameters: a toe of contrast 1.33 below 0.22,
// the identity from there to 0.532 -- the Threat Interactive draft's linear
// midtones -- and a shoulder that approaches 1 exponentially, never reaching it.
// A vec4 so the separation's peak channel rides in the fourth lane.
vec4 gran_turismo(vec4 x) {
    const float P = 1.0;  // the display's maximum
    const float a = 1.0;  // the linear section's slope
    const float m = 0.22; // where the linear section starts
    const float l = 0.4;  // its length, as a share of what is above it
    const float c = 1.33; // the toe's power
    const float b = 0.0;  // black

    const float l0 = (P - m) * l / a;
    const float S0 = m + l0;
    const float S1 = m + a * l0;
    const float C2 = a * P / (P - S1);
    const float CP = -C2 / P;

    vec4 w0 = 1.0 - smoothstep(0.0, m, x);
    vec4 w2 = step(S0, x);
    vec4 w1 = 1.0 - w0 - w2;

    vec4 T = m * pow(x / m, vec4(c)) + b;
    vec4 L = m + a * (x - m);
    vec4 S = P - (P - S1) * exp(CP * (x - S0));
    return T * w0 + L * w1 + S * w2;
}

// The share of the hue-preserving result in what is displayed. Lottes (GDC
// 2016, "Advanced techniques and optimization of HDR color pipelines") and
// Frostbite (Fry, GDC 2017) map the peak channel and scale the others by its
// ratio, which holds a colour's hue through the shoulder; all of it would hold
// a bright saturated light at full saturation into clipping, so the per-channel
// curve keeps the rest and a highlight still rolls toward white.
const float GRAN_TURISMO_HUE_PRESERVATION = 0.6;

vec3 gran_turismo_display(vec3 x) {
    float peak = max(x.r, max(x.g, x.b));
    vec4 mapped = gran_turismo(vec4(x, peak));
    vec3 kept = peak > 0.0 ? x * (mapped.a / peak) : vec3(0.0);
    return mix(mapped.rgb, kept, GRAN_TURISMO_HUE_PRESERVATION);
}
