// SMAA's edge detection, blending weights and neighbourhood blending, ported
// to GLSL compute from the reference `SMAA.hlsl` (github.com/iryoku/smaa) for
// the deferred path's S2x (`gfx/vulkan/smaa.rs`). The HIGH preset; what differs
// from the reference is said where it differs.
//
// Copyright (C) 2013 Jorge Jimenez (jorge@iryoku.com)
// Copyright (C) 2013 Jose I. Echevarria (joseignacioechevarria@gmail.com)
// Copyright (C) 2013 Belen Masia (bmasia@unizar.es)
// Copyright (C) 2013 Fernando Navarro (fernandn@microsoft.com)
// Copyright (C) 2013 Diego Gutierrez (diegog@unizar.es)
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// this software and associated documentation files (the "Software"), to deal in
// the Software without restriction, including without limitation the rights to
// use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
// of the Software, and to permit persons to whom the Software is furnished to
// do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software. As clarification, there
// is no requirement that the copyright notice and permission be included in
// binary distributions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#define SMAA_THRESHOLD 0.1
#define SMAA_MAX_SEARCH_STEPS 16
#define SMAA_MAX_SEARCH_STEPS_DIAG 8
#define SMAA_CORNER_ROUNDING 25
#define SMAA_LOCAL_CONTRAST_ADAPTATION_FACTOR 2.0

#define SMAA_AREATEX_MAX_DISTANCE 16
#define SMAA_AREATEX_MAX_DISTANCE_DIAG 20
#define SMAA_AREATEX_PIXEL_SIZE (1.0 / vec2(160.0, 560.0))
#define SMAA_AREATEX_SUBTEX_SIZE (1.0 / 7.0)
#define SMAA_SEARCHTEX_SIZE vec2(66.0, 33.0)
#define SMAA_SEARCHTEX_PACKED_SIZE vec2(64.0, 16.0)
#define SMAA_CORNER_ROUNDING_NORM (float(SMAA_CORNER_ROUNDING) / 100.0)

// (1 / width, 1 / height, width, height), set by the dispatch's `main`.
vec4 SMAA_RT_METRICS;

// The two samples' edges share one image, the first's in `rg` and the
// second's in `ba`; every edge read goes through this, filtered or not.
uint smaa_sample;

vec2 smaa_edges(vec4 texel) {
    return smaa_sample == 0u ? texel.rg : texel.ba;
}

#define SMAA_EDGES_AT(tex, coord) smaa_edges(textureLod(tex, coord, 0.0))
#define SMAA_EDGES_OFFSET(tex, coord, offset) \
    smaa_edges(textureLodOffset(tex, coord, 0.0, offset))

void SMAAMovc(bvec2 cond, inout vec2 variable, vec2 value) {
    if (cond.x) variable.x = value.x;
    if (cond.y) variable.y = value.y;
}

// --- Edge detection (first pass) --------------------------------------------

// `SMAAColorEdgeDetectionPS` over a point-sampled, clamped image, with the
// threshold handed in per edge. No discard: a pixel with no edge returns zero,
// which is what the reference's cleared target holds there.
vec2 SMAAColorEdgeDetection(sampler2D colorTex, ivec2 pixel, vec2 threshold) {
    ivec2 last = textureSize(colorTex, 0) - 1;
#define SMAA_COLOR_AT(dx, dy) texelFetch(colorTex, clamp(pixel + ivec2(dx, dy), ivec2(0), last), 0).rgb
    vec4 delta;
    vec3 C = SMAA_COLOR_AT(0, 0);

    vec3 t = abs(C - SMAA_COLOR_AT(-1, 0));
    delta.x = max(max(t.r, t.g), t.b);
    t = abs(C - SMAA_COLOR_AT(0, -1));
    delta.y = max(max(t.r, t.g), t.b);

    vec2 edges = step(threshold, delta.xy);
    if (dot(edges, vec2(1.0)) == 0.0) {
        return vec2(0.0);
    }

    t = abs(C - SMAA_COLOR_AT(1, 0));
    delta.z = max(max(t.r, t.g), t.b);
    t = abs(C - SMAA_COLOR_AT(0, 1));
    delta.w = max(max(t.r, t.g), t.b);
    vec2 maxDelta = max(delta.xy, delta.zw);

    t = abs(C - SMAA_COLOR_AT(-2, 0));
    delta.z = max(max(t.r, t.g), t.b);
    t = abs(C - SMAA_COLOR_AT(0, -2));
    delta.w = max(max(t.r, t.g), t.b);
#undef SMAA_COLOR_AT

    maxDelta = max(maxDelta.xy, delta.zw);
    float finalDelta = max(maxDelta.x, maxDelta.y);

    // Local contrast adaptation:
    edges.xy *= step(finalDelta, SMAA_LOCAL_CONTRAST_ADAPTATION_FACTOR * delta.xy);
    return edges;
}

// --- Diagonal search ----------------------------------------------------------

vec2 SMAADecodeDiagBilinearAccess(vec2 e) {
    e.r = e.r * abs(5.0 * e.r - 5.0 * 0.75);
    return round(e);
}

vec4 SMAADecodeDiagBilinearAccess(vec4 e) {
    e.rb = e.rb * abs(5.0 * e.rb - 5.0 * 0.75);
    return round(e);
}

vec2 SMAASearchDiag1(sampler2D edgesTex, vec2 texcoord, vec2 dir, out vec2 e) {
    vec4 coord = vec4(texcoord, -1.0, 1.0);
    vec3 t = vec3(SMAA_RT_METRICS.xy, 1.0);
    e = vec2(0.0);
    while (coord.z < float(SMAA_MAX_SEARCH_STEPS_DIAG - 1) && coord.w > 0.9) {
        coord.xyz = t * vec3(dir, 1.0) + coord.xyz;
        e = SMAA_EDGES_AT(edgesTex, coord.xy);
        coord.w = dot(e, vec2(0.5));
    }
    return coord.zw;
}

vec2 SMAASearchDiag2(sampler2D edgesTex, vec2 texcoord, vec2 dir, out vec2 e) {
    vec4 coord = vec4(texcoord, -1.0, 1.0);
    coord.x += 0.25 * SMAA_RT_METRICS.x;
    vec3 t = vec3(SMAA_RT_METRICS.xy, 1.0);
    e = vec2(0.0);
    while (coord.z < float(SMAA_MAX_SEARCH_STEPS_DIAG - 1) && coord.w > 0.9) {
        coord.xyz = t * vec3(dir, 1.0) + coord.xyz;
        e = SMAA_EDGES_AT(edgesTex, coord.xy);
        e = SMAADecodeDiagBilinearAccess(e);
        coord.w = dot(e, vec2(0.5));
    }
    return coord.zw;
}

vec2 SMAAAreaDiag(sampler2D areaTex, vec2 dist, vec2 e, float offset) {
    vec2 texcoord = vec2(SMAA_AREATEX_MAX_DISTANCE_DIAG) * e + dist;
    texcoord = SMAA_AREATEX_PIXEL_SIZE * texcoord + 0.5 * SMAA_AREATEX_PIXEL_SIZE;
    texcoord.x += 0.5;
    texcoord.y += SMAA_AREATEX_SUBTEX_SIZE * offset;
    return textureLod(areaTex, texcoord, 0.0).rg;
}

vec2 SMAACalculateDiagWeights(sampler2D edgesTex, sampler2D areaTex, vec2 texcoord, vec2 e,
                              vec4 subsampleIndices) {
    vec2 weights = vec2(0.0);

    vec4 d;
    vec2 end;
    if (e.r > 0.0) {
        d.xz = SMAASearchDiag1(edgesTex, texcoord, vec2(-1.0, 1.0), end);
        d.x += float(end.y > 0.9);
    } else {
        d.xz = vec2(0.0);
    }
    d.yw = SMAASearchDiag1(edgesTex, texcoord, vec2(1.0, -1.0), end);

    if (d.x + d.y > 2.0) {
        vec4 coords = vec4(-d.x + 0.25, d.x, d.y, -d.y - 0.25) * SMAA_RT_METRICS.xyxy
                      + texcoord.xyxy;
        vec4 c;
        c.xy = SMAA_EDGES_OFFSET(edgesTex, coords.xy, ivec2(-1, 0));
        c.zw = SMAA_EDGES_OFFSET(edgesTex, coords.zw, ivec2(1, 0));
        c.yxwz = SMAADecodeDiagBilinearAccess(c.xyzw);

        vec2 cc = vec2(2.0) * c.xz + c.yw;
        SMAAMovc(bvec2(step(0.9, d.zw)), cc, vec2(0.0));
        weights += SMAAAreaDiag(areaTex, d.xy, cc, subsampleIndices.z);
    }

    d.xz = SMAASearchDiag2(edgesTex, texcoord, vec2(-1.0, -1.0), end);
    if (SMAA_EDGES_OFFSET(edgesTex, texcoord, ivec2(1, 0)).r > 0.0) {
        d.yw = SMAASearchDiag2(edgesTex, texcoord, vec2(1.0, 1.0), end);
        d.y += float(end.y > 0.9);
    } else {
        d.yw = vec2(0.0);
    }

    if (d.x + d.y > 2.0) {
        vec4 coords = vec4(-d.x, -d.x, d.y, d.y) * SMAA_RT_METRICS.xyxy + texcoord.xyxy;
        vec4 c;
        c.x = SMAA_EDGES_OFFSET(edgesTex, coords.xy, ivec2(-1, 0)).g;
        c.y = SMAA_EDGES_OFFSET(edgesTex, coords.xy, ivec2(0, -1)).r;
        c.zw = SMAA_EDGES_OFFSET(edgesTex, coords.zw, ivec2(1, 0)).gr;
        vec2 cc = vec2(2.0) * c.xz + c.yw;
        SMAAMovc(bvec2(step(0.9, d.zw)), cc, vec2(0.0));
        weights += SMAAAreaDiag(areaTex, d.xy, cc, subsampleIndices.w).gr;
    }

    return weights;
}

// --- Horizontal and vertical search -------------------------------------------

float SMAASearchLength(sampler2D searchTex, vec2 e, float offset) {
    vec2 scale = SMAA_SEARCHTEX_SIZE * vec2(0.5, -1.0);
    vec2 bias = SMAA_SEARCHTEX_SIZE * vec2(offset, 1.0);
    scale += vec2(-1.0, 1.0);
    bias += vec2(0.5, -0.5);
    scale *= 1.0 / SMAA_SEARCHTEX_PACKED_SIZE;
    bias *= 1.0 / SMAA_SEARCHTEX_PACKED_SIZE;
    return textureLod(searchTex, scale * e + bias, 0.0).r;
}

float SMAASearchXLeft(sampler2D edgesTex, sampler2D searchTex, vec2 texcoord, float end) {
    vec2 e = vec2(0.0, 1.0);
    while (texcoord.x > end && e.g > 0.8281 && e.r == 0.0) {
        e = SMAA_EDGES_AT(edgesTex, texcoord);
        texcoord = -vec2(2.0, 0.0) * SMAA_RT_METRICS.xy + texcoord;
    }
    float offset = -(255.0 / 127.0) * SMAASearchLength(searchTex, e, 0.0) + 3.25;
    return SMAA_RT_METRICS.x * offset + texcoord.x;
}

float SMAASearchXRight(sampler2D edgesTex, sampler2D searchTex, vec2 texcoord, float end) {
    vec2 e = vec2(0.0, 1.0);
    while (texcoord.x < end && e.g > 0.8281 && e.r == 0.0) {
        e = SMAA_EDGES_AT(edgesTex, texcoord);
        texcoord = vec2(2.0, 0.0) * SMAA_RT_METRICS.xy + texcoord;
    }
    float offset = -(255.0 / 127.0) * SMAASearchLength(searchTex, e, 0.5) + 3.25;
    return -SMAA_RT_METRICS.x * offset + texcoord.x;
}

float SMAASearchYUp(sampler2D edgesTex, sampler2D searchTex, vec2 texcoord, float end) {
    vec2 e = vec2(1.0, 0.0);
    while (texcoord.y > end && e.r > 0.8281 && e.g == 0.0) {
        e = SMAA_EDGES_AT(edgesTex, texcoord);
        texcoord = -vec2(0.0, 2.0) * SMAA_RT_METRICS.xy + texcoord;
    }
    float offset = -(255.0 / 127.0) * SMAASearchLength(searchTex, e.gr, 0.0) + 3.25;
    return SMAA_RT_METRICS.y * offset + texcoord.y;
}

float SMAASearchYDown(sampler2D edgesTex, sampler2D searchTex, vec2 texcoord, float end) {
    vec2 e = vec2(1.0, 0.0);
    while (texcoord.y < end && e.r > 0.8281 && e.g == 0.0) {
        e = SMAA_EDGES_AT(edgesTex, texcoord);
        texcoord = vec2(0.0, 2.0) * SMAA_RT_METRICS.xy + texcoord;
    }
    float offset = -(255.0 / 127.0) * SMAASearchLength(searchTex, e.gr, 0.5) + 3.25;
    return -SMAA_RT_METRICS.y * offset + texcoord.y;
}

vec2 SMAAArea(sampler2D areaTex, vec2 dist, float e1, float e2, float offset) {
    vec2 texcoord = vec2(SMAA_AREATEX_MAX_DISTANCE) * round(4.0 * vec2(e1, e2)) + dist;
    texcoord = SMAA_AREATEX_PIXEL_SIZE * texcoord + 0.5 * SMAA_AREATEX_PIXEL_SIZE;
    texcoord.y = SMAA_AREATEX_SUBTEX_SIZE * offset + texcoord.y;
    return textureLod(areaTex, texcoord, 0.0).rg;
}

// --- Corners ------------------------------------------------------------------

void SMAADetectHorizontalCornerPattern(sampler2D edgesTex, inout vec2 weights, vec4 texcoord,
                                       vec2 d) {
    vec2 leftRight = step(d.xy, d.yx);
    vec2 rounding = (1.0 - SMAA_CORNER_ROUNDING_NORM) * leftRight;
    rounding /= leftRight.x + leftRight.y;

    vec2 factor = vec2(1.0);
    factor.x -= rounding.x * SMAA_EDGES_OFFSET(edgesTex, texcoord.xy, ivec2(0, 1)).r;
    factor.x -= rounding.y * SMAA_EDGES_OFFSET(edgesTex, texcoord.zw, ivec2(1, 1)).r;
    factor.y -= rounding.x * SMAA_EDGES_OFFSET(edgesTex, texcoord.xy, ivec2(0, -2)).r;
    factor.y -= rounding.y * SMAA_EDGES_OFFSET(edgesTex, texcoord.zw, ivec2(1, -2)).r;

    weights *= clamp(factor, 0.0, 1.0);
}

void SMAADetectVerticalCornerPattern(sampler2D edgesTex, inout vec2 weights, vec4 texcoord,
                                     vec2 d) {
    vec2 leftRight = step(d.xy, d.yx);
    vec2 rounding = (1.0 - SMAA_CORNER_ROUNDING_NORM) * leftRight;
    rounding /= leftRight.x + leftRight.y;

    vec2 factor = vec2(1.0);
    factor.x -= rounding.x * SMAA_EDGES_OFFSET(edgesTex, texcoord.xy, ivec2(1, 0)).g;
    factor.x -= rounding.y * SMAA_EDGES_OFFSET(edgesTex, texcoord.zw, ivec2(1, 1)).g;
    factor.y -= rounding.x * SMAA_EDGES_OFFSET(edgesTex, texcoord.xy, ivec2(-2, 0)).g;
    factor.y -= rounding.y * SMAA_EDGES_OFFSET(edgesTex, texcoord.zw, ivec2(-2, 1)).g;

    weights *= clamp(factor, 0.0, 1.0);
}

// --- Blending weights (second pass) -------------------------------------------

// `SMAABlendingWeightCalculationVS` and `PS` in one, at the pixel `texcoord`
// is the centre of.
vec4 SMAABlendingWeightCalculation(sampler2D edgesTex, sampler2D areaTex, sampler2D searchTex,
                                   vec2 texcoord, vec4 subsampleIndices) {
    vec2 pixcoord = texcoord * SMAA_RT_METRICS.zw;
    vec4 offset[3];
    offset[0] = SMAA_RT_METRICS.xyxy * vec4(-0.25, -0.125, 1.25, -0.125) + texcoord.xyxy;
    offset[1] = SMAA_RT_METRICS.xyxy * vec4(-0.125, -0.25, -0.125, 1.25) + texcoord.xyxy;
    offset[2] = SMAA_RT_METRICS.xxyy * (vec4(-2.0, 2.0, -2.0, 2.0) * float(SMAA_MAX_SEARCH_STEPS))
                + vec4(offset[0].xz, offset[1].yw);

    vec4 weights = vec4(0.0);
    vec2 e = SMAA_EDGES_AT(edgesTex, texcoord);

    if (e.g > 0.0) { // Edge at north
        // Diagonals have both north and west edges, so searching for them in
        // one of the boundaries is enough; a diagonal found skips the rest.
        weights.rg = SMAACalculateDiagWeights(edgesTex, areaTex, texcoord, e, subsampleIndices);
        if (weights.r == -weights.g) {
            vec2 d;
            vec3 coords;
            coords.x = SMAASearchXLeft(edgesTex, searchTex, offset[0].xy, offset[2].x);
            coords.y = offset[1].y;
            d.x = coords.x;

            float e1 = SMAA_EDGES_AT(edgesTex, coords.xy).r;

            coords.z = SMAASearchXRight(edgesTex, searchTex, offset[0].zw, offset[2].y);
            d.y = coords.z;

            d = abs(round(SMAA_RT_METRICS.zz * d - pixcoord.xx));
            vec2 sqrt_d = sqrt(d);

            float e2 = SMAA_EDGES_OFFSET(edgesTex, coords.zy, ivec2(1, 0)).r;

            weights.rg = SMAAArea(areaTex, sqrt_d, e1, e2, subsampleIndices.y);

            coords.y = texcoord.y;
            SMAADetectHorizontalCornerPattern(edgesTex, weights.rg, coords.xyzy, d);
        } else {
            e.r = 0.0;
        }
    }

    if (e.r > 0.0) { // Edge at west
        vec2 d;
        vec3 coords;
        coords.y = SMAASearchYUp(edgesTex, searchTex, offset[1].xy, offset[2].z);
        coords.x = offset[0].x;
        d.x = coords.y;

        float e1 = SMAA_EDGES_AT(edgesTex, coords.xy).g;

        coords.z = SMAASearchYDown(edgesTex, searchTex, offset[1].zw, offset[2].w);
        d.y = coords.z;

        d = abs(round(SMAA_RT_METRICS.ww * d - pixcoord.yy));
        vec2 sqrt_d = sqrt(d);

        float e2 = SMAA_EDGES_OFFSET(edgesTex, coords.xz, ivec2(0, 1)).g;

        weights.ba = SMAAArea(areaTex, sqrt_d, e1, e2, subsampleIndices.x);

        coords.x = texcoord.x;
        SMAADetectVerticalCornerPattern(edgesTex, weights.ba, coords.xyxz, d);
    }

    return weights;
}
