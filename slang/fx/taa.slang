// Copyright (c) 2026 aopenfx contributors.
//
// Temporal anti-aliasing: each frame's picture, rendered with a sub-pixel
// jitter of the camera, folded into a history that follows the picture's
// motion, so a pixel integrates its box over time instead of taking one
// sample of it. Karis 2014 (UE4's TAA), with SteadySplats' soft history
// rejection (arXiv 2610.05576) and a history validation by motion (Hu et
// al., 2609.25604, without the network).
//
// INPUTS
//
// `src` is this frame (linear, premultiplied, scene-referred: run it before
// the display transform). `motion` is its "Backward" plane: in R and G, in
// this picture's pixels (y up), where the surface at the pixel was in the
// previous frame (prev = p + motion); B is the share of the pixel the
// renderer could vouch for (splat coverage), unused here. `history` is the
// previous frame's answer (historyMode 1) or the previous frame's source
// (historyMode 2: the host had no answer of ours for the frame before, so
// this is a two-frame filter). `prevMotion` is the previous frame's
// Backward plane, for the validation (prevMotionValid).
//
// THE STEPS, per pixel
//
//  1. The 3 x 3 neighbourhood of the current frame, in a reversible tone map
//     (c / (1 + luma): one HDR glint at 10 000 must not own the statistics)
//     and YCoCg: its mean and deviation per channel.
//  2. The motion: the longest in the 3 x 3 (the nearest, moving surface
//     wins its silhouette, as Karis' closest depth does).
//  3. The history at p + motion, Catmull-Rom (16 taps: a bilinear history
//     blurs a little more every frame it moves).
//  4. Soft rejection (SteadySplats): the L-infinity distance in YCoCg
//     between that history and the neighbourhood's mean, in half-widths
//     gamma(v) * sigma that narrow with the speed v; past one half-width the
//     history's weight falls off smoothly instead of the history being
//     clipped. (clipMode 1: Karis/Salvi's variance clip instead.)
//  5. Validation: where the previous frame's motion at the reprojected place
//     disagrees with this one's, the history is of another surface (a
//     disocclusion, behind a wing): its weight falls with the disagreement.
//  6. The blend: the history counts as n samples (`countIn`, carried per
//     pixel), cut by 4 and 5 and capped by speed; the frame is mixed in at
//     1 / (n + 1), so a still view averages its jitters evenly up to
//     maxSamples and a moving one keeps a short, sharp history.
//
// Nothing is imported and nothing is groupshared: aofx kernel rules.

/// Four-byte members in declaration order, padded to 16 bytes.
struct TaaParams {
    /// Every buffer: this size, `stride` pixels a row, the same rectangle.
    uint  width;
    uint  height;
    uint  stride;
    /// 0 no history (the frame as it is), 1 our answer of the previous
    /// frame, 2 the previous frame's source.
    uint  historyMode;
    /// prevMotion holds the previous frame's Backward plane.
    uint  prevMotionValid;
    /// 0 soft rejection (SteadySplats), 1 variance clip (Karis/Salvi).
    uint  clipMode;
    /// The history's weight in samples: at rest, and at full speed.
    float maxSamples;
    float movingSamples;
    /// The neighbourhood's half-widths, in deviations, at rest and at speed.
    float gammaStill;
    float gammaMoving;
    /// 1 / the speed (px a frame) that counts as full speed.
    float velocityScale;
    /// How fast the history's weight falls past one half-width (soft).
    float softness;
    /// Validation: the motions may disagree by this many px (plus a quarter
    /// of the speed) before the history's weight falls; 0 turns it off.
    float motionTolerance;
    /// The blur (px^2) the history may gather from being resampled at
    /// fractions of a pixel: its weight is capped at this over the frame's
    /// share (fx (1 - fx) + fy (1 - fy)); 0 no cap.
    float resampleBlur;
    float pad1;
    float pad2;
};

StructuredBuffer<float4>   src;
StructuredBuffer<float4>   motion;
StructuredBuffer<float4>   history;
StructuredBuffer<float4>   prevMotion;
StructuredBuffer<float>    countIn;
RWStructuredBuffer<float>  countOut;
RWStructuredBuffer<float4> dst;
ConstantBuffer<TaaParams>  params;

uint at(int x, int y) {
    const int cx = clamp(x, 0, int(params.width) - 1);
    const int cy = clamp(y, 0, int(params.height) - 1);
    return uint(cy) * params.stride + uint(cx);
}

float luma(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }

/// The reversible tone map (Karis): bounded, so a glint's weight is too.
float4 toneMap(float4 c) {
    const float3 rgb = max(c.rgb, float3(0.0));
    return float4(rgb / (1.0 + luma(rgb)), saturate(c.a));
}
float4 toneUnmap(float4 t) {
    const float3 rgb = max(t.rgb, float3(0.0));
    return float4(rgb / max(1.0 - luma(rgb), 1.0e-4), t.a);
}

float4 toYCoCg(float4 c) {
    return float4(0.25 * c.r + 0.5 * c.g + 0.25 * c.b, 0.5 * c.r - 0.5 * c.b, -0.25 * c.r + 0.5 * c.g - 0.25 * c.b, c.a);
}
float4 fromYCoCg(float4 y) {
    return float4(y.x + y.y - y.z, y.x + y.z, y.x - y.y - y.z, y.w);
}

bool finite4(float4 v) { return all(v == v) && all(abs(v) < float4(1.0e30)); }

/// Catmull-Rom weights at fraction t, for taps -1, 0, 1, 2.
float4 catmullRom(float t) {
    const float t2 = t * t;
    const float t3 = t2 * t;
    return float4(-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2);
}

/// The history at a continuous position (pixel centres at +0.5), its
/// negative lobes clamped to the 2 x 2 taps it lies between.
float4 historyAt(float2 p) {
    const float2 q = p - 0.5;
    const float2 f = floor(q);
    const float2 t = q - f;
    const float4 wx = catmullRom(t.x);
    const float4 wy = catmullRom(t.y);
    const int x0 = int(f.x);
    const int y0 = int(f.y);
    float4 sum = float4(0.0);
    float4 lo = float4(1.0e30);
    float4 hi = float4(-1.0e30);
    for (int j = 0; j < 4; ++j) {
        for (int i = 0; i < 4; ++i) {
            const float4 h = history[at(x0 - 1 + i, y0 - 1 + j)];
            sum += h * (wx[i] * wy[j]);
            if ((i == 1 || i == 2) && (j == 1 || j == 2)) {
                lo = min(lo, h);
                hi = max(hi, h);
            }
        }
    }
    return max(sum, float4(0.0));
}

[shader("compute")]
[numthreads(16, 16, 1)]
void taaMain(uint3 tid: SV_DispatchThreadID) {
    if (tid.x >= params.width || tid.y >= params.height) {
        return;
    }
    const int x = int(tid.x);
    const int y = int(tid.y);
    const uint here = tid.y * params.stride + tid.x;
    const float4 current = src[here];

    // 1 and 2: the neighbourhood's statistics, and its longest motion.
    float4 m1 = float4(0.0);
    float4 m2 = float4(0.0);
    float2 mv = motion[here].xy;
    float longest = dot(mv, mv);
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            const uint k = at(x + i, y + j);
            const float4 c = toYCoCg(toneMap(src[k]));
            m1 += c;
            m2 += c * c;
            const float2 v = motion[k].xy;
            const float l = dot(v, v);
            if (l > longest) {
                longest = l;
                mv = v;
            }
        }
    }
    const float4 mean = m1 / 9.0;
    const float4 sigma = sqrt(max(m2 / 9.0 - mean * mean, float4(0.0)));
    const float4 cur = toYCoCg(toneMap(current));

    if (params.historyMode == 0u || !all(mv == mv)) {
        dst[here] = current;
        countOut[here] = 1.0;
        return;
    }

    // 3: the history where the surface was.
    const float2 p = float2(float(x) + 0.5, float(y) + 0.5) + mv;
    if (p.x < 0.0 || p.y < 0.0 || p.x > float(params.width) || p.y > float(params.height)) {
        dst[here] = current;
        countOut[here] = 1.0;
        return;
    }
    const float4 hLinear = historyAt(p);
    if (!finite4(hLinear)) {
        dst[here] = current;
        countOut[here] = 1.0;
        return;
    }
    float4 h = toYCoCg(toneMap(hLinear));
    const uint back = at(int(floor(p.x)), int(floor(p.y)));
    float n = params.historyMode == 1u ? countIn[back] : 1.0;

    // 4: soft rejection by the L-infinity distance in half-widths.
    const float speed = length(mv);
    const float s = saturate(speed * params.velocityScale);
    const float gamma = lerp(params.gammaStill, params.gammaMoving, s);
    const float4 halfWidth = gamma * sigma + float4(0.002 + 0.02 * mean.x, 0.002, 0.002, 0.002);
    float trust = 1.0;
    if (params.clipMode == 1u) {
        // Clip towards the mean, onto the box's surface.
        const float4 e = h - mean;
        const float4 r = abs(e) / halfWidth;
        const float rmax = max(max(r.x, r.y), max(r.z, r.w));
        if (rmax > 1.0) {
            h = mean + e / rmax;
        }
    } else {
        const float4 r = abs(h - mean) / halfWidth;
        const float d = max(max(r.x, r.y), max(r.z, r.w));
        const float over = max(d - 1.0, 0.0);
        trust = exp(-params.softness * over * over);
    }

    // 5: the previous frame's motion where the history came from.
    if (params.prevMotionValid != 0u && params.motionTolerance > 0.0) {
        const float2 was = prevMotion[back].xy;
        const float tol = params.motionTolerance + 0.25 * speed;
        const float miss = length(was - mv);
        trust *= saturate(1.0 - (miss - tol) / tol);
    }

    // 6: the blend. Each resampling at a fraction of a pixel blurs the
    // history a little (most at half a pixel): at n samples it has gathered
    // about n times that, so n is capped where that passes resampleBlur.
    float cap = lerp(params.maxSamples, params.movingSamples, s);
    if (params.resampleBlur > 0.0) {
        const float2 fr = p - 0.5 - floor(p - 0.5);
        const float b = fr.x * (1.0 - fr.x) + fr.y * (1.0 - fr.y);
        cap = min(cap, params.resampleBlur / max(b, 1.0e-4));
    }
    n = min(max(n, 0.0) * trust, cap);
    const float alpha = 1.0 / (n + 1.0);
    const float4 blended = lerp(h, cur, alpha);
    float4 outLinear = toneUnmap(fromYCoCg(blended));
    if (!finite4(outLinear)) {
        outLinear = current;
        n = 0.0;
    }
    dst[here] = outLinear;
    countOut[here] = n + 1.0;
}

// An optional light sharpen of the answer (TAA's resampled history is a
// little soft in motion), after it is kept as the history: a CAS-like
// unsharp mask on the cross of neighbours, in the tone map, its lift held
// within the 3 x 3's range so it cannot ring. `softness` here is the
// amount (0..1); `src` the answer, `dst` the picture shown.
[shader("compute")]
[numthreads(16, 16, 1)]
void taaSharpen(uint3 tid: SV_DispatchThreadID) {
    if (tid.x >= params.width || tid.y >= params.height) {
        return;
    }
    const int x = int(tid.x);
    const int y = int(tid.y);
    const float4 c = toneMap(src[at(x, y)]);
    float4 lo = c;
    float4 hi = c;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            const float4 v = toneMap(src[at(x + i, y + j)]);
            lo = min(lo, v);
            hi = max(hi, v);
        }
    }
    const float4 cross = 0.25 * (toneMap(src[at(x - 1, y)]) + toneMap(src[at(x + 1, y)]) + toneMap(src[at(x, y - 1)]) +
                                 toneMap(src[at(x, y + 1)]));
    const float4 s = clamp(c + params.softness * (c - cross), lo, hi);
    dst[tid.y * params.stride + tid.x] = toneUnmap(float4(s.rgb, src[at(x, y)].a));
}
