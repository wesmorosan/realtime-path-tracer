// Path sampling and the hybrid shift mapping.
//
// Vertices are numbered x1 (visible surface), x2, ... xd (the light). A path is stored by its random
// seed plus one reconnection vertex xk. To evaluate the path in another pixel we replay the random
// decisions up to y(k-1) and then connect straight to xk; everything after xk is reused as stored.
// The integrand F is written in primary sample space: BSDF / density at every sampled vertex.

#ifndef REJECT
#define REJECT return // the self-test records which rule rejected a shift
#endif

// Path length, reconnection vertex, lobes and light type. Packed into 13 bits.
struct PathInfo {
    uint d, k, lobeA, lobeB;
    bool nee, sky, valid;
}; // lobeA: lobe at x(k-1), lobeB: lobe at xk
const uint K_NONE = 15u;
uint packInfo(PathInfo i) {
    return i.d | (i.k << 4) | (uint(i.nee) << 8) | (i.lobeA << 9) | (i.lobeB << 10) | (uint(i.sky) << 11) |
           4096u;
}
PathInfo unpackInfo(uint i) {
    return PathInfo(i & 15u, (i >> 4) & 15u, (i >> 9) & 1u, (i >> 10) & 1u, (i & 256u) != 0, (i & 2048u) != 0,
                    (i & 4096u) != 0);
}

// A reservoir without a path.
Reservoir emptyReservoir() {
    Reservoir r;
    r.seed = 0;
    r.info = 0;
    r.W = 0;
    r.c = 0;
    r.rcId = NONE;
    r.rcPrim = 0;
    r.rcBary = 0;
    r.wk = 0;
    r.L = vec3(0);
    r.jac = 1;
    r.F = vec3(0);
    r.pdfL = 0;
    return r;
}

// Reconnection is allowed when both ray footprints are large compared with the primary one
// (Lin, Kettunen, Wyman 2026, eq. 5). g is the geometry term of the segment, p the sampling density.
float footprintLimit(Surf s1, vec3 v, float dist) {
    return F.footprint * dist * dist * 4 * PI / max(dot(s1.ng, v), .05);
}
bool wide(float p, float g, float limit) { return 1.0 >= limit * p * g; }
float lightCount(uint vertex) { return vertex == 1u ? float(F.lightCandidates) : 1.0; }

// A light sample after weighting against BSDF sampling.
struct NeeEval {
    vec3 f;
    float pTotal;
};
NeeEval evalNee(Surf s, vec3 v, vec3 l, float mpdf) { // per-lobe balance heuristic against BSDF sampling
    Bsdf b = evalBsdf(s, v, l);
    NeeEval r;
    r.f = b.f[0] * (mpdf / (mpdf + b.p[0])) + b.f[1] * (mpdf / (mpdf + b.p[1]));
    r.pTotal = b.p[0] + b.p[1];
    return r;
}

void consider(inout Reservoir r, inout float wsum, inout vec3 total, uint seed, inout uint draw,
              Reservoir cand, float weight) { // also sums the plain estimate used as reference
    if (!(weight > 0) || bad(weight)) return;
    total += cand.F * (weight / max(lum(cand.F), 1e-30));
    wsum += weight;
    if (rnd(seed, 64u + draw++, 7u).x * wsum < weight) { r = cand; }
}

// One path tree from x1. Every light connection along the way is a candidate for the reservoir.
// Returns the unresampled estimate (the sum of all contributions).
vec3 samplePaths(Surf s1, vec3 cam, uint seed, out Reservoir res) {
    res = emptyReservoir();
    float wsum = 0;
    vec3 total = vec3(0);
    uint draw = 0;
    Surf s = s1;
    vec3 v = cam - s1.p;
    float dist1 = length(v);
    v /= dist1;
    float limit = footprintLimit(s1, v, dist1);
    vec3 beta = vec3(1), betaR = vec3(1);
    float invQ = 1; // throughput, throughput after xk, inverse survival probability
    Reservoir rc = emptyReservoir();
    rc.seed = seed;
    uint k = K_NONE, lobeA = 0, lobeB = 0;
    float pPrev = 0, gFwd = 0, gBack = 0;
    bool fwd = false;
    uint prevLobe = 0;
    Hit here;
    here.inst = NONE;
    bool useNee = (F.flags & 256u) == 0;

    for (uint j = 1; j <= F.maxBounces; j++) {
        float m = lightCount(j);
        // ---- connect to a light
        if (useNee && (F.lightCount > 0 || F.skyProb > 0)) {
            LightPoint best;
            vec3 bestL, bestF;
            float bestPdf = 0, sub = 0, bestDist = 0, bestTotal = 0;
            uint n = j == 1u ? F.lightCandidates : 1u;
            for (uint i = 0; i < n; i++) {
                LightPoint q;
                sampleLight(rnd(seed, j, 1u + 2u * i), rnd(seed, j, 2u + 2u * i), q);
                vec3 l, Le;
                float dist, pdf;
                if (!lightFrom(q, s.p, l, dist, Le, pdf)) continue;
                NeeEval e = evalNee(s, v, l, m * pdf);
                vec3 f = e.f * Le / pdf;
                float w = lum(beta * f) / float(n);
                if (!(w > 0)) continue;
                sub += w;
                if (rnd(seed, 128u + i, j + 8u).x * sub < w) {
                    best = q;
                    bestL = l;
                    bestF = f;
                    bestPdf = pdf;
                    bestDist = dist;
                    bestTotal = e.pTotal;
                }
            }
            if (sub > 0) {
                vec3 T = best.sky ? visibility(offsetPoint(s.p, s.ng, bestL), bestL, bestDist)
                                  : visibilityBetween(s.p, s.ng, best.p,
                                                      dot(best.n, bestL) < 0 ? best.n : -best.n);
                if (maxc(T) > 0) {
                    Reservoir c = rc;
                    c.F = beta * bestF * T;
                    PathInfo pi = PathInfo(j + 1, k, lobeA, lobeB, true, best.sky, true);
                    if (k != K_NONE)
                        c.L = betaR * bestF * T;
                    else if (j >= 2u && fwd &&
                             wide(bestTotal, gBack, limit)) { // reconnect at xj, keep the light connection
                        pi.k = j;
                        pi.lobeA = prevLobe;
                        pi.lobeB = 0;
                        c.rcId = here.inst;
                        c.rcPrim = here.prim | (here.geom << 28);
                        c.rcBary = packUnorm2x16(here.bary);
                        c.wk = octEncode(bestL);
                        c.pdfL = m * bestPdf;
                        c.L = T * best.Le / bestPdf;
                        c.jac = pPrev * gFwd;
                    } else {
                        pi.k = j + 1;
                        c.rcId = best.sky ? NONE : best.id;
                        c.rcBary = packUnorm2x16(best.bary);
                        c.wk = best.sky ? octEncode(best.dir) : 0;
                        c.jac = 1;
                    }
                    c.info = packInfo(pi);
                    consider(res, wsum, total, seed, draw, c, lum(c.F) * sub / lum(beta * bestF) * invQ);
                }
            }
        }
        // ---- continue the path
        vec3 l;
        uint lobe = sampleBsdf(s, v, rnd(seed, j, 0u), l);
        l = octDecode(octEncode(l));
        Bsdf b = evalBsdf(s, v, l);
        float p = b.p[lobe];
        if (!(p > 0)) break;
        vec3 fac = b.f[lobe] / p;
        if (maxc(fac) <= 0) break;
        if (k != K_NONE)
            betaR *= fac;
        else if (j >= 2u && fwd && (lobe == 0u || wide(p, gBack, limit))) {
            k = j;
            lobeA = prevLobe;
            lobeB = lobe;
            rc.rcId = here.inst;
            rc.rcPrim = here.prim | (here.geom << 28);
            rc.rcBary = packUnorm2x16(here.bary);
            rc.wk = octEncode(l);
            rc.jac = pPrev * gFwd * p;
        }
        beta *= fac;
        Hit h;
        vec3 T;
        bool hit = trace(offsetPoint(s.p, s.ng, l), l, INF, h, T);
        beta *= T;
        if (k != K_NONE) betaR *= T;
        if (maxc(beta) <= 0) break;
        bool roughEnough = lobeRough(s, lobe) >= .2;
        vec3 Le = vec3(0);
        float pdfL = 0;
        Surf nx;
        uint id = NONE;
        float gf = 0;
        if (!hit) {
            Le = skyRadiance(l);
            pdfL = useNee ? m * skyPdf(l) * F.skyProb : 0;
        } else {
            nx = fetchSurface(h, l, SECONDARY_WIDTH, Le);
            gf = abs(dot(nx.ng, l)) / max(dot(nx.p - s.p, nx.p - s.p), 1e-12);
            if (isEmissive(h)) {
                id = lightIndex(h);
                LightPoint q;
                lightAt(id, h.bary, q);
                Le = q.oneSided && dot(q.n, l) >= 0 ? vec3(0) : q.Le;
                pdfL = useNee ? m * hitLightPdf(id, s.p, nx.p, nx.ng) : 0;
            }
        }
        if (!hit || id != NONE) { // the BSDF ray found a light
            if (maxc(Le) > 0) {
                float w = p / (p + pdfL);
                Reservoir c = rc;
                c.F = beta * Le * w;
                PathInfo pi = PathInfo(j + 1, k, lobeA, lobeB, false, !hit, true);
                if (k == j) {
                    c.L = T * Le;
                    c.pdfL = pdfL;
                } else if (k != K_NONE)
                    c.L = betaR * Le * w;
                else if (roughEnough && (!hit || wide(p, gf, limit))) {
                    pi.k = j + 1;
                    pi.lobeA = lobe;
                    c.rcId = id;
                    c.rcBary = hit ? packUnorm2x16(h.bary) : 0;
                    c.wk = octEncode(l);
                    c.jac = hit ? p * gf : p;
                }
                c.info = packInfo(pi);
                consider(res, wsum, total, seed, draw, c, lum(c.F) * invQ);
            }
            break;
        }
        // ---- roulette: outside the path parametrisation, so replayed paths never die from it
        if (j >= 2u) {
            float q = clamp(maxc(beta) * 1.2, .08, .95);
            if (rnd(seed, j, 63u).w >= q) break;
            invQ /= q;
        }
        gBack = abs(dot(s.ng, l)) / max(dot(nx.p - s.p, nx.p - s.p), 1e-12);
        gFwd = gf;
        pPrev = p;
        prevLobe = lobe;
        fwd = roughEnough && wide(p, gFwd, limit);
        here = h;
        v = -l;
        s = nx;
    }
    float t = lum(res.F);
    res.W = t > 0 ? wsum / t : 0;
    res.c = 1;
    res.seed = seed;
    return total;
}

// T(X): evaluate a stored path from another primary hit. J is the Jacobian, jac the new density to store.
void shiftPath(Reservoir r, Surf s1, vec3 cam, out vec3 Fy, out float J, out float jac) {
    Fy = vec3(0);
    J = 0;
    jac = 1;
    PathInfo pi = unpackInfo(r.info);
    if (!pi.valid || !(r.W > 0) || !s1.valid) REJECT;
    Surf s = s1;
    vec3 v = cam - s1.p;
    float dist1 = length(v);
    v /= dist1;
    float limit = footprintLimit(s1, v, dist1);
    vec3 beta = vec3(1);
    bool fwd = false;
    float gBack = 0;
    uint end = pi.k == K_NONE ? pi.d : pi.k, j = 1;
    for (; j + 2 <= end; j++) { // random replay
        vec3 l;
        uint lobe = sampleBsdf(s, v, rnd(r.seed, j, 0u), l);
        l = octDecode(octEncode(l));
        Bsdf b = evalBsdf(s, v, l);
        float p = b.p[lobe];
        if (!(p > 0)) REJECT;
        if (j >= 2u && fwd && (lobe == 0u || wide(p, gBack, limit)))
            REJECT; // this path would have reconnected earlier: not invertible
        Hit h;
        vec3 T, Le;
        if (!trace(offsetPoint(s.p, s.ng, l), l, INF, h, T) || isEmissive(h)) REJECT;
        beta *= b.f[lobe] / p * T;
        if (maxc(beta) <= 0) REJECT;
        Surf nx = fetchSurface(h, l, SECONDARY_WIDTH, Le);
        float d2 = max(dot(nx.p - s.p, nx.p - s.p), 1e-12);
        fwd = lobeRough(s, lobe) >= .2 && wide(p, abs(dot(nx.ng, l)) / d2, limit);
        gBack = abs(dot(s.ng, l)) / d2;
        v = -l;
        s = nx;
    }
    float m = lightCount(j);
    if (pi.k == K_NONE) { // no reconnection vertex: replay the last segment too
        vec3 l;
        uint lobe = sampleBsdf(s, v, rnd(r.seed, j, 0u), l);
        l = octDecode(octEncode(l));
        Bsdf b = evalBsdf(s, v, l);
        float p = b.p[lobe];
        if (!(p > 0)) REJECT;
        if (j >= 2u && fwd && (lobe == 0u || wide(p, gBack, limit))) REJECT;
        Hit h;
        vec3 T, Le;
        bool hit = trace(offsetPoint(s.p, s.ng, l), l, INF, h, T);
        if (hit == pi.sky) REJECT;
        float pdfL;
        bool rough = lobeRough(s, lobe) >= .2;
        if (!hit) {
            if (rough) REJECT;
            Le = skyRadiance(l);
            pdfL = m * skyPdf(l) * F.skyProb;
        } else {
            if (!isEmissive(h)) REJECT;
            Surf nx = fetchSurface(h, l, SECONDARY_WIDTH, Le);
            float g = abs(dot(nx.ng, l)) / max(dot(nx.p - s.p, nx.p - s.p), 1e-12);
            if (rough && wide(p, g, limit)) REJECT;
            uint id = lightIndex(h);
            LightPoint q;
            lightAt(id, h.bary, q);
            if (q.oneSided && dot(q.n, l) >= 0) REJECT;
            Le = q.Le;
            pdfL = m * hitLightPdf(id, s.p, nx.p, nx.ng);
        }
        Fy = beta * b.f[lobe] / p * T * Le * (p / (p + pdfL));
        J = 1;
        return;
    }
    if (pi.k == pi.d) { // the light itself is the reconnection vertex
        LightPoint q;
        if (pi.sky) {
            q.sky = true;
            q.dir = octDecode(r.wk);
            q.Le = skyRadiance(q.dir);
            q.pdfArea = skyPdf(q.dir) * F.skyProb;
            q.oneSided = false;
            q.p = vec3(0);
            q.n = vec3(0);
        } else
            lightAt(r.rcId, unpackUnorm2x16(r.rcBary), q);
        vec3 l, Le;
        float dist, pdf;
        if (!lightFrom(q, s.p, l, dist, Le, pdf)) REJECT;
        vec3 f;
        if (pi.nee) {
            NeeEval e = evalNee(s, v, l, m * pdf);
            if (j >= 2u && fwd && wide(e.pTotal, gBack, limit)) REJECT;
            f = e.f / pdf;
            J = 1;
        } else {
            Bsdf b = evalBsdf(s, v, l);
            float p = b.p[pi.lobeA];
            if (!(p > 0) || lobeRough(s, pi.lobeA) < .2) REJECT;
            if (j >= 2u && fwd && (pi.lobeA == 0u || wide(p, gBack, limit))) REJECT;
            float g = pi.sky ? 1.0 : abs(dot(q.n, l)) / (dist * dist);
            if (!pi.sky && !wide(p, g, limit)) REJECT;
            f = b.f[pi.lobeA] / p * (p / (p + m * pdf));
            jac = p * g;
            J = jac / r.jac;
        }
        if (maxc(f) <= 0) {
            J = 0;
            REJECT;
        }
        vec3 T = q.sky ? visibility(offsetPoint(s.p, s.ng, l), l, dist)
                       : visibilityBetween(s.p, s.ng, q.p, dot(q.n, l) < 0 ? q.n : -q.n);
        Fy = beta * f * T * Le;
        if (maxc(Fy) <= 0) {
            J = 0;
            REJECT;
        }
        return;
    }
    // ---- reconnect to a surface vertex
    Hit h;
    h.inst = r.rcId;
    h.prim = r.rcPrim & 0xFFFFFFFu;
    h.geom = r.rcPrim >> 28;
    h.bary = unpackUnorm2x16(r.rcBary);
    h.t = 0;
    vec3 Le;
    vec3 l = hitPosition(h) - s.p;
    float d2 = dot(l, l);
    if (d2 < 1e-10) REJECT;
    l /= sqrt(d2);
    Surf x = fetchSurface(h, l, SECONDARY_WIDTH, Le);
    Bsdf b = evalBsdf(s, v, l);
    float p = b.p[pi.lobeA];
    if (!(p > 0) || lobeRough(s, pi.lobeA) < .2) REJECT;
    if (j >= 2u && fwd && (pi.lobeA == 0u || wide(p, gBack, limit))) REJECT;
    float g = abs(dot(x.ng, l)) / d2, gb = abs(dot(s.ng, l)) / d2;
    if (!wide(p, g, limit)) REJECT;
    vec3 wk = octDecode(r.wk);
    Bsdf e = evalBsdf(x, -l, wk);
    vec3 f;
    float pk = 1;
    if (pi.nee && pi.d == pi.k + 1) {
        if (!wide(e.p[0] + e.p[1], gb, limit)) REJECT;
        f = e.f[0] * (r.pdfL / (r.pdfL + e.p[0])) + e.f[1] * (r.pdfL / (r.pdfL + e.p[1]));
    } else {
        pk = e.p[pi.lobeB];
        if (!(pk > 0) || (pi.lobeB != 0u && !wide(pk, gb, limit))) REJECT;
        f = e.f[pi.lobeB] / pk;
        if (pi.d == pi.k + 1) f *= pk / (pk + r.pdfL);
    }
    if (maxc(f) <= 0) REJECT;
    vec3 T = visibilityBetween(s.p, s.ng, x.p, x.ng);
    Fy = beta * b.f[pi.lobeA] / p * T * f * r.L;
    if (maxc(Fy) <= 0) REJECT;
    jac = p * g * pk;
    J = jac / r.jac;
}

bool similar(Surf a, Surf b, vec3 cam) { // symmetric, so both partners agree
    if (!a.valid || !b.valid) return false;
    float da = distance(a.p, cam), db = distance(b.p, cam);
    vec3 d = b.p - a.p;
    return dot(a.ns, b.ns) > .8 && abs(da - db) < .1 * min(da, db) &&
           max(abs(dot(d, a.ng)), abs(dot(d, b.ng))) < .02 * min(da, db) + .3 * length(d) * .5 &&
           abs(a.rough - b.rough) < .25;
}
