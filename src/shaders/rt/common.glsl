// Scene access, random numbers, materials and lights. Included by every tracing pass.
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_ray_query : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_control_flow_attributes : require
#include "shared.h"

const float PI = 3.14159265358979;
const float INF = 1e30;
#define NONE 0xFFFFFFFFu

layout(buffer_reference, scalar) readonly buffer Verts { Vertex v[]; };
layout(buffer_reference, scalar) readonly buffer Tris { uvec3 i[]; };
layout(buffer_reference, scalar) readonly buffer TriMat { uint16_t m[]; };
layout(buffer_reference, scalar) readonly buffer Geoms { Geom g[]; };
layout(buffer_reference, scalar) readonly buffer Insts { Inst i[]; };
layout(buffer_reference, scalar) readonly buffer Mats { Material m[]; };
layout(buffer_reference, scalar) readonly buffer Lights { Light l[]; };
layout(buffer_reference, scalar) readonly buffer AliasT { Alias a[]; };
layout(buffer_reference, scalar) readonly buffer SkyAlias { Alias a[]; };
layout(buffer_reference, scalar) buffer Surfaces { Surface s[]; };
layout(buffer_reference, scalar) buffer Reservoirs { Reservoir r[]; };
layout(buffer_reference, scalar) buffer Shifts { Shifted s[]; };
layout(buffer_reference, scalar) readonly buffer Pairs { i16vec2 d[]; };
layout(buffer_reference, scalar) buffer Floats { float f[]; };

layout(set = 0, binding = B_TLAS) uniform accelerationStructureEXT tlas;
layout(set = 0, binding = B_FRAME, scalar) uniform FrameBlock { Frame F; };
layout(set = 0, binding = B_COLOR, rgba16f) uniform image2D imgColor;
layout(set = 0, binding = B_DEPTH, r32f) uniform image2D imgDepth;
layout(set = 0, binding = B_MOTION, rg16f) uniform image2D imgMotion;
layout(set = 0, binding = B_NORMAL, rgba16f) uniform image2D imgNormal;
layout(set = 0, binding = B_DIFFUSE, rgba8) uniform image2D imgDiffuse;
layout(set = 0, binding = B_SPECULAR, rgba8) uniform image2D imgSpecular;
layout(set = 0, binding = B_HITDIST, r16f) uniform image2D imgHitDist;
layout(set = 0, binding = B_EXTRA, rgba16f) uniform image2D imgExtra;
layout(set = 0, binding = B_TINT, rgba8) uniform image2D imgTint;
layout(set = 0, binding = B_ACCUM, rgba32f) uniform image2D imgAccum;
layout(set = 0, binding = B_SKY) uniform sampler2D skyTex;
layout(set = 0, binding = B_TEXTURES) uniform sampler2D textures[];

// ------------------------------------------------------------------------------ small helpers
float sq(float x) { return x * x; }
float lum(vec3 c) { return dot(c, vec3(.2126, .7152, .0722)); }
float maxc(vec3 c) { return max(c.x, max(c.y, c.z)); }
bool bad(float x) { return isnan(x) || isinf(x); }
bool bad(vec3 v) { return any(isnan(v)) || any(isinf(v)); }
uint pix(ivec2 p) { return uint(p.y) * F.size.x + uint(p.x); }
bool inside(ivec2 p) { return all(greaterThanEqual(p, ivec2(0))) && all(lessThan(p, ivec2(F.size))); }

// Octahedral encoding of unit vectors in 2 x 16 bits.
vec3 octDecode(uint e) {
    vec2 f = max(vec2(int(e << 16) >> 16, int(e) >> 16) / 32767.0, -1.0);
    vec3 n = vec3(f, 1.0 - abs(f.x) - abs(f.y));
    float t = max(-n.z, 0.0);
    n.x += n.x >= 0 ? -t : t;
    n.y += n.y >= 0 ? -t : t;
    return normalize(n);
}
uint octEncode(vec3 n) {
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    vec2 p = n.z >= 0 ? n.xy : (1.0 - abs(n.yx)) * vec2(n.x >= 0 ? 1 : -1, n.y >= 0 ? 1 : -1);
    ivec2 q = ivec2(round(clamp(p, -1.0, 1.0) * 32767.0));
    return uint(q.x & 0xFFFF) | (uint(q.y) << 16);
}
// Random numbers are a pure function of (seed, vertex, slot). That is what makes a path replayable:
// the same seed gives the same decisions in another pixel.
uvec4 pcg4d(uvec4 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.w;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v.w += v.y * v.z;
    v ^= v >> 16u;
    v.x += v.y * v.w;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v.w += v.y * v.z;
    return v;
}

// Four random numbers that depend only on the arguments. Replaying a path needs nothing but its seed.
vec4 rnd(uint seed, uint vertex, uint slot) {
    return vec4(pcg4d(uvec4(seed, vertex, slot, 0x5bd1e995u)) >> 8) * (1.0 / 16777216.0);
}
void basis(vec3 n, out vec3 t, out vec3 b) {
    float s = n.z >= 0 ? 1.0 : -1.0, a = -1.0 / (s + n.z), c = n.x * n.y * a;
    t = vec3(1.0 + s * n.x * n.x * a, s * c, -s * n.x);
    b = vec3(c, s + n.y * n.y * a, -n.y);
}

// ------------------------------------------------------------------------------------ surfaces
struct Hit {
    uint inst, geom, prim;
    vec2 bary;
    float t;
};
struct Surf { // a point ready for shading
    vec3 p, ng, ns;
    vec3 diff, f0;
    float alpha, rough;
    uint mat;
    bool valid;
};
Material material(uint i) { return Mats(F.mats).m[i]; }

// Vertex indices and material of a triangle.
struct TriRef {
    uvec3 i;
    uint mat;
    uint vert;
};
TriRef triRef(uint inst, uint geom, uint prim) {
    Geom g = Geoms(F.geoms).g[Insts(F.insts).i[inst].geom + geom];
    TriRef r;
    r.i = Tris(F.tris).i[g.tri + prim] + g.vert;
    r.mat = uint(TriMat(F.triMat).m[g.tri + prim]);
    r.vert = g.vert;
    return r;
}

// Interpolated texture coordinates.
vec2 uvAt(TriRef r, vec2 b) {
    return Verts(F.verts).v[r.i.x].uv * (1 - b.x - b.y) + Verts(F.verts).v[r.i.y].uv * b.x +
           Verts(F.verts).v[r.i.z].uv * b.y;
}

// World position of a hit.
vec3 hitPosition(Hit h) {
    TriRef r = triRef(h.inst, h.geom, h.prim);
    Inst I = Insts(F.insts).i[h.inst];
    vec3 p = Verts(F.verts).v[r.i.x].pos * (1 - h.bary.x - h.bary.y) +
             Verts(F.verts).v[r.i.y].pos * h.bary.x + Verts(F.verts).v[r.i.z].pos * h.bary.y;
    return vec4(p, 1) * mat3x4(I.row0, I.row1, I.row2);
}
// coneWidth: footprint of the ray at the hit in metres. A fixed width is used for secondary vertices,
// so the same vertex always has the same material no matter which path reached it.
const float SECONDARY_WIDTH = .012;

// Reads geometry, textures and material at a hit. coneWidth selects the mip level.
Surf fetchSurface(Hit h, vec3 viewDir, float coneWidth, out vec3 emission) {
    Surf s;
    TriRef r = triRef(h.inst, h.geom, h.prim);
    Inst I = Insts(F.insts).i[h.inst];
    Vertex a = Verts(F.verts).v[r.i.x], b = Verts(F.verts).v[r.i.y], c = Verts(F.verts).v[r.i.z];
    vec3 w = vec3(1 - h.bary.x - h.bary.y, h.bary);
    mat3x4 M = mat3x4(I.row0, I.row1, I.row2);
    vec3 pa = vec4(a.pos, 1) * M, pb = vec4(b.pos, 1) * M, pc = vec4(c.pos, 1) * M;
    vec3 e1 = pb - pa, e2 = pc - pa, gn = cross(e1, e2);
    float area2 = length(gn);
    s.p = pa * w.x + pb * w.y + pc * w.z;
    s.ng = gn / max(area2, 1e-20);
    // normals transform with the cofactor matrix
    vec3 r0 = I.row0.xyz, r1 = I.row1.xyz, r2 = I.row2.xyz;
    vec3 c0 = cross(r1, r2), c1 = cross(r2, r0), c2 = cross(r0, r1);
    vec3 nl = octDecode(a.nrm) * w.x + octDecode(b.nrm) * w.y + octDecode(c.nrm) * w.z;
    s.ns = normalize(vec3(dot(c0, nl), dot(c1, nl), dot(c2, nl)));
    if (any(isnan(s.ns))) s.ns = s.ng;
    if (dot(s.ng, viewDir) > 0) s.ng = -s.ng; // both normals face the viewer
    if (dot(s.ns, s.ng) < 0) s.ns = -s.ns;
    Material m = material(r.mat);
    s.mat = r.mat;
    vec2 uv = a.uv * w.x + b.uv * w.y + c.uv * w.z;
    vec2 d1 = b.uv - a.uv, d2 = c.uv - a.uv;
    float uvArea = abs(d1.x * d2.y - d1.y * d2.x);
    float lod = .5 * log2(max(uvArea, 1e-12) / max(area2, 1e-12)) +
                log2(max(coneWidth / max(abs(dot(s.ng, viewDir)), .1), 1e-7));
    vec3 base = m.base;
    if (m.texBase >= 0) {
        ivec2 z = textureSize(textures[nonuniformEXT(m.texBase)], 0);
        base *=
            textureLod(textures[nonuniformEXT(m.texBase)], uv, lod + .5 * log2(float(z.x) * float(z.y))).rgb;
    }
    float rough = m.rough0, metal = m.metal0;
    if (m.texRM >= 0) {
        ivec2 z = textureSize(textures[nonuniformEXT(m.texRM)], 0);
        vec2 q =
            textureLod(textures[nonuniformEXT(m.texRM)], uv, lod + .5 * log2(float(z.x) * float(z.y))).rg;
        rough += m.rough1 * q.x;
        metal += m.metal1 * q.y;
    }
    if (m.texNrm >= 0 && uvArea > 1e-12) {
        ivec2 z = textureSize(textures[nonuniformEXT(m.texNrm)], 0);
        vec2 q =
            textureLod(textures[nonuniformEXT(m.texNrm)], uv, lod + .5 * log2(float(z.x) * float(z.y))).rg *
                2 -
            1;
        float len2 = min(dot(q, q), 1.0);
        q *= m.nrmScale;
        float nz = sqrt(max(1 - min(dot(q, q), .98), .02));
        float det = d1.x * d2.y - d1.y * d2.x;
        vec3 T = (e1 * d2.y - e2 * d1.y) / det, B = (e2 * d1.x - e1 * d2.x) / det;
        T = normalize(T - s.ns * dot(T, s.ns));
        B = normalize(B - s.ns * dot(B, s.ns));
        vec3 n = normalize(T * q.x + B * q.y + s.ns * nz);
        if (!any(isnan(n))) s.ns = n;
    }
    // keep the shading normal on the viewer's side, otherwise reflections vanish at grazing angles
    float nv = dot(s.ns, -viewDir);
    if (nv < .02) s.ns = normalize(s.ns - viewDir * (.02 - nv) * 1.02);
    s.rough = clamp(rough, F.minRough, 1.0);
    s.alpha = s.rough * s.rough;
    metal = clamp(metal, 0.0, 1.0);
    base = clamp(base, 0.0, .95);
    s.f0 = mix(vec3(.08 * m.spec), base, metal);
    s.diff = base * (1 - metal);
    emission = vec3(0);
    if (maxc(m.emission) > 0) {
        emission = m.emission * F.lampScale * ((m.flags & MAT_EMIS_TEX) != 0 ? base : vec3(1));
        uint glow = m.flags >> MAT_GLOW_SHIFT;
        if (glow != 0) {
            ivec2 z = textureSize(textures[nonuniformEXT(glow - 1)], 0);
            emission *= textureLod(textures[nonuniformEXT(glow - 1)], uv, lod + .5 * log2(float(z.x) * float(z.y))).rgb;
        }
    }
    s.valid = true;
    return s;
}

// Compact form of a surface for storage between passes.
Surface packSurface(Surf s, uint flags) {
    Surface o;
    o.pos = s.p;
    o.ng = octEncode(s.ng);
    o.ns = octEncode(s.ns);
    o.base = packUnorm4x8(vec4(sqrt(s.diff), 0));
    o.rms = packUnorm4x8(vec4(sqrt(s.f0), 0));
    o.flags = flags | SURF_VALID | (uint(s.rough * 65535.0 + .5) << 16);
    return o;
}
Surf unpackSurface(Surface o) {
    Surf s;
    s.p = o.pos;
    s.ng = octDecode(o.ng);
    s.ns = octDecode(o.ns);
    s.valid = (o.flags & SURF_VALID) != 0;
    s.mat = NONE;
    vec3 d = unpackUnorm4x8(o.base).rgb, f = unpackUnorm4x8(o.rms).rgb;
    s.diff = d * d;
    s.f0 = f * f;
    s.rough = max(float(o.flags >> 16) / 65535.0, 1e-3);
    s.alpha = s.rough * s.rough;
    return s;
}

// ------------------------------------------------------------------------------------- tracing
vec3 offsetPoint(vec3 p, vec3 n, vec3 d) {
    float e = 1e-4 + 3e-6 * maxc(abs(p));
    return p + n * (dot(n, d) >= 0 ? e : -e);
}
float schlick1(float f0, float c) { return f0 + (1 - f0) * pow(clamp(1 - c, 0.0, 1.0), 5.0); }

// Tint of a thin glass pane.
vec3 glassTransmittance(Material m, float cosI) { return sqrt(m.trans) * (1 - schlick1(.04, abs(cosI))); }

// Cutouts are resolved here; glass never stops a ray, it only tints it. Returns true when the candidate
// blocks.
bool candidate(rayQueryEXT q, vec3 dir, out vec3 tint) {
    uint inst = rayQueryGetIntersectionInstanceCustomIndexEXT(q, false),
         geom = rayQueryGetIntersectionGeometryIndexEXT(q, false),
         prim = rayQueryGetIntersectionPrimitiveIndexEXT(q, false);
    TriRef r = triRef(inst, geom, prim);
    Material m = material(r.mat);
    tint = vec3(1);
    if ((m.flags & MAT_GLASS) != 0) {
        vec3 a = Verts(F.verts).v[r.i.x].pos, b = Verts(F.verts).v[r.i.y].pos,
             c = Verts(F.verts).v[r.i.z].pos;
        vec3 n = normalize(cross(b - a, c - a)),
             d = normalize(rayQueryGetIntersectionObjectRayDirectionEXT(q, false));
        tint = glassTransmittance(m, dot(n, d));
        return false;
    }
    if ((m.flags & MAT_CUTOUT) == 0 || m.texBase < 0) return true;
    return textureLod(textures[nonuniformEXT(m.texBase)],
                      uvAt(r, rayQueryGetIntersectionBarycentricsEXT(q, false)), 1.0)
               .a >= m.cut;
}

// First glass pane along a ray.
struct Glass {
    float t;
    vec3 n;
    vec3 tint;
};
// Closest non-glass hit. tint collects the glass crossed on the way; first describes the nearest pane.
bool trace(vec3 o, vec3 d, float tmax, out Hit h, out vec3 tint, out Glass first) {
    const int N = 6;
    float gt[N];
    vec3 gc[N];
    int n = 0;
    first.t = INF;
    first.tint = vec3(1);
    first.n = vec3(0, 1, 0);
    rayQueryEXT q;
    rayQueryInitializeEXT(q, tlas, gl_RayFlagsNoneEXT, 0xFF, o, 0, d, tmax);
    while (rayQueryProceedEXT(q)) {
        if (rayQueryGetIntersectionTypeEXT(q, false) != gl_RayQueryCandidateIntersectionTriangleEXT) continue;
        vec3 c;
        if (candidate(q, d, c))
            rayQueryConfirmIntersectionEXT(q);
        else if (c.x < 1) {
            float t = rayQueryGetIntersectionTEXT(q, false);
            if (n < N) {
                gt[n] = t;
                gc[n] = c;
                n++;
            }
            if (t < first.t) {
                first.t = t;
                first.tint = c;
                uint i = rayQueryGetIntersectionInstanceCustomIndexEXT(q, false),
                     g = rayQueryGetIntersectionGeometryIndexEXT(q, false),
                     pr = rayQueryGetIntersectionPrimitiveIndexEXT(q, false);
                TriRef r = triRef(i, g, pr);
                mat4x3 M = rayQueryGetIntersectionObjectToWorldEXT(q, false);
                vec3 a = Verts(F.verts).v[r.i.x].pos;
                first.n = normalize(cross(mat3(M) * (Verts(F.verts).v[r.i.y].pos - a),
                                          mat3(M) * (Verts(F.verts).v[r.i.z].pos - a)));
                if (dot(first.n, d) > 0) first.n = -first.n;
            }
        }
    }
    bool hit = rayQueryGetIntersectionTypeEXT(q, true) == gl_RayQueryCommittedIntersectionTriangleEXT;
    h.t = tmax;
    tint = vec3(1);
    if (hit) {
        h.inst = rayQueryGetIntersectionInstanceCustomIndexEXT(q, true);
        h.geom = rayQueryGetIntersectionGeometryIndexEXT(q, true);
        h.prim = rayQueryGetIntersectionPrimitiveIndexEXT(q, true);
        h.bary = unpackUnorm2x16(packUnorm2x16(rayQueryGetIntersectionBarycentricsEXT(q, true)));
        h.t = rayQueryGetIntersectionTEXT(q, true);
    }
    for (int i = 0; i < n; i++)
        if (gt[i] < h.t) tint *= gc[i];
    if (first.t > h.t) first.t = INF;
    return hit;
}
bool trace(vec3 o, vec3 d, float tmax, out Hit h, out vec3 tint) {
    Glass g;
    return trace(o, d, tmax, h, tint, g);
}
// Transmittance along a segment: 0 when blocked.
vec3 visibility(vec3 o, vec3 d, float dist) {
    vec3 T = vec3(1);
    rayQueryEXT q;
    rayQueryInitializeEXT(q, tlas, gl_RayFlagsTerminateOnFirstHitEXT, 0xFF, o, 0, d, dist);
    while (rayQueryProceedEXT(q)) {
        if (rayQueryGetIntersectionTypeEXT(q, false) != gl_RayQueryCandidateIntersectionTriangleEXT) continue;
        vec3 c;
        if (candidate(q, d, c))
            rayQueryConfirmIntersectionEXT(q);
        else
            T *= c;
    }
    return rayQueryGetIntersectionTypeEXT(q, true) == gl_RayQueryCommittedIntersectionNoneEXT ? T : vec3(0);
}

// Tint of the straight line between two points, zero when it is blocked.
vec3 visibilityBetween(vec3 p, vec3 np, vec3 q, vec3 nq) {
    vec3 a = offsetPoint(p, np, q - p), b = offsetPoint(q, nq, p - q), d = b - a;
    float l = length(d);
    return visibility(a, d / l, l * (1 - 1e-5));
}

// ----------------------------------------------------------------------------------------- BSDF
// Two lobes: 0 = Lambert under a Fresnel layer, 1 = GGX with height-correlated masking.
vec3 fresnel(vec3 f0, float c) { return f0 + (1 - f0) * pow(clamp(1 - c, 0.0, 1.0), 5.0); }

// Probability of choosing the specular lobe.
float specProb(Surf s, float nv) {
    float a = lum(fresnel(s.f0, nv)), b = lum(s.diff) * (1 - a);
    if (b < 1e-4) return 1.0;
    return clamp(a / (a + b), .1, .9);
}

// Diffuse lobe, reduced where the specular lobe reflects more.
vec3 evalDiffuse(Surf s, float nl, float nv) {
    float f = lum(s.f0);
    return s.diff / PI * (1 - schlick1(f, nl)) * (1 - schlick1(f, nv)) * (1.05 / max(1 - f, .05)) * nl;
}
float ggxD(float nh2, vec3 hxn, float a2) {
    float d = nh2 * a2 + dot(hxn, hxn);
    return a2 / (PI * d * d);
} // cross product form keeps precision near the peak
float lambda(float c, float a2) { return .5 * (sqrt(1 + a2 * max(1 - c * c, 0.0) / max(c * c, 1e-8)) - 1); }

// GGX lobe and its sampling density.
vec3 evalSpecular(Surf s, vec3 v, vec3 l, float nl, float nv, out float pdf) {
    vec3 h = normalize(v + l);
    float nh = dot(s.ns, h), vh = max(dot(v, h), 0.0), a2 = s.alpha * s.alpha;
    if (nh <= 0) {
        pdf = 0;
        return vec3(0);
    }
    float D = ggxD(nh * nh, cross(s.ns, h), a2), Lv = lambda(nv, a2), Ll = lambda(nl, a2);
    pdf = D / ((1 + Lv) * 4 * nv);
    return fresnel(s.f0, vh) * D / ((1 + Lv + Ll) * 4 * nv); // cosine already cancelled
}
// value * cosine and density (including the lobe's selection probability) for each lobe
struct Bsdf {
    vec3 f[2];
    float p[2];
};

// Evaluates both lobes separately, because a path remembers which one it used.
Bsdf evalBsdf(Surf s, vec3 v, vec3 l) {
    Bsdf b;
    b.f[0] = b.f[1] = vec3(0);
    b.p[0] = b.p[1] = 0;
    float nl = dot(s.ns, l), nv = max(dot(s.ns, v), 1e-4);
    if (nl <= 0 || dot(s.ng, l) <= 0) return b;
    float ps = specProb(s, nv);
    if (ps < 1) {
        b.f[0] = evalDiffuse(s, nl, nv);
        b.p[0] = (1 - ps) * nl / PI;
    }
    b.f[1] = evalSpecular(s, v, l, nl, nv, b.p[1]);
    b.p[1] *= ps;
    return b;
}

// Samples a direction and returns the lobe: 0 for diffuse, 1 for specular.
uint sampleBsdf(Surf s, vec3 v, vec4 u, out vec3 l) {
    float nv = max(dot(s.ns, v), 1e-4);
    uint lobe = u.x < specProb(s, nv) ? 1u : 0u;
    vec3 t, b;
    basis(s.ns, t, b);
    if (lobe == 0u) {
        float r = sqrt(u.y), p = 2 * PI * u.z;
        l = normalize(t * r * cos(p) + b * r * sin(p) + s.ns * sqrt(max(1 - u.y, 0.0)));
        return lobe;
    }
    vec3 w = normalize(vec3(s.alpha * dot(t, v), s.alpha * dot(b, v), nv));
    float p = 2 * PI * u.y, z = (1 - u.z) * (1 + w.z) - w.z,
          r = sqrt(clamp(1 - z * z, 0.0, 1.0)); // spherical cap VNDF
    vec3 c = vec3(r * cos(p), r * sin(p), z) + w, h = normalize(vec3(c.xy * s.alpha, max(c.z, 0.0)));
    l = reflect(-v, normalize(t * h.x + b * h.y + s.ns * h.z));
    return lobe;
}
float lobeRough(Surf s, uint lobe) { return lobe == 0u ? 1.0 : s.rough; }

// ---------------------------------------------------------------------------------------- lights
vec2 dirToUv(vec3 d) { return vec2(atan(d.z, d.x) / (2 * PI) + .5, acos(clamp(d.y, -1.0, 1.0)) / PI); }
vec3 uvToDir(vec2 u) {
    float p = (u.x - .5) * 2 * PI, t = u.y * PI;
    return vec3(sin(t) * cos(p), cos(t), sin(t) * sin(p));
}
vec3 skyRadiance(vec3 d) { return textureLod(skyTex, dirToUv(d), 0.0).rgb * F.skyTint * F.skyScale; }
float skyPdf(vec3 d) { // solid angle density of the sky sampler, without the choice between sky and lamps
    vec2 u = dirToUv(d);
    uvec2 c = min(uvec2(u * vec2(F.skyAliasSize)), F.skyAliasSize - 1);
    float p = SkyAlias(F.skyAlias).a[F.skyAliasSize.x * F.skyAliasSize.y + c.y * F.skyAliasSize.x + c.x].q;
    return p * float(F.skyAliasSize.x * F.skyAliasSize.y) / (2 * PI * PI * max(sin(u.y * PI), 1e-4));
}
struct LightPoint {
    bool sky;
    uint id;
    vec2 bary;
    vec3 p, n;
    vec3 Le;
    float pdfArea;
    vec3 dir;
    bool oneSided;
};
void lightAt(uint id, vec2 b, out LightPoint q) {
    Light l = Lights(F.lights).l[id];
    q.sky = false;
    q.id = id;
    q.bary = b;
    q.p = l.p + l.e1 * b.x + l.e2 * b.y;
    q.n = normalize(cross(l.e1, l.e2));
    q.pdfArea = l.pdfArea * (1 - F.skyProb);
    Material m = material(l.mat);
    q.oneSided = (m.flags & MAT_ONE_SIDED) != 0;
    q.Le = m.emission * F.lampScale;
    if ((m.flags & MAT_EMIS_TEX) != 0)
        q.Le *= clamp(textureLod(textures[nonuniformEXT(m.texBase)],
                                 uvAt(triRef(l.inst, l.prim >> 28, l.prim & 0xFFFFFFFu), b), 3.0)
                              .rgb *
                          m.base,
                      0.0, .95);
}
void sampleLight(vec4 u, vec4 u2, out LightPoint q) {
    if (u.x < F.skyProb) {
        uint n = F.skyAliasSize.x * F.skyAliasSize.y;
        float x = u.y * float(n);
        uint i = min(uint(x), n - 1);
        Alias a = SkyAlias(F.skyAlias).a[i];
        if (u.z >= a.q) i = a.other;
        vec2 uv = (vec2(i % F.skyAliasSize.x, i / F.skyAliasSize.x) + u2.xy) / vec2(F.skyAliasSize);
        q.sky = true;
        q.id = NONE;
        q.dir = uvToDir(uv);
        q.Le = skyRadiance(q.dir);
        q.pdfArea = skyPdf(q.dir) * F.skyProb;
        q.bary = vec2(0);
        q.oneSided = false;
        return;
    }
    float x = u.y * float(F.lightCount);
    uint i = min(uint(x), F.lightCount - 1);
    Alias a = AliasT(F.alias).a[i];
    if (u.z >= a.q) i = a.other;
    float r = sqrt(u2.x);
    lightAt(i, vec2(1 - r, u2.y * r), q);
}
// Direction, distance, emitted radiance and solid angle density of a light point seen from p.
bool lightFrom(LightPoint q, vec3 p, out vec3 l, out float dist, out vec3 Le, out float pdf) {
    if (q.sky) {
        l = q.dir;
        dist = 2e4;
        Le = q.Le;
        pdf = q.pdfArea;
        return pdf > 0;
    }
    vec3 d = q.p - p;
    float d2 = dot(d, d);
    dist = sqrt(d2);
    l = d / dist;
    float c = -dot(q.n, l);
    if (q.oneSided && c <= 0) return false;
    c = abs(c);
    if (c < 1e-5 || d2 < 1e-8) return false;
    Le = q.Le;
    pdf = q.pdfArea * d2 / c;
    return true;
}
// Same density for a light that a BSDF ray happened to hit.
float hitLightPdf(uint id, vec3 p, vec3 q, vec3 ng) {
    vec3 d = q - p;
    float d2 = dot(d, d), c = abs(dot(ng, d)) / sqrt(d2);
    return c > 1e-6 ? Lights(F.lights).l[id].pdfArea * (1 - F.skyProb) * d2 / c : 0;
}
bool isEmissive(Hit h) { return Geoms(F.geoms).g[Insts(F.insts).i[h.inst].geom + h.geom].cls == 2u; }
uint lightIndex(Hit h) {
    Inst i = Insts(F.insts).i[h.inst];
    return i.light + Geoms(F.geoms).g[i.geom + h.geom].light + h.prim;
}
