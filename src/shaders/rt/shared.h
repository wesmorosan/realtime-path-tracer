// Data shared by the C++ side and every GLSL pass of the ReSTIR renderer.
#ifndef RT_SHARED_H
#define RT_SHARED_H

#ifdef __cplusplus
#include <cstdint>
#ifndef GLM_FORCE_RADIANS
#define GLM_FORCE_RADIANS
#endif
#include <glm/glm.hpp>
namespace rt {
using uint = uint32_t;
using vec2 = glm::vec2;
using vec3 = glm::vec3;
using vec4 = glm::vec4;
using mat4 = glm::mat4;
using uvec2 = glm::uvec2;
using ivec2 = glm::ivec2;
using u64 = uint64_t;
#else
#define u64 uint64_t
#endif

// ---- scene ----------------------------------------------------------------------------------
struct Vertex {
    vec3 pos;
    uint nrm;
    vec2 uv;
}; // 24 bytes, normal is octahedral 2x16
struct Geom {
    uint vert, tri, light, cls;
}; // first light within the mesh; cls: 0 opaque, 1 cutout or glass, 2 emissive
struct Inst {
    vec4 row0, row1, row2;
    uint geom, light, pad0, pad1;
}; // object to world, first geometry, first light
struct Material {
    vec3 base;
    float cut; // tint, alpha cutoff
    vec3 emission;
    uint flags;                           // kilonits
    float rough0, rough1, metal0, metal1; // constant + factor * texture
    int texBase, texNrm, texRM;
    float nrmScale;
    vec3 trans;
    float spec; // glass color, dielectric specular level
};
struct Light {
    vec3 p;
    uint inst;
    vec3 e1;
    uint prim;
    vec3 e2;
    uint mat;
    vec3 pad;
    float pdfArea;
}; // one emissive triangle
struct Alias {
    float q;
    uint other;
};

#define MAT_GLASS 1u
#define MAT_CUTOUT 2u
#define MAT_EMIS_TEX 4u
#define MAT_ONE_SIDED 8u
#define MAT_GLOW_SHIFT 8 // the upper bits hold a texture index + 1: a glow that is seen but lights nothing

// ---- per pixel ------------------------------------------------------------------------------
struct Surface { // primary hit; everything reuse needs, 32 bytes
    vec3 pos;
    uint ng;
    uint ns, base, rms, flags; // base: rgb + metal, rms: roughness 16 + specular 8, flags: SURF_*
};
#define SURF_VALID 1u
#define SURF_GLASS 2u // seen through glass

struct Reservoir { // 64 bytes
    uint seed, info;
    float W, c;                    // random seed, packed path description, contribution weight, confidence
    uint rcId, rcPrim, rcBary, wk; // reconnection vertex (hit or light) and outgoing direction there
    vec3 L;
    float jac; // radiance arriving at that vertex / density of the base path
    vec3 F;
    float pdfL; // integrand at this pixel / light density of the final segment
};
struct Shifted {
    vec3 F;
    float J;
}; // integrand and Jacobian after shifting to a neighbor

// ---- per frame ------------------------------------------------------------------------------
struct Camera {
    vec3 pos;
    float pad0;
    vec3 r;
    float pad1;
    vec3 u;
    float pad2;
    vec3 f;
    float pad3;
    mat4 viewProj;
}; // r and u are scaled by tan(fov/2)

struct Frame {
    Camera cam, prev;
    u64 verts, tris, triMat, geoms, insts, mats, lights, alias, skyAlias;
    u64 surf, surfPrev, resInit, resTemp, resOut, resPrev, shifts, pairs, dup, stats;
    uvec2 size, outSize;
    vec2 jitter, prevJitter;
    uint index, seedFrame, lightCount, mode;
    float skyScale, skyProb, lightPower, exposure;
    vec3 skyTint;
    float fireflyClamp;
    uvec2 skySize, skyAliasSize;
    uint maxBounces, lightCandidates, spatialCount, historyValid;
    float cCap, cCapMin, dupAlpha, minRough;
    float footprint, lodBias, lampScale;
    uint flags;
    ivec2 pairOffset0, pairOffset1, pairOffset2;
    uint pairFlip, accum;
    float time, dt;
    uint envLights, debugView;
};
#define FLAG_TEMPORAL 1u
#define FLAG_SPATIAL 2u
#define FLAG_DUP_MAP 4u
#define FLAG_REFERENCE 8u   // plain path tracing, accumulated
#define FLAG_VEC_WEIGHT 16u // shade with color weights
#define FLAG_REFLECT 32u    // glass reflections
#define FLAG_ACCUM 64u      // average the raw output, for bias tests
#define FLAG_UPSCALE 128u
#define CHECK_TYPES 6   // self-test: kinds of path
#define CHECK_LINES 1024 // path.glsl must stay shorter than this
#define CHECK_SLOTS (16 + 2 * CHECK_LINES) // 16 counters + two histograms of the rejecting line

struct Push {
    ivec2 size;
    int a, b;
    float x, y, z, w;
}; // meaning depends on the pass

// ---- bindings -------------------------------------------------------------------------------
#define B_TLAS 0
#define B_FRAME 1
#define B_COLOR 2    // noisy radiance, rgba16f
#define B_DEPTH 3    // linear view depth, r32f
#define B_MOTION 4   // pixels, current to previous, rg16f
#define B_NORMAL 5   // world normal + roughness, rgba16f
#define B_DIFFUSE 6  // diffuse albedo, rgba8
#define B_SPECULAR 7 // specular albedo, rgba8
#define B_HITDIST 8  // reflection hit distance, r16f
#define B_EXTRA 9    // radiance that skips resampling (emission, glass reflections), rgba16f
#define B_TINT 10    // transmittance of glass in front of the surface, rgba8
#define B_OUTPUT 11  // denoised, upscaled radiance, rgba16f
#define B_ACCUM 12   // running average, rgba32f
#define B_HIST 13    // classic denoiser: 2 history + 2 filter images, then 2 for taa.comp at output size
#define B_BLOOM 14   // bloom chain
#define B_SKY 15
#define B_VIEWS 16 // the images above again, for filtered reads (VIEW_*)
#define B_FINAL 17 // display-ready image, rgba8
#define B_TEXTURES 18
#define BLOOM_LEVELS 6
#define VIEW_OUTPUT 0
#define VIEW_COLOR 1
#define VIEW_HIST 2
#define HIST_COUNT 6
#define VIEW_BLOOM 8
#define VIEW_MOTION 14
#define VIEW_NORMAL 15
#define VIEW_DIFFUSE 16
#define VIEW_SPECULAR 17
#define VIEW_DEPTH 18
#define VIEW_HITDIST 19
#define VIEW_COUNT 20

#ifdef __cplusplus
}
static_assert(sizeof(rt::Reservoir) == 64);
static_assert(sizeof(rt::Surface) == 32);
static_assert(sizeof(rt::Light) == 64);
static_assert(sizeof(rt::Inst) == 64);
static_assert(sizeof(rt::Vertex) == 24);
static_assert(sizeof(rt::Material) == 80);
#endif
#endif
