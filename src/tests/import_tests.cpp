// Tests of the scene importer. They write small files with known contents and check what comes out of them.
// No graphics card needed. Build and run: tests\run_import_tests.bat
//   import_tests                 all tests
//   import_tests [--blender] <file|folder>..   reads real files, prints one line for each, and checks that the
//                                result is sound. Without --blender, files that need Blender are errors
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#include "../rt/blender.h"
#include "../rt/framing.h"
#include "../rt/import_textures.h"
#include <glm/gtc/packing.hpp>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>

namespace rt {
void fail(const std::string& what) { throw std::runtime_error(what); }
} // namespace rt
using namespace rt;
namespace fs = std::filesystem;
using glm::vec2;
using glm::vec3;

static int checks = 0, failures = 0;
#define CHECK(x) report(bool(x), #x, __LINE__, "")
#define NEAR(a, b, e) report(std::abs(double(a) - double(b)) <= (e), #a " == " #b, __LINE__, " (is " + std::to_string(double(a)) + ")")
static void report(bool ok, const char* what, int line, const std::string& more) {
    checks++;
    if (ok) return;
    failures++;
    printf("  FAILED line %d: %s%s\n", line, what, more.c_str());
}

static fs::path folder;
static std::string write(const std::string& name, const std::string& bytes) {
    fs::path p = folder / fs::u8path(name);
    fs::create_directories(p.parent_path());
    std::ofstream(p, std::ios::binary) << bytes;
    return p.u8string();
}

// ------------------------------------------------------------------------------- a picture file
static std::string bmp(int w, int h, const std::function<glm::u8vec4(int, int)>& color) { // 32 bits, top row first
    std::string s(54, 0);
    auto put = [&](size_t at, int v) { memcpy(&s[at], &v, 4); };
    s[0] = 'B';
    s[1] = 'M';
    put(2, 54 + w * h * 4);
    put(10, 54);
    put(14, 40);
    put(18, w);
    put(22, -h);
    s[26] = 1;
    s[28] = 32;
    put(34, w * h * 4);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            glm::u8vec4 c = color(x, y);
            for (uint8_t b : {c.b, c.g, c.r, c.a}) s += char(b);
        }
    return s;
}
static std::string tga(int w, int h, const std::function<glm::u8vec4(int, int)>& color) { // keeps alpha
    std::string s(18, 0);
    s[2] = 2;
    s[12] = char(w & 255);
    s[13] = char(w >> 8);
    s[14] = char(h & 255);
    s[15] = char(h >> 8);
    s[16] = 32;
    s[17] = 0x28;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            glm::u8vec4 c = color(x, y);
            for (uint8_t b : {c.b, c.g, c.r, c.a}) s += char(b);
        }
    return s;
}

// ---------------------------------------------------------------------------------- glTF writer
struct Shape {
    std::vector<vec3> pos, nrm;
    std::vector<vec2> uv;
    std::vector<glm::vec4> color;
    std::vector<uint32_t> index;
    void quad(vec3 o, vec3 a, vec3 b) { // faces along a x b
        uint32_t n = uint32_t(pos.size());
        for (vec3 p : {o, o + a, o + a + b, o + b}) pos.push_back(p), nrm.push_back(glm::normalize(glm::cross(a, b)));
        for (vec2 t : {vec2(0, 1), vec2(1, 1), vec2(1, 0), vec2(0, 0)}) uv.push_back(t);
        for (uint32_t i : {0, 1, 2, 0, 2, 3}) index.push_back(n + i);
    }
    static Shape box(vec3 lo, vec3 hi, bool inward = false, bool window = false) {
        Shape s;
        vec3 d = hi - lo, x(d.x, 0, 0), y(0, d.y, 0), z(0, 0, d.z);
        auto q = [&](vec3 o, vec3 a, vec3 b) { inward ? s.quad(o, b, a) : s.quad(o, a, b); };
        q(lo, y, x);
        if (window) { // the +Z wall has a hole in the middle
            vec3 o = lo + z;
            q(o, x, y * .35f);
            q(o + y * .75f, x, y * .25f);
            q(o + y * .35f, x * .3f, y * .4f);
            q(o + y * .35f + x * .7f, x * .3f, y * .4f);
        } else
            q(lo + z, x, y);
        q(lo, x, z);
        q(lo + y, z, x);
        q(lo, z, y);
        q(lo + x, y, z);
        return s;
    }
};
struct Gltf {
    std::string bytes, views, accessors, meshes, nodes, scene, extra;
    int views_ = 0, accessors_ = 0, meshes_ = 0, nodes_ = 0;
    static void add(std::string& list, const std::string& s) { list += (list.empty() ? "" : ",") + s; }
    int accessor(const void* p, size_t size, size_t count, int type, const char* kind, const std::string& more = "") {
        while (bytes.size() % 4) bytes += '\0';
        add(views, "{\"buffer\":0,\"byteOffset\":" + std::to_string(bytes.size()) + ",\"byteLength\":" + std::to_string(size) + "}");
        bytes.append(static_cast<const char*>(p), size);
        add(accessors, "{\"bufferView\":" + std::to_string(views_++) + ",\"componentType\":" + std::to_string(type) +
                           ",\"count\":" + std::to_string(count) + ",\"type\":\"" + kind + "\"" + more + "}");
        return accessors_++;
    }
    int mesh(const Shape& s, int material = -1, bool normals = true, bool uvs = true) {
        vec3 lo(1e30f), hi(-1e30f);
        for (vec3 p : s.pos) lo = glm::min(lo, p), hi = glm::max(hi, p);
        auto list = [](vec3 v) { return "[" + std::to_string(v.x) + "," + std::to_string(v.y) + "," + std::to_string(v.z) + "]"; };
        std::string a = "\"POSITION\":" + std::to_string(accessor(s.pos.data(), s.pos.size() * 12, s.pos.size(), 5126, "VEC3",
                                                                  ",\"min\":" + list(lo) + ",\"max\":" + list(hi)));
        if (normals) a += ",\"NORMAL\":" + std::to_string(accessor(s.nrm.data(), s.nrm.size() * 12, s.nrm.size(), 5126, "VEC3"));
        if (uvs) a += ",\"TEXCOORD_0\":" + std::to_string(accessor(s.uv.data(), s.uv.size() * 8, s.uv.size(), 5126, "VEC2"));
        if (!s.color.empty())
            a += ",\"COLOR_0\":" + std::to_string(accessor(s.color.data(), s.color.size() * 16, s.color.size(), 5126, "VEC4"));
        int i = accessor(s.index.data(), s.index.size() * 4, s.index.size(), 5125, "SCALAR");
        add(meshes, "{\"primitives\":[{\"attributes\":{" + a + "},\"indices\":" + std::to_string(i) +
                        (material >= 0 ? ",\"material\":" + std::to_string(material) : "") + "}]}");
        return meshes_++;
    }
    void node(const std::string& s) {
        add(nodes, "{" + s + "}");
        add(scene, std::to_string(nodes_++));
    }
    std::string glb() const {
        std::string j = "{\"asset\":{\"version\":\"2.0\"},\"scene\":0,\"scenes\":[{\"nodes\":[" + scene + "]}],\"nodes\":[" + nodes +
                        "],\"meshes\":[" + meshes + "],\"accessors\":[" + accessors + "],\"bufferViews\":[" + views +
                        "],\"buffers\":[{\"byteLength\":" + std::to_string((bytes.size() + 3) / 4 * 4) + "}]" + extra + "}";
        std::string b = bytes;
        while (j.size() % 4) j += ' ';
        while (b.size() % 4) b += '\0';
        auto u = [](uint32_t v) { return std::string(reinterpret_cast<char*>(&v), 4); };
        return "glTF" + u(2) + u(uint32_t(28 + j.size() + b.size())) + u(uint32_t(j.size())) + "JSON" + j +
               u(uint32_t(b.size())) + std::string("BIN\0", 4) + b;
    }
};

// ------------------------------------------------------------------------------- looking at results
static vec3 place(const SceneData::Instance& i, vec3 p) {
    return {i.m[0] * p.x + i.m[1] * p.y + i.m[2] * p.z + i.m[3], i.m[4] * p.x + i.m[5] * p.y + i.m[6] * p.z + i.m[7],
            i.m[8] * p.x + i.m[9] * p.y + i.m[10] * p.z + i.m[11]};
}
struct Tri {
    vec3 p[3];
    vec2 uv[3];
    const Material* m;
    uint32_t cls;
    float area() const { return glm::length(glm::cross(p[1] - p[0], p[2] - p[0])) / 2; }
};
static std::vector<Tri> triangles(const SceneData& d) {
    std::vector<Tri> out;
    for (auto& i : d.instances)
        for (uint32_t k = 0; k < d.meshes[i.mesh].count; k++) {
            auto& g = d.geoms[d.meshes[i.mesh].first + k];
            for (uint32_t t = 0; t < g.triCount; t++) {
                Tri x;
                for (int c = 0; c < 3; c++) {
                    const Vertex& v = d.verts[g.vert + d.indices[3 * size_t(g.tri + t) + c]];
                    x.p[c] = place(i, v.pos);
                    x.uv[c] = v.uv;
                }
                x.m = &d.materials[d.triMat[g.tri + t]];
                x.cls = g.cls;
                out.push_back(x);
            }
        }
    return out;
}
static vec3 size(const SceneData& d) {
    vec3 lo(1e30f), hi(-1e30f);
    for (auto& t : triangles(d))
        for (vec3 p : t.p) lo = glm::min(lo, p), hi = glm::max(hi, p);
    return hi - lo;
}
static double flux(const SceneData& d) { // kilolumens
    double f = 0;
    for (auto& t : triangles(d))
        if (t.cls == 2)
            f += t.area() * 3.14159265 * glm::dot(t.m->emission, vec3(.2126f, .7152f, .0722f)) * (t.m->flags & MAT_ONE_SIDED ? 1 : 2);
    return f;
}
static bool notes(const SceneData& d, const std::string& s) {
    for (auto& n : d.notes)
        if (n.find(s) != std::string::npos) return true;
    return false;
}
// Everything the renderer relies on without checking
static std::string unsound(const SceneData& d) {
    if (!d.vertCount || !d.triCount || d.instances.empty()) return "empty";
    if (d.cameras.empty()) return "no camera";
    if (!d.sky) return "no sky";
    for (size_t v = 0; v < d.vertCount; v++)
        if (!std::isfinite(d.verts[v].pos.x + d.verts[v].pos.y + d.verts[v].pos.z + d.verts[v].uv.x + d.verts[v].uv.y)) return "vertex is not finite";
    size_t sum = 0;
    for (auto& g : d.geoms) {
        sum += g.triCount;
        if (g.cls > 2 || !g.triCount || g.tri + size_t(g.triCount) > d.triCount || g.vert + size_t(g.vertCount) > d.vertCount) return "bad geometry range";
        for (size_t i = 3 * size_t(g.tri); i < 3 * (size_t(g.tri) + g.triCount); i++)
            if (d.indices[i] >= g.vertCount) return "index out of range";
        for (size_t t = g.tri; t < size_t(g.tri) + g.triCount; t++) {
            if (d.triMat[t] >= d.materials.size()) return "material out of range";
            const Material& m = d.materials[d.triMat[t]];
            bool glows = m.emission.x + m.emission.y + m.emission.z > 0;
            if (g.cls == 2 && !glows) return "lamp without light";
            if (g.cls != 1 && (m.flags & (MAT_GLASS | MAT_CUTOUT)) && g.cls != 2) return "glass in the opaque part";
        }
    }
    if (sum != d.triCount) return "triangles in no geometry";
    for (auto& m : d.meshes)
        if (!m.count || m.count > 3 || m.first + size_t(m.count) > d.geoms.size()) return "bad mesh";
    for (auto& i : d.instances) {
        if (i.mesh >= d.meshes.size()) return "bad instance";
        for (float x : i.m)
            if (!std::isfinite(x)) return "instance is not finite";
    }
    for (auto& m : d.materials) {
        for (int t : {m.texBase, m.texNrm, m.texRM, int(m.flags >> MAT_GLOW_SHIFT) - 1})
            if (t >= int(d.textures.size())) return "texture out of range";
        for (float x : {m.base.x, m.base.y, m.base.z, m.rough0, m.metal0, m.rough1, m.metal1, m.emission.x, m.emission.y, m.emission.z, m.spec, m.cut, m.nrmScale})
            if (!std::isfinite(x)) return "material is not finite";
        if (m.rough0 + m.rough1 < 0 || m.rough0 + m.rough1 > 1.001f) return "roughness out of range";
    }
    for (auto& t : d.textures) {
        size_t n = 0;
        for (uint32_t m = 0; m < t.mips; m++) {
            size_t w = std::max(1u, t.width >> m), h = std::max(1u, t.height >> m);
            n += t.format == VK_FORMAT_R8G8B8A8_SRGB ? w * h * 4 : (w + 3) / 4 * ((h + 3) / 4) * 16;
        }
        if (n > t.size) return "texture data too short";
    }
    for (auto& c : d.cameras)
        if (!std::isfinite(c.eye.x + c.eye.y + c.eye.z) || !(glm::length(c.dir) > .5f) || !(c.tanHalfHeight > 0)) return "bad camera";
    return "";
}
static SceneData open(const std::string& path, ImportOptions o = {}) {
    SceneData d = importScene(path, o);
    std::string why = unsound(d);
    report(why.empty(), "sound scene", 0, " " + path + ": " + why);
    return d;
}
static std::string errorOf(const std::string& path) {
    ImportOptions o;
    o.blender = "none"; // starting it takes seconds, and it cannot save these files either
    try {
        importScene(path, o);
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

// ------------------------------------------------------------------------------------------ tests
static std::string cubeObj(float s, const std::string& head = "") {
    std::string o = head;
    for (int i = 0; i < 8; i++)
        o += "v " + std::to_string(i & 1 ? s : 0) + " " + std::to_string(i & 2 ? s : 0) + " " + std::to_string(i & 4 ? s : 0) + "\n";
    return o + "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n"
               "f 1/1 3/2 4/3 2/4\nf 5/1 6/2 8/3 7/4\nf 1/1 2/2 6/3 5/4\nf 3/1 7/2 8/3 4/4\nf 1/1 5/2 7/3 3/4\nf 2/1 4/2 8/3 6/4\n";
}
static void units() {
    NEAR(size(open(write("m.obj", cubeObj(1.8f)))).y, 1.8, 1e-4);
    NEAR(size(open(write("cm.obj", cubeObj(400)))).y, 4, 1e-3);
    NEAR(size(open(write("mm.obj", cubeObj(30000)))).y, 30, 1e-2);
    ImportOptions o;
    o.scale = 2.5f;
    NEAR(size(open(write("scaled.obj", cubeObj(2)), o)).x, 5, 1e-3);
    CHECK(notes(open(write("m2.obj", cubeObj(2))), "does not state its unit"));
    Gltf g; // glTF is in meters, however large
    g.mesh(Shape::box({0, 0, 0}, {900, 300, 900}));
    g.node("\"mesh\":0");
    SceneData d = open(write("big.glb", g.glb()));
    NEAR(size(d).x, 900, 1e-2);
    CHECK(!notes(d, "unit"));
    // STL is in millimeters with Z up: 40 x 40 x 20 mm
    std::string s = "solid x\n";
    Shape b = Shape::box({0, 0, 0}, {40, 40, 20});
    for (size_t i = 0; i < b.index.size(); i += 3) {
        s += "facet normal 0 0 0\nouter loop\n";
        for (int k = 0; k < 3; k++) {
            vec3 p = b.pos[b.index[i + k]];
            s += "vertex " + std::to_string(p.x) + " " + std::to_string(p.y) + " " + std::to_string(p.z) + "\n";
        }
        s += "endloop\nendfacet\n";
    }
    std::string stl = write("part.stl", s + "endsolid x\n");
    vec3 e = size(open(stl));
    NEAR(e.x, .04, 1e-5);
    NEAR(e.y, .02, 1e-5);
    ImportOptions up;
    up.up = 1;
    NEAR(size(open(stl, up)).z, .02, 1e-5);
}

static void mesh() {
    // The importer merges the corners of a cube into 4 per side, and the winding stays
    SceneData d = open(write("weld.obj", cubeObj(1)));
    CHECK(d.triCount == 12);
    CHECK(d.vertCount == 24);
    double v = 0;
    for (auto& t : triangles(d)) v += glm::dot(t.p[0], glm::cross(t.p[1], t.p[2])) / 6;
    NEAR(std::abs(v), 1, 1e-4);
    // No normals, no uv, no material
    Gltf g;
    g.mesh(Shape::box({0, 0, 0}, {1, 1, 1}), -1, false, false);
    g.node("\"mesh\":0");
    d = open(write("bare.glb", g.glb()));
    CHECK(d.triCount == 12);
    NEAR(d.materials[d.triMat[0]].base.x, .8, .21);
    // Calculated normals: a cube of 8 shared corners stays sharp, a ball gets round, also when it is mirrored
    Shape cube, ball;
    for (int i = 0; i < 8; i++) cube.pos.push_back({i & 1, i >> 1 & 1, i >> 2 & 1});
    cube.index = {0, 2, 3, 0, 3, 1, 4, 5, 7, 4, 7, 6, 0, 1, 5, 0, 5, 4, 2, 6, 7, 2, 7, 3, 0, 4, 6, 0, 6, 2, 1, 3, 7, 1, 7, 5};
    for (int y = 0; y <= 16; y++)
        for (int x = 0; x <= 32; x++) {
            float a = x * 2 * 3.14159265f / 32, b = y * 3.14159265f / 16;
            const float r = y % 16 ? std::sin(b) : 0; // exact poles
            ball.pos.push_back({r * std::cos(a), std::cos(b), r * std::sin(a)});
        }
    for (uint32_t y = 0; y < 16; y++)
        for (uint32_t x = 0; x < 32; x++) {
            uint32_t i = y * 33 + x;
            for (uint32_t k : {i, i + 1, i + 34, i, i + 34, i + 33}) ball.index.push_back(k);
        }
    Gltf c, b;
    c.mesh(cube, -1, false, false);
    c.node("\"mesh\":0");
    d = open(write("sharp.glb", c.glb()));
    CHECK(d.triCount == 12);
    CHECK(d.vertCount == 24);
    float worst = 1;
    for (size_t i = 0; i < d.triCount; i++) {
        vec3 p[3];
        for (int k = 0; k < 3; k++) p[k] = d.verts[d.indices[3 * i + k]].pos;
        for (int k = 0; k < 3; k++)
            worst = std::min(worst, glm::dot(glm::normalize(glm::cross(p[1] - p[0], p[2] - p[0])), unpackNormal(d.verts[d.indices[3 * i + k]].nrm)));
    }
    NEAR(worst, 1, 1e-3);
    b.mesh(ball, -1, false, false);
    for (const char* scale : {"[1,1,1]", "[-1,1,1]"}) {
        b.nodes.clear();
        b.nodes_ = 0;
        b.scene.clear();
        b.node(std::string("\"mesh\":0,\"scale\":") + scale);
        d = open(write("ball.glb", b.glb()));
        worst = 1;
        for (size_t i = 0; i < d.triCount * 3; i++) {
            const Vertex& v = d.verts[d.indices[i]];
            worst = std::min(worst, glm::dot(glm::normalize(v.pos), unpackNormal(v.nrm)));
        }
        NEAR(worst, 1, .01);
    }
    // Far from the origin: moved, so that numbers stay exact
    Gltf f;
    f.mesh(Shape::box({4e6f, 0, 5e6f}, {4e6f + 8, 8, 5e6f + 8}));
    f.node("\"mesh\":0");
    d = open(write("far.glb", f.glb()));
    CHECK(glm::length(d.verts[0].pos) < 100);
    // v is measured from the top, like the pixels
    Gltf q;
    Shape s;
    s.quad({0, 0, 0}, {1, 0, 0}, {0, 1, 0});
    q.mesh(s);
    q.node("\"mesh\":0");
    d = open(write("uv.glb", q.glb()));
    for (auto& t : triangles(d))
        for (int k = 0; k < 3; k++) NEAR(t.uv[k].y, 1 - t.p[k].y, 1e-5);
}

static void instances() {
    Gltf g;
    Shape many;
    for (int i = 0; i < 40; i++) many.quad({0, i * .1f, 0}, {1, 0, 0}, {0, 0, 1});
    g.mesh(many);
    g.mesh(Shape::box({0, 0, 0}, {1, 1, 1}));
    for (int i = 0; i < 100; i++) g.node("\"mesh\":0,\"translation\":[" + std::to_string(i * 2) + ",0,0]");
    for (int i = 0; i < 3; i++) g.node("\"mesh\":1,\"translation\":[0,0," + std::to_string(5 + i) + "],\"scale\":[1,2,1]");
    SceneData d = open(write("inst.glb", g.glb()));
    CHECK(d.triCount == 80 + 3 * 12); // one copy of the first, three merged ones of the second
    CHECK(d.meshes.size() == 2);
    CHECK(d.instances.size() == 101);
    CHECK(triangles(d).size() == 8000 + 36);
    NEAR(size(d).x, 199, 1e-2);
    // Glowing copies: their light counts once per copy
    Gltf l;
    Shape big;
    for (int i = 0; i < 40; i++) big.quad({0, i * .1f, 0}, {1, 0, 0}, {0, 0, 1});
    l.mesh(big, 0);
    for (int i = 0; i < 20; i++) l.node("\"mesh\":0,\"translation\":[" + std::to_string(i * 2) + ",0,0]");
    l.extra = ",\"materials\":[{\"emissiveFactor\":[1,1,1]}]";
    d = open(write("glowinst.glb", l.glb()));
    CHECK(d.meshes.size() == 1);
    CHECK(d.skyStart == 1); // glows like a screen
    l.extra = ",\"extensionsUsed\":[\"KHR_materials_emissive_strength\"],\"materials\":[{\"emissiveFactor\":[1,1,1],\"extensions\":{\"KHR_materials_emissive_strength\":{\"emissiveStrength\":5}}}]";
    Gltf a;
    Shape floor = Shape::box({0, 0, 0}, {8, .1f, 8}), bulb = Shape::box({3, 1, 3}, {4, 2, 4});
    a.mesh(floor);
    a.mesh(bulb, 0);
    a.node("\"mesh\":0");
    a.node("\"mesh\":1");
    a.extra = l.extra;
    d = open(write("glowlamp.glb", a.glb()));
    CHECK(d.skyStart == 1); // shines like a lamp, but out in the open
    Gltf b;
    Shape box = Shape::box({0, 0, 0}, {2, 2, 2}, true), panel;
    box.index.resize(box.index.size() - 6); // the last side is open
    panel.quad({.7f, 1.98f, .7f}, {.6f, 0, 0}, {0, 0, .6f});
    b.mesh(box);
    b.mesh(panel, 0);
    b.node("\"mesh\":0");
    b.node("\"mesh\":1");
    b.extra = l.extra;
    d = open(write("glowbox.glb", b.glb()));
    CHECK(d.skyStart == 0); // the lamp of a box
}

static void materials() {
    Gltf g;
    for (int i = 0; i < 9; i++) {
        g.mesh(Shape::box({i * 2.f, 0, 0}, {i * 2.f + 1, 1, 1}), i);
        g.node("\"mesh\":" + std::to_string(i));
    }
    g.extra = ",\"extensionsUsed\":[\"KHR_materials_transmission\",\"KHR_materials_emissive_strength\",\"KHR_materials_unlit\",\"KHR_materials_ior\"],\"materials\":["
              "{\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.2,0.4,0.6,1],\"roughnessFactor\":0.3,\"metallicFactor\":0.7}},"
              "{\"alphaMode\":\"BLEND\",\"pbrMetallicRoughness\":{\"baseColorFactor\":[1,0,0,0.25],\"metallicFactor\":0}},"
              "{\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.5,1,0.5,1],\"metallicFactor\":0},\"extensions\":{\"KHR_materials_transmission\":{\"transmissionFactor\":1}}},"
              "{\"emissiveFactor\":[1,0.5,0.25],\"extensions\":{\"KHR_materials_emissive_strength\":{\"emissiveStrength\":8}}},"
              "{\"extensions\":{\"KHR_materials_unlit\":{}},\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.1,0.2,0.3,1]}},"
              "{\"extensions\":{\"KHR_materials_ior\":{\"ior\":1.33}},\"pbrMetallicRoughness\":{\"metallicFactor\":0}},"
              "{},"
              "{\"emissiveFactor\":[0.01,0.01,0.01],\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.5,0.5,0.5,1]}},"
              "{\"alphaMode\":\"OPAQUE\",\"pbrMetallicRoughness\":{\"baseColorFactor\":[1,1,1,0.1],\"metallicFactor\":0}}]";
    SceneData d = open(write("mat.glb", g.glb()));
    std::map<int, Tri> at;
    for (auto& t : triangles(d)) at[int(std::min({t.p[0].x, t.p[1].x, t.p[2].x}) / 2)] = t;
    const Material& a = *at[0].m;
    NEAR(a.base.y, .4, 1e-4);
    NEAR(a.rough0, .3, 1e-4);
    NEAR(a.metal0, .7, 1e-4);
    CHECK(at[0].cls == 0);
    CHECK(at[1].cls == 1 && (at[1].m->flags & MAT_GLASS));
    NEAR(at[1].m->trans.x, 1, 1e-3);
    NEAR(at[1].m->trans.y, .75, 1e-3);
    CHECK(at[2].cls == 1 && (at[2].m->flags & MAT_GLASS));
    NEAR(at[2].m->trans.x, .5, 1e-3);
    CHECK(at[3].cls == 2);
    NEAR(at[3].m->emission.x, 8, 1e-3);
    NEAR(at[3].m->emission.z, 2, 1e-3);
    NEAR(at[4].m->rough0, 1, 1e-4);
    NEAR(at[4].m->metal0, 0, 1e-4);
    NEAR(at[5].m->spec, (.33 * .33) / (2.33 * 2.33) / .08, 1e-3);
    NEAR(at[6].m->rough0, 1, 1e-4); // the defaults of glTF
    NEAR(at[6].m->metal0, 1, 1e-4);
    CHECK(at[7].cls == 0 && at[7].m->emission.x > 0); // too weak for a lamp, but visible
    CHECK(at[8].cls == 0);                            // OPAQUE ignores alpha
    // the older kind: .mtl
    write("old.mtl", "newmtl matte\nKd 0.5 0.4 0.3\nKs 0 0 0\nNs 10\nnewmtl shiny\nKd 0.1 0.1 0.1\nKs 0.2 0.2 0.2\nNs 1000\n"
                     "newmtl pane\nKd 1 1 1\nd 0.2\nnewmtl lamp\nKd 0 0 0\nKe 5 5 5\n");
    std::string o = "mtllib old.mtl\n";
    const char* names[] = {"matte", "shiny", "pane", "lamp"};
    for (int i = 0; i < 4; i++) {
        std::string x = std::to_string(i * 2), y = std::to_string(i * 2 + 1), k = std::to_string(4 * i + 1), k1 = std::to_string(4 * i + 2),
                    k2 = std::to_string(4 * i + 3), k3 = std::to_string(4 * i + 4);
        o += "v " + x + " 0 0\nv " + y + " 0 0\nv " + y + " 1 0\nv " + x + " 1 0\nusemtl " + names[i] + "\nf " + k + " " + k1 + " " + k2 + " " + k3 + "\n";
    }
    d = open(write("old.obj", o));
    at.clear();
    for (auto& t : triangles(d)) at[int(std::min({t.p[0].x, t.p[1].x, t.p[2].x}) / 2)] = t;
    NEAR(at[0].m->rough0, 1, 1e-3);
    NEAR(at[0].m->base.z, .3, 1e-3);
    NEAR(at[1].m->rough0, std::pow(2 / 1002., .25), 1e-3);
    CHECK(at[2].cls == 1 && (at[2].m->flags & MAT_GLASS));
    CHECK(at[3].cls == 2);
    NEAR(at[3].m->emission.x, 5, 1e-3);
}

// BC7 mode 6, BC5 and plain texels of the first level
static glm::u8vec4 texel(const SceneData::Texture& t, uint32_t x, uint32_t y) {
    if (t.format == VK_FORMAT_R8G8B8A8_SRGB) {
        glm::u8vec4 c;
        memcpy(&c, t.data + 4 * (size_t(y) * t.width + x), 4);
        return c;
    }
    const uint8_t* b = t.data + 16 * (size_t(y / 4) * ((t.width + 3) / 4) + x / 4);
    int k = int(y % 4 * 4 + x % 4);
    auto bits = [](const uint8_t* p, int at, int n) {
        uint32_t v = 0;
        for (int i = 0; i < n; i++) v |= uint32_t(p[(at + i) / 8] >> ((at + i) % 8) & 1) << i;
        return int(v);
    };
    glm::u8vec4 out(0, 0, 0, 255);
    if (t.format == VK_FORMAT_BC5_UNORM_BLOCK) {
        for (int c = 0; c < 2; c++, b += 8) {
            int e0 = b[0], e1 = b[1], i = bits(b, 16 + 3 * k, 3);
            int v = i == 0 ? e0 : i == 1 ? e1 : e0 > e1 ? ((8 - i) * e0 + (i - 1) * e1 + 3) / 7 : i == 6 ? 0 : i == 7 ? 255 : ((6 - i) * e0 + (i - 1) * e1 + 2) / 5;
            out[c] = uint8_t(v);
        }
        return out;
    }
    if (bits(b, 0, 7) != 64) return {1, 2, 3, 4}; // not mode 6
    static const int weight[] = {0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64};
    int i = k == 0 ? bits(b, 65, 3) : bits(b, 64 + 4 * k, 4);
    for (int c = 0; c < 4; c++) {
        int e0 = bits(b, 7 + 14 * c, 7) << 1 | bits(b, 63, 1), e1 = bits(b, 14 + 14 * c, 7) << 1 | bits(b, 64, 1);
        out[c] = uint8_t(((64 - weight[i]) * e0 + weight[i] * e1 + 32) >> 6);
    }
    return out;
}

static void textures() {
    // Gradients survive the compression
    write("tex/Wood Color.tga", tga(256, 256, [](int x, int y) { return glm::u8vec4(x, y, 128, 255); }));
    write("tex/bump.tga", tga(32, 32, [](int, int) { return glm::u8vec4(200, 160, 220, 255); }));
    write("tex/orm.tga", tga(32, 32, [](int, int) { return glm::u8vec4(10, 80, 240, 255); }));
    write("tex/leaf.tga", tga(32, 32, [](int x, int) { return glm::u8vec4(20, 200, 20, x < 16 ? 0 : 255); }));
    Gltf g;
    for (int i = 0; i < 4; i++) {
        g.mesh(Shape::box({i * 2.f, 0, 0}, {i * 2.f + 1, 1, 1}), i);
        g.node("\"mesh\":" + std::to_string(i));
    }
    g.extra = ",\"images\":[{\"uri\":\"tex/Wood%20Color.tga\"},{\"uri\":\"tex/bump.tga\"},{\"uri\":\"tex/orm.tga\"},{\"uri\":\"tex/leaf.tga\"},{\"uri\":\"gone/lost.png\"}],"
              "\"textures\":[{\"source\":0},{\"source\":1},{\"source\":2},{\"source\":3},{\"source\":4}],\"materials\":["
              "{\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0},\"metallicRoughnessTexture\":{\"index\":2},\"roughnessFactor\":0.5},\"normalTexture\":{\"index\":1,\"scale\":0.5}},"
              "{\"alphaMode\":\"MASK\",\"alphaCutoff\":0.3,\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":3}}},"
              "{\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":4}}},"
              "{\"alphaMode\":\"BLEND\",\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":3}}}]";
    SceneData d = open(write("tex.glb", g.glb()));
    std::map<int, Tri> at;
    for (auto& t : triangles(d)) at[int(std::min({t.p[0].x, t.p[1].x, t.p[2].x}) / 2)] = t;
    const Material& m = *at[0].m;
    CHECK(m.texBase >= 0 && m.texNrm >= 0 && m.texRM >= 0);
    if (m.texBase >= 0 && m.texNrm >= 0 && m.texRM >= 0) {
        const auto& c = d.textures[size_t(m.texBase)];
        CHECK(c.width == 256 && c.height == 256 && c.mips >= 7);
        int worst = 0;
        for (int y = 0; y < 256; y++)
            for (int x = 0; x < 256; x++) {
                glm::u8vec4 t = texel(c, x, y);
                worst = std::max({worst, std::abs(t.r - x), std::abs(t.g - y), std::abs(t.b - 128)});
            }
        NEAR(worst, 0, 5);
        glm::u8vec4 n = texel(d.textures[size_t(m.texNrm)], 5, 5), rm = texel(d.textures[size_t(m.texRM)], 5, 5);
        NEAR(n.r, 200, 2);
        NEAR(n.g, 255 - 160, 2); // from the OpenGL convention to the one of the shader
        NEAR(rm.r, 80, 2);       // green is roughness, blue is metal
        NEAR(rm.g, 240, 2);
        NEAR(m.rough1, .5, 1e-4);
        NEAR(m.rough0, 0, 1e-4);
        NEAR(m.nrmScale, .5, 1e-4);
    }
    CHECK(at[1].cls == 1 && (at[1].m->flags & MAT_CUTOUT));
    NEAR(at[1].m->cut, .3, 1e-4);
    CHECK(at[2].m->texBase < 0 && at[2].cls == 0);
    CHECK(at[3].cls == 1 && (at[3].m->flags & MAT_CUTOUT));
    CHECK(notes(d, "1 texture could not be read: lost.png"));
    // Paths from another computer, in an .mtl
    write("pc.mtl", "newmtl a\nmap_Kd C:\\Users\\someone\\Desktop\\WOOD COLOR.TGA\n");
    d = open(write("pc.obj", cubeObj(1, "mtllib pc.mtl\nusemtl a\n")));
    CHECK(d.materials[d.triMat[0]].texBase >= 0);
    // Reduced to fit
    ImportOptions o;
    o.textureBudget = 20000;
    d = open(folder.u8string() + "/tex.glb", o);
    size_t sum = 0;
    for (auto& t : d.textures) sum += t.size;
    CHECK(sum <= 20000 && sum > 5000);
    CHECK(notes(d, "reduced"));
}

static void glow() {
    // One half of the picture shines. The quad that shows this half is a lamp. Of the one that shows both, one
    // triangle is lit to three quarters, the other to one quarter.
    write("sign.tga", tga(64, 64, [](int x, int) { return x < 32 ? glm::u8vec4(255, 255, 255, 255) : glm::u8vec4(0, 0, 0, 255); }));
    Gltf g;
    Shape s;
    s.quad({0, 0, 0}, {1, 0, 0}, {0, 1, 0});
    s.quad({3, 0, 0}, {1, 0, 0}, {0, 1, 0});
    s.quad({6, 0, 0}, {1, 0, 0}, {0, 1, 0});
    for (int i = 0; i < 4; i++) {
        s.uv[i].x *= .45f;
        s.uv[8 + i].x = .55f + .4f * s.uv[8 + i].x;
    }
    g.mesh(s, 0);
    g.node("\"mesh\":0");
    g.extra = ",\"images\":[{\"uri\":\"sign.tga\"}],\"textures\":[{\"source\":0}],\"materials\":[{\"emissiveFactor\":[1,1,1],\"emissiveTexture\":{\"index\":0}}]";
    SceneData d = open(write("sign.glb", g.glb()));
    int lamps[3] = {}, seen[3] = {};
    for (auto& t : triangles(d)) {
        int i = int(std::min({t.p[0].x, t.p[1].x, t.p[2].x}) / 3);
        lamps[i] += t.cls == 2 && (t.m->flags & MAT_EMIS_TEX);
        seen[i] += t.cls == 0 && t.m->flags >> MAT_GLOW_SHIFT;
    }
    CHECK(lamps[0] == 2);
    CHECK(lamps[1] == 1 && seen[1] == 1);
    CHECK(lamps[2] == 0);
}

static void lights() {
    Gltf g;
    g.mesh(Shape::box({-5, 0, -5}, {5, 3, 5}, true));
    g.node("\"mesh\":0");
    g.node("\"translation\":[0,2,0],\"extensions\":{\"KHR_lights_punctual\":{\"light\":0}}");
    g.extra = ",\"extensionsUsed\":[\"KHR_lights_punctual\"],\"extensions\":{\"KHR_lights_punctual\":{\"lights\":[{\"type\":\"point\",\"intensity\":1000}]}}";
    SceneData d = open(write("point.glb", g.glb()));
    NEAR(flux(d), 4 * 3.14159265, .01); // 1000 cd in all directions, in kilolumens
    CHECK(d.skyStart == 0);
    ImportOptions o; // twice as large: four times the light, so that the picture stays the same
    o.scale = 2;
    NEAR(flux(open(folder.u8string() + "/point.glb", o)), 16 * 3.14159265, .05);
    // A spot that points down
    g.extra = ",\"extensionsUsed\":[\"KHR_lights_punctual\"],\"extensions\":{\"KHR_lights_punctual\":{\"lights\":[{\"type\":\"spot\",\"intensity\":2000,\"spot\":{\"outerConeAngle\":0.6}}]}}";
    g.nodes.clear(), g.scene.clear(), g.nodes_ = 0;
    g.node("\"mesh\":0");
    g.node("\"translation\":[0,2,0],\"rotation\":[-0.70710678,0,0,0.70710678],\"extensions\":{\"KHR_lights_punctual\":{\"light\":0}}");
    d = open(write("spot.glb", g.glb()));
    bool down = false, dark = false;
    for (auto& t : triangles(d)) {
        vec3 n = glm::normalize(glm::cross(t.p[1] - t.p[0], t.p[2] - t.p[0]));
        if (t.cls == 2) {
            down = n.y < -.99f && (t.m->flags & MAT_ONE_SIDED);
            NEAR(t.p[0].y, 2, .01);
        }
        dark |= t.cls == 0 && t.m->base.x < .03f;
    }
    CHECK(down);
    CHECK(dark);
    // The sun of the file moves the sun of the sky
    g.extra = ",\"extensionsUsed\":[\"KHR_lights_punctual\"],\"extensions\":{\"KHR_lights_punctual\":{\"lights\":[{\"type\":\"directional\",\"intensity\":5}]}}";
    d = open(write("sun.glb", g.glb()));
    CHECK(d.daylight && d.skyStart > 0);
    NEAR(d.sun.toSun().y, 1, 1e-2);
    // Cameras
    Gltf c;
    c.mesh(Shape::box({-1, 0, -1}, {1, 1, 1}));
    c.node("\"mesh\":0");
    c.node("\"name\":\"Shot\",\"camera\":0,\"translation\":[0,1,6]");
    c.extra = ",\"cameras\":[{\"type\":\"perspective\",\"perspective\":{\"yfov\":0.8,\"aspectRatio\":1.5,\"znear\":0.1}}]";
    d = open(write("camera.glb", c.glb()));
    CHECK(d.cameras[0].name.find("Shot") != std::string::npos);
    NEAR(d.cameras[0].tanHalfHeight, std::tan(.4), 1e-3);
    NEAR(d.cameras[0].eye.z, 6, 1e-4);
    NEAR(d.cameras[0].dir.z, -1, 1e-4);
    CHECK(d.cameras.size() > 1); // the automatic ones follow
}

static void colors() {
    Gltf g;
    Shape s;
    s.quad({0, 0, 0}, {1, 0, 0}, {0, 1, 0});
    s.quad({2, 0, 0}, {1, 0, 0}, {0, 1, 0});
    for (int i = 0; i < 8; i++) s.color.push_back(i < 4 ? glm::vec4(1, 0, 0, 1) : glm::vec4(.2, .2, .8, 1));
    g.mesh(s);
    g.node("\"mesh\":0");
    SceneData d = open(write("color.glb", g.glb()));
    for (auto& t : triangles(d)) {
        CHECK(t.m->texBase >= 0);
        if (t.m->texBase < 0) continue;
        const auto& x = d.textures[size_t(t.m->texBase)];
        glm::u8vec4 c = texel(x, uint32_t(t.uv[0].x * x.width), uint32_t(t.uv[0].y * x.height));
        bool red = t.p[0].x < 1.5f;
        NEAR(c.r, red ? 255 : 255 * std::pow(.2, 1 / 2.2), 4);
        NEAR(c.b, red ? 0 : 255 * std::pow(.8, 1 / 2.2), 4);
    }
}

static void views() {
    // A room with a window: the first viewpoint is inside
    Gltf g;
    g.mesh(Shape::box({0, 0, 0}, {6, 3, 8}, true, true));
    g.mesh(Shape::box({2, 0, 3}, {4, .8f, 4}));
    g.node("\"mesh\":0");
    g.node("\"mesh\":1");
    SceneData d = open(write("room.glb", g.glb()));
    vec3 e = d.cameras[0].eye;
    CHECK(e.x > 0 && e.x < 6 && e.y > 0 && e.y < 3 && e.z > 0 && e.z < 8);
    CHECK(d.daylight && d.skyStart == 1);
    CHECK(flux(d) == 0);
    CHECK(notes(d, "daylight"));
    // Closed on all sides: needs a lamp
    Gltf c;
    c.mesh(Shape::box({0, 0, 0}, {6, 3, 8}, true));
    c.mesh(Shape::box({2, 0, 3}, {4, .8f, 4}));
    c.node("\"mesh\":0");
    c.node("\"mesh\":1");
    d = open(write("closed.glb", c.glb()));
    e = d.cameras[0].eye;
    CHECK(e.x > 0 && e.x < 6 && e.y > 0 && e.y < 3 && e.z > 0 && e.z < 8);
    CHECK(flux(d) > 0);
    CHECK(notes(d, "panel"));
    // An object: seen from outside, all of it in the picture
    Gltf o;
    o.mesh(Shape::box({-.1f, 0, -.1f}, {.1f, .3f, .1f}));
    o.node("\"mesh\":0");
    d = open(write("vase.glb", o.glb()));
    const CameraPreset& v = d.cameras[0];
    float away = glm::length(v.eye - vec3(0, .15f, 0));
    CHECK(away > .3f && away < 2.5f);
    vec3 f = glm::normalize(v.dir), r = glm::normalize(glm::cross(f, vec3(0, 1, 0))), u = glm::cross(r, f);
    for (int i = 0; i < 8; i++) {
        vec3 p = vec3(i & 1 ? .1f : -.1f, i & 2 ? .3f : 0, i & 4 ? .1f : -.1f) - v.eye;
        float z = glm::dot(p, f);
        CHECK(z > 0 && std::abs(glm::dot(p, u) / z) < v.tanHalfHeight && std::abs(glm::dot(p, r) / z) < v.tanHalfHeight * 16 / 9);
    }
}

// PLY files do not say which way is up
static void upright() {
    auto slab = [](vec3 s) {
        std::string t = "ply\nformat ascii 1.0\nelement vertex 8\nproperty float x\nproperty float y\nproperty float z\n"
                        "element face 6\nproperty list uchar int vertex_indices\nend_header\n";
        for (int i = 0; i < 8; i++)
            t += std::to_string(i & 1 ? s.x : 0) + " " + std::to_string(i & 2 ? s.y : 0) + " " + std::to_string(i & 4 ? s.z : 0) + "\n";
        return t + "4 0 2 3 1\n4 4 5 7 6\n4 0 1 5 4\n4 2 6 7 3\n4 0 4 6 2\n4 1 3 7 5\n";
    };
    SceneData d = open(write("lying.ply", slab({8, 6, 1})));
    NEAR(size(d).y, 1, 1e-3);
    CHECK(notes(d, "upright"));
    d = open(write("standing.ply", slab({2, 5, 2})));
    NEAR(size(d).y, 5, 1e-3);
    ImportOptions o;
    o.up = 1;
    d = importScene(write("lying.ply", slab({8, 6, 1})), o);
    NEAR(size(d).y, 6, 1e-3);
}

// KHR_texture_transform: offset + rotation * scale * uv
static void textureTransform() {
    write("map.tga", tga(8, 8, [](int x, int y) { return glm::u8vec4(x * 30, y * 30, 0, 255); }));
    const float turn = .4f, sx = 1.5f, sy = .7f, ox = .1f, oy = .25f;
    const float cases[][5] = {{0, 1, 1, ox, oy}, {0, sx, sy, 0, 0}, {turn, 1, 1, 0, 0}, {turn, sx, sy, ox, oy}};
    for (auto& t : cases) {
        Gltf g;
        Shape s;
        s.quad({0, 0, 0}, {1, 0, 0}, {0, 1, 0});
        g.mesh(s, 0);
        g.node("\"mesh\":0");
        g.extra = ",\"extensionsUsed\":[\"KHR_texture_transform\"],\"images\":[{\"uri\":\"map.tga\"}],\"textures\":[{\"source\":0}],"
                  "\"materials\":[{\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0,\"extensions\":{\"KHR_texture_transform\":{"
                  "\"rotation\":" + std::to_string(t[0]) + ",\"scale\":[" + std::to_string(t[1]) + "," + std::to_string(t[2]) +
                  "],\"offset\":[" + std::to_string(t[3]) + "," + std::to_string(t[4]) + "]}}}}}]";
        SceneData d = open(write("transform.glb", g.glb()));
        float worst = 0;
        for (size_t v = 0; v < d.vertCount; v++) {
            const vec3 p = d.verts[v].pos; // the texture goes from the upper left to the lower right
            const vec2 uv = vec2(p.x, 1 - p.y) * vec2(t[1], t[2]);
            const float c = std::cos(t[0]), n = std::sin(t[0]);
            const vec2 want = vec2(c * uv.x + n * uv.y, -n * uv.x + c * uv.y) + vec2(t[3], t[4]);
            vec2 off = d.verts[v].uv - want;
            off -= glm::round(off); // whole pictures do not matter
            worst = std::max(worst, glm::length(off));
        }
        NEAR(worst, 0, 1e-3);
    }
    // An .obj scales and shifts in its .mtl
    write("moved.mtl", "newmtl a\nmap_Kd -s 2 3 1 -o 0.25 0.5 0 map.tga\n");
    SceneData d = open(write("moved.obj", cubeObj(1, "mtllib moved.mtl\nusemtl a\n")));
    CHECK(d.materials[d.triMat[0]].texBase >= 0);
}

// The file's camera comes first, unless it is stuck in an object or sees next to nothing
static void ownCameras() {
    const std::string lens = ",\"cameras\":[{\"type\":\"perspective\",\"perspective\":{\"yfov\":0.8,\"znear\":0.1}}]";
    auto first = [&](const char* name, bool room, const char* at, const char* scale = "[1,1,1]", bool ground = false) {
        Gltf g;
        Shape s = Shape::box({-3, 0, -4}, {3, 3, 4}, room);
        if (ground) s.quad({-30, 0, -30}, {0, 0, 60}, {60, 0, 0});
        g.mesh(s);
        g.node(std::string("\"mesh\":0,\"scale\":") + scale);
        g.node(std::string("\"name\":\"Shot\",\"camera\":0,\"translation\":") + at);
        g.extra = lens;
        SceneData d = open(write(name, g.glb()));
        CHECK(d.cameras.size() > 1);
        return d.cameras[0].name.find("Shot") != std::string::npos;
    };
    CHECK(first("cam_out.glb", false, "[0,1.5,12]"));
    CHECK(first("cam_room.glb", true, "[0,1.5,2]"));
    CHECK(first("cam_cube_room.glb", false, "[0,1.5,2]"));
    CHECK(!first("cam_stuck.glb", false, "[0,1.5,2]", "[1,1,1]", true));
    CHECK(!first("cam_far.glb", false, "[0,1.5,900]"));
    CHECK(first("cam_mirror_room.glb", true, "[0,1.5,2]", "[-1,1,1]", true));
    CHECK(!first("cam_mirror_stuck.glb", false, "[0,1.5,2]", "[-1,1,1]", true));
}

static void sunAndSky() {
    Daylight s;
    s.height = 30;
    s.turn = 70;
    std::vector<uint16_t> m = drawDaylight(s);
    CHECK(m.size() == size_t(DAYLIGHT_WIDTH) * DAYLIGHT_HEIGHT * 4);
    double best = 0, power = 0;
    vec3 at(0);
    bool good = true;
    for (uint32_t y = 0; y < DAYLIGHT_HEIGHT; y++)
        for (uint32_t x = 0; x < DAYLIGHT_WIDTH; x++) {
            const uint16_t* p = &m[4 * (size_t(y) * DAYLIGHT_WIDTH + x)];
            vec3 c(glm::unpackHalf1x16(p[0]), glm::unpackHalf1x16(p[1]), glm::unpackHalf1x16(p[2]));
            good &= std::isfinite(c.x + c.y + c.z) && c.x >= 0 && c.y >= 0 && c.z >= 0;
            float phi = ((x + .5f) / DAYLIGHT_WIDTH - .5f) * 6.2831853f, th = (y + .5f) / DAYLIGHT_HEIGHT * 3.14159265f;
            vec3 w(std::sin(th) * std::cos(phi), std::cos(th), std::sin(th) * std::sin(phi));
            power += c.y * std::max(w.y, 0.f) * std::sin(th) * (6.2831853 / DAYLIGHT_WIDTH) * (3.14159265 / DAYLIGHT_HEIGHT);
            if (c.y > best) best = c.y, at = w;
        }
    CHECK(good);
    CHECK(glm::dot(at, s.toSun()) > .9995f);
    CHECK(power > 2 && power < 12); // kilolux on the ground, a tenth of a real day
    Daylight back = Daylight::from(s.toSun());
    NEAR(back.height, 30, .01);
    NEAR(back.turn, 70, .01);
}

static void trouble() {
    CHECK(!errorOf(write("empty.glb", "")).empty());
    CHECK(!errorOf(write("empty.obj", "")).empty());
    CHECK(!errorOf(write("noise.fbx", std::string(5000, 'x'))).empty());
    CHECK(!errorOf(write("noise.glb", "glTF" + std::string(300, '\7'))).empty());
    CHECK(!errorOf(write("picture.jpg", "hello")).empty());
    CHECK(!errorOf(write("points.ply", "ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n1 1 1\n")).empty());
    Gltf g;
    g.mesh(Shape::box({0, 0, 0}, {1, 1, 1}));
    g.node("\"mesh\":0");
    std::string whole = g.glb();
    CHECK(!errorOf(write("cut.glb", whole.substr(0, whole.size() - 200))).empty());
    // One broken vertex must not spoil the rest
    Gltf n;
    Shape s = Shape::box({0, 0, 0}, {1, 1, 1});
    s.pos[0].x = NAN;
    n.mesh(s);
    n.node("\"mesh\":0");
    SceneData k = open(write("nan.glb", n.glb()));
    CHECK(unsound(k).empty());
    CHECK(k.triCount >= 10);
    // Normals without a direction are calculated anew
    Gltf z;
    Shape flat = Shape::box({0, 0, 0}, {1, 1, 1});
    for (vec3& v : flat.nrm) v = vec3(0);
    z.mesh(flat);
    z.node("\"mesh\":0");
    k = open(write("zero.glb", z.glb()));
    float worst = 1;
    for (size_t i = 0; i < k.triCount; i++) {
        const Vertex &a = k.verts[k.indices[3 * i]], &b = k.verts[k.indices[3 * i + 1]], &c = k.verts[k.indices[3 * i + 2]];
        worst = std::min(worst, glm::dot(glm::normalize(glm::cross(b.pos - a.pos, c.pos - a.pos)), unpackNormal(a.nrm)));
    }
    NEAR(worst, 1, 1e-3);
    // Any language
    write("szene \xc3\xa4\xe2\x82\xac \xe6\x97\xa5\xe6\x9c\xac/holz \xc3\xb6.tga", tga(8, 8, [](int, int) { return glm::u8vec4(90, 60, 30, 255); }));
    write("szene \xc3\xa4\xe2\x82\xac \xe6\x97\xa5\xe6\x9c\xac/w.mtl", "newmtl a\nmap_Kd holz \xc3\xb6.tga\n");
    SceneData d = open(write("szene \xc3\xa4\xe2\x82\xac \xe6\x97\xa5\xe6\x9c\xac/w\xc3\xbcrfel.obj", cubeObj(1, "mtllib w.mtl\nusemtl a\n")));
    CHECK(d.materials[d.triMat[0]].texBase >= 0);
    // Stopping halfway
    std::atomic<bool> stop{true};
    ImportOptions o;
    o.cancel = &stop;
    try {
        importScene(write("whole.glb", whole), o);
        CHECK(false);
    } catch (const std::exception& e) {
        CHECK(std::string(e.what()) == "Cancelled");
    }
}

static int scan(const std::vector<std::string>& roots) {
    int bad = 0;
    ImportOptions o;
    o.blender = "none";
    std::vector<fs::path> files;
    for (const std::string& r : roots) {
        if (r == "--blender") {
            o.blender = "";
            continue;
        }
        if (fs::is_regular_file(fs::u8path(r))) files.push_back(fs::u8path(r));
        else
            for (auto& e : fs::recursive_directory_iterator(fs::u8path(r)))
                if (e.is_regular_file()) files.push_back(e.path());
    }
    for (const fs::path& f : files) {
        std::string x = f.extension().u8string();
        for (char& c : x) c = char(std::tolower(static_cast<unsigned char>(c)));
        bool scene = false;
        for (const char* k : {".glb", ".gltf", ".fbx", ".obj", ".dae", ".stl", ".ply", ".3ds", ".3mf", ".blend", ".usd", ".usda", ".usdc", ".usdz", ".abc", ".x3d", ".off", ".ase", ".lwo", ".ifc", ".x", ".ac", ".md5mesh", ".b3d", ".xgl", ".iqm"}) scene |= x == k;
        if (!scene) continue;
        auto t = std::chrono::steady_clock::now();
        std::string name = f.u8string();
        if (std::getenv("TIMES"))
            o.progress = [&](const std::string& s) {
                printf("%6.2f s  %s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(), s.c_str());
            };
        if (name.size() > 70) name = "..." + name.substr(name.size() - 67);
        try {
            SceneData d = importScene(f.u8string(), o);
            std::string why = unsound(d);
            size_t shown = 0;
            for (auto& i : d.instances)
                for (uint32_t k = 0; k < d.meshes[i.mesh].count; k++) shown += d.geoms[d.meshes[i.mesh].first + k].triCount;
            vec3 e = size(d);
            printf("%-4s %-70s %7zu tris %4zu inst %3zu mat %3zu tex  %.3g x %.3g x %.3g m  light %.3g klm sky %g cams %zu %s %.1f s\n",
                   why.empty() ? "ok" : "BAD", name.c_str(), shown, d.instances.size(), d.materials.size(), d.textures.size(), e.x, e.y, e.z, flux(d),
                   d.skyStart, d.cameras.size(), d.cameras[0].name.c_str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
            if (!why.empty()) printf("     %s\n", why.c_str()), bad++;
            for (auto& n : d.notes) printf("     - %s\n", n.c_str());
        } catch (const std::exception& e) {
            printf("err  %-70s %s\n", name.c_str(), std::string(e.what()).substr(0, 200).c_str());
        }
        fflush(stdout);
    }
    return bad;
}

int main(int argc, char** argv) {
    if (argc > 1) return scan({argv + 1, argv + argc});
    folder = fs::temp_directory_path() / "rtrt-import-tests";
    std::error_code e;
    fs::remove_all(folder, e);
    fs::create_directories(folder);
#define RUN(t) printf("%s\n", #t), fflush(stdout), run(t)
    auto run = [](void (*t)()) {
        auto from = std::chrono::steady_clock::now();
        try {
            t();
        } catch (const std::exception& x) {
            failures++;
            printf("  FAILED: %s\n", x.what());
        }
        printf("  %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count());
    };
    RUN(units);
    RUN(mesh);
    RUN(instances);
    RUN(materials);
    RUN(textures);
    RUN(glow);
    RUN(lights);
    RUN(colors);
    RUN(views);
    RUN(textureTransform);
    RUN(upright);
    RUN(ownCameras);
    RUN(sunAndSky);
    RUN(trouble);
    fs::remove_all(folder, e);
    printf("%d checks, %d failed\n", checks, failures);
    return failures != 0;
}
