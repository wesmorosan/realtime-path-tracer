// Opens scenes from other programs: glTF, FBX, OBJ, Collada, STL, PLY and whatever else Assimp reads, plus .blend,
// USD and Alembic with the help of Blender. The result has the layout the renderer expects, in meters, Y up.
#include "blender.h"
#include "framing.h"
#include "import_textures.h"
#include "assimp/GltfMaterial.h"
#include "assimp/Importer.hpp"
#include "assimp/ProgressHandler.hpp"
#include "assimp/config.h"
#include "assimp/postprocess.h"
#include "assimp/scene.h"
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/packing.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <map>
#include <set>
#include <unordered_map>

namespace rt {
namespace fs = std::filesystem;
namespace {

const float PI = 3.14159265f;
const int PALETTE = 512;        // side of the texture that holds every vertex color, 6 bits per channel

float lum(glm::vec3 c) { return glm::dot(c, glm::vec3(.2126f, .7152f, .0722f)); }
float most(glm::vec3 c) { return std::max({c.x, c.y, c.z}); }
glm::vec3 vec(const aiVector3D& v) { return {v.x, v.y, v.z}; }
glm::vec3 vec(const aiColor3D& v) { return {v.r, v.g, v.b}; }
glm::mat4 mat(const aiMatrix4x4& m) {
    return glm::mat4(m.a1, m.b1, m.c1, m.d1, m.a2, m.b2, m.c2, m.d2, m.a3, m.b3, m.c3, m.d3, m.a4, m.b4, m.c4, m.d4);
}
std::string lower(std::string s) {
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}
bool finite(glm::vec3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

struct Unreadable : std::runtime_error { // Assimp gave up on the file; another reader may do better
    using std::runtime_error::runtime_error;
};

struct Memory { // everything the pointers in SceneData refer to
    std::vector<Vertex> verts;
    std::vector<uint32_t> index;
    std::vector<uint16_t> mat;
    std::vector<TextureJob> jobs;
    std::vector<uint8_t> palette;
    std::vector<uint16_t> sky;
};

struct Look { // a material on its way from the file to the renderer
    Material m{};
    std::string name;
    int color = -1, normal = -1, rm = -1, glow = -1; // texture jobs
    int uv = -1;                                     // set of texture coordinates
    bool moved = false;                              // turned, scaled or shifted
    aiUVTransform move;
    bool used = false, mask = false, mayCut = false, glass = false, blend = false;
    // Entries in the final material list. "lamp" is for the glowing triangles, "tinted" for vertex colors
    int plain = -1, lamp = -1, tinted = -1;
    bool shines = false; // all of it is a lamp
};

struct Cancel : Assimp::ProgressHandler {
    const std::atomic<bool>* flag;
    explicit Cancel(const std::atomic<bool>* f) : flag(f) {}
    bool Update(float) override { return !flag || !*flag; }
};

// ------------------------------------------------------------------------------------ pictures
class Pictures { // finds the files behind the names in a scene, which often come from another computer
public:
    Pictures(const aiScene* s, const std::string& scene) : scene_(s), folder_(fs::u8path(scene).parent_path()) {}
    std::vector<PictureSource> list;

    int find(const aiString& name) {
        std::string key = name.C_Str();
        auto it = known_.find(key);
        if (it != known_.end()) return it->second;
        PictureSource p;
        p.name = key;
        if (const aiTexture* t = scene_->GetEmbeddedTexture(name.C_Str())) {
            p.data = reinterpret_cast<const uint8_t*>(t->pcData);
            if (t->mFilename.length) p.name = t->mFilename.C_Str();
            if (t->mHeight) {
                p.rawWidth = t->mWidth;
                p.rawHeight = t->mHeight;
            } else
                p.size = t->mWidth;
        } else
            p.file = locate(key);
        list.push_back(p);
        return known_[key] = int(list.size()) - 1;
    }

private:
    static std::string plain(const std::string& s) { // file:// and %20
        std::string o, t = s.rfind("file://", 0) == 0 ? s.substr(s.rfind("file:///", 0) == 0 ? 8 : 7) : s;
        for (size_t i = 0; i < t.size(); i++)
            if (t[i] == '%' && i + 2 < t.size() && std::isxdigit(static_cast<unsigned char>(t[i + 1])) &&
                std::isxdigit(static_cast<unsigned char>(t[i + 2]))) {
                o += char(std::stoi(t.substr(i + 1, 2), nullptr, 16));
                i += 2;
            } else
                o += t[i] == '\\' ? '/' : t[i];
        return o;
    }
    std::string locate(const std::string& raw) {
        std::error_code e;
        for (const std::string& name : {raw, plain(raw)}) {
            try {
                fs::path p = fs::u8path(name);
                if (fs::is_regular_file(folder_ / p, e)) return (folder_ / p).u8string(); // also absolute paths
            } catch (const std::exception&) { // not valid UTF-8
            }
        }
        if (!indexed_) {
            indexed_ = true;
            index(folder_);
            // "source/model.fbx" next to "textures/...", a common layout of downloads
            for (const char* n : {"textures", "Textures", "texture", "tex", "maps", "images"})
                index(folder_ / ".." / n);
        }
        std::string file = lower(plain(raw));
        file = file.substr(file.find_last_of('/') + 1);
        auto it = files_.find(file);
        if (it != files_.end()) return it->second;
        std::string stem = file.substr(0, file.find_last_of('.'));
        for (const char* x : {".png", ".jpg", ".jpeg", ".tga", ".dds", ".bmp"}) {
            it = files_.find(stem + x);
            if (it != files_.end()) return it->second;
        }
        return "";
    }
    void index(const fs::path& root) {
        std::error_code e;
        if (root.empty() || !fs::is_directory(root, e)) return;
        size_t n = 0;
        fs::recursive_directory_iterator i(root, fs::directory_options::skip_permission_denied, e), end;
        for (; !e && i != end && n < 50000; i.increment(e), n++) {
            if (i.depth() > 3) i.disable_recursion_pending();
            std::error_code f;
            if (i->is_regular_file(f)) files_.emplace(lower(i->path().filename().u8string()), i->path().u8string());
        }
    }
    const aiScene* scene_;
    fs::path folder_;
    std::map<std::string, int> known_;
    std::unordered_map<std::string, std::string> files_;
    bool indexed_ = false;
};

// ---------------------------------------------------------------------------------- the reader
class Reader {
public:
    Reader(const std::string& path, const std::string& shown, const ImportOptions& o, bool blender)
        : path_(path), shown_(shown), o_(o), blender_(blender), memory_(std::make_shared<Memory>()) {
        type_ = lower(fs::u8path(path).extension().u8string());
        gltf_ = type_ == ".glb" || type_ == ".gltf" || type_ == ".vrm";
        light_ = blender ? .683f : 1; // Blender counts in watts: 683 lumens each
    }

    SceneData read() {
        say("Reading the file");
        importer_.SetProgressHandler(new Cancel(o_.cancel));
        importer_.SetPropertyInteger(AI_CONFIG_PP_SBP_REMOVE, aiPrimitiveType_POINT | aiPrimitiveType_LINE);
        // Not aiProcess_FindInvalidData: it drops a whole mesh for one bad number. append() deals with those.
        // Not aiProcess_GenSmoothNormals: it takes 20 seconds for 5 million triangles, smooth() takes one.
        // Not aiProcess_TransformUVCoords: it forgets rotations below zero, so all of the common ones in glTF. See place()
        unsigned steps = aiProcess_Triangulate | aiProcess_SortByPType;
        s_ = importer_.ReadFile(path_, steps);
        stop();
        if (!s_ || !s_->mRootNode) {
            std::string why = importer_.GetErrorString();
            if (why.empty() || why.rfind("No suitable reader", 0) == 0)
                why = "This is not a scene that can be read, or the file is damaged";
            else if (why.rfind("No meshes remaining", 0) == 0)
                why = "The file contains only points or lines, no surfaces";
            throw Unreadable(why);
        }
        walk(s_->mRootNode, glm::mat4(1), 0);
        if (uses_.empty()) fail("The file contains no surfaces");
        pose();
        measure();
        pictures_ = std::make_unique<Pictures>(s_, path_);
        say("Preparing materials and textures");
        materials();
        stop();
        say("Preparing geometry");
        geometry();
        lamps();
        importer_.FreeScene(); // the pictures are compressed by now, the triangles copied
        s_ = nullptr;
        stop();
        finish();
        return std::move(d_);
    }

private:
    void say(const std::string& s) const {
        if (o_.progress) o_.progress(s);
    }
    void stop() const {
        if (o_.cancel && *o_.cancel) fail("Cancelled");
    }

    // ---- nodes
    struct Use {
        std::vector<unsigned> meshes;
        glm::mat4 world;
    };
    void walk(const aiNode* n, glm::mat4 world, int depth) {
        if (depth > 2000) return;
        world = world * mat(n->mTransformation);
        nodes_.emplace(n->mName.C_Str(), world);
        std::string name = lower(n->mName.C_Str());
        bool backdrop = false; // a painted sky would lock out the light
        for (const char* k : {"skybox", "skydome", "skysphere", "sky_box", "sky_dome", "sky_sphere"})
            backdrop |= name.find(k) != std::string::npos;
        Use u;
        u.world = world;
        for (unsigned i = 0; i < n->mNumMeshes; i++) {
            const aiMesh* m = s_->mMeshes[n->mMeshes[i]];
            if ((m->mPrimitiveTypes & aiPrimitiveType_TRIANGLE) && m->mNumFaces && m->mNumVertices)
                u.meshes.push_back(n->mMeshes[i]);
        }
        if (backdrop && !u.meshes.empty())
            backdrops_++;
        else if (!u.meshes.empty())
            uses_.push_back(std::move(u));
        for (unsigned i = 0; i < n->mNumChildren; i++) walk(n->mChildren[i], world, depth + 1);
    }

    // ---- characters: move every vertex to where the bones hold it
    void pose() {
        for (const Use& u : uses_)
            for (unsigned i : u.meshes) {
                const aiMesh* m = s_->mMeshes[i];
                if (!m->mNumBones || posed_.count(i)) continue;
                std::vector<glm::mat4> sum(m->mNumVertices, glm::mat4(0));
                std::vector<float> weight(m->mNumVertices, 0);
                for (unsigned b = 0; b < m->mNumBones; b++) {
                    const aiBone* bone = m->mBones[b];
                    auto it = nodes_.find(bone->mName.C_Str());
                    if (it == nodes_.end()) continue;
                    glm::mat4 t = it->second * mat(bone->mOffsetMatrix);
                    for (unsigned w = 0; w < bone->mNumWeights; w++) {
                        const aiVertexWeight& v = bone->mWeights[w];
                        if (v.mVertexId >= m->mNumVertices) continue;
                        sum[v.mVertexId] += t * float(v.mWeight);
                        weight[v.mVertexId] += float(v.mWeight);
                    }
                }
                for (size_t v = 0; v < sum.size(); v++)
                    sum[v] = weight[v] > 1e-4f ? sum[v] * (1 / weight[v]) : u.world;
                posed_[i] = std::move(sum);
            }
    }

    // ---- units and the direction that points up
    void measure() {
        glm::vec3 lo(1e30f), hi(-1e30f);
        std::map<unsigned, std::pair<glm::vec3, glm::vec3>> boxes;
        auto grow = [&](glm::vec3 p) {
            if (!finite(p)) return;
            lo = glm::min(lo, p);
            hi = glm::max(hi, p);
        };
        for (const Use& u : uses_)
            for (unsigned i : u.meshes) {
                const aiMesh* m = s_->mMeshes[i];
                auto p = posed_.find(i);
                if (p != posed_.end()) {
                    for (unsigned v = 0; v < m->mNumVertices; v++)
                        grow(glm::vec3(p->second[v] * glm::vec4(vec(m->mVertices[v]), 1)));
                    continue;
                }
                auto b = boxes.find(i);
                if (b == boxes.end()) {
                    std::pair<glm::vec3, glm::vec3> x(glm::vec3(1e30f), glm::vec3(-1e30f));
                    for (unsigned v = 0; v < m->mNumVertices; v++) {
                        glm::vec3 q = vec(m->mVertices[v]);
                        if (!finite(q)) continue;
                        x.first = glm::min(x.first, q);
                        x.second = glm::max(x.second, q);
                    }
                    b = boxes.emplace(i, x).first;
                }
                if (b->second.first.x > b->second.second.x) continue;
                for (int c = 0; c < 8; c++) {
                    glm::vec3 q(c & 1 ? b->second.first.x : b->second.second.x,
                                c & 2 ? b->second.first.y : b->second.second.y,
                                c & 4 ? b->second.first.z : b->second.second.z);
                    grow(glm::vec3(u.world * glm::vec4(q, 1)));
                }
            }
        if (lo.x > hi.x) fail("The file contains no usable surfaces");
        const float size = most(hi - lo);
        float unit = 1;
        const bool stated = gltf_ || type_ == ".dae" || type_ == ".fbx";
        if (type_ == ".fbx")
            unit = .01f; // Assimp turns every FBX into centimeters
        else if (type_ == ".stl" || type_ == ".3mf")
            unit = .001f;
        else if (!stated)
            unit = size > 20000 ? .001f : size > 200 ? .01f : 1;
        if (!(size > 0))
            unit = 1;
        else if (size * unit < .03f || size * unit > 20000) {
            unit = 2 / size;
            d_.notes.push_back("The file's size makes no sense in meters, so the scene was made 2 m large");
        } else if (!stated)
            d_.notes.push_back("This kind of file does not state its unit; assumed " +
                               std::string(unit == 1 ? "meters" : unit == .01f ? "centimeters" : "millimeters"));
        bool z = type_ == ".stl" || type_ == ".3mf";
        if (type_ == ".ply" && !o_.up && hi.z - lo.z < .5f * std::min(hi.x - lo.x, hi.y - lo.y)) {
            z = true; // such files come both ways, but a floor is wider than what stands on it
            d_.notes.push_back("This kind of file does not state its upright axis; by its shape it is Z");
        }
        if (o_.up) z = o_.up == 2;
        glm::mat4 turn(1);
        if (z) turn = glm::mat4(1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1);
        scale_ = unit * o_.scale;
        lampRadius_ = std::min(.04f, size * scale_ * .015f);
        glm::vec3 shift(0);
        glm::vec3 middle = (lo + hi) * .5f;
        // Maps and building models may sit thousands of kilometers from the origin, where numbers get coarse
        if (glm::length(middle) > 20 * size && glm::length(middle) * scale_ > 1000) shift = -middle;
        root_ = glm::scale(turn, glm::vec3(scale_)) * glm::translate(glm::mat4(1), shift);
    }

    // ---- materials
    int job(TextureJob j) {
        for (size_t i = 0; i < memory_->jobs.size(); i++)
            if (memory_->jobs[i].same(j)) {
                memory_->jobs[i].preview |= j.preview;
                return int(i);
            }
        memory_->jobs.push_back(std::move(j));
        return int(memory_->jobs.size()) - 1;
    }
    // The first picture of a material decides where all of them lie
    int picture(const aiMaterial* m, std::initializer_list<aiTextureType> types, Look* l = nullptr,
                aiTextureType* found = nullptr) {
        for (aiTextureType t : types) {
            aiString file;
            if (m->GetTexture(t, 0, &file) != AI_SUCCESS || !file.length) continue;
            if (found) *found = t;
            const int id = pictures_->find(file);
            if (l && l->uv < 0 && id >= 0) {
                l->uv = 0;
                m->Get(AI_MATKEY_UVWSRC(t, 0), l->uv);
                l->moved = m->Get(AI_MATKEY_UVTRANSFORM(t, 0), l->move) == AI_SUCCESS;
                const float all[] = {l->move.mTranslation.x, l->move.mTranslation.y, l->move.mScaling.x, l->move.mScaling.y,
                                     l->move.mRotation};
                for (float x : all) l->moved &= std::isfinite(x);
            }
            return id;
        }
        return -1;
    }
    Look read(const aiMaterial* m) {
        Look l;
        Material& o = l.m;
        aiString text;
        if (m->Get(AI_MATKEY_NAME, text) == AI_SUCCESS) l.name = text.C_Str();
        aiColor4D c4(.8f, .8f, .8f, 1);
        aiColor3D c(.8f, .8f, .8f), e(0, 0, 0), k(0, 0, 0);
        float alpha = 1, x;
        if (m->Get(AI_MATKEY_BASE_COLOR, c4) == AI_SUCCESS)
            c = {c4.r, c4.g, c4.b};
        else
            m->Get(AI_MATKEY_COLOR_DIFFUSE, c);
        m->Get(AI_MATKEY_COLOR_EMISSIVE, e);
        const bool hasSpecular = m->Get(AI_MATKEY_COLOR_SPECULAR, k) == AI_SUCCESS;
        m->Get(AI_MATKEY_OPACITY, alpha);
        o.texBase = o.texNrm = o.texRM = -1;
        o.trans = glm::vec3(1);
        o.nrmScale = 1;
        o.spec = .5f;

        // color, opacity
        TextureJob color;
        color.a = picture(m, {aiTextureType_BASE_COLOR, aiTextureType_DIFFUSE}, &l);
        aiString mode;
        const bool states = m->Get(AI_MATKEY_GLTF_ALPHAMODE, mode) == AI_SUCCESS;
        float transmission = 0;
        m->Get(AI_MATKEY_TRANSMISSION_FACTOR, transmission);
        if (states) {
            std::string a = mode.C_Str();
            l.mask = a == "MASK";
            l.blend = a == "BLEND";
            o.cut = .5f;
            if (l.mask) m->Get(AI_MATKEY_GLTF_ALPHACUTOFF, o.cut);
            if (l.mask) o.cut = std::clamp(o.cut / std::max(alpha, .01f), .004f, 1.f);
            l.mayCut = l.blend && alpha >= .95f;
            color.alpha = l.mask || l.blend;
        } else {
            if (alpha <= .001f) alpha = 1; // several exporters write opacity as transparency
            color.b = picture(m, {aiTextureType_OPACITY}, &l);
            if (color.b == color.a) color.b = -1;
            l.blend = alpha < .95f;
            l.mayCut = color.alpha = true;
            o.cut = .5f;
        }
        l.glass = transmission >= .5f || (l.blend && alpha < .95f);
        color.preview = l.glass;
        if (color.a >= 0 || color.b >= 0) l.color = job(color);
        o.base = glm::clamp(vec(c), glm::vec3(0), glm::vec3(1));
        if (!gltf_ && color.a >= 0 && most(o.base) < .02f) o.base = glm::vec3(1); // black times a picture
        if (l.glass) {
            if (transmission >= .5f) {
                o.trans = o.base;
                aiColor3D tint(1, 1, 1);
                float far = 0, thick = 0;
                m->Get(AI_MATKEY_VOLUME_ATTENUATION_COLOR, tint);
                m->Get(AI_MATKEY_VOLUME_ATTENUATION_DISTANCE, far);
                m->Get(AI_MATKEY_VOLUME_THICKNESS_FACTOR, thick);
                if (far > 0 && far < 1e10f && thick > 0)
                    o.trans *= glm::pow(glm::max(vec(tint), glm::vec3(.001f)), glm::vec3(std::min(thick / far, 4.f)));
            } else
                o.trans = glm::vec3(1 - alpha) + alpha * o.base;
        }

        // roughness, metal
        TextureJob rm;
        rm.kind = TextureJob::RoughMetal;
        aiTextureType which = aiTextureType_NONE;
        rm.a = picture(m, {aiTextureType_DIFFUSE_ROUGHNESS, aiTextureType_GLTF_METALLIC_ROUGHNESS}, &l, &which);
        rm.b = picture(m, {aiTextureType_METALNESS, aiTextureType_GLTF_METALLIC_ROUGHNESS}, &l);
        if (gltf_ || which == aiTextureType_GLTF_METALLIC_ROUGHNESS || (rm.a >= 0 && rm.a == rm.b)) {
            rm.channelA = 1;
            rm.channelB = 2;
        }
        float rough = 1, metal = 0, gloss, shine = 0;
        if (m->Get(AI_MATKEY_GLOSSINESS_FACTOR, gloss) == AI_SUCCESS) {
            rough = 1 - gloss;
            glm::vec3 s = vec(k);
            if (lum(s) > .25f && lum(s) > lum(o.base) && color.a < 0) {
                metal = 1;
                o.base = s;
            }
            rm.a = rm.b = -1;
        } else if (m->Get(AI_MATKEY_ROUGHNESS_FACTOR, rough) == AI_SUCCESS) {
            m->Get(AI_MATKEY_METALLIC_FACTOR, metal);
            if (!gltf_ && rm.a >= 0 && rough <= 0) rough = 1;
            if (!gltf_ && rm.b >= 0 && metal <= 0) metal = 1;
        } else {
            m->Get(AI_MATKEY_SHININESS, shine);
            rough = hasSpecular && most(vec(k)) <= 0 ? 1 : std::pow(2 / (std::max(shine, 0.f) + 2), .25f);
            if (rm.a >= 0) rough = 1;
            if (m->Get(AI_MATKEY_METALLIC_FACTOR, metal) != AI_SUCCESS) metal = rm.b >= 0 ? 1.f : 0.f;
            if (color.a < 0 && metal <= 0 && lum(vec(k)) > .3f && lum(o.base) < .05f) {
                metal = 1;
                o.base = glm::clamp(vec(k), glm::vec3(0), glm::vec3(1));
            }
        }
        rough = std::clamp(rough, 0.f, 1.f);
        metal = std::clamp(metal, 0.f, 1.f);
        o.rough0 = rough;
        o.metal0 = metal;
        if (rm.a >= 0 || rm.b >= 0) l.rm = job(rm);
        if (m->Get(AI_MATKEY_REFRACTI, x) == AI_SUCCESS && x > 1.01f && x < 3)
            o.spec = std::min((x - 1) * (x - 1) / ((x + 1) * (x + 1)) / .08f, 1.f);
        int shading = 0;
        if (m->Get(AI_MATKEY_SHADING_MODEL, shading) == AI_SUCCESS && shading == aiShadingMode_Unlit) {
            o.rough0 = 1; // scans with baked light
            o.metal0 = 0;
        }

        // small detail
        TextureJob normal;
        normal.kind = TextureJob::Normal;
        aiTextureType kind = aiTextureType_NONE;
        normal.a = picture(m, {aiTextureType_NORMALS, aiTextureType_NORMAL_CAMERA, aiTextureType_HEIGHT}, &l, &kind);
        if (normal.a >= 0) {
            l.normal = job(normal);
            if (m->Get(AI_MATKEY_GLTF_TEXTURE_SCALE(kind, 0), x) == AI_SUCCESS ||
                (kind == aiTextureType_HEIGHT && m->Get(AI_MATKEY_BUMPSCALING, x) == AI_SUCCESS && x > 0))
                o.nrmScale = std::clamp(x, -4.f, 4.f);
        }

        // glow
        TextureJob glow;
        glow.a = picture(m, {aiTextureType_EMISSIVE, aiTextureType_EMISSION_COLOR}, &l);
        glow.preview = true;
        float strength = 1;
        m->Get(AI_MATKEY_EMISSIVE_INTENSITY, strength);
        o.emission = glm::max(vec(e), glm::vec3(0)) * std::max(strength, 0.f) * light_;
        if (!gltf_ && glow.a >= 0 && most(o.emission) <= 0) o.emission = glm::vec3(light_);
        if (l.glass || !finite(o.emission) || lum(o.emission) < 1e-4f) o.emission = glm::vec3(0);
        o.emission = glm::min(o.emission, glm::vec3(6e4f));
        if (glow.a >= 0 && most(o.emission) > 0) l.glow = job(glow);
        l.shines = l.glow < 0 && (lum(o.emission) >= .05f || (most(o.emission) > 0 && most(o.base) < .01f && l.color < 0));
        if (l.name.rfind("rt one-sided", 0) == 0) o.flags |= MAT_ONE_SIDED; // written by tools/blender/to_glb.py
        return l;
    }
    int add(const Material& m) {
        d_.materials.push_back(m);
        if (d_.materials.size() > 65535) fail("The scene has more than 65535 materials");
        return int(d_.materials.size()) - 1;
    }
    void materials() {
        looks_.resize(std::max(1u, s_->mNumMaterials));
        for (const Use& u : uses_)
            for (unsigned i : u.meshes) {
                Look& l = looks_[material(i)];
                if (l.used) continue;
                if (material(i) < s_->mNumMaterials)
                    l = read(s_->mMaterials[material(i)]);
                else {
                    l.m.base = glm::vec3(.8f);
                    l.m.rough0 = .7f;
                    l.m.spec = .5f;
                    l.m.trans = glm::vec3(1);
                    l.m.nrmScale = 1;
                    l.m.texBase = l.m.texNrm = l.m.texRM = -1;
                }
                l.used = true;
            }
        auto& jobs = memory_->jobs;
        int side = runTextureJobs(pictures_->list, jobs, o_.textureBudget, 4096, o_.cancel);
        stop();
        if (!jobs.empty() && side < 4096)
            d_.notes.push_back("Textures were reduced to " + std::to_string(side) + " pixels to fit the graphics card");
        std::vector<int> slot(jobs.size(), -1);
        std::set<std::string> lost;
        for (size_t i = 0; i < jobs.size(); i++) {
            TextureJob& j = jobs[i];
            if (!j.ok) {
                for (int s : {j.a, j.b})
                    if (s >= 0) lost.insert(pictures_->list[size_t(s)].name);
                continue;
            }
            slot[i] = int(d_.textures.size());
            d_.textures.push_back({j.format, j.width, j.height, j.mips, j.bytes.data(), j.bytes.size()});
        }
        if (!lost.empty()) {
            std::string text = std::to_string(lost.size()) + (lost.size() == 1 ? " texture" : " textures") +
                               " could not be read: ";
            int n = 0;
            for (const std::string& f : lost) {
                if (n == 4) {
                    text += ", ...";
                    break;
                }
                text += (n++ ? ", " : "") + f.substr(f.find_last_of("/\\") + 1);
            }
            d_.notes.push_back(text);
        }
        auto texture = [&](int job) { return job < 0 ? -1 : slot[size_t(job)]; };
        for (Look& l : looks_) {
            if (!l.used) continue;
            Material& m = l.m;
            m.texBase = texture(l.color);
            m.texNrm = texture(l.normal);
            m.texRM = texture(l.rm);
            if (m.texRM >= 0) {
                m.rough1 = m.rough0;
                m.metal1 = m.metal0;
                m.rough0 = m.metal0 = 0;
            }
            if (l.glass) {
                if (m.texBase >= 0) { // glass has one color, so take the average of the picture
                    glm::vec3 sum(0);
                    const Picture& p = jobs[size_t(l.color)].small;
                    for (size_t i = 0; i < p.rgba.size(); i += 4)
                        sum += glm::pow(glm::vec3(p.rgba[i], p.rgba[i + 1], p.rgba[i + 2]) / 255.f, glm::vec3(2.2f));
                    if (p.valid()) m.trans *= sum / float(p.rgba.size() / 4);
                }
                m.trans = glm::clamp(m.trans, glm::vec3(.002f), glm::vec3(1));
                m.flags |= MAT_GLASS;
            } else if (m.texBase >= 0 && (l.mask || (l.mayCut && jobs[size_t(l.color)].transparent)))
                m.flags |= MAT_CUTOUT;
            int glow = texture(l.glow);
            if (glow >= 0) {
                Material lamp = m;
                lamp.base = glm::vec3(1);
                lamp.texBase = glow;
                lamp.texNrm = lamp.texRM = -1;
                lamp.flags = (m.flags & MAT_ONE_SIDED) | MAT_EMIS_TEX;
                l.lamp = add(lamp);
                m.flags |= uint32_t(glow + 1) << MAT_GLOW_SHIFT;
            } else if (l.glow >= 0) // the picture is missing: better dark than glowing all over
                m.emission = glm::vec3(0);
            l.plain = add(m);
        }
    }
    unsigned material(unsigned mesh) const { return s_->mMeshes[mesh]->mMaterialIndex; }

    // ---- triangles
    struct Group { // becomes one mesh of the renderer
        uint32_t first = 0;
        std::vector<uint32_t> index[3];
        std::vector<uint16_t> mat[3];
        size_t triangles() const { return mat[0].size() + mat[1].size() + mat[2].size(); }
    };
    void begin(Group& g) {
        g = Group();
        g.first = uint32_t(memory_->verts.size());
    }
    void end(Group& g, const glm::mat4* world, const std::vector<glm::mat4>* many = nullptr) {
        if (!g.triangles()) return;
        SceneData::MeshRange r{uint32_t(d_.geoms.size()), 0};
        for (uint32_t c = 0; c < 3; c++) {
            if (g.mat[c].empty()) continue;
            d_.geoms.push_back({g.first, uint32_t(memory_->mat.size()), uint32_t(g.mat[c].size()),
                                uint32_t(memory_->verts.size()) - g.first, c});
            memory_->index.insert(memory_->index.end(), g.index[c].begin(), g.index[c].end());
            memory_->mat.insert(memory_->mat.end(), g.mat[c].begin(), g.mat[c].end());
            r.count++;
        }
        auto place = [&](const glm::mat4& m) {
            SceneData::Instance i;
            i.mesh = uint32_t(d_.meshes.size());
            for (int y = 0; y < 3; y++)
                for (int x = 0; x < 4; x++) i.m[4 * y + x] = m[x][y];
            d_.instances.push_back(i);
        };
        if (many)
            for (const glm::mat4& m : *many) place(m);
        else
            place(world ? *world : glm::mat4(1));
        d_.meshes.push_back(r);
    }
    // From the texture coordinates of the file to those of the renderer, which count from the upper left
    glm::vec2 place(const Look& l, glm::vec2 p) const {
        if (!l.moved) return {p.x, 1 - p.y};
        const glm::vec2 shift(l.move.mTranslation.x, l.move.mTranslation.y), scale(l.move.mScaling.x, l.move.mScaling.y);
        const float c = std::cos(l.move.mRotation), s = std::sin(l.move.mRotation);
        if (gltf_) {
            // KHR_texture_transform is offset + rotation * scale * uv. Assimp packs the offset into its own order of
            // things, so unpack it first
            const float a = shift.x - .5f, b = shift.y + .5f;
            const glm::vec2 whole(scale.x != 0 ? scale.x : 1, scale.y != 0 ? scale.y : 1);
            const glm::vec2 offset = glm::vec2(c * a + s * b, s * a - c * b) * whole + .5f;
            p = glm::vec2(p.x, 1 - p.y) * scale;
            return offset + glm::vec2(c * p.x - s * p.y, s * p.x + c * p.y);
        }
        p += shift - .5f;
        p = glm::vec2(c * p.x - s * p.y, s * p.x + c * p.y) * scale + .5f;
        return {p.x, 1 - p.y};
    }
    // Labels and screens glow like white paper in the sun at most; what glows more was meant as a lamp
    void glows(float flux, float bright) {
        flux_ += flux;
        if (bright > 1.2f * light_) bright_ = true;
    }
    // How a triangle with a glowing picture looks: average brightness and share of it that glows
    glm::vec2 glowOf(const Picture& p, glm::vec2 a, glm::vec2 b, glm::vec2 c) const {
        glm::vec2 e = b - a, f = c - a, s(p.w, p.h);
        float texels = std::abs(e.x * f.y - e.y * f.x) * s.x * s.y;
        int n = std::clamp(int(std::sqrt(texels * .5f)) + 1, 2, 24);
        float sum = 0, peak = 0;
        std::vector<float>& v = scratch_;
        v.clear();
        for (int i = 0; i < n; i++)
            for (int j = 0; i + j < n; j++) {
                glm::vec2 q = a + e * ((i + .33f) / n) + f * ((j + .33f) / n);
                q -= glm::floor(q);
                const uint8_t* t = p.at(std::min(int(q.x * p.w), p.w - 1), std::min(int(q.y * p.h), p.h - 1));
                float l = std::pow(lum(glm::vec3(t[0], t[1], t[2]) / 255.f), 2.2f);
                v.push_back(l);
                sum += l;
                peak = std::max(peak, l);
            }
        int lit = 0;
        for (float l : v) lit += l > .2f * peak && l > .01f;
        return {sum / v.size(), float(lit) / v.size()};
    }
    // Most formats repeat a vertex for every triangle. Assimp can merge them too, but takes minutes for large files.
    // Fills same_: where each vertex of the mesh went.
    void weld(size_t first) {
        auto& v = memory_->verts;
        const size_t n = v.size() - first;
        size_t slots = 16;
        while (slots < n * 2) slots *= 2;
        table_.assign(slots, 0xFFFFFFFFu);
        same_.resize(n);
        uint32_t kept = 0;
        for (size_t i = 0; i < n; i++) {
            const Vertex x = v[first + i];
            uint32_t w[sizeof(Vertex) / 4];
            memcpy(w, &x, sizeof x);
            uint64_t h = 14695981039346656037ull;
            for (uint32_t k : w) h = (h ^ k) * 1099511628211ull;
            h ^= h >> 29;
            for (size_t s = size_t(h) & (slots - 1);; s = (s + 1) & (slots - 1)) {
                if (table_[s] == 0xFFFFFFFFu) {
                    v[first + kept] = x;
                    table_[s] = same_[i] = kept++;
                    break;
                }
                if (!memcmp(&v[first + table_[s]], &x, sizeof x)) {
                    same_[i] = table_[s];
                    break;
                }
            }
        }
        v.resize(first + kept);
    }
    // Normals for a mesh without any: the average of the triangles around a corner, as far as they differ by less than
    // 40 degrees. Corners that need different normals get vertices of their own; corner_ has the new numbers.
    void smooth(const aiMesh* m, size_t first, bool mirrored) {
        auto& verts = memory_->verts;
        const size_t n = m->mNumVertices;
        // which vertices share a place?
        size_t slots = 16;
        while (slots < n * 2) slots *= 2;
        table_.assign(slots, 0xFFFFFFFFu);
        same_.resize(n);
        for (size_t i = 0; i < n; i++) {
            const glm::vec3 x = verts[first + i].pos + 0.f; // turns -0 into 0
            uint32_t w[3];
            memcpy(w, &x, 12);
            uint64_t h = 14695981039346656037ull;
            for (uint32_t k : w) h = (h ^ k) * 1099511628211ull;
            h ^= h >> 29;
            for (size_t s = size_t(h) & (slots - 1);; s = (s + 1) & (slots - 1)) {
                if (table_[s] == 0xFFFFFFFFu) table_[s] = uint32_t(i);
                if (verts[first + table_[s]].pos == verts[first + i].pos) {
                    same_[i] = table_[s];
                    break;
                }
            }
        }
        // the triangles around each place
        std::vector<glm::vec3> flat(m->mNumFaces, glm::vec3(0));
        std::vector<uint32_t> from(n + 1, 0);
        auto good = [&](const aiFace& f) {
            return f.mNumIndices == 3 && f.mIndices[0] < n && f.mIndices[1] < n && f.mIndices[2] < n &&
                   !((broken_[f.mIndices[0]] | broken_[f.mIndices[1]] | broken_[f.mIndices[2]]) & BAD_PLACE);
        };
        for (unsigned f = 0; f < m->mNumFaces; f++) {
            const aiFace& x = m->mFaces[f];
            if (!good(x)) continue;
            const glm::vec3 a = verts[first + x.mIndices[0]].pos;
            flat[f] = glm::cross(verts[first + x.mIndices[1]].pos - a, verts[first + x.mIndices[2]].pos - a) * (mirrored ? -1.f : 1.f);
            for (int k = 0; k < 3; k++) from[same_[x.mIndices[k]] + 1]++;
        }
        for (size_t i = 0; i < n; i++) from[i + 1] += from[i];
        std::vector<uint32_t> around(from[n]), fill(from.begin(), from.end() - 1);
        for (unsigned f = 0; f < m->mNumFaces; f++)
            if (good(m->mFaces[f]))
                for (int k = 0; k < 3; k++) around[fill[same_[m->mFaces[f].mIndices[k]]]++] = f;
        // a normal for each corner
        corner_.assign(size_t(m->mNumFaces) * 3, 0);
        std::vector<uint32_t> next(n, 0); // vertex -> its next copy, 0 at the end
        std::vector<uint8_t> used(n, 0);
        const float limit = std::cos(40 * PI / 180);
        for (unsigned f = 0; f < m->mNumFaces; f++) {
            const aiFace& x = m->mFaces[f];
            if (!good(x)) continue;
            const float size = glm::length(flat[f]);
            for (int k = 0; k < 3; k++) {
                const uint32_t v = x.mIndices[k], place = same_[v], begin = from[place], end = from[place + 1];
                glm::vec3 sum(0);
                const uint32_t step = (end - begin) / 256 + 1; // the tip of a cone can have thousands
                for (uint32_t i = begin; i < end; i += step) {
                    const glm::vec3& g = flat[around[i]];
                    if (glm::dot(g, flat[f]) >= limit * size * glm::length(g)) sum += g;
                }
                if (!(glm::length(sum) > 0)) sum = size > 0 ? flat[f] : glm::vec3(0, 1, 0);
                const uint32_t packed = packNormal(sum);
                uint32_t at = v;
                if (!used[v]) {
                    used[v] = 1;
                    verts[first + v].nrm = packed;
                } else
                    while (verts[first + at].nrm != packed) {
                        if (next[at]) {
                            at = next[at];
                            continue;
                        }
                        Vertex copy = verts[first + v];
                        copy.nrm = packed;
                        next[at] = uint32_t(verts.size() - first);
                        at = next[at];
                        verts.push_back(copy);
                        next.push_back(0);
                    }
                corner_[size_t(f) * 3 + k] = at;
            }
        }
    }
    // Appends one mesh of the file. "copies": how often it is placed, with the scale of each place.
    void append(Group& g, unsigned id, const glm::mat4& world, float copies) {
        const aiMesh* m = s_->mMeshes[id];
        Look& l = looks_[material(id)];
        const auto posed = posed_.find(id);
        const glm::mat3 cofactor = (glm::determinant(glm::mat3(world)) < 0 ? -1.f : 1.f) * glm::mat3(glm::cross(glm::vec3(world[1]), glm::vec3(world[2])),
                                             glm::cross(glm::vec3(world[2]), glm::vec3(world[0])),
                                             glm::cross(glm::vec3(world[0]), glm::vec3(world[1])));
        const aiVector3D* uv = l.uv >= 0 && l.uv < AI_MAX_NUMBER_OF_TEXTURECOORDS && m->mTextureCoords[l.uv]
                                   ? m->mTextureCoords[l.uv]
                                   : m->mTextureCoords[0];
        auto& verts = memory_->verts;
        const uint32_t start = uint32_t(verts.size()) - g.first;
        if (verts.size() + m->mNumVertices > 0xFFFFFFF0ull) fail("The scene has too many vertices");
        broken_.assign(m->mNumVertices, 0);
        bool repair = false;
        for (unsigned v = 0; v < m->mNumVertices; v++) {
            glm::vec3 p = vec(m->mVertices[v]), n = m->mNormals ? vec(m->mNormals[v]) : glm::vec3(0, 1, 0);
            if (posed != posed_.end()) {
                const glm::mat4 t = root_ * posed->second[v];
                p = glm::vec3(t * glm::vec4(p, 1));
                n = glm::vec3(t * glm::vec4(n, 0));
            } else {
                p = glm::vec3(world * glm::vec4(p, 1));
                n = cofactor * n;
            }
            const float length = glm::length(n);
            if (!m->mNormals)
                n = glm::vec3(0, 1, 0); // smooth() finds them
            else if (length > 0 && std::isfinite(length))
                n /= length;
            else {
                n = glm::vec3(0, 1, 0);
                broken_[v] |= BAD_NORMAL;
                repair = true;
            }
            if (!finite(p)) broken_[v] |= BAD_PLACE;
            glm::vec2 t(0);
            if (uv && std::isfinite(uv[v].x) && std::isfinite(uv[v].y)) t = place(l, {uv[v].x, uv[v].y});
            verts.push_back({finite(p) ? p : glm::vec3(0), packNormal(n), t});
        }
        if (repair) { // the average of the triangles around the corner
            std::vector<glm::vec3> sum(m->mNumVertices, glm::vec3(0));
            for (unsigned f = 0; f < m->mNumFaces; f++) {
                const aiFace& face = m->mFaces[f];
                if (face.mNumIndices != 3) continue;
                const unsigned* q = face.mIndices;
                if (q[0] >= m->mNumVertices || q[1] >= m->mNumVertices || q[2] >= m->mNumVertices) continue;
                const glm::vec3 a = verts[g.first + start + q[0]].pos;
                const glm::vec3 n = glm::cross(verts[g.first + start + q[1]].pos - a, verts[g.first + start + q[2]].pos - a);
                if ((broken_[q[0]] | broken_[q[1]] | broken_[q[2]]) & BAD_PLACE) continue;
                for (int k = 0; k < 3; k++) sum[q[k]] += n;
            }
            for (unsigned v = 0; v < m->mNumVertices; v++) {
                const float length = glm::length(sum[v]);
                if (broken_[v] & BAD_NORMAL && length > 0 && std::isfinite(length))
                    verts[g.first + start + v].nrm = packNormal(sum[v] * (glm::determinant(glm::mat3(world)) < 0 ? -1.f : 1.f));
            }
        }
        corner_.clear();
        if (!m->mNormals) smooth(m, size_t(g.first) + start, glm::determinant(glm::mat3(world)) < 0);
        if (!gltf_) weld(g.first + start);
        const bool tinted = m->mColors[0] && l.m.texBase < 0 && l.m.texNrm < 0 && l.m.texRM < 0 && l.glow < 0 &&
                            !l.glass && !l.shines;
        if (tinted && l.tinted < 0) {
            Material t = l.m;
            t.texBase = palette();
            l.tinted = add(t);
        }
        const Picture* glow = l.glow >= 0 && l.lamp >= 0 ? &memory_->jobs[size_t(l.glow)].small : nullptr;
        const int plainClass = l.shines ? 2 : l.m.flags & (MAT_GLASS | MAT_CUTOUT) ? 1 : 0;
        const float bright = lum(l.m.emission), sides = l.m.flags & MAT_ONE_SIDED ? 1.f : 2.f;
        std::unordered_map<uint64_t, uint32_t> colored; // vertex and color
        for (unsigned f = 0; f < m->mNumFaces; f++) {
            const aiFace& face = m->mFaces[f];
            if (face.mNumIndices != 3) continue;
            uint32_t q[3] = {face.mIndices[0], face.mIndices[1], face.mIndices[2]};
            if (q[0] >= m->mNumVertices || q[1] >= m->mNumVertices || q[2] >= m->mNumVertices) continue;
            const uint32_t corner[3] = {q[0], q[1], q[2]};
            if ((broken_[q[0]] | broken_[q[1]] | broken_[q[2]]) & BAD_PLACE) continue;
            if (!corner_.empty())
                for (int k = 0; k < 3; k++) q[k] = corner_[size_t(f) * 3 + k];
            if (!gltf_)
                for (uint32_t& i : q) i = same_[i];
            const Vertex a = verts[g.first + start + q[0]], b = verts[g.first + start + q[1]],
                         c = verts[g.first + start + q[2]];
            const float area = glm::length(glm::cross(b.pos - a.pos, c.pos - a.pos)) / 2;
            if (!(area > 0)) continue;
            int cls = plainClass, mt = l.plain;
            if (l.shines) glows(area * PI * bright * sides * copies, bright);
            if (glow) {
                glm::vec2 s = glowOf(*glow, a.uv, b.uv, c.uv);
                if (s.y > .6f && s.x * bright > .01f) {
                    cls = 2;
                    mt = l.lamp;
                    glows(area * PI * bright * s.x * sides * copies, bright);
                }
            }
            if (tinted) {
                glm::vec3 t(0);
                for (uint32_t i : corner) t += glm::vec3(m->mColors[0][i].r, m->mColors[0][i].g, m->mColors[0][i].b) / 3.f;
                t = glm::clamp(t, glm::vec3(0), glm::vec3(1));
                if (gltf_) t = glm::pow(t, glm::vec3(1 / 2.2f)); // glTF stores linear light, the others do not
                glm::uvec3 k = glm::uvec3(t * 63.f + .5f);
                uint32_t key = k.r << 12 | k.g << 6 | k.b;
                glm::vec2 at((k.r << 3 | k.b >> 3) + .5f, (k.g << 3 | (k.b & 7)) + .5f);
                mt = l.tinted;
                for (uint32_t& i : q) {
                    auto it = colored.emplace(uint64_t(i) << 18 | key, uint32_t(verts.size()) - g.first);
                    if (it.second) {
                        Vertex v = verts[g.first + start + i];
                        v.uv = at / float(PALETTE);
                        verts.push_back(v);
                    }
                    i = it.first->second - start;
                }
            }
            for (uint32_t i : q) g.index[cls].push_back(start + i);
            g.mat[cls].push_back(uint16_t(mt));
        }
    }
    int palette() {
        if (palette_ >= 0) return palette_;
        auto& p = memory_->palette;
        p.resize(size_t(PALETTE) * PALETTE * 4);
        for (int y = 0; y < PALETTE; y++)
            for (int x = 0; x < PALETTE; x++) {
                uint8_t* q = &p[4 * (size_t(y) * PALETTE + x)];
                int r = x >> 3, g = y >> 3, b = (x & 7) << 3 | (y & 7);
                q[0] = uint8_t(r * 255 / 63);
                q[1] = uint8_t(g * 255 / 63);
                q[2] = uint8_t(b * 255 / 63);
                q[3] = 255;
            }
        d_.textures.push_back({VK_FORMAT_R8G8B8A8_SRGB, uint32_t(PALETTE), uint32_t(PALETTE), 1, p.data(), p.size()});
        return palette_ = int(d_.textures.size()) - 1;
    }
    void geometry() {
        std::map<std::vector<unsigned>, std::vector<glm::mat4>> places;
        for (const Use& u : uses_) places[u.meshes].push_back(root_ * u.world);
        Group merged;
        begin(merged);
        for (auto& x : places) {
            stop();
            size_t triangles = 0;
            bool posed = false;
            for (unsigned i : x.first) {
                triangles += s_->mMeshes[i]->mNumFaces;
                posed |= posed_.count(i) > 0;
            }
            // Rarely used meshes go into shared world space groups: overlapping boxes slow every ray down
            if (posed || x.second.size() == 1 || (x.second.size() <= 12 && x.second.size() * triangles < 9000)) {
                for (const glm::mat4& w : x.second) {
                    for (unsigned i : x.first) append(merged, i, w, 1);
                    if (posed) break;
                }
                if (merged.triangles() > 2000000) {
                    end(merged, nullptr);
                    begin(merged);
                }
                continue;
            }
            end(merged, nullptr); // vertices of a mesh lie next to each other
            Group own;
            begin(own);
            float grow = 0; // glowing area counts once per copy, with its scale
            for (const glm::mat4& w : x.second) grow += std::pow(std::abs(glm::determinant(glm::mat3(w))), 2 / 3.f);
            for (unsigned i : x.first) append(own, i, glm::mat4(1), grow);
            end(own, nullptr, &x.second);
            begin(merged);
        }
        end(merged, nullptr);
        if (d_.meshes.empty()) fail("The file contains no usable surfaces");
    }

    // ---- lamps without a surface of their own get a small one
    void emit(const std::vector<glm::vec3>& p, const std::vector<glm::uvec3>& t, int material, uint32_t cls) {
        Group g;
        begin(g);
        for (glm::vec3 x : p) memory_->verts.push_back({x, packNormal({0, 1, 0}), {0, 0}});
        for (glm::uvec3 i : t) {
            for (int k = 0; k < 3; k++) g.index[cls].push_back(i[k]);
            g.mat[cls].push_back(uint16_t(material));
        }
        end(g, nullptr);
    }
    int lampMaterial(glm::vec3 radiance) {
        Material m{};
        m.base = glm::vec3(.8f);
        m.emission = glm::min(radiance, glm::vec3(6e4f));
        m.flags = MAT_ONE_SIDED;
        m.rough0 = m.nrmScale = 1;
        m.texBase = m.texNrm = m.texRM = -1;
        m.trans = glm::vec3(1);
        return add(m);
    }
    void lamps() {
        struct Lamp {
            const aiLight* l;
            glm::vec3 at, dir, i; // position, direction, kilocandela
            glm::vec2 size;
            glm::vec3 right;
        };
        std::vector<Lamp> list;
        glm::vec3 sum(0);
        for (unsigned k = 0; k < s_->mNumLights; k++) {
            const aiLight* l = s_->mLights[k];
            auto n = nodes_.find(l->mName.C_Str());
            glm::mat4 w = root_ * (n == nodes_.end() ? glm::mat4(1) : n->second);
            glm::vec3 d = glm::mat3(w) * vec(l->mDirection), c = glm::max(vec(l->mColorDiffuse), glm::vec3(0));
            d = glm::length(d) > 0 ? glm::normalize(d) : glm::vec3(0, -1, 0);
            if (!finite(c) || most(c) <= 0) continue;
            if (l->mType == aiLightSource_DIRECTIONAL) {
                if (!sun_ || lum(c) > lum(sunColor_)) {
                    sun_ = true;
                    sunColor_ = c;
                    d_.sun = Daylight::from(-d);
                }
                continue;
            }
            if (l->mType != aiLightSource_POINT && l->mType != aiLightSource_SPOT && l->mType != aiLightSource_AREA)
                continue;
            Lamp x{l, glm::vec3(w * glm::vec4(vec(l->mPosition), 1)), d, c, {0, 0}, {1, 0, 0}};
            if (l->mType == aiLightSource_AREA) {
                glm::vec3 up = glm::mat3(w) * vec(l->mUp);
                float s = glm::length(glm::vec3(w[0]));
                x.size = glm::max(glm::vec2(l->mSize.x, l->mSize.y) * s, glm::vec2(.02f));
                x.right = glm::cross(d, glm::length(up) > 0 ? up : glm::vec3(0, 1, 0));
                x.right = glm::length(x.right) > 1e-6f ? glm::normalize(x.right) : glm::vec3(1, 0, 0);
            }
            list.push_back(x);
            sum += c;
        }
        // glTF states candela, and a scene that was resized needs more of them. The other formats only state how
        // the lamps compare with each other, so give the whole scene the light of a well-lit room.
        float factor = light_ * .001f * scale_ * scale_;
        if (blender_) factor = light_ * scale_ * scale_;
        if (!gltf_ && lum(sum) > 0) {
            glm::vec3 lo(1e30f), hi(-1e30f);
            for (const SceneData::Instance& i : d_.instances) {
                const SceneData::MeshRange& r = d_.meshes[i.mesh];
                const SceneData::Range& g = d_.geoms[r.first];
                for (uint32_t v = g.vert; v < g.vert + g.vertCount; v++) {
                    glm::vec3 p = memory_->verts[v].pos;
                    glm::vec3 q(i.m[0] * p.x + i.m[1] * p.y + i.m[2] * p.z + i.m[3],
                                i.m[4] * p.x + i.m[5] * p.y + i.m[6] * p.z + i.m[7],
                                i.m[8] * p.x + i.m[9] * p.y + i.m[10] * p.z + i.m[11]);
                    lo = glm::min(lo, q);
                    hi = glm::max(hi, q);
                }
            }
            glm::vec3 e = hi - lo;
            factor = .3f * 2 * (e.x * e.y + e.y * e.z + e.z * e.x) / (4 * PI * lum(sum));
        }
        for (Lamp& x : list) {
            x.i *= factor;
            if (lum(x.i) < 1e-7f) continue;
            lamps_ = true;
            std::vector<glm::vec3> p;
            std::vector<glm::uvec3> t;
            glm::vec3 right = glm::normalize(glm::cross(x.dir, std::abs(x.dir.y) > .99f ? glm::vec3(1, 0, 0) : glm::vec3(0, 1, 0))),
                      up = glm::cross(right, x.dir);
            if (x.l->mType == aiLightSource_AREA) {
                glm::vec3 r = x.right * x.size.x * .5f, u = glm::cross(x.right, x.dir) * x.size.y * .5f;
                p = {x.at - r - u, x.at + r - u, x.at + r + u, x.at - r + u};
                t = {{0, 2, 1}, {0, 3, 2}};
                facing(p, t, x.dir);
                emit(p, t, lampMaterial(x.i / (x.size.x * x.size.y)), 2);
                flux_ += lum(x.i) * PI;
            } else if (x.l->mType == aiLightSource_POINT) {
                ball(x.at, lampRadius_, p, t);
                emit(p, t, lampMaterial(x.i * (4 / area(p, t))), 2); // a few flat faces are less than a sphere
                flux_ += lum(x.i) * 4 * PI;
            } else {
                // A disk at the bottom of a dark tube: the rim cuts the light off at the angle of the cone
                float outer = std::clamp(float(x.l->mAngleOuterCone), .02f, PI), cone = std::tan(std::min(outer, 1.45f));
                float radius = std::min(lampRadius_, .15f * cone), depth = 2 * radius / cone;
                const uint32_t N = 20;
                for (uint32_t k = 0; k < N; k++) {
                    float a = 2 * PI * k / N;
                    p.push_back(x.at + (right * std::cos(a) + up * std::sin(a)) * radius);
                }
                p.push_back(x.at);
                for (uint32_t k = 0; k < N; k++) t.push_back({N, k, (k + 1) % N});
                facing(p, t, x.dir);
                emit(p, t, lampMaterial(x.i / area(p, t)), 2);
                if (outer < 1.4f) {
                    if (tube_ < 0) {
                        Material m{};
                        m.base = glm::vec3(.02f);
                        m.rough0 = .8f;
                        m.nrmScale = 1;
                        m.spec = .2f;
                        m.trans = glm::vec3(1);
                        m.texBase = m.texNrm = m.texRM = -1;
                        tube_ = add(m);
                    }
                    p.clear();
                    t.clear();
                    for (uint32_t k = 0; k < N; k++) {
                        float a = 2 * PI * k / N;
                        glm::vec3 r = (right * std::cos(a) + up * std::sin(a)) * radius * 1.03f;
                        p.push_back(x.at + r - x.dir * (radius * .1f));
                        p.push_back(x.at + r + x.dir * depth);
                    }
                    p.push_back(x.at - x.dir * (radius * .1f)); // closed at the back
                    for (uint32_t k = 0; k < N; k++) {
                        uint32_t a = 2 * k, b = 2 * ((k + 1) % N);
                        t.push_back({a, b, a + 1});
                        t.push_back({b, b + 1, a + 1});
                        t.push_back({a, b, 2 * N});
                    }
                    emit(p, t, tube_, 0);
                }
                flux_ += lum(x.i) * PI * std::sin(std::min(outer, PI / 2)) * std::sin(std::min(outer, PI / 2));
            }
        }
        for (unsigned k = 0; k < s_->mNumCameras && d_.cameras.size() < 60; k++) {
            const aiCamera* c = s_->mCameras[k];
            auto n = nodes_.find(c->mName.C_Str());
            glm::mat4 w = root_ * (n == nodes_.end() ? glm::mat4(1) : n->second);
            glm::vec3 d = glm::mat3(w) * vec(c->mLookAt), eye = glm::vec3(w * glm::vec4(vec(c->mPosition), 1));
            if (!finite(d) || !finite(eye) || glm::length(d) < 1e-12f) continue;
            // Assimp hands over the whole angle, except for FBX, where it is half of it
            float half = float(c->mHorizontalFOV) * (type_ == ".fbx" ? 1.f : .5f),
                  aspect = c->mAspect > .1f ? float(c->mAspect) : gltf_ ? 1.f : 16 / 9.f;
            float t = half > .01f && half < 1.5f ? std::tan(half) / aspect : .4f;
            std::string name = c->mName.length ? c->mName.C_Str() : "Camera " + std::to_string(k + 1);
            d_.cameras.push_back({name, eye, glm::normalize(d), std::clamp(t, .02f, 3.f)});
        }
    }
    static float area(const std::vector<glm::vec3>& p, const std::vector<glm::uvec3>& t) {
        float sum = 0;
        for (glm::uvec3 i : t) sum += glm::length(glm::cross(p[i.y] - p[i.x], p[i.z] - p[i.x])) / 2;
        return sum;
    }
    static void facing(const std::vector<glm::vec3>& p, std::vector<glm::uvec3>& t, glm::vec3 d) {
        for (glm::uvec3& i : t)
            if (glm::dot(glm::cross(p[i.y] - p[i.x], p[i.z] - p[i.x]), d) < 0) std::swap(i.y, i.z);
    }
    static void ball(glm::vec3 at, float r, std::vector<glm::vec3>& p, std::vector<glm::uvec3>& t) {
        const float f = 1.618034f;
        p = {{-1, f, 0}, {1, f, 0}, {-1, -f, 0}, {1, -f, 0}, {0, -1, f}, {0, 1, f},
             {0, -1, -f}, {0, 1, -f}, {f, 0, -1}, {f, 0, 1}, {-f, 0, -1}, {-f, 0, 1}};
        const glm::uvec3 faces[] = {{0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4},
                                    {11, 10, 2}, {10, 7, 6}, {7, 1, 8}, {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8},
                                    {3, 8, 9}, {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}};
        for (glm::uvec3 q : faces) {
            uint32_t n = uint32_t(p.size());
            for (int k = 0; k < 3; k++) p.push_back((p[q[k]] + p[q[(k + 1) % 3]]) * .5f);
            t.insert(t.end(), {{q.x, n, n + 2}, {q.y, n + 1, n}, {q.z, n + 2, n + 1}, {n, n + 1, n + 2}});
        }
        for (glm::vec3& x : p) x = at + glm::normalize(x) * r;
        for (glm::uvec3& i : t)
            if (glm::dot(glm::cross(p[i.y] - p[i.x], p[i.z] - p[i.x]), p[i.x] - at) < 0) std::swap(i.y, i.z);
    }

    // ---- viewpoints, sky, exposure
    void finish() {
        point();
        Framing f = frameScene(d_);
        // The file's cameras first, unless they show nothing
        std::vector<CameraPreset> last;
        bool inside = false;
        for (size_t i = d_.cameras.size(); i-- > 0;)
            if (f.own[i] != Framing::Useful) {
                inside |= f.own[i] == Framing::Inside;
                last.insert(last.begin(), d_.cameras[i]);
                d_.cameras.erase(d_.cameras.begin() + i);
            }
        if (d_.cameras.empty() && !last.empty())
            d_.notes.push_back(inside ? "The file's camera is stuck inside an object, so another view comes first"
                                      : "The file's camera is too far away to see anything, so another view comes first");
        d_.cameras.insert(d_.cameras.end(), f.cameras.begin(), f.cameras.end());
        d_.cameras.insert(d_.cameras.end(), last.begin(), last.end());

        // Light arriving on an average surface, in kilolux. Something that merely glows, such as a screen, counts as
        // the light of the scene in a room, or when it is bright and shines into something like a box. Lamps were put
        // there for that purpose and count sooner.
        glm::vec3 e = f.high - f.low;
        const float walls = std::max(2 * (e.x * e.y + e.y * e.z + e.z * e.x), 1e-6f);
        const bool lit = lamps_ ? flux_ / walls > 1e-4f : flux_ / walls > .02f && (f.inside || (bright_ && f.airy < .4f));
        std::vector<uint8_t> world = readFile(path_ + ".sky"); // written by tools/blender/to_glb.py
        uint32_t w = 0, h = 0;
        if (blender_ && world.size() > 8) {
            memcpy(&w, world.data(), 4);
            memcpy(&h, world.data() + 4, 4);
            if (!w || !h || w > 8192 || h > 4096 || world.size() != 8 + size_t(w) * h * 8) w = h = 0;
        }
        const bool plain = w * h == 1; // a single gray is what every new Blender file has
        d_.imported = true;
        d_.skyShare = .5f;
        d_.exposure = 1;
        d_.speed = std::clamp(glm::length(f.focusHigh - f.focusLow) * .12f, .3f, 60.f);
        if (w && (!plain || (lit && !sun_))) {
            memory_->sky.resize(size_t(w) * h * 4);
            memcpy(memory_->sky.data(), world.data() + 8, memory_->sky.size() * 2);
            if (sun_) addSun(w, h);
            d_.skyWidth = w;
            d_.skyHeight = h;
            d_.skyScale = light_;
            d_.skyTable = {std::min(w, 1024u), std::min(h, 512u)};
        } else {
            memory_->sky = drawDaylight(d_.sun);
            d_.skyWidth = DAYLIGHT_WIDTH;
            d_.skyHeight = DAYLIGHT_HEIGHT;
            d_.skyTable = {DAYLIGHT_WIDTH, DAYLIGHT_HEIGHT};
            d_.daylight = true;
            d_.skyStart = lit && !sun_ ? 0.f : 1.f;
            // A closed room without any lamp stays dark under the brightest sky
            if (flux_ <= 0 && f.inside && f.open < .003f && f.ceiling > .3f) {
                float s = std::clamp(.12f * std::min(f.focusHigh.x - f.focusLow.x, f.focusHigh.z - f.focusLow.z), .1f, 3.f),
                      y = f.middle.y + f.ceiling * .93f;
                std::vector<glm::vec3> p = {{f.middle.x - s, y, f.middle.z - s}, {f.middle.x + s, y, f.middle.z - s},
                                            {f.middle.x + s, y, f.middle.z + s}, {f.middle.x - s, y, f.middle.z + s}};
                std::vector<glm::uvec3> t = {{0, 1, 2}, {0, 2, 3}};
                facing(p, t, {0, -1, 0});
                emit(p, t, lampMaterial(glm::vec3(.3f * walls / (PI * 4 * s * s))), 2);
                d_.notes.push_back("The room is closed and has no lamp, so a panel under the ceiling lights it");
            } else if (!lit)
                d_.notes.push_back("The file has no light of its own, so the built-in daylight is on");
        }
        d_.sky = memory_->sky.data();
        if (backdrops_) d_.notes.push_back("Left out a sky dome, which would have kept the light out");
        point();
        d_.keep = memory_;
    }
    void addSun(uint32_t w, uint32_t h) { // the file has surroundings and a sun: draw one into the other
        const glm::vec3 sun = d_.sun.toSun();
        const float disk = std::cos(std::max(.014f, 2 * PI / w)), solid = 2 * PI * (1 - disk);
        for (uint32_t y = 0; y < h; y++)
            for (uint32_t x = 0; x < w; x++) {
                float p = ((x + .5f) / w - .5f) * 2 * PI, t = (y + .5f) / h * PI;
                if (glm::dot(glm::vec3(std::sin(t) * std::cos(p), std::cos(t), std::sin(t) * std::sin(p)), sun) < disk)
                    continue;
                for (int k = 0; k < 3; k++) {
                    uint16_t& v = memory_->sky[4 * (size_t(y) * w + x) + k];
                    v = glm::packHalf1x16(std::min(glm::unpackHalf1x16(v) + sunColor_[k] / solid, 6e4f));
                }
            }
    }
    void point() { // the vectors may have moved
        d_.verts = memory_->verts.data();
        d_.vertCount = memory_->verts.size();
        d_.indices = memory_->index.data();
        d_.triMat = memory_->mat.data();
        d_.triCount = memory_->mat.size();
    }

    const std::string path_, shown_;
    const ImportOptions& o_;
    std::string type_;
    bool gltf_ = false, blender_ = false, sun_ = false, lamps_ = false, bright_ = false;
    float light_ = 1, scale_ = 1, flux_ = 0;
    float lampRadius_ = .04f; // meters. Lamps without a size become small spheres
    int palette_ = -1, tube_ = -1, backdrops_ = 0;
    glm::vec3 sunColor_{0};
    glm::mat4 root_{1};
    Assimp::Importer importer_;
    const aiScene* s_ = nullptr;
    std::shared_ptr<Memory> memory_;
    std::unique_ptr<Pictures> pictures_;
    std::map<std::string, glm::mat4> nodes_;
    std::map<unsigned, std::vector<glm::mat4>> posed_;
    std::vector<Use> uses_;
    std::vector<Look> looks_;
    mutable std::vector<float> scratch_;
    std::vector<uint32_t> table_, same_;
    enum { BAD_NORMAL = 1, BAD_PLACE = 2 };
    std::vector<uint32_t> corner_; // for each corner of the mesh at hand its vertex, if smooth() has changed them
    std::vector<uint8_t> broken_;  // for each vertex of the mesh at hand
    SceneData d_;
};

} // namespace

SceneData importScene(const std::string& path, const ImportOptions& o) {
    const std::string type = lower(fs::u8path(path).extension().u8string());
    auto one = [&](std::initializer_list<const char*> list) {
        return std::any_of(list.begin(), list.end(), [&](const char* x) { return type == x; });
    };
    if (one({".blend", ".usd", ".usda", ".usdc", ".usdz", ".abc"})) {
        if (type == ".blend" && findBlender(o.blender).empty()) // Assimp reads simple old files
            return Reader(path, path, o, false).read();
        return Reader(convertWithBlender(path, o), path, o, true).read();
    }
    std::string first;
    try {
        return Reader(path, path, o, false).read();
    } catch (const Unreadable& e) {
        first = e.what();
    }
    // Compressed or unusual variants of formats that Blender knows as well
    std::error_code none;
    if (one({".glb", ".gltf", ".fbx", ".dae"}) && fs::file_size(fs::u8path(path), none) > 200 &&
        !findBlender(o.blender).empty()) {
        try {
            return Reader(convertWithBlender(path, o), path, o, true).read();
        } catch (const std::exception& e) {
            if (std::string(e.what()) == "Cancelled") throw;
        }
    }
    fail(first);
}

} // namespace rt
