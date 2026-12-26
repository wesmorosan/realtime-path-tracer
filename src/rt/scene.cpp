// Moves scenes to the graphics card: geometry, light tables, sky and acceleration structures.

#include "scene.h"
#include "../extensions_vk.hpp"
#include <glm/gtc/packing.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <numeric>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace rt {

// Read-only file mapping: the scene is hundreds of megabytes and only ever read once, front to back.
class MappedFile {
public:
#ifdef _WIN32
    explicit MappedFile(const std::string& path) {
        file_ = CreateFileW(std::filesystem::u8path(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, 0, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) fail("Cannot open " + path);
        LARGE_INTEGER s;
        GetFileSizeEx(file_, &s);
        size = size_t(s.QuadPart);
        map_ = CreateFileMappingA(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        data = static_cast<const uint8_t*>(MapViewOfFile(map_, FILE_MAP_READ, 0, 0, 0));
        if (!data) fail("Cannot map " + path);
    }
    ~MappedFile() {
        UnmapViewOfFile(data);
        CloseHandle(map_);
        CloseHandle(file_);
    }
#else
    explicit MappedFile(const std::string& path) {
        int file = open(path.c_str(), O_RDONLY);
        if (file < 0) fail("Cannot open " + path);
        struct stat s {};
        fstat(file, &s);
        size = size_t(s.st_size);
        void* p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, file, 0);
        close(file);
        if (p == MAP_FAILED) fail("Cannot map " + path);
        data = static_cast<const uint8_t*>(p);
    }
    ~MappedFile() { munmap(const_cast<uint8_t*>(data), size); }
#endif
    const uint8_t* data;
    size_t size;

#ifdef _WIN32
private:
    HANDLE file_, map_;
#endif
};

// Maps a packed scene (.rts) into memory. Nothing is copied until the upload.
static SceneData loadPacked(const std::string& path) {
    auto file = std::make_shared<MappedFile>(path);
    const MappedFile& f = *file;
    if (f.size < 8 || memcmp(f.data, "RTS1", 4)) fail(path + " is not a packed scene");
    struct Entry {
        char name[8];
        uint64_t offset, size, count;
    };
    uint32_t n;
    memcpy(&n, f.data + 4, 4);
    const Entry* table = reinterpret_cast<const Entry*>(f.data + 8);
    auto find = [&](const char* name) {
        for (uint32_t i = 0; i < n; i++)
            if (!strncmp(table[i].name, name, 8)) {
                if (table[i].offset + table[i].size > f.size) fail("Truncated scene file");
                return table[i];
            }
        fail(std::string("Scene has no chunk ") + name);
    };
    auto copy = [&](const char* name, auto& out) {
        Entry e = find(name);
        out.resize(e.count);
        if (e.count * sizeof(out[0]) > e.size) fail("Bad chunk size");
        memcpy(out.data(), f.data + e.offset, e.count * sizeof(out[0]));
    };
    SceneData d;
    d.keep = file;
    Entry e = find("VERT");
    d.verts = reinterpret_cast<const Vertex*>(f.data + e.offset);
    d.vertCount = e.count;
    e = find("INDX");
    d.indices = reinterpret_cast<const uint32_t*>(f.data + e.offset);
    d.triCount = e.count;
    d.triMat = reinterpret_cast<const uint16_t*>(f.data + find("TMAT").offset);
    copy("GEOM", d.geoms);
    copy("MESH", d.meshes);
    copy("INST", d.instances);
    copy("MATL", d.materials);
#pragma pack(push, 1)
    struct Tex {
        uint32_t format, width, height, mips;
        uint64_t offset, size;
    };
    struct Cam {
        char name[32];
        float eye[3], dir[3], focal, aperture;
    };
#pragma pack(pop)
    std::vector<Tex> tex;
    copy("TEXH", tex);
    const uint8_t* pixels = f.data + find("TEXD").offset;
    for (const Tex& t : tex)
        d.textures.push_back(
            {VkFormat(t.format), t.width, t.height, t.mips, pixels + t.offset, size_t(t.size)});
    e = find("SKYL");
    if (e.count) {
        memcpy(&d.skyWidth, f.data + e.offset, 4);
        memcpy(&d.skyHeight, f.data + e.offset + 4, 4);
        d.sky = reinterpret_cast<const uint16_t*>(f.data + e.offset + 8);
    }
    std::vector<Cam> cams;
    copy("CAMS", cams);
    for (const Cam& c : cams)
        d.cameras.push_back({c.name,
                             {c.eye[0], c.eye[1], c.eye[2]},
                             {c.dir[0], c.dir[1], c.dir[2]},
                             c.aperture / (2 * c.focal) * 9 / 16});
    d.exposure = 2.5f;
    d.skyScale = .35f;
    d.skyTint = {.62f, .8f, 1.2f}; // dusk: the lamps should win over the sky
    // Newer files can bring their own look: exposure, brightness and tint of the sky
    for (uint32_t i = 0; i < n; i++)
        if (!strncmp(table[i].name, "LOOK", 8) && table[i].size >= 20 && table[i].offset + table[i].size <= f.size) {
            const float* look = reinterpret_cast<const float*>(f.data + table[i].offset);
            d.exposure = look[0];
            d.skyScale = look[1];
            d.skyTint = {look[2], look[3], look[4]};
        }
    return d;
}

// Opens any supported file and picks the reader by its type.
SceneData readScene(const std::string& path, const ImportOptions& options) {
    namespace fs = std::filesystem;
    std::error_code e;
    if (fs::is_directory(fs::u8path(path), e)) fail("This is a folder. Open the scene file inside it");
    if (!fs::is_regular_file(fs::u8path(path), e)) fail("There is no file " + path);
    std::string full = fs::absolute(fs::u8path(path), e).generic_u8string();
    for (char& c : full) c = char(std::tolower(static_cast<unsigned char>(c)));
    auto ends = [&](const std::string& s) {
        return full.size() >= s.size() && full.compare(full.size() - s.size(), s.size(), s) == 0;
    };
    if (ends(".rts")) return loadPacked(path);
    return importScene(path, options);
}

namespace {
struct Temporary { // frees a buffer also when something fails halfway
    Gpu& gpu;
    Buffer& b;
    ~Temporary() {
        if (b.handle) gpu.destroy(b);
    }
};
} // namespace

static std::string gigabytes(double bytes) {
    char b[32];
    snprintf(b, sizeof b, "%.1f GB", bytes / 1073741824);
    return b;
}

// Estimates the memory a scene needs before anything is uploaded.
std::string Scene::obstacle(const Gpu& gpu, const SceneData& d, VkDeviceSize used) {
    // 64 bytes per triangle for the finished acceleration structure
    double n = double(d.vertCount) * sizeof(Vertex) + double(d.triCount) * (12 + 2 + 64);
    size_t largest = 0, lamps = 0;
    for (const auto& m : d.meshes) {
        size_t t = 0;
        for (uint32_t k = 0; k < m.count; k++) t += d.geoms[m.first + k].triCount;
        largest = std::max(largest, t);
    }
    n += std::max(double(largest) * 200, 200e6); // while it is built
    for (const auto& i : d.instances) {
        const auto& m = d.meshes[i.mesh];
        for (uint32_t k = 0; k < m.count; k++)
            if (d.geoms[m.first + k].cls == 2) lamps += d.geoms[m.first + k].triCount;
    }
    n += double(lamps) * (sizeof(Light) + sizeof(Alias)) + d.instances.size() * 256.;
    for (const auto& t : d.textures) n += double(t.size);
    double room = gpu.memorySize() * .88 - double(used);
    if (n > room)
        return "The scene needs about " + gigabytes(n) + " on the graphics card, but only " +
               gigabytes(std::max(room, 0.)) + " are free";
    if (lamps > (1u << 28)) return "The scene has too many glowing triangles";
    if (d.instances.size() > (1u << 24) - 1) return "The scene has too many objects";
    // every texture is an allocation of its own
    if (d.textures.size() + d.meshes.size() / 128 + 300 > gpu.properties.limits.maxMemoryAllocationCount)
        return "The scene has " + std::to_string(d.textures.size()) + " textures, more than this graphics driver allows";
    return "";
}

// Uploads a scene and builds everything that is derived from it.
void Scene::build(Gpu& gpu, const SceneData& d, const std::string& path) {
    auto t0 = std::chrono::steady_clock::now();
    const VkDeviceSize before = gpu.allocated;
    name = path.substr(path.find_last_of("/\\") + 1);
    const VkBufferUsageFlags geometry = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    verts = gpu.buffer(d.vertCount * sizeof(Vertex), geometry);
    gpu.upload(verts, d.verts, d.vertCount * sizeof(Vertex));
    indices = gpu.buffer(d.triCount * 12, geometry);
    gpu.upload(indices, d.indices, d.triCount * 12);
    triMat = gpu.storage(d.triCount * 2);
    gpu.upload(triMat, d.triMat, d.triCount * 2);
    mats = gpu.storage(d.materials.size() * sizeof(Material));
    gpu.upload(mats, d.materials.data(), d.materials.size() * sizeof(Material));
    triangles = d.triCount;
    cameras = d.cameras;
    exposure = d.exposure;
    skyScale = d.skyScale;
    skyTint = d.skyTint;
    skyShare = d.skyShare;
    skyStart = d.skyStart;
    speed = d.speed;
    imported = d.imported;
    daylight = d.daylight;
    sun = d.sun;
    notes = d.notes;

    // For emissive geometry, "light" is the offset of its first triangle among the emissive triangles of the
    // mesh.
    std::vector<Geom> g;
    std::vector<uint32_t> emissive(d.meshes.size(), 0);
    for (const auto& r : d.geoms) g.push_back({r.vert, r.tri, 0, r.cls});
    for (size_t m = 0; m < d.meshes.size(); m++)
        for (uint32_t i = d.meshes[m].first; i < d.meshes[m].first + d.meshes[m].count; i++)
            if (g[i].cls == 2) {
                g[i].light = emissive[m];
                emissive[m] += d.geoms[i].triCount;
            }
    geoms = gpu.storage(g.size() * sizeof(Geom));
    gpu.upload(geoms, g.data(), g.size() * sizeof(Geom));
    std::vector<Inst> inst(d.instances.size());
    uint32_t light = 0;
    for (size_t i = 0; i < inst.size(); i++) {
        const auto& s = d.instances[i];
        memcpy(&inst[i], s.m, 48);
        inst[i].geom = d.meshes[s.mesh].first;
        inst[i].light = light;
        light += emissive[s.mesh];
        inst[i].pad0 = inst[i].pad1 = 0;
        for (uint32_t k = 0; k < d.meshes[s.mesh].count; k++)
            instancedTriangles += d.geoms[d.meshes[s.mesh].first + k].triCount;
    }
    insts = gpu.storage(inst.size() * sizeof(Inst));
    gpu.upload(insts, inst.data(), inst.size() * sizeof(Inst));
    buildLights(gpu, d, inst);
    buildSky(gpu, d);
    buildAccelerationStructures(gpu, d);

    for (const auto& t : d.textures) {
        Image i = gpu.image(t.width, t.height, t.format,
                            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, t.mips);
        std::vector<VkDeviceSize> levels;
        VkDeviceSize o = 0;
        bool block = t.format == VK_FORMAT_BC7_SRGB_BLOCK || t.format == VK_FORMAT_BC5_UNORM_BLOCK;
        for (uint32_t m = 0; m < t.mips; m++) {
            levels.push_back(o);
            VkDeviceSize w = std::max(1u, t.width >> m), h = std::max(1u, t.height >> m);
            o += block ? (w + 3) / 4 * ((h + 3) / 4) * 16 : w * h * 4;
        }
        if (o > t.size) fail("Texture data is too short");
        gpu.uploadImage(i, t.data, o, levels);
        textures.push_back(i);
    }
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = si.minFilter = VK_FILTER_LINEAR;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    si.maxLod = VK_LOD_CLAMP_NONE;
    vkCreateSampler(gpu.device, &si, nullptr, &sampler);
    si.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    vkCreateSampler(gpu.device, &si, nullptr, &skySampler);
    bytes = gpu.allocated - before;
    fprintf(stderr,
            "%s: %.2f M unique / %.1f M instanced triangles, %u emissive triangles, %zu textures, %.0f MB on "
            "the GPU, %.1f s\n",
            name.c_str(), triangles * 1e-6, instancedTriangles * 1e-6, lightCount, textures.size(),
            gpu.allocated / 1048576.0,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    for (const std::string& n : notes) fprintf(stderr, "  %s\n", n.c_str());
}

// Replaces the sky.
void Scene::setDaylight(Gpu& gpu, const Daylight& s) {
    std::vector<uint16_t> map = drawDaylight(s);
    SceneData d;
    d.imported = true;
    d.sky = map.data();
    d.skyWidth = DAYLIGHT_WIDTH;
    d.skyHeight = DAYLIGHT_HEIGHT;
    d.skyTable = {DAYLIGHT_WIDTH, DAYLIGHT_HEIGHT};
    gpu.destroy(sky);
    gpu.destroy(skyAlias);
    buildSky(gpu, d);
    sun = s;
}

// Vose's alias method. Entry i keeps itself with probability q, otherwise it hands over to "other".
std::vector<Alias> buildAlias(const std::vector<float>& w, double* total) {
    size_t n = w.size();
    double sum = std::accumulate(w.begin(), w.end(), 0.0);
    if (total) *total = sum;
    std::vector<Alias> a(n);
    std::vector<double> p(n);
    std::vector<uint32_t> small, large;
    for (size_t i = 0; i < n; i++) {
        p[i] = sum > 0 ? w[i] * n / sum : 1;
        a[i] = {1, uint32_t(i)};
        (p[i] < 1 ? small : large).push_back(uint32_t(i));
    }
    while (!small.empty() && !large.empty()) {
        uint32_t s = small.back(), l = large.back();
        small.pop_back();
        a[s] = {float(p[s]), l};
        p[l] -= 1 - p[s];
        if (p[l] < 1) {
            large.pop_back();
            small.push_back(l);
        }
    }
    return a;
}

// Collects the glowing triangles and builds an alias table over their power.
void Scene::buildLights(Gpu& gpu, const SceneData& d, std::vector<Inst>& inst) {
    std::vector<Light> l;
    std::vector<float> power;
    for (size_t i = 0; i < d.instances.size(); i++) {
        const auto& s = d.instances[i];
        auto world = [&](const glm::vec3& p) {
            return glm::vec3(s.m[0] * p.x + s.m[1] * p.y + s.m[2] * p.z + s.m[3],
                             s.m[4] * p.x + s.m[5] * p.y + s.m[6] * p.z + s.m[7],
                             s.m[8] * p.x + s.m[9] * p.y + s.m[10] * p.z + s.m[11]);
        };
        for (uint32_t k = 0; k < d.meshes[s.mesh].count; k++) {
            const auto& g = d.geoms[d.meshes[s.mesh].first + k];
            if (g.cls != 2) continue;
            for (uint32_t t = 0; t < g.triCount; t++) {
                const uint32_t* q = d.indices + 3 * size_t(g.tri + t);
                glm::vec3 a = world(d.verts[g.vert + q[0]].pos), b = world(d.verts[g.vert + q[1]].pos),
                          c = world(d.verts[g.vert + q[2]].pos);
                uint32_t mat = d.triMat[g.tri + t];
                const Material& m = d.materials[mat];
                float area = glm::length(glm::cross(b - a, c - a)) / 2;
                Light x{a, uint32_t(i), b - a, t | (k << 28), c - a, mat, glm::vec3(0), 0};
                l.push_back(x);
                float e = glm::dot(m.emission, glm::vec3(.2126f, .7152f, .0722f));
                power.push_back(area > 1e-10f
                                    ? area * e * 3.14159265f * (m.flags & MAT_ONE_SIDED ? 1.f : 2.f) *
                                          (m.flags & MAT_EMIS_TEX ? .3f : 1.f)
                                    : 0);
                l.back().pdfArea = area;
            }
        }
    }
    lightCount = uint32_t(l.size());
    double total = 0;
    std::vector<Alias> a = buildAlias(power, &total);
    lightPower = float(total);
    for (size_t i = 0; i < l.size(); i++)
        l[i].pdfArea = power[i] > 0 ? float(power[i] / total / l[i].pdfArea) : 0;
    lights = gpu.storage(l.size() * sizeof(Light));
    alias = gpu.storage(a.size() * sizeof(Alias));
    if (!l.empty()) {
        gpu.upload(lights, l.data(), l.size() * sizeof(Light));
        gpu.upload(alias, a.data(), a.size() * sizeof(Alias));
    }
}

// Uploads the sky and builds an alias table over its cells.
void Scene::buildSky(Gpu& gpu, const SceneData& d) {
    std::vector<uint16_t> black(4, 0);
    const uint16_t* px = d.sky ? d.sky : black.data();
    uint32_t w = d.sky ? d.skyWidth : 1, h = d.sky ? d.skyHeight : 1;
    skySize = {w, h};
    sky = gpu.image(w, h, VK_FORMAT_R16G16B16A16_SFLOAT,
                    VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    gpu.uploadImage(sky, px, size_t(w) * h * 8, {0});
    // importance table: mean luminance of each cell times its solid angle, plus a small floor
    uint32_t aw = std::min(w, d.skyTable.x), ah = std::min(h, d.skyTable.y);
    skyAliasSize = {aw, ah};
    std::vector<float> weight(size_t(aw) * ah, 0);
    double sum = 0, solid = 0;
    for (uint32_t y = 0; y < h; y++)
        for (uint32_t x = 0; x < w; x++) {
            const uint16_t* p = px + 4 * (size_t(y) * w + x);
            float s = std::sin((y + .5f) / h * 3.14159265f), l = .2126f * glm::unpackHalf1x16(p[0]) +
                                                                 .7152f * glm::unpackHalf1x16(p[1]) +
                                                                 .0722f * glm::unpackHalf1x16(p[2]);
            weight[size_t(y) * ah / h * aw + size_t(x) * aw / w] += l * s;
            sum += l * s;
            solid += s;
        }
    skyAverage = float(sum / solid);
    if (d.imported && aw == w && ah == h && w > 2 && h > 2) {
        // One cell per texel: the bilinear filter lets a bright texel such as the sun leak into its neighbors, so
        // they have to be chosen more often as well
        std::vector<float> own = weight;
        for (uint32_t y = 0; y < h; y++)
            for (uint32_t x = 0; x < w; x++) {
                float most = 0;
                for (uint32_t j = y ? y - 1 : 0; j <= std::min(y + 1, h - 1); j++)
                    for (uint32_t i : {(x + w - 1) % w, x, (x + 1) % w})
                        most = std::max(most, own[size_t(j) * w + i]);
                weight[size_t(y) * w + x] = std::max(own[size_t(y) * w + x], most * .35f);
            }
    }
    float floorWeight = float(sum / weight.size() * .02 + 1e-9);
    for (float& v : weight) v += floorWeight;
    double total;
    std::vector<Alias> a = buildAlias(weight, &total);
    size_t n = a.size();
    a.resize(2 * n);
    for (size_t i = 0; i < n; i++) a[n + i] = {float(weight[i] / total), 0};
    skyAlias = gpu.storage(a.size() * sizeof(Alias));
    gpu.upload(skyAlias, a.data(), a.size() * sizeof(Alias));
}

// Builds one bottom-level structure per mesh and a top-level structure over all instances.
void Scene::buildAccelerationStructures(Gpu& gpu, const SceneData& d) {
    size_t n = d.meshes.size();
    std::vector<std::vector<VkAccelerationStructureGeometryKHR>> g(n);
    std::vector<std::vector<VkAccelerationStructureBuildRangeInfoKHR>> r(n);
    std::vector<VkAccelerationStructureBuildGeometryInfoKHR> info(n);
    std::vector<VkAccelerationStructureBuildSizesInfoKHR> size(n);
    blas_.resize(n);
    for (size_t i = 0; i < n; i++) {
        std::vector<uint32_t> count;
        for (uint32_t k = 0; k < d.meshes[i].count; k++) {
            const auto& s = d.geoms[d.meshes[i].first + k];
            VkAccelerationStructureGeometryKHR x{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
            x.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
            x.flags =
                s.cls == 1 ? VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR : VK_GEOMETRY_OPAQUE_BIT_KHR;
            auto& t = x.geometry.triangles;
            t.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
            t.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
            t.vertexData.deviceAddress = verts.address;
            t.vertexStride = sizeof(Vertex);
            t.maxVertex = s.vert + s.vertCount - 1;
            t.indexType = VK_INDEX_TYPE_UINT32;
            t.indexData.deviceAddress = indices.address;
            g[i].push_back(x);
            r[i].push_back({s.triCount, s.tri * 12, s.vert, 0});
            count.push_back(s.triCount);
        }
        info[i] = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        info[i].type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        info[i].flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                        VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
        info[i].mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        info[i].geometryCount = uint32_t(g[i].size());
        info[i].pGeometries = g[i].data();
        size[i] = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        vkGetAccelerationStructureBuildSizesKHR(gpu.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                                &info[i], count.data(), &size[i]);
    }
    const VkBufferUsageFlags store = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR;
    auto align = [](VkDeviceSize v) { return (v + 255) & ~VkDeviceSize(255); };
    auto create = [&](Buffer& b, VkDeviceSize offset, VkDeviceSize bytes,
                      VkAccelerationStructureTypeKHR type) {
        VkAccelerationStructureCreateInfoKHR ci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
        ci.buffer = b.handle;
        ci.offset = offset;
        ci.size = bytes;
        ci.type = type;
        VkAccelerationStructureKHR a;
        check(vkCreateAccelerationStructureKHR(gpu.device, &ci, nullptr, &a),
              "vkCreateAccelerationStructureKHR");
        return a;
    };

    // Build in batches, then copy each batch into a tight buffer (typically half the size).
    for (size_t first = 0; first < n;) {
        size_t last = first;
        VkDeviceSize bytes = 0, scratch = 0;
        while (last < n && last - first < 256 && (last == first || bytes < (96ull << 20))) {
            bytes += align(size[last].accelerationStructureSize);
            scratch += align(size[last].buildScratchSize);
            last++;
        }
        Buffer temp = gpu.buffer(bytes, store),
               work;
        Temporary freeTemp{gpu, temp}, freeWork{gpu, work};
        work = gpu.buffer(scratch + 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        std::vector<VkAccelerationStructureKHR> loose;
        std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> ranges;
        VkDeviceSize o = 0, s = align(work.address);
        for (size_t i = first; i < last; i++) {
            loose.push_back(create(temp, o, size[i].accelerationStructureSize,
                                   VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR));
            o += align(size[i].accelerationStructureSize);
            info[i].dstAccelerationStructure = loose.back();
            info[i].scratchData.deviceAddress = s;
            s += align(size[i].buildScratchSize);
            ranges.push_back(r[i].data());
        }
        uint32_t count = uint32_t(last - first);
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
        qi.queryCount = count;
        VkQueryPool pool;
        vkCreateQueryPool(gpu.device, &qi, nullptr, &pool);
        gpu.immediate([&](VkCommandBuffer cmd) {
            vkCmdResetQueryPool(cmd, pool, 0, count);
            vkCmdBuildAccelerationStructuresKHR(cmd, count, &info[first], ranges.data());
            Gpu::barrier(cmd);
            vkCmdWriteAccelerationStructuresPropertiesKHR(cmd, count, loose.data(), qi.queryType, pool, 0);
        });
        std::vector<VkDeviceSize> tight(count);
        vkGetQueryPoolResults(gpu.device, pool, 0, count, count * 8, tight.data(), 8,
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        bytes = 0;
        for (auto t : tight) bytes += align(t);
        Buffer final = gpu.buffer(bytes, store);
        o = 0;
        for (uint32_t i = 0; i < count; i++) {
            blas_[first + i] = create(final, o, tight[i], VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR);
            o += align(tight[i]);
        }
        gpu.immediate([&](VkCommandBuffer cmd) {
            for (uint32_t i = 0; i < count; i++) {
                VkCopyAccelerationStructureInfoKHR c{VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR,
                                                     nullptr, loose[i], blas_[first + i],
                                                     VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR};
                vkCmdCopyAccelerationStructureKHR(cmd, &c);
            }
        });
        for (auto a : loose) vkDestroyAccelerationStructureKHR(gpu.device, a, nullptr);
        vkDestroyQueryPool(gpu.device, pool, nullptr);
        gpu.destroy(temp);
        gpu.destroy(work);
        asMemory_.push_back(final);
        first = last;
    }

    std::vector<VkAccelerationStructureInstanceKHR> inst(d.instances.size());
    for (size_t i = 0; i < inst.size(); i++) {
        auto& x = inst[i];
        memcpy(&x.transform, d.instances[i].m, 48);
        x.instanceCustomIndex = uint32_t(i);
        x.mask = 0xFF;
        x.instanceShaderBindingTableRecordOffset = 0;
        x.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        VkAccelerationStructureDeviceAddressInfoKHR ai{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, nullptr,
            blas_[d.instances[i].mesh]};
        x.accelerationStructureReference = vkGetAccelerationStructureDeviceAddressKHR(gpu.device, &ai);
    }
    Buffer ib = gpu.buffer(inst.size() * sizeof(inst[0]),
                           VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR);
    gpu.upload(ib, inst.data(), inst.size() * sizeof(inst[0]));
    VkAccelerationStructureGeometryKHR x{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    x.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    x.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    x.geometry.instances.data.deviceAddress = ib.address;
    VkAccelerationStructureBuildGeometryInfoKHR bi{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    bi.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    bi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    bi.geometryCount = 1;
    bi.pGeometries = &x;
    uint32_t count = uint32_t(inst.size());
    VkAccelerationStructureBuildSizesInfoKHR si{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetAccelerationStructureBuildSizesKHR(gpu.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bi,
                                            &count, &si);
    Buffer mem = gpu.buffer(si.accelerationStructureSize, store),
           work = gpu.buffer(si.buildScratchSize + 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    tlas = create(mem, 0, si.accelerationStructureSize, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR);
    asMemory_.push_back(mem);
    bi.dstAccelerationStructure = tlas;
    bi.scratchData.deviceAddress = align(work.address);
    VkAccelerationStructureBuildRangeInfoKHR range{count, 0, 0, 0};
    const VkAccelerationStructureBuildRangeInfoKHR* ranges = &range;
    gpu.immediate([&](VkCommandBuffer cmd) { vkCmdBuildAccelerationStructuresKHR(cmd, 1, &bi, &ranges); });
    gpu.destroy(work);
    gpu.destroy(ib);
}

void Scene::destroy(Gpu& gpu) {
    for (auto a : blas_) vkDestroyAccelerationStructureKHR(gpu.device, a, nullptr);
    if (tlas) vkDestroyAccelerationStructureKHR(gpu.device, tlas, nullptr);
    for (auto& b : asMemory_) gpu.destroy(b);
    for (auto& t : textures) gpu.destroy(t);
    for (Buffer* b : {&verts, &indices, &triMat, &geoms, &insts, &mats, &lights, &alias, &skyAlias})
        gpu.destroy(*b);
    gpu.destroy(sky);
    vkDestroySampler(gpu.device, sampler, nullptr);
    vkDestroySampler(gpu.device, skySampler, nullptr);
    *this = Scene();
}

} // namespace rt
