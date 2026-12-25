#pragma once
// Scene data on the GPU: geometry, materials, textures, light tables and acceleration structures.
#include "gpu.h"
#include "../shaders/rt/shared.h"
#include "daylight.h"
#include <atomic>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

namespace rt {

// A named viewpoint.
struct CameraPreset {
    std::string name;
    glm::vec3 eye, dir;
    float tanHalfHeight;
};

// What a loader hands over. "keep" owns the memory behind the pointers. Making one needs no graphics card.
struct SceneData {
    struct Range {
        uint32_t vert, tri, triCount, vertCount, cls;
    }; // one geometry
    struct MeshRange {
        uint32_t first, count;
    };
    struct Instance {
        uint32_t mesh;
        float m[12];
    }; // row-major 3x4
    struct Texture {
        VkFormat format;
        uint32_t width, height, mips;
        const uint8_t* data;
        size_t size;
    };
    const Vertex* verts = nullptr;
    size_t vertCount = 0;
    const uint32_t* indices = nullptr;
    const uint16_t* triMat = nullptr;
    size_t triCount = 0;
    std::vector<Range> geoms;
    std::vector<MeshRange> meshes;
    std::vector<Instance> instances;
    std::vector<Material> materials;
    std::vector<Texture> textures;
    const uint16_t* sky = nullptr;
    uint32_t skyWidth = 0, skyHeight = 0; // rgba16f
    std::vector<CameraPreset> cameras;
    float exposure = 1;
    float skyScale = 1;
    glm::vec3 skyTint{1};
    std::shared_ptr<void> keep;
    // ---- only imported scenes use these
    glm::uvec2 skyTable{256, 128}; // cells of the importance table
    float skyShare = .2f;          // of the light samples, when there are lamps too
    float skyStart = 1;            // where the sky slider begins
    bool imported = false;         // size, upright axis and exposure are open to change
    bool daylight = false;         // the sky is the built-in one, so the sun can move
    Daylight sun;
    float speed = 1.5f;            // to fly at, in m/s
    std::vector<std::string> notes; // what could not be read, in words for the user
};

// How to read a file, as chosen on the command line.
struct ImportOptions {
    float scale = 1;     // on top of the unit of the file
    int up = 0;          // 0 by file type, 1 the file's Y axis points up, 2 its Z axis does
    std::string blender; // blender.exe, empty: look for it, "none": do without
    size_t textureBudget = size_t(2) << 30;
    const std::atomic<bool>* cancel = nullptr;
    std::function<void(const std::string&)> progress; // may be called from another thread
};
// Reads .rts (written by tools/usd), or anything Assimp or Blender can open.
// Paths are UTF-8. Throws with a readable message.
SceneData readScene(const std::string& path, const ImportOptions& options = {});
SceneData importScene(const std::string& path, const ImportOptions& options);

// Octahedral encoding of unit vectors in 2 x 16 bits. The shaders use the same layout.
inline uint32_t packNormal(glm::vec3 n) {
    n = glm::normalize(n);
    n /= std::abs(n.x) + std::abs(n.y) + std::abs(n.z);
    glm::vec2 p(n.x, n.y);
    if (n.z < 0) p = {(1 - std::abs(n.y)) * (n.x >= 0 ? 1 : -1), (1 - std::abs(n.x)) * (n.y >= 0 ? 1 : -1)};
    return uint32_t(int(std::lround(p.x * 32767)) & 0xFFFF) | (uint32_t(int(std::lround(p.y * 32767))) << 16);
}

inline glm::vec3 unpackNormal(uint32_t v) {
    glm::vec2 p(int16_t(v & 0xFFFF) / 32767.f, int16_t(v >> 16) / 32767.f);
    glm::vec3 n(p.x, p.y, 1 - std::abs(p.x) - std::abs(p.y));
    if (n.z < 0) n.x = (1 - std::abs(p.y)) * (p.x >= 0 ? 1 : -1), n.y = (1 - std::abs(p.x)) * (p.y >= 0 ? 1 : -1);
    return glm::normalize(n);
}

// A scene on the graphics card.
class Scene {
public:
    void build(Gpu& gpu, const SceneData& data, const std::string& path);
    void setDaylight(Gpu& gpu, const Daylight& d); // the frames in flight must be done
    void destroy(Gpu& gpu);
    // Why a scene cannot go onto this graphics card, empty when it can. "used" is what everything else needs.
    static std::string obstacle(const Gpu& gpu, const SceneData& data, VkDeviceSize used);

    Buffer verts, indices, triMat, geoms, insts, mats, lights, alias, skyAlias;
    std::vector<Image> textures;
    Image sky;
    VkSampler sampler = VK_NULL_HANDLE, skySampler = VK_NULL_HANDLE;
    VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;
    std::vector<CameraPreset> cameras;
    std::string name;
    uint32_t lightCount = 0;
    glm::uvec2 skySize{1}, skyAliasSize{1};
    float lightPower = 0, skyAverage = 0, exposure = 1, skyScale = 1, skyShare = .2f, skyStart = 1, speed = 1.5f;
    glm::vec3 skyTint{1};
    bool imported = false, daylight = false;
    Daylight sun;
    std::vector<std::string> notes;
    size_t triangles = 0, instancedTriangles = 0;
    VkDeviceSize bytes = 0; // on the graphics card

private:
    void buildLights(Gpu& gpu, const SceneData& data, std::vector<Inst>& instances);
    void buildSky(Gpu& gpu, const SceneData& data);
    void buildAccelerationStructures(Gpu& gpu, const SceneData& data);
    std::vector<VkAccelerationStructureKHR> blas_;
    std::vector<Buffer> asMemory_;
};

std::vector<Alias> buildAlias(const std::vector<float>& weights, double* total = nullptr);

} // namespace rt
