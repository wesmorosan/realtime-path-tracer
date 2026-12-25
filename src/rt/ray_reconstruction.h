#pragma once
// DLSS Ray Reconstruction: a transformer network that denoises, accumulates and upscales in one step.
#include "gpu.h"
#include "../shaders/rt/shared.h"
#include <string>

struct NgxParameter;
struct NgxHandle;

namespace rt {

// Wraps the network. Check available() before using it.
class RayReconstruction {
public:
    struct Inputs {
        const Image *color, *depth, *motion, *normal, *diffuse, *specular, *hitDistance, *output;
        glm::vec2 jitter;
        glm::mat4 view, projection;
        float frameMs;
        bool reset;
    };
    bool init(Gpu& gpu); // false when the GPU or driver cannot run it; see status()
    bool resize(Gpu& gpu, uint32_t width, uint32_t height, uint32_t outWidth, uint32_t outHeight, int preset);
    bool evaluate(VkCommandBuffer cmd, const Inputs& in);
    void destroy(Gpu& gpu);
    bool available() const { return available_; }
    const std::string& status() const { return status_; }

private:
    void* library_ = nullptr;
    NgxParameter* params_ = nullptr;
    NgxHandle* feature_ = nullptr;
    bool available_ = false;
    std::string status_ = "not initialised";
    uint32_t width_ = 0, height_ = 0;
};

} // namespace rt
