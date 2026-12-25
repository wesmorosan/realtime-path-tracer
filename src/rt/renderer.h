#pragma once
// ReSTIR path tracing (Lin, Kettunen, Wyman 2026) with Ray Reconstruction or the history filter
// behind it.
#include "ray_reconstruction.h"
#include "scene.h"

namespace rt {

// Camera position and angles in degrees. ry is the tangent of half the vertical field of view.
struct View {
    glm::vec3 eye{0};
    float spin = 0, tilt = 0, ry = .5f;
    glm::mat4 matrix() const;
    static View look(const CameraPreset& c);
};

enum class Denoiser { Off, Classic, RayReconstruction };

// Everything the user can change while the program runs.
struct Settings {
    Denoiser denoiser = Denoiser::RayReconstruction;
    int temporal =
        2; // 0 off, 1 on, 2 automatic: off in front of Ray Reconstruction, which prefers independent frames
    bool spatial = true, duplicationMap = true, vectorWeights = true, glassReflections = true;
    bool reference = false;  // plain path tracing, averaged while the camera rests
    bool accumulate = false; // average the ReSTIR output instead (bias test)
    bool check = false;      // run the shift self-test every frame
    int bounces = 5, lightCandidates = 16, spatialCount = 3;
    float spatialRadius = 30;
    float confidenceCap = 20, exposure = 0, bloom = .06f, vignette = .25f, sky = 1, lamps = 1;
    float split = 0;
    int quality = 2; // 0 native, 1 quality (1.5x), 2 performance (2x), 3 ultra performance (3x)
    int preset = 5, debugView = 0;
    float fireflyClamp = 200;
    int classicHistory = 32, classicPasses = 5;
};

// The path tracer. render() records one frame into a command buffer.
class Renderer {
public:
    void init(Gpu& gpu, Scene& scene, const std::string& shaderFolder, uint32_t width, uint32_t height);
    void destroy();
    void resize(uint32_t width, uint32_t height);
    void sceneChanged();                          // after Scene::build or Scene::setDaylight
    // To the brightness of the picture, over the next frames. "rescue": turn on the sky if there is no light at all
    void adjustExposure(bool rescue = false) { adjusting_ = 1, rescue_ = rescue, rescued = false; }
    bool rescued = false;                         // that has happened
    uint32_t textureLimit() const { return textureLimit_; }
    void render(VkCommandBuffer cmd, const View& view, float dt);
    void resetHistory() {
        history_ = false;
        accumulated_ = 0;
    }

    Settings settings;
    RayReconstruction network;
    const Image& finalImage() const { return final_; }
    const Image& motion() const { return motion_; }
    const Image& hdr() const { return output_; }
    const Image& accumulation() const { return accum_; }
    const Image& noisy() const { return color_; }
    uint32_t renderWidth() const { return size_.x; }
    uint32_t renderHeight() const { return size_.y; }
    uint32_t margin() const { return (out_.x - shown_.x) / 2; } // in pixels of the final picture
    uint32_t accumulated() const { return accumulated_; }
    const uint32_t* stats() const { return static_cast<const uint32_t*>(stats_.map); }
    uint64_t seedOffset = 0;

private:
    void createImages();
    void destroyImages();
    void createPairs();
    void writeDescriptors();
    void readMeter();
    glm::uvec2 internalSize() const;
    void dispatch(VkCommandBuffer cmd, const char* pass, uint32_t w, uint32_t h, const Push* push = nullptr,
                  const char* timer = nullptr);

    Gpu* gpu_ = nullptr;
    Scene* scene_ = nullptr;
    std::string folder_;
    VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkDescriptorSet sets_[Gpu::FRAMES]{};
    VkSampler linear_ = VK_NULL_HANDLE;
    std::vector<std::pair<std::string, VkPipeline>> pipelines_;
    Image color_, depth_, motion_, normal_, diffuse_, specular_, hitDistance_, extra_, tint_, output_, accum_,
        hist_[HIST_COUNT], bloom_[BLOOM_LEVELS], final_;
    Buffer frame_[Gpu::FRAMES], meter_[Gpu::FRAMES], surf_[2], init_, temp_, res_[2], shifts_, pairs_, dup_, stats_;
    glm::uvec2 size_{0}, out_{0}, shown_{0}; // traced, denoised, and what is left without the margin
    uint32_t index_ = 0, accumulated_ = 0, textureLimit_ = 0, adjusting_ = 0;
    bool rescue_ = false;
    bool history_ = false, networkReady_ = false;
    float pairRadius_ = 0;
    int preset_ = 0;
    View prevView_;
    Camera prevCamera_{};
    glm::vec2 prevJitter_{0};
    Settings last_;
};

} // namespace rt
