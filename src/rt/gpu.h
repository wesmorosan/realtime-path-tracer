#pragma once
// A small Vulkan layer for the ReSTIR renderer: device, swapchain, buffers, images, compute pipelines and
// timers.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <vulkan/vulkan_core.h>
#include <functional>
#include <string>
#include <vector>

struct GLFWwindow;

namespace rt {

// A buffer with its memory. "map" is null when the processor cannot see it.
struct Buffer {
    VkBuffer handle = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    VkDeviceAddress address = 0;
    void* map = nullptr;
};

// An image with its memory and view.
struct Image {
    VkImage handle = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0, height = 0, mips = 1;
    VkDeviceSize size = 0;
};

[[noreturn]] void fail(const std::string& what);
void check(VkResult r, const char* what);

// Owns the Vulkan device and hands out resources.
class Gpu {
public:
    static const uint32_t FRAMES = 2; // frames in flight

    // window may be null: then everything runs headless
    void init(GLFWwindow* window, bool validate);
    void destroy();

    // ---- resources
    Buffer buffer(VkDeviceSize size, VkBufferUsageFlags usage, bool hostVisible = false);
    Buffer storage(VkDeviceSize size) { return buffer(size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT); }
    Buffer readback(VkDeviceSize size); // CPU-cached memory for reading results
    void upload(Buffer& dst, const void* data, VkDeviceSize size, VkDeviceSize offset = 0);
    Image image(uint32_t w, uint32_t h, VkFormat format, VkImageUsageFlags usage, uint32_t mips = 1);
    // levels: byte offset of each mip inside data
    void uploadImage(Image& img, const void* data, VkDeviceSize size,
                     const std::vector<VkDeviceSize>& levels);
    void destroy(Buffer& b);
    void destroy(Image& i);

    // ---- commands
    void immediate(const std::function<void(VkCommandBuffer)>& record);
    void alive(); // keeps the window responding during long work
    static void barrier(VkCommandBuffer cmd); // everything before is visible to everything after
    static void transition(VkCommandBuffer cmd, VkImage image, VkImageLayout from, VkImageLayout to,
                           uint32_t mips = 1);

    // ---- pipelines
    VkPipeline computePipeline(const std::string& spirv, VkPipelineLayout layout);

    // ---- frame loop
    VkCommandBuffer beginFrame(); // null when the swapchain had to be rebuilt
    void endFrame(VkImage finalImage, const std::function<void(VkCommandBuffer)>& overlay);
    void createSwapchain();
    void waitIdle() { vkDeviceWaitIdle(device); }

    // ---- timers
    void timerBegin(VkCommandBuffer cmd, const char* name);
    void timerEnd(VkCommandBuffer cmd);
    struct Timing {
        std::string name;
        double ms = 0;
    };
    const std::vector<Timing>& timings() const { return timings_; }

    GLFWwindow* window = nullptr;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t family = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkExtent2D extent{};
    VkFormat surfaceFormat = VK_FORMAT_B8G8R8A8_UNORM;
    std::vector<VkImage> swapImages;
    std::vector<VkImageView> swapViews;
    VkPhysicalDeviceProperties properties{};
    bool hasNvidiaExtensions = false;
    bool vsync = true, resized = false;
    uint32_t frame = 0; // index of the current frame in flight
    VkDeviceSize allocated = 0;
    VkDeviceSize memorySize() const; // of the graphics card

private:
    void createDevice(bool validate);
    Buffer allocate(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags memory);
    uint32_t memoryType(uint32_t bits, VkMemoryPropertyFlags flags) const;
    void destroySwapchain();

    VkDebugUtilsMessengerEXT messenger_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties memory_{};
    VkCommandBuffer cmd_[FRAMES]{};
    VkFence fence_[FRAMES]{};
    VkSemaphore acquired_[FRAMES]{};
    std::vector<VkSemaphore> rendered_;
    uint32_t swapIndex_ = 0;
    double answered_ = 0;
    Buffer staging_;
    VkQueryPool queries_[FRAMES]{};
    std::vector<std::string> names_[FRAMES];
    std::vector<Timing> timings_;
};

} // namespace rt
