// Vulkan device setup, memory, uploads, the frame loop and GPU timers.

#include "gpu.h"
#define GLFW_INCLUDE_NONE
#include "../extensions_vk.hpp"
#include "GLFW/glfw3.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unordered_set>

extern "C" VkResult glfwCreateWindowSurface(VkInstance, GLFWwindow*, const VkAllocationCallbacks*,
                                            VkSurfaceKHR*);
extern "C" const char** glfwGetRequiredInstanceExtensions(uint32_t* count);

namespace rt {

// Error handling: every failure becomes an exception with a message for the user.
void fail(const std::string& what) { throw std::runtime_error(what); }
void check(VkResult r, const char* what) {
    if (r == VK_ERROR_DEVICE_LOST)
        fail(std::string("The graphics card stopped responding (device lost in ") + what +
             "). If it happens again, restart the computer, check the cooling, and use --rest 50 or a "
             "smaller --size");
    if (r != VK_SUCCESS) fail(std::string(what) + " failed (VkResult " + std::to_string(int(r)) + ")");
}

// Prints validation messages, at most 40 of them.
static VKAPI_ATTR VkBool32 VKAPI_CALL onMessage(VkDebugUtilsMessageSeverityFlagBitsEXT,
                                                VkDebugUtilsMessageTypeFlagsEXT,
                                                const VkDebugUtilsMessengerCallbackDataEXT* data, void*) {
    static int shown = 0;
    if (shown++ < 40) fprintf(stderr, "[vulkan] %s\n", data->pMessage);
    return VK_FALSE;
}

// Creates the device and the objects that live as long as the program.
void Gpu::init(GLFWwindow* w, bool validate) {
    window = w;
    createDevice(validate);
    VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                               VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, family};
    check(vkCreateCommandPool(device, &pi, nullptr, &pool), "vkCreateCommandPool");
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool,
                                   VK_COMMAND_BUFFER_LEVEL_PRIMARY, FRAMES};
    check(vkAllocateCommandBuffers(device, &ai, cmd_), "vkAllocateCommandBuffers");
    for (uint32_t i = 0; i < FRAMES; i++) {
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, VK_FENCE_CREATE_SIGNALED_BIT};
        vkCreateFence(device, &fi, nullptr, &fence_[i]);
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        vkCreateSemaphore(device, &si, nullptr, &acquired_[i]);
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qi.queryCount = 128;
        vkCreateQueryPool(device, &qi, nullptr, &queries_[i]);
    }
    staging_ = buffer(48ull << 20, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
    if (window) createSwapchain();
}

// Creates the instance and picks a graphics card with the features the renderer needs.
void Gpu::createDevice(bool validate) {
    // ---- instance
    std::vector<const char*> layers, extensions{VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME};
    if (window) {
        uint32_t n;
        const char** e = glfwGetRequiredInstanceExtensions(&n);
        extensions.insert(extensions.end(), e, e + n);
    }
    if (validate) {
        layers.push_back("VK_LAYER_KHRONOS_validation");
        extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "rtrt";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ii{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ii.pApplicationInfo = &app;
    ii.enabledLayerCount = uint32_t(layers.size());
    ii.ppEnabledLayerNames = layers.data();
    ii.enabledExtensionCount = uint32_t(extensions.size());
    ii.ppEnabledExtensionNames = extensions.data();
    check(vkCreateInstance(&ii, nullptr, &instance), "vkCreateInstance");

    // ---- physical device: the first discrete GPU with ray queries, NVIDIA extensions preferred
    std::vector<const char*> need{VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
                                  VK_KHR_RAY_QUERY_EXTENSION_NAME,
                                  VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME};
    if (window) need.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    const std::vector<const char*> nvidia{"VK_NVX_binary_import", "VK_NVX_image_view_handle",
                                          "VK_KHR_push_descriptor"};
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(instance, &n, nullptr);
    std::vector<VkPhysicalDevice> devices(n);
    vkEnumeratePhysicalDevices(instance, &n, devices.data());
    int best = -1;
    for (VkPhysicalDevice d : devices) {
        vkEnumerateDeviceExtensionProperties(d, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> props(n);
        vkEnumerateDeviceExtensionProperties(d, nullptr, &n, props.data());
        std::unordered_set<std::string> have;
        for (auto& p : props) have.insert(p.extensionName);
        auto all = [&](const std::vector<const char*>& list) {
            return std::all_of(list.begin(), list.end(), [&](const char* e) { return have.count(e) > 0; });
        };
        if (!all(need)) continue;
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(d, &p);
        bool nv = all(nvidia);
        int score = (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 2 : 0) + nv;
        if (score > best) {
            best = score;
            physical = d;
            properties = p;
            hasNvidiaExtensions = nv;
        }
    }
    if (!physical) fail("No GPU with Vulkan ray queries was found");
    if (hasNvidiaExtensions) need.insert(need.end(), nvidia.begin(), nvidia.end());
    vkGetPhysicalDeviceMemoryProperties(physical, &memory_);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &n, nullptr);
    std::vector<VkQueueFamilyProperties> q(n);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &n, q.data());
    for (family = 0; family < n; family++)
        if ((q[family].queueFlags & VK_QUEUE_GRAPHICS_BIT) && (q[family].queueFlags & VK_QUEUE_COMPUTE_BIT))
            break;

    // ---- logical device
    VkPhysicalDeviceRayQueryFeaturesKHR ray{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR accel{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, &ray};
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &accel};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11};
    vkGetPhysicalDeviceFeatures2(physical, &f2);
    if (!ray.rayQuery || !accel.accelerationStructure || !f12.scalarBlockLayout || !f12.bufferDeviceAddress ||
        !f13.dynamicRendering)
        fail("The GPU lacks a required Vulkan feature");
    accel.accelerationStructureCaptureReplay = VK_FALSE;
    f12.bufferDeviceAddressCaptureReplay = VK_FALSE;
    f2.features.robustBufferAccess = VK_FALSE;
    float priority = 1;
    VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, family, 1, &priority};
    VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2};
    di.queueCreateInfoCount = 1;
    di.pQueueCreateInfos = &qi;
    di.enabledExtensionCount = uint32_t(need.size());
    di.ppEnabledExtensionNames = need.data();
    check(vkCreateDevice(physical, &di, nullptr, &device), "vkCreateDevice");
    vkGetDeviceQueue(device, family, 0, &queue);
    load_VK_EXTENSIONS(instance, vkGetInstanceProcAddr, device, vkGetDeviceProcAddr);
    if (validate) {
        VkDebugUtilsMessengerCreateInfoEXT mi{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
        mi.messageSeverity =
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT;
        mi.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT;
        mi.pfnUserCallback = onMessage;
        vkCreateDebugUtilsMessengerEXT(instance, &mi, nullptr, &messenger_);
    }
}

// Finds a memory type with the given properties.
uint32_t Gpu::memoryType(uint32_t bits, VkMemoryPropertyFlags flags) const {
    for (uint32_t i = 0; i < memory_.memoryTypeCount; i++)
        if ((bits & (1u << i)) && (memory_.memoryTypes[i].propertyFlags & flags) == flags) return i;
    fail("No suitable memory type");
}

// Size of the largest heap on the graphics card.
VkDeviceSize Gpu::memorySize() const {
    VkDeviceSize most = 0;
    for (uint32_t i = 0; i < memory_.memoryHeapCount; i++)
        if (memory_.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
            most = std::max(most, memory_.memoryHeaps[i].size);
    return most;
}

// Creates a buffer on the graphics card, or in host memory that stays mapped.
Buffer Gpu::buffer(VkDeviceSize size, VkBufferUsageFlags usage, bool hostVisible) {
    return allocate(size, usage,
                    hostVisible ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                                : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
}

// Creates a cached host buffer for reading results back.
Buffer Gpu::readback(VkDeviceSize size) {
    return allocate(size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                        VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
}

// Shared by buffer() and readback(). Every buffer gets its own allocation and a device address.
Buffer Gpu::allocate(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags memory) {
    const bool hostVisible = memory & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    Buffer b;
    b.size = std::max<VkDeviceSize>(size, 16);
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = b.size;
    bi.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
               VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    check(vkCreateBuffer(device, &bi, nullptr, &b.handle), "vkCreateBuffer");
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, b.handle, &req);
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr,
                                    VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags, req.size,
                            memoryType(req.memoryTypeBits, memory)};
    VkResult got = vkAllocateMemory(device, &ai, nullptr, &b.memory);
    if (got != VK_SUCCESS) vkDestroyBuffer(device, b.handle, nullptr);
    if (got == VK_ERROR_OUT_OF_DEVICE_MEMORY) fail("The graphics card has no memory left");
    check(got, "vkAllocateMemory");
    vkBindBufferMemory(device, b.handle, b.memory, 0);
    if (hostVisible)
        vkMapMemory(device, b.memory, 0, VK_WHOLE_SIZE, 0, &b.map);
    else
        allocated += req.size;
    VkBufferDeviceAddressInfo a{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, b.handle};
    b.address = vkGetBufferDeviceAddress(device, &a);
    return b;
}

// Copies data of any size through the staging buffer, in several steps if necessary.
void Gpu::upload(Buffer& dst, const void* data, VkDeviceSize size, VkDeviceSize offset) {
    for (VkDeviceSize done = 0; done < size;) {
        VkDeviceSize n = std::min(size - done, staging_.size);
        memcpy(staging_.map, static_cast<const char*>(data) + done, n);
        immediate([&](VkCommandBuffer cmd) {
            VkBufferCopy c{0, offset + done, n};
            vkCmdCopyBuffer(cmd, staging_.handle, dst.handle, 1, &c);
        });
        done += n;
    }
}

// Creates an image with its memory and a view of all mip levels.
Image Gpu::image(uint32_t w, uint32_t h, VkFormat format, VkImageUsageFlags usage, uint32_t mips) {
    Image i;
    i.format = format;
    i.width = w;
    i.height = h;
    i.mips = mips;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = format;
    ci.extent = {w, h, 1};
    ci.mipLevels = mips;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    check(vkCreateImage(device, &ci, nullptr, &i.handle), "vkCreateImage");
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(device, i.handle, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size,
                            memoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
    VkResult got = vkAllocateMemory(device, &ai, nullptr, &i.memory);
    if (got != VK_SUCCESS) vkDestroyImage(device, i.handle, nullptr);
    if (got == VK_ERROR_OUT_OF_DEVICE_MEMORY) fail("The graphics card has no memory left");
    check(got, "vkAllocateMemory (image)");
    vkBindImageMemory(device, i.handle, i.memory, 0);
    allocated += req.size;
    i.size = req.size;
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = i.handle;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1};
    check(vkCreateImageView(device, &vi, nullptr, &i.view), "vkCreateImageView");
    return i;
}

// Uploads all mip levels. "levels" holds the byte offset of each one.
void Gpu::uploadImage(Image& img, const void* data, VkDeviceSize size,
                      const std::vector<VkDeviceSize>& levels) {
    if (size > staging_.size) fail("Image larger than the staging buffer");
    memcpy(staging_.map, data, size);
    immediate([&](VkCommandBuffer cmd) {
        transition(cmd, img.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   img.mips);
        std::vector<VkBufferImageCopy> copies;
        for (uint32_t m = 0; m < img.mips; m++) {
            VkBufferImageCopy c{};
            c.bufferOffset = levels[m];
            c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
            c.imageExtent = {std::max(1u, img.width >> m), std::max(1u, img.height >> m), 1};
            copies.push_back(c);
        }
        vkCmdCopyBufferToImage(cmd, staging_.handle, img.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               uint32_t(copies.size()), copies.data());
        transition(cmd, img.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, img.mips);
    });
}

// Frees the resource and resets the handle, so that destroying it twice is harmless.
void Gpu::destroy(Buffer& b) {
    vkDestroyBuffer(device, b.handle, nullptr);
    vkFreeMemory(device, b.memory, nullptr);
    if (!b.map) allocated -= std::min(allocated, b.size);
    b = {};
}
void Gpu::destroy(Image& i) {
    vkDestroyImageView(device, i.view, nullptr);
    vkDestroyImage(device, i.handle, nullptr);
    vkFreeMemory(device, i.memory, nullptr);
    allocated -= std::min(allocated, i.size);
    i = {};
}

// Records commands, submits them and waits for the result. Meant for loading, not for the frame loop.
void Gpu::immediate(const std::function<void(VkCommandBuffer)>& record) {
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool,
                                   VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer cmd;
    check(vkAllocateCommandBuffers(device, &ai, &cmd), "vkAllocateCommandBuffers");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    vkBeginCommandBuffer(cmd, &bi);
    record(cmd);
    vkEndCommandBuffer(cmd);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    check(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit");
    check(vkQueueWaitIdle(queue), "vkQueueWaitIdle");
    vkFreeCommandBuffers(device, pool, 1, &cmd);
    alive();
}

// Windows offers to end a program whose window does not react for five seconds. Call this during long work
void Gpu::alive() {
    if (!window || glfwGetTime() - answered_ < .1) return;
    glfwPollEvents();
    answered_ = glfwGetTime();
}

// Full memory barrier between two passes.
void Gpu::barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_MEMORY_WRITE_BIT,
                      VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1,
                         &b, 0, nullptr, 0, nullptr);
}

// Moves an image from one layout to another.
void Gpu::transition(VkCommandBuffer cmd, VkImage image, VkImageLayout from, VkImageLayout to,
                     uint32_t mips) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                           nullptr,
                           VK_ACCESS_MEMORY_WRITE_BIT,
                           VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                           from,
                           to,
                           VK_QUEUE_FAMILY_IGNORED,
                           VK_QUEUE_FAMILY_IGNORED,
                           image,
                           {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1}};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0,
                         nullptr, 0, nullptr, 1, &b);
}

// Loads a compiled SPIR-V shader and builds its pipeline.
VkPipeline Gpu::computePipeline(const std::string& path, VkPipelineLayout layout) {
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary | std::ios::ate);
    if (!f) fail("Missing shader " + path);
    std::vector<uint32_t> code(size_t(f.tellg()) / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(code.data()), code.size() * 4);
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, code.size() * 4,
                                code.data()};
    VkShaderModule m;
    check(vkCreateShaderModule(device, &mi, nullptr, &m), "vkCreateShaderModule");
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                nullptr,
                0,
                VK_SHADER_STAGE_COMPUTE_BIT,
                m,
                "main",
                nullptr};
    ci.layout = layout;
    VkPipeline p;
    check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &p), "vkCreateComputePipelines");
    vkDestroyShaderModule(device, m, nullptr);
    alive();
    return p;
}

// ---------------------------------------------------------------------------------- swapchain
void Gpu::createSwapchain() {
    waitIdle();
    destroySwapchain();
    if (!surface)
        check(glfwCreateWindowSurface(instance, window, nullptr, &surface), "glfwCreateWindowSurface");
    VkSurfaceCapabilitiesKHR caps;
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical, surface, &caps);
    extent = caps.currentExtent;
    if (!extent.width || !extent.height) return;
    uint32_t n;
    vkGetPhysicalDeviceSurfacePresentModesKHR(physical, surface, &n, nullptr);
    std::vector<VkPresentModeKHR> modes(n);
    vkGetPhysicalDeviceSurfacePresentModesKHR(physical, surface, &n, modes.data());
    // FIFO shows every rendered frame for the same time, which is what makes camera motion look even.
    VkPresentModeKHR mode = VK_PRESENT_MODE_FIFO_KHR;
    if (!vsync)
        for (VkPresentModeKHR m : modes)
            if (m == VK_PRESENT_MODE_MAILBOX_KHR) mode = m;
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical, surface, &n, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(n);
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical, surface, &n, formats.data());
    VkSurfaceFormatKHR chosen = formats[0];
    for (auto& f : formats)
        if (f.format == VK_FORMAT_B8G8R8A8_UNORM) chosen = f;
    surfaceFormat = chosen.format;
    VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    ci.surface = surface;
    ci.minImageCount = std::max(3u, caps.minImageCount);
    if (caps.maxImageCount) ci.minImageCount = std::min(ci.minImageCount, caps.maxImageCount);
    ci.imageFormat = chosen.format;
    ci.imageColorSpace = chosen.colorSpace;
    ci.imageExtent = extent;
    ci.imageArrayLayers = 1;
    ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ci.preTransform = caps.currentTransform;
    ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    ci.presentMode = mode;
    ci.clipped = VK_TRUE;
    check(vkCreateSwapchainKHR(device, &ci, nullptr, &swapchain), "vkCreateSwapchainKHR");
    vkGetSwapchainImagesKHR(device, swapchain, &n, nullptr);
    swapImages.resize(n);
    vkGetSwapchainImagesKHR(device, swapchain, &n, swapImages.data());
    swapViews.resize(n);
    rendered_.resize(n);
    for (uint32_t i = 0; i < n; i++) {
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = swapImages[i];
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = surfaceFormat;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCreateImageView(device, &vi, nullptr, &swapViews[i]);
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        vkCreateSemaphore(device, &si, nullptr, &rendered_[i]);
    }
    resized = true;
}

// Frees the swapchain and everything that depends on it.
void Gpu::destroySwapchain() {
    for (auto v : swapViews) vkDestroyImageView(device, v, nullptr);
    for (auto s : rendered_) vkDestroySemaphore(device, s, nullptr);
    swapViews.clear();
    rendered_.clear();
    if (swapchain) vkDestroySwapchainKHR(device, swapchain, nullptr);
    swapchain = VK_NULL_HANDLE;
}

// Waits for the frame in flight, acquires an image and starts recording.
VkCommandBuffer Gpu::beginFrame() {
    check(vkWaitForFences(device, 1, &fence_[frame], VK_TRUE, UINT64_MAX), "vkWaitForFences");
    if (window) {
        if (!swapchain) {
            createSwapchain();
            return VK_NULL_HANDLE;
        }
        VkResult r = vkAcquireNextImageKHR(device, swapchain, UINT64_MAX, acquired_[frame], VK_NULL_HANDLE,
                                           &swapIndex_);
        if (r == VK_ERROR_OUT_OF_DATE_KHR) {
            createSwapchain();
            return VK_NULL_HANDLE;
        }
        if (r != VK_SUBOPTIMAL_KHR) check(r, "vkAcquireNextImageKHR");
    }
    // read the timers this slot wrote last time
    std::vector<std::string>& names = names_[frame];
    if (!names.empty()) {
        std::vector<uint64_t> t(names.size() * 2);
        if (vkGetQueryPoolResults(device, queries_[frame], 0, uint32_t(t.size()), t.size() * 8, t.data(), 8,
                                  VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            timings_.resize(names.size());
            for (size_t i = 0; i < names.size(); i++)
                timings_[i] = {names[i],
                               double(t[2 * i + 1] - t[2 * i]) * properties.limits.timestampPeriod * 1e-6};
        }
        names.clear();
    }
    vkResetFences(device, 1, &fence_[frame]);
    VkCommandBuffer cmd = cmd_[frame];
    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    vkBeginCommandBuffer(cmd, &bi);
    vkCmdResetQueryPool(cmd, queries_[frame], 0, 128);
    return cmd;
}

// Copies the final image to the window, lets "overlay" draw on top, submits and presents.
void Gpu::endFrame(VkImage finalImage, const std::function<void(VkCommandBuffer)>& overlay) {
    VkCommandBuffer cmd = cmd_[frame];
    if (window) {
        VkImage target = swapImages[swapIndex_];
        transition(cmd, target, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        barrier(cmd);
        VkImageBlit b{};
        b.srcSubresource = b.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        b.srcOffsets[1] = b.dstOffsets[1] = {int(extent.width), int(extent.height), 1};
        vkCmdBlitImage(cmd, finalImage, VK_IMAGE_LAYOUT_GENERAL, target, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       1, &b, VK_FILTER_NEAREST);
        transition(cmd, target, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        VkRenderingAttachmentInfo a{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        a.imageView = swapViews[swapIndex_];
        a.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        a.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = {{0, 0}, extent};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &a;
        vkCmdBeginRendering(cmd, &ri);
        if (overlay) overlay(cmd);
        vkCmdEndRendering(cmd);
        transition(cmd, target, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    }
    check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
    VkPipelineStageFlags stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    if (window) {
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &acquired_[frame];
        si.pWaitDstStageMask = &stage;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &rendered_[swapIndex_];
    }
    check(vkQueueSubmit(queue, 1, &si, fence_[frame]), "vkQueueSubmit");
    if (window) {
        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &rendered_[swapIndex_];
        pi.swapchainCount = 1;
        pi.pSwapchains = &swapchain;
        pi.pImageIndices = &swapIndex_;
        VkResult r = vkQueuePresentKHR(queue, &pi);
        if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR)
            createSwapchain();
        else
            check(r, "vkQueuePresentKHR");
    }
    frame = (frame + 1) % FRAMES;
}

// Timers measure the time between two timestamps on the GPU. They cannot be nested.
void Gpu::timerBegin(VkCommandBuffer cmd, const char* name) {
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries_[frame],
                        uint32_t(names_[frame].size() * 2));
    names_[frame].push_back(name);
}
void Gpu::timerEnd(VkCommandBuffer cmd) {
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries_[frame],
                        uint32_t(names_[frame].size() * 2 - 1));
}

// Destroys everything this class owns. Buffers and images made by others have to be gone by then.
void Gpu::destroy() {
    waitIdle();
    destroy(staging_);
    destroySwapchain();
    if (surface) vkDestroySurfaceKHR(instance, surface, nullptr);
    for (uint32_t i = 0; i < FRAMES; i++) {
        vkDestroyFence(device, fence_[i], nullptr);
        vkDestroySemaphore(device, acquired_[i], nullptr);
        vkDestroyQueryPool(device, queries_[i], nullptr);
    }
    vkDestroyCommandPool(device, pool, nullptr);
    if (messenger_) vkDestroyDebugUtilsMessengerEXT(instance, messenger_, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
}

} // namespace rt
