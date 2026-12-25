// Loads the DLSS runtime of the installed driver and runs Ray Reconstruction with it.

#include "ray_reconstruction.h"
#include "ngx.h"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace fs = std::filesystem;
namespace rt {

#ifdef _WIN32
// Messages of the runtime. Shown only when RTRT_NGX_LOG is set.
static void onLog(const char* message, int, int) {
    if (getenv("RTRT_NGX_LOG")) fprintf(stderr, "[ngx] %s", message);
}

// Looks up a function of the runtime.
template<class T> static T entry(void* library, const char* name) {
    return reinterpret_cast<T>(GetProcAddress(static_cast<HMODULE>(library), name));
}

static std::wstring runtimePath() { // where the driver installed _nvngx.dll
    wchar_t dir[1024];
    DWORD size = sizeof(dir);
    if (RegGetValueW(HKEY_LOCAL_MACHINE, L"SOFTWARE\\NVIDIA Corporation\\Global\\NGXCore", L"FullPath",
                     RRF_RT_REG_SZ, nullptr, dir, &size) != ERROR_SUCCESS)
        return L"";
    return std::wstring(dir) + L"\\_nvngx.dll";
}
static fs::path newestModel() { // the network the driver downloaded for Ray Reconstruction
    fs::path root = L"C:\\ProgramData\\NVIDIA\\NGX\\models\\dlssd\\versions", best;
    long long version = -1;
    std::error_code e;
    for (auto& v : fs::directory_iterator(root, e)) {
        long long n = _wtoi64(v.path().filename().c_str());
        if (n <= version) continue;
        for (auto& f : fs::directory_iterator(v.path() / "files", e))
            if (f.path().extension() == ".bin") {
                best = f.path();
                version = n;
            }
    }
    return best;
}
#else
template<class T> static T entry(void*, const char*) { return nullptr; }
#endif

// Starts the runtime. Returns false, and remembers the reason, on computers without support.
bool RayReconstruction::init(Gpu& gpu) {
    auto unavailable = [&](const std::string& why) {
        status_ = why;
        fprintf(stderr, "Ray Reconstruction: %s\n", why.c_str());
        return false;
    };
    if (!gpu.hasNvidiaExtensions) return unavailable("needs an NVIDIA RTX GPU");
#ifdef _WIN32
    std::wstring dll = runtimePath();
    library_ = dll.empty() ? nullptr : LoadLibraryW(dll.c_str());
    if (!library_) return unavailable("the NVIDIA driver has no NGX runtime");

    // NGX looks for the network under its public file name, so give it a private copy. An nvngx_dlssd.dll
    // next to the program wins.
    wchar_t self[1024];
    GetModuleFileNameW(nullptr, self, 1024);
    fs::path here = fs::path(self).parent_path(), cache = here / "ngx_cache";
    std::error_code e;
    fs::create_directories(cache, e);
    if (!fs::exists(here / "nvngx_dlssd.dll")) {
        fs::path model = newestModel(), copy = cache / "nvngx_dlssd.dll";
        if (!model.empty() && (!fs::exists(copy) || fs::file_size(copy) != fs::file_size(model)))
            fs::copy_file(model, copy, fs::copy_options::overwrite_existing, e);
    }
    static std::wstring a, b;
    static const wchar_t* paths[2];
    static NgxCommonInfo info; // NGX keeps these pointers until it shuts down
    a = here.wstring();
    b = cache.wstring();
    paths[0] = a.c_str();
    paths[1] = b.c_str();
    info = {paths, 2, nullptr, onLog, 1, true};

    auto start =
        entry<NgxResult (*)(const char*, int, const char*, const wchar_t*, VkInstance, VkPhysicalDevice,
                            VkDevice, PFN_vkGetInstanceProcAddr, PFN_vkGetDeviceProcAddr, int,
                            const NgxCommonInfo*)>(library_, "NVSDK_NGX_VULKAN_Init_ProjectID_Ext");
    auto capabilities =
        entry<NgxResult (*)(NgxParameter**)>(library_, "NVSDK_NGX_VULKAN_GetCapabilityParameters");
    if (!start || !capabilities) return unavailable("the NGX runtime is too old");
    NgxResult r = start("6f1d2c1e-3f0a-4b57-9f0e-7a1c55b0d9a4", 0, "1.0", b.c_str(), gpu.instance,
                        gpu.physical, gpu.device, vkGetInstanceProcAddr, vkGetDeviceProcAddr, 0x15, &info);
    char text[96];
    if (!ngxOk(r) || !ngxOk(capabilities(&params_))) {
        snprintf(text, sizeof text, "NGX did not start (0x%08X)", r);
        return unavailable(text);
    }
    int ok = 0;
    params_->Get("SuperSamplingDenoising.Available", &ok);
    if (!ok) return unavailable("this driver has no Ray Reconstruction network");
    available_ = true;
    status_ = "ready";
    return true;
#else
    return unavailable("only implemented for Windows");
#endif
}

// Creates the network for a new pair of input and output sizes.
bool RayReconstruction::resize(Gpu& gpu, uint32_t w, uint32_t h, uint32_t outW, uint32_t outH, int preset) {
    if (!available_) return false;
    if (feature_) {
        entry<NgxResult (*)(NgxHandle*)>(library_, "NVSDK_NGX_VULKAN_ReleaseFeature")(feature_);
        feature_ = nullptr;
    }
    float ratio = float(outH) / h;
    int quality = ratio < 1.1f ? 5 : ratio < 1.6f ? 2 : ratio < 1.85f ? 1 : ratio < 2.5f ? 0 : 3;
    width_ = w;
    height_ = h;
    params_->Set("CreationNodeMask", 1u);
    params_->Set("VisibilityNodeMask", 1u);
    params_->Set("Width", w);
    params_->Set("Height", h);
    params_->Set("OutWidth", outW);
    params_->Set("OutHeight", outH);
    params_->Set("PerfQualityValue", quality);
    params_->Set("DLSS.Feature.Create.Flags", 1 | 2); // HDR input, motion vectors at render resolution
    params_->Set("DLSS.Enable.Output.Subrects", 0);
    params_->Set("DLSS.Denoise.Mode", 1);
    params_->Set("DLSS.Roughness.Mode", 1u);
    params_->Set("DLSS.Use.HW.Depth", 0u);
    for (const char* p : {"DLAA", "Quality", "Balanced", "Performance", "UltraPerformance", "UltraQuality"})
        params_->Set((std::string("RayReconstruction.Hint.Render.Preset.") + p).c_str(), unsigned(preset));
    NgxResult r = 0;
    auto create = entry<NgxResult (*)(VkDevice, VkCommandBuffer, int, NgxParameter*, NgxHandle**)>(
        library_, "NVSDK_NGX_VULKAN_CreateFeature1");
    gpu.immediate([&](VkCommandBuffer cmd) { r = create(gpu.device, cmd, 13, params_, &feature_); });
    if (!ngxOk(r) || !feature_) {
        char text[64];
        snprintf(text, sizeof text, "feature creation failed (0x%08X)", r);
        status_ = text;
        fprintf(stderr, "Ray Reconstruction: %s\n", text);
        feature_ = nullptr;
        return false;
    }
    status_ = "running";
    return true;
}

// Records the denoising pass for one frame.
bool RayReconstruction::evaluate(VkCommandBuffer cmd, const Inputs& in) {
    if (!feature_) return false;
    auto wrap = [](const Image& i, bool write = false) {
        NgxResource r{};
        r.image = {i.view, i.handle, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, i.format, i.width, i.height};
        r.type = 0;
        r.readWrite = write;
        return r;
    };
    NgxResource color = wrap(*in.color), depth = wrap(*in.depth), motion = wrap(*in.motion),
                normal = wrap(*in.normal), diffuse = wrap(*in.diffuse), specular = wrap(*in.specular),
                hit = wrap(*in.hitDistance), output = wrap(*in.output, true);
    auto set = [&](const char* name, NgxResource& r) { params_->Set(name, static_cast<void*>(&r)); };
    set("Color", color);
    set("Output", output);
    set("Depth", depth);
    set("MotionVectors", motion);
    set("GBuffer.Normals", normal);
    set("GBuffer.Roughness", normal);
    set("DLSS.Input.DiffuseAlbedo", diffuse);
    set("DLSS.Input.SpecularAlbedo", specular);
    set("DLSSD.SpecularHitDistance", hit);
    glm::mat4 view = in.view, projection = in.projection;
    params_->Set("WorldToViewMatrix", static_cast<void*>(&view));
    params_->Set("ViewToClipMatrix", static_cast<void*>(&projection));
    params_->Set("Jitter.Offset.X", in.jitter.x);
    params_->Set("Jitter.Offset.Y", in.jitter.y);
    params_->Set("MV.Scale.X", 1.f);
    params_->Set("MV.Scale.Y", 1.f);
    params_->Set("Reset", in.reset ? 1 : 0);
    params_->Set("DLSS.Render.Subrect.Dimensions.Width", width_);
    params_->Set("DLSS.Render.Subrect.Dimensions.Height", height_);
    params_->Set("DLSS.Pre.Exposure", 1.f);
    params_->Set("DLSS.Exposure.Scale", 1.f);
    params_->Set("FrameTimeDeltaInMsec", in.frameMs);
    static const auto run =
        entry<NgxResult (*)(VkCommandBuffer, const NgxHandle*, const NgxParameter*, void*)>(
            library_, "NVSDK_NGX_VULKAN_EvaluateFeature");
    NgxResult r = run(cmd, feature_, params_, nullptr);
    if (!ngxOk(r)) {
        char text[64];
        snprintf(text, sizeof text, "evaluation failed (0x%08X)", r);
        if (status_ != text) fprintf(stderr, "Ray Reconstruction: %s\n", text);
        status_ = text;
        return false;
    }
    return true;
}

// Shuts down the runtime.
void RayReconstruction::destroy(Gpu& gpu) {
    if (feature_) entry<NgxResult (*)(NgxHandle*)>(library_, "NVSDK_NGX_VULKAN_ReleaseFeature")(feature_);
    if (params_) entry<NgxResult (*)(NgxParameter*)>(library_, "NVSDK_NGX_VULKAN_DestroyParameters")(params_);
    if (params_)
        if (auto stop = entry<NgxResult (*)()>(library_, "NVSDK_NGX_VULKAN_Shutdown"))
            stop(); // the per-device variant crashes in driver 617.14
    feature_ = nullptr;
    params_ = nullptr;
    available_ = false;
}

} // namespace rt
