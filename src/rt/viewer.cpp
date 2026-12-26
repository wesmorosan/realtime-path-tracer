// Window, camera, controls and the capture mode used for every measurement in the write-up.
#include "viewer.h"
#include "blender.h"
#include "renderer.h"
#include "scene_loader.h"
#define GLFW_INCLUDE_NONE
#include "GLFW/glfw3.h"
#include "backends/imgui_impl_glfw.h"
#include "backends/imgui_impl_vulkan.h"
#include "imgui.h"
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <chrono>
#include <sstream>
#include <thread>

namespace rt {
namespace {

// Settings from the command line.
struct Options {
    std::string scene, camera = "0", path = "static", out, batch;
    int width = 1600, height = 900, capture = 0, warmup = 60, spp = 1, start = 0, rest = 0;
    float fps = 60, amount = 1;
    bool validate = false, vsync = true, hdr = false, motion = false, noisy = false, ev = false, sky = false,
         help = false;
    Settings settings;
    ImportOptions import;
};

const char* const RESCUED = "No light of the file's lamps reaches this view, so the built-in daylight is on";

const char* const HELP =
    "rtrt [scene file] [options]\n"
    "  --scene <file>            glTF, FBX, OBJ, Blender, USD, Collada, STL, PLY and more (default: the sample\n"
    "                            scene). In the window: drop a file on it, or press O\n"
    "  --scale <x> --up y|z      for files that state their size or their upright axis wrongly\n"
    "  --lamps <x> --sky <x>     brightness of the lamps and the sky\n"
    "  --blender <blender.exe>   converts .blend, USD and Alembic files (default: the newest one installed)\n"
    "  --camera <n|name>         start at one of the scene's cameras, or at x,y,z and the direction dx,dy,dz\n"
    "  --size <w>x<h>            window or capture size\n"
    "  --denoiser rr|classic|off --quality native|quality|performance|ultra --preset <n>\n"
    "  --bounces <n> --lights <n> --ev <stops> --radius <px> --cap <n>\n"
    "  --temporal | --no-temporal  reuse samples over time (default: only without Ray Reconstruction)\n"
    "  --no-spatial --no-dupmap --no-vsync --validate\n"
    "capture (no window):\n"
    "  --capture <frames> --out <prefix> --path static|pan|strafe|dolly|orbit|tour --amount <x>\n"
    "            --fps <n> --warmup <n> --start <frame>\n"
    "  --reference --spp <n>     converged path tracing for every frame;  --accumulate: average the ReSTIR output\n"
    "  --rest <ms>               pause after every frame, to keep a laptop cool on long runs\n"
    "  --batch <file>            one capture per line of options, loading the scene only once\n"
    "  --check                   test the shift mapping: every path is shifted to a neighbor and back\n"
    "  --hdr --motion --noisy    also write linear output, motion vectors and the denoiser's input\n";

// Reads and checks the command line.
Options parse(const std::vector<std::string>& argv) {
    const int argc = int(argv.size());
    Options o;
    auto next = [&](int& i) {
        if (i + 1 >= argc) fail("Missing value after " + argv[size_t(i)]);
        return argv[size_t(++i)];
    };
    for (int i = 1; i < argc; i++) {
        const std::string& a = argv[size_t(i)];
        Settings& s = o.settings;
        if (a == "--scene")
            o.scene = next(i);
        else if (a == "--camera")
            o.camera = next(i);
        else if (a == "--path")
            o.path = next(i);
        else if (a == "--out")
            o.out = next(i);
        else if (a == "--batch") {
            o.batch = next(i);
            o.capture = 1;
        } else if (a == "--size") {
            std::string v = next(i);
            if (sscanf(v.c_str(), "%dx%d", &o.width, &o.height) != 2) fail("--size expects <w>x<h>");
        } else if (a == "--capture")
            o.capture = std::stoi(next(i));
        else if (a == "--warmup")
            o.warmup = std::stoi(next(i));
        else if (a == "--spp")
            o.spp = std::stoi(next(i));
        else if (a == "--start")
            o.start = std::stoi(next(i));
        else if (a == "--fps")
            o.fps = std::stof(next(i));
        else if (a == "--amount")
            o.amount = std::stof(next(i));
        else if (a == "--ev") {
            s.exposure = std::stof(next(i));
            o.ev = true;
        } else if (a == "--denoiser") {
            std::string v = next(i);
            s.denoiser = v == "rr"        ? Denoiser::RayReconstruction
                         : v == "classic" ? Denoiser::Classic
                                          : Denoiser::Off;
        } else if (a == "--quality") {
            std::string v = next(i);
            s.quality = v == "native" ? 0 : v == "quality" ? 1 : v == "ultra" ? 3 : 2;
        } else if (a == "--preset")
            s.preset = std::stoi(next(i));
        else if (a == "--bounces")
            s.bounces = std::stoi(next(i));
        else if (a == "--lights")
            s.lightCandidates = std::stoi(next(i));
        else if (a == "--radius")
            s.spatialRadius = std::stof(next(i));
        else if (a == "--cap")
            s.confidenceCap = std::stof(next(i));
        else if (a == "--temporal")
            s.temporal = 1;
        else if (a == "--no-temporal")
            s.temporal = 0;
        else if (a == "--rest")
            o.rest = std::stoi(next(i));
        else if (a == "--no-spatial")
            s.spatial = false;
        else if (a == "--no-dupmap")
            s.duplicationMap = false;
        else if (a == "--no-reflections")
            s.glassReflections = false;
        else if (a == "--no-bloom") {
            s.bloom = 0;
            s.vignette = 0;
        } else if (a == "--no-clamp")
            s.fireflyClamp = 0;
        else if (a == "--split")
            s.split = std::stof(next(i));
        else if (a == "--debug")
            s.debugView = std::stoi(next(i));
        else if (a == "--sky") {
            s.sky = std::stof(next(i));
            o.sky = true;
        } else if (a == "--lamps")
            s.lamps = std::stof(next(i));
        else if (a == "--scale") {
            o.import.scale = std::stof(next(i));
            if (!(o.import.scale > 0)) fail("--scale expects a positive number");
        } else if (a == "--up") {
            std::string v = next(i);
            if (v != "y" && v != "z") fail("--up expects y or z");
            o.import.up = v == "y" ? 1 : 2;
        } else if (a == "--blender")
            o.import.blender = next(i);
        else if (a == "--reference") {
            s.reference = true;
            s.fireflyClamp = 0;
        } else if (a == "--accumulate") {
            s.accumulate = true;
            s.fireflyClamp = 0;
        } else if (a == "--check") {
            s.check = true;
            o.capture = std::max(o.capture, 32);
        } else if (a == "--hdr")
            o.hdr = true;
        else if (a == "--motion")
            o.motion = true;
        else if (a == "--noisy")
            o.noisy = true;
        else if (a == "--validate")
            o.validate = true;
        else if (a == "--no-vsync")
            o.vsync = false;
        else if (a == "--help" || a == "-h")
            o.help = true;
        else if (!a.empty() && a[0] != '-' && o.scene.empty())
            o.scene = a;
        else
            fail("Unknown option " + a + " (see --help)");
    }
    return o;
}

// fopen() for file names in UTF-8.
FILE* openFile(const std::string& name, const char* mode) {
#ifdef _WIN32
    return _wfopen(std::filesystem::u8path(name).c_str(), std::filesystem::path(mode).c_str());
#else
    return fopen(name.c_str(), mode);
#endif
}

// What a scene asks for, unless the command line says otherwise
void startSettings(Renderer& r, const Scene& s, const Options& o) {
    if (!o.ev) r.settings.exposure = std::log2(s.exposure);
    if (!o.ev && s.imported) r.adjustExposure(!o.sky);
    if (!o.sky) r.settings.sky = s.skyStart;
}

// Accepts a number, part of a name, or a position and direction separated by commas.
CameraPreset pickCamera(const Scene& s, const std::string& key) {
    CameraPreset p = {"", glm::vec3(0), glm::vec3(0), .42f};
    if (sscanf(key.c_str(), "%f,%f,%f,%f,%f,%f,%f", &p.eye.x, &p.eye.y, &p.eye.z, &p.dir.x, &p.dir.y, &p.dir.z,
               &p.tanHalfHeight) >= 6 && glm::length(p.dir) > 0) {
        p.dir = glm::normalize(p.dir);
        return p;
    }
    if (!key.empty() && std::all_of(key.begin(), key.end(), [](char c) { return c >= '0' && c <= '9'; }))
        return s.cameras[size_t(std::stoi(key)) % s.cameras.size()];
    for (auto& c : s.cameras)
        if (c.name.find(key) != std::string::npos) return c;
    fail("No camera called " + key);
}

// Axes of the camera in the world.
glm::vec3 forward(const View& v) {
    float s = glm::radians(v.spin), t = glm::radians(v.tilt);
    return {std::sin(s) * std::cos(t), -std::sin(t), -std::cos(s) * std::cos(t)};
}
glm::vec3 right(const View& v) {
    float s = glm::radians(v.spin);
    return {std::cos(s), 0, std::sin(s)};
}

// Scripted motion, a pure function of time: a reference render can visit exactly the same views.
View pathView(const std::string& path, const View& base, const Scene& scene, float t, float amount) {
    View v = base;
    float s = std::sin(t * 1.1f), c = std::sin(t * .73f + .6f);
    if (path == "pan") {
        v.spin += 22 * s * amount;
        v.tilt += 4 * (c - std::sin(.6f)) * amount;
    } else if (path == "strafe")
        v.eye += right(base) * (.9f * s * amount);
    else if (path == "dolly")
        v.eye += forward(base) * (.9f * s * amount);
    else if (path == "orbit") {
        v.eye += right(base) * (.8f * s * amount);
        v.spin -= 11 * s * amount;
        v.eye.y += .12f * (c - std::sin(.6f)) * amount;
    } else if (path == "tour" && scene.cameras.size() > 3) {
        size_t n = scene.cameras.size();
        float x = t / 4 * amount;
        size_t i = size_t(x) % n;
        float f = x - std::floor(x);
        f = f * f * (3 - 2 * f);
        View a = View::look(scene.cameras[i]), b = View::look(scene.cameras[(i + 1) % n]);
        float d = std::remainder(b.spin - a.spin, 360.f);
        v.eye = glm::mix(a.eye, b.eye, f);
        v.spin = a.spin + d * f;
        v.tilt = glm::mix(a.tilt, b.tilt, f);
        v.ry = glm::mix(a.ry, b.ry, f);
    }
    return v;
}

// ------------------------------------------------------------------------------------ capture
struct Dump {
    FILE* file = nullptr;
    Buffer buffer;
    const Image* image = nullptr;
    size_t pixel = 0;
    void open(Gpu& gpu, const std::string& name, const Image& i, size_t bytes) {
        image = &i;
        pixel = bytes;
        buffer = gpu.readback(VkDeviceSize(i.width) * i.height * bytes);
        file = name == "-" ? stdout : openFile(name, "wb");
#ifdef _WIN32
        if (file == stdout) _setmode(_fileno(stdout), _O_BINARY); // or every byte 10 becomes two bytes
#endif
        if (!file) fail("Cannot write " + name);
    }
    void copy(VkCommandBuffer cmd) const {
        VkBufferImageCopy c{};
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        c.imageExtent = {image->width, image->height, 1};
        vkCmdCopyImageToBuffer(cmd, image->handle, VK_IMAGE_LAYOUT_GENERAL, buffer.handle, 1, &c);
    }
    void write(bool rgb) {
        size_t n = size_t(image->width) * image->height;
        const uint8_t* p = static_cast<const uint8_t*>(buffer.map);
        if (!rgb) {
            fwrite(p, pixel, n, file);
            return;
        }
        std::vector<uint8_t> row(3 * n);
        for (size_t i = 0; i < n; i++) {
            row[3 * i] = p[4 * i];
            row[3 * i + 1] = p[4 * i + 1];
            row[3 * i + 2] = p[4 * i + 2];
        }
        fwrite(row.data(), 1, row.size(), file);
    }
    void close(Gpu& gpu) {
        if (file && file != stdout) fclose(file);
        if (file) gpu.destroy(buffer);
    }
};

// Renders a scripted sequence and saves it. All measurements in the README were made this way.
void capture(Gpu& gpu, Scene& scene, Renderer& r, const Options& o) {
    View base = View::look(pickCamera(scene, o.camera));
    Dump color, hdr, motion, noisy;
    std::map<std::string, std::vector<double>> times;
    bool average = o.settings.reference || o.settings.accumulate;
    float dt = 1 / o.fps;
    bool opened = false;
    auto frame = [&](const View& v, bool save) {
        VkCommandBuffer cmd = gpu.beginFrame();
        for (auto& t : gpu.timings()) times[t.name].push_back(t.ms);
        r.render(cmd, v, dt);
        if (r.rescued) fprintf(stderr, "  %s\n", RESCUED);
        r.rescued = false;
        if (!opened && !o.out.empty()) {
            opened = true;
            color.open(gpu, o.out == "-" ? "-" : o.out + ".rgb", r.finalImage(), 4);
            if (o.hdr) hdr.open(gpu, o.out + ".hdr", r.hdr(), 8);
            if (o.motion) motion.open(gpu, o.out + ".mv", r.motion(), 4);
            if (o.noisy) noisy.open(gpu, o.out + ".noisy", r.noisy(), 8);
        }
        if (save)
            for (Dump* d : {&color, &hdr, &motion, &noisy})
                if (d->file) d->copy(cmd);
        gpu.endFrame(VK_NULL_HANDLE, nullptr);
        if (save) {
            gpu.waitIdle();
            for (Dump* d : {&color, &hdr, &motion, &noisy})
                if (d->file) d->write(d == &color);
        }
        if (o.rest > 0) {
            gpu.waitIdle();
            std::this_thread::sleep_for(std::chrono::milliseconds(o.rest));
        }
    };
    const int aim = scene.imported && !o.ev ? 28 : 0; // frames until the exposure has settled
    if (average)
        for (int i = 0; i < aim; i++) frame(pathView(o.path, base, scene, o.start * dt, o.amount), false);
    else
        for (int i = -std::max(o.warmup, aim); i < 0; i++)
            frame(pathView(o.path, base, scene, (i + o.start) * dt, o.amount), false);
    times.clear();
    for (int i = 0; i < o.capture; i++) {
        View v = pathView(o.path, base, scene, (i + o.start) * dt, o.amount);
        if (average) {
            r.resetHistory();
            for (int s = 0; s < o.spp; s++) frame(v, s == o.spp - 1);
        } else
            frame(v, true);
        if (average && o.capture > 1) fprintf(stderr, "\rframe %d / %d", i + 1, o.capture);
    }
    std::string json = "{\"width\":" + std::to_string(o.width) + ",\"height\":" + std::to_string(o.height) +
                       ",\"renderWidth\":" + std::to_string(r.renderWidth()) +
                       ",\"renderHeight\":" + std::to_string(r.renderHeight()) +
                       ",\"margin\":" + std::to_string(r.margin()) +
                       ",\"frames\":" + std::to_string(o.capture) + ",\"gpu\":\"" +
                       gpu.properties.deviceName + "\",\"network\":\"" + r.network.status() + "\",\"ms\":{";
    double sum = 0;
    bool first = true;
    for (auto& t : times) {
        std::sort(t.second.begin(), t.second.end());
        double m = t.second[t.second.size() / 2];
        sum += m;
        char b[128];
        snprintf(b, sizeof b, "%s\"%s\":%.3f", first ? "" : ",", t.first.c_str(), m);
        json += b;
        first = false;
        fprintf(stderr, "%-20s %7.2f ms\n", t.first.c_str(), m);
    }
    fprintf(stderr, "%-20s %7.2f ms   (%ux%u -> %dx%d, denoiser: %s)\n", "Total", sum, r.renderWidth(),
            r.renderHeight(), o.width, o.height, r.network.status().c_str());
    json += "},\"total\":" + std::to_string(sum) + "}\n";
    if (!o.out.empty() && o.out != "-")
        if (FILE* f = openFile(o.out + ".json", "wb")) {
            fputs(json.c_str(), f);
            fclose(f);
        }
    for (Dump* d : {&color, &hdr, &motion, &noisy}) d->close(gpu);
}

// Prints the counters of check.comp. Returns the share of round trips that did not come back intact.
double report(const uint32_t* s) {
    const char* names[] = {"replayed to the end",   "connected to a light",    "ray that found a light",
                           "surface, then a light", "surface, ray to a light", "surface, longer path"};
    double bad = 0, all = 0;
    printf("%-26s %10s %10s %10s %10s %10s %10s\n", "path", "tested", "self lost", "self diff", "shifted",
           "not back", "diff back");
    for (int t = 0; t < CHECK_TYPES; t++, s += CHECK_SLOTS) {
        printf("%-26s %10u %9.4f%% %9.4f%% %10u %9.4f%% %9.4f%%\n", names[t], s[0],
               100. * s[1] / std::max(s[0], 1u), 100. * s[2] / std::max(s[0], 1u), s[3],
               100. * s[4] / std::max(s[3], 1u), 100. * s[5] / std::max(s[3], 1u));
        bad += s[4] + s[5];
        all += s[3];
        printf("      energy %u, self lost %.4f%%, shifted %.2f%%, not back %.4f%%, diff back %.4f%%, "
               "partner not mutual %u\n",
               s[8], 100. * s[9] / std::max(s[8], 1u), 100. * s[10] / std::max(s[8], 1u),
               100. * s[11] / std::max(s[10], 1u), 100. * s[12] / std::max(s[10], 1u), s[7]);
        for (int k = 0; k < 2; k++)
            for (int i = 0; i < CHECK_LINES; i++)
                if (uint32_t n = s[16 + CHECK_LINES * k + i])
                    if (n * 2000ull > s[k ? 3 : 0])
                        printf("      %-10s path.glsl:%d  %u\n", k ? "not back" : "self lost", i, n);
    }
    printf("round trips that failed: %.4f%%\n", 100 * bad / std::max(all, 1.));
    return bad / std::max(all, 1.);
}

// -------------------------------------------------------------------------------- interactive
// The camera chases a target with critically damped springs, so uneven input never turns into uneven motion.
class CameraRig {
public:
    View target, view;
    float speed = 1.5f;
    void jump(const View& v) {
        target = view = v;
        velocity_ = spinTilt_ = {};
    }
    void update(GLFWwindow* w, float dt, bool keys, bool mouse) {
        double x, y;
        glfwGetCursorPos(w, &x, &y);
        bool drag = mouse && (glfwGetMouseButton(w, GLFW_MOUSE_BUTTON_LEFT) ||
                              glfwGetMouseButton(w, GLFW_MOUSE_BUTTON_RIGHT));
        if (drag && dragging_) {
            target.spin += float(x - x_) * .12f;
            target.tilt = std::clamp(target.tilt + float(y - y_) * .12f, -89.f, 89.f);
        }
        dragging_ = drag;
        x_ = x;
        y_ = y;
        auto key = [&](int k) { return keys && glfwGetKey(w, k) == GLFW_PRESS ? 1.f : 0.f; };
        float s = speed * (key(GLFW_KEY_LEFT_SHIFT) > 0 ? 3.f : 1.f);
        target.eye += (forward(view) * (key(GLFW_KEY_W) - key(GLFW_KEY_S)) +
                       right(view) * (key(GLFW_KEY_D) - key(GLFW_KEY_A)) +
                       glm::vec3(0, 1, 0) * (key(GLFW_KEY_SPACE) - key(GLFW_KEY_C))) *
                      s * dt;
        spring(view.eye, target.eye, velocity_, .10f, dt);
        glm::vec3 a(view.spin, view.tilt, 0);
        spring(a, {target.spin, target.tilt, 0}, spinTilt_, .055f, dt);
        view.spin = a.x;
        view.tilt = a.y;
        view.ry = target.ry;
    }

private:
    static void spring(glm::vec3& x, const glm::vec3& to, glm::vec3& v, float time, float dt) {
        float w = 2 / time, e = std::exp(-w * dt);
        glm::vec3 d = x - to, k = (v + w * d) * dt;
        v = (v - w * k) * e;
        x = to + (d + k) * e;
    }
    glm::vec3 velocity_{0}, spinTilt_{0};
    double x_ = 0, y_ = 0;
    bool dragging_ = false;
};

// The control panel.
struct Gui {
    VkDescriptorPool pool = VK_NULL_HANDLE;
    bool visible = true;
    void init(Gpu& gpu) {
        ImGui::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;
        ImGui::StyleColorsDark();
        ImGuiStyle& st = ImGui::GetStyle();
        st.WindowRounding = 6;
        st.FrameRounding = 4;
        st.GrabRounding = 4;
        st.WindowBorderSize = 0;
        st.Colors[ImGuiCol_WindowBg] = {.06f, .065f, .08f, .86f};
        st.Colors[ImGuiCol_PlotHistogram] = {.95f, .62f, .28f, 1};
        ImGui_ImplGlfw_InitForVulkan(gpu.window, true);
        VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 64},
                                        {VK_DESCRIPTOR_TYPE_SAMPLER, 16},
                                        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16}};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                      nullptr,
                                      VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
                                      96,
                                      3,
                                      sizes};
        check(vkCreateDescriptorPool(gpu.device, &pi, nullptr, &pool), "vkCreateDescriptorPool (ImGui)");
        ImGui_ImplVulkan_InitInfo ii{};
        ii.Instance = gpu.instance;
        ii.PhysicalDevice = gpu.physical;
        ii.Device = gpu.device;
        ii.QueueFamily = gpu.family;
        ii.Queue = gpu.queue;
        ii.DescriptorPool = pool;
        ii.MinImageCount = 2;
        ii.ImageCount = uint32_t(gpu.swapImages.size());
        ii.UseDynamicRendering = true;
        ii.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
        ii.PipelineInfoMain.PipelineRenderingCreateInfo = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        ii.PipelineInfoMain.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
        ii.PipelineInfoMain.PipelineRenderingCreateInfo.pColorAttachmentFormats = &gpu.surfaceFormat;
        ImGui_ImplVulkan_Init(&ii);
    }
    void destroy(Gpu& gpu) {
        gpu.waitIdle();
        ImGui_ImplVulkan_Shutdown();
        ImGui_ImplGlfw_Shutdown();
        ImGui::DestroyContext();
        vkDestroyDescriptorPool(gpu.device, pool, nullptr);
    }
    // ---- set by the buttons, carried out by interact()
    bool reload = false;     // same file with other import options
    bool ask = false;        // show the file dialog
    bool moveSun = false;
    ImportOptions import;    // of the scene on screen
    Daylight sun;
    std::string error;
    int camera = 0;

    void drawScene(const Scene& scene) {
        if (hasFileDialog()) {
            if (ImGui::Button("Open scene... (O)")) ask = true;
            ImGui::SameLine();
            ImGui::TextDisabled("or drop a file here");
        } else
            ImGui::TextDisabled("Drop a file here to open it");
        const double t = double(scene.instancedTriangles);
        ImGui::Text("%s: %.*f %striangles", scene.name.c_str(), t < 1e4 ? 0 : 1, t < 1e4 ? t : t < 1e6 ? t * 1e-3 : t * 1e-6,
                    t < 1e4 ? "" : t < 1e6 ? "thousand " : "million ");
        if (!scene.imported) return;
        ImGui::SliderFloat("Size", &import.scale, .001f, 1000, "%.3g x", ImGuiSliderFlags_Logarithmic);
        reload |= ImGui::IsItemDeactivatedAfterEdit() && import.scale > 0;
        reload |= ImGui::Combo("Upright axis", &import.up, "Automatic\0Y\0Z\0");
        if (scene.daylight) {
            moveSun |= ImGui::SliderFloat("Sun height", &sun.height, 1, 90, "%.0f deg");
            moveSun |= ImGui::SliderFloat("Sun direction", &sun.turn, -180, 180, "%.0f deg");
        }
        for (const std::string& n : scene.notes) {
            ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
            ImGui::TextWrapped("%s", n.c_str());
            ImGui::PopStyleColor();
        }
    }
    // Progress and errors, also while the panel is hidden
    void drawStatus(const Gpu& gpu, SceneLoader& loader) {
        if (!loader.busy() && error.empty()) return;
        ImGui::SetNextWindowPos({gpu.extent.width * .5f, 14}, ImGuiCond_Always, {.5f, 0});
        ImGui::SetNextWindowSizeConstraints({260, 0}, {std::max(300.f, std::min(620.f, gpu.extent.width - 40.f)), 1e4f});
        ImGui::Begin("##status", nullptr,
                     ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoMove |
                         ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing);
        ImGui::PushTextWrapPos(std::max(280.f, std::min(600.f, gpu.extent.width - 60.f)));
        if (loader.busy()) {
            const std::string& p = loader.path();
            ImGui::Text("Opening %s", p.substr(p.find_last_of("/\\") + 1).c_str());
            ImGui::TextDisabled("%s", loader.status().c_str());
            if (ImGui::Button("Cancel")) loader.cancel();
        } else {
            ImGui::TextUnformatted(error.c_str());
            if (ImGui::Button("OK")) error.clear();
        }
        ImGui::PopTextWrapPos();
        ImGui::End();
    }
    void draw(Gpu& gpu, Scene& scene, Renderer& r, CameraRig& rig, std::string& path) {
        Settings& s = r.settings;
        ImGui::SetNextWindowPos({14, 14}, ImGuiCond_Once);
        ImGui::SetNextWindowSize({330, 0}, ImGuiCond_Once);
        ImGui::Begin("ReSTIR path tracer");
        ImGui::PushItemWidth(150);
        double sum = 0;
        for (auto& t : gpu.timings()) sum += t.ms;
        ImGui::Text("%.0f fps   %.1f ms GPU   %ux%u -> %ux%u", ImGui::GetIO().Framerate, sum, r.renderWidth(),
                    r.renderHeight(), gpu.extent.width, gpu.extent.height);
        if (ImGui::CollapsingHeader("Scene", ImGuiTreeNodeFlags_DefaultOpen)) drawScene(scene);
        if (ImGui::CollapsingHeader("Image", ImGuiTreeNodeFlags_DefaultOpen)) {
            int d = int(s.denoiser);
            if (ImGui::Combo("Denoiser (N)", &d, "Off\0History + a-trous\0DLSS Ray Reconstruction\0"))
                s.denoiser = Denoiser(d);
            if (!r.network.available())
                ImGui::TextWrapped("Ray Reconstruction: %s", r.network.status().c_str());
            ImGui::Combo("Resolution", &s.quality,
                         "Native\0Quality (1.5x)\0Performance (2x)\0Ultra performance (3x)\0");
            ImGui::SliderFloat("Exposure (EV)", &s.exposure, -6, 8);
            ImGui::SameLine();
            if (ImGui::SmallButton("Auto")) r.adjustExposure();
            ImGui::SliderFloat("Bloom", &s.bloom, 0, .3f);
            ImGui::SliderFloat("Sky", &s.sky, 0, 20, "%.2f", ImGuiSliderFlags_Logarithmic);
            ImGui::SliderFloat("Lamps", &s.lamps, 0, 20, "%.2f", ImGuiSliderFlags_Logarithmic);
            ImGui::SliderFloat("Noisy input split (T)", &s.split, 0, 1);
            ImGui::Combo("View", &s.debugView,
                         "Final\0Path tracer output\0Normals\0Diffuse albedo\0Specular "
                         "albedo\0Roughness\0Depth\0Motion vectors\0Confidence\0Duplication map\0");
        }
        if (ImGui::CollapsingHeader("Path reuse", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::Combo("Reuse over time", &s.temporal, "Off\0On\0Automatic\0");
            ImGui::Checkbox("Spatial", &s.spatial);
            ImGui::SameLine();
            ImGui::Checkbox("Duplication map", &s.duplicationMap);
            ImGui::SliderInt("Bounces", &s.bounces, 1, 10);
            ImGui::SliderInt("Light candidates", &s.lightCandidates, 1, 32);
            ImGui::SliderInt("Spatial partners", &s.spatialCount, 0, 3);
            ImGui::SliderFloat("Confidence cap", &s.confidenceCap, 1, 60, "%.0f");
            ImGui::Checkbox("Color weights", &s.vectorWeights);
            ImGui::SameLine();
            ImGui::Checkbox("Glass reflections", &s.glassReflections);
            if (ImGui::Checkbox("Reference (plain path tracing)", &s.reference)) r.resetHistory();
            if (s.reference) ImGui::Text("%u samples per pixel", r.accumulated());
        }
        if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
            if (ImGui::BeginCombo("Viewpoint", scene.cameras[size_t(camera)].name.c_str())) {
                for (int i = 0; i < int(scene.cameras.size()); i++)
                    if (ImGui::Selectable(scene.cameras[size_t(i)].name.c_str(), i == camera)) {
                        camera = i;
                        rig.jump(View::look(scene.cameras[size_t(i)]));
                        r.resetHistory();
                        path = "static";
                    }
                ImGui::EndCombo();
            }
            ImGui::SliderFloat("Speed (m/s)", &rig.speed, .05f, 100, "%.1f", ImGuiSliderFlags_Logarithmic);
            for (const char* p : {"static", "pan", "strafe", "dolly", "orbit", "tour"}) {
                if (ImGui::RadioButton(p, path == p)) path = p;
                ImGui::SameLine();
            }
            ImGui::NewLine();
        }
        if (ImGui::CollapsingHeader("GPU time", ImGuiTreeNodeFlags_DefaultOpen))
            for (auto& t : gpu.timings()) {
                char b[32];
                snprintf(b, sizeof b, "%.2f ms", t.ms);
                ImGui::ProgressBar(float(t.ms / std::max(sum, 1e-3)), {150, 0}, b);
                ImGui::SameLine();
                ImGui::TextUnformatted(t.name.c_str());
            }
        ImGui::TextDisabled("Drag to look, WASD + Space/C to move, G hides this");
        ImGui::PopItemWidth();
        ImGui::End();
    }
};

// Input that arrives through window callbacks between two frames.
struct Keys {
    bool pressed[512]{};
    std::string dropped;
};
void onKey(GLFWwindow* w, int key, int, int action, int) {
    if (action == GLFW_PRESS && key >= 0 && key < 512)
        static_cast<Keys*>(glfwGetWindowUserPointer(w))->pressed[key] = true;
}
void onDrop(GLFWwindow* w, int count, const char** files) {
    std::string& to = static_cast<Keys*>(glfwGetWindowUserPointer(w))->dropped;
    if (count < 1) return;
    to = files[0];
    // People also drop a whole folder's worth: take the scene, not its textures
    for (int i = 0; i < count; i++) {
        std::string f = files[i], x = f.substr(std::min(f.size(), f.find_last_of('.')));
        for (char& c : x) c = char(std::tolower(static_cast<unsigned char>(c)));
        bool side = false;
        for (const char* k : {".mtl", ".bin", ".png", ".jpg", ".jpeg", ".tga", ".dds", ".bmp", ".hdr", ".exr", ".txt", ".blend1"})
            side |= x == k;
        if (!side) {
            to = f;
            return;
        }
    }
}

void title(GLFWwindow* w, const Scene& s) { glfwSetWindowTitle(w, ("ReSTIR path tracer - " + s.name).c_str()); }

// Reads the first scene while the window keeps answering
SceneData readFirst(Gpu& gpu, const std::string& path, const ImportOptions& with) {
    if (!gpu.window) return readScene(path, with);
    glfwSetWindowTitle(gpu.window, ("Opening " + path.substr(path.find_last_of("/\\") + 1)).c_str());
    std::atomic<bool> stop{false};
    ImportOptions o = with;
    o.cancel = &stop;
    auto done = std::async(std::launch::async, [&] { return readScene(path, o); });
    while (done.wait_for(std::chrono::milliseconds(20)) != std::future_status::ready) {
        gpu.alive();
        if (glfwWindowShouldClose(gpu.window)) stop = true;
    }
    return done.get();
}

// The interactive loop: input, loading, drawing and the control panel.
void interact(Gpu& gpu, Scene& scene, Renderer& r, const Options& o, Keys& keys, const std::string& trouble) {
    Gui gui;
    gui.init(gpu);
    gui.error = trouble;
    CameraRig rig;
    rig.jump(View::look(pickCamera(scene, o.camera)));
    rig.speed = scene.speed;
    std::string path = o.path, shown = o.scene; // the file on screen, and how it was read
    ImportOptions shownWith = gui.import = o.import;
    gui.sun = scene.sun;
    title(gpu.window, scene);
    SceneLoader loader;

    // Swaps the scene. When the new one does not fit, the old one stays.
    auto replace = [&](SceneLoader::Result& n) {
        const std::string name = n.path.substr(n.path.find_last_of("/\\") + 1);
        gui.import = shownWith;
        if (n.error.empty()) n.error = Scene::obstacle(gpu, n.data, gpu.allocated - scene.bytes);
        if (n.error.empty() && n.data.textures.size() > r.textureLimit()) n.error = "The scene has too many textures";
        if (!n.error.empty()) {
            gui.error = name + ": " + n.error;
            return;
        }
        const bool same = n.path == shown;
        const Daylight sun = gui.sun, before = scene.sun;
        gpu.waitIdle();
        scene.destroy(gpu);
        try {
            scene.build(gpu, n.data, n.path);
        } catch (const std::exception& e) {
            gui.error = name + ": " + e.what();
            scene.destroy(gpu);
            scene.build(gpu, readScene(shown, shownWith), shown);
            r.sceneChanged();
            return;
        }
        const float ratio = n.options.scale / shownWith.scale;
        const bool turned = n.options.up != shownWith.up;
        shown = n.path;
        shownWith = gui.import = n.options;
        if (same && !turned) { // only the size changed: stay at the same spot
            View v = rig.target;
            v.eye *= ratio;
            rig.jump(v);
            rig.speed *= ratio;
            if (scene.daylight && (sun.height != before.height || sun.turn != before.turn)) scene.setDaylight(gpu, sun);
        } else {
            Options fresh;
            if (same) {
                fresh.sky = fresh.ev = true; // keep what the user has set
            } else
                r.settings.lamps = 1;
            startSettings(r, scene, fresh);
            gui.camera = 0;
            rig.jump(View::look(scene.cameras[0]));
            rig.speed = scene.speed;
            path = "static";
        }
        gui.sun = scene.sun;
        r.sceneChanged();
        title(gpu.window, scene);
    };
    auto open = [&](const std::string& file) {
        ImportOptions with;
        with.blender = o.import.blender;
        with.textureBudget = o.import.textureBudget;
        gui.error.clear();
        loader.start(file, with);
    };
    float pathTime = 0, step = 1 / 60.f;
    double last = glfwGetTime();
    while (!glfwWindowShouldClose(gpu.window)) {
        glfwPollEvents();
        double now = glfwGetTime();
        float dt = std::clamp(float(now - last), 1e-4f, .1f);
        last = now;
        step += (dt - step) * .1f; // smoothed step: frame time noise must not reach the camera
        ImGuiIO& io = ImGui::GetIO();
        auto pressed = [&](int k) {
            bool p = keys.pressed[k] && !io.WantCaptureKeyboard;
            keys.pressed[k] = false;
            return p;
        };
        if (pressed(GLFW_KEY_ESCAPE)) glfwSetWindowShouldClose(gpu.window, 1);
        if (pressed(GLFW_KEY_O) || gui.ask) {
            gui.ask = false;
            std::string file = askForFile();
            if (!file.empty()) open(file);
            last = glfwGetTime();
        }
        if (!keys.dropped.empty()) {
            open(keys.dropped);
            keys.dropped.clear();
        }
        if (gui.reload) {
            gui.reload = false;
            gui.error.clear();
            loader.start(shown, gui.import);
        }
        SceneLoader::Result loaded;
        if (loader.take(loaded)) {
            replace(loaded);
            last = glfwGetTime();
        }
        if (gui.moveSun) {
            gui.moveSun = false;
            gpu.waitIdle();
            scene.setDaylight(gpu, gui.sun);
            r.sceneChanged();
        }
        if (pressed(GLFW_KEY_G)) gui.visible = !gui.visible;
        if (pressed(GLFW_KEY_N)) r.settings.denoiser = Denoiser((int(r.settings.denoiser) + 1) % 3);
        if (pressed(GLFW_KEY_T)) r.settings.split = r.settings.split > 0 ? 0.f : .5f;
        if (pressed(GLFW_KEY_R)) {
            r.settings.reference = !r.settings.reference;
            r.resetHistory();
        }
        for (int i = 0; i < 9; i++)
            if (pressed(GLFW_KEY_1 + i) && size_t(i) < scene.cameras.size()) {
                gui.camera = i;
                rig.jump(View::look(scene.cameras[size_t(i)]));
                r.resetHistory();
            }
        VkCommandBuffer cmd = gpu.beginFrame();
        if (!cmd) {
            glfwWaitEventsTimeout(.05);
            continue;
        }
        if (gpu.resized) {
            gpu.resized = false;
            r.resize(gpu.extent.width, gpu.extent.height);
        }
        rig.update(gpu.window, step, !io.WantCaptureKeyboard, !io.WantCaptureMouse);
        pathTime = path == "static" ? 0 : pathTime + step;
        View v = path == "static" ? rig.view : pathView(path, rig.view, scene, pathTime, o.amount);
        ImGui_ImplVulkan_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();
        if (gui.visible) gui.draw(gpu, scene, r, rig, path);
        gui.drawStatus(gpu, loader);
        ImGui::Render();
        r.render(cmd, v, step);
        if (r.rescued) scene.notes.push_back(RESCUED);
        r.rescued = false;
        gpu.endFrame(r.finalImage().handle,
                     [](VkCommandBuffer c) { ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), c); });
    }
    glfwHideWindow(gpu.window);
    loader.finish();
    gui.destroy(gpu);
}

// Runs several captures from a text file, without restarting the program in between.
void runBatch(Gpu& gpu, Scene& scene, Renderer& r, const Options& base) {
    std::ifstream f(std::filesystem::u8path(base.batch));
    if (!f) fail("Cannot read " + base.batch);
    std::string line;
    std::string shown = base.scene;
    while (std::getline(f, line)) {
        std::istringstream in(line);
        std::vector<std::string> words{"rtrt"};
        std::string w;
        while (in >> w) words.push_back(w);
        if (words.size() == 1 || words[1][0] == '#') continue;
        Options o = parse(words);
        fprintf(stderr, "\n%s\n", line.c_str());
        if (!o.scene.empty() && o.scene != shown) {
            o.import.textureBudget = base.import.textureBudget;
            SceneData d = readScene(o.scene, o.import);
            scene.destroy(gpu);
            scene.build(gpu, d, shown = o.scene);
            r.sceneChanged();
        }
        if (!o.ev && base.ev) {
            o.settings.exposure = base.settings.exposure;
            o.ev = true;
        }
        r.settings = o.settings;
        startSettings(r, scene, o);
        r.resize(uint32_t(o.width), uint32_t(o.height));
        r.resetHistory();
        capture(gpu, scene, r, o);
        if (o.settings.check) report(r.stats());
    }
}

} // namespace

// Opens the scene and starts either the window or a capture.
int runViewer(int argc, char** argv) {
    try {
        Options o = parse(arguments(argc, argv));
        if (o.help) {
            fputs(HELP, stdout);
            return 0;
        }
        GLFWwindow* window = nullptr;
        Keys keys; // from the start, so that nothing is lost while the first scene loads
        if (!o.capture) {
            if (!glfwInit() || !glfwVulkanSupported()) fail("GLFW could not start with Vulkan");
            glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
            window = glfwCreateWindow(o.width, o.height, "ReSTIR path tracer", nullptr, nullptr);
            if (!window) fail("Could not open a window");
            glfwSetWindowUserPointer(window, &keys);
            glfwSetKeyCallback(window, onKey);
            glfwSetDropCallback(window, onDrop);
        }
        const bool named = !o.scene.empty();
        if (o.scene.empty()) o.scene = findFile("models/restaurant/restaurant.rts");
        if (o.scene.empty()) o.scene = findFile("models/sample/sample.obj");
        if (o.scene.empty()) fail("No scene found, pass one with --scene");
        std::string shaders = findFile("spv/rt/gbuffer.spv");
        if (shaders.empty()) fail("Compiled shaders not found: run build_shaders.bat");
        shaders = shaders.substr(0, shaders.find_last_of('/'));
        Gpu gpu;
        gpu.vsync = o.vsync;
        gpu.init(window, o.validate);
        o.import.textureBudget = std::max(size_t(512) << 20, size_t(gpu.memorySize() * .35));
        Scene scene;
        std::string trouble;
        {
            auto t0 = std::chrono::steady_clock::now();
            auto start = [&] {
                SceneData d = readFirst(gpu, o.scene, o.import);
                fprintf(stderr, "read in %.1f s\n",
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                std::string why = Scene::obstacle(gpu, d, VkDeviceSize(600) << 20); // render targets and the network
                if (!why.empty()) fail(why);
                scene.build(gpu, d, o.scene);
            };
            try {
                start();
            } catch (const std::exception& e) {
                if (window && glfwWindowShouldClose(window)) {
                    scene.destroy(gpu);
                    gpu.destroy();
                    glfwDestroyWindow(window);
                    glfwTerminate();
                    return 0;
                }
                // In a window, show the reason in front of a scene that works
                const std::string other = findFile("models/sample/sample.obj");
                if (!window || !named || other.empty()) throw;
                trouble = o.scene.substr(o.scene.find_last_of("/\\") + 1) + ": " + e.what();
                fprintf(stderr, "%s\n", trouble.c_str());
                scene.destroy(gpu);
                o.scene = other;
                o.import.scale = 1;
                o.import.up = 0;
                o.camera = "0";
                start();
            }
        }
        Renderer r;
        r.settings = o.settings;
        if (window) {
            o.width = int(gpu.extent.width);
            o.height = int(gpu.extent.height);
        }
        r.init(gpu, scene, shaders, uint32_t(o.width), uint32_t(o.height));
        r.settings.exposure = o.settings.exposure;
        startSettings(r, scene, o);
        gpu.resized = false;
        if (!o.batch.empty())
            runBatch(gpu, scene, r, o);
        else if (o.capture) {
            capture(gpu, scene, r, o);
            if (o.settings.check) report(r.stats());
        } else
            interact(gpu, scene, r, o, keys, trouble);
        r.destroy();
        scene.destroy(gpu);
        gpu.destroy();
        if (window) {
            glfwDestroyWindow(window);
            glfwTerminate();
        }
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}

} // namespace rt
