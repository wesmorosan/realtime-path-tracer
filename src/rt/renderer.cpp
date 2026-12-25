// Records the passes of a frame and owns every image and buffer they share.

#include "renderer.h"
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/packing.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>

namespace rt {

// World-to-camera matrix.
glm::mat4 View::matrix() const {
    glm::mat4 s = glm::rotate(glm::mat4(1), glm::radians(spin), glm::vec3(0, 1, 0)),
              t = glm::rotate(glm::mat4(1), glm::radians(tilt), glm::vec3(1, 0, 0));
    return t * s * glm::translate(glm::mat4(1), -eye);
}

// Turns a camera of the scene into angles that the controls can change.
View View::look(const CameraPreset& c) {
    glm::vec3 d = glm::normalize(c.dir);
    View v;
    v.eye = c.eye;
    v.spin = glm::degrees(std::atan2(d.x, -d.z));
    v.tilt = -glm::degrees(std::asin(d.y));
    v.ry = c.tanHalfHeight;
    return v;
}

static const VkDeviceSize METER_BYTES = 128 * 128 * 8;
static const float METER_TARGET = -2.5f; // stops: middle gray, and what the test scenes have
static const char* const PASSES[] = {
    "gbuffer", "reflect",          "initial",        "check",    "temporal", "shift",  "resolve",
    "dupmap",  "classic_temporal", "classic_atrous", "taa",      "upsample", "bloom",  "tonemap"};

// Creates pipelines, descriptors and buffers.
void Renderer::init(Gpu& gpu, Scene& scene, const std::string& folder, uint32_t w, uint32_t h) {
    gpu_ = &gpu;
    scene_ = &scene;
    folder_ = folder;
    VkDevice dev = gpu.device;
    // Room for scenes that are opened later. The slots a scene does not use stay unbound.
    const VkPhysicalDeviceLimits& most = gpu.properties.limits;
    textureLimit_ = std::min({4096u, most.maxPerStageDescriptorSampledImages - 64, most.maxPerStageDescriptorSamplers - 64,
                              most.maxDescriptorSetSampledImages - 64, most.maxPerStageResources - 128});
    const uint32_t textures = textureLimit_;
    if (scene.textures.size() > textures) fail("The scene has too many textures");
    const VkDescriptorType S = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                           T = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    std::vector<VkDescriptorSetLayoutBinding> b;
    auto bind = [&](uint32_t slot, VkDescriptorType type, uint32_t count = 1) {
        b.push_back({slot, type, count, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
    };
    bind(B_TLAS, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR);
    bind(B_FRAME, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    for (uint32_t s : {B_COLOR, B_DEPTH, B_MOTION, B_NORMAL, B_DIFFUSE, B_SPECULAR, B_HITDIST, B_EXTRA,
                       B_TINT, B_OUTPUT, B_ACCUM, B_FINAL})
        bind(s, S);
    bind(B_HIST, S, HIST_COUNT);
    bind(B_BLOOM, S, BLOOM_LEVELS);
    bind(B_SKY, T);
    bind(B_VIEWS, T, VIEW_COUNT);
    bind(B_TEXTURES, T, textures);
    std::vector<VkDescriptorBindingFlags> flags(b.size(), 0);
    flags.back() = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
    VkDescriptorSetLayoutBindingFlagsCreateInfo fi{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO, nullptr, uint32_t(flags.size()),
        flags.data()};
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, &fi, 0,
                                       uint32_t(b.size()), b.data()};
    check(vkCreateDescriptorSetLayout(dev, &li, nullptr, &setLayout_), "vkCreateDescriptorSetLayout");
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
    VkPipelineLayoutCreateInfo pi{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &setLayout_, 1, &range};
    check(vkCreatePipelineLayout(dev, &pi, nullptr, &layout_), "vkCreatePipelineLayout");
    VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 2},
                                    {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2},
                                    {S, 80},
                                    {T, 2 * (textures + VIEW_COUNT + 1)}};
    VkDescriptorPoolCreateInfo di{
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, Gpu::FRAMES, 4, sizes};
    check(vkCreateDescriptorPool(dev, &di, nullptr, &pool_), "vkCreateDescriptorPool");
    VkDescriptorSetLayout layouts[] = {setLayout_, setLayout_};
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, pool_,
                                   Gpu::FRAMES, layouts};
    check(vkAllocateDescriptorSets(dev, &ai, sets_), "vkAllocateDescriptorSets");
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = si.minFilter = VK_FILTER_LINEAR;
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    vkCreateSampler(dev, &si, nullptr, &linear_);
    for (Buffer& f : frame_) f = gpu.buffer(sizeof(Frame), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true);
    for (const char* p : PASSES)
        pipelines_.push_back({p, gpu.computePipeline(folder + "/" + p + ".spv", layout_)});
    stats_ = gpu.buffer(CHECK_TYPES * CHECK_SLOTS * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
    memset(stats_.map, 0, size_t(stats_.size));
    for (Buffer& m : meter_) m = gpu.readback(METER_BYTES);
    settings.exposure = std::log2(scene.exposure);
    network.init(gpu);
    resize(w, h);
}

// Resolution at which rays are traced. Reference renders always use the full size.
glm::uvec2 Renderer::internalSize() const {
    if (settings.reference || settings.accumulate) return out_;
    const float scale[] = {1, 1.5f, 2, 3};
    float s = scale[std::clamp(settings.quality, 0, 3)];
    return {uint32_t(std::ceil(out_.x / s)), uint32_t(std::ceil(out_.y / s))};
}

// Recreates everything that depends on the size of the picture.
void Renderer::resize(uint32_t w, uint32_t h) {
    gpu_->waitIdle();
    shown_ = {w, h};
    destroyImages();
    createImages();
}

// Points the shaders to the new scene and forgets the old frames.
void Renderer::sceneChanged() {
    gpu_->waitIdle();
    writeDescriptors();
    resetHistory();
}

// Picks the exposure that puts the middle of the brightness range where the two scenes of this project have it.
// Works on the smallest bloom level, a blurred copy of the picture with a few hundred pixels.
void Renderer::readMeter() {
    const uint32_t w = std::min(bloom_[BLOOM_LEVELS - 1].width, 128u), h = std::min(bloom_[BLOOM_LEVELS - 1].height, 128u);
    const uint16_t* p = static_cast<const uint16_t*>(meter_[gpu_->frame].map);
    std::vector<float> l;
    for (uint32_t i = 0; i < w * h; i++) {
        glm::vec3 c(glm::unpackHalf1x16(p[4 * i]), glm::unpackHalf1x16(p[4 * i + 1]), glm::unpackHalf1x16(p[4 * i + 2]));
        float x = glm::dot(c, glm::vec3(.2126f, .7152f, .0722f));
        if (std::isfinite(x)) l.push_back(std::log2(std::max(x, 1e-6f)));
    }
    if (l.empty()) return;
    std::sort(l.begin(), l.end());
    // The empty black around an object says nothing about the light on it
    const float black = l[l.size() * 98 / 100] - 14;
    const size_t empty = std::lower_bound(l.begin(), l.end(), black) - l.begin();
    if (l.size() - empty > l.size() / 50) l.erase(l.begin(), l.begin() + empty);
    size_t a = l.size() / 5, b = std::max(a + 1, l.size() * 9 / 10);
    float sum = 0;
    for (size_t i = a; i < b; i++) sum += l[i];
    // The picture was exposed already when the bloom was made
    float now = sum / (b - a);
    if (rescue_ && settings.sky <= 0 && now - settings.exposure < -16) { // the lamps are walled in, or face away
        settings.sky = 1;
        settings.exposure = 0;
        history_ = false;
        adjusting_ = 1;
        rescue_ = false;
        rescued = true;
        return;
    }
    if (now < -19) return; // nothing but black
    settings.exposure = std::clamp(settings.exposure + METER_TARGET - now, -12.f, 16.f);
    if (std::abs(METER_TARGET - now) > .3f) history_ = false; // the denoiser would fade slowly from the old brightness
}

void Renderer::createImages() {
    // Denoisers guess at the border, where half of the neighbors are missing, and the guess flickers. So the
    // picture gets a margin that nobody sees.
    bool average = settings.reference || settings.accumulate;
    out_ = shown_ + 2 * (average ? 0u : (shown_.y / 60 + 3) & ~3u);
    size_ = internalSize();
    const VkImageUsageFlags use = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    auto make = [&](Image& i, VkFormat f, glm::uvec2 s) {
        i = gpu_->image(std::max(1u, s.x), std::max(1u, s.y), f, use);
    };
    const VkFormat hdr = VK_FORMAT_R16G16B16A16_SFLOAT, small = VK_FORMAT_R8G8B8A8_UNORM;
    for (Image* i : {&color_, &normal_, &extra_, &hist_[0], &hist_[1], &hist_[2], &hist_[3]})
        make(*i, hdr, size_);
    make(depth_, VK_FORMAT_R32_SFLOAT, size_);
    make(motion_, VK_FORMAT_R16G16_SFLOAT, size_);
    make(diffuse_, small, size_);
    make(specular_, small, size_);
    make(tint_, small, size_);
    make(hitDistance_, VK_FORMAT_R16_SFLOAT, size_);
    make(accum_, VK_FORMAT_R32G32B32A32_SFLOAT,
         settings.reference || settings.accumulate ? size_ : glm::uvec2(1));
    for (int i : {4, 5}) make(hist_[i], hdr, out_);
    make(output_, hdr, out_);
    make(final_, small, shown_);
    for (int l = 0; l < BLOOM_LEVELS; l++) make(bloom_[l], hdr, out_ >> uint32_t(l + 1));
    VkDeviceSize n = VkDeviceSize(size_.x) * size_.y;
    for (Buffer& s : surf_) s = gpu_->storage(n * sizeof(Surface));
    for (Buffer* r : {&init_, &temp_, &res_[0], &res_[1]}) *r = gpu_->storage(n * sizeof(Reservoir));
    shifts_ = gpu_->storage(n * 3 * sizeof(Shifted));
    dup_ = gpu_->storage(n * 4);
    gpu_->immediate([&](VkCommandBuffer cmd) {
        VkClearColorValue zero{};
        VkImageSubresourceRange all{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        std::vector<Image*> list{&color_,       &depth_, &motion_, &normal_, &diffuse_, &specular_,
                                 &hitDistance_, &extra_, &tint_,   &output_, &accum_,   &final_};
        for (Image& i : hist_) list.push_back(&i);
        for (Image& i : bloom_) list.push_back(&i);
        for (Image* i : list) {
            Gpu::transition(cmd, i->handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
            vkCmdClearColorImage(cmd, i->handle, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &all);
        }
        for (Buffer* b : {&surf_[0], &surf_[1], &init_, &temp_, &res_[0], &res_[1], &shifts_, &dup_})
            vkCmdFillBuffer(cmd, b->handle, 0, VK_WHOLE_SIZE, 0);
    });
    if (!pairs_.handle || pairRadius_ != settings.spatialRadius) createPairs();
    networkReady_ = settings.denoiser == Denoiser::RayReconstruction && !settings.reference &&
                    !settings.accumulate &&
                    network.resize(*gpu_, size_.x, size_.y, out_.x, out_.y, settings.preset);
    preset_ = settings.preset;
    writeDescriptors();
    resetHistory();
}

// Frees what createImages() made.
void Renderer::destroyImages() {
    for (Image* i : {&color_, &depth_, &motion_, &normal_, &diffuse_, &specular_, &hitDistance_, &extra_,
                     &tint_, &output_, &accum_, &final_})
        gpu_->destroy(*i);
    for (Image& i : hist_) gpu_->destroy(i);
    for (Image& i : bloom_) gpu_->destroy(i);
    for (Buffer* b : {&surf_[0], &surf_[1], &init_, &temp_, &res_[0], &res_[1], &shifts_, &dup_})
        gpu_->destroy(*b);
}

// Reuse textures: every entry holds the offset to a partner, and partner(partner(p)) == p.
// Start with neighbors paired up, then shuffle inside 2x2 blocks often enough that the distance follows a
// Gaussian.
void Renderer::createPairs() {
    const int sizes[] = {254, 230, 210};
    std::vector<int16_t> out;
    std::mt19937 rng(7);
    pairRadius_ = settings.spatialRadius;
    float s = std::sqrt(8 / (9 * 3.14159265f)) * pairRadius_, s2 = s * s;
    int rounds = int(s2 / 2 + 1.46f / s + 1.76f / s2 + .656f / (s2 * s) + .5f);
    for (int N : sizes) {
        std::vector<uint32_t> id(size_t(N) * N);
        for (size_t i = 0; i < id.size(); i++) id[i] = uint32_t(i / 2);
        for (int r = 0; r < rounds; r++)
            for (int y = r & 1; y < N + (r & 1); y += 2)
                for (int x = r & 1; x < N + (r & 1); x += 2) {
                    uint32_t* q[] = {&id[y % N * N + x % N], &id[y % N * N + (x + 1) % N],
                                     &id[(y + 1) % N * N + x % N], &id[(y + 1) % N * N + (x + 1) % N]};
                    uint32_t v = rng();
                    std::swap(*q[3], *q[v % 4]);
                    std::swap(*q[2], *q[(v >> 8) % 3]);
                    std::swap(*q[1], *q[(v >> 16) % 2]);
                }
        std::vector<int> first(id.size() / 2 + 1, -1);
        size_t base = out.size();
        out.resize(base + 2 * id.size());
        auto wrap = [&](int d) { return d > N / 2 ? d - N : d < -N / 2 ? d + N : d; };
        for (int i = 0; i < int(id.size()); i++) {
            int& f = first[id[i]];
            if (f < 0) {
                f = i;
                continue;
            }
            int dx = wrap(i % N - f % N), dy = wrap(i / N - f / N);
            out[base + 2 * f] = int16_t(dx);
            out[base + 2 * f + 1] = int16_t(dy);
            out[base + 2 * i] = int16_t(-dx);
            out[base + 2 * i + 1] = int16_t(-dy);
        }
    }
    if (!pairs_.handle) pairs_ = gpu_->storage(out.size() * 2);
    gpu_->upload(pairs_, out.data(), out.size() * 2);
}

// Binds images, textures and the scene for every frame in flight.
void Renderer::writeDescriptors() {
    for (uint32_t f = 0; f < Gpu::FRAMES; f++) {
        std::vector<VkWriteDescriptorSet> w;
        std::vector<std::vector<VkDescriptorImageInfo>> info;
        info.reserve(32);
        auto images = [&](uint32_t slot, VkDescriptorType type, std::vector<VkDescriptorImageInfo> i) {
            info.push_back(std::move(i));
            w.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets_[f], slot, 0,
                         uint32_t(info.back().size()), type, info.back().data()});
        };
        auto store = [&](uint32_t slot, const Image& i) {
            images(slot, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                   {{VK_NULL_HANDLE, i.view, VK_IMAGE_LAYOUT_GENERAL}});
        };
        store(B_COLOR, color_);
        store(B_DEPTH, depth_);
        store(B_MOTION, motion_);
        store(B_NORMAL, normal_);
        store(B_DIFFUSE, diffuse_);
        store(B_SPECULAR, specular_);
        store(B_HITDIST, hitDistance_);
        store(B_EXTRA, extra_);
        store(B_TINT, tint_);
        store(B_OUTPUT, output_);
        store(B_ACCUM, accum_);
        store(B_FINAL, final_);
        std::vector<VkDescriptorImageInfo> hist, bloom, views(VIEW_COUNT), tex;
        for (Image& i : hist_) hist.push_back({VK_NULL_HANDLE, i.view, VK_IMAGE_LAYOUT_GENERAL});
        for (Image& i : bloom_) bloom.push_back({VK_NULL_HANDLE, i.view, VK_IMAGE_LAYOUT_GENERAL});
        images(B_HIST, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, hist);
        images(B_BLOOM, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, bloom);
        auto view = [&](uint32_t n, const Image& i) {
            views[n] = {linear_, i.view, VK_IMAGE_LAYOUT_GENERAL};
        };
        view(VIEW_OUTPUT, output_);
        view(VIEW_COLOR, color_);
        for (int i = 0; i < HIST_COUNT; i++) view(VIEW_HIST + i, hist_[i]);
        for (int i = 0; i < BLOOM_LEVELS; i++) view(VIEW_BLOOM + i, bloom_[i]);
        view(VIEW_MOTION, motion_);
        view(VIEW_NORMAL, normal_);
        view(VIEW_DIFFUSE, diffuse_);
        view(VIEW_SPECULAR, specular_);
        view(VIEW_DEPTH, depth_);
        view(VIEW_HITDIST, hitDistance_);
        images(B_VIEWS, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, views);
        images(B_SKY, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
               {{scene_->skySampler, scene_->sky.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}});
        for (Image& t : scene_->textures)
            tex.push_back({scene_->sampler, t.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
        if (!tex.empty()) images(B_TEXTURES, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, tex);
        VkWriteDescriptorSetAccelerationStructureKHR as{
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR, nullptr, 1, &scene_->tlas};
        w.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &as, sets_[f], B_TLAS, 0, 1,
                     VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR});
        VkDescriptorBufferInfo bi{frame_[f].handle, 0, sizeof(Frame)};
        w.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets_[f], B_FRAME, 0, 1,
                     VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bi});
        vkUpdateDescriptorSets(gpu_->device, uint32_t(w.size()), w.data(), 0, nullptr);
    }
}

// Runs one compute pass over w x h pixels, with an optional GPU timer.
void Renderer::dispatch(VkCommandBuffer cmd, const char* pass, uint32_t w, uint32_t h, const Push* push,
                        const char* timer) {
    VkPipeline p = VK_NULL_HANDLE;
    for (auto& x : pipelines_)
        if (x.first == pass) p = x.second;
    bool rays = !strcmp(pass, "reflect") || !strcmp(pass, "initial") || !strcmp(pass, "check") ||
                !strcmp(pass, "temporal") || !strcmp(pass, "shift");
    if (timer) gpu_->timerBegin(cmd, timer);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    if (push) vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push), push);
    vkCmdDispatch(cmd, (w + 7) / 8, rays ? (h + 3) / 4 : (h + 7) / 8, 1);
    Gpu::barrier(cmd);
    if (timer) gpu_->timerEnd(cmd);
}

// Halton sequence, used to jitter the camera.
static float halton(uint32_t i, uint32_t b) {
    float f = 1, r = 0;
    while (i) {
        f /= b;
        r += f * (i % b);
        i /= b;
    }
    return r;
}

// Records one complete frame, from primary visibility to the final image.
void Renderer::render(VkCommandBuffer cmd, const View& view, float dt) {
    if (adjusting_) { // the meter shows what was drawn two frames ago
        const uint32_t n = adjusting_++;
        const bool look = rescue_ && settings.sky <= 0; // give the lamps a few more frames to show up
        if ((n == 4 && !look) || n == 9 || n == 18) readMeter();
        if (n == 9) rescue_ = false;
        if (n >= 18) adjusting_ = 0;
    }
    const Settings& s = settings;
    bool average = s.reference || s.accumulate;
    if (internalSize() != size_ || average != (last_.reference || last_.accumulate) ||
        s.denoiser != last_.denoiser || s.preset != preset_) {
        gpu_->waitIdle();
        destroyImages();
        createImages();
    }
    if (pairRadius_ != s.spatialRadius) {
        gpu_->waitIdle();
        createPairs();
    }
    bool moved = view.eye != prevView_.eye || view.spin != prevView_.spin || view.tilt != prevView_.tilt ||
                 view.ry != prevView_.ry;
    if (moved || s.bounces != last_.bounces || s.sky != last_.sky || s.lamps != last_.lamps)
        accumulated_ = 0;

    // ---- camera
    Frame f{};
    float aspect = float(out_.x) / out_.y, ry = view.ry * out_.y / shown_.y;
    glm::mat4 v = view.matrix(), proj(0);
    const float zn = .05f;
    glm::mat3 r = glm::transpose(glm::mat3(v));
    proj[0][0] = 1 / (ry * aspect);
    proj[1][1] = -1 / ry;
    proj[3][2] = zn;
    proj[2][3] = -1; // infinite, reversed depth
    f.cam = {view.eye, 0, r[0] * ry * aspect, 0, r[1] * ry, 0, -r[2], 0, proj * v};
    f.prev = history_ ? prevCamera_ : f.cam;
    uint32_t phase = average ? 1u << 16 : std::max(16u, uint32_t(8.f * out_.y / size_.y * out_.x / size_.x));
    f.jitter = {halton(index_ % phase + 1, 2) - .5f, halton(index_ % phase + 1, 3) - .5f};
    if (!average && s.denoiser == Denoiser::Off) f.jitter = {}; // nothing would average it out
    f.prevJitter = history_ ? prevJitter_ : f.jitter;

    // ---- scene and per-pixel buffers
    const Scene& c = *scene_;
    uint32_t now = index_ & 1;
    f.verts = c.verts.address;
    f.tris = c.indices.address;
    f.triMat = c.triMat.address;
    f.geoms = c.geoms.address;
    f.insts = c.insts.address;
    f.mats = c.mats.address;
    f.lights = c.lights.address;
    f.alias = c.alias.address;
    f.skyAlias = c.skyAlias.address;
    f.surf = surf_[now].address;
    f.surfPrev = surf_[1 - now].address;
    f.resInit = init_.address;
    f.resTemp = temp_.address;
    f.resOut = res_[now].address;
    f.resPrev = res_[1 - now].address;
    f.shifts = shifts_.address;
    f.pairs = pairs_.address;
    f.dup = dup_.address;
    f.stats = stats_.address;
    f.size = size_;
    f.outSize = out_;
    f.index = index_;
    f.seedFrame = uint32_t(index_ + seedOffset * 1000003ull);
    f.lightCount = c.lightCount;
    f.mode = 0;
    f.skyScale = c.skyScale * s.sky;
    f.skyTint = c.skyTint;
    f.skyProb = c.lightCount == 0 ? 1.f : f.skyScale * c.skyAverage <= 0 ? 0.f : s.lamps > 0 ? c.skyShare : 1.f;
    f.lightPower = c.lightPower;
    f.exposure = std::exp2(s.exposure);
    f.fireflyClamp = s.fireflyClamp / f.exposure;
    f.skySize = c.skySize;
    f.skyAliasSize = c.skyAliasSize;
    f.maxBounces = uint32_t(std::clamp(s.bounces, 1, 12));
    f.lightCandidates = uint32_t(std::clamp(s.lightCandidates, 1, 32));
    f.spatialCount = uint32_t(std::clamp(s.spatialCount, 0, 3));
    f.historyValid = history_;
    f.cCap = s.confidenceCap;
    f.cCapMin = 1;
    f.dupAlpha = .1f;
    f.minRough = .045f;
    f.footprint = .0002f;
    f.lodBias = average || s.denoiser == Denoiser::Off ? 0.f : std::log2(float(size_.x) / out_.x) - .5f;
    f.lampScale = s.lamps;
    bool overTime =
        s.temporal == 1 ||
        (s.temporal == 2 && (average || s.denoiser != Denoiser::RayReconstruction || !networkReady_));
    f.flags = (overTime ? FLAG_TEMPORAL : 0) | (s.spatial ? FLAG_SPATIAL : 0) |
              (s.duplicationMap ? FLAG_DUP_MAP : 0) | (s.reference ? FLAG_REFERENCE : 0) |
              (s.vectorWeights ? FLAG_VEC_WEIGHT : 0) | (s.glassReflections ? FLAG_REFLECT : 0) |
              (s.accumulate ? FLAG_ACCUM : 0);
    std::mt19937 rng(f.seedFrame * 2654435761u);
    f.pairOffset0 = {int(rng() % 254), int(rng() % 254)};
    f.pairOffset1 = {int(rng() % 230), int(rng() % 230)};
    f.pairOffset2 = {int(rng() % 210), int(rng() % 210)};
    f.pairFlip = rng() & 511;
    f.accum = accumulated_;
    f.dt = dt;
    f.time = 0;
    memcpy(frame_[gpu_->frame].map, &f, sizeof f);

    // ---- path tracing
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &sets_[gpu_->frame], 0,
                            nullptr);
    Gpu::barrier(cmd);
    uint32_t w = size_.x, h = size_.y;
    dispatch(cmd, "gbuffer", w, h, nullptr, "G-buffer");
    dispatch(cmd, "reflect", w, h, nullptr, "Glass reflections");
    dispatch(cmd, "initial", w, h, nullptr, "Initial paths");
    if (s.check) dispatch(cmd, "check", w, h);
    if (!s.reference) {
        dispatch(cmd, "temporal", w, h, nullptr, "Temporal reuse");
        if (s.spatial) dispatch(cmd, "shift", w, h, nullptr, "Spatial shifts");
    }
    dispatch(cmd, "resolve", w, h, nullptr, "Resolve");
    if (!s.reference && s.duplicationMap && overTime)
        dispatch(cmd, "dupmap", w, h, nullptr, "Duplication map");

    // ---- denoising
    int source = VIEW_COLOR;
    bool done = false;
    // Without an RTX card or the network, the classic filter takes over
    if (!average && (s.denoiser == Denoiser::Classic || (s.denoiser == Denoiser::RayReconstruction && !networkReady_))) {
        gpu_->timerBegin(cmd, "History + a-trous");
        Push p{glm::ivec2(size_), int(now), 0, float(s.classicHistory)};
        dispatch(cmd, "classic_temporal", w, h, &p);
        int from = VIEW_HIST + int(now);
        for (int i = 0; i < s.classicPasses; i++) {
            Push a{glm::ivec2(size_),
                   1 << i,
                   from,
                   64,
                   2,
                   float(2 + (i & 1)),
                   i == s.classicPasses - 1 ? 1.f : 0.f};
            dispatch(cmd, "classic_atrous", w, h, &a);
            from = VIEW_HIST + 2 + (i & 1);
        }
        bool changed = s.exposure != last_.exposure || s.sky != last_.sky || s.lamps != last_.lamps ||
                       s.bounces != last_.bounces;
        Push t{glm::ivec2(out_), from, 4 + int(now), 64, 16, changed ? 1.f : 0.f};
        dispatch(cmd, "taa", out_.x, out_.y, &t);
        done = true;
        gpu_->timerEnd(cmd);
    }
    if (!average && s.denoiser == Denoiser::RayReconstruction && networkReady_) {
        gpu_->timerBegin(cmd, "Ray Reconstruction");
        done = network.evaluate(cmd, {&color_, &depth_, &motion_, &normal_, &diffuse_, &specular_,
                                      &hitDistance_, &output_, -f.jitter, v, proj, dt * 1000, !history_});
        Gpu::barrier(cmd);
        gpu_->timerEnd(cmd);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &sets_[gpu_->frame], 0,
                                nullptr);
    }
    gpu_->timerBegin(cmd, "Display");
    if (!done) {
        Push p{glm::ivec2(out_), source, 0};
        dispatch(cmd, "upsample", out_.x, out_.y, &p);
    }
    for (int l = 0; l < BLOOM_LEVELS; l++) {
        Push p{{int(bloom_[l].width), int(bloom_[l].height)}, l, 0};
        dispatch(cmd, "bloom", bloom_[l].width, bloom_[l].height, &p);
    }
    if (adjusting_) {
        const Image& b = bloom_[BLOOM_LEVELS - 1];
        VkBufferImageCopy c{};
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        c.imageExtent = {std::min(b.width, 128u), std::min(b.height, 128u), 1};
        vkCmdCopyImageToBuffer(cmd, b.handle, VK_IMAGE_LAYOUT_GENERAL, meter_[gpu_->frame].handle, 1, &c);
        Gpu::barrier(cmd);
    }
    for (int l = BLOOM_LEVELS - 2; l >= 0; l--) {
        Push p{{int(bloom_[l].width), int(bloom_[l].height)}, l, 1};
        dispatch(cmd, "bloom", bloom_[l].width, bloom_[l].height, &p);
    }
    Push p{glm::ivec2(shown_), s.debugView, int(index_), s.bloom, s.split, s.vignette};
    dispatch(cmd, "tonemap", shown_.x, shown_.y, &p);
    gpu_->timerEnd(cmd);

    prevView_ = view;
    prevCamera_ = f.cam;
    prevJitter_ = f.jitter;
    last_ = s;
    history_ = true;
    index_++;
    accumulated_++;
}

void Renderer::destroy() {
    gpu_->waitIdle();
    network.destroy(*gpu_);
    destroyImages();
    gpu_->destroy(pairs_);
    gpu_->destroy(stats_);
    for (Buffer& b : frame_) gpu_->destroy(b);
    for (Buffer& b : meter_) gpu_->destroy(b);
    for (auto& p : pipelines_) vkDestroyPipeline(gpu_->device, p.second, nullptr);
    vkDestroySampler(gpu_->device, linear_, nullptr);
    vkDestroyDescriptorPool(gpu_->device, pool_, nullptr);
    vkDestroyPipelineLayout(gpu_->device, layout_, nullptr);
    vkDestroyDescriptorSetLayout(gpu_->device, setLayout_, nullptr);
}

} // namespace rt
