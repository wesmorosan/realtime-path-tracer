#pragma once
// Textures of imported scenes: read, combine into the layout the shaders expect, compress, and fit a budget.
// Needs no graphics card.
#include "scene.h"

namespace rt {

struct PictureSource { // a file, or a picture stored inside the scene file
    std::string name;  // for messages
    std::string file;  // UTF-8, empty when embedded
    const uint8_t* data = nullptr;
    size_t size = 0;                        // embedded and still compressed (PNG, JPEG, ...)
    uint32_t rawWidth = 0, rawHeight = 0;   // embedded as plain BGRA
};

// A decoded picture with 8-bit RGBA pixels.
struct Picture {
    int w = 0, h = 0;
    std::vector<uint8_t> rgba;
    const uint8_t* at(int x, int y) const { return &rgba[4 * (size_t(y) * w + x)]; }
    bool valid() const { return !rgba.empty(); }
};

struct TextureJob {
    enum Kind { Color, Normal, RoughMetal } kind = Color;
    int a = -1, b = -1;                 // sources. Color: picture, opacity. RoughMetal: roughness, metal
    int channelA = 0, channelB = 0;     // which channel of a and b holds the value (RoughMetal, opacity)
    bool alpha = false;                 // Color: keep the picture's own alpha
    bool flipGreen = true;              // Normal: the file follows the OpenGL convention
    bool preview = false;               // Color: keep a small copy for the processor
    // ---- result
    bool ok = false, transparent = false; // transparent: a good part of the picture has an alpha below one half
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0, height = 0, mips = 0;
    std::vector<uint8_t> bytes;
    Picture small;
    bool same(const TextureJob& o) const {
        return kind == o.kind && a == o.a && b == o.b && channelA == o.channelA && channelB == o.channelB &&
               alpha == o.alpha && flipGreen == o.flipGreen;
    }
};

// Runs all jobs on all processor cores. The largest allowed side is halved until the result fits "budget" bytes;
// returns that side. Jobs whose picture cannot be read keep ok == false.
int runTextureJobs(const std::vector<PictureSource>& sources, std::vector<TextureJob>& jobs, size_t budget,
                   int maxSide, const std::atomic<bool>* cancel = nullptr);

// Single steps, for the tests
bool readPicture(const PictureSource& s, Picture& out);
bool decodeDds(const uint8_t* data, size_t size, Picture& out);
void encodeBc7(const uint8_t* rgba16, uint8_t* out); // one 4x4 block
void encodeBc4(const uint8_t* values16, uint8_t* out);
std::vector<uint8_t> readFile(const std::string& utf8, size_t most = size_t(-1)); // empty when missing

} // namespace rt
