// Reads, combines and compresses the textures of imported scenes on several threads.

#include "import_textures.h"
#include "stb_image.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>

namespace rt {

// Reads up to "most" bytes. Missing files give an empty result.
std::vector<uint8_t> readFile(const std::string& utf8, size_t most) {
    std::error_code e;
    std::filesystem::path p = std::filesystem::u8path(utf8);
    if (!std::filesystem::is_regular_file(p, e)) return {};
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) return {};
    std::vector<uint8_t> d(std::min<size_t>(most, size_t(f.tellg())));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(d.data()), std::streamsize(d.size()));
    return f ? d : std::vector<uint8_t>();
}

// ------------------------------------------------------------------------------------------ DDS
namespace {

// Little-endian integers.
uint32_t u32(const uint8_t* p) { return p[0] | p[1] << 8 | p[2] << 16 | uint32_t(p[3]) << 24; }
uint32_t u16(const uint8_t* p) { return p[0] | p[1] << 8; }

// Decoders for the block formats found in DDS files. Each one handles a block of 4 x 4 pixels.
void decodeBc1(const uint8_t* p, uint8_t out[16][4], bool opaque) {
    uint32_t a = u16(p), b = u16(p + 2), bits = u32(p + 4);
    int c[4][4];
    auto wide = [](uint32_t v, int* o) {
        int r = v >> 11, g = v >> 5 & 63, l = v & 31;
        o[0] = r << 3 | r >> 2;
        o[1] = g << 2 | g >> 4;
        o[2] = l << 3 | l >> 2;
        o[3] = 255;
    };
    wide(a, c[0]);
    wide(b, c[1]);
    for (int k = 0; k < 4; k++) {
        if (a > b || opaque) {
            c[2][k] = (2 * c[0][k] + c[1][k]) / 3;
            c[3][k] = (c[0][k] + 2 * c[1][k]) / 3;
        } else {
            c[2][k] = (c[0][k] + c[1][k]) / 2;
            c[3][k] = 0;
        }
    }
    for (int i = 0; i < 16; i++, bits >>= 2)
        for (int k = 0; k < 4; k++) out[i][k] = uint8_t(c[bits & 3][k]);
}
void decodeBc4(const uint8_t* p, uint8_t out[16][4], int channel) {
    int v[8] = {p[0], p[1]};
    for (int i = 2; i < 8; i++)
        v[i] = v[0] > v[1] ? ((8 - i) * v[0] + (i - 1) * v[1]) / 7
               : i < 6     ? ((6 - i) * v[0] + (i - 1) * v[1]) / 5
                           : (i == 6 ? 0 : 255);
    uint64_t bits = 0;
    for (int i = 0; i < 6; i++) bits |= uint64_t(p[2 + i]) << (8 * i);
    for (int i = 0; i < 16; i++, bits >>= 3) out[i][channel] = uint8_t(v[bits & 7]);
}

// What the header of a DDS file says about its content.
struct Dds {
    int w = 0, h = 0, bits = 0;
    uint32_t mips = 1;
    enum { None, Bc1, Bc2, Bc3, Bc4, Bc5, Bc7, Plain } type = None;
    uint32_t mask[4]{};
    size_t start = 0;
};

// Parses the header. The type stays None when the file is not supported.
Dds readDds(const uint8_t* d, size_t n) {
    Dds r;
    if (n < 128 || memcmp(d, "DDS ", 4)) return r;
    r.h = int(u32(d + 12));
    r.w = int(u32(d + 16));
    r.mips = std::max(1u, u32(d + 28));
    r.start = 128;
    if (r.w < 1 || r.h < 1 || r.w > 32768 || r.h > 32768) return r;
    uint32_t flags = u32(d + 80), four = u32(d + 84);
    auto is = [&](const char* s) { return four == u32(reinterpret_cast<const uint8_t*>(s)); };
    if (flags & 4) {
        if (is("DXT1"))
            r.type = Dds::Bc1;
        else if (is("DXT2") || is("DXT3"))
            r.type = Dds::Bc2;
        else if (is("DXT4") || is("DXT5"))
            r.type = Dds::Bc3;
        else if (is("ATI1") || is("BC4U"))
            r.type = Dds::Bc4;
        else if (is("ATI2") || is("BC5U"))
            r.type = Dds::Bc5;
        else if (is("DX10") && n >= 148) {
            uint32_t f = u32(d + 128); // DXGI_FORMAT
            r.start = 148;
            r.type = f >= 70 && f <= 72   ? Dds::Bc1
                     : f >= 73 && f <= 75 ? Dds::Bc2
                     : f >= 76 && f <= 78 ? Dds::Bc3
                     : f == 79 || f == 80 ? Dds::Bc4
                     : f == 82 || f == 83 ? Dds::Bc5
                     : f >= 97 && f <= 99 ? Dds::Bc7
                                          : Dds::None;
            if (f >= 27 && f <= 32) { // R8G8B8A8
                r.type = Dds::Plain;
                r.bits = 32;
                for (int i = 0; i < 4; i++) r.mask[i] = 0xFFu << (8 * i);
            }
            if (f == 87 || f == 88 || f == 91) { // B8G8R8A8
                r.type = Dds::Plain;
                r.bits = 32;
                r.mask[0] = 0xFF0000;
                r.mask[1] = 0xFF00;
                r.mask[2] = 0xFF;
                r.mask[3] = 0xFF000000;
            }
        }
    } else {
        r.bits = int(u32(d + 88));
        for (int i = 0; i < 4; i++) r.mask[i] = u32(d + 92 + 4 * i);
        if (!(flags & 1)) r.mask[3] = 0;
        if (flags & 0x20000) r.mask[1] = r.mask[2] = r.mask[0]; // luminance
        if (r.bits == 8 || r.bits == 16 || r.bits == 24 || r.bits == 32) r.type = Dds::Plain;
    }
    return r;
}
} // namespace

// Unpacks the largest mip level to 8-bit RGBA.
bool decodeDds(const uint8_t* d, size_t n, Picture& o) {
    Dds t = readDds(d, n);
    if (t.type == Dds::None || t.type == Dds::Bc7) return false;
    o.w = t.w;
    o.h = t.h;
    if (t.type == Dds::Plain) {
        size_t bytes = size_t(t.bits / 8);
        if (t.start + size_t(t.w) * t.h * bytes > n) return false;
        o.rgba.resize(size_t(t.w) * t.h * 4);
        const uint8_t* p = d + t.start;
        for (size_t i = 0; i < size_t(t.w) * t.h; i++, p += bytes) {
            uint32_t v = 0;
            for (size_t k = 0; k < bytes; k++) v |= uint32_t(p[k]) << (8 * k);
            for (int k = 0; k < 4; k++) {
                uint32_t m = t.mask[k];
                if (!m) {
                    o.rgba[4 * i + k] = k == 3 ? 255 : 0;
                    continue;
                }
                uint32_t low = m & (~m + 1);
                o.rgba[4 * i + k] = uint8_t(uint64_t(v & m) / low * 255 / (m / low));
            }
        }
        return true;
    }
    const size_t block = t.type == Dds::Bc1 || t.type == Dds::Bc4 ? 8 : 16;
    const size_t bw = size_t(t.w + 3) / 4, bh = size_t(t.h + 3) / 4;
    if (t.start + bw * bh * block > n) return false;
    o.rgba.resize(size_t(t.w) * t.h * 4);
    for (size_t by = 0; by < bh; by++)
        for (size_t bx = 0; bx < bw; bx++) {
            const uint8_t* p = d + t.start + (by * bw + bx) * block;
            uint8_t c[16][4];
            for (auto& x : c) x[0] = x[1] = x[2] = 0, x[3] = 255;
            switch (t.type) {
            case Dds::Bc1: decodeBc1(p, c, false); break;
            case Dds::Bc2:
                decodeBc1(p + 8, c, true);
                for (int i = 0; i < 16; i++) c[i][3] = uint8_t((p[i / 2] >> (4 * (i & 1)) & 15) * 17);
                break;
            case Dds::Bc3:
                decodeBc1(p + 8, c, true);
                decodeBc4(p, c, 3);
                break;
            case Dds::Bc4:
                decodeBc4(p, c, 0);
                for (auto& x : c) x[1] = x[2] = x[0];
                break;
            default: // two channels: rebuild the third as for a normal map
                decodeBc4(p, c, 0);
                decodeBc4(p + 8, c, 1);
                for (auto& x : c) {
                    float u = x[0] / 127.5f - 1, v = x[1] / 127.5f - 1;
                    x[2] = uint8_t((std::sqrt(std::max(0.f, 1 - u * u - v * v)) + 1) * 127.5f);
                }
            }
            for (int y = 0; y < 4; y++)
                for (int x = 0; x < 4; x++) {
                    size_t px = bx * 4 + x, py = by * 4 + y;
                    if (px < size_t(t.w) && py < size_t(t.h))
                        memcpy(&o.rgba[4 * (py * t.w + px)], c[4 * y + x], 4);
                }
        }
    return true;
}

// ------------------------------------------------------------------------------------- reading
static bool decode(const uint8_t* d, size_t n, Picture& o) {
    if (n > 4 && !memcmp(d, "DDS ", 4)) return decodeDds(d, n, o);
    if (n > size_t(INT32_MAX)) return false;
    int c;
    stbi_uc* p = stbi_load_from_memory(d, int(n), &o.w, &o.h, &c, 4);
    if (!p) return false;
    o.rgba.assign(p, p + size_t(o.w) * o.h * 4);
    stbi_image_free(p);
    return true;
}

// Reads a picture from memory or from a file, in any supported format.
bool readPicture(const PictureSource& s, Picture& o) {
    if (s.rawWidth) {
        o.w = int(s.rawWidth);
        o.h = int(s.rawHeight);
        o.rgba.resize(size_t(o.w) * o.h * 4);
        for (size_t i = 0; i < o.rgba.size(); i += 4) {
            const uint8_t* p = s.data + i; // stored as BGRA
            o.rgba[i] = p[2];
            o.rgba[i + 1] = p[1];
            o.rgba[i + 2] = p[0];
            o.rgba[i + 3] = p[3];
        }
        return !o.rgba.empty();
    }
    if (s.data) return decode(s.data, s.size, o);
    std::vector<uint8_t> f = readFile(s.file);
    return !f.empty() && decode(f.data(), f.size(), o);
}

// Finds out the size of a picture without decoding it.
static bool pictureSize(const PictureSource& s, int& w, int& h) {
    if (s.rawWidth) {
        w = int(s.rawWidth);
        h = int(s.rawHeight);
        return true;
    }
    auto probe = [&](const uint8_t* d, size_t n) {
        Dds t = readDds(d, n);
        if (t.type != Dds::None) {
            w = t.w;
            h = t.h;
            return true;
        }
        int c;
        return n <= size_t(INT32_MAX) && stbi_info_from_memory(d, int(n), &w, &h, &c) != 0;
    };
    if (s.data) return probe(s.data, s.size);
    std::vector<uint8_t> f = readFile(s.file, 1 << 18);
    if (f.empty()) return false;
    if (probe(f.data(), f.size())) return true;
    f = readFile(s.file); // a long preamble before the size
    return !f.empty() && probe(f.data(), f.size());
}

// ----------------------------------------------------------------------------------- filtering
namespace {

// Lookup tables between sRGB and linear values.
struct Tables {
    float linear[256];
    uint8_t srgb[4097];
    Tables() {
        for (int i = 0; i < 256; i++) {
            float x = i / 255.f;
            linear[i] = x <= .04045f ? x / 12.92f : std::pow((x + .055f) / 1.055f, 2.4f);
        }
        for (int i = 0; i <= 4096; i++) {
            float x = i / 4096.f;
            srgb[i] = uint8_t((x <= .0031308f ? x * 12.92f : 1.055f * std::pow(x, 1 / 2.4f) - .055f) * 255 + .5f);
        }
    }
};
const Tables& tables() {
    static const Tables t;
    return t;
}

// Half the size. Color is averaged in linear light, normals stay normals.
Picture half(const Picture& p, TextureJob::Kind kind) {
    const Tables& t = tables();
    Picture o;
    o.w = std::max(1, p.w / 2);
    o.h = std::max(1, p.h / 2);
    o.rgba.resize(size_t(o.w) * o.h * 4);
    for (int y = 0; y < o.h; y++)
        for (int x = 0; x < o.w; x++) {
            int x0 = std::min(2 * x, p.w - 1), x1 = std::min(2 * x + 1, p.w - 1), y0 = std::min(2 * y, p.h - 1),
                y1 = std::min(2 * y + 1, p.h - 1);
            const uint8_t* q[4] = {p.at(x0, y0), p.at(x1, y0), p.at(x0, y1), p.at(x1, y1)};
            uint8_t* r = &o.rgba[4 * (size_t(y) * o.w + x)];
            if (kind == TextureJob::Color) {
                for (int k = 0; k < 3; k++)
                    r[k] = t.srgb[int((t.linear[q[0][k]] + t.linear[q[1][k]] + t.linear[q[2][k]] +
                                       t.linear[q[3][k]]) * 1024 + .5f)];
                r[3] = uint8_t((q[0][3] + q[1][3] + q[2][3] + q[3][3] + 2) / 4);
            } else if (kind == TextureJob::Normal) {
                float n[3];
                for (int k = 0; k < 3; k++) n[k] = (q[0][k] + q[1][k] + q[2][k] + q[3][k]) / 510.f - 1;
                float l = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
                for (int k = 0; k < 3; k++)
                    r[k] = uint8_t(std::clamp((n[k] / std::max(l, 1e-4f) + 1) * 127.5f + .5f, 0.f, 255.f));
                r[3] = 255;
            } else
                for (int k = 0; k < 4; k++) r[k] = uint8_t((q[0][k] + q[1][k] + q[2][k] + q[3][k] + 2) / 4);
        }
    return o;
}

// Samples one channel with bilinear filtering.
uint8_t bilinear(const Picture& p, float u, float v, int channel) {
    float x = std::clamp(u * p.w - .5f, 0.f, float(p.w - 1)), y = std::clamp(v * p.h - .5f, 0.f, float(p.h - 1));
    int x0 = int(x), y0 = int(y), x1 = std::min(x0 + 1, p.w - 1), y1 = std::min(y0 + 1, p.h - 1);
    float fx = x - x0, fy = y - y0;
    return uint8_t((p.at(x0, y0)[channel] * (1 - fx) + p.at(x1, y0)[channel] * fx) * (1 - fy) +
                   (p.at(x0, y1)[channel] * (1 - fx) + p.at(x1, y1)[channel] * fx) * fy + .5f);
}

// Tells height maps from normal maps by looking at a few thousand pixels.
bool isGray(const Picture& p) {
    size_t n = size_t(p.w) * p.h, step = std::max<size_t>(1, n / 4096), odd = 0, all = 0;
    for (size_t i = 0; i < n; i += step, all++) {
        const uint8_t* q = &p.rgba[4 * i];
        if (std::abs(q[0] - q[1]) > 8 || std::abs(q[1] - q[2]) > 8) odd++;
    }
    return odd * 50 < all;
}
Picture bumpToNormal(const Picture& p) { // green points along v, as the shaders expect
    Picture o;
    o.w = p.w;
    o.h = p.h;
    o.rgba.resize(p.rgba.size());
    const float strength = 2.f / 255 * std::max(1.f, p.w / 1024.f);
    auto h = [&](int x, int y) { return float(p.at((x + p.w) % p.w, (y + p.h) % p.h)[0]); };
    for (int y = 0; y < p.h; y++)
        for (int x = 0; x < p.w; x++) {
            float dx = (h(x + 1, y) - h(x - 1, y)) * strength, dy = (h(x, y + 1) - h(x, y - 1)) * strength,
                  l = 1 / std::sqrt(dx * dx + dy * dy + 1);
            uint8_t* r = &o.rgba[4 * (size_t(y) * p.w + x)];
            r[0] = uint8_t((-dx * l + 1) * 127.5f + .5f);
            r[1] = uint8_t((-dy * l + 1) * 127.5f + .5f);
            r[2] = uint8_t((l + 1) * 127.5f + .5f);
            r[3] = 255;
        }
    return o;
}
} // namespace

// --------------------------------------------------------------------------------- compression
// BC7 mode 6: one line through color space per block, 7 bits and a shared low bit per end point, 16 steps.
void encodeBc7(const uint8_t* px, uint8_t* out) {
    static const int W[16] = {0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64};
    float mean[4] = {}, d[16][4], cov[4][4] = {}, axis[4], e[2][4];
    for (int i = 0; i < 16; i++)
        for (int k = 0; k < 4; k++) mean[k] += px[4 * i + k] / 16.f;
    float widest = 0;
    int first = 0;
    for (int i = 0; i < 16; i++) {
        float l = 0;
        for (int k = 0; k < 4; k++) {
            d[i][k] = px[4 * i + k] - mean[k];
            l += d[i][k] * d[i][k];
        }
        if (l > widest) widest = l, first = i;
        for (int a = 0; a < 4; a++)
            for (int b = 0; b < 4; b++) cov[a][b] += d[i][a] * d[i][b];
    }
    for (int k = 0; k < 4; k++) axis[k] = widest > 0 ? d[first][k] : 0;
    for (int it = 0; it < 4 && widest > 0; it++) {
        float n[4] = {}, l = 0;
        for (int a = 0; a < 4; a++) {
            for (int b = 0; b < 4; b++) n[a] += cov[a][b] * axis[b];
            l += n[a] * n[a];
        }
        l = 1 / std::sqrt(std::max(l, 1e-20f));
        for (int k = 0; k < 4; k++) axis[k] = n[k] * l;
    }
    float lo = 1e9f, hi = -1e9f;
    for (auto& v : d) {
        float t = v[0] * axis[0] + v[1] * axis[1] + v[2] * axis[2] + v[3] * axis[3];
        lo = std::min(lo, t);
        hi = std::max(hi, t);
    }
    for (int k = 0; k < 4; k++) {
        e[0][k] = std::clamp(mean[k] + axis[k] * lo, 0.f, 255.f);
        e[1][k] = std::clamp(mean[k] + axis[k] * hi, 0.f, 255.f);
    }
    float best = 1e30f;
    int bq[2][4]{}, bp[2]{}, bi[16]{};
    for (int round = 0; round < 2; round++) {
        int q[2][4], p[2], idx[16];
        float r[2][4];
        for (int s = 0; s < 2; s++) {
            float err[2] = {};
            int c[2][4];
            for (int b = 0; b < 2; b++)
                for (int k = 0; k < 4; k++) {
                    c[b][k] = std::clamp(int((e[s][k] - b) / 2 + .5f), 0, 127);
                    float x = c[b][k] * 2 + b - e[s][k];
                    err[b] += x * x;
                }
            // fully opaque blocks must stay opaque: 255 needs the low bit
            p[s] = e[s][3] > 254.5f ? 1 : err[1] < err[0];
            for (int k = 0; k < 4; k++) {
                q[s][k] = c[p[s]][k];
                r[s][k] = float(q[s][k] * 2 + p[s]);
            }
        }
        float ax[4], len = 0, total = 0;
        for (int k = 0; k < 4; k++) {
            ax[k] = r[1][k] - r[0][k];
            len += ax[k] * ax[k];
        }
        for (int i = 0; i < 16; i++) {
            float t = 0;
            for (int k = 0; k < 4; k++) t += (px[4 * i + k] - r[0][k]) * ax[k];
            t = len > 0 ? std::clamp(t / len, 0.f, 1.f) * 64 : 0;
            int j = std::min(15, int(t / 64 * 15 + .5f));
            if (j > 0 && std::abs(W[j - 1] - t) < std::abs(W[j] - t)) j--;
            if (j < 15 && std::abs(W[j + 1] - t) < std::abs(W[j] - t)) j++;
            idx[i] = j;
            for (int k = 0; k < 4; k++) {
                float x = r[0][k] + ax[k] * W[j] / 64 - px[4 * i + k];
                total += x * x;
            }
        }
        if (total < best) {
            best = total;
            memcpy(bq, q, sizeof q);
            memcpy(bp, p, sizeof p);
            memcpy(bi, idx, sizeof idx);
        }
        if (round || total < 16) break;
        float aa = 0, bb = 0, ab = 0, sa[4] = {}, sb[4] = {}; // least squares end points for these steps
        for (int i = 0; i < 16; i++) {
            float w = W[idx[i]] / 64.f, v = 1 - w;
            aa += v * v;
            bb += w * w;
            ab += v * w;
            for (int k = 0; k < 4; k++) {
                sa[k] += v * px[4 * i + k];
                sb[k] += w * px[4 * i + k];
            }
        }
        float det = aa * bb - ab * ab;
        if (std::abs(det) < 1e-3f) break;
        for (int k = 0; k < 4; k++) {
            e[0][k] = std::clamp((bb * sa[k] - ab * sb[k]) / det, 0.f, 255.f);
            e[1][k] = std::clamp((aa * sb[k] - ab * sa[k]) / det, 0.f, 255.f);
        }
    }
    if (bi[0] >= 8) { // the first index is stored without its top bit
        std::swap(bq[0], bq[1]);
        std::swap(bp[0], bp[1]);
        for (int& i : bi) i = 15 - i;
    }
    uint64_t l = 1 << 6, h = uint64_t(bp[1]) | uint64_t(bi[0]) << 1;
    for (int k = 0, s = 7; k < 4; k++, s += 14) l |= uint64_t(bq[0][k]) << s | uint64_t(bq[1][k]) << (s + 7);
    l |= uint64_t(bp[0]) << 63;
    for (int i = 1; i < 16; i++) h |= uint64_t(bi[i]) << (4 * i);
    memcpy(out, &l, 8);
    memcpy(out + 8, &h, 8);
}

// Compresses 16 values into one BC4 block.
void encodeBc4(const uint8_t* v, uint8_t* out) {
    int hi = *std::max_element(v, v + 16), lo = *std::min_element(v, v + 16);
    uint64_t b = uint64_t(hi) | uint64_t(lo) << 8;
    if (hi > lo)
        for (int i = 0; i < 16; i++) {
            int t = ((hi - v[i]) * 14 + (hi - lo)) / (2 * (hi - lo)); // 0 is the highest value, 7 the lowest
            b |= uint64_t(t == 0 ? 0 : t == 7 ? 1 : t + 1) << (16 + 3 * i);
        }
    memcpy(out, &b, 8);
}

// Compresses a whole picture: BC7 for color, BC5 for two channels.
static void compress(const Picture& p, bool color, std::vector<uint8_t>& out) {
    size_t at = out.size(), bw = size_t(p.w + 3) / 4, bh = size_t(p.h + 3) / 4;
    out.resize(at + bw * bh * 16);
    for (size_t y = 0; y < bh; y++)
        for (size_t x = 0; x < bw; x++, at += 16) {
            uint8_t b[64], r[16], g[16];
            for (int i = 0; i < 16; i++) {
                const uint8_t* q = p.at(std::min(int(4 * x) + (i & 3), p.w - 1), std::min(int(4 * y) + (i >> 2), p.h - 1));
                memcpy(b + 4 * i, q, 4);
                r[i] = q[0];
                g[i] = q[1];
            }
            if (color)
                encodeBc7(b, &out[at]);
            else {
                encodeBc4(r, &out[at]);
                encodeBc4(g, &out[at + 8]);
            }
        }
}

// ----------------------------------------------------------------------------------------- jobs
static bool passThrough(const PictureSource& s, TextureJob& j, int limit) { // BC7 in a DDS file is ready to use
    std::vector<uint8_t> f;
    const uint8_t* d = s.data;
    size_t n = s.size;
    if (!d) {
        f = readFile(s.file);
        d = f.data();
        n = f.size();
    }
    if (n < 148) return false;
    Dds t = readDds(d, n);
    if (t.type != Dds::Bc7) return false;
    size_t at = t.start;
    uint32_t w = uint32_t(t.w), h = uint32_t(t.h);
    for (uint32_t m = 0; m < t.mips; m++) {
        size_t bytes = size_t((w + 3) / 4) * ((h + 3) / 4) * 16;
        if (at + bytes > n) break;
        if (int(std::max(w, h)) <= limit || (m + 1 == t.mips && !j.mips)) {
            if (!j.mips) j.width = w, j.height = h;
            j.bytes.insert(j.bytes.end(), d + at, d + at + bytes);
            j.mips++;
        }
        at += bytes;
        if (w == 1 && h == 1) break;
        w = std::max(1u, w / 2);
        h = std::max(1u, h / 2);
    }
    j.format = VK_FORMAT_BC7_SRGB_BLOCK;
    return j.ok = j.mips > 0;
}

// Processes one texture from its sources to the compressed mip levels.
static void run(const std::vector<PictureSource>& src, TextureJob& j, int limit) {
    Picture a, b;
    auto read = [&](int i, Picture& p) {
        if (i < 0 || !readPicture(src[size_t(i)], p)) return false;
        while (std::max(p.w, p.h) > limit) p = half(p, j.kind);
        return true;
    };
    bool ha = read(j.a, a), hb = j.b >= 0 && j.b == j.a ? ha : read(j.b, b);
    if (hb && j.b == j.a) b = a;
    if (!ha && j.kind == TextureJob::Color && j.a >= 0 && j.b < 0 && passThrough(src[size_t(j.a)], j, limit)) return;
    if (!ha && !hb) return;
    Picture p;
    if (j.kind == TextureJob::Color) {
        if (ha)
            p = std::move(a);
        else {
            p.w = b.w;
            p.h = b.h;
            p.rgba.assign(size_t(p.w) * p.h * 4, 255);
        }
        // An opacity map may keep its values in the alpha channel or in the color
        int channel = j.channelB;
        if (hb) {
            bool useful = false;
            for (size_t i = 3; i < b.rgba.size() && !useful; i += 4) useful = b.rgba[i] < 250;
            if (useful) channel = 3;
        }
        size_t clear = 0;
        for (int y = 0; y < p.h; y++)
            for (int x = 0; x < p.w; x++) {
                uint8_t* q = &p.rgba[4 * (size_t(y) * p.w + x)];
                if (hb)
                    q[3] = bilinear(b, (x + .5f) / p.w, (y + .5f) / p.h, channel);
                else if (!j.alpha)
                    q[3] = 255;
                clear += q[3] < 128;
            }
        j.transparent = clear * 200 > size_t(p.w) * p.h;
        if (j.preview) {
            j.small = p;
            while (std::max(j.small.w, j.small.h) > 256) j.small = half(j.small, j.kind);
        }
    } else if (j.kind == TextureJob::Normal) {
        if (isGray(a))
            p = bumpToNormal(a);
        else {
            p = std::move(a);
            if (j.flipGreen)
                for (size_t i = 1; i < p.rgba.size(); i += 4) p.rgba[i] = uint8_t(255 - p.rgba[i]);
        }
    } else {
        const Picture& ref = ha ? a : b;
        p.w = ref.w;
        p.h = ref.h;
        p.rgba.resize(size_t(p.w) * p.h * 4);
        for (int y = 0; y < p.h; y++)
            for (int x = 0; x < p.w; x++) {
                uint8_t* q = &p.rgba[4 * (size_t(y) * p.w + x)];
                q[0] = ha ? a.at(x, y)[j.channelA] : 255;
                q[1] = !hb                              ? 255
                       : b.w == p.w && b.h == p.h ? b.at(x, y)[j.channelB]
                                                  : bilinear(b, (x + .5f) / p.w, (y + .5f) / p.h, j.channelB);
                q[2] = 0;
                q[3] = 255;
            }
    }
    j.width = uint32_t(p.w);
    j.height = uint32_t(p.h);
    j.format = j.kind == TextureJob::Color ? VK_FORMAT_BC7_SRGB_BLOCK : VK_FORMAT_BC5_UNORM_BLOCK;
    for (;;) {
        compress(p, j.kind == TextureJob::Color, j.bytes);
        j.mips++;
        if (p.w == 1 && p.h == 1) break;
        p = half(p, j.kind);
    }
    j.ok = true;
}

// Runs all jobs. Textures are reduced until everything fits into the budget.
int runTextureJobs(const std::vector<PictureSource>& src, std::vector<TextureJob>& jobs, size_t budget, int maxSide,
                   const std::atomic<bool>* cancel) {
    tables();
    auto parallel = [&](size_t n, const std::function<void(size_t)>& f) {
        std::atomic<size_t> next{0};
        std::vector<std::thread> pool;
        size_t cores = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 8);
        for (size_t t = 0; t < std::min(cores, n); t++)
            pool.emplace_back([&] {
                for (size_t i; (i = next++) < n;)
                    if (!cancel || !*cancel) f(i);
            });
        for (auto& t : pool) t.join();
    };
    std::vector<std::pair<int, int>> size(jobs.size(), {0, 0});
    parallel(jobs.size(), [&](size_t i) {
        for (int s : {jobs[i].a, jobs[i].b})
            if (s >= 0 && !size[i].first) pictureSize(src[size_t(s)], size[i].first, size[i].second);
    });
    int limit = maxSide;
    for (; limit > 64; limit /= 2) {
        size_t total = 0;
        for (auto s : size) {
            while (std::max(s.first, s.second) > limit) s = {s.first / 2, s.second / 2};
            total += size_t(s.first) * s.second * 4 / 3;
        }
        if (total <= budget) break;
    }
    parallel(jobs.size(), [&](size_t i) {
        try {
            run(src, jobs[i], limit);
        } catch (const std::exception&) { // out of memory for a huge picture: treat it like an unreadable one
            jobs[i].ok = false;
            jobs[i].bytes.clear();
        }
    });
    return limit;
}

} // namespace rt
