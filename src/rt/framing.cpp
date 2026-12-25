// Chooses viewpoints for scenes without cameras, inside a room or around an object.

#include "framing.h"
#include <algorithm>
#include <cmath>

namespace rt {
namespace {

const float PI = 3.14159265f, TAN = .42f, ASPECT = 16 / 9.f; // field of view of the automatic cameras

// The scene as a coarse block model. Rays through it cost next to nothing.
struct Grid {
    glm::vec3 low{0};
    float cell = 1;
    glm::ivec3 n{1};
    std::vector<uint8_t> full;
    glm::ivec3 at(glm::vec3 p) const { return glm::ivec3(glm::floor((p - low) / cell)); }
    bool inside(glm::ivec3 c) const {
        return c.x >= 0 && c.y >= 0 && c.z >= 0 && c.x < n.x && c.y < n.y && c.z < n.z;
    }
    size_t index(glm::ivec3 c) const { return (size_t(c.z) * n.y + c.y) * n.x + c.x; }
    bool solid(glm::vec3 p) const {
        glm::ivec3 c = at(p);
        return inside(c) && full[index(c)];
    }
    // Distance to the first full cell, or -1 when the ray leaves the scene. "skip": length of the free start.
    float march(glm::vec3 o, glm::vec3 d, float skip = 0) const {
        float step = cell * .5f, far = cell * (n.x + n.y + n.z);
        for (float t = std::max(skip, step); t < far; t += step) {
            glm::ivec3 c = at(o + d * t);
            if (!inside(c)) {
                // still outside and heading in, or gone for good
                glm::vec3 p = o + d * t, e = low + glm::vec3(n) * cell;
                for (int k = 0; k < 3; k++)
                    if ((p[k] < low[k] && d[k] <= 0) || (p[k] >= e[k] && d[k] >= 0)) return -1;
                continue;
            }
            if (full[index(c)]) return t;
        }
        return -1;
    }
};

// Applies a 3 x 4 instance matrix.
glm::vec3 transform(const float* m, glm::vec3 p) {
    return {m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3], m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7],
            m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11]};
}
glm::vec3 sphere(int i, int n) { // evenly spread directions
    float y = 1 - (2 * i + 1.f) / n, r = std::sqrt(std::max(0.f, 1 - y * y)), a = 2.39996323f * i;
    return {r * std::cos(a), y, r * std::sin(a)};
}
CameraPreset look(const char* name, glm::vec3 eye, glm::vec3 to) {
    glm::vec3 d = to - eye;
    return {name, eye, glm::length(d) > 0 ? glm::normalize(d) : glm::vec3(0, 0, -1), TAN};
}

} // namespace

// Measures the scene, then collects and ranks the viewpoints.
Framing frameScene(const SceneData& s) {
    Framing f;
    // ---- triangles in the world, thinned out when there are very many
    size_t total = 0;
    for (const auto& i : s.instances)
        for (uint32_t k = 0; k < s.meshes[i.mesh].count; k++) total += s.geoms[s.meshes[i.mesh].first + k].triCount;
    const size_t stride = total / 6000000 + 1;
    uint32_t normal = 0; // of the first corner, and the placement it needs
    const float* place = nullptr;
    auto each = [&](size_t skip, auto&& use) {
        size_t next = 0, at = 0;
        for (const auto& i : s.instances) {
            place = i.m;
            for (uint32_t k = 0; k < s.meshes[i.mesh].count; k++) {
                const auto& g = s.geoms[s.meshes[i.mesh].first + k];
                for (; next < at + g.triCount; next += skip) {
                    const uint32_t* q = s.indices + 3 * (size_t(g.tri) + (next - at));
                    normal = s.verts[g.vert + q[0]].nrm;
                    use(transform(i.m, s.verts[g.vert + q[0]].pos), transform(i.m, s.verts[g.vert + q[1]].pos),
                        transform(i.m, s.verts[g.vert + q[2]].pos));
                }
                at += g.triCount;
            }
        }
    };
    f.low = glm::vec3(1e30f);
    f.high = glm::vec3(-1e30f);
    std::vector<glm::vec3> points; // a sample of the detail
    const size_t pick = std::max<size_t>(1, total / stride / 60000);
    size_t seen = 0;
    each(stride, [&](glm::vec3 a, glm::vec3 b, glm::vec3 c) {
        f.low = glm::min(f.low, glm::min(a, glm::min(b, c)));
        f.high = glm::max(f.high, glm::max(a, glm::max(b, c)));
        if (seen++ % pick == 0) points.push_back((a + b + c) / 3.f);
    });
    if (points.empty()) {
        f.low = glm::vec3(-1);
        f.high = glm::vec3(1);
        points.push_back(glm::vec3(0));
    }
    f.focusLow = f.low;
    f.focusHigh = f.high;
    if (points.size() > 200)
        for (int k = 0; k < 3; k++) {
            std::vector<float> v;
            for (auto& p : points) v.push_back(p[k]);
            size_t cut = v.size() / 100;
            std::nth_element(v.begin(), v.begin() + cut, v.end());
            float lo = v[cut];
            std::nth_element(v.begin(), v.end() - 1 - cut, v.end());
            float hi = v[v.size() - 1 - cut], room = (hi - lo) * .05f;
            f.focusLow[k] = std::max(f.low[k], lo - room);
            f.focusHigh[k] = std::min(f.high[k], hi + room);
        }

    // ---- block model of the part that matters
    Grid g;
    glm::vec3 fsize = f.focusHigh - f.focusLow;
    float longest = std::max({fsize.x, fsize.y, fsize.z, 1e-4f});
    glm::vec3 lo = glm::max(f.low, f.focusLow - longest * .25f), hi = glm::min(f.high, f.focusHigh + longest * .25f);
    glm::vec3 size = hi - lo;
    g.cell = std::max({size.x, size.y, size.z, 1e-4f}) / 110;
    g.low = lo - g.cell * 1.5f;
    g.n = glm::ivec3(glm::ceil(size / g.cell)) + 3;
    g.full.assign(size_t(g.n.x) * g.n.y * g.n.z, 0);
    each(stride, [&](glm::vec3 a, glm::vec3 b, glm::vec3 c) {
        glm::vec3 e1 = b - a, e2 = c - a, mn = glm::min(a, glm::min(b, c)), mx = glm::max(a, glm::max(b, c));
        if (glm::any(glm::lessThan(mx, lo)) || glm::any(glm::greaterThan(mn, hi))) return;
        float l1 = glm::length(e1), l2 = glm::length(e2), l3 = glm::length(c - b);
        int n = int(std::min(std::max({l1, l2, l3}) / (g.cell * .7f), 900.f)) + 1;
        for (int i = 0; i <= n; i++)
            for (int j = 0; i + j <= n; j++) {
                glm::ivec3 q = g.at(a + e1 * (float(i) / n) + e2 * (float(j) / n));
                if (g.inside(q)) g.full[g.index(q)] = 1;
            }
    });

    // ---- how much of the light of a lamp would get away?
    {
        const int N = 6, D = 60;
        int free = 0, out = 0;
        for (int i = 0; i < N * N * N; i++) {
            glm::vec3 p = f.focusLow + fsize * (glm::vec3(i % N, i / N % N, i / N / N) + .5f) / float(N);
            if (g.solid(p)) continue;
            for (int k = 0; k < D; k++) out += g.march(p, sphere(k, D)) < 0;
            free += D;
        }
        if (free) f.airy = float(out) / free;
    }

    // ---- can the detail be seen from outside?
    const size_t probes = std::min<size_t>(points.size(), 1500);
    size_t visible = 0;
    for (size_t i = 0; i < probes; i++) {
        glm::vec3 p = points[i * points.size() / probes];
        for (int k = 0; k < 40; k++)
            if (g.march(p, sphere(k, 40), g.cell * 2.5f) < 0) {
                visible++;
                break;
            }
    }
    const float shown = float(visible) / probes;

    // ---- viewpoints within
    struct Spot {
        float score;
        glm::vec3 eye, dir;
        float walls;
    };
    std::vector<Spot> spots;
    const bool roomy = fsize.y > 1.9f && std::min(fsize.x, fsize.z) > 1.9f;
    if (roomy) {
        const int N = 14;
        for (int iz = 1; iz < N; iz++)
            for (int ix = 1; ix < N; ix++) {
                glm::vec3 p = f.focusLow + fsize * glm::vec3(float(ix) / N, 0, float(iz) / N);
                // the lowest floor with room to stand on
                float top = -1, ground = 0;
                for (float y = f.focusLow.y - g.cell; y < f.focusHigh.y; y += g.cell * .5f) {
                    if (!g.solid({p.x, y, p.z})) continue;
                    float up = g.march({p.x, y + g.cell, p.z}, {0, 1, 0}, g.cell);
                    float clear = up < 0 ? 1e9f : up + g.cell;
                    if (clear > 1.7f) {
                        ground = y + g.cell * .5f;
                        top = std::min(clear, 1e6f);
                        break;
                    }
                }
                if (top < 0) continue;
                glm::vec3 eye(p.x, ground + std::min(1.6f, top * .6f), p.z);
                float near = 1e9f, walls = 0;
                for (int k = 0; k < 16; k++) {
                    float a = 2 * PI * k / 16, t = g.march(eye, {std::cos(a), 0, std::sin(a)});
                    if (t >= 0) {
                        walls += 1 / 16.f;
                        near = std::min(near, t);
                    }
                }
                if (near < std::max(.35f, 1.5f * g.cell) || walls < .7f) continue;
                for (int yaw = 0; yaw < 16; yaw++) {
                    float a = 2 * PI * yaw / 16;
                    glm::vec3 d = glm::normalize(glm::vec3(std::cos(a), -.08f, std::sin(a))),
                              r = glm::normalize(glm::cross(d, glm::vec3(0, 1, 0))), u = glm::cross(r, d);
                    float sum = 0, closest = 1e9f;
                    for (int y = -2; y <= 2; y++)
                        for (int x = -4; x <= 4; x++) {
                            glm::vec3 q = glm::normalize(d + r * (x / 4.f * TAN * ASPECT) + u * (y / 2.f * TAN));
                            float t = g.march(eye, q);
                            if (t < 0) continue; // looking out of the room shows nothing
                            sum += std::log2(1 + t);
                            closest = std::min(closest, t);
                        }
                    float score = sum / 45 * std::min(1.f, .4f + closest * .5f);
                    spots.push_back({score, eye, d, walls});
                }
            }
        std::sort(spots.begin(), spots.end(), [](const Spot& a, const Spot& b) { return a.score > b.score; });
    }
    float walls = 0;
    if (!spots.empty()) {
        std::vector<float> w;
        for (auto& x : spots) w.push_back(x.walls);
        std::nth_element(w.begin(), w.begin() + w.size() / 2, w.end());
        walls = w[w.size() / 2];
    }
    // A room has a floor to walk on; the hollows of an engine do not
    const float free = spots.size() / 16.f / (13 * 13);
    f.inside = free > .12f && (shown < .35f || (shown < .68f && walls > (free > .4f ? .75f : .85f) &&
                                                std::min(fsize.x, fsize.z) > 3.5f && fsize.y > 2.2f));

    std::vector<CameraPreset> within, around;
    std::vector<Spot> chosen;
    for (const Spot& x : spots) {
        bool fresh = true;
        for (const Spot& c : chosen)
            if (glm::distance(x.eye, c.eye) < .22f * longest && glm::dot(x.dir, c.dir) > .4f) fresh = false;
        if (!fresh) continue;
        chosen.push_back(x);
        std::string name = chosen.size() == 1 ? "Inside" : "Inside " + std::to_string(chosen.size());
        within.push_back({name, x.eye, x.dir, TAN});
        if (chosen.size() == 3) break;
    }
    if (!chosen.empty()) { // how open is the room, and where is its ceiling?
        glm::vec3 center = (f.focusLow + f.focusHigh) * .5f;
        const Spot* best = &spots[0];
        for (const Spot& x : spots)
            if (glm::distance(glm::vec2(x.eye.x, x.eye.z), glm::vec2(center.x, center.z)) <
                glm::distance(glm::vec2(best->eye.x, best->eye.z), glm::vec2(center.x, center.z)))
                best = &x;
        f.middle = best->eye;
        int out = 0;
        for (const Spot& c : chosen)
            for (int k = 0; k < 400; k++) out += g.march(c.eye, sphere(k, 400)) < 0;
        f.open = float(out) / (400 * chosen.size());
        f.ceiling = g.march(f.middle, {0, 1, 0});
    }

    // ---- viewpoints around it: from the front right, unless another side shows more
    const glm::vec3 center = (f.focusLow + f.focusHigh) * .5f;
    const float radius = std::max(glm::length(fsize) * .5f, 1e-4f);
    auto fit = [&](glm::vec3 d) { // closest distance at which the box fills the picture
        glm::vec3 back = -d, r = glm::normalize(glm::cross(d, std::abs(d.y) > .99f ? glm::vec3(0, 0, -1) : glm::vec3(0, 1, 0))),
                  u = glm::cross(r, d);
        float dist = 0;
        for (int i = 0; i < 8; i++) {
            glm::vec3 c = (glm::vec3(i & 1, i >> 1 & 1, i >> 2 & 1) - .5f) * fsize;
            dist = std::max(dist, glm::dot(c, back) + std::max(std::abs(glm::dot(c, u)) / TAN,
                                                               std::abs(glm::dot(c, r)) / (TAN * ASPECT)));
        }
        return std::max(dist * 1.12f, radius * .5f);
    };
    glm::vec3 bestDir(0);
    float bestScore = -1;
    for (int e = 0; e < 3; e++)
        for (int a = 0; a < 12; a++) {
            float el = glm::radians(18.f + 17 * e), az = glm::radians(35.f + 30 * a);
            glm::vec3 d = -glm::vec3(std::cos(el) * std::sin(az), std::sin(el), std::cos(el) * std::cos(az));
            glm::vec3 eye = center - d * fit(d), r = glm::normalize(glm::cross(d, glm::vec3(0, 1, 0))),
                      u = glm::cross(r, d);
            float sum = 0;
            for (int y = -4; y <= 4; y++)
                for (int x = -6; x <= 6; x++) {
                    float t = g.march(eye, glm::normalize(d + r * (x / 6.f * TAN * ASPECT * .8f) + u * (y / 4.f * TAN * .8f)));
                    // what lies deep in the box counts more than an outer wall right in front
                    if (t >= 0) sum += .6f + std::clamp((t - (glm::distance(eye, center) - radius)) / (2 * radius), 0.f, 1.f);
                }
            float score = sum / 117 * (a == 0 ? 1.12f : a == 11 || a == 1 ? 1.05f : 1.f) * (e == 0 ? 1.03f : e == 1 ? 1.f : .95f);
            if (score > bestScore) bestScore = score, bestDir = d;
        }
    around.push_back(look("Overview", center - bestDir * fit(bestDir), center));
    const std::pair<const char*, glm::vec3> sides[] = {
        {"Front", {0, -.12f, -1}}, {"Right side", {-1, -.12f, 0}}, {"Back", {0, -.12f, 1}}, {"Above", {0, -1, -.05f}}};
    for (auto& x : sides) {
        glm::vec3 d = glm::normalize(x.second);
        around.push_back(look(x.first, center - d * fit(d), center));
    }
    // ---- the file's own cameras. Files often carry the default one of the program that wrote them
    for (const CameraPreset& c : s.cameras) {
        Framing::View view = Framing::Useful;
        const float away = glm::distance(c.eye, center) - radius;
        if (away > 0 && radius / (away * c.tanHalfHeight) < .06f)
            view = Framing::Far;
        else if (away < 0) {
            const int W = 11, H = 5, N = W * H;
            glm::vec3 r = glm::normalize(glm::cross(c.dir, std::abs(c.dir.y) > .99f ? glm::vec3(0, 0, -1) : glm::vec3(0, 1, 0))),
                      u = glm::cross(r, c.dir), ray[N];
            float nearest[N];
            bool back[N] = {};
            for (int i = 0; i < N; i++) {
                ray[i] = c.dir + r * ((i % W - 5) / 5.5f * c.tanHalfHeight * ASPECT) + u * ((i / W - 2) / 2.5f * c.tanHalfHeight);
                nearest[i] = 1e30f;
            }
            each(stride, [&](glm::vec3 p, glm::vec3 q, glm::vec3 t) {
                const glm::vec3 e1 = q - p, e2 = t - p, o = c.eye - p, n = glm::cross(e1, e2);
                for (int i = 0; i < N; i++) {
                    const float det = -glm::dot(ray[i], n);
                    if (det == 0) continue;
                    const float d = glm::dot(o, n) / det;
                    if (!(d > 0) || d >= nearest[i]) continue;
                    const glm::vec3 w = glm::cross(o, ray[i]);
                    const float a = glm::dot(e2, w) / det, b = -glm::dot(e1, w) / det;
                    if (a < 0 || b < 0 || a + b > 1) continue;
                    // Which side is the outside? The normals tell it more reliably than the order of the corners
                    const glm::mat3 m = glm::transpose(glm::mat3(place[0], place[1], place[2], place[4], place[5],
                                                                 place[6], place[8], place[9], place[10]));
                    nearest[i] = d;
                    back[i] = (det < 0) == (glm::dot(n, glm::transpose(glm::inverse(m)) * unpackNormal(normal)) > 0);
                }
            });
            int close = 0; // a cube around the whole scene is a room, whichever way its walls face
            for (int i = 0; i < N; i++) close += back[i] && nearest[i] < radius * .35f;
            if (close * 5 >= N * 2) view = Framing::Inside;
        }
        f.own.push_back(view);
    }
    f.cameras = f.inside ? within : around;
    const auto& rest = f.inside ? around : within;
    f.cameras.insert(f.cameras.end(), rest.begin(), rest.end());
    return f;
}

} // namespace rt
