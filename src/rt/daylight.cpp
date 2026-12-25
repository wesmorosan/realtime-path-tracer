// The sky model behind scenes that bring no light of their own.

#include "daylight.h"
#include <glm/gtc/packing.hpp>
#include <algorithm>
#include <cmath>

namespace rt {

// Unit vector towards the sun.
glm::vec3 Daylight::toSun() const {
    float h = glm::radians(height), t = glm::radians(turn);
    return {std::cos(h) * std::sin(t), std::sin(h), std::cos(h) * std::cos(t)};
}

// The reverse of toSun(), with the sun kept at least three degrees above the horizon.
Daylight Daylight::from(glm::vec3 d) {
    d = glm::normalize(d);
    Daylight r;
    r.height = std::clamp(glm::degrees(std::asin(std::clamp(d.y, -1.f, 1.f))), 3.f, 90.f);
    r.turn = glm::degrees(std::atan2(d.x, d.z));
    return r;
}

// Sky after Preetham, Shirley and Smits, "A Practical Analytic Model for Daylight", 1999.
std::vector<uint16_t> drawDaylight(const Daylight& day) {
    const float T = 2.6f, PI = 3.14159265f, SCALE = .1f;
    const glm::vec3 sun = day.toSun();
    const float zenith = std::acos(std::clamp(sun.y, 0.f, 1.f)), s = zenith, s2 = s * s, s3 = s2 * s;
    struct Perez {
        float a, b, c, d, e;
        float at(float cosTheta, float gamma) const {
            float g = std::cos(gamma);
            return (1 + a * std::exp(b / std::max(cosTheta, .035f))) * (1 + c * std::exp(d * gamma) + e * g * g);
        }
    };
    const Perez Y{.1787f * T - 1.4630f, -.3554f * T + .4275f, -.0227f * T + 5.3251f, .1206f * T - 2.5771f,
                  -.0670f * T + .3703f},
        X{-.0193f * T - .2592f, -.0665f * T + .0008f, -.0004f * T + .2125f, -.0641f * T - .8989f,
          -.0033f * T + .0452f},
        Z{-.0167f * T - .2608f, -.0950f * T + .0092f, -.0079f * T + .2102f, -.0441f * T - 1.6537f,
          -.0109f * T + .0529f};
    const float chi = (4 / 9.f - T / 120) * (PI - 2 * s),
                Yz = std::max((4.0453f * T - 4.9710f) * std::tan(chi) - .2155f * T + 2.4192f, .05f),
                xz = T * T * (.00166f * s3 - .00375f * s2 + .00209f * s) +
                     T * (-.02903f * s3 + .06377f * s2 - .03202f * s + .00394f) +
                     (.11693f * s3 - .21196f * s2 + .06052f * s + .25886f),
                yz = T * T * (.00275f * s3 - .00610f * s2 + .00317f * s) +
                     T * (-.04214f * s3 + .08970f * s2 - .04153f * s + .00516f) +
                     (.15346f * s3 - .26756f * s2 + .06670f * s + .26688f);
    const float Y0 = Y.at(1, s), X0 = X.at(1, s), Z0 = Z.at(1, s);
    auto sky = [&](glm::vec3 d) {
        float c = std::max(d.y, .001f), g = std::acos(std::clamp(glm::dot(d, sun), -1.f, 1.f));
        float l = std::max(Yz * Y.at(c, g) / Y0, 0.f), x = xz * X.at(c, g) / X0, y = yz * Z.at(c, g) / Z0;
        glm::vec3 xyz(l * x / y, l, l * (1 - x - y) / y);
        glm::vec3 rgb(3.2406f * xyz.x - 1.5372f * xyz.y - .4986f * xyz.z,
                      -.9689f * xyz.x + 1.8758f * xyz.y + .0415f * xyz.z,
                      .0557f * xyz.x - .2040f * xyz.y + 1.0570f * xyz.z);
        return glm::max(rgb, glm::vec3(0)) * SCALE;
    };
    // Direct sun: thicker air near the horizon makes it weaker and redder. The disk is about three times as wide as
    // the real one, which keeps it a few texels large.
    const float air = 1 / (std::max(sun.y, 0.f) + .15f * std::pow(93.885f - glm::degrees(zenith), -1.253f));
    const glm::vec3 beam = 118.f * SCALE * glm::exp(-air * glm::vec3(.12f, .20f, .36f));
    const float disk = std::cos(glm::radians(.8f));
    const glm::vec3 sunRadiance = beam / (2 * PI * (1 - disk));

    const uint32_t W = DAYLIGHT_WIDTH, H = DAYLIGHT_HEIGHT;
    std::vector<glm::vec3> map(size_t(W) * H);
    auto direction = [&](float x, float y) {
        float p = (x / W - .5f) * 2 * PI, t = y / H * PI;
        return glm::vec3(std::sin(t) * std::cos(p), std::cos(t), std::sin(t) * std::sin(p));
    };
    glm::vec3 down(0);
    for (uint32_t y = 0; y < H / 2; y++)
        for (uint32_t x = 0; x < W; x++) {
            glm::vec3 d = direction(x + .5f, y + .5f), c = sky(d);
            map[size_t(y) * W + x] = c;
            down += c * d.y * std::sin((y + .5f) / H * PI) * (PI / H) * (2 * PI / W);
        }
    down += beam * std::max(sun.y, 0.f);
    const glm::vec3 ground = down / PI * glm::vec3(.22f, .20f, .18f); // sunlit earth below the horizon
    for (uint32_t y = H / 2; y < H; y++)
        for (uint32_t x = 0; x < W; x++) {
            float haze = std::exp(-(y - H / 2.f) * 180 / H / 1.5f);
            glm::vec3 d = direction(x + .5f, y + .5f);
            d.y = .01f;
            map[size_t(y) * W + x] = haze > .002f ? glm::mix(ground, sky(glm::normalize(d)), haze) : ground;
        }
    // the sun itself, with soft edges from 4 x 4 samples per texel
    glm::vec2 c(std::atan2(sun.z, sun.x) / (2 * PI) + .5f, std::acos(std::clamp(sun.y, -1.f, 1.f)) / PI);
    int cy = int(c.y * H), ry = 4;
    for (int y = std::max(0, cy - ry); y <= std::min(int(H) - 1, cy + ry); y++)
        for (uint32_t x = 0; x < W; x++) {
            if (glm::dot(direction(x + .5f, y + .5f), sun) < std::cos(glm::radians(1.6f))) continue;
            int in = 0;
            for (int k = 0; k < 16; k++)
                in += glm::dot(direction(x + (k % 4 + .5f) / 4, y + (k / 4 + .5f) / 4), sun) >= disk;
            map[size_t(y) * W + x] += sunRadiance * (in / 16.f);
        }
    std::vector<uint16_t> out(map.size() * 4);
    for (size_t i = 0; i < map.size(); i++) {
        for (int k = 0; k < 3; k++) out[4 * i + k] = glm::packHalf1x16(std::min(map[i][k], 6e4f));
        out[4 * i + 3] = glm::packHalf1x16(1);
    }
    return out;
}

} // namespace rt
