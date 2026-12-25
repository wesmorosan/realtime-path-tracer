#pragma once
// A clear sky with a sun, for scenes that bring no light of their own.
#include <glm/glm.hpp>
#include <cstdint>
#include <vector>

namespace rt {

// Position of the sun.
struct Daylight {
    float height = 42; // of the sun above the horizon, degrees
    float turn = 35;   // around the vertical axis, degrees; 0 is +Z
    glm::vec3 toSun() const;
    static Daylight from(glm::vec3 towardsSun);
};

const uint32_t DAYLIGHT_WIDTH = 1024, DAYLIGHT_HEIGHT = 512;

// rgba16f, latitude-longitude, in kilonits. About a tenth of a real clear day, so that lamps stay visible.
std::vector<uint16_t> drawDaylight(const Daylight& d);

} // namespace rt
