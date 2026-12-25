#pragma once
// Finds sensible viewpoints for a scene that has no cameras, and tells rooms from objects.
#include "scene.h"

namespace rt {

// What was found out about the shape of a scene.
struct Framing {
    std::vector<CameraPreset> cameras; // best first
    bool inside = false;               // a room or a hall that is meant to be seen from within
    float open = 1;                    // share of directions in which one can look out of it
    float airy = 1;                    // the same from all over the scene: about .5 for things on a floor, .2 in a box
    glm::vec3 low{0}, high{0};         // bounds of everything
    glm::vec3 focusLow{0}, focusHigh{0}; // where the detail is, without far-off ground and backdrops
    glm::vec3 middle{0};               // a free spot near the middle of the room
    float ceiling = 0;                 // height above that spot
    enum View { Useful, Inside, Far };
    std::vector<View> own; // for each camera the scene came with: is it stuck in an object, or is the scene a speck?
};
Framing frameScene(const SceneData& d);

} // namespace rt
