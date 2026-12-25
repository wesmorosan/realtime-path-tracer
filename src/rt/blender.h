#pragma once
// Files that only Blender reads properly (.blend, USD, Alembic) are converted to GLB by an installed Blender.
#include "scene.h"

namespace rt {

std::string findBlender(const std::string& wanted = ""); // empty when there is none
// Returns the GLB. A finished conversion is kept in the temp folder until the file changes. A file "<glb>.sky" next
// to it holds the surroundings, if the scene has any.
std::string convertWithBlender(const std::string& path, const ImportOptions& options);
std::string findFile(const std::string& name); // relative to the working folder or to the program, else empty

} // namespace rt
