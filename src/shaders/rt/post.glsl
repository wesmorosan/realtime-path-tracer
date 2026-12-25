// Shared by the display passes: filtered access to every image plus the push constants.
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#include "shared.h"
layout(buffer_reference, scalar) readonly buffer Surfaces { Surface s[]; };
layout(buffer_reference, scalar) readonly buffer Floats { float f[]; };
layout(buffer_reference, scalar) readonly buffer Reservoirs { Reservoir r[]; };
layout(set = 0, binding = B_FRAME, scalar) uniform FrameBlock { Frame F; };
layout(set = 0, binding = B_OUTPUT, rgba16f) uniform image2D imgOutput;
layout(set = 0, binding = B_HIST, rgba16f) uniform image2D imgHist[HIST_COUNT];
layout(set = 0, binding = B_BLOOM, rgba16f) uniform image2D imgBloom[BLOOM_LEVELS];
layout(set = 0, binding = B_FINAL, rgba8) uniform image2D imgFinal;
layout(set = 0, binding = B_VIEWS) uniform sampler2D views[VIEW_COUNT];
layout(push_constant, scalar) uniform PushBlock { Push P; };
float lum(vec3 c) { return dot(c, vec3(.2126, .7152, .0722)); }
vec3 octDecode(uint e) {
    vec2 f = max(vec2(int(e << 16) >> 16, int(e) >> 16) / 32767.0, -1.0);
    vec3 n = vec3(f, 1.0 - abs(f.x) - abs(f.y));
    float t = max(-n.z, 0.0);
    n.x += n.x >= 0 ? -t : t;
    n.y += n.y >= 0 ? -t : t;
    return normalize(n);
}
