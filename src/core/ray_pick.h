// Ray picking on a simulated surface, for grabbing: the nearest face a ray hits (both sides), and
// the vertices to hold there: those within `radius` of the hit point plus the hit face's corners.
// The GPU version (src/gpu/shaders/ray_pick.glsl) mirrors this.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "vec3.h"

namespace nedo {

struct PickResult {
  bool hit = false;
  float distance = 0.0F; // along the ray (in units of the direction's length)
  int32_t face = -1;
  Vec3 point;
  std::vector<int32_t> vertices; // indices into the picked positions
  std::vector<Vec3> positions;   // their positions at the pick
};

// Distance along the ray to the triangle (a, b, c), either side; negative if it misses or the hit
// is behind the origin (Moller-Trumbore).
[[nodiscard]] float ray_triangle(const Vec3 &origin, const Vec3 &direction, const Vec3 &a, const Vec3 &b,
                                 const Vec3 &c);

// The nearest face hit (ties: the lowest face index), then every vertex within `radius` of the hit
// point and the face's corners, sorted by index; at most `max_vertices` (the nearest ones).
[[nodiscard]] PickResult ray_pick(const std::vector<Vec3> &positions, const std::vector<std::array<int32_t, 3>> &faces,
                                  const Vec3 &origin, const Vec3 &direction, float radius, size_t max_vertices);

} // namespace nedo
