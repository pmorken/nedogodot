#include "ray_pick.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace nedo {

float ray_triangle(const Vec3 &origin, const Vec3 &direction, const Vec3 &a, const Vec3 &b, const Vec3 &c) {
  const Vec3 e1 = b - a;
  const Vec3 e2 = c - a;
  const Vec3 p = cross(direction, e2);
  const float det = dot(e1, p);
  if (std::fabs(det) < 1e-12F) {
    return -1.0F;
  }
  const float inv = 1.0F / det;
  const Vec3 s = origin - a;
  const float u = dot(s, p) * inv;
  if (u < 0.0F || u > 1.0F) {
    return -1.0F;
  }
  const Vec3 q = cross(s, e1);
  const float v = dot(direction, q) * inv;
  if (v < 0.0F || u + v > 1.0F) {
    return -1.0F;
  }
  const float t = dot(e2, q) * inv;
  return t > 0.0F ? t : -1.0F;
}

PickResult ray_pick(const std::vector<Vec3> &positions, const std::vector<std::array<int32_t, 3>> &faces,
                    const Vec3 &origin, const Vec3 &direction, float radius, size_t max_vertices) {
  PickResult out;
  for (size_t f = 0; f < faces.size(); ++f) {
    const auto &face = faces[f];
    const float t = ray_triangle(origin, direction, positions[static_cast<size_t>(face[0])],
                                 positions[static_cast<size_t>(face[1])], positions[static_cast<size_t>(face[2])]);
    if (t > 0.0F && (!out.hit || t < out.distance)) {
      out.hit = true;
      out.distance = t;
      out.face = static_cast<int32_t>(f);
    }
  }
  if (!out.hit) {
    return out;
  }
  out.point = origin + out.distance * direction;
  const auto &face = faces[static_cast<size_t>(out.face)];
  std::vector<std::pair<float, int32_t>> near;
  for (size_t v = 0; v < positions.size(); ++v) {
    const float d = length(positions[v] - out.point);
    const auto index = static_cast<int32_t>(v);
    if (d < radius || index == face[0] || index == face[1] || index == face[2]) {
      near.emplace_back(d, index);
    }
  }
  if (near.size() > max_vertices) {
    std::nth_element(near.begin(), near.begin() + static_cast<std::ptrdiff_t>(max_vertices), near.end());
    near.resize(max_vertices);
  }
  std::sort(near.begin(), near.end(), [](const auto &a, const auto &b) { return a.second < b.second; });
  for (const auto &[d, v] : near) {
    out.vertices.push_back(v);
    out.positions.push_back(positions[static_cast<size_t>(v)]);
  }
  return out;
}

} // namespace nedo
