#include "mesh_builders.h"

#include <array>
#include <cstdint>
#include <random>
#include <vector>

namespace nedo {

Status make_grid_cloth(int n, float size, const ClothMaterial &material, ClothModel &out) {
  if (n < 2) {
    return Status::error("grid needs at least 2 x 2 vertices");
  }
  std::vector<Vec3> rest;
  std::vector<std::array<int32_t, 3>> faces;
  const float step = size / static_cast<float>(n - 1);
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      rest.emplace_back(static_cast<float>(i) * step, 0.0F, static_cast<float>(j) * step);
    }
  }
  for (int j = 0; j + 1 < n; ++j) {
    for (int i = 0; i + 1 < n; ++i) {
      const int32_t a = j * n + i;
      const int32_t b = a + 1;
      const int32_t c = a + n;
      const int32_t d = c + 1;
      faces.push_back({a, c, b});
      faces.push_back({b, c, d});
    }
  }
  return build_cloth_model(rest, faces, {}, material, out);
}

Status make_layered_cloth(int n, float size, int layers, float spacing, float jitter, unsigned seed,
                          const ClothMaterial &material, ClothModel &out) {
  if (n < 2 || layers < 1) {
    return Status::error("layered cloth needs n >= 2 and at least one layer");
  }
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> offset(-jitter, jitter);
  std::vector<Vec3> rest;
  std::vector<std::array<int32_t, 3>> faces;
  const float step = size / static_cast<float>(n - 1);
  for (int layer = 0; layer < layers; ++layer) {
    const auto base = static_cast<int32_t>(rest.size());
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        rest.emplace_back(static_cast<float>(i) * step, static_cast<float>(layer) * spacing + offset(rng),
                          static_cast<float>(j) * step);
      }
    }
    for (int j = 0; j + 1 < n; ++j) {
      for (int i = 0; i + 1 < n; ++i) {
        const int32_t a = base + j * n + i;
        const int32_t b = a + 1;
        const int32_t c = a + n;
        const int32_t d = c + 1;
        faces.push_back({a, c, b});
        faces.push_back({b, c, d});
      }
    }
  }
  return build_cloth_model(rest, faces, {}, material, out);
}

} // namespace nedo
