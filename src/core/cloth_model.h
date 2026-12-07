// Cloth rest-state precomputation (upstream: nedo/model.py ModelBuilder, collision/topology.py).
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "status.h"
#include "vec3.h"

namespace nedo {

struct ClothMaterial {
  float density = 0.2F;  // kg / m^2
  float tri_ke = 10.0F;  // shear-like modulus mu (N/m, includes thickness)
  float tri_ka = 20.0F;  // area modulus; bulk = tri_ka + tri_ke
  float edge_ke = 1e-3F; // bending: 0.5 * edge_ke * rest_length * angle^2
  float friction = 0.6F;
  float cloth_friction = -1.0F; // self-contact friction; negative means "same as friction"

  [[nodiscard]] float self_friction() const { return cloth_friction < 0.0F ? friction : cloth_friction; }
};

struct ClothModel {
  std::vector<Vec3> rest;
  std::vector<std::array<int32_t, 3>> faces;
  std::vector<std::array<int32_t, 2>> edges;    // unique, (a < b), lexicographically sorted
  std::vector<std::array<int32_t, 4>> hinges;   // (opposite0, opposite1, edge_a, edge_b)
  std::vector<std::array<float, 4>> dm_inverse; // row-major 2x2 inverse rest shape matrix
  std::vector<float> face_area;
  std::vector<float> vertex_mass;
  std::vector<float> bending_weight;
  std::vector<float> rest_edge_length;
  std::vector<uint8_t> pinned;
  ClothMaterial material;

  [[nodiscard]] size_t vertex_count() const { return rest.size(); }
};

// Builds a cloth model. `pinned` may be empty (no pins) or have one entry per vertex.
Status build_cloth_model(const std::vector<Vec3> &rest, const std::vector<std::array<int32_t, 3>> &faces,
                         const std::vector<uint8_t> &pinned, const ClothMaterial &material, ClothModel &out);

} // namespace nedo
