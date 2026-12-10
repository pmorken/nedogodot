// Cloth rest-state precomputation (upstream: nedo/model.py ModelBuilder, collision/topology.py).
// The same model also carries volumetric bodies (tet_model.h): their faces are the boundary
// triangles, with no cloth stretching or bending.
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

  // Volumetric models only (empty for cloth; upstream TetModelBuilder).
  std::vector<std::array<int32_t, 4>> tets;
  std::vector<std::array<float, 9>> tet_dm_inverse; // row-major 3x3 inverse rest edge matrix
  std::vector<float> tet_volume;                    // rest volume
  std::vector<float> tet_weight;                    // volume * stiffness scale (scales the energy)
  std::vector<int32_t> face_tet;                    // tet owning each boundary face
  std::vector<std::array<int32_t, 2>> graph_edges;  // network graph (tet edges); empty: `edges`
  float tet_mu = 0.0F;                              // Lame parameters (lambda after the optional shift)
  float tet_lambda = 0.0F;
  // Several bodies in one model (merge_tet_models): the body of each vertex. Empty: one body. Rest
  // exclusions (SolverConfig::rest_exclusion_radius) apply only within a body.
  std::vector<int32_t> component;

  [[nodiscard]] size_t vertex_count() const { return rest.size(); }
  [[nodiscard]] bool is_volumetric() const { return !tets.empty(); }
  // Edges of the network's mesh graph.
  [[nodiscard]] const std::vector<std::array<int32_t, 2>> &network_edges() const {
    return graph_edges.empty() ? edges : graph_edges;
  }
};

// Builds a cloth model. `pinned` may be empty (no pins) or have one entry per vertex.
Status build_cloth_model(const std::vector<Vec3> &rest, const std::vector<std::array<int32_t, 3>> &faces,
                         const std::vector<uint8_t> &pinned, const ClothMaterial &material, ClothModel &out);

} // namespace nedo
