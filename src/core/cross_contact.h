// Contact between simulated primitives and the triangles of colliders in DAT (upstream:
// nedo/energy/contact.py cross_contact, used by JointBody with pair_contact_stiffness).
//
// A collider's contact planes act on the simulated *vertices* only. Where a collider's own vertex
// or edge meets the cloth between its vertices (a thin plate's edge against a sheet), no simulated
// vertex comes near the collider, DAT stops the crossing, and nothing pushes the cloth away: the
// two jam. These pairs (collider vertex / simulated face, simulated edge / collider edge) get the
// same barrier and friction as cloth self-contact, with the collider contact radius and stiffness;
// only the simulated corners take the force.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "contact_detection.h"
#include "vec3.h"

namespace nedo {

struct CrossContactPairs {
  ContactPairs pairs; // VT: collider vertex, simulated face; EE: simulated edge, collider edge
  size_t simulated_vertices = 0;

  // The cross pairs of a snapshot over a contact mesh (dat_bodies.h ContactMesh counts).
  static CrossContactPairs select(const ContactPairs &snapshot, size_t simulated_vertices, size_t simulated_faces,
                                  size_t simulated_edges);
  [[nodiscard]] bool empty() const { return pairs.vt_count() == 0 && pairs.ee_count() == 0; }
};

struct CrossContactParams {
  float radius = 0.002F;
  float stiffness = 1000.0F;
  float friction = 0.0F;
  float friction_epsilon = 0.0F; // friction_eps * dt
  float edge_epsilon = 1e-5F;
};

// Adds the cross-contact gradient to `gradient` (simulated vertices). `x` and `previous` are the
// contact mesh's positions (simulated vertices, then the colliders' copies) now and at the start
// of the step.
template <typename T>
void cross_contact_gradient(const CrossContactPairs &cross, const std::vector<std::array<int32_t, 3>> &faces,
                            const std::vector<std::array<int32_t, 2>> &edges, const std::vector<Vec3T<T>> &x,
                            const std::vector<Vec3T<T>> &previous, const CrossContactParams &params,
                            std::vector<Vec3T<T>> &gradient);

// The barrier energy plus friction work of the cross pairs.
template <typename T>
double cross_contact_energy(const CrossContactPairs &cross, const std::vector<std::array<int32_t, 3>> &faces,
                            const std::vector<std::array<int32_t, 2>> &edges, const std::vector<Vec3T<T>> &x,
                            const std::vector<Vec3T<T>> &previous, const CrossContactParams &params);

} // namespace nedo
