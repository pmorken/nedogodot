// Volumetric (tetrahedral) bodies (upstream: nedo/model.py TetModelBuilder, config.py TetMaterial,
// energy/tet.py). A tet model is a ClothModel whose faces are the boundary triangles (outward
// winding) and whose elasticity is Stable Neo-Hookean per tet instead of cloth stretching and
// bending; the network graph uses the tet edges.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "cloth_model.h"
#include "status.h"
#include "vec3.h"

namespace nedo {

struct TetMaterial {
  float density = 1000.0F;      // kg / m^3
  float young_modulus = 1.0e5F; // Pa
  float poisson_ratio = 0.4F;   // in (-1, 0.5)
  float friction = 0.6F;        // against colliders
  float cloth_friction = -1.0F; // self-contact; negative means "same as friction"
  bool lame_shift = true;       // lambda -> lambda + mu (Stable Neo-Hookean's rest-stable form)
  // Damping ratio of the material (not upstream): each tet edge (a, b) gets a dashpot of
  // coefficient c = 2 zeta sqrt(k m), k = (lambda + 2 mu) L its axial stiffness (lambda after the
  // shift, L its rest length) and m = (m_a + m_b) / 2 (ClothModel::edge_damping). 0: none.
  // TetOverrides::stiffness_scale does not change it.
  float internal_damping = 0.0F;

  // Lame parameters in double, lambda including the shift (upstream TetMaterial.lame).
  void lame(double &mu, double &lambda) const;
};

// Optional per-tet data (empty vectors: uniform).
struct TetOverrides {
  std::vector<float> density;         // kg / m^3 per tet, replaces material.density
  std::vector<float> stiffness_scale; // multiplies the elastic energy per tet
};

// Builds a volumetric model. `pinned` may be empty or have one entry per vertex. Fails on
// out-of-range or repeated indices, non-positive rest volumes, vertices in no tet, or a material
// without a positive lambda.
Status build_tet_model(const std::vector<Vec3> &rest, const std::vector<std::array<int32_t, 4>> &tets,
                       const std::vector<uint8_t> &pinned, const TetMaterial &material, ClothModel &out,
                       const TetOverrides &overrides = {});

// Concatenates cloth and volumetric models into one (several bodies simulated together, colliding
// with each other): vertices, faces, edges, hinges and tets of part k follow those of part k - 1,
// and `component` records the part of each vertex. Parts may differ in density and bending
// stiffness (both per element already), in Young's modulus (tet weights scaled by mu relative to
// the first tet part's: Stable Neo-Hookean is linear in (mu, lambda) at a fixed ratio) and in
// cloth stiffness (face areas scaled by tri_ke relative to the first cloth part's: stretching is
// linear in (tri_ke, tri_ka) at a fixed ratio), but not in mu / lambda, tri_ka / tri_ke or
// friction. With any tets, the network graph is each part's own (tet edges, cloth mesh edges).
// Parts may differ in material damping (ClothModel::edge_damping: each edge keeps its own; with any
// part damped, the undamped parts' graph edges get 0) and in contact damping
// (ClothModel::contact_damping, likewise per vertex).
// `vertex_offsets` and `tet_offsets` (optional) receive the first vertex and tet of each part.
Status merge_models(const std::vector<const ClothModel *> &parts, ClothModel &out,
                    std::vector<size_t> *vertex_offsets = nullptr, std::vector<size_t> *tet_offsets = nullptr);

// Whether merge_models accepts `a` and `b` together.
[[nodiscard]] bool models_mergeable(const ClothModel &a, const ClothModel &b);

} // namespace nedo
