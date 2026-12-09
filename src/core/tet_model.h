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

} // namespace nedo
