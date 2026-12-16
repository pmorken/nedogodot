// Linear blend skinning, for colliders that follow a skinned mesh (Phase 5): each vertex is the
// weighted sum of its rest position moved by each of its bones,
//   x = sum_i w_i * (M_i x_rest),   M_i = bone pose x inverse bind pose (Godot: skeleton global
// pose of the bone times the Skin's bind pose).
// Godot skins in its renderer and that result cannot be read back, so colliders skin their own copy.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "parallel.h"
#include "status.h"
#include "vec3.h"

namespace nedo {

// A general affine map (columns of a 3x3 matrix plus a translation); bones may scale non-uniformly.
struct Affine {
  std::array<Vec3, 3> basis = {Vec3{1, 0, 0}, Vec3{0, 1, 0}, Vec3{0, 0, 1}}; // columns
  Vec3 origin;

  [[nodiscard]] Vec3 apply(const Vec3 &p) const { return basis[0] * p.x + basis[1] * p.y + basis[2] * p.z + origin; }
};

// Each vertex's bone influences: `influences` (bone, weight) entries per vertex, as Godot stores
// them (4 or 8 per vertex; unused entries have weight 0).
struct SkinWeights {
  size_t influences = 4;
  std::vector<int32_t> bones; // vertex * influences + i
  std::vector<float> weights; // same layout

  // Fails when the arrays do not match `vertex_count` vertices, or a weighted bone is out of
  // [0, bone_count).
  [[nodiscard]] Status validate(size_t vertex_count, size_t bone_count) const;
};

// Skins `rest` into `out` (resized). Weights are normalised per vertex (Godot's importer does so
// too); a vertex with no weight keeps its rest position. Inputs must pass SkinWeights::validate.
void skin_vertices(const std::vector<Vec3> &rest, const SkinWeights &weights, const std::vector<Affine> &bones,
                   std::vector<Vec3> &out, const Parallel &parallel = Parallel());

} // namespace nedo
