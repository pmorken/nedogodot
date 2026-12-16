#include "skinning.h"

#include <string>

namespace nedo {

Status SkinWeights::validate(size_t vertex_count, size_t bone_count) const {
  if (influences == 0) {
    return Status::error("skin weights: no influences per vertex");
  }
  if (bones.size() != vertex_count * influences || weights.size() != bones.size()) {
    return Status::error("skin weights: expected " + std::to_string(vertex_count * influences) +
                         " bone indices and weights");
  }
  for (size_t i = 0; i < bones.size(); ++i) {
    if (weights[i] != 0.0F && (bones[i] < 0 || static_cast<size_t>(bones[i]) >= bone_count)) {
      return Status::error("skin weights: bone index out of range");
    }
  }
  return {};
}

void skin_vertices(const std::vector<Vec3> &rest, const SkinWeights &weights, const std::vector<Affine> &bones,
                   std::vector<Vec3> &out, const Parallel &parallel) {
  out.resize(rest.size());
  const size_t k = weights.influences;
  parallel.for_range(rest.size(), [&](size_t begin, size_t end) {
    for (size_t v = begin; v < end; ++v) {
      Vec3 sum;
      float total = 0.0F;
      for (size_t i = v * k; i < (v + 1) * k; ++i) {
        const float w = weights.weights[i];
        if (w != 0.0F) {
          sum += bones[static_cast<size_t>(weights.bones[i])].apply(rest[v]) * w;
          total += w;
        }
      }
      out[v] = total > 0.0F ? sum / total : rest[v];
    }
  });
}

} // namespace nedo
