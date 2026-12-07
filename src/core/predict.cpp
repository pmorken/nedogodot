#include "predict.h"

#include <algorithm>

namespace nedo {

bool has_separate_target(const PredictParams &params) {
  return params.initialization != Initialization::Inertial && params.gravity_step != 0.0F;
}

void predict(const PredictParams &params, const std::vector<Vec3> &positions, const std::vector<Vec3> &velocity,
             const std::vector<Vec3> &previous_velocity, const std::vector<int32_t> &pin_indices,
             const std::vector<Vec3> *pin_targets, std::vector<Vec3> &inertial, std::vector<Vec3> &target) {
  const size_t n = positions.size();
  inertial.resize(n);
  for (size_t i = 0; i < n; ++i) {
    inertial[i] = positions[i] + params.velocity_scale * velocity[i];
  }
  const bool separate = has_separate_target(params);
  if (separate) {
    target.resize(n);
    for (size_t i = 0; i < n; ++i) {
      float dy = params.gravity_step;
      if (params.initialization == Initialization::Adaptive) {
        dy = std::clamp((previous_velocity[i].y - velocity[i].y) * params.dt, 0.0F, params.gravity_step);
      }
      target[i] = inertial[i];
      target[i].y = inertial[i].y - dy;
    }
  }
  if (pin_targets == nullptr) {
    return;
  }
  for (size_t p = 0; p < pin_indices.size(); ++p) {
    const auto v = static_cast<size_t>(pin_indices[p]);
    inertial[v] = (*pin_targets)[p];
    if (separate) {
      target[v] = (*pin_targets)[p];
    }
  }
}

} // namespace nedo
