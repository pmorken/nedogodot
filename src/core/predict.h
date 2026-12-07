// Start-of-step prediction (upstream: nedo/solver/solver.py, `_predict` / initialisation).
//
//   inertial = x + dt * damping * v                       (implicit Euler inertial target)
//   target   = inertial, y lowered by the initialisation:
//                Inertial - no separate target (target == inertial)
//                Gravity  - by g * dt^2
//                Adaptive - by clamp((v_prev.y - v.y) * dt, 0, g * dt^2)
// Pinned vertices are placed at their targets in both outputs. This is the CPU reference for the
// `predict` compute kernel.
#pragma once

#include <cstdint>
#include <vector>

#include "vec3.h"

namespace nedo {

enum class Initialization : int { Inertial = 0, Adaptive = 1, Gravity = 2 };

struct PredictParams {
  float dt = 1.0F / 300.0F;
  float velocity_scale = 1.0F / 300.0F; // dt * damping factor
  float gravity_step = 0.0F;            // gravity magnitude (pulls towards -y) * dt^2
  Initialization initialization = Initialization::Adaptive;
};

// True when `target` differs from `inertial` (a separate, gravity-lowered starting guess).
bool has_separate_target(const PredictParams &params);

// Writes `inertial` and (when has_separate_target) `target`; both are resized to positions.size().
// pin_indices[p] is placed at pin_targets[p] (pin_targets may be null when there are no pins).
void predict(const PredictParams &params, const std::vector<Vec3> &positions, const std::vector<Vec3> &velocity,
             const std::vector<Vec3> &previous_velocity, const std::vector<int32_t> &pin_indices,
             const std::vector<Vec3> *pin_targets, std::vector<Vec3> &inertial, std::vector<Vec3> &target);

} // namespace nedo
