// GPU-vs-CPU checks of the whole solver step (GpuClothSolver against nedo::ClothSolver): a
// two-layer sheet falls onto a sphere, so steps include collider contact, self-contact, DAT
// truncation and snapshot refreshes; a soft (tet) ball drops onto a floor plane, adding the tet
// gradient, the tet-graph network, surface-only contact queries and rest exclusions; a thin plate whose
// triangles take part in DAT rises into the sheet (collider triangles in DAT, its copy held back). Each compared step
// starts both solvers from the CPU's exact state ("teacher forcing", see docs/PLAN.md), because the dynamics amplify
// round-off over many steps. A free-running GPU simulation is also checked for self-intersections. Two
// variants run with the convergence gate (warmed up without it), at tolerances that end some steps early.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "gpu_device.h"
#include "kernel_checks.h"
#include "network.h"

namespace nedo::gpu {

// `vertex_count` is capped (the CPU reference step is slow); results use CheckResult's fields:
// max_error is the largest position difference after one step, max_reference the largest step
// displacement.
std::vector<CheckResult> run_step_checks(const std::shared_ptr<Device> &device, uint32_t vertex_count, uint32_t seed,
                                         const NetworkWeights &weights);

// The checks run_step_checks performs, one at a time (index < kStepCheckCount), so a caller can
// report progress between them.
constexpr uint32_t kStepCheckCount = 11;
CheckResult run_step_check(const std::shared_ptr<Device> &device, uint32_t index, uint32_t vertex_count, uint32_t seed,
                           const NetworkWeights &weights);

} // namespace nedo::gpu
