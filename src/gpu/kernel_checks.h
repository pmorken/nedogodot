// GPU-vs-CPU kernel checks: each runs a compute kernel and its src/core reference on the same
// random inputs and reports the largest difference. Used by the windowed GPU tests and the GPU
// diagnostics rig.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "gpu_device.h"
#include "network.h"

namespace nedo::gpu {

struct CheckResult {
  std::string kernel;
  std::string variant;        // e.g. the initialisation mode
  double max_error = 0.0;     // max |gpu - cpu| over all outputs
  double max_reference = 0.0; // max |cpu| (scale of the outputs)
  double tolerance = 0.0;     // pass when max_error <= tolerance
  double gpu_ms = 0.0;        // wall time of submit + wait for the kernel (local device)
  bool passed = false;
  std::string error; // set when the kernel could not run
};

// Network checks run only when `weights` is given.
std::vector<CheckResult> run_kernel_checks(Device &device, uint32_t vertex_count, uint32_t seed,
                                           const NetworkWeights *weights = nullptr);

} // namespace nedo::gpu
