// GPU throughput benchmark: the energy gradient and the network on a grid cloth, many iterations
// recorded into one submission (after a warm-up), so per-submit overhead is amortised and the
// result approximates the GPU time per solver iteration.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "gpu_device.h"
#include "network.h"

namespace nedo::gpu {

struct BenchmarkResult {
  uint32_t vertices = 0;
  double gradient_ms = 0.0; // per cloth_gradient (stretching + bending + per-vertex sum)
  double network_ms = 0.0;  // per network_forward
  std::vector<std::pair<std::string, double>> network_stage_ms; // each stage timed alone
  std::string error;
};

BenchmarkResult benchmark(Device &device, const NetworkWeights &weights, int grid_size, int iterations);

} // namespace nedo::gpu
