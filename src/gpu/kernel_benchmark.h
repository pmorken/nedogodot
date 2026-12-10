// GPU throughput benchmark: the energy gradient and the network on a grid cloth, many iterations
// recorded into one submission (after a warm-up), so per-submit overhead is amortised and the
// result approximates the GPU time per solver iteration.
#pragma once

#include <cstdint>
#include <memory>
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
  // Self-contact stages, on two stacked layers with about the same vertex count (skipped, with
  // contact_vertices = 0, above 20K vertices).
  uint32_t contact_vertices = 0;
  size_t contact_pairs = 0;         // snapshot pairs (VT + EE)
  double detect_ms = 0.0;           // per detection, incl. the incidence index
  double incidence_ms = 0.0;        // the incidence index alone
  double contact_gradient_ms = 0.0; // per cloth_gradient with self-contact
  double dat_ms = 0.0;              // per DAT projection
  std::string error;
};

BenchmarkResult benchmark(Device &device, const NetworkWeights &weights, int grid_size, int iterations);

// Whole frames of the GPU solver (GpuClothSolver): two stacked layers with about grid_size^2
// vertices in total fall onto a sphere resting on a floor; after `settle_frames` untimed frames, `frames` frames of
// `substeps` steps with `iterations` iterations each are recorded, submitted and waited for one
// frame at a time. A few settle frames time the cloth while it falls (it re-detects often); about
// 120 (2 s) time it draped over the sphere, the usual steady state.
struct SolverBenchmarkResult {
  uint32_t vertices = 0;
  double frame_ms = 0.0;        // wall time per frame: recording + GPU + wait
  double record_ms = 0.0;       // CPU time per frame spent recording commands
  double dispatches = 0.0;      // per frame, incl. dispatches switched off by a gate
  double detections = 0.0;      // per frame
  size_t contact_pairs = 0;     // at the end
  uint32_t pairs_per_owner = 0; // contact capacity at the end (grows on overflow)
  // GPU ms per solver stage over one extra profiled frame (timestamps between stages; empty when
  // the driver reports none). The profiled frame is slower than the timed ones.
  std::vector<std::pair<std::string, double>> stage_ms;
  std::string error;
};

SolverBenchmarkResult benchmark_solver(const std::shared_ptr<Device> &device, const NetworkWeights &weights,
                                       int grid_size, int iterations, int substeps, int frames, int settle_frames = 6);

// Whole frames of soft bodies in upstream's squishy-ball configuration (balls of 15 cm radius,
// 100 kPa, Poisson 0.4, dt 1/300 s, 5 mm query radius, NedoSoftBody3D's collider stiffness) dropped
// side by side from 0.5 m onto a floor: `bodies` balls of `resolution` cells, in one shared solver
// (merged model, as NedoSoftBody3D.share_solver) or one solver each. Timed as benchmark_solver.
struct SoftBenchmarkResult {
  uint32_t vertices = 0; // in all bodies
  uint32_t solvers = 0;
  double frame_ms = 0.0;
  double record_ms = 0.0;
  double dispatches = 0.0;
  double detections = 0.0; // per frame, summed over the solvers
  // GPU ms per solver stage over one extra profiled substep (a whole frame needs more timestamps
  // than Godot keeps by default), summed over the solvers; see SolverBenchmarkResult::stage_ms.
  std::vector<std::pair<std::string, double>> stage_ms;
  std::string error;
};

SoftBenchmarkResult benchmark_soft_bodies(const std::shared_ptr<Device> &device, const NetworkWeights &weights,
                                          int bodies, int resolution, bool shared, int iterations, int substeps,
                                          int frames, int settle_frames);

} // namespace nedo::gpu
