#include "step_checks.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <random>
#include <string>

#include "cloth_solver.h"
#include "colliders.h"
#include "contact_detection.h"
#include "gpu_solver.h"
#include "mesh_builders.h"

namespace nedo::gpu {

namespace {

constexpr uint32_t kMaxStepVertices = 3200; // the CPU reference takes about 0.1 s per step here
constexpr int kWarmupSteps = 15;            // long enough to reach the sphere and fold
constexpr int kComparedSteps = 6;
constexpr int kFreeSteps = 90;
// The GPU differs from the CPU by rounding in every operation, and a step chains 8 iterations of
// gradient, network and DAT, which amplify it. The CPU's own sensitivity to rounding is measured by
// stepping it a second time from the same state with every coordinate perturbed by one ulp; the
// GPU may differ from the CPU by at most this factor times that (plus rounding at the coordinate
// scale), as the kernel checks do (kFloatErrorFactor).
constexpr double kFloatErrorFactor = 4.0;
constexpr double kRoundingTolerance = 1e-6;

// Every coordinate moved by one ulp, in a random direction.
SolverState perturbed(const SolverState &state, std::mt19937 &rng) {
  SolverState out = state;
  std::bernoulli_distribution up(0.5);
  for (Vec3 &p : out.positions) {
    for (float *c : {&p.x, &p.y, &p.z}) {
      *c = std::nextafter(*c,
                          up(rng) ? std::numeric_limits<float>::infinity() : -std::numeric_limits<float>::infinity());
    }
  }
  return out;
}

struct Scene {
  ClothModel model;
  std::vector<Collider> colliders;
  std::vector<Vec3> pin_targets;
};

bool make_scene(uint32_t vertex_count, uint32_t seed, bool pins, Scene &scene, std::string &error) {
  const uint32_t capped = std::min(vertex_count, kMaxStepVertices);
  const int side = std::max(4, static_cast<int>(std::sqrt(static_cast<double>(capped) / 2.0)));
  const float size = 0.016F * static_cast<float>(side - 1);
  ClothModel layered;
  Status status = make_layered_cloth(side, size, 2, 0.006F, 0.001F, seed, ClothMaterial{}, layered);
  if (status.ok() && pins) {
    // Two corners of the top layer.
    std::vector<uint8_t> pinned(layered.vertex_count(), 0);
    const size_t top = static_cast<size_t>(side) * static_cast<size_t>(side);
    pinned[top] = 1;
    pinned[top + static_cast<size_t>(side) - 1] = 1;
    status = build_cloth_model(layered.rest, layered.faces, pinned, ClothMaterial{}, scene.model);
    for (size_t v = 0; v < pinned.size(); ++v) {
      if (pinned[v] != 0) {
        scene.pin_targets.push_back(layered.rest[v]);
      }
    }
  } else {
    scene.model = layered;
  }
  if (!status.ok()) {
    error = status.message();
    return false;
  }
  Collider sphere;
  sphere.shape = ColliderShape::Sphere;
  sphere.radius = 0.3F * size;
  sphere.previous.origin = Vec3{0.0F, -sphere.radius - 0.004F, 0.0F};
  sphere.current = sphere.previous;
  scene.colliders = {sphere};
  return true;
}

double max_difference(const std::vector<Vec3> &a, const std::vector<Vec3> &b) {
  double worst = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const Vec3 d = a[i] - b[i];
    worst = std::max({worst, static_cast<double>(std::fabs(d.x)), static_cast<double>(std::fabs(d.y)),
                      static_cast<double>(std::fabs(d.z))});
  }
  return worst;
}

bool all_finite(const std::vector<Vec3> &a) {
  return std::all_of(a.begin(), a.end(),
                     [](const Vec3 &v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); });
}

struct Variant {
  const char *name;
  Initialization initialization;
  bool self_collision;
  bool pins;
};

SolverConfig config_for(const Variant &variant) {
  SolverConfig config;
  config.iterations = 8;
  config.filter_rings = 1; // as NedoCloth3D
  config.initialization = variant.initialization;
  config.self_collision = variant.self_collision;
  return config;
}

CheckResult compare_steps(const std::shared_ptr<Device> &device, const Variant &variant, uint32_t vertex_count,
                          uint32_t seed, const NetworkWeights &weights) {
  CheckResult result;
  result.kernel = "solver step";
  Scene scene;
  if (!make_scene(vertex_count, seed, variant.pins, scene, result.error)) {
    return result;
  }
  const PhysicsParams physics;
  const SolverConfig config = config_for(variant);
  ClothSolver cpu(scene.model, weights, physics, config);
  ClothSolver cpu_perturbed(scene.model, weights, physics, config);
  std::mt19937 rng(seed);
  double cpu_error = 0.0;
  godot::String error;
  const auto gpu = GpuClothSolver::create(device, scene.model, weights, physics, config, error);
  if (!gpu) {
    result.error = error.utf8().get_data();
    return result;
  }
  StepControl control;
  control.colliders = &scene.colliders;
  control.pin_targets = variant.pins ? &scene.pin_targets : nullptr;
  for (int s = 0; s < kWarmupSteps; ++s) {
    cpu.step(control);
  }
  int cpu_detections = 0;
  int gpu_detections = 0;
  size_t cpu_truncated = 0;
  size_t gpu_truncated = 0;
  double gpu_seconds = 0.0;
  for (int s = 0; s < kComparedSteps; ++s) {
    const SolverState start = cpu.state();
    gpu->set_state(start);
    cpu_perturbed.set_state(perturbed(start, rng));
    cpu_perturbed.step(control);
    const StepStats cpu_stats = cpu.step(control);
    cpu_error = std::max(cpu_error, max_difference(cpu_perturbed.positions(), cpu.positions()));
    const auto begin = std::chrono::steady_clock::now();
    if (!gpu->step(control, error)) {
      result.error = error.utf8().get_data();
      return result;
    }
    device->wait();
    gpu_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    const GpuStepStats gpu_stats = gpu->read_stats();
    const std::vector<Vec3> g = gpu->positions();
    const std::vector<Vec3> &c = cpu.positions();
    if (!all_finite(g)) {
      result.error = "non-finite GPU positions";
      return result;
    }
    result.max_error = std::max(result.max_error, max_difference(g, c));
    result.max_reference = std::max(result.max_reference, max_difference(c, start.positions));
    cpu_detections += cpu_stats.detections;
    // The GPU re-detects the restored snapshot (set_state) at the start of each compared step.
    const int restored = start.snapshot_reference.empty() ? 0 : 1;
    gpu_detections += static_cast<int>(gpu_stats.detections) - restored;
    cpu_truncated += cpu_stats.truncated_vertices;
    gpu_truncated += gpu_stats.truncated_vertices;
  }
  double scale = 0.0;
  for (const Vec3 &p : cpu.positions()) {
    scale = std::max({scale, static_cast<double>(std::fabs(p.x)), static_cast<double>(std::fabs(p.y)),
                      static_cast<double>(std::fabs(p.z))});
  }
  result.variant = std::string(variant.name) + ", " + std::to_string(scene.model.vertex_count()) + " vertices, " +
                   std::to_string(kComparedSteps) + " steps: detections cpu " + std::to_string(cpu_detections) +
                   " / gpu " + std::to_string(gpu_detections) + ", truncated cpu " + std::to_string(cpu_truncated) +
                   " / gpu " + std::to_string(gpu_truncated) + "; cpu rounding sensitivity " +
                   std::to_string(cpu_error);
  result.tolerance = kFloatErrorFactor * cpu_error + kRoundingTolerance * std::max(1.0, scale);
  result.gpu_ms = 1000.0 * gpu_seconds / kComparedSteps;
  result.passed = result.max_error <= result.tolerance;
  return result;
}

CheckResult free_run(const std::shared_ptr<Device> &device, uint32_t vertex_count, uint32_t seed,
                     const NetworkWeights &weights) {
  CheckResult result;
  result.kernel = "solver step";
  Scene scene;
  if (!make_scene(vertex_count, seed, false, scene, result.error)) {
    return result;
  }
  const Variant variant{"free run", Initialization::Adaptive, true, false};
  godot::String error;
  const auto gpu = GpuClothSolver::create(device, scene.model, weights, PhysicsParams{}, config_for(variant), error);
  if (!gpu) {
    result.error = error.utf8().get_data();
    return result;
  }
  StepControl control;
  control.colliders = &scene.colliders;
  const auto begin = std::chrono::steady_clock::now();
  int detections = 0;
  for (int s = 0; s < kFreeSteps; ++s) {
    if (!gpu->step(control, error)) {
      result.error = error.utf8().get_data();
      return result;
    }
    device->wait();
    detections += static_cast<int>(gpu->read_stats().detections);
  }
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
  const std::vector<Vec3> x = gpu->positions();
  if (!all_finite(x)) {
    result.error = "non-finite GPU positions";
    return result;
  }
  const size_t intersections = count_intersections(x, scene.model.faces, scene.model.edges);
  double drop = 0.0;
  for (size_t v = 0; v < x.size(); ++v) {
    drop = std::max(drop, static_cast<double>(scene.model.rest[v].y - x[v].y));
  }
  result.variant = std::to_string(kFreeSteps) + " GPU steps from rest, " + std::to_string(x.size()) +
                   " vertices: intersections (max_error) must be 0; dropped " +
                   std::to_string(static_cast<int>(1000.0 * drop)) + " mm, " + std::to_string(detections) +
                   " detections";
  result.max_error = static_cast<double>(intersections);
  result.max_reference = drop;
  result.tolerance = 0.0;
  result.gpu_ms = 1000.0 * seconds / kFreeSteps;
  // The sheet must actually have moved (fallen onto the sphere), or the check proves nothing.
  result.passed = intersections == 0 && drop > 0.005;
  return result;
}

// Contact capacity overflow: with room for 1 pair per owner the first detection overflows. The step
// must then hold every vertex still (incomplete pairs certify nothing) and report overflow; after
// grow_contacts the next steps run normally. max_error counts the failed expectations.
CheckResult capacity_growth(const std::shared_ptr<Device> &device, uint32_t vertex_count, uint32_t seed,
                            const NetworkWeights &weights) {
  CheckResult result;
  result.kernel = "solver step";
  Scene scene;
  if (!make_scene(std::min<uint32_t>(vertex_count, 800), seed, false, scene, result.error)) {
    return result;
  }
  const Variant variant{"capacity growth", Initialization::Adaptive, true, false};
  godot::String error;
  const auto gpu = GpuClothSolver::create(device, scene.model, weights, PhysicsParams{}, config_for(variant), error, 1);
  if (!gpu) {
    result.error = error.utf8().get_data();
    return result;
  }
  StepControl control;
  control.colliders = &scene.colliders;
  int failures = 0;
  if (!gpu->step(control, error)) {
    result.error = error.utf8().get_data();
    return result;
  }
  device->wait();
  const GpuStepStats overflowed = gpu->read_stats();
  const double held = max_difference(gpu->positions(), scene.model.rest);
  failures += overflowed.overflow ? 0 : 1;
  failures += held == 0.0 ? 0 : 1;
  const uint32_t before = gpu->pairs_per_owner();
  failures += gpu->grow_contacts(overflowed) ? 0 : 1;
  const uint32_t after = gpu->pairs_per_owner();
  bool overflow_after = false;
  for (int s = 0; s < 10; ++s) {
    if (!gpu->step(control, error)) {
      result.error = error.utf8().get_data();
      return result;
    }
    device->wait();
    overflow_after = overflow_after || gpu->read_stats().overflow;
  }
  const std::vector<Vec3> x = gpu->positions();
  const double moved = max_difference(x, scene.model.rest);
  failures += overflow_after ? 1 : 0;
  failures += moved > 1e-3 ? 0 : 1;
  failures += count_intersections(x, scene.model.faces, scene.model.edges) == 0 ? 0 : 1;
  result.variant = "capacity 1 pair per owner: overflow " + std::string(overflowed.overflow ? "reported" : "MISSED") +
                   ", held still (moved " + std::to_string(held) + " m), grown " + std::to_string(before) + " -> " +
                   std::to_string(after) + " pairs per owner, then 10 steps without overflow, moved " +
                   std::to_string(static_cast<int>(1000.0 * moved)) + " mm, no intersections";
  result.max_error = failures;
  result.tolerance = 0.0;
  result.passed = failures == 0;
  return result;
}

} // namespace

CheckResult run_step_check(const std::shared_ptr<Device> &device, uint32_t index, uint32_t vertex_count, uint32_t seed,
                           const NetworkWeights &weights) {
  static const Variant variants[] = {
      {"adaptive, self-contact", Initialization::Adaptive, true, false},
      {"inertial, self-contact, pins", Initialization::Inertial, true, true},
      {"gravity, no self-contact", Initialization::Gravity, false, false},
  };
  switch (index) {
  case 0:
  case 1:
  case 2:
    return compare_steps(device, variants[index], vertex_count, seed, weights);
  case 3:
    return free_run(device, vertex_count, seed, weights);
  case 4:
    return capacity_growth(device, vertex_count, seed, weights);
  default: {
    CheckResult result;
    result.kernel = "solver step";
    result.error = "no step check " + std::to_string(index);
    return result;
  }
  }
}

std::vector<CheckResult> run_step_checks(const std::shared_ptr<Device> &device, uint32_t vertex_count, uint32_t seed,
                                         const NetworkWeights &weights) {
  std::vector<CheckResult> results;
  for (uint32_t i = 0; i < kStepCheckCount; ++i) {
    results.push_back(run_step_check(device, i, vertex_count, seed, weights));
  }
  return results;
}

} // namespace nedo::gpu
