#include "kernel_checks.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>

#include "kernels.h"
#include "predict.h"

namespace nedo::gpu {

namespace {

// Float kernels doing a handful of operations per element differ from the CPU only by rounding
// (fused multiply-add, operation order): a few ulps of the output scale.
constexpr double kRoundingTolerance = 1e-6;

double max_abs_difference(const std::vector<Vec3> &a, const std::vector<Vec3> &b) {
  double worst = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const Vec3 d = a[i] - b[i];
    worst = std::max({worst, static_cast<double>(std::fabs(d.x)), static_cast<double>(std::fabs(d.y)),
                      static_cast<double>(std::fabs(d.z))});
  }
  return worst;
}

std::vector<Vec3> random_vec3(std::mt19937 &rng, size_t n, float scale) {
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<Vec3> out(n);
  for (Vec3 &v : out) {
    v = Vec3{dist(rng), dist(rng), dist(rng)};
  }
  return out;
}

void finish(CheckResult &result) {
  result.tolerance = kRoundingTolerance * std::max(1.0, result.max_reference);
  result.passed = result.error.empty() && result.max_error <= result.tolerance;
}

CheckResult check_predict(Device &device, uint32_t n, Initialization init, std::mt19937 &rng) {
  static const char *const kNames[] = {"inertial", "adaptive", "gravity"};
  CheckResult result;
  result.kernel = "predict";
  result.variant = kNames[static_cast<int>(init)];

  PredictParams params;
  params.dt = 1.0F / 300.0F;
  params.velocity_scale = params.dt * 0.98F;
  params.gravity_step = 9.81F * params.dt * params.dt;
  params.initialization = init;
  const std::vector<Vec3> positions = random_vec3(rng, n, 1.0F);
  const std::vector<Vec3> velocity = random_vec3(rng, n, 2.0F);
  const std::vector<Vec3> previous_velocity = random_vec3(rng, n, 2.0F);
  std::vector<int32_t> pin_indices;
  std::vector<int32_t> pin_slot(n, -1);
  for (uint32_t i = 0; i < n; i += 7) { // every 7th vertex pinned
    pin_slot[i] = static_cast<int32_t>(pin_indices.size());
    pin_indices.push_back(static_cast<int32_t>(i));
  }
  const std::vector<Vec3> pin_targets = random_vec3(rng, pin_indices.size(), 1.0F);

  std::vector<Vec3> cpu_inertial;
  std::vector<Vec3> cpu_target;
  nedo::predict(params, positions, velocity, previous_velocity, pin_indices, &pin_targets, cpu_inertial, cpu_target);
  if (!has_separate_target(params)) {
    cpu_target = cpu_inertial;
  }

  const Buffer b_positions = Buffer::from_vec3(device, positions);
  const Buffer b_velocity = Buffer::from_vec3(device, velocity);
  const Buffer b_previous = Buffer::from_vec3(device, previous_velocity);
  const Buffer b_slot = Buffer::from_ints(device, pin_slot);
  const Buffer b_pins = Buffer::from_vec3(device, pin_targets);
  const Buffer b_inertial(device, n * static_cast<uint32_t>(sizeof(Vec3)));
  const Buffer b_target(device, n * static_cast<uint32_t>(sizeof(Vec3)));
  godot::String error;
  const auto start = std::chrono::steady_clock::now();
  {
    Commands commands(device);
    if (!gpu::predict(device, commands, params, n,
                      {&b_positions, &b_velocity, &b_previous, &b_slot, &b_pins, &b_inertial, &b_target}, error)) {
      result.error = error.utf8().get_data();
    }
  }
  device.wait();
  result.gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  if (result.error.empty()) {
    const std::vector<Vec3> gpu_inertial = b_inertial.download_vec3(n);
    const std::vector<Vec3> gpu_target = b_target.download_vec3(n);
    result.max_error =
        std::max(max_abs_difference(gpu_inertial, cpu_inertial), max_abs_difference(gpu_target, cpu_target));
    result.max_reference = 0.0;
    for (const Vec3 &v : cpu_inertial) {
      result.max_reference = std::max({result.max_reference, static_cast<double>(std::fabs(v.x)),
                                       static_cast<double>(std::fabs(v.y)), static_cast<double>(std::fabs(v.z))});
    }
  }
  finish(result);
  return result;
}

} // namespace

std::vector<CheckResult> run_kernel_checks(Device &device, uint32_t vertex_count, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<CheckResult> results;
  for (const Initialization init : {Initialization::Inertial, Initialization::Adaptive, Initialization::Gravity}) {
    results.push_back(check_predict(device, vertex_count, init, rng));
  }
  return results;
}

} // namespace nedo::gpu
