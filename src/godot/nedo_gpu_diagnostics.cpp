#include "nedo_gpu_diagnostics.h"

#include <algorithm>

#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/array.hpp>

#include "godot_parallel.h"
#include "gpu_cloth_backend.h"
#include "gpu_device.h"
#include "kernel_benchmark.h"
#include "kernel_checks.h"
#include "step_checks.h"
#include "weights_cache.h"

namespace godot {

namespace {

constexpr const char *kDefaultWeights = "res://addons/nedogodot/weights/nedo_2026-12-05.nedow";

Dictionary results_to_dictionary(const std::vector<nedo::gpu::CheckResult> &results, Dictionary out) {
  Array rows;
  bool all_passed = !results.empty();
  for (const nedo::gpu::CheckResult &r : results) {
    Dictionary row;
    row["kernel"] = String::utf8(r.kernel.c_str());
    row["variant"] = String::utf8(r.variant.c_str());
    row["max_error"] = r.max_error;
    row["max_reference"] = r.max_reference;
    row["tolerance"] = r.tolerance;
    row["gpu_ms"] = r.gpu_ms;
    row["passed"] = r.passed;
    row["error"] = String::utf8(r.error.c_str());
    rows.push_back(row);
    all_passed = all_passed && r.passed;
  }
  out["results"] = rows;
  out["ok"] = all_passed;
  out["error"] = String();
  return out;
}

} // namespace

void NedoGpuDiagnostics::_bind_methods() {
  ClassDB::bind_static_method("NedoGpuDiagnostics", D_METHOD("get_device_info"), &NedoGpuDiagnostics::get_device_info);
  ClassDB::bind_static_method("NedoGpuDiagnostics", D_METHOD("set_stage_profiling", "enabled"),
                              &NedoGpuDiagnostics::set_stage_profiling);
  ClassDB::bind_static_method("NedoGpuDiagnostics", D_METHOD("get_stage_profiling"),
                              &NedoGpuDiagnostics::get_stage_profiling);
  ClassDB::bind_static_method("NedoGpuDiagnostics", D_METHOD("set_dispatch_profiling", "enabled"),
                              &NedoGpuDiagnostics::set_dispatch_profiling);
  ClassDB::bind_static_method("NedoGpuDiagnostics", D_METHOD("get_dispatch_profiling"),
                              &NedoGpuDiagnostics::get_dispatch_profiling);
  ClassDB::bind_static_method("NedoGpuDiagnostics", D_METHOD("check_kernels", "vertex_count", "seed", "weights_path"),
                              &NedoGpuDiagnostics::check_kernels, DEFVAL(4096), DEFVAL(1),
                              DEFVAL(String(kDefaultWeights)));
  ClassDB::bind_static_method(
      "NedoGpuDiagnostics", D_METHOD("check_solver", "vertex_count", "seed", "check", "weights_path"),
      &NedoGpuDiagnostics::check_solver, DEFVAL(2000), DEFVAL(1), DEFVAL(-1), DEFVAL(String(kDefaultWeights)));
  ClassDB::bind_static_method("NedoGpuDiagnostics", D_METHOD("get_solver_check_count"),
                              &NedoGpuDiagnostics::get_solver_check_count);
  ClassDB::bind_static_method("NedoGpuDiagnostics", D_METHOD("compile_glsl", "source"),
                              &NedoGpuDiagnostics::compile_glsl);
  ClassDB::bind_static_method("NedoGpuDiagnostics", D_METHOD("benchmark", "grid_size", "iterations", "weights_path"),
                              &NedoGpuDiagnostics::benchmark, DEFVAL(25), DEFVAL(String(kDefaultWeights)));
  ClassDB::bind_static_method("NedoGpuDiagnostics",
                              D_METHOD("benchmark_soft_bodies", "bodies", "resolution", "shared", "iterations",
                                       "substeps", "frames", "settle_frames", "weights_path"),
                              &NedoGpuDiagnostics::benchmark_soft_bodies, DEFVAL(6), DEFVAL(true), DEFVAL(15),
                              DEFVAL(5), DEFVAL(20), DEFVAL(30), DEFVAL(String(kDefaultWeights)));
  ClassDB::bind_static_method(
      "NedoGpuDiagnostics",
      D_METHOD("benchmark_solver", "grid_size", "iterations", "substeps", "frames", "settle_frames", "weights_path"),
      &NedoGpuDiagnostics::benchmark_solver, DEFVAL(5), DEFVAL(5), DEFVAL(20), DEFVAL(6),
      DEFVAL(String(kDefaultWeights)));
  ClassDB::bind_static_method("NedoGpuDiagnostics",
                              D_METHOD("benchmark_deforming_collider", "triangles", "cloth_vertices", "ticks"),
                              &NedoGpuDiagnostics::benchmark_deforming_collider, DEFVAL(8000), DEFVAL(30));
}

Dictionary NedoGpuDiagnostics::benchmark_deforming_collider(int triangles, int cloth_vertices, int ticks) {
  Dictionary out;
  out["ok"] = false;
  if (triangles < 16 || triangles > 1000000 || cloth_vertices < 1 || cloth_vertices > 1000000 || ticks < 1 ||
      ticks > 1000) {
    out["error"] = "triangles must be in [16, 1e6], cloth_vertices in [1, 1e6] and ticks in [1, 1000]";
    return out;
  }
  String error;
  const auto device = nedo::gpu::Device::create_local(error);
  if (!device) {
    out["error"] = error;
    return out;
  }
  const nedo::gpu::DeformingColliderBenchmarkResult r = nedo::gpu::benchmark_deforming_collider(
      *device, triangles, cloth_vertices, ticks, make_worker_pool_parallel(256));
  out["ok"] = r.error.empty();
  out["error"] = String::utf8(r.error.c_str());
  out["triangles"] = static_cast<int64_t>(r.triangles);
  out["vertices"] = static_cast<int64_t>(r.vertices);
  out["cloth_vertices"] = static_cast<int64_t>(r.cloth_vertices);
  out["skin_ms"] = r.skin_ms;
  out["skin_parallel_ms"] = r.skin_parallel_ms;
  out["refit_ms"] = r.refit_ms;
  out["pack_ms"] = r.pack_ms;
  out["upload_ms"] = r.upload_ms;
  out["upload_bytes"] = static_cast<int64_t>(r.upload_bytes);
  out["planes_ms"] = r.planes_ms;
  out["rigid_planes_ms"] = r.rigid_planes_ms;
  return out;
}

void NedoGpuDiagnostics::set_stage_profiling(bool enabled) { GpuSimulation::set_stage_profiling(enabled); }

bool NedoGpuDiagnostics::get_stage_profiling() { return GpuSimulation::stage_profiling(); }

void NedoGpuDiagnostics::set_dispatch_profiling(bool enabled) { GpuSimulation::set_dispatch_profiling(enabled); }

bool NedoGpuDiagnostics::get_dispatch_profiling() { return GpuSimulation::dispatch_profiling(); }

Dictionary NedoGpuDiagnostics::get_device_info() {
  Dictionary info;
  String error;
  const auto device = nedo::gpu::Device::create_local(error);
  info["available"] = device != nullptr;
  info["error"] = error;
  info["device_name"] = device ? device->device_name() : String();
  info["vendor"] = device ? device->vendor_name() : String();
  return info;
}

Dictionary NedoGpuDiagnostics::check_kernels(int vertex_count, int seed, const String &weights_path) {
  Dictionary out;
  out["ok"] = false;
  out["results"] = Array();
  String error;
  const auto device = nedo::gpu::Device::create_local(error);
  out["device_name"] = device ? device->device_name() : String();
  if (!device) {
    out["error"] = error;
    return out;
  }
  const auto weights = load_weights_cached(weights_path, error);
  if (!weights) {
    out["error"] = error;
    return out;
  }
  return results_to_dictionary(nedo::gpu::run_kernel_checks(*device, static_cast<uint32_t>(std::max(vertex_count, 0)),
                                                            static_cast<uint32_t>(seed), weights.get()),
                               out);
}

int NedoGpuDiagnostics::get_solver_check_count() { return static_cast<int>(nedo::gpu::kStepCheckCount); }

Dictionary NedoGpuDiagnostics::check_solver(int vertex_count, int seed, int check, const String &weights_path) {
  Dictionary out;
  out["ok"] = false;
  out["results"] = Array();
  if (check < -1 || check >= static_cast<int>(nedo::gpu::kStepCheckCount)) {
    out["error"] = "check must be -1 (all) or in [0, " + String::num_int64(nedo::gpu::kStepCheckCount) + ")";
    return out;
  }
  String error;
  const std::shared_ptr<nedo::gpu::Device> device = nedo::gpu::Device::create_local(error);
  out["device_name"] = device ? device->device_name() : String();
  if (!device) {
    out["error"] = error;
    return out;
  }
  const auto weights = load_weights_cached(weights_path, error);
  if (!weights) {
    out["error"] = error;
    return out;
  }
  const auto count = static_cast<uint32_t>(std::max(vertex_count, 0));
  if (check >= 0) {
    return results_to_dictionary(
        {nedo::gpu::run_step_check(device, static_cast<uint32_t>(check), count, static_cast<uint32_t>(seed), *weights)},
        out);
  }
  return results_to_dictionary(nedo::gpu::run_step_checks(device, count, static_cast<uint32_t>(seed), *weights), out);
}

Dictionary NedoGpuDiagnostics::benchmark(int grid_size, int iterations, const String &weights_path) {
  Dictionary out;
  out["ok"] = false;
  if (grid_size < 2 || grid_size > 2048 || iterations < 1 || iterations > 10000) {
    out["error"] = "grid_size must be in [2, 2048] and iterations in [1, 10000]";
    return out;
  }
  String error;
  const auto device = nedo::gpu::Device::create_local(error);
  const auto weights = device ? load_weights_cached(weights_path, error) : nullptr;
  if (!device || !weights) {
    out["error"] = error;
    return out;
  }
  const nedo::gpu::BenchmarkResult r = nedo::gpu::benchmark(*device, *weights, grid_size, iterations);
  out["ok"] = r.error.empty();
  out["error"] = String::utf8(r.error.c_str());
  out["vertices"] = static_cast<int64_t>(r.vertices);
  out["gradient_ms"] = r.gradient_ms;
  out["network_ms"] = r.network_ms;
  Dictionary stages;
  for (const auto &[name, ms] : r.network_stage_ms) {
    stages[String::utf8(name.c_str())] = ms;
  }
  out["network_stage_ms"] = stages;
  out["contact_vertices"] = static_cast<int64_t>(r.contact_vertices);
  out["contact_pairs"] = static_cast<int64_t>(r.contact_pairs);
  out["detect_ms"] = r.detect_ms;
  out["incidence_ms"] = r.incidence_ms;
  out["contact_gradient_ms"] = r.contact_gradient_ms;
  out["dat_ms"] = r.dat_ms;
  return out;
}

Dictionary NedoGpuDiagnostics::compile_glsl(const String &source) {
  Dictionary out;
  String error;
  const auto device = nedo::gpu::Device::create_local(error);
  if (device) {
    device->compile("user_source", source, error);
  }
  out["ok"] = error.is_empty();
  out["error"] = error;
  return out;
}

Dictionary NedoGpuDiagnostics::benchmark_solver(int grid_size, int iterations, int substeps, int frames,
                                                int settle_frames, const String &weights_path) {
  Dictionary out;
  out["ok"] = false;
  if (grid_size < 4 || grid_size > 512 || iterations < 1 || iterations > 100 || substeps < 1 || substeps > 20 ||
      frames < 1 || frames > 1000 || settle_frames < 0 || settle_frames > 1000) {
    out["error"] = "grid_size must be in [4, 512], iterations in [1, 100], substeps in [1, 20], frames in [1, 1000]";
    return out;
  }
  String error;
  const std::shared_ptr<nedo::gpu::Device> device = nedo::gpu::Device::create_local(error);
  const auto weights = device ? load_weights_cached(weights_path, error) : nullptr;
  if (!device || !weights) {
    out["error"] = error;
    return out;
  }
  const nedo::gpu::SolverBenchmarkResult r =
      nedo::gpu::benchmark_solver(device, *weights, grid_size, iterations, substeps, frames, settle_frames);
  out["ok"] = r.error.empty();
  out["error"] = String::utf8(r.error.c_str());
  out["vertices"] = static_cast<int64_t>(r.vertices);
  out["frame_ms"] = r.frame_ms;
  out["record_ms"] = r.record_ms;
  out["dispatches"] = r.dispatches;
  out["detections"] = r.detections;
  out["contact_pairs"] = static_cast<int64_t>(r.contact_pairs);
  out["pairs_per_owner"] = static_cast<int64_t>(r.pairs_per_owner);
  Dictionary stages;
  for (const auto &[name, ms] : r.stage_ms) {
    stages[String::utf8(name.c_str())] = ms;
  }
  out["stage_ms"] = stages;
  return out;
}

Dictionary NedoGpuDiagnostics::benchmark_soft_bodies(int bodies, int resolution, bool shared, int iterations,
                                                     int substeps, int frames, int settle_frames,
                                                     const String &weights_path) {
  Dictionary out;
  out["ok"] = false;
  if (bodies < 1 || bodies > 256 || resolution < 2 || resolution > 24 || iterations < 1 || iterations > 100 ||
      substeps < 1 || substeps > 20 || frames < 1 || frames > 1000 || settle_frames < 0 || settle_frames > 1000) {
    out["error"] = "bodies must be in [1, 256], resolution in [2, 24], iterations in [1, 100], substeps in [1, 20], "
                   "frames in [1, 1000]";
    return out;
  }
  String error;
  const std::shared_ptr<nedo::gpu::Device> device = nedo::gpu::Device::create_local(error);
  const auto weights = device ? load_weights_cached(weights_path, error) : nullptr;
  if (!device || !weights) {
    out["error"] = error;
    return out;
  }
  const nedo::gpu::SoftBenchmarkResult r = nedo::gpu::benchmark_soft_bodies(
      device, *weights, bodies, resolution, shared, iterations, substeps, frames, settle_frames);
  out["ok"] = r.error.empty();
  out["error"] = String::utf8(r.error.c_str());
  out["vertices"] = static_cast<int64_t>(r.vertices);
  out["solvers"] = static_cast<int64_t>(r.solvers);
  out["frame_ms"] = r.frame_ms;
  out["record_ms"] = r.record_ms;
  out["dispatches"] = r.dispatches;
  out["detections"] = r.detections;
  Dictionary stages;
  for (const auto &[name, ms] : r.stage_ms) {
    stages[String::utf8(name.c_str())] = ms;
  }
  out["stage_ms"] = stages;
  return out;
}

} // namespace godot
