#include "nedo_diagnostics.h"

#include <chrono>
#include <random>

#include <godot_cpp/classes/file_access.hpp>
#include <godot_cpp/core/class_db.hpp>

#include "cloth_energy.h"
#include "cloth_model.h"
#include "godot_parallel.h"
#include "network.h"
#include "tensor_archive.h"
#include "version.h"

namespace godot {

namespace {

using Clock = std::chrono::steady_clock;

String to_godot(const std::string &s) { return String::utf8(s.c_str()); }

nedo::Status load_archive(const String &path, nedo::TensorArchive &archive) {
  if (!FileAccess::file_exists(path)) {
    return nedo::Status::error("file not found: " + std::string(path.utf8().get_data()));
  }
  const PackedByteArray bytes = FileAccess::get_file_as_bytes(path);
  return archive.parse(bytes.ptr(), static_cast<size_t>(bytes.size()));
}

// Flat grid in XZ with n x n vertices spanning 1 m.
nedo::Status make_grid(int n, nedo::ClothModel &model) {
  std::vector<nedo::Vec3> rest;
  std::vector<std::array<int32_t, 3>> faces;
  const float step = 1.0F / static_cast<float>(n - 1);
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      rest.emplace_back(static_cast<float>(i) * step, 0.0F, static_cast<float>(j) * step);
    }
  }
  for (int j = 0; j + 1 < n; ++j) {
    for (int i = 0; i + 1 < n; ++i) {
      const int32_t a = j * n + i;
      const int32_t b = a + 1;
      const int32_t c = a + n;
      const int32_t d = c + 1;
      faces.push_back({a, c, b});
      faces.push_back({b, c, d});
    }
  }
  return nedo::build_cloth_model(rest, faces, {}, nedo::ClothMaterial{}, model);
}

Dictionary failure(const nedo::Status &status) {
  Dictionary result;
  result["ok"] = false;
  result["error"] = to_godot(status.message());
  return result;
}

} // namespace

void NedoDiagnostics::_bind_methods() {
  ClassDB::bind_static_method("NedoDiagnostics", D_METHOD("get_version"), &NedoDiagnostics::get_version);
  ClassDB::bind_static_method("NedoDiagnostics", D_METHOD("get_upstream_commit"),
                              &NedoDiagnostics::get_upstream_commit);
  ClassDB::bind_static_method("NedoDiagnostics", D_METHOD("load_weights", "path"), &NedoDiagnostics::load_weights);
  ClassDB::bind_static_method("NedoDiagnostics",
                              D_METHOD("benchmark_network", "weights_path", "grid_size", "iterations", "threaded"),
                              &NedoDiagnostics::benchmark_network, DEFVAL(false));
  ClassDB::bind_static_method("NedoDiagnostics", D_METHOD("benchmark_cloth_gradient", "grid_size", "iterations"),
                              &NedoDiagnostics::benchmark_cloth_gradient);
}

String NedoDiagnostics::get_version() { return String(nedo::kVersion); }

String NedoDiagnostics::get_upstream_commit() { return String(nedo::kUpstreamCommit); }

Dictionary NedoDiagnostics::load_weights(const String &path) {
  nedo::TensorArchive archive;
  nedo::Status status = load_archive(path, archive);
  nedo::NetworkWeights weights;
  if (status.ok()) {
    status = weights.load(archive);
  }
  if (!status.ok()) {
    return failure(status);
  }
  Dictionary result;
  result["ok"] = true;
  result["error"] = String();
  result["parameters"] = static_cast<int64_t>(weights.parameter_count());
  result["width"] = weights.width;
  result["depth"] = static_cast<int64_t>(weights.blocks.size());
  return result;
}

Dictionary NedoDiagnostics::benchmark_network(const String &weights_path, int grid_size, int iterations,
                                              bool threaded) {
  if (grid_size < 2 || grid_size > 1024 || iterations < 1) {
    return failure(nedo::Status::error("grid_size must be in [2, 1024] and iterations >= 1"));
  }
  nedo::TensorArchive archive;
  nedo::NetworkWeights weights;
  nedo::Status status = load_archive(weights_path, archive);
  if (status.ok()) {
    status = weights.load(archive);
  }
  nedo::ClothModel model;
  if (status.ok()) {
    status = make_grid(grid_size, model);
  }
  if (!status.ok()) {
    return failure(status);
  }

  const size_t n = model.vertex_count();
  const nedo::MeshGraph graph = nedo::MeshGraph::from_edges(model.edges, n);
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  std::vector<nedo::Vec3> gradient(n);
  for (auto &g : gradient) {
    g = {normal(rng), normal(rng), normal(rng)};
  }
  nedo::History history = nedo::History::zeros(n, weights.initial_scale);
  nedo::LearnedOptimizer optimizer(weights);
  std::vector<nedo::Vec3> update;

  const nedo::Parallel parallel = threaded ? make_worker_pool_parallel() : nedo::Parallel();
  const auto start = Clock::now();
  for (int it = 0; it < iterations; ++it) {
    nedo::History next;
    optimizer.forward(gradient, history, model.pinned, graph, update, next, parallel);
    history = std::move(next);
  }
  const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count() / iterations;

  Dictionary result;
  result["ok"] = true;
  result["error"] = String();
  result["vertices"] = static_cast<int64_t>(n);
  result["edges"] = static_cast<int64_t>(model.edges.size());
  result["ms_per_iteration"] = ms;
  result["us_per_vertex"] = 1000.0 * ms / static_cast<double>(n);
  return result;
}

Dictionary NedoDiagnostics::benchmark_cloth_gradient(int grid_size, int iterations) {
  if (grid_size < 2 || grid_size > 1024 || iterations < 1) {
    return failure(nedo::Status::error("grid_size must be in [2, 1024] and iterations >= 1"));
  }
  nedo::ClothModel model;
  const nedo::Status status = make_grid(grid_size, model);
  if (!status.ok()) {
    return failure(status);
  }
  const nedo::PhysicsParams params;
  std::vector<nedo::Vec3> x = model.rest;
  std::mt19937 rng(11);
  std::normal_distribution<float> normal(0.0F, 0.002F);
  for (auto &p : x) {
    p += nedo::Vec3(normal(rng), normal(rng), normal(rng));
  }
  std::vector<nedo::Vec3> gradient;
  const auto start = Clock::now();
  for (int it = 0; it < iterations; ++it) {
    nedo::cloth_gradient(model, params, x, model.rest, model.rest, nullptr, gradient);
  }
  const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count() / iterations;

  Dictionary result;
  result["ok"] = true;
  result["error"] = String();
  result["vertices"] = static_cast<int64_t>(model.vertex_count());
  result["faces"] = static_cast<int64_t>(model.faces.size());
  result["ms_per_gradient"] = ms;
  return result;
}

} // namespace godot
