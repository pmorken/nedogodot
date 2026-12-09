#include "nedo_diagnostics.h"

#include <algorithm>
#include <chrono>
#include <random>

#include <godot_cpp/classes/file_access.hpp>
#include <godot_cpp/core/class_db.hpp>

#include "cloth_energy.h"
#include "cloth_model.h"
#include "godot_parallel.h"
#include "mesh_builders.h"
#include "network.h"
#include "tensor_archive.h"
#include "tet_meshes.h"
#include "tet_model.h"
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
  return nedo::make_grid_cloth(n, 1.0F, nedo::ClothMaterial{}, model);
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
  ClassDB::bind_static_method("NedoDiagnostics",
                              D_METHOD("make_tet_mesh", "shape", "resolution", "size", "young_modulus", "poisson_ratio",
                                       "lame_shift", "squash"),
                              &NedoDiagnostics::make_tet_mesh, DEFVAL(1.0e5), DEFVAL(0.4), DEFVAL(true), DEFVAL(0.0));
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

Dictionary NedoDiagnostics::make_tet_mesh(const String &shape, int resolution, double size, double young_modulus,
                                          double poisson_ratio, bool lame_shift, double squash) {
  if (resolution < 1 || resolution > 64 || !(size > 0.0) || !(squash >= 0.0 && squash <= 0.9)) {
    return failure(nedo::Status::error("resolution must be in [1, 64], size positive and squash in [0, 0.9]"));
  }
  nedo::TetMesh mesh;
  nedo::Status status;
  if (shape == "box") {
    status = nedo::make_tet_box(resolution, resolution, resolution, static_cast<float>(size / resolution), mesh);
    for (nedo::Vec3 &v : mesh.vertices) { // centre it
      v -= nedo::Vec3(static_cast<float>(size / 2.0));
    }
  } else if (shape == "ball") {
    status = nedo::make_tet_ball(static_cast<float>(size / 2.0), resolution, mesh);
  } else {
    status = nedo::Status::error("shape must be \"box\" or \"ball\"");
  }
  if (!status.ok()) {
    return failure(status);
  }
  nedo::TetMaterial material;
  material.young_modulus = static_cast<float>(young_modulus);
  material.poisson_ratio = static_cast<float>(poisson_ratio);
  material.lame_shift = lame_shift;
  nedo::ClothModel model;
  status = nedo::build_tet_model(mesh.vertices, mesh.tets, {}, material, model);
  if (!status.ok()) {
    return failure(status);
  }

  float lowest = mesh.vertices.front().y;
  for (const nedo::Vec3 &v : mesh.vertices) {
    lowest = std::min(lowest, v.y);
  }
  std::vector<nedo::Vec3d> squashed;
  squashed.reserve(mesh.vertices.size());
  for (const nedo::Vec3 &v : mesh.vertices) {
    squashed.emplace_back(v.x, lowest + (v.y - lowest) * (1.0 - squash), v.z);
  }
  nedo::PhysicsParams params;
  params.gravity = 0.0F;
  const nedo::EnergyTerms terms = nedo::cloth_energy(model, params, squashed, squashed, squashed, nullptr);
  std::vector<nedo::Vec3d> gradient;
  nedo::cloth_gradient(model, params, squashed, squashed, squashed, nullptr, gradient);
  double max_force = 0.0;
  for (const nedo::Vec3d &g : gradient) {
    max_force = std::max(max_force, nedo::length(g));
  }

  Dictionary result;
  result["ok"] = true;
  result["error"] = String();
  PackedVector3Array vertices;
  PackedVector3Array squashed_out;
  for (size_t v = 0; v < mesh.vertices.size(); ++v) {
    vertices.push_back(Vector3(mesh.vertices[v].x, mesh.vertices[v].y, mesh.vertices[v].z));
    squashed_out.push_back(Vector3(static_cast<float>(squashed[v].x), static_cast<float>(squashed[v].y),
                                   static_cast<float>(squashed[v].z)));
  }
  PackedInt32Array tets;
  for (const auto &t : model.tets) {
    for (const int32_t v : t) {
      tets.push_back(v);
    }
  }
  PackedInt32Array faces;
  std::vector<uint8_t> on_surface(model.vertex_count(), 0);
  for (const auto &f : model.faces) {
    for (const int32_t v : f) {
      faces.push_back(v);
      on_surface[static_cast<size_t>(v)] = 1;
    }
  }
  double volume = 0.0;
  double mass = 0.0;
  for (const float v : model.tet_volume) {
    volume += v;
  }
  for (const float m : model.vertex_mass) {
    mass += m;
  }
  result["vertices"] = vertices;
  result["tets"] = tets;
  result["faces"] = faces;
  result["surface_vertices"] = static_cast<int64_t>(std::count(on_surface.begin(), on_surface.end(), 1));
  result["surface_edges"] = static_cast<int64_t>(model.edges.size());
  result["graph_edges"] = static_cast<int64_t>(model.graph_edges.size());
  result["volume"] = volume;
  result["min_tet_volume"] = *std::min_element(model.tet_volume.begin(), model.tet_volume.end());
  result["max_tet_volume"] = *std::max_element(model.tet_volume.begin(), model.tet_volume.end());
  result["mass"] = mass;
  result["mu"] = model.tet_mu;
  result["lambda"] = model.tet_lambda;
  result["squashed"] = squashed_out;
  result["energy"] = terms[nedo::kTetElasticity];
  result["max_force"] = max_force;
  return result;
}

} // namespace godot
