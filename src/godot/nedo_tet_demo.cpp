#include "nedo_tet_demo.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>
#include <vector>

#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/packed_vector3_array.hpp>

#include "cloth_solver.h"
#include "colliders.h"
#include "godot_parallel.h"
#include "tet_meshes.h"
#include "tet_model.h"
#include "weights_cache.h"

namespace godot {

namespace {

constexpr const char *kWeights = "res://addons/nedogodot/weights/nedo_2026-12-05.nedow";
constexpr double kPi = 3.14159265358979323846;

// Rotation about a coordinate axis (upstream trimesh rotation_matrix applied as vertices @ R^T).
nedo::Vec3 rotate(const nedo::Vec3 &p, int axis, double degrees) {
  const double c = std::cos(degrees * kPi / 180.0);
  const double s = std::sin(degrees * kPi / 180.0);
  const double x = p.x;
  const double y = p.y;
  const double z = p.z;
  switch (axis) {
  case 0:
    return {static_cast<float>(x), static_cast<float>(c * y - s * z), static_cast<float>(s * y + c * z)};
  case 1:
    return {static_cast<float>(c * x + s * z), static_cast<float>(y), static_cast<float>(-s * x + c * z)};
  default:
    return {static_cast<float>(c * x - s * y), static_cast<float>(s * x + c * y), static_cast<float>(z)};
  }
}

} // namespace

struct NedoTetDemo::State {
  String scene;
  String description;
  std::shared_ptr<const nedo::NetworkWeights> weights;
  nedo::ClothModel model;
  nedo::TetMaterial material;
  std::unique_ptr<nedo::ClothSolver> solver;
  std::vector<nedo::Vec3> pin_targets;
  std::vector<nedo::Collider> colliders;
  std::vector<float> vertex_band; // -1: no bands
  int steps_per_frame = 1;
  double time = 0.0;
  // hanging: bottom vertices and the analytic stretch
  std::vector<int32_t> bottom;
  double analytic_stretch = 0.0;
};

NedoTetDemo::NedoTetDemo() = default;
NedoTetDemo::~NedoTetDemo() = default;

void NedoTetDemo::_bind_methods() {
  ClassDB::bind_method(D_METHOD("setup", "scene", "resolution", "young_modulus"), &NedoTetDemo::setup, DEFVAL(8),
                       DEFVAL(0.0));
  ClassDB::bind_method(D_METHOD("step", "steps"), &NedoTetDemo::step);
  ClassDB::bind_method(D_METHOD("get_faces"), &NedoTetDemo::get_faces);
  ClassDB::bind_method(D_METHOD("get_colors"), &NedoTetDemo::get_colors);
  ClassDB::bind_method(D_METHOD("get_info"), &NedoTetDemo::get_info);
  ClassDB::bind_method(D_METHOD("get_last_error"), &NedoTetDemo::get_last_error);
}

bool NedoTetDemo::setup(const String &scene, int resolution, double young_modulus) {
  state_.reset();
  if (resolution < 2 || resolution > 32) {
    last_error_ = "resolution must be in [2, 32]";
    return false;
  }
  auto st = std::make_unique<State>();
  st->scene = scene;
  String error;
  st->weights = load_weights_cached(kWeights, error);
  if (!st->weights) {
    last_error_ = error;
    return false;
  }

  nedo::TetMesh mesh;
  std::vector<nedo::Vec3> start;
  std::vector<uint8_t> pinned;
  nedo::TetOverrides overrides;
  nedo::PhysicsParams physics;
  nedo::SolverConfig config;
  nedo::TetMaterial &material = st->material;
  nedo::Status status;

  if (scene == "beam_stiffness" || scene == "beam_mass") {
    // upstream examples/scenes.py _layered_beam_scene with configs/beam-*-ratio.yaml
    const bool mass = scene == "beam_mass";
    constexpr int nx = 16;
    constexpr float cell = 0.025F;
    constexpr int bands = 8;
    status = nedo::make_tet_box(nx, 2, 2, cell, mesh);
    if (!status.ok()) {
      last_error_ = String::utf8(status.message().c_str());
      return false;
    }
    material.density = 1000.0F;
    material.young_modulus = mass ? 1.0e5F : 1.0e4F;
    material.poisson_ratio = 0.3F;
    material.lame_shift = false;
    const double band_length = nx * cell / bands;
    std::vector<int> tet_band(mesh.tets.size());
    for (size_t t = 0; t < mesh.tets.size(); ++t) {
      double x = 0.0;
      for (const int32_t v : mesh.tets[t]) {
        x += mesh.vertices[static_cast<size_t>(v)].x / 4.0;
      }
      tet_band[t] = static_cast<int>(std::floor(x / band_length)) % 2;
    }
    if (mass) {
      for (const int b : tet_band) {
        overrides.density.push_back(b == 0 ? 10.0F : 1000.0F);
      }
    } else {
      for (const int b : tet_band) {
        overrides.stiffness_scale.push_back(b == 0 ? 1.0F : 100.0F); // 10 kPa and 1 MPa bands
      }
    }
    pinned.assign(mesh.vertices.size(), 0);
    st->vertex_band.resize(mesh.vertices.size());
    for (size_t v = 0; v < mesh.vertices.size(); ++v) {
      pinned[v] = mesh.vertices[v].x < 1e-8F ? 1 : 0;
      st->vertex_band[v] = static_cast<float>(static_cast<int>(std::floor(mesh.vertices[v].x / band_length)) % 2);
      if (mass) { // vertical: x <-> y, hanging downwards
        mesh.vertices[v] = {mesh.vertices[v].y, -mesh.vertices[v].x, mesh.vertices[v].z};
      }
    }
    physics.dt = 1.0F / 120.0F;
    physics.body_contact_stiffness = 0.0F;
    physics.cloth_contact_stiffness = 0.0F;
    config.iterations = 15;
    config.self_collision = false;
    config.damping_rate = 8.0F;
    st->description = mass ? "upstream beam-mass-ratio: a beam hanging from its top end, bands of 10 and 1000 kg/m^3"
                           : "upstream beam-stiffness-ratio: a cantilever, bands of 10 kPa and 1 MPa";
  } else if (scene == "ball_drop" || scene == "flat_recover" || scene == "jitter_recover") {
    const bool drop = scene == "ball_drop";
    const float radius = drop ? 0.15F : 0.1F;
    status = nedo::make_tet_ball(radius, resolution, mesh);
    if (!status.ok()) {
      last_error_ = String::utf8(status.message().c_str());
      return false;
    }
    material.density = 1000.0F;
    if (drop) {
      // upstream configs/squishy-ball.yaml
      material.young_modulus = 1.0e5F;
      material.poisson_ratio = 0.4F;
      material.lame_shift = true;
      float lowest = 1e30F;
      for (nedo::Vec3 &p : mesh.vertices) {
        p = rotate(rotate(p, 0, 20.0), 2, 35.0);
        lowest = std::min(lowest, p.y);
      }
      for (nedo::Vec3 &p : mesh.vertices) {
        p.y += 0.5F - lowest;
      }
      physics.dt = 1.0F / 300.0F;
      config.iterations = 15;
      config.self_collision = true;
      config.reuse_contacts = true;
      config.dat.query_radius = 0.005F;
      config.dat.gamma = 0.85F;
      config.rest_exclusion_radius = 0.0025F;
      nedo::Collider ground;
      ground.shape = nedo::ColliderShape::Plane;
      st->colliders.push_back(ground);
      st->description = "upstream squishy-ball: a 30 cm ball dropped from 50 cm onto the ground";
    } else {
      // upstream configs/teapot-*.yaml (no gravity, damped, 5 iterations, no DAT)
      material.young_modulus = 1.0e4F;
      material.poisson_ratio = 0.3F;
      material.lame_shift = false;
      for (nedo::Vec3 &p : mesh.vertices) {
        p.y += 0.15F;
      }
      start = mesh.vertices;
      if (scene == "flat_recover") {
        for (nedo::Vec3 &p : start) {
          p.y = 0.15F;
        }
        st->description = "upstream teapot-flat: a ball flattened to zero volume recovers (no gravity)";
      } else {
        std::mt19937 rng(3);
        std::uniform_real_distribution<float> unit(-1.0F, 1.0F);
        for (nedo::Vec3 &p : start) {
          p += nedo::Vec3(unit(rng), unit(rng), unit(rng)) * (0.4F * radius); // inverts many tets
        }
        st->description = "a ball with every vertex jittered by up to 40% of its radius recovers (no gravity)";
      }
      physics.dt = 1.0F / 120.0F;
      physics.gravity = 0.0F;
      physics.body_contact_stiffness = 0.0F;
      physics.cloth_contact_stiffness = 0.0F;
      config.iterations = 5;
      config.self_collision = false;
      config.damping_rate = 8.0F;
    }
  } else if (scene == "hanging") {
    status = nedo::make_tet_box(2, 8, 2, 0.025F, mesh);
    if (!status.ok()) {
      last_error_ = String::utf8(status.message().c_str());
      return false;
    }
    material.young_modulus = 2.0e4F;
    material.poisson_ratio = 0.3F;
    material.lame_shift = true;
    pinned.assign(mesh.vertices.size(), 0);
    for (size_t v = 0; v < mesh.vertices.size(); ++v) {
      if (mesh.vertices[v].y > 0.2F - 1e-6F) {
        pinned[v] = 1;
      }
      if (mesh.vertices[v].y == 0.0F) {
        st->bottom.push_back(static_cast<int32_t>(v));
      }
    }
    physics.dt = 1.0F / 120.0F;
    physics.body_contact_stiffness = 0.0F;
    physics.cloth_contact_stiffness = 0.0F;
    config.iterations = 15;
    config.self_collision = false;
    config.damping_rate = 8.0F;
    st->description = "a 20 cm column pinned at the top stretches under its own weight";
  } else {
    last_error_ = "unknown scene \"" + scene + "\"";
    return false;
  }

  if (young_modulus > 0.0) {
    material.young_modulus = static_cast<float>(young_modulus);
  }
  status = nedo::build_tet_model(mesh.vertices, mesh.tets, pinned, material, st->model, overrides);
  if (!status.ok()) {
    last_error_ = String::utf8(status.message().c_str());
    return false;
  }
  if (scene == "hanging") {
    double mu = 0.0;
    double lambda = 0.0;
    material.lame(mu, lambda);
    const double l = lambda - mu;
    const double young = mu * (3.0 * l + 2.0 * mu) / (l + mu);
    st->analytic_stretch = static_cast<double>(material.density) * 9.81 * 0.2 * 0.2 / (2.0 * young);
  }
  for (size_t v = 0; v < st->model.pinned.size(); ++v) {
    if (st->model.pinned[v] != 0) {
      st->pin_targets.push_back(mesh.vertices[v]);
    }
  }
  st->solver = std::make_unique<nedo::ClothSolver>(st->model, *st->weights, physics, config);
  st->solver->set_parallel(make_worker_pool_parallel(32));
  if (!start.empty()) {
    st->solver->reset(start, std::vector<nedo::Vec3>(start.size()));
  }
  st->steps_per_frame = std::max(1, static_cast<int>(std::lround(1.0 / (60.0 * physics.dt))));
  state_ = std::move(st);
  last_error_ = String();
  return true;
}

Dictionary NedoTetDemo::step(int steps) {
  Dictionary out;
  if (!state_) {
    return out;
  }
  State &st = *state_;
  nedo::StepControl control;
  control.pin_targets = st.pin_targets.empty() ? nullptr : &st.pin_targets;
  control.colliders = st.colliders.empty() ? nullptr : &st.colliders;
  int detections = 0;
  size_t truncated = 0;
  nedo::StepStats stats;
  const auto start = std::chrono::steady_clock::now();
  for (int s = 0; s < steps; ++s) {
    stats = st.solver->step(control);
    detections += stats.detections;
    truncated += stats.truncated_vertices;
    st.time += st.solver->physics().dt;
  }
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

  const std::vector<nedo::Vec3> &x = st.solver->positions();
  const nedo::ClothModel &model = st.model;
  std::vector<nedo::Vec3> normals(x.size());
  for (const auto &f : model.faces) {
    const nedo::Vec3 &a = x[static_cast<size_t>(f[0])];
    const nedo::Vec3 n = cross(x[static_cast<size_t>(f[1])] - a, x[static_cast<size_t>(f[2])] - a);
    for (const int32_t v : f) {
      normals[static_cast<size_t>(v)] += n;
    }
  }
  PackedVector3Array positions;
  PackedVector3Array normals_out;
  positions.resize(static_cast<int64_t>(x.size()));
  normals_out.resize(static_cast<int64_t>(x.size()));
  for (size_t v = 0; v < x.size(); ++v) {
    positions.set(static_cast<int64_t>(v), Vector3(x[v].x, x[v].y, x[v].z));
    const float len = length(normals[v]);
    const nedo::Vec3 n = len > 0.0F ? normals[v] / len : nedo::Vec3{0, 1, 0};
    normals_out.set(static_cast<int64_t>(v), Vector3(n.x, n.y, n.z));
  }
  int inverted = 0;
  double min_ratio = 1e30;
  for (size_t t = 0; t < model.tets.size(); ++t) {
    const auto &tet = model.tets[t];
    const nedo::Vec3d a(x[static_cast<size_t>(tet[0])]);
    const double volume =
        dot(nedo::Vec3d(x[static_cast<size_t>(tet[1])]) - a,
            cross(nedo::Vec3d(x[static_cast<size_t>(tet[2])]) - a, nedo::Vec3d(x[static_cast<size_t>(tet[3])]) - a)) /
        6.0;
    inverted += volume < 0.0 ? 1 : 0;
    min_ratio = std::min(min_ratio, volume / static_cast<double>(model.tet_volume[t]));
  }
  double max_speed = 0.0;
  for (const nedo::Vec3 &v : st.solver->velocity()) {
    max_speed = std::max(max_speed, static_cast<double>(length(v)));
  }
  out["positions"] = positions;
  out["normals"] = normals_out;
  out["time"] = st.time;
  out["step_ms"] = steps > 0 ? ms / steps : 0.0;
  out["detections"] = detections;
  out["vt_pairs"] = static_cast<int64_t>(stats.vt_pairs);
  out["ee_pairs"] = static_cast<int64_t>(stats.ee_pairs);
  out["truncated"] = static_cast<int64_t>(truncated);
  out["intersections"] = static_cast<int64_t>(nedo::count_intersections(x, model.faces, model.edges));
  out["inverted"] = inverted;
  out["min_volume_ratio"] = min_ratio;
  out["max_speed"] = max_speed;
  if (!st.bottom.empty()) {
    double stretch = 0.0;
    for (const int32_t v : st.bottom) {
      stretch += static_cast<double>(model.rest[static_cast<size_t>(v)].y - x[static_cast<size_t>(v)].y);
    }
    out["stretch_mm"] = 1000.0 * stretch / static_cast<double>(st.bottom.size());
    out["analytic_mm"] = 1000.0 * st.analytic_stretch;
  }
  return out;
}

PackedInt32Array NedoTetDemo::get_faces() const {
  PackedInt32Array out;
  if (!state_) {
    return out;
  }
  for (const auto &f : state_->model.faces) {
    out.push_back(f[0]); // outward counter-clockwise -> Godot's clockwise front face
    out.push_back(f[2]);
    out.push_back(f[1]);
  }
  return out;
}

PackedColorArray NedoTetDemo::get_colors() const {
  PackedColorArray out;
  if (!state_) {
    return out;
  }
  const size_t n = state_->model.vertex_count();
  for (size_t v = 0; v < n; ++v) {
    if (state_->vertex_band.empty()) {
      out.push_back(Color(0.95F, 0.6F, 0.35F));
    } else {
      out.push_back(state_->vertex_band[v] > 0.5F ? Color(0.75F, 0.2F, 0.2F) : Color(0.95F, 0.85F, 0.5F));
    }
  }
  return out;
}

Dictionary NedoTetDemo::get_info() const {
  Dictionary out;
  if (!state_) {
    return out;
  }
  const State &st = *state_;
  size_t surface = 0;
  std::vector<uint8_t> on_surface(st.model.vertex_count(), 0);
  for (const auto &f : st.model.faces) {
    for (const int32_t v : f) {
      on_surface[static_cast<size_t>(v)] = 1;
    }
  }
  surface = static_cast<size_t>(std::count(on_surface.begin(), on_surface.end(), 1));
  nedo::ClothSolver &solver = *st.solver;
  out["scene"] = st.scene;
  out["description"] = st.description;
  out["vertices"] = static_cast<int64_t>(st.model.vertex_count());
  out["surface_vertices"] = static_cast<int64_t>(surface);
  out["tets"] = static_cast<int64_t>(st.model.tets.size());
  out["dt"] = solver.physics().dt;
  out["iterations"] = solver.config().iterations;
  out["steps_per_frame"] = st.steps_per_frame;
  out["dat"] = solver.config().self_collision;
  out["young_modulus"] = st.material.young_modulus;
  out["poisson_ratio"] = st.material.poisson_ratio;
  out["lame_shift"] = st.material.lame_shift;
  return out;
}

} // namespace godot
