#include "cloth_solver.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace nedo {

namespace {

constexpr int kMaxInitialProjections = 8; // upstream Solver.prepare

} // namespace

float max_log_scale(const SolverConfig &config) {
  if (!config.self_collision) {
    return std::numeric_limits<float>::infinity();
  }
  // Upstream computes this in double (math.log) and hands it to float32 kernels.
  return static_cast<float>(
      std::log(0.5 * static_cast<double>(config.dat.gamma) * static_cast<double>(config.dat.query_radius)));
}

std::vector<int32_t> contact_query_vertices(const ClothModel &model) {
  std::vector<int32_t> out;
  if (!model.is_volumetric()) {
    return out;
  }
  std::vector<uint8_t> on_surface(model.vertex_count(), 0);
  for (const auto &f : model.faces) {
    for (const int32_t v : f) {
      on_surface[static_cast<size_t>(v)] = 1;
    }
  }
  for (size_t v = 0; v < on_surface.size(); ++v) {
    if (on_surface[v] != 0) {
      out.push_back(static_cast<int32_t>(v));
    }
  }
  return out;
}

ContactFilter build_contact_filter(const ClothModel &model, const SolverConfig &config, const PhysicsParams &physics) {
  ContactFilter filter = ContactFilter::build(model.faces, model.edges, model.vertex_count(), config.filter_rings);
  if (model.is_volumetric() && config.rest_exclusion_radius > 0.0F) {
    const std::vector<int32_t> queries = contact_query_vertices(model);
    // Several bodies: detect at rest with the bodies moved apart, so only pairs within a body are
    // excluded (bodies that touch at rest still collide).
    std::vector<Vec3> apart;
    if (!model.component.empty()) {
      Vec3 lo = model.rest.front();
      Vec3 hi = lo;
      for (const Vec3 &p : model.rest) {
        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
        hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
      }
      const float spacing = (hi.x - lo.x) + 4.0F * config.rest_exclusion_radius + 1.0F;
      apart = model.rest;
      for (size_t v = 0; v < apart.size(); ++v) {
        apart[v].x += spacing * static_cast<float>(model.component[v]);
      }
    }
    DetectionInput in;
    in.positions = apart.empty() ? &model.rest : &apart;
    in.faces = &model.faces;
    in.edges = &model.edges;
    in.filter = &filter;
    in.query_vertices = &queries;
    in.radius = config.rest_exclusion_radius;
    in.edge_epsilon = physics.edge_epsilon;
    ContactPairs at_rest;
    detect_contacts(in, at_rest);
    filter.exclude(at_rest);
  }
  return filter;
}

ClothSolver::ClothSolver(const ClothModel &model, const NetworkWeights &weights, PhysicsParams physics,
                         SolverConfig config)
    : model_(model), weights_(weights), physics_(physics), config_(config),
      graph_(MeshGraph::from_edges(model.network_edges(), model.vertex_count())), optimizer_(weights_),
      dat_(config.dat), filter_(build_contact_filter(model, config, physics)),
      surface_vertices_(contact_query_vertices(model)) {
  for (size_t v = 0; v < model_.pinned.size(); ++v) {
    if (model_.pinned[v] != 0) {
      pin_indices_.push_back(static_cast<int32_t>(v));
    }
  }
  detector_ = [this](const std::vector<Vec3> &positions, ContactPairs &out) {
    DetectionInput in;
    in.positions = &positions;
    in.faces = &model_.faces;
    in.edges = &model_.edges;
    in.filter = &filter_;
    in.query_vertices = contact_vertices();
    in.radius = config_.dat.query_radius;
    in.edge_epsilon = physics_.edge_epsilon;
    detect_contacts(in, out, parallel_);
  };
  reset(model_.rest, std::vector<Vec3>(model_.vertex_count()));
}

void ClothSolver::reset(const std::vector<Vec3> &positions, const std::vector<Vec3> &velocity) {
  positions_ = positions;
  velocity_ = velocity;
  previous_velocity_.clear();
  has_previous_velocity_ = false;
  has_history_ = false;
  has_snapshot_ = false;
}

SolverState ClothSolver::state() const {
  SolverState s;
  s.positions = positions_;
  s.velocity = velocity_;
  if (has_previous_velocity_) {
    s.previous_velocity = previous_velocity_;
  }
  if (has_history_) {
    s.history = history_;
  }
  if (has_snapshot_) {
    s.snapshot_reference = snapshot_.reference;
  }
  return s;
}

void ClothSolver::set_state(const SolverState &state) {
  positions_ = state.positions;
  velocity_ = state.velocity;
  has_previous_velocity_ = !state.previous_velocity.empty();
  previous_velocity_ = state.previous_velocity;
  has_history_ = !state.history.last_gradient.empty();
  history_ = state.history;
  has_snapshot_ = false;
  if (!state.snapshot_reference.empty()) {
    take_snapshot(state.snapshot_reference);
  }
}

void ClothSolver::take_snapshot(const std::vector<Vec3> &positions) {
  snapshot_.reference = positions;
  detector_(positions, snapshot_.pairs);
  has_snapshot_ = true;
  ++stats_.detections;
}

void ClothSolver::truncate(const std::vector<Vec3> &proposed, const std::vector<Vec3> &current,
                           std::vector<Vec3> &out) {
  const DatResult result = dat_.project(model_, snapshot_, proposed, current, out);
  stats_.truncated_vertices += result.truncated_vertices;
  if (result.needs_refresh) {
    take_snapshot(out);
  }
}

void ClothSolver::apply_pins(std::vector<Vec3> &x, const StepControl &control) const {
  if (pin_indices_.empty() || control.pin_targets == nullptr) {
    return;
  }
  for (size_t p = 0; p < pin_indices_.size(); ++p) {
    x[static_cast<size_t>(pin_indices_[p])] = (*control.pin_targets)[p];
  }
}

StepStats ClothSolver::step(const StepControl &control) {
  stats_ = StepStats{};
  dat_ = Dat(config_.dat);
  const size_t n = positions_.size();
  const float dt = physics_.dt;

  // --- prepare ---------------------------------------------------------------------------------
  const BodyPlanes *body = control.body;
  if (control.colliders != nullptr && !control.colliders->empty()) {
    build_body_planes(*control.colliders, positions_, collider_planes_);
    body = &collider_planes_;
  }
  if (!has_previous_velocity_) {
    previous_velocity_ = velocity_;
    has_previous_velocity_ = true;
  }
  PredictParams predict_params;
  predict_params.dt = dt;
  predict_params.velocity_scale = dt * (config_.damping_rate != 0.0F ? std::exp(-config_.damping_rate * dt) : 1.0F);
  predict_params.gravity_step = physics_.gravity * (dt * dt);
  predict_params.initialization = config_.initialization;
  const bool separate_target = has_separate_target(predict_params);
  std::vector<Vec3> inertial;
  std::vector<Vec3> target;
  predict(predict_params, positions_, velocity_, previous_velocity_, pin_indices_, control.pin_targets, inertial,
          target);

  std::vector<Vec3> candidate;
  if (config_.self_collision) {
    if (!config_.reuse_contacts || !has_snapshot_) {
      take_snapshot(positions_);
    }
    if (separate_target) {
      candidate = positions_;
      std::vector<Vec3> projected;
      for (int attempt = 0; attempt < kMaxInitialProjections; ++attempt) {
        const DatResult result = dat_.project(model_, snapshot_, target, candidate, projected);
        stats_.truncated_vertices += result.truncated_vertices;
        candidate.swap(projected);
        if (!result.needs_refresh) {
          break;
        }
        take_snapshot(candidate);
      }
    } else {
      truncate(inertial, positions_, candidate);
    }
  } else {
    candidate = separate_target ? target : inertial;
  }
  if (!has_history_) {
    history_ = History::zeros(n, weights_.initial_scale);
    has_history_ = true;
  }

  // --- iterate ---------------------------------------------------------------------------------
  const ContactPairs *pairs = config_.self_collision ? &snapshot_.pairs : nullptr;
  std::vector<Vec3> gradient;
  std::vector<Vec3> update;
  std::vector<Vec3> proposal(n);
  std::vector<Vec3> projected;
  History next;
  for (int it = 0; it < config_.iterations; ++it) {
    cloth_gradient(model_, physics_, candidate, inertial, positions_, body, gradient, pairs, control.attachments);
    optimizer_.forward(gradient, history_, model_.pinned, graph_, update, next, parallel_);
    for (size_t i = 0; i < n; ++i) {
      proposal[i] = candidate[i] + update[i];
    }
    apply_pins(proposal, control);
    if (config_.self_collision) {
      truncate(proposal, candidate, projected);
    } else {
      projected = proposal;
    }
    // History keeps the network's raw gradient and log scale, but the *applied* update.
    for (size_t i = 0; i < n; ++i) {
      next.last_update[i] = projected[i] - candidate[i];
    }
    const float cap = max_log_scale(config_);
    for (int k = 0; k < 3; ++k) {
      next.log_scale[k] = std::min(next.log_scale[k], cap);
    }
    history_ = next;
    candidate.swap(projected);
    pairs = config_.self_collision ? &snapshot_.pairs : nullptr; // snapshot may have been refreshed
  }

  // --- finish ----------------------------------------------------------------------------------
  previous_velocity_ = velocity_;
  for (size_t i = 0; i < n; ++i) {
    velocity_[i] = (candidate[i] - positions_[i]) / dt;
  }
  positions_.swap(candidate);
  if (!config_.reuse_contacts) {
    has_snapshot_ = false;
  }
  stats_.iterations = config_.iterations;
  stats_.vt_pairs = snapshot_.pairs.vt_count();
  stats_.ee_pairs = snapshot_.pairs.ee_count();
  return stats_;
}

} // namespace nedo
