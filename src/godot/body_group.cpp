#include "body_group.h"

#include <algorithm>
#include <chrono>
#include <cmath>

#include <godot_cpp/classes/box_shape3d.hpp>
#include <godot_cpp/classes/capsule_shape3d.hpp>
#include <godot_cpp/classes/collision_object3d.hpp>
#include <godot_cpp/classes/collision_shape3d.hpp>
#include <godot_cpp/classes/concave_polygon_shape3d.hpp>
#include <godot_cpp/classes/convex_polygon_shape3d.hpp>
#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/scene_tree.hpp>
#include <godot_cpp/classes/sphere_shape3d.hpp>
#include <godot_cpp/classes/window.hpp>
#include <godot_cpp/classes/world3d.hpp>
#include <godot_cpp/classes/world_boundary_shape3d.hpp>
#include <godot_cpp/variant/utility_functions.hpp>

#include "collider_mesh.h"
#include "godot_convert.h"
#include "godot_parallel.h"
#include "gpu_cloth_backend.h"
#include "nedo_deformable_3d.h"
#include "tet_model.h"

namespace godot {

namespace {

using Clock = std::chrono::steady_clock;

std::vector<std::weak_ptr<BodyGroup>> &registry() {
  static std::vector<std::weak_ptr<BodyGroup>> groups;
  return groups;
}

// A vertex farther than this outside a mesh collider's bounds gets no contact for the step (it would
// have to move over 30 m/s to reach the surface within a 1/300 s step).
constexpr float kMeshCullDistance = 0.1F;
// Colliders farther than this from the group's (late) bounds are left out of the tick.
constexpr float kNearMargin = 0.5F;

// Mesh parts per shape, rebuilt when the shape's data changes (compared by a fingerprint).
struct MeshCacheEntry {
  uint64_t fingerprint = 0;
  std::vector<std::shared_ptr<const nedo::ColliderMesh>> parts;
};
std::unordered_map<uint64_t, MeshCacheEntry> &mesh_cache() {
  static std::unordered_map<uint64_t, MeshCacheEntry> cache;
  return cache;
}

uint64_t fingerprint(const PackedVector3Array &points) {
  uint64_t hash = 1469598103934665603ULL; // FNV-1a over the bytes
  const auto *bytes = reinterpret_cast<const uint8_t *>(points.ptr());
  const size_t count = static_cast<size_t>(points.size()) * sizeof(Vector3);
  for (size_t i = 0; i < count; ++i) {
    hash = (hash ^ bytes[i]) * 1099511628211ULL;
  }
  return hash ^ static_cast<uint64_t>(points.size());
}

std::vector<nedo::Vec3> to_nedo_points(const PackedVector3Array &points) {
  std::vector<nedo::Vec3> out;
  out.reserve(static_cast<size_t>(points.size()));
  for (const Vector3 &p : points) {
    out.push_back(to_nedo(p));
  }
  return out;
}

// The mesh parts of a concave or convex polygon shape (cached per shape); empty if it has none.
const std::vector<std::shared_ptr<const nedo::ColliderMesh>> &mesh_parts(const Ref<Shape3D> &shape) {
  static const std::vector<std::shared_ptr<const nedo::ColliderMesh>> kNone;
  const auto *concave = Object::cast_to<ConcavePolygonShape3D>(shape.ptr());
  const auto *convex = Object::cast_to<ConvexPolygonShape3D>(shape.ptr());
  if (concave == nullptr && convex == nullptr) {
    return kNone;
  }
  const PackedVector3Array data = concave != nullptr ? concave->get_faces() : convex->get_points();
  const uint64_t print = fingerprint(data);
  MeshCacheEntry &entry = mesh_cache()[shape->get_instance_id()];
  if (entry.fingerprint == print && !entry.parts.empty()) {
    return entry.parts;
  }
  entry.fingerprint = print;
  entry.parts.clear();
  std::vector<nedo::ColliderMesh> parts;
  nedo::Status status;
  if (concave != nullptr) {
    // Godot winds front faces clockwise; the core expects them counter-clockwise (outward normals
    // by the right-hand rule, as upstream's meshes).
    std::vector<nedo::Vec3> corners = to_nedo_points(data);
    for (size_t t = 0; t + 2 < corners.size(); t += 3) {
      std::swap(corners[t + 1], corners[t + 2]);
    }
    status = nedo::collider_meshes_from_triangles(corners, parts);
  } else {
    std::vector<nedo::Vec3> vertices;
    std::vector<std::array<int32_t, 3>> faces;
    status = nedo::convex_hull(to_nedo_points(data), vertices, faces);
    if (status.ok()) {
      parts.emplace_back();
      status = nedo::ColliderMesh::build(vertices, faces, parts.back());
    }
  }
  if (!status.ok()) {
    UtilityFunctions::push_warning("NeDO: a collision shape is ignored: " + String::utf8(status.message().c_str()));
    return kNone;
  }
  for (nedo::ColliderMesh &part : parts) {
    entry.parts.push_back(std::make_shared<const nedo::ColliderMesh>(std::move(part)));
  }
  return entry.parts;
}

bool shape_to_collider(const Ref<Shape3D> &shape, nedo::Collider &out);

// Converts a supported Shape3D into core colliders (poses filled in by the caller): one for an
// analytic shape, one per connected part for a polygon shape.
void shape_to_colliders(const Ref<Shape3D> &shape, std::vector<nedo::Collider> &out) {
  out.clear();
  for (const auto &part : mesh_parts(shape)) {
    nedo::Collider c;
    c.shape = nedo::ColliderShape::Mesh;
    c.mesh = part;
    c.cull_distance = kMeshCullDistance;
    out.push_back(c);
  }
  if (!out.empty()) {
    return;
  }
  nedo::Collider collider;
  if (shape_to_collider(shape, collider)) {
    out.push_back(collider);
  }
}

// Converts an analytic Shape3D into a core collider (pose filled in by the caller).
bool shape_to_collider(const Ref<Shape3D> &shape, nedo::Collider &out) {
  if (const auto *sphere = Object::cast_to<SphereShape3D>(shape.ptr())) {
    out.shape = nedo::ColliderShape::Sphere;
    out.radius = static_cast<float>(sphere->get_radius());
    return true;
  }
  if (const auto *capsule = Object::cast_to<CapsuleShape3D>(shape.ptr())) {
    out.shape = nedo::ColliderShape::Capsule;
    out.radius = static_cast<float>(capsule->get_radius());
    out.half_height = std::max(0.0F, static_cast<float>(capsule->get_height()) * 0.5F - out.radius);
    return true;
  }
  if (const auto *box = Object::cast_to<BoxShape3D>(shape.ptr())) {
    out.shape = nedo::ColliderShape::Box;
    out.half_extents = to_nedo(box->get_size() * 0.5);
    return true;
  }
  if (const auto *boundary = Object::cast_to<WorldBoundaryShape3D>(shape.ptr())) {
    const Plane plane = boundary->get_plane();
    out.shape = nedo::ColliderShape::Plane;
    out.plane_normal = to_nedo(plane.normal);
    out.plane_d = static_cast<float>(plane.d);
    return true;
  }
  return false;
}

void collect_shapes(Node *node, uint32_t mask, std::vector<CollisionShape3D *> &out) {
  if (auto *shape = Object::cast_to<CollisionShape3D>(node)) {
    const auto *owner = Object::cast_to<CollisionObject3D>(shape->get_parent());
    if (owner != nullptr && (owner->get_collision_layer() & mask) != 0 && !shape->is_disabled() &&
        shape->get_shape().is_valid()) {
      out.push_back(shape);
    }
  }
  for (int64_t i = 0; i < node->get_child_count(); ++i) {
    collect_shapes(node->get_child(static_cast<int32_t>(i)), mask, out);
  }
}

bool same(const nedo::Vec3 &a, const nedo::Vec3 &b) { return a.x == b.x && a.y == b.y && a.z == b.z; }

template <typename T> void slice_into(std::vector<T> &to, const std::vector<T> &from, size_t offset, size_t count) {
  to.insert(to.end(), from.begin() + static_cast<std::ptrdiff_t>(offset),
            from.begin() + static_cast<std::ptrdiff_t>(offset + count));
}

AABB bounds_of(const std::vector<nedo::Vec3> &points) {
  if (points.empty()) {
    return {};
  }
  AABB box(to_godot(points[0]), Vector3());
  for (const nedo::Vec3 &p : points) {
    box.expand_to(to_godot(p));
  }
  return box;
}

} // namespace

// ------------------------------------------------------------------------------------------------
// Membership
// ------------------------------------------------------------------------------------------------

std::shared_ptr<BodyGroup> BodyGroup::join(NedoDeformable3D *body) {
  auto &groups = registry();
  groups.erase(std::remove_if(groups.begin(), groups.end(), [](const auto &g) { return g.expired(); }), groups.end());
  for (const auto &weak : groups) {
    std::shared_ptr<BodyGroup> group = weak.lock();
    if (group && group->accepts(body)) {
      group->members_.push_back(body);
      group->dirty_ = true;
      return group;
    }
  }
  auto group = std::make_shared<BodyGroup>();
  group->members_.push_back(body);
  groups.push_back(group);
  return group;
}

bool BodyGroup::other_group_accepts(const NedoDeformable3D *body, const BodyGroup *current) {
  for (const auto &weak : registry()) {
    std::shared_ptr<BodyGroup> group = weak.lock();
    if (group && group.get() != current && group->accepts(body)) {
      return true;
    }
  }
  return false;
}

BodyGroup::~BodyGroup() = default;

bool BodyGroup::accepts(const NedoDeformable3D *body) const {
  if (members_.empty() || !body->can_share_solver() || !body->is_inside_tree()) {
    return false;
  }
  const NedoDeformable3D *lead = members_[0];
  if (!lead->can_share_solver() || !lead->is_inside_tree() || lead->get_class() != body->get_class() ||
      lead->get_world_3d() != body->get_world_3d() || lead->backend_ != body->backend_ ||
      lead->simulating_ != body->simulating_ || lead->substeps_ != body->substeps_ ||
      lead->weights_path_ != body->weights_path_ || lead->gravity_scale_ != body->gravity_scale_ ||
      lead->external_acceleration_ != body->external_acceleration_ || lead->collision_mask_ != body->collision_mask_) {
    return false;
  }
  const nedo::PhysicsParams &p = lead->physics_;
  const nedo::PhysicsParams &q = body->physics_;
  if (p.dt != q.dt || p.gravity != q.gravity || p.body_contact_radius != q.body_contact_radius ||
      p.body_contact_stiffness != q.body_contact_stiffness || p.friction_eps != q.friction_eps ||
      p.cloth_contact_radius != q.cloth_contact_radius || p.cloth_contact_stiffness != q.cloth_contact_stiffness ||
      p.edge_epsilon != q.edge_epsilon || !same(p.external_acceleration, q.external_acceleration)) {
    return false;
  }
  const nedo::SolverConfig &c = lead->config_;
  const nedo::SolverConfig &d = body->config_;
  if (c.iterations != d.iterations || c.initialization != d.initialization || c.self_collision != d.self_collision ||
      c.reuse_contacts != d.reuse_contacts || c.dat.query_radius != d.dat.query_radius || c.dat.gamma != d.dat.gamma ||
      c.filter_rings != d.filter_rings || c.damping_rate != d.damping_rate ||
      c.rest_exclusion_radius != d.rest_exclusion_radius) {
    return false;
  }
  if (!nedo::tet_models_mergeable(lead->model_, body->model_)) {
    return false;
  }
  // Bodies that overlap now (within the query radius) would start intersecting.
  std::vector<nedo::Vec3> start = body->model_.rest;
  if (body->handover_ && body->handover_->positions.size() == start.size()) {
    start = body->handover_->positions;
  }
  const AABB box = bounds_of(start).grow(c.dat.query_radius);
  for (const NedoDeformable3D *member : members_) {
    AABB other;
    if (!member->current_world_bounds(other) || box.intersects(other)) {
      return false;
    }
  }
  return true;
}

const BodyGroup::Placed *BodyGroup::placed(const NedoDeformable3D *body) const {
  for (const Placed &p : placed_) {
    if (p.body == body) {
      return &p;
    }
  }
  return nullptr;
}

void BodyGroup::leave(NedoDeformable3D *body, std::unique_ptr<nedo::SolverState> *keep) {
  const auto it = std::find(members_.begin(), members_.end(), body);
  if (it == members_.end()) {
    return;
  }
  members_.erase(it);
  const Placed *where = placed(body);
  if (keep != nullptr && where != nullptr && (cpu_ || gpu_)) {
    const nedo::SolverState all = full_state();
    if (placed_.size() == 1) {
      *keep = std::make_unique<nedo::SolverState>(all);
    } else {
      auto state = std::make_unique<nedo::SolverState>();
      slice_into(state->positions, all.positions, where->offset, where->count);
      slice_into(state->velocity, all.velocity, where->offset, where->count);
      if (!all.previous_velocity.empty()) {
        slice_into(state->previous_velocity, all.previous_velocity, where->offset, where->count);
      }
      *keep = std::move(state);
    }
  }
  placed_.erase(std::remove_if(placed_.begin(), placed_.end(), [&](const Placed &p) { return p.body == body; }),
                placed_.end());
  dirty_ = true;
}

// ------------------------------------------------------------------------------------------------
// Building
// ------------------------------------------------------------------------------------------------

nedo::SolverState BodyGroup::full_state() const {
  if (gpu_) {
    return gpu_->solver().state();
  }
  return cpu_ ? cpu_->state() : nedo::SolverState{};
}

void BodyGroup::set_full_state(const nedo::SolverState &state) {
  if (gpu_) {
    gpu_->solver().set_state(state);
  } else if (cpu_) {
    cpu_->set_state(state);
  }
}

bool BodyGroup::merge_models(nedo::ClothModel &out, std::vector<size_t> &offsets) const {
  if (members_.size() == 1) {
    out = members_[0]->model_;
    offsets = {0};
    return true;
  }
  std::vector<const nedo::ClothModel *> parts;
  parts.reserve(members_.size());
  for (const NedoDeformable3D *member : members_) {
    parts.push_back(&member->model_);
  }
  return nedo::merge_tet_models(parts, out, &offsets).ok();
}

nedo::PhysicsParams BodyGroup::lead_physics() const {
  const NedoDeformable3D *lead = members_[0];
  nedo::PhysicsParams physics = lead->physics_;
  physics.gravity = 9.81F * lead->gravity_scale_;
  physics.external_acceleration = to_nedo(lead->external_acceleration_);
  return physics;
}

bool BodyGroup::ensure_built(String &error) {
  if (is_built()) {
    return true;
  }
  if (members_.empty()) {
    error = "no bodies";
    return false;
  }
  NedoDeformable3D *lead = members_[0];
  nedo::ClothModel model;
  std::vector<size_t> offsets;
  if (!merge_models(model, offsets)) {
    error = "the bodies' models cannot be merged";
    return false;
  }

  // Each member's state: from the running solver if it was already placed there, else what it
  // brought along (a rebuild or another group), else rest.
  const bool had_solver = cpu_ || gpu_;
  nedo::SolverState old;
  if (had_solver && !placed_.empty()) {
    old = full_state();
  }
  nedo::SolverState state;
  bool full = false;
  if (members_.size() == 1) {
    const Placed *where = placed(lead);
    if (where != nullptr && placed_.size() == 1 && old.positions.size() == model.vertex_count()) {
      state = old;
      full = true;
    } else if (lead->handover_ && lead->handover_->positions.size() == model.vertex_count()) {
      state = *lead->handover_;
      full = true;
    }
  }
  if (!full) {
    bool previous = true;
    for (size_t m = 0; m < members_.size(); ++m) {
      const NedoDeformable3D *member = members_[m];
      const size_t count = member->model_.vertex_count();
      const Placed *where = placed(member);
      if (where != nullptr && where->count == count && !old.positions.empty()) {
        slice_into(state.positions, old.positions, where->offset, count);
        slice_into(state.velocity, old.velocity, where->offset, count);
        if (!old.previous_velocity.empty()) {
          slice_into(state.previous_velocity, old.previous_velocity, where->offset, count);
        } else {
          previous = false;
        }
      } else if (member->handover_ && member->handover_->positions.size() == count) {
        const nedo::SolverState &h = *member->handover_;
        state.positions.insert(state.positions.end(), h.positions.begin(), h.positions.end());
        state.velocity.insert(state.velocity.end(), h.velocity.begin(), h.velocity.end());
        if (h.previous_velocity.size() == count) {
          state.previous_velocity.insert(state.previous_velocity.end(), h.previous_velocity.begin(),
                                         h.previous_velocity.end());
        } else {
          state.previous_velocity.insert(state.previous_velocity.end(), h.velocity.begin(), h.velocity.end());
        }
      } else {
        state.positions.insert(state.positions.end(), member->model_.rest.begin(), member->model_.rest.end());
        state.velocity.insert(state.velocity.end(), count, nedo::Vec3{});
        state.previous_velocity.insert(state.previous_velocity.end(), count, nedo::Vec3{});
      }
    }
    if (!previous) {
      state.previous_velocity.clear();
    }
  }

  for (NedoDeformable3D *member : members_) {
    member->release_gpu();
  }
  cpu_.reset();
  gpu_.reset();
  const nedo::PhysicsParams physics = lead_physics();
  if (lead->backend_ == NedoDeformable3D::BACKEND_GPU) {
    String gpu_error = "this body type has no GPU path yet";
    if (lead->supports_gpu()) {
      gpu_ = GpuSimulation::create(model, *lead->weights_, physics, lead->config_, gpu_error);
    }
    if (!gpu_) {
      static bool warned = false; // once per run: every body falls back for the same reason
      if (!warned) {
        UtilityFunctions::push_warning(lead->get_class() + ": GPU backend unavailable, using the CPU: " + gpu_error);
        warned = true;
      }
    }
  }
  if (!gpu_) {
    cpu_ = std::make_unique<nedo::ClothSolver>(model, *lead->weights_, physics, lead->config_);
    cpu_->set_parallel(make_worker_pool_parallel(32));
    cpu_->reset(model.rest, std::vector<nedo::Vec3>(model.vertex_count()));
  }
  if (state.positions.size() == model.vertex_count()) {
    set_full_state(state);
  }

  placed_.clear();
  for (size_t m = 0; m < members_.size(); ++m) {
    NedoDeformable3D *member = members_[m];
    placed_.push_back({member, offsets[m], member->model_.vertex_count()});
    member->handover_.reset();
    member->pin_indices_.clear();
    for (size_t v = 0; v < member->model_.pinned.size(); ++v) {
      if (member->model_.pinned[v] != 0) {
        member->pin_indices_.push_back(static_cast<int32_t>(v));
      }
    }
    if (gpu_) {
      GpuBodyRender::RenderSource render;
      render.render_to_sim = &member->render_to_sim_;
      render.faces_clockwise = member->faces_clockwise_;
      if (!member->embedded_surfaces_.empty()) {
        render.embedding = &member->render_embedding_;
        render.rest_normals = &member->render_rest_normals_;
      }
      render.vertex_offset = offsets[m];
      member->gpu_render_ = GpuBodyRender::create(*gpu_, render);
      String render_error;
      member->gpu_render_->record(*gpu_, render_error); // draw the start state until the first tick
    }
  }
  collider_previous_.clear();
  collider_current_.clear();
  stats_ = Dictionary();
  dirty_ = false;
  for (NedoDeformable3D *member : members_) {
    member->last_stats_ = Dictionary();
    member->update_render_mesh();
  }
  return true;
}

void BodyGroup::apply_settings() {
  if (members_.empty() || !is_built()) {
    return;
  }
  const NedoDeformable3D *lead = members_[0];
  const nedo::PhysicsParams physics = lead_physics();
  if (gpu_) {
    gpu_->solver().physics() = physics;
    gpu_->solver().config() = lead->config_;
  } else {
    cpu_->physics() = physics;
    cpu_->config() = lead->config_;
  }
}

bool BodyGroup::model_changed() {
  if (!is_built()) {
    return true; // built with the new models
  }
  nedo::ClothModel model;
  std::vector<size_t> offsets;
  if (!merge_models(model, offsets)) {
    return false;
  }
  if (gpu_) {
    gpu_->solver().set_model(model);
  } else {
    cpu_->mutable_model() = model;
  }
  return true;
}

// ------------------------------------------------------------------------------------------------
// Stepping
// ------------------------------------------------------------------------------------------------

void BodyGroup::tick(double delta) {
  const uint64_t frame = Engine::get_singleton()->get_physics_frames();
  if (frame == last_tick_frame_ || members_.empty()) {
    return;
  }
  last_tick_frame_ = frame;
  const NedoDeformable3D *lead = members_[0];
  const int substeps =
      lead->substeps_ > 0 ? lead->substeps_ : std::max(1, static_cast<int>(std::lround(delta / lead->physics_.dt)));
  run(substeps);
}

void BodyGroup::simulate(int count) { run(count); }

void BodyGroup::run(int substeps) {
  String error;
  if (!ensure_built(error)) {
    return;
  }
  for (NedoDeformable3D *member : members_) {
    member->node_previous_ = member->node_current_;
    if (member->is_inside_tree()) {
      member->node_current_ = member->get_global_transform();
    }
  }
  collider_previous_ = collider_current_;
  collider_current_.clear();
  tick_gathered_ = false;

  const auto start = Clock::now();
  const NedoDeformable3D *lead = members_[0];
  int iterations = lead->config_.iterations;
  nedo::StepStats cpu_stats;
  for (int s = 0; s < substeps; ++s) {
    gather_colliders(static_cast<double>(s) / substeps, static_cast<double>(s + 1) / substeps);
    update_pin_targets(static_cast<double>(s + 1) / substeps);
    const nedo::PhysicsParams physics = lead_physics();
    nedo::StepControl control;
    control.pin_targets = &pin_targets_;
    control.colliders = &colliders_;
    if (gpu_) {
      gpu_->solver().physics().gravity = physics.gravity;
      gpu_->solver().physics().external_acceleration = physics.external_acceleration;
      if (!gpu_->step(control, error)) {
        for (NedoDeformable3D *member : members_) {
          member->last_error_ = member->get_class() + ": " + error;
        }
      }
    } else {
      cpu_->physics().gravity = physics.gravity;
      cpu_->physics().external_acceleration = physics.external_acceleration;
      cpu_stats = cpu_->step(control);
      iterations = cpu_stats.iterations;
    }
  }
  if (gpu_) {
    for (NedoDeformable3D *member : members_) {
      if (member->gpu_render_ && !member->gpu_render_->record(*gpu_, error)) {
        member->last_error_ = member->get_class() + ": " + error;
      }
    }
    gpu_->finish_tick();
    String warning;
    if (!gpu_->poll(stats_, warning)) {
      static bool warned = false;
      if (!warned) {
        UtilityFunctions::push_warning(warning);
        warned = true;
      }
    }
  } else {
    stats_["vt_pairs"] = static_cast<int64_t>(cpu_stats.vt_pairs);
    stats_["ee_pairs"] = static_cast<int64_t>(cpu_stats.ee_pairs);
    stats_["detections"] = cpu_stats.detections;
    stats_["truncated_vertices"] = static_cast<int64_t>(cpu_stats.truncated_vertices);
  }
  const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  stats_["iterations"] = iterations;
  stats_["colliders"] = static_cast<int64_t>(colliders_.size());
  stats_["backend"] = gpu_ ? "GPU" : "CPU";
  stats_["substeps"] = substeps;
  stats_["frame_ms"] = ms; // GPU: CPU time spent recording (the GPU work runs later)
  stats_["step_ms"] = substeps > 0 ? ms / substeps : 0.0;
  stats_["group_bodies"] = static_cast<int64_t>(members_.size());
  stats_["group_id"] = static_cast<int64_t>(reinterpret_cast<uintptr_t>(this) & 0x7fffffffffffLL);
  stats_["group_vertices"] =
      static_cast<int64_t>(gpu_ ? gpu_->solver().model().vertex_count() : cpu_->model().vertex_count());
  for (NedoDeformable3D *member : members_) {
    member->last_stats_ = stats_.duplicate();
    member->update_render_mesh();
  }
}

void BodyGroup::gather_colliders(double f0, double f1) {
  colliders_.clear();
  const NedoDeformable3D *in_tree = nullptr;
  for (const NedoDeformable3D *member : members_) {
    if (member->is_inside_tree()) {
      in_tree = member;
      break;
    }
  }
  if (in_tree == nullptr) {
    return;
  }
  if (!tick_gathered_) {
    // Once per tick: every matching shape's transform, and colliders for those near the group.
    tick_gathered_ = true;
    tick_colliders_.clear();
    AABB near;
    const bool bounded = member_bounds(near);
    const nedo::Vec3 lo = to_nedo(near.position);
    const nedo::Vec3 hi = to_nedo(near.position + near.size);
    std::vector<CollisionShape3D *> shapes;
    collect_shapes(in_tree->get_tree()->get_root(), members_[0]->collision_mask_, shapes);
    std::vector<nedo::Collider> built;
    for (CollisionShape3D *shape : shapes) {
      const Transform3D xform = shape->get_global_transform();
      const uint64_t id = shape->get_instance_id();
      collider_current_[id] = xform;
      shape_to_colliders(shape->get_shape(), built);
      for (nedo::Collider &c : built) {
        c.current = to_nedo(xform);
        if (!bounded || nedo::collider_near(c, lo, hi, kNearMargin)) {
          tick_colliders_.push_back({id, c});
        }
      }
    }
  }
  for (const TickCollider &entry : tick_colliders_) {
    const Transform3D &current = collider_current_[entry.shape_id];
    const auto prev_it = collider_previous_.find(entry.shape_id);
    const Transform3D previous = prev_it != collider_previous_.end() ? prev_it->second : current;
    nedo::Collider collider = entry.collider;
    collider.previous = to_nedo(previous.interpolate_with(current, static_cast<real_t>(f0)));
    collider.current = to_nedo(previous.interpolate_with(current, static_cast<real_t>(f1)));
    colliders_.push_back(collider);
  }
}

bool BodyGroup::member_bounds(AABB &out) const {
  bool any = false;
  for (const NedoDeformable3D *member : members_) {
    AABB box;
    if (member->current_world_bounds(box)) {
      out = any ? out.merge(box) : box;
      any = true;
    }
  }
  return any;
}

void BodyGroup::update_pin_targets(double fraction) {
  pin_targets_.clear();
  for (const NedoDeformable3D *member : members_) {
    const Transform3D xform =
        member->node_previous_.interpolate_with(member->node_current_, static_cast<real_t>(fraction));
    for (const int32_t p : member->pin_indices_) {
      pin_targets_.push_back(to_nedo(xform.xform(to_godot(member->rest_local_[static_cast<size_t>(p)]))));
    }
  }
}

// ------------------------------------------------------------------------------------------------
// Per-body access
// ------------------------------------------------------------------------------------------------

std::vector<nedo::Vec3> BodyGroup::positions(const NedoDeformable3D *body) const {
  const Placed *where = placed(body);
  if (where == nullptr || !(cpu_ || gpu_)) {
    return {};
  }
  std::vector<nedo::Vec3> out;
  if (gpu_) {
    slice_into(out, gpu_->solver().positions(), where->offset, where->count);
  } else {
    slice_into(out, cpu_->positions(), where->offset, where->count);
  }
  return out;
}

void BodyGroup::set_positions(const NedoDeformable3D *body, const std::vector<nedo::Vec3> &positions) {
  const Placed *where = placed(body);
  if (where == nullptr || positions.size() != where->count) {
    return;
  }
  nedo::SolverState all = full_state();
  nedo::SolverState state;
  state.positions = std::move(all.positions);
  state.velocity = std::move(all.velocity);
  state.previous_velocity = all.previous_velocity.empty() ? state.velocity : std::move(all.previous_velocity);
  for (size_t i = 0; i < where->count; ++i) {
    state.positions[where->offset + i] = positions[i];
    state.velocity[where->offset + i] = nedo::Vec3{};
    state.previous_velocity[where->offset + i] = nedo::Vec3{};
  }
  set_full_state(state); // empty history and snapshot: both start over
}

} // namespace godot
