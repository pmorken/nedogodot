#include "body_group.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <set>
#include <utility>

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
#include "contact_detection.h"
#include "godot_convert.h"
#include "godot_parallel.h"
#include "gpu_cloth_backend.h"
#include "nedo_deformable_3d.h"
#include "nedo_skinned_collider_3d.h"
#include "ray_pick.h"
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
// Per-body sleep: an awake member closer to a parked body than its query radius, this margin and
// kWakeLead seconds of its motion puts the parked body back (the bounds read back on the GPU are a
// frame or two late, and the rebuild takes effect at the next tick). Parking needs twice that gap.
constexpr float kWakeMargin = 0.05F;
constexpr float kWakeLead = 0.1F;
// Speed assumed for a member whose speed is not known yet (just rebuilt), in m/s.
constexpr float kUnknownSpeed = 1.0F;

// Mesh parts per shape, rebuilt when the shape's data changes (compared by a fingerprint); and the
// shape's triangles for DAT (all parts as one mesh), built when first asked for.
struct MeshCacheEntry {
  uint64_t fingerprint = 0;
  std::vector<std::shared_ptr<const nedo::ColliderMesh>> parts;
  std::shared_ptr<const nedo::DatMesh> dat;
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
  entry.dat.reset();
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

// The triangles DAT keeps simulated vertices and edges out of, for box and polygon shapes (cached
// per shape); null for other shapes.
std::shared_ptr<const nedo::DatMesh> dat_mesh(const Ref<Shape3D> &shape) {
  if (const auto *box = Object::cast_to<BoxShape3D>(shape.ptr())) {
    struct BoxEntry {
      Vector3 size;
      std::shared_ptr<const nedo::DatMesh> mesh;
    };
    static std::unordered_map<uint64_t, BoxEntry> boxes;
    BoxEntry &entry = boxes[shape->get_instance_id()];
    if (!entry.mesh || entry.size != box->get_size()) {
      entry.size = box->get_size();
      entry.mesh = std::make_shared<const nedo::DatMesh>(nedo::DatMesh::box(to_nedo(entry.size * 0.5)));
    }
    return entry.mesh;
  }
  const auto &parts = mesh_parts(shape);
  if (parts.empty()) {
    return nullptr;
  }
  MeshCacheEntry &entry = mesh_cache()[shape->get_instance_id()];
  if (!entry.dat) {
    std::vector<const nedo::ColliderMesh *> raw;
    for (const auto &part : parts) {
      raw.push_back(part.get());
    }
    entry.dat = std::make_shared<const nedo::DatMesh>(nedo::DatMesh::concatenate(raw));
  }
  return entry.dat;
}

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

void collect_shapes(Node *node, uint32_t mask, std::vector<CollisionShape3D *> &out,
                    std::vector<NedoSkinnedCollider3D *> &skinned) {
  if (auto *shape = Object::cast_to<CollisionShape3D>(node)) {
    const auto *owner = Object::cast_to<CollisionObject3D>(shape->get_parent());
    if (owner != nullptr && (owner->get_collision_layer() & mask) != 0 && !shape->is_disabled() &&
        shape->get_shape().is_valid()) {
      out.push_back(shape);
    }
  } else if (auto *collider = Object::cast_to<NedoSkinnedCollider3D>(node)) {
    if ((collider->get_collision_layer() & mask) != 0 && collider->is_enabled()) {
      skinned.push_back(collider);
    }
  }
  for (int64_t i = 0; i < node->get_child_count(); ++i) {
    collect_shapes(node->get_child(static_cast<int32_t>(i)), mask, out, skinned);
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

PackedStringArray BodyGroup::settings_mismatch(const NedoDeformable3D *a, const NedoDeformable3D *b) {
  PackedStringArray out;
  auto text = [](const Variant &v) {
    if (v.get_type() != Variant::FLOAT) {
      return String(v);
    }
    // 4 significant digits (0.02, not 0.01999999955297).
    const double value = v;
    const int magnitude = static_cast<int>(std::floor(std::log10(std::max(std::fabs(value), 1e-12))));
    return String::num(value, std::max(0, 3 - magnitude));
  };
  auto differ = [&out, &text](const char *name, const Variant &va, const Variant &vb) {
    if (va != vb) {
      out.push_back(vformat("%s (%s vs %s)", name, text(va), text(vb)));
    }
  };
  differ("backend", a->backend_ == NedoDeformable3D::BACKEND_GPU ? "GPU" : "CPU",
         b->backend_ == NedoDeformable3D::BACKEND_GPU ? "GPU" : "CPU");
  differ("simulating", a->simulating_, b->simulating_);
  differ("weights_path", a->weights_path_, b->weights_path_);
  differ("iterations", a->config_.iterations, b->config_.iterations);
  differ("convergence_tolerance", a->config_.convergence_tolerance, b->config_.convergence_tolerance);
  differ("can_sleep", a->can_sleep_, b->can_sleep_);
  differ("sleep_speed", a->sleep_speed_, b->sleep_speed_);
  differ("when_off_screen", static_cast<int>(a->when_off_screen_), static_cast<int>(b->when_off_screen_));
  differ("off_screen_iterations", a->off_screen_iterations_, b->off_screen_iterations_);
  differ("time_step", a->physics_.dt, b->physics_.dt);
  differ("substeps", a->substeps_, b->substeps_);
  differ("damping", a->config_.damping_rate, b->config_.damping_rate);
  differ("self_collision", a->config_.self_collision, b->config_.self_collision);
  differ("query_radius", a->config_.dat.query_radius, b->config_.dat.query_radius);
  differ("self_contact_filter_rings", a->config_.filter_rings, b->config_.filter_rings);
  differ("contact_radius", a->physics_.cloth_contact_radius, b->physics_.cloth_contact_radius);
  differ("contact_stiffness", a->physics_.cloth_contact_stiffness, b->physics_.cloth_contact_stiffness);
  differ("collider_radius", a->physics_.body_contact_radius, b->physics_.body_contact_radius);
  differ("collider_stiffness", a->physics_.body_contact_stiffness, b->physics_.body_contact_stiffness);
  differ("gravity_scale", a->gravity_scale_, b->gravity_scale_);
  differ("external_acceleration", a->external_acceleration_, b->external_acceleration_);
  differ("inertia_scale", a->inertia_scale_, b->inertia_scale_);
  const Node3D *frame_a = a->motion_frame_node();
  const Node3D *frame_b = b->motion_frame_node();
  differ("motion_frame", frame_a != nullptr ? String(frame_a->get_path()) : String(),
         frame_b != nullptr ? String(frame_b->get_path()) : String());
  differ("collision_mask", static_cast<int64_t>(a->collision_mask_), static_cast<int64_t>(b->collision_mask_));
  differ("colliders_in_dat", a->colliders_in_dat_, b->colliders_in_dat_);
  // Not exposed as properties, but checked as well.
  const nedo::SolverConfig &c = a->config_;
  const nedo::SolverConfig &d = b->config_;
  const nedo::PhysicsParams &p = a->physics_;
  const nedo::PhysicsParams &q = b->physics_;
  if (c.initialization != d.initialization || c.reuse_contacts != d.reuse_contacts || c.dat.gamma != d.dat.gamma ||
      p.gravity != q.gravity || p.friction_eps != q.friction_eps || p.edge_epsilon != q.edge_epsilon) {
    out.push_back("internal solver settings");
  }
  // Rest exclusions are a soft-body setting; a shared solver uses the soft bodies' (largest).
  if (a->model_.is_volumetric() && b->model_.is_volumetric()) {
    differ("rest_exclusion_radius", c.rest_exclusion_radius, d.rest_exclusion_radius);
  }
  if (a->model_.vertex_count() > 0 && b->model_.vertex_count() > 0 && !nedo::models_mergeable(a->model_, b->model_)) {
    out.push_back("material (friction, Poisson's ratio, or a cloth's stretch / area stiffness ratio)");
  }
  return out;
}

bool BodyGroup::accepts(const NedoDeformable3D *body) const {
  if (members_.empty() || !body->can_share_solver() || !body->is_inside_tree()) {
    return false;
  }
  const NedoDeformable3D *lead = members_[0];
  if (!lead->can_share_solver() || !lead->is_inside_tree() || lead->get_world_3d() != body->get_world_3d()) {
    return false;
  }
  for (const NedoDeformable3D *member : members_) {
    if (!settings_mismatch(member, body).is_empty()) {
      return false;
    }
  }
  const nedo::SolverConfig &c = lead->config_;
  // Bodies that overlap now (within the query radius) would start intersecting. Two cloths whose
  // bounds overlap may still join if neither passes through the other (a jacket over a dress); a
  // soft body could lie wholly inside another body without any crossing, so it may not.
  std::vector<nedo::Vec3> start = body->model_.rest;
  if (body->handover_ && body->handover_->positions.size() == start.size()) {
    start = body->handover_->positions;
  }
  const AABB box = bounds_of(start).grow(c.dat.query_radius);
  for (const NedoDeformable3D *member : members_) {
    AABB other;
    if (!member->current_world_bounds(other)) {
      return false;
    }
    if (!box.intersects(other)) {
      continue;
    }
    if (body->model_.is_volumetric() || member->model_.is_volumetric()) {
      return false;
    }
    const std::vector<nedo::Vec3> now = member->simulated_positions();
    if (now.size() != member->model_.vertex_count() ||
        nedo::count_crossings(start, body->model_.faces, body->model_.edges, now, member->model_.faces,
                              member->model_.edges) != 0) {
      return false;
    }
  }
  for (const Parked &p : parked_) {
    if (box.intersects(p.box)) {
      return false; // it would start inside a body that is put back later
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
  member_quiet_.erase(body);
  member_speed_.erase(body);
  const auto parked = find_parked(body);
  if (parked != parked_.end()) {
    parked_.erase(parked);
    if (placed(body) == nullptr) {
      // Its state is already in handover_ (parked after the last build).
      if (keep == nullptr) {
        body->handover_.reset();
      }
      return;
    }
  } else {
    const auto it = std::find(members_.begin(), members_.end(), body);
    if (it == members_.end()) {
      return;
    }
    members_.erase(it);
  }
  if (members_.empty()) {
    // Parked bodies need an awake one to keep the group: put them all back.
    while (!parked_.empty()) {
      unpark(parked_.size() - 1);
    }
  }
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
  // Compliant pins (pin_stiffness > 0) are springs, not the solver's hard pins; hard surface
  // attachments are. Each member's collider_damping goes into its vertices' contact damping.
  std::vector<nedo::ClothModel> repinned;
  repinned.reserve(members_.size());
  std::vector<const nedo::ClothModel *> parts;
  parts.reserve(members_.size());
  for (const NedoDeformable3D *member : members_) {
    const std::vector<uint8_t> hard = member->hard_attached();
    const bool any_hard = std::any_of(hard.begin(), hard.end(), [](uint8_t h) { return h != 0; });
    const bool repin = member->pin_stiffness_ > 0.0F || any_hard;
    if (repin || member->collider_damping_ > 0.0F) {
      repinned.push_back(member->model_);
      if (repin) {
        std::vector<uint8_t> &pinned = repinned.back().pinned;
        pinned.resize(hard.size(), 0);
        for (size_t v = 0; v < pinned.size(); ++v) {
          pinned[v] = static_cast<uint8_t>((member->pin_stiffness_ > 0.0F ? 0 : pinned[v]) | hard[v]);
        }
      }
      if (member->collider_damping_ > 0.0F) {
        repinned.back().contact_damping.assign(member->model_.vertex_count(), member->collider_damping_);
      }
      parts.push_back(&repinned.back());
    } else {
      parts.push_back(&member->model_);
    }
  }
  if (parts.size() == 1) {
    out = *parts[0];
    offsets = {0};
    return true;
  }
  return nedo::merge_models(parts, out, &offsets).ok();
}

nedo::SolverConfig BodyGroup::group_config() const {
  nedo::SolverConfig config = members_[0]->config_;
  for (const NedoDeformable3D *member : members_) {
    config.rest_exclusion_radius = std::max(config.rest_exclusion_radius, member->config_.rest_exclusion_radius);
  }
  return config;
}

nedo::PhysicsParams BodyGroup::lead_physics() const {
  const NedoDeformable3D *lead = members_[0];
  nedo::PhysicsParams physics = lead->physics_;
  physics.gravity = 9.81F * lead->gravity_scale_;
  physics.external_acceleration = to_nedo(lead->external_acceleration_) + frame_acceleration_;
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
  // Bodies parked since the last build keep their state there until they are put back.
  for (const Parked &p : parked_) {
    const Placed *where = placed(p.body);
    if (where == nullptr || old.positions.empty()) {
      continue;
    }
    auto kept = std::make_unique<nedo::SolverState>();
    slice_into(kept->positions, old.positions, where->offset, where->count);
    slice_into(kept->velocity, old.velocity, where->offset, where->count);
    if (!old.previous_velocity.empty()) {
      slice_into(kept->previous_velocity, old.previous_velocity, where->offset, where->count);
    }
    p.body->handover_ = std::move(kept);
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
      gpu_ = GpuSimulation::create(model, *lead->weights_, physics, group_config(), gpu_error);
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
    cpu_ = std::make_unique<nedo::ClothSolver>(model, *lead->weights_, physics, group_config());
    cpu_->set_parallel(make_worker_pool_parallel(32));
    cpu_->reset(model.rest, std::vector<nedo::Vec3>(model.vertex_count()));
  }
  if (state.positions.size() == model.vertex_count()) {
    set_full_state(state);
  }

  placed_.clear();
  member_of_vertex_.assign(model.vertex_count(), -1);
  contact_owners_.clear();
  for (size_t m = 0; m < members_.size(); ++m) {
    NedoDeformable3D *member = members_[m];
    placed_.push_back({member, offsets[m], member->model_.vertex_count()});
    std::fill(member_of_vertex_.begin() + static_cast<std::ptrdiff_t>(offsets[m]),
              member_of_vertex_.begin() + static_cast<std::ptrdiff_t>(offsets[m] + member->model_.vertex_count()),
              static_cast<int32_t>(m));
    member->handover_.reset();
    // Pins (hard or springs) and hard surface attachments, in vertex order (the solver's pin
    // targets follow it).
    member->solver_hard_ = member->hard_attached();
    member->pin_indices_.clear();
    for (size_t v = 0; v < member->model_.pinned.size(); ++v) {
      if (member->model_.pinned[v] != 0 || (v < member->solver_hard_.size() && member->solver_hard_[v] != 0)) {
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
      // Its bounds until the new render's arrive: where it starts.
      const size_t count = member->model_.vertex_count();
      if (state.positions.size() >= offsets[m] + count && count > 0) {
        std::vector<nedo::Vec3> start;
        slice_into(start, state.positions, offsets[m], count);
        member->known_bounds_ = bounds_of(start);
      } else {
        member->known_bounds_ = bounds_of(member->model_.rest);
      }
      member->has_known_bounds_ = true;
      String render_error;
      member->gpu_render_->record(*gpu_, render_error); // draw the start state until the first tick
    }
  }
  collider_previous_.clear();
  collider_current_.clear();
  stats_ = Dictionary();
  dirty_ = false;
  ++builds_;
  speeds_valid_from_ = speed_sequence_ + 1; // GPU speeds in flight are in the old solver's order
  wake();                                   // a rebuilt solver starts awake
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
  const nedo::PhysicsParams physics = lead_physics();
  if (gpu_) {
    gpu_->solver().physics() = physics;
    gpu_->solver().config() = group_config();
  } else {
    cpu_->physics() = physics;
    cpu_->config() = group_config();
  }
  wake();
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
  advance(substeps);
}

void BodyGroup::simulate(int count) { advance(count); }

void BodyGroup::wake() {
  woken_ = true;
  quiet_time_ = 0.0;
  if (!sleeping_) {
    return;
  }
  sleeping_ = false;
  stats_["sleeping"] = false;
  for (NedoDeformable3D *member : members_) {
    member->last_stats_["sleeping"] = false;
    member->emit_signal("woke_up");
  }
}

void BodyGroup::wake(NedoDeformable3D *body) {
  const auto parked = find_parked(body);
  if (parked != parked_.end()) {
    unpark(static_cast<size_t>(parked - parked_.begin()));
  } else {
    member_quiet_[body] = 0.0;
  }
  wake();
}

void BodyGroup::update_motion_frame(double seconds) {
  const NedoDeformable3D *lead = members_[0];
  const Node3D *frame = lead->motion_frame_node();
  frame_acceleration_ = nedo::Vec3{};
  if (frame == nullptr || seconds <= 0.0) {
    frame_id_ = 0;
    frame_samples_ = 0;
    return;
  }
  if (frame->get_instance_id() != frame_id_) {
    frame_id_ = frame->get_instance_id();
    frame_samples_ = 0;
  }
  frame_origins_[0] = frame_origins_[1];
  frame_origins_[1] = frame_origins_[2];
  frame_origins_[2] = frame->get_global_position();
  frame_samples_ = std::min(frame_samples_ + 1, 3);
  const auto t = static_cast<real_t>(seconds);
  Vector3 velocity;
  Vector3 acceleration;
  if (frame_samples_ >= 2) {
    velocity = (frame_origins_[2] - frame_origins_[1]) / t;
  }
  if (frame_samples_ >= 3) {
    acceleration = (frame_origins_[2] - 2.0F * frame_origins_[1] + frame_origins_[0]) / (t * t);
  }
  Vector3 extra = acceleration * (1.0F - lead->inertia_scale_);
  const float dt = lead->physics_.dt;
  const float rate = lead->config_.damping_rate;
  if (rate != 0.0F && dt > 0.0F) {
    extra += velocity * ((1.0F - std::exp(-rate * dt)) / dt);
  }
  frame_acceleration_ = to_nedo(extra);
}

void BodyGroup::begin_tick(double seconds) {
  for (NedoDeformable3D *member : members_) {
    member->node_previous_ = member->node_current_;
    if (member->is_inside_tree()) {
      member->node_current_ = member->get_global_transform();
    }
  }
  collider_previous_ = collider_current_;
  previous_near_ = std::move(near_shapes_);
  gather_tick_colliders();
  update_motion_frame(seconds);
  const nedo::PhysicsParams physics = lead_physics();
  previous_acceleration_ = acceleration_;
  acceleration_ = nedo::Vec3{0.0F, -physics.gravity, 0.0F} + physics.external_acceleration;
}

void BodyGroup::gather_tick_colliders() {
  collider_current_.clear();
  tick_gathered_ = false;
  gather_colliders(0.0, 1.0); // this tick's shapes (substeps reuse them)
  near_shapes_.clear();
  for (const TickCollider &entry : tick_colliders_) {
    near_shapes_.push_back(entry.shape_id);
  }
  std::sort(near_shapes_.begin(), near_shapes_.end());
  near_shapes_.erase(std::unique(near_shapes_.begin(), near_shapes_.end()), near_shapes_.end());
}

bool BodyGroup::disturbed() const {
  const nedo::Vec3 change = acceleration_ - previous_acceleration_;
  if (near_shapes_ != previous_near_ || nedo::dot(change, change) > 0.0F) {
    return true;
  }
  for (const NedoDeformable3D *member : members_) {
    if (!member->node_previous_.is_equal_approx(member->node_current_) ||
        member->grab_.phase != NedoDeformable3D::GrabPhase::None || attachments_moved(member)) {
      return true;
    }
  }
  for (const uint64_t id : near_shapes_) {
    const auto previous = collider_previous_.find(id);
    const auto current = collider_current_.find(id);
    if (previous == collider_previous_.end() || current == collider_current_.end() ||
        !previous->second.same(current->second)) {
      return true;
    }
  }
  return false;
}

void BodyGroup::advance(int substeps) {
  String error;
  if (!ensure_built(error)) {
    return;
  }
  advance_recovery_blend(substeps * static_cast<double>(members_[0]->physics_.dt));
  begin_tick(substeps * static_cast<double>(members_[0]->physics_.dt));
  if (unpark_disturbed()) {
    if (!ensure_built(error)) {
      return;
    }
    gather_tick_colliders(); // with the bodies put back (the rebuild woke the group)
  }
  on_screen_ = any_member_on_screen();
  // A sleeping group costs nothing already: it stays asleep (and wakes when disturbed) rather than
  // freezing, which would wake it each time it is seen again.
  if (!on_screen_ && !sleeping_ && members_[0]->when_off_screen_ == NedoDeformable3D::OFF_SCREEN_FREEZE) {
    freeze();
    return;
  }
  if (frozen_) {
    thaw();
  }
  if (sleeping_) {
    if (!disturbed() && !woken_) {
      return; // asleep: no solver work; the bodies keep drawing their last state
    }
    wake();
  }
  carry_attached();
  run(substeps);
  update_recovery(substeps);
  update_sleep(substeps);
  update_parking(substeps);
}

bool BodyGroup::any_member_on_screen() const {
  return std::any_of(members_.begin(), members_.end(),
                     [](const NedoDeformable3D *member) { return member->is_on_screen(); });
}

void BodyGroup::freeze() {
  for (NedoDeformable3D *member : members_) {
    member->update_screen_box(); // the shadows may come into view
  }
  if (frozen_) {
    return;
  }
  frozen_ = true;
  // The bodies stand where the last run left them: at the start of this tick (node_previous_).
  frozen_from_.clear();
  for (const NedoDeformable3D *member : members_) {
    frozen_from_.emplace_back(member, member->node_previous_);
  }
  stats_["frozen"] = true;
  for (NedoDeformable3D *member : members_) {
    member->last_stats_["frozen"] = true;
  }
}

void BodyGroup::thaw() {
  frozen_ = false;
  for (const auto &[member, from] : frozen_from_) {
    const Transform3D motion = member->node_previous_ * from.affine_inverse();
    if (placed(member) == nullptr || motion.is_equal_approx(Transform3D())) {
      continue;
    }
    std::vector<nedo::Vec3> moved = positions(member);
    for (nedo::Vec3 &p : moved) {
      p = to_nedo(motion.xform(to_godot(p)));
    }
    set_positions(member, moved);
  }
  frozen_from_.clear();
  stats_["frozen"] = false;
  for (NedoDeformable3D *member : members_) {
    member->last_stats_["frozen"] = false;
  }
  wake();
}

void BodyGroup::update_sleep(int substeps) {
  const NedoDeformable3D *lead = members_[0];
  const bool quiet =
      !woken_ && !disturbed() && static_cast<float>(stats_.get("max_speed", INFINITY)) < lead->sleep_speed_;
  woken_ = false;
  quiet_time_ = quiet ? quiet_time_ + substeps * static_cast<double>(lead->physics_.dt) : 0.0;
  if (!lead->can_sleep_ || quiet_time_ < kSleepAfter) {
    return;
  }
  sleeping_ = true;
  stats_["sleeping"] = true;
  for (NedoDeformable3D *member : members_) {
    member->last_stats_["sleeping"] = true;
    member->emit_signal("went_to_sleep");
  }
}

// ------------------------------------------------------------------------------------------------
// Per-body sleep
// ------------------------------------------------------------------------------------------------

bool BodyGroup::parking_enabled() const { return members_.size() >= 2 && members_[0]->can_sleep_; }

float BodyGroup::wake_reach(const NedoDeformable3D *member) const {
  const auto speed = member_speed_.find(member);
  const float v = speed != member_speed_.end() ? speed->second : kUnknownSpeed;
  return member->config_.dat.query_radius + kWakeMargin + v * kWakeLead;
}

bool BodyGroup::member_disturbed(const NedoDeformable3D *member) const {
  const nedo::Vec3 change = acceleration_ - previous_acceleration_;
  if (!member->node_previous_.is_equal_approx(member->node_current_) ||
      member->grab_.phase != NedoDeformable3D::GrabPhase::None || nedo::dot(change, change) > 0.0F ||
      near_shapes_ != previous_near_ || attachments_moved(member)) {
    return true;
  }
  AABB box;
  if (!member->current_world_bounds(box)) {
    return true;
  }
  const nedo::Vec3 lo = to_nedo(box.position);
  const nedo::Vec3 hi = to_nedo(box.position + box.size);
  for (const TickCollider &entry : tick_colliders_) {
    const auto previous = collider_previous_.find(entry.shape_id);
    const auto current = collider_current_.find(entry.shape_id);
    const bool moved = previous == collider_previous_.end() || current == collider_current_.end() ||
                       !previous->second.same(current->second);
    if (moved && nedo::collider_near(entry.collider, lo, hi, kNearMargin)) {
      return true;
    }
  }
  return false;
}

void BodyGroup::update_parking(int substeps) {
  if (!parking_enabled()) {
    return;
  }
  // The largest speed of each member: exact on the CPU, a frame or two late on the GPU.
  if (cpu_) {
    const std::vector<nedo::Vec3> &velocity = cpu_->velocity();
    for (const Placed &p : placed_) {
      float fastest = 0.0F;
      for (size_t i = p.offset; i < p.offset + p.count && i < velocity.size(); ++i) {
        fastest = std::max(fastest, nedo::dot(velocity[i], velocity[i]));
      }
      member_speed_[p.body] = std::sqrt(fastest);
    }
  } else if (gpu_ && gpu_->poll_member_speeds(speed_words_) && !speed_words_.empty() &&
             speed_words_[0] >= speeds_valid_from_ && speed_words_.size() >= 1 + placed_.size()) {
    for (size_t m = 0; m < placed_.size(); ++m) {
      float speed = 0.0F;
      std::memcpy(&speed, &speed_words_[1 + m], sizeof(float));
      member_speed_[placed_[m].body] = speed;
    }
  }
  const NedoDeformable3D *lead = members_[0];
  const double elapsed = substeps * static_cast<double>(lead->physics_.dt);
  for (const NedoDeformable3D *member : members_) {
    double &quiet = member_quiet_[member];
    if (member_disturbed(member)) {
      quiet = 0.0;
      continue;
    }
    const auto speed = member_speed_.find(member);
    if (speed != member_speed_.end()) {
      quiet = speed->second < lead->sleep_speed_ ? quiet + elapsed : 0.0;
    }
  }
  if (sleeping_) {
    return; // asleep as a whole: nothing to save
  }
  // Park the members quiet long enough that no awake member is near (twice the reach that would put
  // them back). Members parked together stay as they are with each other.
  std::vector<NedoDeformable3D *> quiet;
  std::vector<AABB> awake;
  for (NedoDeformable3D *member : members_) {
    AABB box;
    if (!member->current_world_bounds(box)) {
      return; // a member of unknown extent could be anywhere
    }
    if (member_quiet_[member] >= kParkAfter && member->is_inside_tree()) {
      quiet.push_back(member);
    } else {
      awake.push_back(box.grow(2.0F * wake_reach(member)));
    }
  }
  if (awake.empty()) {
    return; // all quiet: the whole group falls asleep instead
  }
  for (NedoDeformable3D *member : quiet) {
    AABB box;
    member->current_world_bounds(box);
    if (std::none_of(awake.begin(), awake.end(), [&box](const AABB &reach) { return reach.intersects(box); })) {
      park(member);
    }
  }
}

void BodyGroup::park(NedoDeformable3D *body) {
  AABB box;
  if (!body->current_world_bounds(box)) {
    return;
  }
  members_.erase(std::remove(members_.begin(), members_.end(), body), members_.end());
  parked_.push_back({body, box, body->get_global_transform(), false, {}, {}});
  member_quiet_.erase(body);
  member_speed_.erase(body);
  dirty_ = true; // rebuilt without it at the next use, which keeps its state for it
  body->gpu_pick_.reset();
  body->last_stats_["sleeping"] = true;
  body->last_stats_["parked"] = true;
  body->emit_signal("went_to_sleep");
}

void BodyGroup::unpark(size_t index) {
  NedoDeformable3D *body = parked_[index].body;
  parked_.erase(parked_.begin() + static_cast<std::ptrdiff_t>(index));
  members_.push_back(body);
  dirty_ = true;
  if (body->is_inside_tree()) {
    body->node_current_ = body->get_global_transform();
  }
  body->node_previous_ = body->node_current_;
  member_quiet_[body] = 0.0;
  member_speed_[body] = 0.0F; // it was at rest
  body->last_stats_["parked"] = false;
  body->last_stats_["sleeping"] = sleeping_;
  if (!sleeping_) {
    body->emit_signal("woke_up"); // else the rebuild wakes the group, and it with it
  }
}

bool BodyGroup::unpark_disturbed() {
  if (parked_.empty()) {
    return false;
  }
  const nedo::Vec3 change = acceleration_ - previous_acceleration_;
  const bool gravity_changed = nedo::dot(change, change) > 0.0F;
  std::vector<bool> wake(parked_.size(), false);
  for (size_t i = 0; i < parked_.size(); ++i) {
    Parked &p = parked_[i];
    if (!p.baseline) {
      // The tick after parking: what it would notice changing from now on.
      p.baseline = true;
      p.near.clear();
      for (const uint64_t id : p.near_now) {
        const auto current = collider_current_.find(id);
        if (current != collider_current_.end()) {
          p.near.emplace_back(id, current->second);
        }
      }
    }
    bool disturbed = gravity_changed || p.body->grab_.phase != NedoDeformable3D::GrabPhase::None ||
                     attachments_moved(p.body) ||
                     (p.body->is_inside_tree() && !p.body->get_global_transform().is_equal_approx(p.node)) ||
                     p.near.size() != p.near_now.size();
    for (size_t k = 0; !disturbed && k < p.near.size(); ++k) {
      const auto current = collider_current_.find(p.near[k].first);
      disturbed = p.near[k].first != p.near_now[k] || current == collider_current_.end() ||
                  !current->second.same(p.near[k].second);
    }
    wake[i] = disturbed;
  }
  // Awake members near enough, and in turn the parked bodies near those put back.
  std::vector<AABB> reach;
  for (const NedoDeformable3D *member : members_) {
    AABB box;
    if (member->current_world_bounds(box)) {
      reach.push_back(box.grow(wake_reach(member)));
    }
  }
  for (size_t i = 0; i < parked_.size(); ++i) {
    if (wake[i]) {
      reach.push_back(parked_[i].box.grow(parked_[i].body->config_.dat.query_radius + kWakeMargin));
    }
  }
  for (bool changed = true; changed;) {
    changed = false;
    for (size_t i = 0; i < parked_.size(); ++i) {
      const AABB &box = parked_[i].box;
      if (!wake[i] && std::any_of(reach.begin(), reach.end(), [&box](const AABB &r) { return r.intersects(box); })) {
        wake[i] = true;
        reach.push_back(box.grow(parked_[i].body->config_.dat.query_radius + kWakeMargin));
        changed = true;
      }
    }
  }
  bool any = false;
  for (size_t i = parked_.size(); i-- > 0;) {
    if (wake[i]) {
      unpark(i);
      any = true;
    }
  }
  return any;
}

void BodyGroup::run(int substeps) {
  String error;
  resolve_grabs();

  const auto start = Clock::now();
  const NedoDeformable3D *lead = members_[0];
  int iterations = lead->config_.iterations;
  if (!on_screen_ && lead->when_off_screen_ == NedoDeformable3D::OFF_SCREEN_REDUCE) {
    iterations = std::min(iterations, lead->off_screen_iterations_);
  }
  nedo::SolverConfig &config = gpu_ ? gpu_->solver().config() : cpu_->config();
  config.iterations = iterations;
  nedo::StepStats cpu_stats;
  for (int s = 0; s < substeps; ++s) {
    gather_colliders(static_cast<double>(s) / substeps, static_cast<double>(s + 1) / substeps);
    update_pin_targets(static_cast<double>(s + 1) / substeps);
    const nedo::PhysicsParams physics = lead_physics();
    nedo::StepControl control;
    control.pin_targets = &pin_targets_;
    control.colliders = &colliders_;
    control.attachments = attachments_.empty() ? nullptr : &attachments_;
    control.dat_bodies = dat_bodies_.empty() ? nullptr : &dat_bodies_;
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
    }
  }
  if (gpu_) {
    for (NedoDeformable3D *member : members_) {
      if (member->gpu_render_ && !member->gpu_render_->record(*gpu_, error)) {
        member->last_error_ = member->get_class() + ": " + error;
      }
    }
    request_gpu_contacts();
    if (parking_enabled()) {
      gpu_->request_member_speeds(member_of_vertex_, static_cast<uint32_t>(placed_.size()), ++speed_sequence_);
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
    stats_["held_colliders"] = static_cast<int64_t>(cpu_stats.held_bodies);
    stats_["waiting_colliders"] = static_cast<int64_t>(cpu_stats.waiting_bodies);
    stats_["iterations_run"] = cpu_stats.iterations; // of the last substep
    stats_["max_speed"] = cpu_stats.max_speed;
    // Per iteration of the last substep (CPU only): the applied update's RMS and largest length.
    // ... and the residual each iteration starts from (|gradient| * dt^2 / mass).
    const auto to_packed = [](const std::vector<float> &values) {
      PackedFloat32Array out;
      for (const float v : values) {
        out.push_back(v);
      }
      return out;
    };
    stats_["update_rms"] = to_packed(cpu_stats.update_rms);
    stats_["update_max"] = to_packed(cpu_stats.update_max);
    stats_["residual_rms"] = to_packed(cpu_stats.residual_rms);
    stats_["residual_max"] = to_packed(cpu_stats.residual_max);
  }
  if (gpu_) {
    stats_["waiting_colliders"] = static_cast<int64_t>(gpu_->solver().waiting_bodies());
  }
  const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  stats_["iterations"] = iterations;
  stats_["colliders"] = static_cast<int64_t>(colliders_.size());
  stats_["dat_colliders"] = static_cast<int64_t>(dat_bodies_.size());
  stats_["backend"] = gpu_ ? "GPU" : "CPU";
  stats_["substeps"] = substeps;
  stats_["frame_ms"] = ms; // GPU: CPU time spent recording (the GPU work runs later)
  stats_["step_ms"] = substeps > 0 ? ms / substeps : 0.0;
  stats_["group_bodies"] = static_cast<int64_t>(members_.size());
  stats_["group_builds"] = builds_;
  stats_["group_parked"] = static_cast<int64_t>(parked_.size());
  stats_["group_id"] = static_cast<int64_t>(reinterpret_cast<uintptr_t>(this) & 0x7fffffffffffLL);
  stats_["group_vertices"] =
      static_cast<int64_t>(gpu_ ? gpu_->solver().model().vertex_count() : cpu_->model().vertex_count());
  stats_["sleeping"] = false;
  stats_["frozen"] = false;
  stats_["on_screen"] = on_screen_;
  for (NedoDeformable3D *member : members_) {
    member->last_stats_ = stats_.duplicate();
    member->update_render_mesh();
    member->update_screen_bounds();
  }
  update_contacts();
  warn_about_separate_groups();
}

void BodyGroup::update_contacts() {
  // A vertex touches a collider when it ends the tick within 1.5 x the collider contact radius of
  // the collider's contact plane (the contact force acts within 1 x). The GPU's counts were recorded
  // by request_gpu_contacts and arrive a frame or two late.
  const auto members = static_cast<uint32_t>(placed_.size());
  if (cpu_) {
    const float distance = 1.5F * lead_physics().body_contact_radius;
    std::vector<uint64_t> owners;
    owners.reserve(tick_colliders_.size());
    for (const TickCollider &entry : tick_colliders_) {
      owners.push_back(entry.owner_id);
    }
    std::vector<uint32_t> counts;
    const size_t colliders = cpu_->count_collider_contacts(member_of_vertex_, members, distance, counts);
    apply_contacts(owners, counts.data(), colliders);
    return;
  }
  if (!gpu_) {
    return;
  }
  if (!gpu_->poll_contacts(contact_words_) || contact_words_.empty() || members == 0) {
    return;
  }
  const auto found = std::find_if(contact_owners_.begin(), contact_owners_.end(),
                                  [&](const auto &entry) { return entry.first == contact_words_[0]; });
  if (found == contact_owners_.end()) {
    return; // from before a rebuild
  }
  const size_t colliders = found->second.size();
  if (contact_words_.size() < 1 + members * colliders) {
    return;
  }
  apply_contacts(found->second, contact_words_.data() + 1, colliders);
}

void BodyGroup::request_gpu_contacts() {
  std::vector<uint64_t> owners;
  owners.reserve(tick_colliders_.size());
  for (const TickCollider &entry : tick_colliders_) {
    owners.push_back(entry.owner_id);
  }
  const uint32_t sequence = ++contact_sequence_;
  contact_owners_.emplace_back(sequence, std::move(owners));
  while (contact_owners_.size() > 16) {
    contact_owners_.pop_front();
  }
  gpu_->request_contacts(member_of_vertex_, static_cast<uint32_t>(placed_.size()),
                         1.5F * lead_physics().body_contact_radius, sequence);
}

void BodyGroup::apply_contacts(const std::vector<uint64_t> &owners, const uint32_t *counts, size_t colliders) {
  for (size_t m = 0; m < placed_.size(); ++m) {
    std::vector<uint64_t> touching;
    for (size_t c = 0; c < colliders && c < owners.size(); ++c) {
      if (counts[m * colliders + c] > 0 && owners[c] != 0 &&
          std::find(touching.begin(), touching.end(), owners[c]) == touching.end()) {
        touching.push_back(owners[c]);
      }
    }
    placed_[m].body->set_contacts(touching);
  }
}

void BodyGroup::warn_about_separate_groups() {
  member_boxes_.clear();
  for (const NedoDeformable3D *member : members_) {
    AABB box;
    member_boxes_.push_back(member->current_world_bounds(box) ? box : AABB());
  }
  static std::set<std::pair<uint64_t, uint64_t>> warned;
  for (const auto &weak : registry()) {
    std::shared_ptr<BodyGroup> other = weak.lock();
    if (!other || other.get() == this || other->member_boxes_.size() != other->members_.size()) {
      continue;
    }
    for (size_t i = 0; i < members_.size(); ++i) {
      const NedoDeformable3D *a = members_[i];
      for (size_t j = 0; j < other->members_.size(); ++j) {
        const NedoDeformable3D *b = other->members_[j];
        // Bodies kept apart on purpose (share_solver off) or in different worlds never meet.
        if (!a->can_share_solver() || !b->can_share_solver() || !a->is_inside_tree() || !b->is_inside_tree() ||
            a->get_world_3d() != b->get_world_3d()) {
          continue;
        }
        const float reach = std::max(a->config_.dat.query_radius, b->config_.dat.query_radius);
        if (!member_boxes_[i].grow(reach).intersects(other->member_boxes_[j])) {
          continue;
        }
        const uint64_t ia = a->get_instance_id();
        const uint64_t ib = b->get_instance_id();
        if (!warned.insert({std::min(ia, ib), std::max(ia, ib)}).second) {
          continue;
        }
        const PackedStringArray reasons = settings_mismatch(a, b);
        if (reasons.is_empty()) {
          continue; // they overlapped when they started (they would have begun intersecting)
        }
        UtilityFunctions::push_warning(
            vformat("NeDO: %s \"%s\" and %s \"%s\" are touching but do not collide: they are simulated by different "
                    "solvers because these differ: %s. Give both the same values (copy_solver_settings() copies them) "
                    "to make them "
                    "collide, or set share_solver = false on one of them to silence this.",
                    a->get_class(), a->get_name(), b->get_class(), b->get_name(), String(", ").join(reasons)));
      }
    }
  }
}

void BodyGroup::gather_colliders(double f0, double f1) {
  colliders_.clear();
  dat_bodies_.clear();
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
    tick_bodies_.clear();
    const bool in_dat = members_[0]->colliders_in_dat_ && members_[0]->config_.self_collision;
    AABB near;
    const bool bounded = member_bounds(near);
    const nedo::Vec3 lo = to_nedo(near.position);
    const nedo::Vec3 hi = to_nedo(near.position + near.size);
    std::vector<CollisionShape3D *> shapes;
    std::vector<NedoSkinnedCollider3D *> skinned;
    collect_shapes(in_tree->get_tree()->get_root(), members_[0]->collision_mask_, shapes, skinned);
    std::vector<nedo::Collider> built;
    for (Parked &p : parked_) {
      p.near_now.clear();
    }
    const auto note_parked_near = [this](const nedo::Collider &c, uint64_t id) {
      for (Parked &p : parked_) {
        if (nedo::collider_near(c, to_nedo(p.box.position), to_nedo(p.box.position + p.box.size), kNearMargin)) {
          p.near_now.push_back(id);
        }
      }
    };
    // Skinned colliders: their vertices move in world space (identity poses).
    for (NedoSkinnedCollider3D *node : skinned) {
      if (!node->is_enabled()) {
        continue;
      }
      const auto id = static_cast<uint64_t>(node->get_instance_id());
      // The motion from the sample this group saw at its last tick (a still pose after a gap).
      const uint64_t sample = node->sample();
      const auto seen = collider_previous_.find(id);
      const uint64_t seen_sample = seen != collider_previous_.end() ? seen->second.serial : 0;
      const std::vector<NedoSkinnedCollider3D::Part> &parts = node->tick_parts(seen_sample);
      collider_current_[id] = {Transform3D(), sample};
      // A jump: the DAT copies start afresh at the new pose (a new key), not swept across to it.
      uint64_t &jumps = skinned_jumps_[id];
      if (seen_sample != 0 && seen_sample != sample && seen_sample + 1 != sample) {
        ++jumps;
      }
      for (size_t p = 0; p < parts.size(); ++p) {
        const NedoSkinnedCollider3D::Part &part = parts[p];
        nedo::Collider c;
        c.shape = nedo::ColliderShape::Mesh;
        c.mesh = part.mesh;
        c.motion = part.motion;
        c.cull_distance = kMeshCullDistance;
        c.margin = node->get_margin();
        note_parked_near(c, id);
        if (!bounded || nedo::collider_near(c, lo, hi, kNearMargin)) {
          if (in_dat && part.dat) {
            c.dat_body = static_cast<int>(tick_bodies_.size());
            TickBody body;
            body.shape_id = id;
            body.mesh = part.dat;
            body.key = part.motion->key ^ (jumps * 0x9E3779B97F4A7C15ULL);
            body.surface = part.mesh;
            body.motion = part.motion;
            tick_bodies_.push_back(std::move(body));
          }
          tick_colliders_.push_back({id, id, c});
        }
      }
    }
    // Colliders the members are attached to (whatever their collision layer): sampled this tick, so
    // their motion is known and a moving one wakes the group.
    for (NedoDeformable3D *member : members_) {
      for (const NedoDeformable3D::SurfaceAttachment &a : member->surface_attachments_) {
        auto *node = Object::cast_to<NedoSkinnedCollider3D>(ObjectDB::get_instance(ObjectID(a.collider)));
        if (node != nullptr && collider_current_.find(a.collider) == collider_current_.end()) {
          collider_current_[a.collider] = {Transform3D(), node->sample()};
        }
      }
    }
    for (CollisionShape3D *shape : shapes) {
      const Transform3D xform = shape->get_global_transform();
      const uint64_t id = shape->get_instance_id();
      const Node *owner = shape->get_parent();
      const uint64_t owner_id = owner != nullptr ? static_cast<uint64_t>(owner->get_instance_id()) : 0;
      collider_current_[id] = {xform, 0};
      shape_to_colliders(shape->get_shape(), built);
      int body = -1;
      for (nedo::Collider &c : built) {
        c.current = to_nedo(xform);
        note_parked_near(c, id);
        if (!bounded || nedo::collider_near(c, lo, hi, kNearMargin)) {
          if (in_dat && body < 0) {
            // The whole shape (every part) goes into DAT once any part is near.
            std::shared_ptr<const nedo::DatMesh> mesh = dat_mesh(shape->get_shape());
            if (mesh) {
              body = static_cast<int>(tick_bodies_.size());
              tick_bodies_.push_back({id, std::move(mesh)});
            }
          }
          c.dat_body = body;
          tick_colliders_.push_back({id, owner_id, c});
        }
      }
    }
    for (Parked &p : parked_) {
      std::sort(p.near_now.begin(), p.near_now.end());
      p.near_now.erase(std::unique(p.near_now.begin(), p.near_now.end()), p.near_now.end());
    }
  }
  for (const TickCollider &entry : tick_colliders_) {
    nedo::Collider collider = entry.collider;
    if (collider.motion) {
      // A skinned collider: its vertices move over the tick; this substep covers [f0, f1] of it.
      collider.motion_start = static_cast<float>(f0);
      collider.motion_end = static_cast<float>(f1);
      colliders_.push_back(collider);
      continue;
    }
    const Transform3D &current = collider_current_[entry.shape_id].xform;
    const auto prev_it = collider_previous_.find(entry.shape_id);
    const Transform3D previous = prev_it != collider_previous_.end() ? prev_it->second.xform : current;
    collider.previous = to_nedo(previous.interpolate_with(current, static_cast<real_t>(f0)));
    collider.current = to_nedo(previous.interpolate_with(current, static_cast<real_t>(f1)));
    colliders_.push_back(collider);
  }
  for (const TickBody &entry : tick_bodies_) {
    if (entry.motion) {
      // A skinned collider's part: its vertices move over the tick; this substep covers [f0, f1].
      nedo::DatBody body;
      body.key = entry.key;
      body.mesh = entry.mesh;
      body.surface = entry.surface;
      body.motion = entry.motion;
      body.motion_start = static_cast<float>(f0);
      body.motion_end = static_cast<float>(f1);
      dat_bodies_.push_back(body);
      continue;
    }
    const Transform3D &current = collider_current_[entry.shape_id].xform;
    const auto prev_it = collider_previous_.find(entry.shape_id);
    const Transform3D previous = prev_it != collider_previous_.end() ? prev_it->second.xform : current;
    nedo::DatBody body;
    body.key = entry.shape_id;
    body.mesh = entry.mesh;
    body.start = to_nedo(previous.interpolate_with(current, static_cast<real_t>(f0)));
    body.target = to_nedo(previous.interpolate_with(current, static_cast<real_t>(f1)));
    dat_bodies_.push_back(body);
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
  attachments_.clear();
  const auto f = static_cast<float>(fraction);
  for (const Placed &where : placed_) {
    const NedoDeformable3D *member = where.body;
    const auto offset = static_cast<int32_t>(where.offset);
    const Transform3D xform =
        member->node_previous_.interpolate_with(member->node_current_, static_cast<real_t>(fraction));
    hard_targets(*member, fraction);
    for (const int32_t p : member->pin_indices_) {
      const auto v = static_cast<size_t>(p);
      const nedo::Vec3 target = to_nedo(xform.xform(to_godot(member->rest_local_[v])));
      if (v < member->solver_hard_.size() && member->solver_hard_[v] != 0) {
        // A hard surface attachment (on a pin, it wins); if it was just detached, its pin until
        // the group is rebuilt.
        pin_targets_.push_back(v < hard_set_.size() && hard_set_[v] != 0 ? hard_target_[v] : target);
      } else if (member->pin_stiffness_ > 0.0F) {
        attachments_.add(offset + p, target, member->pin_stiffness_);
      } else {
        pin_targets_.push_back(target);
      }
    }
    const nedo::Attachments &script = member->script_springs_;
    for (size_t a = 0; a < script.size(); ++a) {
      if (static_cast<size_t>(script.vertices[a]) < where.count) {
        attachments_.add(offset + script.vertices[a], script.targets[a], script.stiffness[a]);
      }
    }
    // Surface attachments: their points on the collider at this substep's end. Each spring is
    // linear up to two DAT motion budgets of stretch (1.7 cm at the default query radius; normal
    // tracking stays far below) and pulls no harder beyond, so a target that jumps without a reset
    // (a teleport; a reset carries the body along instead) is reached over a few ticks rather than
    // tearing the body apart.
    const float reach = 2.0F * member->config_.dat.budget_radius();
    for (const NedoDeformable3D::SurfaceAttachment &a : member->surface_attachments_) {
      if (a.hard()) {
        continue; // hard_targets
      }
      auto *node = Object::cast_to<NedoSkinnedCollider3D>(ObjectDB::get_instance(ObjectID(a.collider)));
      const auto seen = collider_previous_.find(a.collider);
      if (node == nullptr || node->surface_generation() != a.generation ||
          !node->surface_at(seen != collider_previous_.end() ? seen->second.serial : 0, f, surface_scratch_)) {
        if (!a.warned) {
          a.warned = true;
          UtilityFunctions::push_warning(vformat("NeDO: %s \"%s\": a surface attachment's collider was freed or "
                                                 "rebuilt; attach_to() it again.",
                                                 member->get_class(), member->get_name()));
        }
        continue;
      }
      a.last_targets.resize(a.bindings.size());
      for (size_t i = 0; i < a.bindings.size(); ++i) {
        const nedo::SurfaceBinding &b = a.bindings[i];
        a.last_targets[i] = nedo::surface_target(surface_scratch_, b);
        if (static_cast<size_t>(b.vertex) < where.count && a.stiffness > 0.0F) {
          attachments_.add(offset + b.vertex, a.last_targets[i], a.stiffness, reach);
        }
      }
    }
    const NedoDeformable3D::GrabState &grab = member->grab_;
    if (grab.phase == NedoDeformable3D::GrabPhase::Active && !grab.vertices.empty()) {
      double mass = 0.0;
      for (const float m : member->model_.vertex_mass) {
        mass += m;
      }
      const auto k = static_cast<float>(member->grab_stiffness_ * mass / static_cast<double>(grab.vertices.size()));
      const nedo::Vec3 drag = grab.drag_previous + f * (grab.drag_current - grab.drag_previous);
      for (size_t i = 0; i < grab.vertices.size(); ++i) {
        attachments_.add(offset + grab.vertices[i], drag + grab.offsets[i], k, member->grab_reach_);
      }
    }
  }
}

void BodyGroup::hard_targets(const NedoDeformable3D &member, double fraction) {
  const size_t count = member.model_.vertex_count();
  hard_set_.assign(count, 0);
  hard_target_.resize(count);
  for (const NedoDeformable3D::SurfaceAttachment &a : member.surface_attachments_) {
    if (!a.hard()) {
      continue;
    }
    auto *node = Object::cast_to<NedoSkinnedCollider3D>(ObjectDB::get_instance(ObjectID(a.collider)));
    const auto seen = collider_previous_.find(a.collider);
    const bool live = node != nullptr && node->surface_generation() == a.generation &&
                      node->surface_at(seen != collider_previous_.end() ? seen->second.serial : 0,
                                       static_cast<float>(fraction), surface_scratch_);
    if (!live && !a.warned) {
      a.warned = true;
      UtilityFunctions::push_warning(vformat("NeDO: %s \"%s\": a surface attachment's collider was freed or "
                                             "rebuilt; its hard-attached vertices stay where they are. attach_to() "
                                             "it again.",
                                             member.get_class(), member.get_name()));
    }
    if (live) {
      a.last_targets.resize(a.bindings.size());
    }
    for (size_t i = 0; i < a.bindings.size() && i < a.last_targets.size(); ++i) {
      const auto v = static_cast<size_t>(a.bindings[i].vertex);
      if (v >= count) {
        continue;
      }
      if (live) {
        a.last_targets[i] = nedo::surface_target(surface_scratch_, a.bindings[i]);
      }
      hard_set_[v] = 1;
      hard_target_[v] = a.last_targets[i];
    }
  }
}

namespace {
constexpr float kCarryThreshold = 1e-4F; // a jump smaller than this (m) leaves the body as it is
} // namespace

void BodyGroup::carry_attached() {
  // A body attached to a collider that jumped this tick (a reset or an animation cut: the group
  // sees no motion between its samples) jumps with it: the rigid motion that best takes its
  // attached vertices' last targets to their new ones moves the whole body, at rest. Its springs or
  // hard pins then start from where they belong instead of dragging it across.
  std::vector<std::pair<const Placed *, nedo::RigidTransform>> moves;
  for (const Placed &where : placed_) {
    std::vector<nedo::Vec3> from;
    std::vector<nedo::Vec3> to;
    float moved = 0.0F;
    for (const NedoDeformable3D::SurfaceAttachment &a : where.body->surface_attachments_) {
      const auto current = collider_current_.find(a.collider);
      if (current == collider_current_.end()) {
        continue;
      }
      // No sample seen before (a new or rebuilt group): compare the targets themselves.
      const auto previous = collider_previous_.find(a.collider);
      const uint64_t seen = previous != collider_previous_.end() ? previous->second.serial : 0;
      const uint64_t sample = current->second.serial;
      auto *node = Object::cast_to<NedoSkinnedCollider3D>(ObjectDB::get_instance(ObjectID(a.collider)));
      if ((seen != 0 && (sample == seen || sample == seen + 1)) || node == nullptr ||
          node->surface_generation() != a.generation || a.last_targets.size() != a.bindings.size() ||
          !node->surface_at(seen, 1.0F, surface_scratch_)) {
        continue;
      }
      for (size_t i = 0; i < a.bindings.size(); ++i) {
        from.push_back(a.last_targets[i]);
        to.push_back(nedo::surface_target(surface_scratch_, a.bindings[i]));
        moved = std::max(moved, nedo::length(to.back() - from.back()));
      }
    }
    if (moved > kCarryThreshold) {
      moves.emplace_back(&where, nedo::fit_rigid_motion(from, to));
    }
  }
  if (moves.empty()) {
    return;
  }
  nedo::SolverState all = full_state(); // on the GPU a read back: only on such a jump
  nedo::SolverState state;
  state.positions = std::move(all.positions);
  state.velocity = std::move(all.velocity);
  state.previous_velocity = all.previous_velocity.empty() ? state.velocity : std::move(all.previous_velocity);
  for (const auto &[where, move] : moves) {
    for (size_t i = where->offset; i < where->offset + where->count && i < state.positions.size(); ++i) {
      state.positions[i] = move.apply(state.positions[i]);
      state.velocity[i] = nedo::Vec3{};
      state.previous_velocity[i] = nedo::Vec3{};
    }
  }
  set_full_state(state); // empty history and snapshot: both start over
}

bool BodyGroup::attachments_moved(const NedoDeformable3D *member) const {
  for (const NedoDeformable3D::SurfaceAttachment &a : member->surface_attachments_) {
    const auto previous = collider_previous_.find(a.collider);
    const auto current = collider_current_.find(a.collider);
    if (previous == collider_previous_.end() || current == collider_current_.end() ||
        !previous->second.same(current->second)) {
      return true;
    }
  }
  return false;
}

void BodyGroup::resolve_grabs() {
  for (const Placed &where : placed_) {
    NedoDeformable3D *member = where.body;
    NedoDeformable3D::GrabState &grab = member->grab_;
    using Phase = NedoDeformable3D::GrabPhase;
    nedo::PickResult pick;
    bool arrived = false;
    if (grab.phase == Phase::Requested) {
      if (gpu_) {
        if (!member->gpu_pick_) {
          member->gpu_pick_ = GpuPick::create(*gpu_, member->model_.faces, where.offset, where.count);
        }
        String error;
        if (member->gpu_pick_->request(*gpu_, grab.origin, grab.direction, member->grab_radius_, error)) {
          grab.phase = Phase::Waiting;
        } else {
          member->last_error_ = member->get_class() + ": " + error;
          grab.phase = Phase::None;
        }
      } else {
        std::vector<nedo::Vec3> positions;
        slice_into(positions, cpu_->positions(), where.offset, where.count);
        pick = nedo::ray_pick(positions, member->model_.faces, grab.origin, grab.direction, member->grab_radius_,
                              GpuPick::kCapacity);
        arrived = true;
      }
    } else if (grab.phase == Phase::Waiting && member->gpu_pick_) {
      arrived = member->gpu_pick_->poll(pick);
    }
    if (arrived) {
      if (pick.hit) {
        grab.phase = Phase::Active;
        grab.point = pick.point;
        grab.distance = pick.distance;
        grab.vertices = pick.vertices;
        grab.offsets.clear();
        for (const nedo::Vec3 &p : pick.positions) {
          grab.offsets.push_back(p - pick.point);
        }
        if (!grab.dragged) {
          grab.drag = pick.point; // else keep a drag_to() made while the pick was on its way
        }
        grab.drag_previous = pick.point;
        grab.drag_current = pick.point;
        member->emit_signal("grabbed", to_godot(pick.point), pick.distance);
      } else {
        grab.phase = Phase::None;
        member->emit_signal("grab_missed");
      }
    }
    if (grab.phase == Phase::Active) {
      const bool valid = std::all_of(grab.vertices.begin(), grab.vertices.end(),
                                     [&](int32_t v) { return static_cast<size_t>(v) < where.count; });
      if (!valid) {
        member->grab_ = NedoDeformable3D::GrabState{}; // the body was rebuilt with fewer vertices
        continue;
      }
      grab.drag_previous = grab.drag_current;
      grab.drag_current = grab.drag;
    }
  }
}

// ------------------------------------------------------------------------------------------------
// Per-body access
// ------------------------------------------------------------------------------------------------

std::vector<nedo::Vec3> BodyGroup::positions(const NedoDeformable3D *body) const {
  const Placed *where = placed(body);
  if (where == nullptr && is_parked(body) && body->handover_) {
    return body->handover_->positions; // parked (since the last build)
  }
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

bool BodyGroup::recover(uint64_t collider) {
  String error;
  auto *node = Object::cast_to<NedoSkinnedCollider3D>(ObjectDB::get_instance(ObjectID(collider)));
  if (collider == 0 || node == nullptr || !ensure_built(error)) {
    return false;
  }
  nedo::SolverState all = full_state();
  nedo::SolverState state;
  state.positions = std::move(all.positions);
  state.velocity = std::move(all.velocity);
  state.previous_velocity = all.previous_velocity.empty() ? state.velocity : std::move(all.previous_velocity);
  std::vector<NedoDeformable3D *> placed_members;
  float blend = 0.0F;
  for (NedoDeformable3D *member : members_) {
    const Placed *where = placed(member);
    if (where == nullptr || member->recovery_.collider != collider) {
      continue;
    }
    const std::vector<nedo::Vec3> start = member->start_world_positions();
    if (start.size() != where->count) {
      continue;
    }
    for (size_t i = 0; i < where->count; ++i) {
      state.positions[where->offset + i] = start[i];
      state.velocity[where->offset + i] = nedo::Vec3{};
      state.previous_velocity[where->offset + i] = nedo::Vec3{};
    }
    blend = std::max(blend, member->recover_blend_time_);
    placed_members.push_back(member);
  }
  if (placed_members.empty()) {
    return false;
  }
  wake();
  set_full_state(state); // empty history and snapshot; the colliders' copies start over
  node->begin_rest_blend();
  blend_collider_ = collider;
  blend_time_ = blend;
  blend_elapsed_ = 0.0;
  if (blend <= 0.0F) {
    node->set_rest_blend(1.0F);
    blend_collider_ = 0;
  }
  for (NedoDeformable3D *member : placed_members) {
    member->release(); // a grab would pull it straight back where it was
    member->crossed_time_ = 0.0;
    ++member->recovery_count_;
    for (NedoDeformable3D::SurfaceAttachment &a : member->surface_attachments_) {
      a.last_targets.clear(); // nothing to carry along from before the jump
    }
  }
  for (NedoDeformable3D *member : placed_members) {
    member->update_render_mesh();
    member->emit_signal("recovered");
  }
  return true;
}

void BodyGroup::advance_recovery_blend(double seconds) {
  if (blend_collider_ == 0) {
    return;
  }
  auto *node = Object::cast_to<NedoSkinnedCollider3D>(ObjectDB::get_instance(ObjectID(blend_collider_)));
  blend_elapsed_ += seconds;
  const double t = blend_time_ > 0.0 ? std::min(blend_elapsed_ / blend_time_, 1.0) : 1.0;
  if (node != nullptr) {
    node->set_rest_blend(static_cast<float>(t * t * (3.0 - 2.0 * t))); // eased in and out
  }
  if (t >= 1.0 || node == nullptr) {
    blend_collider_ = 0;
  }
}

void BodyGroup::update_recovery(int substeps) {
  const bool any = std::any_of(members_.begin(), members_.end(), [](const NedoDeformable3D *m) {
    return m->recover_crossings_ && m->recovery_.collider != 0;
  });
  if (!any || blend_collider_ != 0) { // none, or still blending in after a recovery
    recovery_clock_ = 0.0;
    return;
  }
  const double seconds = substeps * static_cast<double>(members_[0]->physics_.dt);
  recovery_clock_ += seconds;
  if (recovery_clock_ + 1e-9 < kRecoveryCheck) {
    return;
  }
  const double interval = recovery_clock_;
  recovery_clock_ = 0.0;
  uint64_t due = 0;
  std::vector<nedo::Vec3> surface;
  for (NedoDeformable3D *member : members_) {
    const NedoDeformable3D::RecoveryBinding &r = member->recovery_;
    if (!member->recover_crossings_ || r.collider == 0) {
      member->crossed_time_ = 0.0;
      continue;
    }
    auto *node = Object::cast_to<NedoSkinnedCollider3D>(ObjectDB::get_instance(ObjectID(r.collider)));
    const std::vector<std::array<int32_t, 3>> *faces = node != nullptr ? node->surface_faces() : nullptr;
    const uint64_t sample = node != nullptr && node->surface_generation() == r.generation ? node->sample() : 0;
    if (faces == nullptr || sample == 0 || !node->surface_at(sample, 1.0F, surface)) {
      member->crossed_time_ = 0.0;
      continue;
    }
    const std::vector<nedo::Vec3> cloth = positions(member);
    if (cloth.size() != member->model_.vertex_count()) {
      continue;
    }
    const size_t crossings =
        nedo::count_crossings(cloth, member->model_.faces, member->model_.edges, surface, *faces, r.surface_edges);
    member->crossed_time_ = crossings > 0 ? member->crossed_time_ + interval : 0.0;
    if (crossings > 0 && member->crossed_time_ + 1e-6 >= member->recover_time_) {
      due = r.collider;
    }
  }
  if (due != 0) {
    recover(due);
  }
}

void BodyGroup::set_positions(const NedoDeformable3D *body, const std::vector<nedo::Vec3> &positions) {
  const auto parked = find_parked(body);
  if (parked != parked_.end()) {
    unpark(static_cast<size_t>(parked - parked_.begin()));
    String error;
    if (!ensure_built(error)) {
      return;
    }
  }
  const Placed *where = placed(body);
  if (where == nullptr || positions.size() != where->count) {
    return;
  }
  wake();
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
