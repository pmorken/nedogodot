#include "nedo_deformable_3d.h"

#include <algorithm>
#include <chrono>
#include <cmath>

#include <godot_cpp/classes/box_shape3d.hpp>
#include <godot_cpp/classes/capsule_shape3d.hpp>
#include <godot_cpp/classes/collision_object3d.hpp>
#include <godot_cpp/classes/collision_shape3d.hpp>
#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/scene_tree.hpp>
#include <godot_cpp/classes/sphere_shape3d.hpp>
#include <godot_cpp/classes/window.hpp>
#include <godot_cpp/classes/world_boundary_shape3d.hpp>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/utility_functions.hpp>

#include "contact_detection.h"
#include "godot_convert.h"
#include "godot_parallel.h"
#include "gpu_cloth_backend.h"
#include "weights_cache.h"

namespace godot {

namespace {

using Clock = std::chrono::steady_clock;

// Margin around the last read-back world bounds for the culling box: the bounds arrive a frame or
// two late, and cloth can move about 0.2 m per frame in free fall.
constexpr real_t kCullMargin = 0.5;

// Converts a supported Shape3D into a core collider (pose filled in by the caller).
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
    out.shape = nedo::ColliderShape::Plane;
    const Plane plane = boundary->get_plane();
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

} // namespace

NedoDeformable3D::NedoDeformable3D() { set_physics_process(true); }

NedoDeformable3D::~NedoDeformable3D() = default;

bool NedoDeformable3D::is_editor() { return Engine::get_singleton()->is_editor_hint(); }

// ------------------------------------------------------------------------------------------------
// Setup
// ------------------------------------------------------------------------------------------------

void NedoDeformable3D::_ready() {
  if (is_editor()) {
    update_editor_preview();
    return;
  }
  ensure_ready();
}

bool NedoDeformable3D::build_model() {
  last_error_ = get_class() + ": build_model is not implemented";
  return false;
}

Transform3D NedoDeformable3D::build_transform() {
  // Rest shape in world scale (rotation/translation do not matter; scale does).
  return is_inside_tree() ? get_global_transform() : Transform3D();
}

bool NedoDeformable3D::ensure_ready() {
  if (!dirty_ && (solver_ || gpu_)) {
    return true;
  }
  last_error_ = String();
  const String missing = source_error();
  if (!missing.is_empty()) {
    last_error_ = get_class() + ": " + missing;
    return false;
  }
  String error;
  weights_ = load_weights_cached(weights_path_, error);
  if (!weights_) {
    last_error_ = get_class() + ": " + error;
    UtilityFunctions::push_error(last_error_);
    dirty_ = false; // do not retry every frame; property changes mark dirty again
    return false;
  }
  if (!build_model()) {
    UtilityFunctions::push_error(last_error_);
    dirty_ = false;
    return false;
  }
  node_previous_ = build_transform();
  node_current_ = node_previous_;
  rebuild_solver();
  dirty_ = false;
  update_render_mesh();
  return true;
}

void NedoDeformable3D::rebuild_solver() {
  nedo::PhysicsParams physics = physics_;
  physics.gravity *= gravity_scale_;
  pin_indices_.clear();
  for (size_t v = 0; v < model_.pinned.size(); ++v) {
    if (model_.pinned[v] != 0) {
      pin_indices_.push_back(static_cast<int32_t>(v));
    }
  }
  solver_.reset();
  release_gpu();
  if (backend_ == BACKEND_GPU) {
    String error = "this body type has no GPU path yet";
    if (supports_gpu()) {
      GpuClothBackend::RenderSource render;
      render.render_to_sim = &render_to_sim_;
      render.faces_clockwise = faces_clockwise_;
      if (!embedded_surfaces_.empty()) {
        render.embedding = &render_embedding_;
        render.rest_normals = &render_rest_normals_;
      }
      gpu_ = GpuClothBackend::create(model_, *weights_, physics, config_, render, error);
    }
    if (!gpu_) {
      static bool warned = false; // once per run: every body falls back for the same reason
      if (!warned) {
        UtilityFunctions::push_warning(get_class() + ": GPU backend unavailable, using the CPU: " + error);
        warned = true;
      }
    }
  }
  if (!gpu_) {
    solver_ = std::make_unique<nedo::ClothSolver>(model_, *weights_, physics, config_);
    solver_->set_parallel(make_worker_pool_parallel(32));
    solver_->reset(model_.rest, std::vector<nedo::Vec3>(model_.vertex_count()));
  }
  if (handover_ && handover_->positions.size() == model_.vertex_count()) {
    if (gpu_) {
      gpu_->solver().set_state(*handover_);
    } else {
      solver_->set_state(*handover_);
    }
  }
  handover_.reset();
  collider_previous_.clear();
  last_stats_ = Dictionary();
}

void NedoDeformable3D::release_gpu() {
  if (!gpu_) {
    return;
  }
  if (user_material_override_.is_valid() || gpu_->is_gpu_material(get_material_override())) {
    set_material_override(user_material_override_);
  }
  user_material_override_.unref();
  override_hidden_ = false;
  if (gpu_render_mesh_ && render_mesh_.is_valid()) {
    render_mesh_->clear_surfaces();
    render_mesh_->set_custom_aabb(AABB());
  }
  gpu_render_mesh_ = false;
  gpu_.reset();
}

NedoDeformable3D::Backend NedoDeformable3D::get_active_backend() const { return gpu_ ? BACKEND_GPU : BACKEND_CPU; }

void NedoDeformable3D::set_backend(Backend backend) {
  if (backend == backend_) {
    return;
  }
  backend_ = backend;
  keep_state_for_rebuild();
  mark_dirty();
}

void NedoDeformable3D::keep_state_for_rebuild() {
  if (!dirty_ && (solver_ || gpu_)) {
    handover_ = std::make_unique<nedo::SolverState>(gpu_ ? gpu_->solver().state() : solver_->state());
  }
}

void NedoDeformable3D::replace_running_model(const nedo::ClothModel &model) {
  model_ = model;
  if (gpu_) {
    gpu_->solver().set_model(model);
  } else if (solver_) {
    solver_->mutable_model() = model;
  }
}

nedo::SolverConfig *NedoDeformable3D::live_config() {
  if (gpu_) {
    return &gpu_->solver().config();
  }
  return solver_ ? &solver_->config() : nullptr;
}

nedo::PhysicsParams *NedoDeformable3D::live_physics() {
  if (gpu_) {
    return &gpu_->solver().physics();
  }
  return solver_ ? &solver_->physics() : nullptr;
}

void NedoDeformable3D::reset_simulation() {
  dirty_ = true;
  ensure_ready();
}

// ------------------------------------------------------------------------------------------------
// Stepping
// ------------------------------------------------------------------------------------------------

void NedoDeformable3D::_physics_process(double delta) {
  if (is_editor() || !simulating_ || !ensure_ready()) {
    return;
  }
  const int substeps = substeps_ > 0 ? substeps_ : std::max(1, static_cast<int>(std::lround(delta / physics_.dt)));
  node_previous_ = node_current_;
  node_current_ = get_global_transform();
  collider_previous_ = collider_current_;
  collider_current_.clear();

  const auto start = Clock::now();
  for (int s = 0; s < substeps; ++s) {
    gather_colliders(static_cast<double>(s) / substeps, static_cast<double>(s + 1) / substeps);
    update_pin_targets(static_cast<double>(s + 1) / substeps);
    step_once();
  }
  finish_tick(std::chrono::duration<double, std::milli>(Clock::now() - start).count(), substeps);
}

void NedoDeformable3D::finish_tick(double ms, int substeps) {
  if (gpu_) {
    String error;
    if (!gpu_->finish_tick(error)) {
      last_error_ = get_class() + ": " + error;
    }
    String warning;
    if (!gpu_->poll(last_stats_, warning)) {
      static bool warned = false;
      if (!warned) {
        UtilityFunctions::push_warning(warning);
        warned = true;
      }
    }
  }
  last_stats_["backend"] = gpu_ ? "GPU" : "CPU";
  last_stats_["substeps"] = substeps;
  last_stats_["frame_ms"] = ms; // GPU: CPU time spent recording (the GPU work runs later)
  last_stats_["step_ms"] = substeps > 0 ? ms / substeps : 0.0;
  update_render_mesh();
}

bool NedoDeformable3D::simulate_steps(int count) {
  if (!ensure_ready()) {
    return false;
  }
  node_previous_ = node_current_;
  if (is_inside_tree()) {
    node_current_ = get_global_transform();
  }
  collider_previous_ = collider_current_;
  collider_current_.clear();
  const auto start = Clock::now();
  for (int s = 0; s < count; ++s) {
    const double f1 = static_cast<double>(s + 1) / count;
    gather_colliders(static_cast<double>(s) / count, f1);
    update_pin_targets(f1);
    step_once();
  }
  finish_tick(std::chrono::duration<double, std::milli>(Clock::now() - start).count(), count);
  return true;
}

void NedoDeformable3D::gather_colliders(double f0, double f1) {
  colliders_.clear();
  if (!is_inside_tree()) {
    return;
  }
  if (collider_current_.empty()) {
    std::vector<CollisionShape3D *> shapes;
    collect_shapes(get_tree()->get_root(), collision_mask_, shapes);
    for (CollisionShape3D *shape : shapes) {
      collider_current_[shape->get_instance_id()] = shape->get_global_transform();
    }
  }
  for (const auto &[id, current] : collider_current_) {
    auto *shape = Object::cast_to<CollisionShape3D>(ObjectDB::get_instance(id));
    if (shape == nullptr) {
      continue;
    }
    nedo::Collider collider;
    if (!shape_to_collider(shape->get_shape(), collider)) {
      continue;
    }
    const auto prev_it = collider_previous_.find(id);
    const Transform3D previous = prev_it != collider_previous_.end() ? prev_it->second : current;
    collider.previous = to_nedo(previous.interpolate_with(current, static_cast<real_t>(f0)));
    collider.current = to_nedo(previous.interpolate_with(current, static_cast<real_t>(f1)));
    colliders_.push_back(collider);
  }
}

void NedoDeformable3D::update_pin_targets(double fraction) {
  const auto &pins = pin_indices_;
  pin_targets_.resize(pins.size());
  const Transform3D xform = node_previous_.interpolate_with(node_current_, static_cast<real_t>(fraction));
  for (size_t p = 0; p < pins.size(); ++p) {
    pin_targets_[p] = to_nedo(xform.xform(to_godot(rest_local_[static_cast<size_t>(pins[p])])));
  }
}

void NedoDeformable3D::step_once() {
  nedo::PhysicsParams *physics = live_physics();
  physics->gravity = 9.81F * gravity_scale_;
  physics->external_acceleration = to_nedo(external_acceleration_);
  nedo::StepControl control;
  control.pin_targets = &pin_targets_;
  control.colliders = &colliders_;
  if (gpu_) {
    String error;
    if (!gpu_->step(control, error)) {
      last_error_ = get_class() + ": " + error;
    }
    last_stats_["iterations"] = config_.iterations;
    last_stats_["colliders"] = static_cast<int64_t>(colliders_.size());
    return;
  }
  const nedo::StepStats stats = solver_->step(control);
  last_stats_["vt_pairs"] = static_cast<int64_t>(stats.vt_pairs);
  last_stats_["ee_pairs"] = static_cast<int64_t>(stats.ee_pairs);
  last_stats_["detections"] = stats.detections;
  last_stats_["truncated_vertices"] = static_cast<int64_t>(stats.truncated_vertices);
  last_stats_["iterations"] = stats.iterations;
  last_stats_["colliders"] = static_cast<int64_t>(colliders_.size());
}

// ------------------------------------------------------------------------------------------------
// Rendering
// ------------------------------------------------------------------------------------------------

void NedoDeformable3D::update_render_mesh() {
  if (gpu_) {
    update_gpu_render();
    return;
  }
  if (solver_ && !embedded_surfaces_.empty()) {
    update_embedded_render();
    return;
  }
  if (!solver_ || render_arrays_.is_empty()) {
    return;
  }
  const std::vector<nedo::Vec3> &world = solver_->positions();
  const Transform3D to_local = is_inside_tree() ? get_global_transform().affine_inverse() : Transform3D();

  // Area-weighted vertex normals on the simulated mesh, pointing out of the front faces.
  const float sign = faces_clockwise_ ? -1.0F : 1.0F;
  std::vector<nedo::Vec3> normals(world.size());
  for (const auto &f : model_.faces) {
    const nedo::Vec3 &a = world[static_cast<size_t>(f[0])];
    const nedo::Vec3 &b = world[static_cast<size_t>(f[1])];
    const nedo::Vec3 &c = world[static_cast<size_t>(f[2])];
    const nedo::Vec3 n = nedo::cross(b - a, c - a) * sign;
    for (const int32_t v : f) {
      normals[static_cast<size_t>(v)] += n;
    }
  }

  PackedVector3Array vertices;
  PackedVector3Array vertex_normals;
  vertices.resize(static_cast<int64_t>(render_to_sim_.size()));
  vertex_normals.resize(static_cast<int64_t>(render_to_sim_.size()));
  const Basis normal_basis = to_local.basis.inverse().transposed();
  for (size_t r = 0; r < render_to_sim_.size(); ++r) {
    const auto s = static_cast<size_t>(render_to_sim_[r]);
    vertices.set(static_cast<int64_t>(r), to_local.xform(to_godot(world[s])));
    vertex_normals.set(static_cast<int64_t>(r), (normal_basis.xform(to_godot(normals[s]))).normalized());
  }
  Array arrays = render_arrays_.duplicate();
  arrays[Mesh::ARRAY_VERTEX] = vertices;
  arrays[Mesh::ARRAY_NORMAL] = vertex_normals;
  arrays[Mesh::ARRAY_TANGENT] = Variant(); // stale after deformation

  if (render_mesh_.is_null()) {
    render_mesh_.instantiate();
  }
  render_mesh_->clear_surfaces();
  render_mesh_->add_surface_from_arrays(Mesh::PRIMITIVE_TRIANGLES, arrays);
  render_mesh_->surface_set_material(0, source_material());
  if (get_mesh() != render_mesh_) {
    set_mesh(render_mesh_);
  }
}

// Embedded mesh (CPU): every vertex at its weighted tet corners; normals and tangents turned by
// the local deformation gradient.
void NedoDeformable3D::update_embedded_render() {
  const std::vector<nedo::Vec3> &world = solver_->positions();
  std::vector<nedo::Mat3Columns> vertex_f;
  if (!render_rest_normals_.empty() || !render_rest_tangents_.empty()) {
    nedo::vertex_deformation(model_, world, vertex_f);
  }
  std::vector<nedo::Vec3> positions;
  std::vector<nedo::Vec3> normals;
  std::vector<nedo::Vec3> tangents;
  nedo::skin_points(render_embedding_, world, vertex_f, render_rest_normals_, render_rest_tangents_, positions, normals,
                    tangents);
  const Transform3D to_local = is_inside_tree() ? get_global_transform().affine_inverse() : Transform3D();
  const Basis normal_basis = to_local.basis.inverse().transposed();

  if (render_mesh_.is_null()) {
    render_mesh_.instantiate();
  }
  render_mesh_->clear_surfaces();
  size_t offset = 0;
  for (size_t s = 0; s < embedded_surfaces_.size(); ++s) {
    Array arrays = embedded_surfaces_[s].duplicate();
    PackedVector3Array vertices = arrays[Mesh::ARRAY_VERTEX];
    const int64_t count = vertices.size();
    for (int64_t i = 0; i < count; ++i) {
      vertices.set(i, to_local.xform(to_godot(positions[offset + static_cast<size_t>(i)])));
    }
    arrays[Mesh::ARRAY_VERTEX] = vertices;
    if (!normals.empty()) {
      PackedVector3Array vertex_normals;
      vertex_normals.resize(count);
      for (int64_t i = 0; i < count; ++i) {
        vertex_normals.set(i, normal_basis.xform(to_godot(normals[offset + static_cast<size_t>(i)])).normalized());
      }
      arrays[Mesh::ARRAY_NORMAL] = vertex_normals;
    }
    PackedFloat32Array vertex_tangents = arrays[Mesh::ARRAY_TANGENT];
    if (!tangents.empty() && vertex_tangents.size() == count * 4) {
      for (int64_t i = 0; i < count; ++i) {
        const Vector3 t = to_local.basis.xform(to_godot(tangents[offset + static_cast<size_t>(i)])).normalized();
        vertex_tangents.set(i * 4, static_cast<float>(t.x));
        vertex_tangents.set(i * 4 + 1, static_cast<float>(t.y));
        vertex_tangents.set(i * 4 + 2, static_cast<float>(t.z));
      }
      arrays[Mesh::ARRAY_TANGENT] = vertex_tangents;
    }
    render_mesh_->add_surface_from_arrays(Mesh::PRIMITIVE_TRIANGLES, arrays);
    const Ref<Material> material = embedded_materials_[s];
    render_mesh_->surface_set_material(static_cast<int32_t>(s), material.is_valid() ? material : source_material());
    offset += static_cast<size_t>(count);
  }
  if (get_mesh() != render_mesh_) {
    set_mesh(render_mesh_);
  }
}

// GPU: the mesh keeps its rest-pose arrays; the material's vertex shader places every vertex from
// the textures render_output writes. Only the materials and the culling box change here.
void NedoDeformable3D::update_gpu_render() {
  const bool embedded = !embedded_surfaces_.empty();
  if (!embedded && render_arrays_.is_empty()) {
    return;
  }
  if (render_mesh_.is_null()) {
    render_mesh_.instantiate();
  }
  if (!gpu_render_mesh_) {
    render_mesh_->clear_surfaces();
    for (const Array &source : embedded ? embedded_surfaces_ : std::vector<Array>{render_arrays_}) {
      Array arrays = source.duplicate();
      arrays[Mesh::ARRAY_TANGENT] = Variant(); // stale after deformation
      render_mesh_->add_surface_from_arrays(Mesh::PRIMITIVE_TRIANGLES, arrays);
    }
    gpu_render_mesh_ = true;
  }
  // material_override wins over the surface materials, so it is swapped for its GPU version while
  // the GPU backend runs (and restored by release_gpu).
  const Ref<Material> override_material = get_material_override();
  if (override_material.is_valid() && !gpu_->is_gpu_material(override_material)) {
    user_material_override_ = override_material;
  } else if (override_material.is_null() && !override_hidden_) {
    user_material_override_.unref();
  }
  if (embedded) {
    // Each surface reads its own range of the textures, so even an override becomes one material
    // per surface (the override itself is hidden while the GPU backend runs).
    if (user_material_override_.is_valid() && override_material.is_valid()) {
      set_material_override(Ref<Material>());
      override_hidden_ = true;
    }
    int64_t offset = 0;
    for (size_t s = 0; s < embedded_surfaces_.size(); ++s) {
      Ref<Material> source = user_material_override_;
      if (source.is_null()) {
        source = embedded_materials_[s].is_valid() ? embedded_materials_[s] : source_material();
      }
      const Ref<Material> material = gpu_->material_for(source, offset);
      const auto surface = static_cast<int32_t>(s);
      if (render_mesh_->surface_get_material(surface) != material) {
        render_mesh_->surface_set_material(surface, material);
      }
      offset += PackedVector3Array(embedded_surfaces_[s][Mesh::ARRAY_VERTEX]).size();
    }
  } else if (user_material_override_.is_valid()) {
    const Ref<Material> material = gpu_->material_for(user_material_override_);
    if (get_material_override() != material) {
      set_material_override(material);
    }
  } else {
    const Ref<Material> material = gpu_->material_for(source_material());
    if (render_mesh_->surface_get_material(0) != material) {
      render_mesh_->surface_set_material(0, material);
    }
  }
  if (get_mesh() != render_mesh_) {
    set_mesh(render_mesh_);
  }
  // Culling box in local space around the (late) world bounds; the rest shape until they arrive.
  const Transform3D to_local = is_inside_tree() ? get_global_transform().affine_inverse() : Transform3D();
  AABB world;
  if (!gpu_->world_bounds(world)) {
    world = AABB(to_godot(model_.rest[0]), Vector3());
    for (const nedo::Vec3 &p : model_.rest) {
      world.expand_to(to_godot(p));
    }
  }
  const real_t margin = std::max(kCullMargin, world.get_longest_axis_size() * static_cast<real_t>(0.5));
  render_mesh_->set_custom_aabb(to_local.xform(world.grow(margin)));
}

// ------------------------------------------------------------------------------------------------
// Introspection
// ------------------------------------------------------------------------------------------------

std::vector<nedo::Vec3> NedoDeformable3D::simulated_positions() const {
  if (gpu_) {
    return gpu_->solver().positions();
  }
  return solver_ ? solver_->positions() : std::vector<nedo::Vec3>();
}

int NedoDeformable3D::pin_vertices_in_box(const AABB &local_box) {
  const PackedVector3Array vertices = source_vertices();
  PackedInt32Array pins;
  for (int64_t i = 0; i < vertices.size(); ++i) {
    if (local_box.has_point(vertices[i])) {
      pins.push_back(static_cast<int32_t>(i));
    }
  }
  set_pinned_vertices(pins);
  return static_cast<int>(pins.size());
}

int NedoDeformable3D::get_simulated_vertex_count() const { return static_cast<int>(model_.vertex_count()); }

int NedoDeformable3D::get_simulated_face_count() const { return static_cast<int>(model_.faces.size()); }

PackedVector3Array NedoDeformable3D::get_simulated_positions() const {
  PackedVector3Array out;
  for (const nedo::Vec3 &p : simulated_positions()) {
    out.push_back(to_godot(p));
  }
  return out;
}

bool NedoDeformable3D::set_simulated_positions(const PackedVector3Array &positions) {
  if (!ensure_ready()) {
    return false;
  }
  if (static_cast<size_t>(positions.size()) != model_.vertex_count()) {
    last_error_ = vformat("%s: set_simulated_positions needs %d positions, got %d", get_class(),
                          static_cast<int64_t>(model_.vertex_count()), positions.size());
    return false;
  }
  nedo::SolverState state;
  state.positions.reserve(model_.vertex_count());
  for (const Vector3 &p : positions) {
    state.positions.push_back(to_nedo(p));
  }
  state.velocity.assign(model_.vertex_count(), nedo::Vec3());
  if (gpu_) {
    gpu_->solver().set_state(state);
  } else {
    solver_->set_state(state);
  }
  update_render_mesh();
  return true;
}

Dictionary NedoDeformable3D::get_last_step_stats() const { return last_stats_; }

int NedoDeformable3D::count_self_intersections() const {
  if (!solver_ && !gpu_) {
    return 0;
  }
  return static_cast<int>(nedo::count_intersections(simulated_positions(), model_.faces, model_.edges));
}

PackedVector3Array NedoDeformable3D::get_rendered_positions() const {
  PackedVector3Array out;
  if (gpu_) {
    for (const nedo::Vec3 &p : gpu_->rendered_positions()) {
      out.push_back(to_godot(p));
    }
    return out;
  }
  if (render_mesh_.is_null()) {
    return out;
  }
  const Transform3D to_world = is_inside_tree() ? get_global_transform() : Transform3D();
  for (int32_t s = 0; s < render_mesh_->get_surface_count(); ++s) {
    const PackedVector3Array vertices = render_mesh_->surface_get_arrays(s)[Mesh::ARRAY_VERTEX];
    for (const Vector3 &v : vertices) {
      out.push_back(to_world.xform(v));
    }
  }
  return out;
}

PackedVector3Array NedoDeformable3D::get_rendered_normals() const {
  PackedVector3Array out;
  if (gpu_) {
    for (const nedo::Vec3 &n : gpu_->rendered_normals()) {
      out.push_back(to_godot(n));
    }
    return out;
  }
  if (render_mesh_.is_null()) {
    return out;
  }
  const Transform3D to_world = is_inside_tree() ? get_global_transform() : Transform3D();
  const Basis normal_basis = to_world.basis.inverse().transposed();
  for (int32_t s = 0; s < render_mesh_->get_surface_count(); ++s) {
    const PackedVector3Array normals = render_mesh_->surface_get_arrays(s)[Mesh::ARRAY_NORMAL];
    for (const Vector3 &n : normals) {
      out.push_back(normal_basis.xform(n).normalized());
    }
  }
  return out;
}

PackedStringArray NedoDeformable3D::_get_configuration_warnings() const {
  PackedStringArray warnings;
  const String missing = source_error();
  if (!missing.is_empty()) {
    warnings.push_back(missing);
  }
  return warnings;
}

// The inherited `mesh` is output (the editor preview, or the simulated mesh at runtime): hide it
// from the inspector and don't save it, so scenes store only the source.
void NedoDeformable3D::_validate_property(PropertyInfo &property) const {
  if (property.name == StringName("mesh")) {
    property.usage = PROPERTY_USAGE_NONE;
  }
}

void NedoDeformable3D::_notification(int what) {
  if (what == NOTIFICATION_ENTER_TREE && is_editor()) {
    update_editor_preview();
  }
}

// ------------------------------------------------------------------------------------------------
// Property setters
// ------------------------------------------------------------------------------------------------

void NedoDeformable3D::set_weights_path(const String &path) {
  if (path == weights_path_) {
    return;
  }
  weights_path_ = path;
  keep_state_for_rebuild(); // the optimizer history works with any weights
  mark_dirty();
}

void NedoDeformable3D::set_pinned_vertices(const PackedInt32Array &indices) {
  pinned_vertices_ = indices;
  mark_dirty();
}

void NedoDeformable3D::set_iterations(int v) {
  config_.iterations = std::clamp(v, 1, 100);
  if (nedo::SolverConfig *live = live_config()) {
    live->iterations = config_.iterations;
  }
}

void NedoDeformable3D::set_time_step(float v) {
  physics_.dt = std::clamp(v, 1.0F / 2000.0F, 1.0F / 30.0F);
  if (nedo::PhysicsParams *live = live_physics()) {
    live->dt = physics_.dt;
  }
}

void NedoDeformable3D::set_self_collision(bool v) {
  config_.self_collision = v;
  if (nedo::SolverConfig *live = live_config()) {
    live->self_collision = v;
  }
}

void NedoDeformable3D::set_contact_radius(float v) {
  physics_.cloth_contact_radius = std::max(v, 1e-5F);
  if (nedo::PhysicsParams *live = live_physics()) {
    live->cloth_contact_radius = physics_.cloth_contact_radius;
  }
}

void NedoDeformable3D::set_collider_radius(float v) {
  physics_.body_contact_radius = std::max(v, 1e-5F);
  if (nedo::PhysicsParams *live = live_physics()) {
    live->body_contact_radius = physics_.body_contact_radius;
  }
}

void NedoDeformable3D::set_collider_stiffness(float v) {
  physics_.body_contact_stiffness = std::max(v, 0.0F);
  if (nedo::PhysicsParams *live = live_physics()) {
    live->body_contact_stiffness = physics_.body_contact_stiffness;
  }
}

void NedoDeformable3D::set_contact_stiffness(float v) {
  physics_.cloth_contact_stiffness = std::max(v, 0.0F);
  if (nedo::PhysicsParams *live = live_physics()) {
    live->cloth_contact_stiffness = physics_.cloth_contact_stiffness;
  }
}

void NedoDeformable3D::set_query_radius(float v) {
  config_.dat.query_radius = std::max(v, 1e-4F);
  if (nedo::SolverConfig *live = live_config()) {
    live->dat.query_radius = config_.dat.query_radius;
  }
}

void NedoDeformable3D::set_self_contact_filter_rings(int v) {
  config_.filter_rings = std::clamp(v, 1, 4);
  mark_dirty(); // the topology filter is built with the solver
}

void NedoDeformable3D::set_damping(float v) {
  config_.damping_rate = std::max(v, 0.0F);
  if (nedo::SolverConfig *live = live_config()) {
    live->damping_rate = config_.damping_rate;
  }
}

// ------------------------------------------------------------------------------------------------
// Bindings
// ------------------------------------------------------------------------------------------------

void NedoDeformable3D::_bind_methods() {
  ClassDB::bind_method(D_METHOD("set_weights_path", "path"), &NedoDeformable3D::set_weights_path);
  ClassDB::bind_method(D_METHOD("get_weights_path"), &NedoDeformable3D::get_weights_path);
  ClassDB::bind_method(D_METHOD("set_simulating", "enabled"), &NedoDeformable3D::set_simulating);
  ClassDB::bind_method(D_METHOD("is_simulating"), &NedoDeformable3D::is_simulating);
  ClassDB::bind_method(D_METHOD("set_backend", "backend"), &NedoDeformable3D::set_backend);
  ClassDB::bind_method(D_METHOD("get_backend"), &NedoDeformable3D::get_backend);
  ClassDB::bind_method(D_METHOD("get_active_backend"), &NedoDeformable3D::get_active_backend);
  ClassDB::bind_method(D_METHOD("set_pinned_vertices", "indices"), &NedoDeformable3D::set_pinned_vertices);
  ClassDB::bind_method(D_METHOD("get_pinned_vertices"), &NedoDeformable3D::get_pinned_vertices);

  ClassDB::bind_method(D_METHOD("set_iterations", "value"), &NedoDeformable3D::set_iterations);
  ClassDB::bind_method(D_METHOD("get_iterations"), &NedoDeformable3D::get_iterations);
  ClassDB::bind_method(D_METHOD("set_time_step", "seconds"), &NedoDeformable3D::set_time_step);
  ClassDB::bind_method(D_METHOD("get_time_step"), &NedoDeformable3D::get_time_step);
  ClassDB::bind_method(D_METHOD("set_substeps", "value"), &NedoDeformable3D::set_substeps);
  ClassDB::bind_method(D_METHOD("get_substeps"), &NedoDeformable3D::get_substeps);
  ClassDB::bind_method(D_METHOD("set_self_collision", "enabled"), &NedoDeformable3D::set_self_collision);
  ClassDB::bind_method(D_METHOD("get_self_collision"), &NedoDeformable3D::get_self_collision);
  ClassDB::bind_method(D_METHOD("set_contact_radius", "value"), &NedoDeformable3D::set_contact_radius);
  ClassDB::bind_method(D_METHOD("get_contact_radius"), &NedoDeformable3D::get_contact_radius);
  ClassDB::bind_method(D_METHOD("set_collider_radius", "value"), &NedoDeformable3D::set_collider_radius);
  ClassDB::bind_method(D_METHOD("get_collider_radius"), &NedoDeformable3D::get_collider_radius);
  ClassDB::bind_method(D_METHOD("set_collider_stiffness", "value"), &NedoDeformable3D::set_collider_stiffness);
  ClassDB::bind_method(D_METHOD("get_collider_stiffness"), &NedoDeformable3D::get_collider_stiffness);
  ClassDB::bind_method(D_METHOD("set_contact_stiffness", "value"), &NedoDeformable3D::set_contact_stiffness);
  ClassDB::bind_method(D_METHOD("get_contact_stiffness"), &NedoDeformable3D::get_contact_stiffness);
  ClassDB::bind_method(D_METHOD("set_query_radius", "value"), &NedoDeformable3D::set_query_radius);
  ClassDB::bind_method(D_METHOD("get_query_radius"), &NedoDeformable3D::get_query_radius);
  ClassDB::bind_method(D_METHOD("set_self_contact_filter_rings", "rings"),
                       &NedoDeformable3D::set_self_contact_filter_rings);
  ClassDB::bind_method(D_METHOD("get_self_contact_filter_rings"), &NedoDeformable3D::get_self_contact_filter_rings);
  ClassDB::bind_method(D_METHOD("set_damping", "value"), &NedoDeformable3D::set_damping);
  ClassDB::bind_method(D_METHOD("get_damping"), &NedoDeformable3D::get_damping);
  ClassDB::bind_method(D_METHOD("set_gravity_scale", "value"), &NedoDeformable3D::set_gravity_scale);
  ClassDB::bind_method(D_METHOD("get_gravity_scale"), &NedoDeformable3D::get_gravity_scale);
  ClassDB::bind_method(D_METHOD("set_external_acceleration", "value"), &NedoDeformable3D::set_external_acceleration);
  ClassDB::bind_method(D_METHOD("get_external_acceleration"), &NedoDeformable3D::get_external_acceleration);
  ClassDB::bind_method(D_METHOD("set_collision_mask", "mask"), &NedoDeformable3D::set_collision_mask);
  ClassDB::bind_method(D_METHOD("get_collision_mask"), &NedoDeformable3D::get_collision_mask);

  ClassDB::bind_method(D_METHOD("reset_simulation"), &NedoDeformable3D::reset_simulation);
  ClassDB::bind_method(D_METHOD("simulate_steps", "count"), &NedoDeformable3D::simulate_steps);
  ClassDB::bind_method(D_METHOD("pin_vertices_in_box", "local_box"), &NedoDeformable3D::pin_vertices_in_box);
  ClassDB::bind_method(D_METHOD("get_simulated_vertex_count"), &NedoDeformable3D::get_simulated_vertex_count);
  ClassDB::bind_method(D_METHOD("get_simulated_face_count"), &NedoDeformable3D::get_simulated_face_count);
  ClassDB::bind_method(D_METHOD("get_simulated_positions"), &NedoDeformable3D::get_simulated_positions);
  ClassDB::bind_method(D_METHOD("set_simulated_positions", "positions"), &NedoDeformable3D::set_simulated_positions);
  ClassDB::bind_method(D_METHOD("get_last_step_stats"), &NedoDeformable3D::get_last_step_stats);
  ClassDB::bind_method(D_METHOD("count_self_intersections"), &NedoDeformable3D::count_self_intersections);
  ClassDB::bind_method(D_METHOD("get_rendered_positions"), &NedoDeformable3D::get_rendered_positions);
  ClassDB::bind_method(D_METHOD("get_rendered_normals"), &NedoDeformable3D::get_rendered_normals);
  ClassDB::bind_method(D_METHOD("get_last_error"), &NedoDeformable3D::get_last_error);

  ADD_PROPERTY(PropertyInfo(Variant::BOOL, "simulating"), "set_simulating", "is_simulating");
  ADD_PROPERTY(PropertyInfo(Variant::INT, "backend", PROPERTY_HINT_ENUM, "CPU,GPU"), "set_backend", "get_backend");
  ADD_PROPERTY(PropertyInfo(Variant::STRING, "weights_path", PROPERTY_HINT_FILE, "*.nedow"), "set_weights_path",
               "get_weights_path");

  BIND_ENUM_CONSTANT(BACKEND_CPU);
  BIND_ENUM_CONSTANT(BACKEND_GPU);

  ADD_GROUP("Pins", "");
  ADD_PROPERTY(PropertyInfo(Variant::PACKED_INT32_ARRAY, "pinned_vertices"), "set_pinned_vertices",
               "get_pinned_vertices");

  ADD_GROUP("Solver", "");
  ADD_PROPERTY(PropertyInfo(Variant::INT, "iterations", PROPERTY_HINT_RANGE, "1,100,1"), "set_iterations",
               "get_iterations");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "time_step", PROPERTY_HINT_RANGE, "0.0005,0.0333,0.0001,suffix:s"),
               "set_time_step", "get_time_step");
  ADD_PROPERTY(PropertyInfo(Variant::INT, "substeps", PROPERTY_HINT_RANGE, "0,20,1"), "set_substeps", "get_substeps");
  ADD_PROPERTY(PropertyInfo(Variant::BOOL, "self_collision"), "set_self_collision", "get_self_collision");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "damping", PROPERTY_HINT_RANGE, "0,10,0.01"), "set_damping", "get_damping");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "gravity_scale", PROPERTY_HINT_RANGE, "-2,2,0.01"), "set_gravity_scale",
               "get_gravity_scale");
  ADD_PROPERTY(PropertyInfo(Variant::VECTOR3, "external_acceleration", PROPERTY_HINT_NONE, "suffix:m/s²"),
               "set_external_acceleration", "get_external_acceleration");

  ADD_GROUP("Contact", "");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "contact_radius", PROPERTY_HINT_RANGE, "0.0001,0.05,0.0001,suffix:m"),
               "set_contact_radius", "get_contact_radius");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "collider_radius", PROPERTY_HINT_RANGE, "0.0001,0.05,0.0001,suffix:m"),
               "set_collider_radius", "get_collider_radius");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "collider_stiffness", PROPERTY_HINT_RANGE, "0,100000,1,or_greater"),
               "set_collider_stiffness", "get_collider_stiffness");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "contact_stiffness", PROPERTY_HINT_RANGE, "0,100000,1,or_greater"),
               "set_contact_stiffness", "get_contact_stiffness");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "query_radius", PROPERTY_HINT_RANGE, "0.001,0.2,0.001,suffix:m"),
               "set_query_radius", "get_query_radius");
  ADD_PROPERTY(PropertyInfo(Variant::INT, "self_contact_filter_rings", PROPERTY_HINT_RANGE, "1,4,1"),
               "set_self_contact_filter_rings", "get_self_contact_filter_rings");
  ADD_PROPERTY(PropertyInfo(Variant::INT, "collision_mask", PROPERTY_HINT_LAYERS_3D_PHYSICS), "set_collision_mask",
               "get_collision_mask");
}

} // namespace godot
