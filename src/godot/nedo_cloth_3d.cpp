#include "nedo_cloth_3d.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <map>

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

bool is_editor() { return Engine::get_singleton()->is_editor_hint(); }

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

NedoCloth3D::NedoCloth3D() {
  config_.iterations = 8;
  // Upstream uses 2 rings, which leaves pairs near each other on the mesh unprotected by DAT;
  // coarse cloth then shows local fold-through. 1 ring protects every non-adjacent pair.
  config_.filter_rings = 1;
  set_physics_process(true);
}

NedoCloth3D::~NedoCloth3D() = default;

// ------------------------------------------------------------------------------------------------
// Setup
// ------------------------------------------------------------------------------------------------

void NedoCloth3D::_ready() {
  if (is_editor()) {
    if (cloth_mesh_.is_valid()) {
      set_mesh(cloth_mesh_);
    }
    return;
  }
  ensure_ready();
}

bool NedoCloth3D::ensure_ready() {
  if (!dirty_ && (solver_ || gpu_)) {
    return true;
  }
  last_error_ = String();
  if (cloth_mesh_.is_null()) {
    last_error_ = "NedoCloth3D: cloth_mesh is not set";
    return false;
  }
  String error;
  weights_ = load_weights_cached(weights_path_, error);
  if (!weights_) {
    last_error_ = "NedoCloth3D: " + error;
    UtilityFunctions::push_error(last_error_);
    dirty_ = false; // do not retry every frame; property changes mark dirty again
    return false;
  }
  if (!build_model()) {
    UtilityFunctions::push_error(last_error_);
    dirty_ = false;
    return false;
  }
  rebuild_solver();
  dirty_ = false;
  update_render_mesh();
  return true;
}

bool NedoCloth3D::build_model() {
  if (cloth_mesh_->get_surface_count() < 1) {
    last_error_ = "NedoCloth3D: cloth_mesh has no surfaces";
    return false;
  }
  render_arrays_ = cloth_mesh_->surface_get_arrays(0);
  const PackedVector3Array vertices = render_arrays_[Mesh::ARRAY_VERTEX];
  PackedInt32Array indices = render_arrays_[Mesh::ARRAY_INDEX];
  if (indices.is_empty()) {
    indices.resize(vertices.size());
    for (int64_t i = 0; i < vertices.size(); ++i) {
      indices.set(i, static_cast<int32_t>(i));
    }
    render_arrays_[Mesh::ARRAY_INDEX] = indices;
  }

  // Weld render vertices that share a position (UV / normal seams) into one simulated vertex.
  std::map<std::array<float, 3>, int32_t> welded;
  render_to_sim_.assign(static_cast<size_t>(vertices.size()), -1);
  rest_local_.clear();
  for (int64_t i = 0; i < vertices.size(); ++i) {
    const nedo::Vec3 p = to_nedo(vertices[i]);
    const auto [it, inserted] =
        welded.emplace(std::array<float, 3>{p.x, p.y, p.z}, static_cast<int32_t>(rest_local_.size()));
    if (inserted) {
      rest_local_.push_back(p);
    }
    render_to_sim_[static_cast<size_t>(i)] = it->second;
  }

  std::vector<std::array<int32_t, 3>> faces;
  for (int64_t t = 0; t + 2 < indices.size(); t += 3) {
    const std::array<int32_t, 3> f = {render_to_sim_[static_cast<size_t>(indices[t])],
                                      render_to_sim_[static_cast<size_t>(indices[t + 1])],
                                      render_to_sim_[static_cast<size_t>(indices[t + 2])]};
    if (f[0] != f[1] && f[1] != f[2] && f[0] != f[2]) {
      faces.push_back(f);
    }
  }

  std::vector<uint8_t> pinned(rest_local_.size(), 0);
  for (int64_t i = 0; i < pinned_vertices_.size(); ++i) {
    const int32_t r = pinned_vertices_[i];
    if (r >= 0 && static_cast<size_t>(r) < render_to_sim_.size()) {
      pinned[static_cast<size_t>(render_to_sim_[static_cast<size_t>(r)])] = 1;
    }
  }
  if (pin_from_vertex_color_) {
    const PackedColorArray colors = render_arrays_[Mesh::ARRAY_COLOR];
    for (int64_t i = 0; i < colors.size() && static_cast<size_t>(i) < render_to_sim_.size(); ++i) {
      if (colors[i].r > 0.5F) {
        pinned[static_cast<size_t>(render_to_sim_[static_cast<size_t>(i)])] = 1;
      }
    }
  }

  // Rest shape in world scale (rotation/translation do not matter; scale does).
  const Transform3D xform = is_inside_tree() ? get_global_transform() : Transform3D();
  std::vector<nedo::Vec3> rest_world(rest_local_.size());
  for (size_t v = 0; v < rest_local_.size(); ++v) {
    rest_world[v] = to_nedo(xform.xform(to_godot(rest_local_[v])));
  }
  const nedo::Status status = nedo::build_cloth_model(rest_world, faces, pinned, material_, model_);
  if (!status.ok()) {
    last_error_ = "NedoCloth3D: " + String::utf8(status.message().c_str());
    return false;
  }
  node_previous_ = xform;
  node_current_ = xform;
  return true;
}

void NedoCloth3D::rebuild_solver() {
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
    String error;
    gpu_ = GpuClothBackend::create(model_, *weights_, physics, config_, render_to_sim_, error);
    if (!gpu_) {
      static bool warned = false; // once per run: every cloth falls back for the same reason
      if (!warned) {
        UtilityFunctions::push_warning("NedoCloth3D: GPU backend unavailable, using the CPU: " + error);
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

void NedoCloth3D::release_gpu() {
  if (!gpu_) {
    return;
  }
  if (user_material_override_.is_valid() || gpu_->is_gpu_material(get_material_override())) {
    set_material_override(user_material_override_);
  }
  user_material_override_.unref();
  if (gpu_render_mesh_ && render_mesh_.is_valid()) {
    render_mesh_->clear_surfaces();
    render_mesh_->set_custom_aabb(AABB());
  }
  gpu_render_mesh_ = false;
  gpu_.reset();
}

NedoCloth3D::Backend NedoCloth3D::get_active_backend() const { return gpu_ ? BACKEND_GPU : BACKEND_CPU; }

void NedoCloth3D::set_backend(Backend backend) {
  if (backend == backend_) {
    return;
  }
  backend_ = backend;
  keep_state_for_rebuild();
  mark_dirty();
}

void NedoCloth3D::keep_state_for_rebuild() {
  if (!dirty_ && (solver_ || gpu_)) {
    handover_ = std::make_unique<nedo::SolverState>(gpu_ ? gpu_->solver().state() : solver_->state());
  }
}

nedo::SolverConfig *NedoCloth3D::live_config() {
  if (gpu_) {
    return &gpu_->solver().config();
  }
  return solver_ ? &solver_->config() : nullptr;
}

nedo::PhysicsParams *NedoCloth3D::live_physics() {
  if (gpu_) {
    return &gpu_->solver().physics();
  }
  return solver_ ? &solver_->physics() : nullptr;
}

void NedoCloth3D::reset_simulation() {
  dirty_ = true;
  ensure_ready();
}

void NedoCloth3D::apply_material_to_model() {
  if (!solver_ && !gpu_) {
    return;
  }
  nedo::ClothModel updated;
  if (nedo::build_cloth_model(model_.rest, model_.faces, model_.pinned, material_, updated).ok()) {
    model_ = updated;
    // Same topology: the state is kept.
    if (gpu_) {
      gpu_->solver().set_model(updated);
    } else {
      solver_->mutable_model() = updated;
    }
  }
}

// ------------------------------------------------------------------------------------------------
// Stepping
// ------------------------------------------------------------------------------------------------

void NedoCloth3D::_physics_process(double delta) {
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

void NedoCloth3D::finish_tick(double ms, int substeps) {
  if (gpu_) {
    String error;
    if (!gpu_->finish_tick(error)) {
      last_error_ = "NedoCloth3D: " + error;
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

bool NedoCloth3D::simulate_steps(int count) {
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

void NedoCloth3D::gather_colliders(double f0, double f1) {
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

void NedoCloth3D::update_pin_targets(double fraction) {
  const auto &pins = pin_indices_;
  pin_targets_.resize(pins.size());
  const Transform3D xform = node_previous_.interpolate_with(node_current_, static_cast<real_t>(fraction));
  for (size_t p = 0; p < pins.size(); ++p) {
    pin_targets_[p] = to_nedo(xform.xform(to_godot(rest_local_[static_cast<size_t>(pins[p])])));
  }
}

void NedoCloth3D::step_once() {
  nedo::PhysicsParams *physics = live_physics();
  physics->gravity = 9.81F * gravity_scale_;
  physics->external_acceleration = to_nedo(external_acceleration_);
  nedo::StepControl control;
  control.pin_targets = &pin_targets_;
  control.colliders = &colliders_;
  if (gpu_) {
    String error;
    if (!gpu_->step(control, error)) {
      last_error_ = "NedoCloth3D: " + error;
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

void NedoCloth3D::update_render_mesh() {
  if (gpu_) {
    update_gpu_render();
    return;
  }
  if (!solver_ || render_arrays_.is_empty()) {
    return;
  }
  const std::vector<nedo::Vec3> &world = solver_->positions();
  const Transform3D to_local = is_inside_tree() ? get_global_transform().affine_inverse() : Transform3D();

  // Area-weighted vertex normals on the simulated mesh (Godot's clockwise front-face winding).
  std::vector<nedo::Vec3> normals(world.size());
  for (const auto &f : model_.faces) {
    const nedo::Vec3 &a = world[static_cast<size_t>(f[0])];
    const nedo::Vec3 &b = world[static_cast<size_t>(f[1])];
    const nedo::Vec3 &c = world[static_cast<size_t>(f[2])];
    const nedo::Vec3 n = nedo::cross(a - c, a - b);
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
  if (cloth_mesh_.is_valid() && cloth_mesh_->get_surface_count() > 0) {
    render_mesh_->surface_set_material(0, cloth_mesh_->surface_get_material(0));
  }
  if (get_mesh() != render_mesh_) {
    set_mesh(render_mesh_);
  }
}

// GPU: the mesh keeps its rest-pose arrays; the material's vertex shader places every vertex from
// the textures render_output writes. Only the material and the culling box change here.
void NedoCloth3D::update_gpu_render() {
  if (render_arrays_.is_empty()) {
    return;
  }
  if (render_mesh_.is_null()) {
    render_mesh_.instantiate();
  }
  if (!gpu_render_mesh_) {
    Array arrays = render_arrays_.duplicate();
    arrays[Mesh::ARRAY_TANGENT] = Variant(); // stale after deformation
    render_mesh_->clear_surfaces();
    render_mesh_->add_surface_from_arrays(Mesh::PRIMITIVE_TRIANGLES, arrays);
    gpu_render_mesh_ = true;
  }
  // material_override wins over the surface material, so it is swapped for its GPU version while
  // the GPU backend runs (and restored by release_gpu).
  const Ref<Material> override_material = get_material_override();
  if (override_material.is_valid() && !gpu_->is_gpu_material(override_material)) {
    user_material_override_ = override_material;
  } else if (override_material.is_null()) {
    user_material_override_.unref();
  }
  if (user_material_override_.is_valid()) {
    const Ref<Material> material = gpu_->material_for(user_material_override_);
    if (get_material_override() != material) {
      set_material_override(material);
    }
  } else {
    const Ref<Material> source = cloth_mesh_.is_valid() && cloth_mesh_->get_surface_count() > 0
                                     ? cloth_mesh_->surface_get_material(0)
                                     : Ref<Material>();
    const Ref<Material> material = gpu_->material_for(source);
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

std::vector<nedo::Vec3> NedoCloth3D::simulated_positions() const {
  if (gpu_) {
    return gpu_->solver().positions();
  }
  return solver_ ? solver_->positions() : std::vector<nedo::Vec3>();
}

int NedoCloth3D::pin_vertices_in_box(const AABB &local_box) {
  if (cloth_mesh_.is_null() || cloth_mesh_->get_surface_count() < 1) {
    return 0;
  }
  const Array arrays = cloth_mesh_->surface_get_arrays(0);
  const PackedVector3Array vertices = arrays[Mesh::ARRAY_VERTEX];
  PackedInt32Array pins;
  for (int64_t i = 0; i < vertices.size(); ++i) {
    if (local_box.has_point(vertices[i])) {
      pins.push_back(static_cast<int32_t>(i));
    }
  }
  set_pinned_vertices(pins);
  return static_cast<int>(pins.size());
}

int NedoCloth3D::get_simulated_vertex_count() const { return static_cast<int>(model_.vertex_count()); }

int NedoCloth3D::get_simulated_face_count() const { return static_cast<int>(model_.faces.size()); }

PackedVector3Array NedoCloth3D::get_simulated_positions() const {
  PackedVector3Array out;
  for (const nedo::Vec3 &p : simulated_positions()) {
    out.push_back(to_godot(p));
  }
  return out;
}

Dictionary NedoCloth3D::get_last_step_stats() const { return last_stats_; }

int NedoCloth3D::count_self_intersections() const {
  if (!solver_ && !gpu_) {
    return 0;
  }
  return static_cast<int>(nedo::count_intersections(simulated_positions(), model_.faces, model_.edges));
}

PackedStringArray NedoCloth3D::_get_configuration_warnings() const {
  PackedStringArray warnings;
  if (cloth_mesh_.is_null()) {
    warnings.push_back("Set cloth_mesh to the mesh that should be simulated.");
  }
  return warnings;
}

// The inherited `mesh` is output (the editor preview of cloth_mesh, or the simulated mesh at runtime):
// hide it from the inspector and don't save it, so scenes store only cloth_mesh.
void NedoCloth3D::_validate_property(PropertyInfo &property) const {
  if (property.name == StringName("mesh")) {
    property.usage = PROPERTY_USAGE_NONE;
  }
}

void NedoCloth3D::_notification(int what) {
  if (what == NOTIFICATION_ENTER_TREE && is_editor() && cloth_mesh_.is_valid()) {
    set_mesh(cloth_mesh_);
  }
}

// ------------------------------------------------------------------------------------------------
// Property setters
// ------------------------------------------------------------------------------------------------

void NedoCloth3D::set_cloth_mesh(const Ref<Mesh> &mesh) {
  cloth_mesh_ = mesh;
  mark_dirty();
  if (is_editor()) {
    set_mesh(mesh);
  }
  update_configuration_warnings();
}

void NedoCloth3D::set_weights_path(const String &path) {
  if (path == weights_path_) {
    return;
  }
  weights_path_ = path;
  keep_state_for_rebuild(); // the optimizer history works with any weights
  mark_dirty();
}

void NedoCloth3D::set_pinned_vertices(const PackedInt32Array &indices) {
  pinned_vertices_ = indices;
  mark_dirty();
}

void NedoCloth3D::set_pin_from_vertex_color(bool enabled) {
  pin_from_vertex_color_ = enabled;
  mark_dirty();
}

#define NEDO_MATERIAL_SETTER(name, field, minimum)                                                                     \
  void NedoCloth3D::name(float v) {                                                                                    \
    material_.field = std::max(v, minimum);                                                                            \
    apply_material_to_model();                                                                                         \
  }

NEDO_MATERIAL_SETTER(set_density, density, 1e-6F)
NEDO_MATERIAL_SETTER(set_stretch_stiffness, tri_ke, 0.0F)
NEDO_MATERIAL_SETTER(set_area_stiffness, tri_ka, 0.0F)
NEDO_MATERIAL_SETTER(set_bending_stiffness, edge_ke, 0.0F)
NEDO_MATERIAL_SETTER(set_friction, friction, 0.0F)
#undef NEDO_MATERIAL_SETTER

void NedoCloth3D::set_self_friction(float v) {
  material_.cloth_friction = v; // negative: same as friction
  apply_material_to_model();
}

void NedoCloth3D::set_iterations(int v) {
  config_.iterations = std::clamp(v, 1, 100);
  if (nedo::SolverConfig *live = live_config()) {
    live->iterations = config_.iterations;
  }
}

void NedoCloth3D::set_self_collision(bool v) {
  config_.self_collision = v;
  if (nedo::SolverConfig *live = live_config()) {
    live->self_collision = v;
  }
}

void NedoCloth3D::set_contact_radius(float v) {
  physics_.cloth_contact_radius = std::max(v, 1e-5F);
  if (nedo::PhysicsParams *live = live_physics()) {
    live->cloth_contact_radius = physics_.cloth_contact_radius;
  }
}

void NedoCloth3D::set_collider_radius(float v) {
  physics_.body_contact_radius = std::max(v, 1e-5F);
  if (nedo::PhysicsParams *live = live_physics()) {
    live->body_contact_radius = physics_.body_contact_radius;
  }
}

void NedoCloth3D::set_query_radius(float v) {
  config_.dat.query_radius = std::max(v, 1e-4F);
  if (nedo::SolverConfig *live = live_config()) {
    live->dat.query_radius = config_.dat.query_radius;
  }
}

void NedoCloth3D::set_self_contact_filter_rings(int v) {
  config_.filter_rings = std::clamp(v, 1, 4);
  mark_dirty(); // the topology filter is built with the solver
}

void NedoCloth3D::set_damping(float v) {
  config_.damping_rate = std::max(v, 0.0F);
  if (nedo::SolverConfig *live = live_config()) {
    live->damping_rate = config_.damping_rate;
  }
}

// ------------------------------------------------------------------------------------------------
// Bindings
// ------------------------------------------------------------------------------------------------

void NedoCloth3D::_bind_methods() {
  ClassDB::bind_method(D_METHOD("set_cloth_mesh", "mesh"), &NedoCloth3D::set_cloth_mesh);
  ClassDB::bind_method(D_METHOD("get_cloth_mesh"), &NedoCloth3D::get_cloth_mesh);
  ClassDB::bind_method(D_METHOD("set_weights_path", "path"), &NedoCloth3D::set_weights_path);
  ClassDB::bind_method(D_METHOD("get_weights_path"), &NedoCloth3D::get_weights_path);
  ClassDB::bind_method(D_METHOD("set_simulating", "enabled"), &NedoCloth3D::set_simulating);
  ClassDB::bind_method(D_METHOD("is_simulating"), &NedoCloth3D::is_simulating);
  ClassDB::bind_method(D_METHOD("set_backend", "backend"), &NedoCloth3D::set_backend);
  ClassDB::bind_method(D_METHOD("get_backend"), &NedoCloth3D::get_backend);
  ClassDB::bind_method(D_METHOD("get_active_backend"), &NedoCloth3D::get_active_backend);
  ClassDB::bind_method(D_METHOD("set_pinned_vertices", "indices"), &NedoCloth3D::set_pinned_vertices);
  ClassDB::bind_method(D_METHOD("get_pinned_vertices"), &NedoCloth3D::get_pinned_vertices);
  ClassDB::bind_method(D_METHOD("set_pin_from_vertex_color", "enabled"), &NedoCloth3D::set_pin_from_vertex_color);
  ClassDB::bind_method(D_METHOD("get_pin_from_vertex_color"), &NedoCloth3D::get_pin_from_vertex_color);

  ClassDB::bind_method(D_METHOD("set_density", "value"), &NedoCloth3D::set_density);
  ClassDB::bind_method(D_METHOD("get_density"), &NedoCloth3D::get_density);
  ClassDB::bind_method(D_METHOD("set_stretch_stiffness", "value"), &NedoCloth3D::set_stretch_stiffness);
  ClassDB::bind_method(D_METHOD("get_stretch_stiffness"), &NedoCloth3D::get_stretch_stiffness);
  ClassDB::bind_method(D_METHOD("set_area_stiffness", "value"), &NedoCloth3D::set_area_stiffness);
  ClassDB::bind_method(D_METHOD("get_area_stiffness"), &NedoCloth3D::get_area_stiffness);
  ClassDB::bind_method(D_METHOD("set_bending_stiffness", "value"), &NedoCloth3D::set_bending_stiffness);
  ClassDB::bind_method(D_METHOD("get_bending_stiffness"), &NedoCloth3D::get_bending_stiffness);
  ClassDB::bind_method(D_METHOD("set_friction", "value"), &NedoCloth3D::set_friction);
  ClassDB::bind_method(D_METHOD("get_friction"), &NedoCloth3D::get_friction);
  ClassDB::bind_method(D_METHOD("set_self_friction", "value"), &NedoCloth3D::set_self_friction);
  ClassDB::bind_method(D_METHOD("get_self_friction"), &NedoCloth3D::get_self_friction);

  ClassDB::bind_method(D_METHOD("set_iterations", "value"), &NedoCloth3D::set_iterations);
  ClassDB::bind_method(D_METHOD("get_iterations"), &NedoCloth3D::get_iterations);
  ClassDB::bind_method(D_METHOD("set_substeps", "value"), &NedoCloth3D::set_substeps);
  ClassDB::bind_method(D_METHOD("get_substeps"), &NedoCloth3D::get_substeps);
  ClassDB::bind_method(D_METHOD("set_self_collision", "enabled"), &NedoCloth3D::set_self_collision);
  ClassDB::bind_method(D_METHOD("get_self_collision"), &NedoCloth3D::get_self_collision);
  ClassDB::bind_method(D_METHOD("set_contact_radius", "value"), &NedoCloth3D::set_contact_radius);
  ClassDB::bind_method(D_METHOD("get_contact_radius"), &NedoCloth3D::get_contact_radius);
  ClassDB::bind_method(D_METHOD("set_collider_radius", "value"), &NedoCloth3D::set_collider_radius);
  ClassDB::bind_method(D_METHOD("get_collider_radius"), &NedoCloth3D::get_collider_radius);
  ClassDB::bind_method(D_METHOD("set_query_radius", "value"), &NedoCloth3D::set_query_radius);
  ClassDB::bind_method(D_METHOD("get_query_radius"), &NedoCloth3D::get_query_radius);
  ClassDB::bind_method(D_METHOD("set_self_contact_filter_rings", "rings"), &NedoCloth3D::set_self_contact_filter_rings);
  ClassDB::bind_method(D_METHOD("get_self_contact_filter_rings"), &NedoCloth3D::get_self_contact_filter_rings);
  ClassDB::bind_method(D_METHOD("set_damping", "value"), &NedoCloth3D::set_damping);
  ClassDB::bind_method(D_METHOD("get_damping"), &NedoCloth3D::get_damping);
  ClassDB::bind_method(D_METHOD("set_gravity_scale", "value"), &NedoCloth3D::set_gravity_scale);
  ClassDB::bind_method(D_METHOD("get_gravity_scale"), &NedoCloth3D::get_gravity_scale);
  ClassDB::bind_method(D_METHOD("set_external_acceleration", "value"), &NedoCloth3D::set_external_acceleration);
  ClassDB::bind_method(D_METHOD("get_external_acceleration"), &NedoCloth3D::get_external_acceleration);
  ClassDB::bind_method(D_METHOD("set_collision_mask", "mask"), &NedoCloth3D::set_collision_mask);
  ClassDB::bind_method(D_METHOD("get_collision_mask"), &NedoCloth3D::get_collision_mask);

  ClassDB::bind_method(D_METHOD("reset_simulation"), &NedoCloth3D::reset_simulation);
  ClassDB::bind_method(D_METHOD("simulate_steps", "count"), &NedoCloth3D::simulate_steps);
  ClassDB::bind_method(D_METHOD("pin_vertices_in_box", "local_box"), &NedoCloth3D::pin_vertices_in_box);
  ClassDB::bind_method(D_METHOD("get_simulated_vertex_count"), &NedoCloth3D::get_simulated_vertex_count);
  ClassDB::bind_method(D_METHOD("get_simulated_face_count"), &NedoCloth3D::get_simulated_face_count);
  ClassDB::bind_method(D_METHOD("get_simulated_positions"), &NedoCloth3D::get_simulated_positions);
  ClassDB::bind_method(D_METHOD("get_last_step_stats"), &NedoCloth3D::get_last_step_stats);
  ClassDB::bind_method(D_METHOD("count_self_intersections"), &NedoCloth3D::count_self_intersections);
  ClassDB::bind_method(D_METHOD("get_last_error"), &NedoCloth3D::get_last_error);

  ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "cloth_mesh", PROPERTY_HINT_RESOURCE_TYPE, "Mesh"), "set_cloth_mesh",
               "get_cloth_mesh");
  ADD_PROPERTY(PropertyInfo(Variant::BOOL, "simulating"), "set_simulating", "is_simulating");
  ADD_PROPERTY(PropertyInfo(Variant::INT, "backend", PROPERTY_HINT_ENUM, "CPU,GPU"), "set_backend", "get_backend");
  ADD_PROPERTY(PropertyInfo(Variant::STRING, "weights_path", PROPERTY_HINT_FILE, "*.nedow"), "set_weights_path",
               "get_weights_path");

  BIND_ENUM_CONSTANT(BACKEND_CPU);
  BIND_ENUM_CONSTANT(BACKEND_GPU);

  ADD_GROUP("Pins", "");
  ADD_PROPERTY(PropertyInfo(Variant::PACKED_INT32_ARRAY, "pinned_vertices"), "set_pinned_vertices",
               "get_pinned_vertices");
  ADD_PROPERTY(PropertyInfo(Variant::BOOL, "pin_from_vertex_color"), "set_pin_from_vertex_color",
               "get_pin_from_vertex_color");

  ADD_GROUP("Material", "");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "density", PROPERTY_HINT_RANGE, "0.001,10,0.001,or_greater,suffix:kg/m²"),
               "set_density", "get_density");
  ADD_PROPERTY(
      PropertyInfo(Variant::FLOAT, "stretch_stiffness", PROPERTY_HINT_RANGE, "0,1000,0.1,or_greater,suffix:N/m"),
      "set_stretch_stiffness", "get_stretch_stiffness");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "area_stiffness", PROPERTY_HINT_RANGE, "0,1000,0.1,or_greater,suffix:N/m"),
               "set_area_stiffness", "get_area_stiffness");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "bending_stiffness", PROPERTY_HINT_RANGE, "0,1,0.00001,or_greater"),
               "set_bending_stiffness", "get_bending_stiffness");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "friction", PROPERTY_HINT_RANGE, "0,2,0.01"), "set_friction",
               "get_friction");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "self_friction", PROPERTY_HINT_RANGE, "-1,2,0.01"), "set_self_friction",
               "get_self_friction");

  ADD_GROUP("Solver", "");
  ADD_PROPERTY(PropertyInfo(Variant::INT, "iterations", PROPERTY_HINT_RANGE, "1,100,1"), "set_iterations",
               "get_iterations");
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
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "query_radius", PROPERTY_HINT_RANGE, "0.001,0.2,0.001,suffix:m"),
               "set_query_radius", "get_query_radius");
  ADD_PROPERTY(PropertyInfo(Variant::INT, "self_contact_filter_rings", PROPERTY_HINT_RANGE, "1,4,1"),
               "set_self_contact_filter_rings", "get_self_contact_filter_rings");
  ADD_PROPERTY(PropertyInfo(Variant::INT, "collision_mask", PROPERTY_HINT_LAYERS_3D_PHYSICS), "set_collision_mask",
               "get_collision_mask");
}

} // namespace godot
