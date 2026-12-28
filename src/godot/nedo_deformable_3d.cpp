#include "nedo_deformable_3d.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

#include <godot_cpp/classes/camera3d.hpp>
#include <godot_cpp/classes/directional_light3d.hpp>
#include <godot_cpp/classes/display_server.hpp>
#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/physics_direct_space_state3d.hpp>
#include <godot_cpp/classes/physics_ray_query_parameters3d.hpp>
#include <godot_cpp/classes/scene_tree.hpp>
#include <godot_cpp/classes/viewport.hpp>
#include <godot_cpp/classes/window.hpp>
#include <godot_cpp/classes/world3d.hpp>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/core/object.hpp>
#include <godot_cpp/variant/utility_functions.hpp>

#include "body_group.h"
#include "contact_detection.h"
#include "dat_bodies.h"
#include "godot_convert.h"
#include "gpu_cloth_backend.h"
#include "nedo_skinned_collider_3d.h"
#include "weights_cache.h"

namespace godot {

namespace {

// Margin around the last read-back world bounds for the culling box: the bounds arrive a frame or
// two late, and cloth can move about 0.2 m per frame in free fall.
constexpr real_t kCullMargin = 0.5;
constexpr real_t kScreenMargin = 0.1F; // around the bounds the screen notifier watches

// The DirectionalLight3D nodes of the scene tree, found again only after one entered or left it.
struct DirectionalLights {
  ObjectID tree;
  std::vector<ObjectID> lights;
  bool stale = true;
};

DirectionalLights &directional_light_cache() {
  static DirectionalLights cache;
  return cache;
}

void mark_lights_stale(Node *node) {
  if (Object::cast_to<DirectionalLight3D>(node) != nullptr) {
    directional_light_cache().stale = true;
  }
}

std::vector<DirectionalLight3D *> directional_lights(SceneTree *tree) {
  DirectionalLights &cache = directional_light_cache();
  const ObjectID id(tree->get_instance_id());
  if (cache.tree != id) {
    cache.tree = id;
    cache.stale = true;
    const Callable stale = callable_mp_static(&mark_lights_stale);
    for (const char *signal : {"node_added", "node_removed"}) {
      if (!tree->is_connected(signal, stale)) {
        tree->connect(signal, stale);
      }
    }
  }
  if (cache.stale) {
    cache.stale = false;
    cache.lights.clear();
    const TypedArray<Node> found = tree->get_root()->find_children("*", "DirectionalLight3D", true, false);
    for (int64_t i = 0; i < found.size(); ++i) {
      cache.lights.emplace_back(Object::cast_to<Node>(found[i])->get_instance_id());
    }
  }
  std::vector<DirectionalLight3D *> out;
  for (const ObjectID light : cache.lights) {
    if (auto *node = Object::cast_to<DirectionalLight3D>(ObjectDB::get_instance(light))) {
      out.push_back(node);
    }
  }
  return out;
}

} // namespace

NedoDeformable3D::NedoDeformable3D() {
  config_.convergence_tolerance = kDefaultConvergenceTolerance;
  set_physics_process(true);
}

NedoDeformable3D::~NedoDeformable3D() {
  gpu_render_.reset();
  if (group_) {
    group_->leave(this, nullptr);
  }
}

bool NedoDeformable3D::is_editor() { return Engine::get_singleton()->is_editor_hint(); }

void NedoDeformable3D::editor_preview() {
  update_editor_preview();
  const int64_t mismatch = initial_mismatch_;
  initial_mismatch_ = -1;
  if (is_editor() && !initial_positions_.is_empty() && !is_running() && source_error().is_empty() && build_model()) {
    dirty_ = true; // only drawn: the next run builds again
    if (initial_positions_.size() == static_cast<int64_t>(model_.vertex_count())) {
      node_current_ = build_transform();
      draw_positions(initial_world_positions());
    } else {
      initial_mismatch_ = static_cast<int64_t>(model_.vertex_count());
    }
  }
  if (mismatch != initial_mismatch_) {
    update_configuration_warnings();
  }
}

std::vector<nedo::Vec3> NedoDeformable3D::start_world_positions() const {
  if (!initial_positions_.is_empty() && static_cast<size_t>(initial_positions_.size()) == model_.vertex_count()) {
    return initial_world_positions();
  }
  std::vector<nedo::Vec3> out;
  out.reserve(rest_local_.size());
  for (const nedo::Vec3 &p : rest_local_) {
    out.push_back(to_nedo(node_current_.xform(to_godot(p))));
  }
  return out;
}

std::vector<nedo::Vec3> NedoDeformable3D::initial_world_positions() const {
  std::vector<nedo::Vec3> out;
  out.reserve(static_cast<size_t>(initial_positions_.size()));
  for (const Vector3 &p : initial_positions_) {
    out.push_back(to_nedo(node_current_.xform(p)));
  }
  return out;
}

void NedoDeformable3D::start_from_initial_positions() {
  const int64_t mismatch = initial_mismatch_;
  initial_mismatch_ = -1;
  const auto count = static_cast<int64_t>(model_.vertex_count());
  if (!initial_positions_.is_empty() && initial_positions_.size() != count) {
    initial_mismatch_ = count;
    UtilityFunctions::push_warning(vformat("%s: initial_positions has %d positions for %d simulated vertices: ignored",
                                           get_class(), initial_positions_.size(), count));
  } else if (!initial_positions_.is_empty()) {
    handover_ = std::make_unique<nedo::SolverState>();
    handover_->positions = initial_world_positions();
    handover_->velocity.assign(model_.vertex_count(), nedo::Vec3{});
    handover_->previous_velocity.assign(model_.vertex_count(), nedo::Vec3{});
  }
  if (mismatch != initial_mismatch_) {
    update_configuration_warnings();
  }
}

// ------------------------------------------------------------------------------------------------
// Setup
// ------------------------------------------------------------------------------------------------

void NedoDeformable3D::_ready() {
  if (is_editor()) {
    editor_preview();
    return;
  }
  update_screen_notifier();
  prepare_and_schedule_build();
}

void NedoDeformable3D::prepare_and_schedule_build() {
  if (!ensure_ready(false) || build_scheduled_) {
    return;
  }
  build_scheduled_ = true;
  callable_mp(this, &NedoDeformable3D::build_scheduled).call_deferred();
}

void NedoDeformable3D::build_scheduled() {
  build_scheduled_ = false;
  if (is_inside_tree()) {
    ensure_group_ready();
  }
}

bool NedoDeformable3D::build_model() {
  last_error_ = get_class() + ": build_model is not implemented";
  return false;
}

Transform3D NedoDeformable3D::build_transform() {
  // Rest shape in world scale (rotation/translation do not matter; scale does).
  return is_inside_tree() ? get_global_transform() : Transform3D();
}

bool NedoDeformable3D::is_running() const { return group_ && group_->is_built(); }

bool NedoDeformable3D::ensure_ready(bool build) {
  if (!dirty_ && !regroup_ && is_running()) {
    return true;
  }
  if (dirty_) {
    last_error_ = String();
    const String missing = source_error();
    if (!missing.is_empty()) {
      leave_group(false);
      last_error_ = get_class() + ": " + missing;
      return false;
    }
    String error;
    weights_ = load_weights_cached(weights_path_, error);
    if (!weights_) {
      leave_group(false);
      last_error_ = get_class() + ": " + error;
      UtilityFunctions::push_error(last_error_);
      dirty_ = false; // do not retry every frame; property changes mark dirty again
      return false;
    }
    leave_group(keep_state_); // reads the state with the old model's vertex count
    if (!build_model()) {
      handover_.reset();
      UtilityFunctions::push_error(last_error_);
      dirty_ = false;
      return false;
    }
    node_previous_ = build_transform();
    node_current_ = node_previous_;
    if (handover_ && handover_->positions.size() != model_.vertex_count()) {
      handover_.reset();
    }
    if (!handover_) {
      start_from_initial_positions();
    }
    dirty_ = false;
    regroup_ = false;
    join_group();
  } else if (regroup_ && model_.vertex_count() > 0) {
    regroup_ = false;
    if (group_ && group_->member_count() == 1 && !BodyGroup::other_group_accepts(this, group_.get())) {
      group_->apply_settings(); // alone either way: keep the solver
      keep_state_ = false;
    } else {
      leave_group(true);
      join_group();
    }
  }
  if (!group_) {
    return false;
  }
  if (!build) {
    return true;
  }
  String error;
  if (!group_->ensure_built(error)) {
    last_error_ = get_class() + ": " + error;
    return false;
  }
  return true;
}

void NedoDeformable3D::join_group() {
  group_ = BodyGroup::join(this);
  keep_state_ = false;
}

void NedoDeformable3D::leave_group(bool keep_state) {
  release_gpu();
  if (group_) {
    group_->leave(this, keep_state ? &handover_ : nullptr);
    group_.reset();
  }
  keep_state_ = false;
}

void NedoDeformable3D::release_gpu() {
  if (gpu_pick_) {
    gpu_pick_.reset();
    if (grab_.phase == GrabPhase::Waiting) {
      grab_.phase = GrabPhase::Requested; // ask the next solver
    }
  }
  if (!gpu_render_) {
    return;
  }
  if (user_material_override_.is_valid() || gpu_render_->is_gpu_material(get_material_override())) {
    set_material_override(user_material_override_);
  }
  user_material_override_.unref();
  override_hidden_ = false;
  if (gpu_render_mesh_ && render_mesh_.is_valid()) {
    render_mesh_->clear_surfaces();
    render_mesh_->set_custom_aabb(AABB());
  }
  gpu_render_mesh_ = false;
  gpu_render_.reset();
}

NedoDeformable3D::Backend NedoDeformable3D::get_active_backend() const {
  return is_running() && group_->is_gpu() ? BACKEND_GPU : BACKEND_CPU;
}

void NedoDeformable3D::set_backend(Backend backend) {
  if (backend == backend_) {
    return;
  }
  backend_ = backend;
  keep_state_for_rebuild();
  mark_dirty();
}

void NedoDeformable3D::keep_state_for_rebuild() {
  if (is_running()) {
    keep_state_ = true;
  }
}

void NedoDeformable3D::replace_running_model(const nedo::ClothModel &model) {
  model_ = model;
  running_model_changed();
}

void NedoDeformable3D::running_model_changed() {
  if (!is_running()) {
    return; // joined, not built yet: the group builds with it
  }
  if (!group_->model_changed()) {
    // The material no longer fits the other bodies' (e.g. a different Poisson's ratio).
    keep_state_for_rebuild();
    leave_group(true);
    regroup_ = true;
  }
}

void NedoDeformable3D::settings_changed() {
  if (!group_) {
    return;
  }
  keep_state_for_rebuild();
  regroup_ = true;
  if (group_->member_count() > 1) {
    leave_group(true); // the others must not step it with stale settings; rejoins at the next use
  }
}

void NedoDeformable3D::reset_simulation() {
  release();
  // Back at rest: where the attached vertices' targets were no longer says where the body is (no
  // carrying it along on the next tick).
  for (SurfaceAttachment &a : surface_attachments_) {
    a.last_targets.clear();
  }
  keep_state_ = false;
  handover_.reset();
  dirty_ = true;
  prepare_and_schedule_build();
}

// ------------------------------------------------------------------------------------------------
// Stepping
// ------------------------------------------------------------------------------------------------

void NedoDeformable3D::_physics_process(double delta) {
  if (is_editor()) {
    return;
  }
  if (!simulating_) {
    if (regroup_ && group_) {
      ensure_ready(); // leave a simulating group
    }
    return;
  }
  if (ensure_group_ready()) {
    group_->tick(delta);
  }
}

bool NedoDeformable3D::ensure_group_ready() {
  if (!ensure_ready()) {
    return false;
  }
  // A copy: a member that rebuilds leaves the group and joins again.
  const std::vector<NedoDeformable3D *> members = group_->members();
  for (NedoDeformable3D *member : members) {
    if (member != this) {
      member->ensure_ready();
    }
  }
  return ensure_ready();
}

void NedoDeformable3D::stop_simulation() {
  release();
  for (SurfaceAttachment &a : surface_attachments_) {
    a.last_targets.clear();
  }
  leave_group(false);
  handover_.reset();
  dirty_ = true;
  if (is_editor() && is_inside_tree()) {
    editor_preview();
  }
}

bool NedoDeformable3D::simulate_steps(int count) {
  if (!ensure_group_ready()) {
    return false;
  }
  group_->simulate(count);
  return true;
}

bool NedoDeformable3D::simulate_bodies(const Array &bodies, int count) {
  std::vector<NedoDeformable3D *> list;
  for (int64_t i = 0; i < bodies.size(); ++i) {
    auto *body = Object::cast_to<NedoDeformable3D>(bodies[i]);
    if (body == nullptr) {
      UtilityFunctions::push_error("NedoDeformable3D.simulate_bodies: not a NedoDeformable3D at ", i);
      return false;
    }
    list.push_back(body);
  }
  bool ok = true;
  for (NedoDeformable3D *body : list) {
    ok = body->ensure_ready(false) && ok; // join first, so shared solvers are built once
  }
  std::vector<std::shared_ptr<BodyGroup>> stepped;
  for (NedoDeformable3D *body : list) {
    if (!body->group_ || std::find(stepped.begin(), stepped.end(), body->group_) != stepped.end()) {
      continue;
    }
    if (!body->ensure_group_ready()) {
      ok = false;
      continue;
    }
    stepped.push_back(body->group_);
    body->group_->simulate(count);
  }
  return ok;
}

// ------------------------------------------------------------------------------------------------
// Rendering
// ------------------------------------------------------------------------------------------------

void NedoDeformable3D::update_render_mesh() {
  if (!is_running()) {
    return;
  }
  if (gpu_render_) {
    update_gpu_render();
    return;
  }
  draw_positions(group_->positions(this));
}

void NedoDeformable3D::draw_positions(const std::vector<nedo::Vec3> &world) {
  if (world.size() != model_.vertex_count()) {
    return;
  }
  if (!embedded_surfaces_.empty()) {
    update_embedded_render(world);
    return;
  }
  if (render_arrays_.is_empty()) {
    return;
  }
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
void NedoDeformable3D::update_embedded_render(const std::vector<nedo::Vec3> &world) {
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
  if (override_material.is_valid() && !gpu_render_->is_gpu_material(override_material)) {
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
      const Ref<Material> material = gpu_render_->material_for(source, offset);
      const auto surface = static_cast<int32_t>(s);
      if (render_mesh_->surface_get_material(surface) != material) {
        render_mesh_->surface_set_material(surface, material);
      }
      offset += PackedVector3Array(embedded_surfaces_[s][Mesh::ARRAY_VERTEX]).size();
    }
  } else if (user_material_override_.is_valid()) {
    const Ref<Material> material = gpu_render_->material_for(user_material_override_);
    if (get_material_override() != material) {
      set_material_override(material);
    }
  } else {
    const Ref<Material> material = gpu_render_->material_for(source_material());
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
  if (!gpu_render_->world_bounds(world)) {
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
  if (!group_ && !dirty_ && handover_ && handover_->positions.size() == model_.vertex_count()) {
    return handover_->positions; // out of its group until the next step rejoins it (repin)
  }
  if (!group_ || dirty_) {
    return {};
  }
  // From the solver (also while the group waits to rebuild for a member joining or leaving), or
  // where it stopped if parked.
  std::vector<nedo::Vec3> positions = group_->positions(this);
  if (!positions.empty()) {
    return positions;
  }
  // Joined, not built yet (the build is deferred to the end of the frame): the start state.
  if (handover_ && handover_->positions.size() == model_.vertex_count()) {
    return handover_->positions;
  }
  return model_.rest;
}

bool NedoDeformable3D::current_world_bounds(AABB &out) const {
  if (gpu_render_ && gpu_render_->world_bounds(out)) {
    known_bounds_ = out;
    has_known_bounds_ = true;
    return true;
  }
  if (gpu_render_ && has_known_bounds_) {
    out = known_bounds_;
    return true;
  }
  std::vector<nedo::Vec3> points;
  if (group_ && !group_->is_gpu()) {
    points = group_->positions(this); // empty unless in the solver or parked
  }
  if (points.empty() && handover_ && handover_->positions.size() == model_.vertex_count()) {
    points = handover_->positions;
  }
  if (points.empty()) {
    points = model_.rest;
  }
  if (points.empty()) {
    return false;
  }
  out = AABB(to_godot(points[0]), Vector3());
  for (const nedo::Vec3 &p : points) {
    out.expand_to(to_godot(p));
  }
  return true;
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

PackedInt32Array NedoDeformable3D::get_simulated_faces() const {
  PackedInt32Array out;
  out.resize(static_cast<int64_t>(model_.faces.size() * 3));
  int64_t i = 0;
  for (const auto &face : model_.faces) {
    for (const int32_t v : face) {
      out.set(i++, v);
    }
  }
  return out;
}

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
  std::vector<nedo::Vec3> moved;
  moved.reserve(model_.vertex_count());
  for (const Vector3 &p : positions) {
    moved.push_back(to_nedo(p));
  }
  group_->set_positions(this, moved);
  update_render_mesh();
  return true;
}

Dictionary NedoDeformable3D::get_last_step_stats() const { return last_stats_; }

int NedoDeformable3D::count_self_intersections() const {
  if (model_.vertex_count() == 0) {
    return 0;
  }
  if (!model_.stitches.empty()) {
    // Stitched vertices count as one (a closed seam is no intersection), as in the contact filter.
    const nedo::ContactFilter filter = nedo::ContactFilter::build(model_.faces, model_.edges, model_.vertex_count(), 1,
                                                                  &model_.stitches, &model_.stitch_ratio);
    return static_cast<int>(nedo::count_intersections(simulated_positions(), model_.faces, model_.edges, &filter));
  }
  return static_cast<int>(nedo::count_intersections(simulated_positions(), model_.faces, model_.edges));
}

int NedoDeformable3D::count_collider_crossings(const PackedVector3Array &vertices,
                                               const PackedInt32Array &triangles) const {
  if (model_.vertex_count() == 0) {
    return 0;
  }
  nedo::DatMesh mesh;
  for (const Vector3 &v : vertices) {
    mesh.vertices.push_back(to_nedo(v));
  }
  for (int64_t t = 0; t + 2 < triangles.size(); t += 3) {
    const std::array<int32_t, 3> face = {triangles[t], triangles[t + 1], triangles[t + 2]};
    if (std::all_of(face.begin(), face.end(), [&](int32_t v) { return v >= 0 && v < vertices.size(); })) {
      mesh.faces.push_back(face);
    }
  }
  mesh.build_edges();
  return static_cast<int>(
      nedo::count_crossings(simulated_positions(), model_.faces, model_.edges, mesh.vertices, mesh.faces, mesh.edges));
}

PackedVector3Array NedoDeformable3D::get_rendered_positions() const {
  PackedVector3Array out;
  if (gpu_render_) {
    for (const nedo::Vec3 &p : gpu_render_->rendered_positions()) {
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

Ref<Material> NedoDeformable3D::get_source_material(int surface) const {
  const Ref<Material> override_material =
      user_material_override_.is_valid() ? user_material_override_ : get_material_override();
  if (override_material.is_valid() && !(gpu_render_ && gpu_render_->is_gpu_material(override_material))) {
    return override_material;
  }
  if (surface >= 0 && static_cast<size_t>(surface) < embedded_materials_.size() &&
      embedded_materials_[static_cast<size_t>(surface)].is_valid()) {
    return embedded_materials_[static_cast<size_t>(surface)];
  }
  return source_material();
}

PackedVector3Array NedoDeformable3D::get_rendered_normals() const {
  PackedVector3Array out;
  if (gpu_render_) {
    for (const nedo::Vec3 &n : gpu_render_->rendered_normals()) {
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
  if (initial_mismatch_ >= 0) {
    warnings.push_back(vformat("initial_positions has %d positions but the body has %d simulated vertices (the mesh "
                               "changed?): it starts at its rest shape. Drape it again, or clear the starting shape.",
                               initial_positions_.size(), initial_mismatch_));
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
  if (what == NOTIFICATION_ENTER_TREE && is_editor() && !is_running()) {
    editor_preview();
  }
  // A drape running in the editor swaps material_override for its GPU version: save the user's.
  if (what == NOTIFICATION_EDITOR_PRE_SAVE && gpu_render_ && user_material_override_.is_valid()) {
    set_material_override(user_material_override_);
  }
  if (what == NOTIFICATION_EDITOR_POST_SAVE && is_running()) {
    update_render_mesh();
  }
  if ((what == NOTIFICATION_ENTER_TREE || what == NOTIFICATION_EXIT_TREE) && !is_editor()) {
    settings_changed(); // the world (and so the group) may change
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

void NedoDeformable3D::set_initial_positions(const PackedVector3Array &positions) {
  initial_positions_ = positions;
  if (is_editor()) {
    if (is_inside_tree() && !is_running()) {
      editor_preview();
    }
    return;
  }
  if (group_ || !dirty_) {
    reset_simulation(); // running (or built): start again from them
  }
}

void NedoDeformable3D::set_pinned_vertices(const PackedInt32Array &indices) {
  pinned_vertices_ = indices;
  mark_dirty();
}

void NedoDeformable3D::set_pin_stiffness(float v) {
  v = std::max(v, 0.0F);
  const bool rebuild = (v > 0.0F) != (pin_stiffness_ > 0.0F);
  pin_stiffness_ = v;
  if (rebuild) {
    keep_state_for_rebuild(); // the solver's hard pins change
    mark_dirty();
  }
}

void NedoDeformable3D::set_grab_stiffness(float v) { grab_stiffness_ = std::max(v, 0.0F); }

void NedoDeformable3D::set_grab_radius(float v) { grab_radius_ = std::max(v, 0.0F); }

void NedoDeformable3D::set_grab_reach(float v) { grab_reach_ = std::max(v, 0.0F); }

// ------------------------------------------------------------------------------------------------
// Grabbing
// ------------------------------------------------------------------------------------------------

void NedoDeformable3D::grab(const Vector3 &ray_origin, const Vector3 &ray_direction) {
  wake_up();
  if (ray_direction.length_squared() == 0.0) {
    return;
  }
  grab_ = GrabState{};
  grab_.phase = GrabPhase::Requested;
  grab_.origin = to_nedo(ray_origin);
  grab_.direction = to_nedo(ray_direction);
}

void NedoDeformable3D::drag_to(const Vector3 &point) {
  grab_.drag = to_nedo(point);
  grab_.dragged = true;
}

void NedoDeformable3D::release() { grab_ = GrabState{}; }

Vector3 NedoDeformable3D::get_grab_point() const { return to_godot(grab_.point); }

bool NedoDeformable3D::set_attachments(const PackedInt32Array &vertices, const PackedVector3Array &targets,
                                       float stiffness) {
  const int count = get_simulated_vertex_count();
  if (vertices.size() != targets.size()) {
    UtilityFunctions::push_error(get_class() + ".set_attachments: vertices and targets differ in size");
    return false;
  }
  nedo::Attachments springs;
  for (int64_t i = 0; i < vertices.size(); ++i) {
    if (vertices[i] < 0 || vertices[i] >= count) {
      UtilityFunctions::push_error(get_class() + ".set_attachments: vertex index out of range");
      return false;
    }
    springs.add(vertices[i], to_nedo(targets[i]), std::max(stiffness, 0.0F));
  }
  script_springs_ = std::move(springs);
  wake_up();
  return true;
}

int NedoDeformable3D::attach_to(Node *collider_node, const PackedInt32Array &vertices, float stiffness) {
  auto *collider = Object::cast_to<NedoSkinnedCollider3D>(collider_node);
  const auto fail = [this](const String &message) {
    UtilityFunctions::push_error(get_class() + String(".attach_to: ") + message);
    return 0;
  };
  if (collider == nullptr || !collider->is_inside_tree()) {
    return fail(String("expected a NedoSkinnedCollider3D in the scene tree"));
  }
  if (!ensure_ready()) {
    return fail("the body is not ready: " + last_error_);
  }
  std::vector<int32_t> ids;
  const int count = get_simulated_vertex_count();
  if (vertices.is_empty()) {
    // Vertex colour green, as pins use red (render vertices that follow a simulated one).
    const PackedColorArray colors = render_arrays_.size() > Mesh::ARRAY_COLOR
                                        ? PackedColorArray(render_arrays_[Mesh::ARRAY_COLOR])
                                        : PackedColorArray();
    std::vector<uint8_t> chosen(static_cast<size_t>(count), 0);
    for (int64_t i = 0; i < colors.size() && static_cast<size_t>(i) < render_to_sim_.size(); ++i) {
      const int32_t v = render_to_sim_[static_cast<size_t>(i)];
      if (colors[i].g > 0.5F && v >= 0 && v < count) {
        chosen[static_cast<size_t>(v)] = 1;
      }
    }
    for (int32_t v = 0; v < count; ++v) {
      if (chosen[static_cast<size_t>(v)] != 0) {
        ids.push_back(v);
      }
    }
    if (ids.empty()) {
      return fail("no vertices given, and none has a green vertex colour");
    }
  } else {
    for (const int32_t v : vertices) {
      if (v < 0 || v >= count) {
        return fail("vertex index out of range");
      }
      ids.push_back(v);
    }
  }
  std::vector<nedo::Vec3> surface;
  const uint64_t sample = collider->sample(); // builds the collider's surface on first use
  const std::vector<std::array<int32_t, 3>> *faces = collider->surface_faces();
  if (!collider->surface_at(sample, 1.0F, surface) || faces == nullptr) {
    return fail("the collider has no surface: " + collider->get_error());
  }
  const std::vector<nedo::Vec3> &now = simulated_positions();
  std::vector<nedo::Vec3> positions;
  positions.reserve(ids.size());
  for (const int32_t v : ids) {
    positions.push_back(now[static_cast<size_t>(v)]);
  }
  SurfaceAttachment attachment;
  attachment.collider = static_cast<uint64_t>(collider->get_instance_id());
  attachment.generation = collider->surface_generation();
  attachment.stiffness = std::max(stiffness, 0.0F);
  const nedo::Status status = nedo::bind_to_surface(ids, positions, surface, *faces, attachment.bindings);
  if (!status.ok()) {
    return fail(String::utf8(status.message().c_str()));
  }
  const bool hard = attachment.hard();
  attachment.last_targets = positions;
  if (recovery_.collider == 0) {
    nedo::DatMesh edges;
    edges.faces = *faces;
    edges.build_edges();
    recovery_.collider = attachment.collider;
    recovery_.generation = attachment.generation;
    recovery_.surface_edges = std::move(edges.edges);
    crossed_time_ = 0.0;
  }
  surface_attachments_.push_back(std::move(attachment));
  if (hard) {
    repin(); // the solver's pinned vertices change
  }
  wake_up();
  return static_cast<int>(ids.size());
}

void NedoDeformable3D::detach_from(Node *collider) {
  const uint64_t id = collider != nullptr ? static_cast<uint64_t>(collider->get_instance_id()) : 0;
  const auto dropped = [&](const SurfaceAttachment &a) { return collider == nullptr || a.collider == id; };
  if (collider == nullptr || recovery_.collider == id) {
    recovery_ = RecoveryBinding{};
    crossed_time_ = 0.0;
  }
  const bool hard = std::any_of(surface_attachments_.begin(), surface_attachments_.end(),
                                [&](const SurfaceAttachment &a) { return a.hard() && dropped(a); });
  surface_attachments_.erase(std::remove_if(surface_attachments_.begin(), surface_attachments_.end(), dropped),
                             surface_attachments_.end());
  if (hard) {
    repin(); // the solver's pinned vertices change
  }
  wake_up();
}

bool NedoDeformable3D::recover() {
  if (recovery_.collider == 0 || !is_running()) {
    return false;
  }
  return group_->recover(recovery_.collider);
}

Node *NedoDeformable3D::get_recovery_collider() const {
  return recovery_.collider != 0 ? Object::cast_to<Node>(ObjectDB::get_instance(ObjectID(recovery_.collider)))
                                 : nullptr;
}

void NedoDeformable3D::repin() {
  if (!is_running()) {
    return; // the group builds with them
  }
  // Rebuilt with the new pins, keeping the state (as for a material the group cannot take).
  keep_state_for_rebuild();
  leave_group(true);
  regroup_ = true;
}

std::vector<uint8_t> NedoDeformable3D::hard_attached() const {
  std::vector<uint8_t> out(model_.vertex_count(), 0);
  for (const SurfaceAttachment &a : surface_attachments_) {
    if (a.hard()) {
      for (const nedo::SurfaceBinding &b : a.bindings) {
        if (static_cast<size_t>(b.vertex) < out.size()) {
          out[static_cast<size_t>(b.vertex)] = 1;
        }
      }
    }
  }
  return out;
}

int NedoDeformable3D::get_surface_attachment_count() const {
  size_t count = 0;
  for (const SurfaceAttachment &a : surface_attachments_) {
    count += a.bindings.size();
  }
  return static_cast<int>(count);
}

PackedInt32Array NedoDeformable3D::get_surface_attached_vertices() const {
  PackedInt32Array out;
  for (const SurfaceAttachment &a : surface_attachments_) {
    for (const nedo::SurfaceBinding &b : a.bindings) {
      out.push_back(b.vertex);
    }
  }
  return out;
}

void NedoDeformable3D::clear_attachments() {
  script_springs_.clear();
  wake_up();
}

PackedInt32Array NedoDeformable3D::get_grabbed_vertices() const {
  PackedInt32Array out;
  if (grab_.phase == GrabPhase::Active) {
    for (const int32_t v : grab_.vertices) {
      out.push_back(v);
    }
  }
  return out;
}

void NedoDeformable3D::set_iterations(int v) {
  config_.iterations = std::clamp(v, 1, 100);
  settings_changed();
}

void NedoDeformable3D::set_convergence_tolerance(float v) {
  config_.convergence_tolerance = std::clamp(v, 0.0F, 0.5F); // >= 1 could hold a body still in the air
  settings_changed();
}

void NedoDeformable3D::set_can_sleep(bool enabled) {
  can_sleep_ = enabled;
  settings_changed();
}

void NedoDeformable3D::set_sleep_speed(float v) {
  sleep_speed_ = std::max(v, 0.0F);
  settings_changed();
}

void NedoDeformable3D::set_when_off_screen(OffScreen mode) {
  when_off_screen_ = mode;
  update_screen_notifier();
  settings_changed();
}

void NedoDeformable3D::set_off_screen_iterations(int v) {
  off_screen_iterations_ = std::clamp(v, 1, 100);
  settings_changed();
}

bool NedoDeformable3D::is_on_screen() const {
  static const bool headless = DisplayServer::get_singleton()->get_name() == "headless";
  if (screen_notifier_ == nullptr || headless || screen_notifier_->is_on_screen()) {
    return true;
  }
  return shadow_notifier_ != nullptr && shadow_notifier_->is_visible() && shadow_notifier_->is_on_screen();
}

void NedoDeformable3D::update_screen_notifier() {
  const bool wanted = when_off_screen_ != OFF_SCREEN_KEEP && !is_editor();
  if (!wanted && screen_notifier_ != nullptr) {
    for (VisibleOnScreenNotifier3D **notifier : {&screen_notifier_, &shadow_notifier_}) {
      remove_child(*notifier);
      (*notifier)->queue_free();
      *notifier = nullptr;
    }
  }
  // Added once the node is ready (a node cannot take children while it enters the tree).
  if (wanted && screen_notifier_ == nullptr && is_node_ready()) {
    screen_notifier_ = memnew(VisibleOnScreenNotifier3D);
    screen_notifier_->set_name("NedoScreenNotifier");
    add_child(screen_notifier_, false, INTERNAL_MODE_BACK);
    shadow_notifier_ = memnew(VisibleOnScreenNotifier3D);
    shadow_notifier_->set_name("NedoShadowNotifier");
    shadow_notifier_->set_visible(false);
    add_child(shadow_notifier_, false, INTERNAL_MODE_BACK);
    update_screen_bounds();
  }
}

void NedoDeformable3D::update_screen_bounds() {
  AABB world;
  if (screen_notifier_ == nullptr || !is_inside_tree() || !current_world_bounds(world)) {
    return;
  }
  screen_bounds_ = get_global_transform().affine_inverse().xform(world.grow(kScreenMargin));
  update_screen_box();
}

void NedoDeformable3D::update_screen_box() {
  if (screen_notifier_ == nullptr || !is_inside_tree()) {
    return;
  }
  screen_notifier_->set_aabb(screen_bounds_);
  const Transform3D xform = get_global_transform();
  AABB shadow;
  const bool shadows = off_screen_shadows_ && shadow_box(xform.xform(screen_bounds_), shadow);
  if (shadows) {
    shadow_notifier_->set_aabb(xform.affine_inverse().xform(shadow));
  }
  shadow_notifier_->set_visible(shadows);
}

bool NedoDeformable3D::shadow_box(const AABB &world, AABB &out) const {
  if (get_cast_shadows_setting() == SHADOW_CASTING_SETTING_OFF || get_world_3d().is_null()) {
    return false;
  }
  PhysicsDirectSpaceState3D *space = get_world_3d()->get_direct_space_state();
  const Vector3 center = world.get_center();
  const Camera3D *camera = get_viewport() != nullptr ? get_viewport()->get_camera_3d() : nullptr;
  bool found = false;
  const auto add = [&](const Vector3 &point) {
    out = found ? out.expand(point) : AABB(point, Vector3());
    found = true;
  };
  for (DirectionalLight3D *light : directional_lights(get_tree())) {
    if (!light->is_visible_in_tree() || !light->has_shadow() || light->get_world_3d() != get_world_3d() ||
        (light->get_cull_mask() & get_layer_mask()) == 0) {
      continue;
    }
    // A directional light shines along its -Z. The shadow falls where that ray meets a collider (the
    // ground, presumably): the body's corners projected along the light onto that surface, lifted
    // by the margin (the box must stay on the lit side, or it would be seen from beneath the ground).
    const Vector3 direction = -light->get_global_transform().basis.get_column(2).normalized();
    const auto length = static_cast<real_t>(light->get_param(Light3D::PARAM_SHADOW_MAX_DISTANCE));
    Dictionary hit;
    if (space != nullptr) {
      hit = space->intersect_ray(PhysicsRayQueryParameters3D::create(center, center + direction * length));
    }
    const Vector3 normal = hit.is_empty() ? Vector3() : Vector3(hit["normal"]).normalized();
    const real_t facing = normal.dot(direction);
    if (facing > static_cast<real_t>(-0.1)) {
      // Nothing hit, or a grazing light (the shadow streaks off): the whole sweep up to the shadow
      // distance, or to the hit.
      const real_t reach = hit.is_empty() ? length : (Vector3(hit["position"]) - center).length();
      for (int i = 0; i < 8; ++i) {
        add(world.get_endpoint(i));
        add(world.get_endpoint(i) + direction * reach);
      }
      continue;
    }
    // A shadow lies on the lit side of the surface: a camera behind it cannot see it (and the box
    // alone isn't enough: from close by it covers so much of the screen that occlusion culling
    // tests it against a coarse buffer that reaches past the ground's edge).
    const Vector3 point = hit["position"];
    if (camera != nullptr && normal.dot(camera->get_global_position() - point) <= 0) {
      continue;
    }
    for (int i = 0; i < 8; ++i) {
      const Vector3 corner = world.get_endpoint(i);
      const Vector3 landed = corner + direction * std::max(normal.dot(point - corner) / facing, real_t(0));
      add(landed);
      add(landed + normal * kScreenMargin);
    }
  }
  return found;
}

void NedoDeformable3D::set_off_screen_shadows(bool enabled) {
  off_screen_shadows_ = enabled;
  update_screen_box();
}

bool NedoDeformable3D::is_sleeping() const { return group_ && group_->is_sleeping(this); }

void NedoDeformable3D::wake_up() {
  if (group_) {
    group_->wake(this);
  }
}

void NedoDeformable3D::set_time_step(float v) {
  physics_.dt = std::clamp(v, 1.0F / 2000.0F, 1.0F / 30.0F);
  settings_changed();
}

void NedoDeformable3D::set_self_collision(bool v) {
  config_.self_collision = v;
  settings_changed();
}

void NedoDeformable3D::set_contact_radius(float v) {
  physics_.cloth_contact_radius = std::max(v, 1e-5F);
  settings_changed();
}

void NedoDeformable3D::set_collider_radius(float v) {
  physics_.body_contact_radius = std::max(v, 1e-5F);
  settings_changed();
}

void NedoDeformable3D::set_collider_stiffness(float v) {
  physics_.body_contact_stiffness = std::max(v, 0.0F);
  settings_changed();
}

void NedoDeformable3D::set_collider_damping(float v) {
  collider_damping_ = std::isfinite(v) ? std::max(v, 0.0F) : 0.0F;
  running_model_changed(); // the state is kept
}

void NedoDeformable3D::set_contact_stiffness(float v) {
  physics_.cloth_contact_stiffness = std::max(v, 0.0F);
  settings_changed();
}

void NedoDeformable3D::set_query_radius(float v) {
  config_.dat.query_radius = std::max(v, 1e-4F);
  settings_changed();
}

void NedoDeformable3D::set_self_contact_filter_rings(int v) {
  config_.filter_rings = std::clamp(v, 1, 4);
  mark_dirty(); // the topology filter is built with the solver
}

void NedoDeformable3D::set_simulating(bool enabled) {
  simulating_ = enabled;
  settings_changed();
}

void NedoDeformable3D::set_substeps(int v) {
  substeps_ = v < 0 ? 0 : v;
  settings_changed();
}

void NedoDeformable3D::set_gravity_scale(float v) {
  gravity_scale_ = v;
  settings_changed();
}

void NedoDeformable3D::set_external_acceleration(const Vector3 &v) {
  external_acceleration_ = v;
  settings_changed();
}

void NedoDeformable3D::set_motion_frame(const NodePath &path) {
  motion_frame_ = path;
  settings_changed();
}

void NedoDeformable3D::set_inertia_scale(float v) {
  inertia_scale_ = std::clamp(v, 0.0F, 1.0F);
  settings_changed();
}

void NedoDeformable3D::reset_motion_frame() {
  if (group_) {
    group_->reset_motion_frame();
  }
}

Node3D *NedoDeformable3D::motion_frame_node() const {
  if (motion_frame_.is_empty() || !is_inside_tree()) {
    return nullptr;
  }
  return Object::cast_to<Node3D>(get_node_or_null(motion_frame_));
}

void NedoDeformable3D::set_collision_mask(uint32_t mask) {
  collision_mask_ = mask;
  settings_changed();
}

TypedArray<Node3D> NedoDeformable3D::get_colliders_in_contact() const {
  TypedArray<Node3D> out;
  for (const uint64_t id : contacts_) {
    if (auto *node = Object::cast_to<Node3D>(ObjectDB::get_instance(ObjectID(id)))) {
      out.push_back(node);
    }
  }
  return out;
}

void NedoDeformable3D::set_contacts(const std::vector<uint64_t> &touching) {
  const std::vector<uint64_t> before = contacts_;
  contacts_ = touching;
  for (const uint64_t id : before) {
    if (std::find(touching.begin(), touching.end(), id) == touching.end()) {
      if (auto *node = Object::cast_to<Node3D>(ObjectDB::get_instance(ObjectID(id)))) {
        emit_signal("collider_exited", node);
      }
    }
  }
  for (const uint64_t id : touching) {
    if (std::find(before.begin(), before.end(), id) == before.end()) {
      if (auto *node = Object::cast_to<Node3D>(ObjectDB::get_instance(ObjectID(id)))) {
        emit_signal("collider_entered", node);
      }
    }
  }
}

void NedoDeformable3D::set_colliders_in_dat(bool enabled) {
  colliders_in_dat_ = enabled;
  settings_changed();
}

void NedoDeformable3D::copy_solver_settings(NedoDeformable3D *from) {
  if (from == nullptr || from == this) {
    return;
  }
  const bool rebuild = backend_ != from->backend_ || weights_path_ != from->weights_path_ ||
                       config_.filter_rings != from->config_.filter_rings ||
                       config_.rest_exclusion_radius != from->config_.rest_exclusion_radius;
  if (rebuild) {
    keep_state_for_rebuild();
  }
  backend_ = from->backend_;
  weights_path_ = from->weights_path_;
  physics_ = from->physics_;
  config_ = from->config_;
  damping_ = from->damping_;
  extra_damping_ = from->extra_damping_;
  substeps_ = from->substeps_;
  gravity_scale_ = from->gravity_scale_;
  external_acceleration_ = from->external_acceleration_;
  inertia_scale_ = from->inertia_scale_;
  collision_mask_ = from->collision_mask_;
  colliders_in_dat_ = from->colliders_in_dat_;
  if (rebuild) {
    mark_dirty(); // the filter and exclusions are built with the solver
  } else {
    settings_changed();
  }
}

void NedoDeformable3D::set_share_solver(bool enabled) {
  share_solver_ = enabled;
  settings_changed();
}

void NedoDeformable3D::set_damping(float v) {
  damping_ = std::max(v, 0.0F);
  config_.damping_rate = std::max(damping_, extra_damping_);
  settings_changed();
}

void NedoDeformable3D::set_extra_damping(float v) {
  extra_damping_ = std::max(v, 0.0F);
  config_.damping_rate = std::max(damping_, extra_damping_);
  settings_changed();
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
  ClassDB::bind_method(D_METHOD("set_pin_stiffness", "value"), &NedoDeformable3D::set_pin_stiffness);
  ClassDB::bind_method(D_METHOD("get_pin_stiffness"), &NedoDeformable3D::get_pin_stiffness);
  ClassDB::bind_method(D_METHOD("set_grab_stiffness", "value"), &NedoDeformable3D::set_grab_stiffness);
  ClassDB::bind_method(D_METHOD("get_grab_stiffness"), &NedoDeformable3D::get_grab_stiffness);
  ClassDB::bind_method(D_METHOD("set_grab_radius", "value"), &NedoDeformable3D::set_grab_radius);
  ClassDB::bind_method(D_METHOD("get_grab_radius"), &NedoDeformable3D::get_grab_radius);
  ClassDB::bind_method(D_METHOD("set_grab_reach", "value"), &NedoDeformable3D::set_grab_reach);
  ClassDB::bind_method(D_METHOD("get_grab_reach"), &NedoDeformable3D::get_grab_reach);
  ClassDB::bind_method(D_METHOD("grab", "ray_origin", "ray_direction"), &NedoDeformable3D::grab);
  ClassDB::bind_method(D_METHOD("drag_to", "point"), &NedoDeformable3D::drag_to);
  ClassDB::bind_method(D_METHOD("release"), &NedoDeformable3D::release);
  ClassDB::bind_method(D_METHOD("is_grabbed"), &NedoDeformable3D::is_grabbed);
  ClassDB::bind_method(D_METHOD("is_grab_pending"), &NedoDeformable3D::is_grab_pending);
  ClassDB::bind_method(D_METHOD("get_grab_point"), &NedoDeformable3D::get_grab_point);
  ClassDB::bind_method(D_METHOD("get_grab_distance"), &NedoDeformable3D::get_grab_distance);
  ClassDB::bind_method(D_METHOD("get_grabbed_vertices"), &NedoDeformable3D::get_grabbed_vertices);
  ClassDB::bind_method(D_METHOD("set_attachments", "vertices", "targets", "stiffness"),
                       &NedoDeformable3D::set_attachments);
  ClassDB::bind_method(D_METHOD("clear_attachments"), &NedoDeformable3D::clear_attachments);
  ClassDB::bind_method(D_METHOD("get_attachment_count"), &NedoDeformable3D::get_attachment_count);
  ClassDB::bind_method(D_METHOD("attach_to", "collider", "vertices", "stiffness"), &NedoDeformable3D::attach_to,
                       DEFVAL(PackedInt32Array()), DEFVAL(1000.0F));
  ClassDB::bind_method(D_METHOD("detach_from", "collider"), &NedoDeformable3D::detach_from, DEFVAL(Variant()));
  ClassDB::bind_method(D_METHOD("get_surface_attachment_count"), &NedoDeformable3D::get_surface_attachment_count);
  ClassDB::bind_method(D_METHOD("get_surface_attached_vertices"), &NedoDeformable3D::get_surface_attached_vertices);
  ClassDB::bind_method(D_METHOD("set_recover_crossings", "enabled"), &NedoDeformable3D::set_recover_crossings);
  ClassDB::bind_method(D_METHOD("get_recover_crossings"), &NedoDeformable3D::get_recover_crossings);
  ClassDB::bind_method(D_METHOD("set_recover_time", "seconds"), &NedoDeformable3D::set_recover_time);
  ClassDB::bind_method(D_METHOD("get_recover_time"), &NedoDeformable3D::get_recover_time);
  ClassDB::bind_method(D_METHOD("recover"), &NedoDeformable3D::recover);
  ClassDB::bind_method(D_METHOD("get_recovery_count"), &NedoDeformable3D::get_recovery_count);
  ClassDB::bind_method(D_METHOD("get_recovery_collider"), &NedoDeformable3D::get_recovery_collider);
  ClassDB::bind_method(D_METHOD("set_recover_blend_time", "seconds"), &NedoDeformable3D::set_recover_blend_time);
  ClassDB::bind_method(D_METHOD("get_recover_blend_time"), &NedoDeformable3D::get_recover_blend_time);
  ADD_SIGNAL(MethodInfo("recovered"));
  ADD_SIGNAL(MethodInfo("grabbed", PropertyInfo(Variant::VECTOR3, "point"), PropertyInfo(Variant::FLOAT, "distance")));
  ADD_SIGNAL(MethodInfo("grab_missed"));

  ClassDB::bind_method(D_METHOD("set_iterations", "value"), &NedoDeformable3D::set_iterations);
  ClassDB::bind_method(D_METHOD("get_iterations"), &NedoDeformable3D::get_iterations);
  ClassDB::bind_method(D_METHOD("set_convergence_tolerance", "fraction"), &NedoDeformable3D::set_convergence_tolerance);
  ClassDB::bind_method(D_METHOD("get_convergence_tolerance"), &NedoDeformable3D::get_convergence_tolerance);
  ClassDB::bind_method(D_METHOD("set_can_sleep", "enabled"), &NedoDeformable3D::set_can_sleep);
  ClassDB::bind_method(D_METHOD("get_can_sleep"), &NedoDeformable3D::get_can_sleep);
  ClassDB::bind_method(D_METHOD("set_sleep_speed", "metres_per_second"), &NedoDeformable3D::set_sleep_speed);
  ClassDB::bind_method(D_METHOD("get_sleep_speed"), &NedoDeformable3D::get_sleep_speed);
  ClassDB::bind_method(D_METHOD("is_sleeping"), &NedoDeformable3D::is_sleeping);
  ClassDB::bind_method(D_METHOD("set_when_off_screen", "mode"), &NedoDeformable3D::set_when_off_screen);
  ClassDB::bind_method(D_METHOD("get_when_off_screen"), &NedoDeformable3D::get_when_off_screen);
  ClassDB::bind_method(D_METHOD("set_off_screen_iterations", "value"), &NedoDeformable3D::set_off_screen_iterations);
  ClassDB::bind_method(D_METHOD("get_off_screen_iterations"), &NedoDeformable3D::get_off_screen_iterations);
  ClassDB::bind_method(D_METHOD("is_on_screen"), &NedoDeformable3D::is_on_screen);
  ClassDB::bind_method(D_METHOD("set_off_screen_shadows", "enabled"), &NedoDeformable3D::set_off_screen_shadows);
  ClassDB::bind_method(D_METHOD("get_off_screen_shadows"), &NedoDeformable3D::get_off_screen_shadows);
  ClassDB::bind_method(D_METHOD("wake_up"), &NedoDeformable3D::wake_up);
  ADD_SIGNAL(MethodInfo("went_to_sleep"));
  ADD_SIGNAL(MethodInfo("woke_up"));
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
  ClassDB::bind_method(D_METHOD("set_collider_damping", "value"), &NedoDeformable3D::set_collider_damping);
  ClassDB::bind_method(D_METHOD("get_collider_damping"), &NedoDeformable3D::get_collider_damping);
  ClassDB::bind_method(D_METHOD("set_contact_stiffness", "value"), &NedoDeformable3D::set_contact_stiffness);
  ClassDB::bind_method(D_METHOD("get_contact_stiffness"), &NedoDeformable3D::get_contact_stiffness);
  ClassDB::bind_method(D_METHOD("set_query_radius", "value"), &NedoDeformable3D::set_query_radius);
  ClassDB::bind_method(D_METHOD("get_query_radius"), &NedoDeformable3D::get_query_radius);
  ClassDB::bind_method(D_METHOD("set_self_contact_filter_rings", "rings"),
                       &NedoDeformable3D::set_self_contact_filter_rings);
  ClassDB::bind_method(D_METHOD("get_self_contact_filter_rings"), &NedoDeformable3D::get_self_contact_filter_rings);
  ClassDB::bind_method(D_METHOD("set_damping", "value"), &NedoDeformable3D::set_damping);
  ClassDB::bind_method(D_METHOD("get_damping"), &NedoDeformable3D::get_damping);
  ClassDB::bind_method(D_METHOD("set_extra_damping", "value"), &NedoDeformable3D::set_extra_damping);
  ClassDB::bind_method(D_METHOD("get_extra_damping"), &NedoDeformable3D::get_extra_damping);
  ClassDB::bind_method(D_METHOD("set_gravity_scale", "value"), &NedoDeformable3D::set_gravity_scale);
  ClassDB::bind_method(D_METHOD("get_gravity_scale"), &NedoDeformable3D::get_gravity_scale);
  ClassDB::bind_method(D_METHOD("set_external_acceleration", "value"), &NedoDeformable3D::set_external_acceleration);
  ClassDB::bind_method(D_METHOD("get_external_acceleration"), &NedoDeformable3D::get_external_acceleration);
  ClassDB::bind_method(D_METHOD("set_motion_frame", "path"), &NedoDeformable3D::set_motion_frame);
  ClassDB::bind_method(D_METHOD("get_motion_frame"), &NedoDeformable3D::get_motion_frame);
  ClassDB::bind_method(D_METHOD("set_inertia_scale", "value"), &NedoDeformable3D::set_inertia_scale);
  ClassDB::bind_method(D_METHOD("get_inertia_scale"), &NedoDeformable3D::get_inertia_scale);
  ClassDB::bind_method(D_METHOD("reset_motion_frame"), &NedoDeformable3D::reset_motion_frame);
  ClassDB::bind_method(D_METHOD("set_collision_mask", "mask"), &NedoDeformable3D::set_collision_mask);
  ClassDB::bind_method(D_METHOD("get_collision_mask"), &NedoDeformable3D::get_collision_mask);
  ClassDB::bind_method(D_METHOD("set_colliders_in_dat", "enabled"), &NedoDeformable3D::set_colliders_in_dat);
  ClassDB::bind_method(D_METHOD("get_colliders_in_dat"), &NedoDeformable3D::get_colliders_in_dat);
  ClassDB::bind_method(D_METHOD("get_colliders_in_contact"), &NedoDeformable3D::get_colliders_in_contact);
  ADD_SIGNAL(
      MethodInfo("collider_entered", PropertyInfo(Variant::OBJECT, "collider", PROPERTY_HINT_RESOURCE_TYPE, "Node3D")));
  ADD_SIGNAL(
      MethodInfo("collider_exited", PropertyInfo(Variant::OBJECT, "collider", PROPERTY_HINT_RESOURCE_TYPE, "Node3D")));

  ClassDB::bind_method(D_METHOD("set_share_solver", "enabled"), &NedoDeformable3D::set_share_solver);
  ClassDB::bind_method(D_METHOD("get_share_solver"), &NedoDeformable3D::get_share_solver);

  ClassDB::bind_method(D_METHOD("copy_solver_settings", "from"), &NedoDeformable3D::copy_solver_settings);
  ClassDB::bind_method(D_METHOD("reset_simulation"), &NedoDeformable3D::reset_simulation);
  ClassDB::bind_method(D_METHOD("stop_simulation"), &NedoDeformable3D::stop_simulation);
  ClassDB::bind_static_method("NedoDeformable3D", D_METHOD("simulate_bodies", "bodies", "count"),
                              &NedoDeformable3D::simulate_bodies);
  ClassDB::bind_method(D_METHOD("set_initial_positions", "positions"), &NedoDeformable3D::set_initial_positions);
  ClassDB::bind_method(D_METHOD("get_initial_positions"), &NedoDeformable3D::get_initial_positions);
  ClassDB::bind_method(D_METHOD("simulate_steps", "count"), &NedoDeformable3D::simulate_steps);
  ClassDB::bind_method(D_METHOD("pin_vertices_in_box", "local_box"), &NedoDeformable3D::pin_vertices_in_box);
  ClassDB::bind_method(D_METHOD("get_simulated_vertex_count"), &NedoDeformable3D::get_simulated_vertex_count);
  ClassDB::bind_method(D_METHOD("get_simulated_face_count"), &NedoDeformable3D::get_simulated_face_count);
  ClassDB::bind_method(D_METHOD("get_simulated_faces"), &NedoDeformable3D::get_simulated_faces);
  ClassDB::bind_method(D_METHOD("get_simulated_positions"), &NedoDeformable3D::get_simulated_positions);
  ClassDB::bind_method(D_METHOD("set_simulated_positions", "positions"), &NedoDeformable3D::set_simulated_positions);
  ClassDB::bind_method(D_METHOD("get_last_step_stats"), &NedoDeformable3D::get_last_step_stats);
  ClassDB::bind_method(D_METHOD("count_self_intersections"), &NedoDeformable3D::count_self_intersections);
  ClassDB::bind_method(D_METHOD("count_collider_crossings", "vertices", "triangles"),
                       &NedoDeformable3D::count_collider_crossings);
  ClassDB::bind_method(D_METHOD("get_rendered_positions"), &NedoDeformable3D::get_rendered_positions);
  ClassDB::bind_method(D_METHOD("get_rendered_normals"), &NedoDeformable3D::get_rendered_normals);
  ClassDB::bind_method(D_METHOD("get_source_material", "surface"), &NedoDeformable3D::get_source_material);
  ClassDB::bind_method(D_METHOD("get_last_error"), &NedoDeformable3D::get_last_error);

  ADD_PROPERTY(PropertyInfo(Variant::BOOL, "simulating"), "set_simulating", "is_simulating");
  ADD_PROPERTY(PropertyInfo(Variant::INT, "backend", PROPERTY_HINT_ENUM, "CPU,GPU"), "set_backend", "get_backend");
  ADD_PROPERTY(PropertyInfo(Variant::STRING, "weights_path", PROPERTY_HINT_FILE, "*.nedow"), "set_weights_path",
               "get_weights_path");
  // Saved, not shown (thousands of vectors): the editor plugin's Keep and Clear set it.
  ADD_PROPERTY(
      PropertyInfo(Variant::PACKED_VECTOR3_ARRAY, "initial_positions", PROPERTY_HINT_NONE, "", PROPERTY_USAGE_STORAGE),
      "set_initial_positions", "get_initial_positions");

  BIND_ENUM_CONSTANT(BACKEND_CPU);
  BIND_ENUM_CONSTANT(BACKEND_GPU);
  BIND_ENUM_CONSTANT(OFF_SCREEN_KEEP);
  BIND_ENUM_CONSTANT(OFF_SCREEN_REDUCE);
  BIND_ENUM_CONSTANT(OFF_SCREEN_FREEZE);

  ADD_GROUP("Pins", "");
  ADD_PROPERTY(PropertyInfo(Variant::PACKED_INT32_ARRAY, "pinned_vertices"), "set_pinned_vertices",
               "get_pinned_vertices");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "pin_stiffness", PROPERTY_HINT_RANGE, "0,100000,0.1,or_greater,suffix:N/m"),
               "set_pin_stiffness", "get_pin_stiffness");
  ADD_GROUP("Grab", "grab_");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "grab_stiffness", PROPERTY_HINT_RANGE, "0,10000,1,or_greater"),
               "set_grab_stiffness", "get_grab_stiffness");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "grab_radius", PROPERTY_HINT_RANGE, "0,0.5,0.001,or_greater,suffix:m"),
               "set_grab_radius", "get_grab_radius");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "grab_reach", PROPERTY_HINT_RANGE, "0,1,0.001,or_greater,suffix:m"),
               "set_grab_reach", "get_grab_reach");

  ADD_GROUP("Recovery", "recover_");
  ADD_PROPERTY(PropertyInfo(Variant::BOOL, "recover_crossings"), "set_recover_crossings", "get_recover_crossings");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "recover_time", PROPERTY_HINT_RANGE, "0,10,0.05,or_greater,suffix:s"),
               "set_recover_time", "get_recover_time");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "recover_blend_time", PROPERTY_HINT_RANGE, "0,5,0.05,or_greater,suffix:s"),
               "set_recover_blend_time", "get_recover_blend_time");

  ADD_GROUP("Solver", "");
  ADD_PROPERTY(PropertyInfo(Variant::INT, "iterations", PROPERTY_HINT_RANGE, "1,100,1"), "set_iterations",
               "get_iterations");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "convergence_tolerance", PROPERTY_HINT_RANGE, "0,0.5,0.01"),
               "set_convergence_tolerance", "get_convergence_tolerance");
  ADD_PROPERTY(PropertyInfo(Variant::BOOL, "can_sleep"), "set_can_sleep", "get_can_sleep");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "sleep_speed", PROPERTY_HINT_RANGE, "0,0.1,0.001,or_greater,suffix:m/s"),
               "set_sleep_speed", "get_sleep_speed");
  ADD_PROPERTY(PropertyInfo(Variant::INT, "when_off_screen", PROPERTY_HINT_ENUM, "Keep,Reduce,Freeze"),
               "set_when_off_screen", "get_when_off_screen");
  ADD_PROPERTY(PropertyInfo(Variant::INT, "off_screen_iterations", PROPERTY_HINT_RANGE, "1,100,1"),
               "set_off_screen_iterations", "get_off_screen_iterations");
  ADD_PROPERTY(PropertyInfo(Variant::BOOL, "off_screen_shadows"), "set_off_screen_shadows", "get_off_screen_shadows");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "time_step", PROPERTY_HINT_RANGE, "0.0005,0.0333,0.0001,suffix:s"),
               "set_time_step", "get_time_step");
  ADD_PROPERTY(PropertyInfo(Variant::INT, "substeps", PROPERTY_HINT_RANGE, "0,20,1"), "set_substeps", "get_substeps");
  ADD_PROPERTY(PropertyInfo(Variant::BOOL, "self_collision"), "set_self_collision", "get_self_collision");
  ADD_PROPERTY(PropertyInfo(Variant::BOOL, "share_solver"), "set_share_solver", "get_share_solver");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "damping", PROPERTY_HINT_RANGE, "0,10,0.01"), "set_damping", "get_damping");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "gravity_scale", PROPERTY_HINT_RANGE, "-2,2,0.01"), "set_gravity_scale",
               "get_gravity_scale");
  ADD_PROPERTY(PropertyInfo(Variant::VECTOR3, "external_acceleration", PROPERTY_HINT_NONE, "suffix:m/s²"),
               "set_external_acceleration", "get_external_acceleration");
  ADD_PROPERTY(PropertyInfo(Variant::NODE_PATH, "motion_frame", PROPERTY_HINT_NODE_PATH_VALID_TYPES, "Node3D"),
               "set_motion_frame", "get_motion_frame");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "inertia_scale", PROPERTY_HINT_RANGE, "0,1,0.01"), "set_inertia_scale",
               "get_inertia_scale");

  ADD_GROUP("Contact", "");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "contact_radius", PROPERTY_HINT_RANGE, "0.0001,0.05,0.0001,suffix:m"),
               "set_contact_radius", "get_contact_radius");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "collider_radius", PROPERTY_HINT_RANGE, "0.0001,0.05,0.0001,suffix:m"),
               "set_collider_radius", "get_collider_radius");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "collider_stiffness", PROPERTY_HINT_RANGE, "0,100000,1,or_greater"),
               "set_collider_stiffness", "get_collider_stiffness");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "collider_damping", PROPERTY_HINT_RANGE, "0,10,0.01,or_greater"),
               "set_collider_damping", "get_collider_damping");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "contact_stiffness", PROPERTY_HINT_RANGE, "0,100000,1,or_greater"),
               "set_contact_stiffness", "get_contact_stiffness");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "query_radius", PROPERTY_HINT_RANGE, "0.001,0.2,0.001,suffix:m"),
               "set_query_radius", "get_query_radius");
  ADD_PROPERTY(PropertyInfo(Variant::INT, "self_contact_filter_rings", PROPERTY_HINT_RANGE, "1,4,1"),
               "set_self_contact_filter_rings", "get_self_contact_filter_rings");
  ADD_PROPERTY(PropertyInfo(Variant::INT, "collision_mask", PROPERTY_HINT_LAYERS_3D_PHYSICS), "set_collision_mask",
               "get_collision_mask");
  ADD_PROPERTY(PropertyInfo(Variant::BOOL, "colliders_in_dat"), "set_colliders_in_dat", "get_colliders_in_dat");
}

} // namespace godot
