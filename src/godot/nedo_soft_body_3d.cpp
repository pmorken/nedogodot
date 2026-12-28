#include "nedo_soft_body_3d.h"

#include <algorithm>
#include <cmath>

#include <godot_cpp/classes/array_mesh.hpp>
#include <godot_cpp/classes/standard_material3d.hpp>
#include <godot_cpp/core/class_db.hpp>

#include "godot_convert.h"

namespace godot {

namespace {

struct PresetValues {
  float young_modulus;
  float poisson_ratio;
  float density;
};

bool preset_values(NedoSoftBody3D::MaterialPreset preset, PresetValues &out) {
  switch (preset) {
  case NedoSoftBody3D::PRESET_GEL:
    out = {1.5e4F, 0.45F, 1000.0F};
    return true;
  case NedoSoftBody3D::PRESET_SOFT_RUBBER:
    out = {1.0e5F, 0.4F, 1000.0F};
    return true;
  case NedoSoftBody3D::PRESET_RUBBER:
    out = {1.0e6F, 0.45F, 1100.0F};
    return true;
  case NedoSoftBody3D::PRESET_FOAM:
    out = {5.0e4F, 0.2F, 100.0F};
    return true;
  default:
    return false;
  }
}

// Surface arrays of a tet model: one render vertex per surface vertex (smooth shading), triangles
// in Godot's clockwise front-face order. Positions come from `positions` (local space).
Array surface_arrays(const nedo::ClothModel &model, const std::vector<nedo::Vec3> &positions,
                     const PackedColorArray &colors, std::vector<int32_t> &render_to_sim) {
  std::vector<int32_t> to_render(model.vertex_count(), -1);
  render_to_sim.clear();
  PackedInt32Array indices;
  for (const auto &f : model.faces) {
    for (const size_t c : {size_t{0}, size_t{2}, size_t{1}}) {
      const auto v = static_cast<size_t>(f[c]);
      if (to_render[v] < 0) {
        to_render[v] = static_cast<int32_t>(render_to_sim.size());
        render_to_sim.push_back(static_cast<int32_t>(v));
      }
      indices.push_back(to_render[v]);
    }
  }
  // Rest normals (the CPU backend recomputes them every frame).
  std::vector<nedo::Vec3> normals(model.vertex_count());
  for (const auto &f : model.faces) {
    const nedo::Vec3 &a = positions[static_cast<size_t>(f[0])];
    const nedo::Vec3 n =
        nedo::cross(positions[static_cast<size_t>(f[1])] - a, positions[static_cast<size_t>(f[2])] - a);
    for (const int32_t v : f) {
      normals[static_cast<size_t>(v)] += n;
    }
  }
  PackedVector3Array vertices;
  PackedVector3Array vertex_normals;
  PackedColorArray vertex_colors;
  for (const int32_t v : render_to_sim) {
    vertices.push_back(to_godot(positions[static_cast<size_t>(v)]));
    vertex_normals.push_back(to_godot(normals[static_cast<size_t>(v)]).normalized());
    if (!colors.is_empty()) {
      vertex_colors.push_back(colors[v]);
    }
  }
  Array arrays;
  arrays.resize(Mesh::ARRAY_MAX);
  arrays[Mesh::ARRAY_VERTEX] = vertices;
  arrays[Mesh::ARRAY_NORMAL] = vertex_normals;
  if (!colors.is_empty()) {
    arrays[Mesh::ARRAY_COLOR] = vertex_colors;
  }
  arrays[Mesh::ARRAY_INDEX] = indices;
  return arrays;
}

} // namespace

NedoSoftBody3D::NedoSoftBody3D() {
  // Upstream's squishy-ball configuration.
  config_.iterations = 15;
  config_.dat.query_radius = 0.005F;
  config_.filter_rings = 2;
  config_.rest_exclusion_radius = 0.0025F;
  // Collider contact is a per-vertex penalty: upstream's 1000 suits cloth, but a 4 kg ball resting
  // on a few vertices sinks 3-5 mm into the floor with it; 10000 keeps it within 0.5 mm.
  physics_.body_contact_stiffness = 1.0e4F;
  PresetValues v{};
  preset_values(preset_, v);
  material_.young_modulus = v.young_modulus;
  material_.poisson_ratio = v.poisson_ratio;
  material_.density = v.density;
}

NedoSoftBody3D::~NedoSoftBody3D() = default;

// ------------------------------------------------------------------------------------------------
// Model
// ------------------------------------------------------------------------------------------------

bool NedoSoftBody3D::local_mesh(nedo::TetMesh &mesh, nedo::TetOverrides &overrides, String &error,
                                PackedColorArray *colors) const {
  overrides = nedo::TetOverrides{};
  Ref<NedoTetMesh> source;
  switch (shape_) {
  case SHAPE_BOX:
    source = NedoTetMesh::create_box(size_, resolution_);
    break;
  case SHAPE_BALL:
    source = NedoTetMesh::create_ball(radius_, std::max(2, resolution_));
    break;
  case SHAPE_TET_MESH:
    source = tet_mesh_;
    break;
  case SHAPE_MESH:
    if (source_mesh_.is_valid()) {
      std::vector<nedo::Vec3> positions;
      std::vector<std::array<int32_t, 3>> triangles;
      if (!NedoTetMesh::mesh_triangles(source_mesh_, positions, triangles, error)) {
        error = "source_mesh: " + error;
        return false;
      }
      if (voxel_cache_.is_null()) {
        voxel_cache_ = NedoTetMesh::create_from_mesh(source_mesh_, resolution_, fit_surface_);
      }
      source = voxel_cache_;
    }
    break;
  }
  if (source.is_null()) {
    error = shape_ == SHAPE_MESH ? "no source mesh" : "no tet mesh";
    return false;
  }
  const String problem = source->validate();
  if (!problem.is_empty()) {
    error = problem;
    return false;
  }
  mesh = source->to_core();
  const PackedFloat32Array density = source->get_tet_density();
  const PackedFloat32Array stiffness = source->get_tet_stiffness_scale();
  overrides.density.assign(density.ptr(), density.ptr() + density.size());
  overrides.stiffness_scale.assign(stiffness.ptr(), stiffness.ptr() + stiffness.size());
  if (colors != nullptr) {
    *colors = source->get_vertex_colors();
  }
  return true;
}

bool NedoSoftBody3D::build_model() {
  nedo::TetMesh mesh;
  String error;
  PackedColorArray colors;
  if (!local_mesh(mesh, overrides_, error, &colors)) {
    last_error_ = "NedoSoftBody3D: " + error;
    return false;
  }
  std::vector<uint8_t> pinned(mesh.vertices.size(), 0);
  for (int64_t i = 0; i < pinned_vertices_.size(); ++i) {
    const int32_t v = pinned_vertices_[i];
    if (v >= 0 && static_cast<size_t>(v) < pinned.size()) {
      pinned[static_cast<size_t>(v)] = 1;
    }
  }
  rest_local_ = mesh.vertices;
  const Transform3D xform = build_transform();
  std::vector<nedo::Vec3> rest_world(rest_local_.size());
  for (size_t v = 0; v < rest_local_.size(); ++v) {
    rest_world[v] = to_nedo(xform.xform(to_godot(rest_local_[v])));
  }
  const nedo::Status status = nedo::build_tet_model(rest_world, mesh.tets, pinned, material_, model_, overrides_);
  if (!status.ok()) {
    last_error_ = "NedoSoftBody3D: " + String::utf8(status.message().c_str());
    return false;
  }
  faces_clockwise_ = false; // tet boundaries: counter-clockwise seen from outside
  clear_embedding();
  if (shape_ == SHAPE_MESH && !show_tets_) {
    render_arrays_ = Array();
    render_to_sim_.clear();
    return embed_source_mesh(mesh, xform);
  }
  render_arrays_ = surface_arrays(model_, rest_local_, colors, render_to_sim_);
  return true;
}

void NedoSoftBody3D::clear_embedding() {
  embedded_surfaces_.clear();
  embedded_materials_.clear();
  render_embedding_ = nedo::TetEmbedding{};
  render_rest_normals_.clear();
  render_rest_tangents_.clear();
}

bool NedoSoftBody3D::embed_source_mesh(const nedo::TetMesh &mesh, const Transform3D &xform) {
  std::vector<nedo::Vec3> points;
  std::vector<nedo::Vec3> normals;
  std::vector<nedo::Vec3> tangents;
  bool has_normals = true;
  bool has_tangents = true;
  const Basis normal_basis = xform.basis.inverse().transposed();
  for (int32_t s = 0; s < source_mesh_->get_surface_count(); ++s) {
    const Array arrays = source_mesh_->surface_get_arrays(s);
    const PackedVector3Array vertices = arrays[Mesh::ARRAY_VERTEX];
    const PackedVector3Array vertex_normals = arrays[Mesh::ARRAY_NORMAL];
    const PackedFloat32Array vertex_tangents = arrays[Mesh::ARRAY_TANGENT];
    has_normals = has_normals && vertex_normals.size() == vertices.size();
    has_tangents = has_tangents && vertex_tangents.size() == vertices.size() * 4;
    for (int64_t i = 0; i < vertices.size(); ++i) {
      points.push_back(to_nedo(vertices[i]));
      if (has_normals) {
        normals.push_back(to_nedo(normal_basis.xform(vertex_normals[i])));
      }
      if (has_tangents) {
        tangents.push_back(to_nedo(xform.basis.xform(
            Vector3(vertex_tangents[i * 4], vertex_tangents[i * 4 + 1], vertex_tangents[i * 4 + 2]))));
      }
    }
    embedded_surfaces_.push_back(arrays);
    embedded_materials_.push_back(embedded_surface_material(s));
  }
  const nedo::Status status = nedo::embed_points(mesh, points, render_embedding_);
  if (!status.ok()) {
    last_error_ = "NedoSoftBody3D: " + String::utf8(status.message().c_str());
    clear_embedding();
    return false;
  }
  if (has_normals) {
    render_rest_normals_ = std::move(normals);
  }
  if (has_tangents) {
    render_rest_tangents_ = std::move(tangents);
  }
  return true;
}

Ref<Material> NedoSoftBody3D::embedded_surface_material(int surface) const {
  if (surface_material_.is_valid()) {
    return surface_material_;
  }
  const Ref<Material> own = source_mesh_->surface_get_material(surface);
  return own.is_valid() ? own : source_material();
}

void NedoSoftBody3D::apply_material_to_model() {
  if (!has_model()) {
    return; // the next build_model uses the material
  }
  nedo::ClothModel updated;
  if (!nedo::build_tet_model(model_.rest, model_.tets, model_.pinned, material_, updated, overrides_).ok()) {
    return;
  }
  replace_running_model(updated); // same topology: the state is kept
}

String NedoSoftBody3D::source_error() const {
  if (shape_ == SHAPE_TET_MESH && (tet_mesh_.is_null() || tet_mesh_->get_tet_count() == 0)) {
    return "Set tet_mesh (a NedoTetMesh, e.g. loaded from a .msh, .node / .ele or .json file) or choose a "
           "generated shape.";
  }
  if (shape_ == SHAPE_MESH && (source_mesh_.is_null() || source_mesh_->get_surface_count() == 0)) {
    return "Set source_mesh (a closed Mesh: it is voxelised into tets and drawn embedded in them).";
  }
  return {};
}

Ref<Material> NedoSoftBody3D::source_material() const {
  if (surface_material_.is_valid()) {
    return surface_material_;
  }
  // Per node (a static material would outlive the RenderingServer at exit).
  if (default_material_.is_null()) {
    Ref<StandardMaterial3D> m;
    m.instantiate();
    m->set_albedo(Color(0.95F, 0.6F, 0.35F));
    m->set_roughness(0.6F);
    default_material_ = m;
  }
  return default_material_;
}

PackedVector3Array NedoSoftBody3D::source_vertices() const {
  nedo::TetMesh mesh;
  nedo::TetOverrides overrides;
  String error;
  PackedVector3Array out;
  if (local_mesh(mesh, overrides, error)) {
    for (const nedo::Vec3 &p : mesh.vertices) {
      out.push_back(to_godot(p));
    }
  }
  return out;
}

void NedoSoftBody3D::update_editor_preview() {
  if (!is_editor()) {
    return;
  }
  nedo::TetMesh mesh;
  nedo::TetOverrides overrides;
  String error;
  nedo::ClothModel model;
  PackedColorArray colors;
  if (!local_mesh(mesh, overrides, error, &colors) ||
      !nedo::build_tet_model(mesh.vertices, mesh.tets, {}, nedo::TetMaterial{}, model).ok()) {
    set_mesh(Ref<Mesh>());
    return;
  }
  Ref<ArrayMesh> preview;
  preview.instantiate();
  if (shape_ == SHAPE_MESH && !show_tets_) {
    for (int32_t s = 0; s < source_mesh_->get_surface_count(); ++s) {
      preview->add_surface_from_arrays(Mesh::PRIMITIVE_TRIANGLES, source_mesh_->surface_get_arrays(s));
      preview->surface_set_material(s, embedded_surface_material(s));
    }
  } else {
    std::vector<int32_t> render_to_sim;
    preview->add_surface_from_arrays(Mesh::PRIMITIVE_TRIANGLES,
                                     surface_arrays(model, mesh.vertices, colors, render_to_sim));
    preview->surface_set_material(0, source_material());
  }
  set_mesh(preview);
}

Ref<NedoTetMesh> NedoSoftBody3D::get_generated_tet_mesh() const {
  nedo::TetMesh mesh;
  nedo::TetOverrides overrides;
  String error;
  if (!local_mesh(mesh, overrides, error)) {
    return {};
  }
  Ref<NedoTetMesh> out;
  out.instantiate();
  out->from_core(mesh);
  return out;
}

int NedoSoftBody3D::count_inverted_tets() const {
  const PackedVector3Array x = get_simulated_positions();
  if (x.is_empty()) {
    return 0;
  }
  int inverted = 0;
  for (const auto &t : model_.tets) {
    const Vector3 a = x[t[0]];
    inverted += (x[t[1]] - a).dot((x[t[2]] - a).cross(x[t[3]] - a)) < 0.0 ? 1 : 0;
  }
  return inverted;
}

// ------------------------------------------------------------------------------------------------
// Properties
// ------------------------------------------------------------------------------------------------

void NedoSoftBody3D::source_changed() {
  voxel_cache_.unref();
  mark_dirty();
  editor_preview();
  update_configuration_warnings();
}

void NedoSoftBody3D::set_shape(Shape shape) {
  shape_ = shape;
  source_changed();
  notify_property_list_changed();
}

void NedoSoftBody3D::set_size(const Vector3 &size) {
  size_ = Vector3(std::max(size.x, static_cast<real_t>(1e-3)), std::max(size.y, static_cast<real_t>(1e-3)),
                  std::max(size.z, static_cast<real_t>(1e-3)));
  source_changed();
}

void NedoSoftBody3D::set_radius(float radius) {
  radius_ = std::max(radius, 1e-3F);
  source_changed();
}

void NedoSoftBody3D::set_resolution(int resolution) {
  resolution_ = std::clamp(resolution, 1, 64);
  source_changed();
}

void NedoSoftBody3D::set_tet_mesh(const Ref<NedoTetMesh> &mesh) {
  tet_mesh_ = mesh;
  source_changed();
}

void NedoSoftBody3D::set_source_mesh(const Ref<Mesh> &mesh) {
  const Callable on_changed = callable_mp(this, &NedoSoftBody3D::source_changed);
  if (source_mesh_.is_valid() && source_mesh_->is_connected("changed", on_changed)) {
    source_mesh_->disconnect("changed", on_changed);
  }
  source_mesh_ = mesh;
  if (source_mesh_.is_valid()) {
    source_mesh_->connect("changed", on_changed); // e.g. a PrimitiveMesh edited in the inspector
  }
  source_changed();
}

void NedoSoftBody3D::set_fit_surface(bool enabled) {
  fit_surface_ = enabled;
  source_changed();
}

void NedoSoftBody3D::set_show_tets(bool enabled) {
  show_tets_ = enabled;
  if (is_running()) {
    keep_state_for_rebuild(); // same tets: only the rendering changes
  }
  mark_dirty();
  editor_preview();
}

void NedoSoftBody3D::set_surface_material(const Ref<Material> &material) {
  surface_material_ = material;
  for (size_t s = 0; s < embedded_materials_.size(); ++s) {
    embedded_materials_[s] = embedded_surface_material(static_cast<int>(s));
  }
  editor_preview();
}

void NedoSoftBody3D::material_edited() {
  PresetValues v{};
  if (preset_values(preset_, v) && (v.young_modulus != material_.young_modulus ||
                                    v.poisson_ratio != material_.poisson_ratio || v.density != material_.density)) {
    preset_ = PRESET_CUSTOM;
    notify_property_list_changed();
  }
  apply_material_to_model();
}

void NedoSoftBody3D::set_material_preset(MaterialPreset preset) {
  preset_ = preset;
  PresetValues v{};
  if (preset_values(preset, v)) {
    material_.young_modulus = v.young_modulus;
    material_.poisson_ratio = v.poisson_ratio;
    material_.density = v.density;
    apply_material_to_model();
  }
  notify_property_list_changed();
}

void NedoSoftBody3D::set_young_modulus(float v) {
  material_.young_modulus = std::max(v, 1.0F);
  material_edited();
}

void NedoSoftBody3D::set_poisson_ratio(float v) {
  material_.poisson_ratio = std::clamp(v, -0.99F, 0.495F);
  material_edited();
}

void NedoSoftBody3D::set_density(float v) {
  material_.density = std::max(v, 1e-3F);
  material_edited();
}

void NedoSoftBody3D::set_lame_shift(bool enabled) {
  material_.lame_shift = enabled;
  apply_material_to_model();
}

void NedoSoftBody3D::set_internal_damping(float v) {
  material_.internal_damping = std::isfinite(v) ? std::max(v, 0.0F) : 0.0F;
  apply_material_to_model();
}

void NedoSoftBody3D::set_friction(float v) {
  material_.friction = std::max(v, 0.0F);
  apply_material_to_model();
}

void NedoSoftBody3D::set_self_friction(float v) {
  material_.cloth_friction = v; // negative: same as friction
  apply_material_to_model();
}

void NedoSoftBody3D::set_rest_exclusion_radius(float v) {
  config_.rest_exclusion_radius = std::max(v, 0.0F);
  mark_dirty(); // the exclusions are built with the solver
}

void NedoSoftBody3D::_validate_property(PropertyInfo &property) const {
  const String name = property.name;
  if ((name == "size" && shape_ != SHAPE_BOX) || (name == "radius" && shape_ != SHAPE_BALL) ||
      (name == "resolution" && shape_ == SHAPE_TET_MESH) || (name == "tet_mesh" && shape_ != SHAPE_TET_MESH) ||
      ((name == "source_mesh" || name == "fit_surface" || name == "show_tets") && shape_ != SHAPE_MESH)) {
    property.usage = PROPERTY_USAGE_NO_EDITOR;
  }
}

void NedoSoftBody3D::_bind_methods() {
  ClassDB::bind_method(D_METHOD("set_shape", "shape"), &NedoSoftBody3D::set_shape);
  ClassDB::bind_method(D_METHOD("get_shape"), &NedoSoftBody3D::get_shape);
  ClassDB::bind_method(D_METHOD("set_size", "size"), &NedoSoftBody3D::set_size);
  ClassDB::bind_method(D_METHOD("get_size"), &NedoSoftBody3D::get_size);
  ClassDB::bind_method(D_METHOD("set_radius", "radius"), &NedoSoftBody3D::set_radius);
  ClassDB::bind_method(D_METHOD("get_radius"), &NedoSoftBody3D::get_radius);
  ClassDB::bind_method(D_METHOD("set_resolution", "resolution"), &NedoSoftBody3D::set_resolution);
  ClassDB::bind_method(D_METHOD("get_resolution"), &NedoSoftBody3D::get_resolution);
  ClassDB::bind_method(D_METHOD("set_tet_mesh", "mesh"), &NedoSoftBody3D::set_tet_mesh);
  ClassDB::bind_method(D_METHOD("get_tet_mesh"), &NedoSoftBody3D::get_tet_mesh);
  ClassDB::bind_method(D_METHOD("set_source_mesh", "mesh"), &NedoSoftBody3D::set_source_mesh);
  ClassDB::bind_method(D_METHOD("get_source_mesh"), &NedoSoftBody3D::get_source_mesh);
  ClassDB::bind_method(D_METHOD("set_fit_surface", "enabled"), &NedoSoftBody3D::set_fit_surface);
  ClassDB::bind_method(D_METHOD("get_fit_surface"), &NedoSoftBody3D::get_fit_surface);
  ClassDB::bind_method(D_METHOD("set_show_tets", "enabled"), &NedoSoftBody3D::set_show_tets);
  ClassDB::bind_method(D_METHOD("get_show_tets"), &NedoSoftBody3D::get_show_tets);
  ClassDB::bind_method(D_METHOD("set_surface_material", "material"), &NedoSoftBody3D::set_surface_material);
  ClassDB::bind_method(D_METHOD("get_surface_material"), &NedoSoftBody3D::get_surface_material);
  ClassDB::bind_method(D_METHOD("set_material_preset", "preset"), &NedoSoftBody3D::set_material_preset);
  ClassDB::bind_method(D_METHOD("get_material_preset"), &NedoSoftBody3D::get_material_preset);
  ClassDB::bind_method(D_METHOD("set_young_modulus", "value"), &NedoSoftBody3D::set_young_modulus);
  ClassDB::bind_method(D_METHOD("get_young_modulus"), &NedoSoftBody3D::get_young_modulus);
  ClassDB::bind_method(D_METHOD("set_poisson_ratio", "value"), &NedoSoftBody3D::set_poisson_ratio);
  ClassDB::bind_method(D_METHOD("get_poisson_ratio"), &NedoSoftBody3D::get_poisson_ratio);
  ClassDB::bind_method(D_METHOD("set_density", "value"), &NedoSoftBody3D::set_density);
  ClassDB::bind_method(D_METHOD("get_density"), &NedoSoftBody3D::get_density);
  ClassDB::bind_method(D_METHOD("set_lame_shift", "enabled"), &NedoSoftBody3D::set_lame_shift);
  ClassDB::bind_method(D_METHOD("get_lame_shift"), &NedoSoftBody3D::get_lame_shift);
  ClassDB::bind_method(D_METHOD("set_internal_damping", "value"), &NedoSoftBody3D::set_internal_damping);
  ClassDB::bind_method(D_METHOD("get_internal_damping"), &NedoSoftBody3D::get_internal_damping);
  ClassDB::bind_method(D_METHOD("set_friction", "value"), &NedoSoftBody3D::set_friction);
  ClassDB::bind_method(D_METHOD("get_friction"), &NedoSoftBody3D::get_friction);
  ClassDB::bind_method(D_METHOD("set_self_friction", "value"), &NedoSoftBody3D::set_self_friction);
  ClassDB::bind_method(D_METHOD("get_self_friction"), &NedoSoftBody3D::get_self_friction);
  ClassDB::bind_method(D_METHOD("set_rest_exclusion_radius", "value"), &NedoSoftBody3D::set_rest_exclusion_radius);
  ClassDB::bind_method(D_METHOD("get_rest_exclusion_radius"), &NedoSoftBody3D::get_rest_exclusion_radius);
  ClassDB::bind_method(D_METHOD("get_generated_tet_mesh"), &NedoSoftBody3D::get_generated_tet_mesh);
  ClassDB::bind_method(D_METHOD("get_tet_count"), &NedoSoftBody3D::get_tet_count);
  ClassDB::bind_method(D_METHOD("count_inverted_tets"), &NedoSoftBody3D::count_inverted_tets);
  ClassDB::bind_method(D_METHOD("get_embedding_outside_count"), &NedoSoftBody3D::get_embedding_outside_count);

  BIND_ENUM_CONSTANT(SHAPE_BOX);
  BIND_ENUM_CONSTANT(SHAPE_BALL);
  BIND_ENUM_CONSTANT(SHAPE_TET_MESH);
  BIND_ENUM_CONSTANT(SHAPE_MESH);
  BIND_ENUM_CONSTANT(PRESET_CUSTOM);
  BIND_ENUM_CONSTANT(PRESET_GEL);
  BIND_ENUM_CONSTANT(PRESET_SOFT_RUBBER);
  BIND_ENUM_CONSTANT(PRESET_RUBBER);
  BIND_ENUM_CONSTANT(PRESET_FOAM);

  ADD_GROUP("Shape", "");
  ADD_PROPERTY(PropertyInfo(Variant::INT, "shape", PROPERTY_HINT_ENUM, "Box,Ball,Tet Mesh,Mesh"), "set_shape",
               "get_shape");
  ADD_PROPERTY(PropertyInfo(Variant::VECTOR3, "size", PROPERTY_HINT_NONE, "suffix:m"), "set_size", "get_size");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "radius", PROPERTY_HINT_RANGE, "0.001,5,0.001,or_greater,suffix:m"),
               "set_radius", "get_radius");
  ADD_PROPERTY(PropertyInfo(Variant::INT, "resolution", PROPERTY_HINT_RANGE, "1,64,1"), "set_resolution",
               "get_resolution");
  ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "tet_mesh", PROPERTY_HINT_RESOURCE_TYPE, "NedoTetMesh"), "set_tet_mesh",
               "get_tet_mesh");
  ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "source_mesh", PROPERTY_HINT_RESOURCE_TYPE, "Mesh"), "set_source_mesh",
               "get_source_mesh");
  ADD_PROPERTY(PropertyInfo(Variant::BOOL, "fit_surface"), "set_fit_surface", "get_fit_surface");
  ADD_PROPERTY(PropertyInfo(Variant::BOOL, "show_tets"), "set_show_tets", "get_show_tets");
  ADD_PROPERTY(
      PropertyInfo(Variant::OBJECT, "surface_material", PROPERTY_HINT_RESOURCE_TYPE, "BaseMaterial3D,ShaderMaterial"),
      "set_surface_material", "get_surface_material");

  // The preset is set before the values it implies (property order is load order), so a saved
  // Custom material keeps its own values.
  ADD_GROUP("Material", "");
  ADD_PROPERTY(PropertyInfo(Variant::INT, "material_preset", PROPERTY_HINT_ENUM, "Custom,Gel,Soft Rubber,Rubber,Foam"),
               "set_material_preset", "get_material_preset");
  ADD_PROPERTY(
      PropertyInfo(Variant::FLOAT, "young_modulus", PROPERTY_HINT_RANGE, "100,10000000,1,exp,or_greater,suffix:Pa"),
      "set_young_modulus", "get_young_modulus");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "poisson_ratio", PROPERTY_HINT_RANGE, "-0.99,0.495,0.005"),
               "set_poisson_ratio", "get_poisson_ratio");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "density", PROPERTY_HINT_RANGE, "1,20000,1,or_greater,suffix:kg/m³"),
               "set_density", "get_density");
  ADD_PROPERTY(PropertyInfo(Variant::BOOL, "lame_shift"), "set_lame_shift", "get_lame_shift");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "internal_damping", PROPERTY_HINT_RANGE, "0,10,0.01,or_greater"),
               "set_internal_damping", "get_internal_damping");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "friction", PROPERTY_HINT_RANGE, "0,2,0.01"), "set_friction",
               "get_friction");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "self_friction", PROPERTY_HINT_RANGE, "-1,2,0.01"), "set_self_friction",
               "get_self_friction");

  ADD_GROUP("Contact", "");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "rest_exclusion_radius", PROPERTY_HINT_RANGE, "0,0.05,0.0001,suffix:m"),
               "set_rest_exclusion_radius", "get_rest_exclusion_radius");
}

} // namespace godot
