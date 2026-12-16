#include "nedo_cloth_3d.h"

#include <algorithm>
#include <array>
#include <map>

#include <godot_cpp/core/class_db.hpp>

#include "godot_convert.h"

namespace godot {

NedoCloth3D::NedoCloth3D() {
  config_.iterations = 8;
  // Upstream uses 2 rings, which leaves pairs near each other on the mesh unprotected by DAT;
  // coarse cloth then shows local fold-through. 1 ring protects every non-adjacent pair.
  config_.filter_rings = 1;
}

NedoCloth3D::~NedoCloth3D() = default;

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

  const Transform3D xform = build_transform();
  std::vector<nedo::Vec3> rest_world(rest_local_.size());
  for (size_t v = 0; v < rest_local_.size(); ++v) {
    rest_world[v] = to_nedo(xform.xform(to_godot(rest_local_[v])));
  }
  const nedo::Status status = nedo::build_cloth_model(rest_world, faces, pinned, material_, model_);
  if (!status.ok()) {
    last_error_ = "NedoCloth3D: " + String::utf8(status.message().c_str());
    return false;
  }
  faces_clockwise_ = true; // Godot's front faces
  return true;
}

void NedoCloth3D::apply_material_to_model() {
  if (!has_model()) {
    return; // the next build_model uses the material
  }
  nedo::ClothModel updated;
  if (!nedo::build_cloth_model(model_.rest, model_.faces, model_.pinned, material_, updated).ok()) {
    return;
  }
  replace_running_model(updated); // same topology: the state is kept
}

String NedoCloth3D::source_error() const {
  return cloth_mesh_.is_null() ? String("Set cloth_mesh to the mesh that should be simulated.") : String();
}

Ref<Material> NedoCloth3D::source_material() const {
  return cloth_mesh_.is_valid() && cloth_mesh_->get_surface_count() > 0 ? cloth_mesh_->surface_get_material(0)
                                                                        : Ref<Material>();
}

PackedVector3Array NedoCloth3D::source_vertices() const {
  if (cloth_mesh_.is_null() || cloth_mesh_->get_surface_count() < 1) {
    return {};
  }
  const Array arrays = cloth_mesh_->surface_get_arrays(0);
  return arrays[Mesh::ARRAY_VERTEX];
}

void NedoCloth3D::update_editor_preview() {
  if (cloth_mesh_.is_valid()) {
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

// ------------------------------------------------------------------------------------------------
// Bindings
// ------------------------------------------------------------------------------------------------

void NedoCloth3D::_bind_methods() {
  ClassDB::bind_method(D_METHOD("set_cloth_mesh", "mesh"), &NedoCloth3D::set_cloth_mesh);
  ClassDB::bind_method(D_METHOD("get_cloth_mesh"), &NedoCloth3D::get_cloth_mesh);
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

  ADD_PROPERTY(PropertyInfo(Variant::OBJECT, "cloth_mesh", PROPERTY_HINT_RESOURCE_TYPE, "Mesh"), "set_cloth_mesh",
               "get_cloth_mesh");

  ADD_GROUP("Pins", "");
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
}

} // namespace godot
