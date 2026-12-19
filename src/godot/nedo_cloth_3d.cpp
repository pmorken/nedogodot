#include "nedo_cloth_3d.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>

#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/utility_functions.hpp>

#include "cloth_elements.h"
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
  reading_mesh_ = true; // a primitive mesh builds itself when first read, and says it changed
  const int32_t surfaces = cloth_mesh_->get_surface_count();
  if (surfaces > 0) {
    render_arrays_ = cloth_mesh_->surface_get_arrays(0);
  }
  reading_mesh_ = false;
  if (surfaces < 1) {
    last_error_ = "NedoCloth3D: cloth_mesh has no surfaces";
    return false;
  }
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

  const PackedVector2Array uvs = render_arrays_[Mesh::ARRAY_TEX_UV];
  if (rest_from_uv_ && uvs.size() != vertices.size()) {
    last_error_ = "NedoCloth3D: rest_from_uv needs a cloth_mesh with UVs";
    return false;
  }
  std::vector<std::array<int32_t, 3>> faces;
  pattern_.clear();
  for (int64_t t = 0; t + 2 < indices.size(); t += 3) {
    const std::array<int32_t, 3> f = {render_to_sim_[static_cast<size_t>(indices[t])],
                                      render_to_sim_[static_cast<size_t>(indices[t + 1])],
                                      render_to_sim_[static_cast<size_t>(indices[t + 2])]};
    if (f[0] != f[1] && f[1] != f[2] && f[0] != f[2]) {
      faces.push_back(f);
      if (rest_from_uv_) {
        nedo::PatternTriangle corners{};
        for (int64_t c = 0; c < 3; ++c) {
          const Vector2 uv = uvs[indices[t + c]] * uv_scale_;
          corners[static_cast<size_t>(2 * c)] = static_cast<float>(uv.x);
          corners[static_cast<size_t>(2 * c + 1)] = static_cast<float>(uv.y);
        }
        pattern_.push_back(corners);
      }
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
  stitch_rows_.clear();
  stitch_ratios_.clear();
  if (!assemble_model(rest_world, faces, pinned, model_)) {
    return false;
  }
  if (!stitch_points_.is_empty()) {
    place_stitches(model_);
    const nedo::Status status = nedo::add_stitches(model_, stitch_rows_, stitch_ratios_, stitch_stiffness_);
    if (!status.ok()) {
      last_error_ = "NedoCloth3D: " + String::utf8(status.message().c_str());
      return false;
    }
  }
  faces_clockwise_ = true; // Godot's front faces
  return true;
}

bool NedoCloth3D::assemble_model(const std::vector<nedo::Vec3> &rest_world,
                                 const std::vector<std::array<int32_t, 3>> &faces, const std::vector<uint8_t> &pinned,
                                 nedo::ClothModel &out) {
  const nedo::Status status =
      nedo::build_cloth_model(rest_world, faces, pinned, material_, out, pattern_.empty() ? nullptr : &pattern_);
  if (!status.ok()) {
    last_error_ = "NedoCloth3D: " + String::utf8(status.message().c_str());
    return false;
  }
  return true;
}

void NedoCloth3D::place_stitches(const nedo::ClothModel &model) {
  // Within this fraction of an edge from one of its ends, a point is taken to be that end (an
  // end-to-end stitch: its vertices then count as one in the contact filter).
  constexpr float kSnap = 0.01F;
  constexpr float kFar = 0.005F; // warn when a point is farther than this from where it is placed
  const std::vector<nedo::Vec3> &rest = rest_local_;
  int far = 0;
  for (int64_t p = 0; p + 1 < stitch_points_.size(); p += 2) {
    const nedo::Vec3 a = to_nedo(stitch_points_[p]);
    const nedo::Vec3 b = to_nedo(stitch_points_[p + 1]);
    int32_t vertex = -1;
    float best = std::numeric_limits<float>::infinity();
    for (size_t v = 0; v < rest.size(); ++v) {
      const float d = nedo::length(rest[v] - a);
      if (d < best) {
        best = d;
        vertex = static_cast<int32_t>(v);
      }
    }
    std::array<int32_t, 2> edge{-1, -1};
    float ratio = 0.0F;
    float edge_best = std::numeric_limits<float>::infinity();
    for (const auto &e : model.edges) {
      if (e[0] == vertex || e[1] == vertex) {
        continue;
      }
      const nedo::Vec3 &p0 = rest[static_cast<size_t>(e[0])];
      const nedo::Vec3 d = rest[static_cast<size_t>(e[1])] - p0;
      const float len_sq = nedo::dot(d, d);
      const float t = len_sq > 0.0F ? std::clamp(nedo::dot(b - p0, d) / len_sq, 0.0F, 1.0F) : 0.0F;
      const float dist = nedo::length(p0 + t * d - b);
      if (dist < edge_best) {
        edge_best = dist;
        edge = e;
        ratio = t < kSnap ? 0.0F : (t > 1.0F - kSnap ? 1.0F : t);
      }
    }
    if (vertex < 0 || edge[0] < 0) {
      continue;
    }
    far += best > kFar || edge_best > kFar ? 1 : 0;
    stitch_rows_.push_back({vertex, edge[0], edge[1]});
    stitch_ratios_.push_back(ratio);
  }
  if (far > 0) {
    UtilityFunctions::push_warning(
        get_name(), ": ", far, " stitches have a point more than 5 mm from the cloth_mesh's nearest vertex or edge");
  }
}

void NedoCloth3D::apply_material_to_model() {
  if (!has_model()) {
    return; // the next build_model uses the material
  }
  nedo::ClothModel updated;
  if (!nedo::build_cloth_model(model_.rest, model_.faces, model_.pinned, material_, updated,
                               pattern_.empty() ? nullptr : &pattern_)
           .ok() ||
      !nedo::add_stitches(updated, stitch_rows_, stitch_ratios_, stitch_stiffness_).ok()) {
    return;
  }
  replace_running_model(updated); // same topology: the state is kept
}

float NedoCloth3D::get_max_stitch_gap() const {
  if (model_.stitches.empty()) {
    return 0.0F;
  }
  const PackedVector3Array positions = get_simulated_positions();
  if (static_cast<size_t>(positions.size()) != model_.vertex_count()) {
    return 0.0F;
  }
  float worst = 0.0F;
  for (size_t s = 0; s < model_.stitches.size(); ++s) {
    const auto &[i, j, k] = model_.stitches[s];
    const nedo::Vec3 gap = nedo::elements::stitch_gap(to_nedo(positions[i]), to_nedo(positions[j]),
                                                      to_nedo(positions[k]), model_.stitch_ratio[s]);
    worst = std::max(worst, nedo::length(gap));
  }
  return worst;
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
  const Callable changed = callable_mp(this, &NedoCloth3D::cloth_mesh_changed);
  if (cloth_mesh_.is_valid() && cloth_mesh_->is_connected("changed", changed)) {
    cloth_mesh_->disconnect("changed", changed);
  }
  cloth_mesh_ = mesh;
  if (cloth_mesh_.is_valid()) {
    cloth_mesh_->connect("changed", changed);
  }
  cloth_mesh_changed();
}

// The mesh was set or edited (a PlaneMesh's subdivisions in the inspector): rebuilt at the next
// step, and in the editor shown again (a kept starting shape may no longer match it).
void NedoCloth3D::cloth_mesh_changed() {
  if (reading_mesh_) {
    return;
  }
  mark_dirty();
  if (is_editor() && is_inside_tree()) {
    editor_preview();
  } else if (is_editor()) {
    set_mesh(cloth_mesh_);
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

void NedoCloth3D::set_rest_from_uv(bool enabled) {
  rest_from_uv_ = enabled;
  mark_dirty();
}

void NedoCloth3D::set_uv_scale(float metres) {
  uv_scale_ = std::max(metres, 1e-6F);
  mark_dirty();
}

void NedoCloth3D::set_stitches(const PackedVector3Array &pairs) {
  stitch_points_ = pairs;
  mark_dirty(); // the contact filter changes with the stitches
}

void NedoCloth3D::set_stitch_stiffness(float v) {
  stitch_stiffness_ = std::isfinite(v) ? std::max(v, 0.0F) : stitch_stiffness_;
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
  ClassDB::bind_method(D_METHOD("set_rest_from_uv", "enabled"), &NedoCloth3D::set_rest_from_uv);
  ClassDB::bind_method(D_METHOD("get_rest_from_uv"), &NedoCloth3D::get_rest_from_uv);
  ClassDB::bind_method(D_METHOD("set_uv_scale", "metres"), &NedoCloth3D::set_uv_scale);
  ClassDB::bind_method(D_METHOD("get_uv_scale"), &NedoCloth3D::get_uv_scale);
  ClassDB::bind_method(D_METHOD("set_stitches", "pairs"), &NedoCloth3D::set_stitches);
  ClassDB::bind_method(D_METHOD("get_stitches"), &NedoCloth3D::get_stitches);
  ClassDB::bind_method(D_METHOD("set_stitch_stiffness", "value"), &NedoCloth3D::set_stitch_stiffness);
  ClassDB::bind_method(D_METHOD("get_stitch_stiffness"), &NedoCloth3D::get_stitch_stiffness);
  ClassDB::bind_method(D_METHOD("get_stitch_count"), &NedoCloth3D::get_stitch_count);
  ClassDB::bind_method(D_METHOD("get_max_stitch_gap"), &NedoCloth3D::get_max_stitch_gap);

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

  ADD_GROUP("Garment", "");
  ADD_PROPERTY(PropertyInfo(Variant::BOOL, "rest_from_uv"), "set_rest_from_uv", "get_rest_from_uv");
  ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "uv_scale", PROPERTY_HINT_RANGE, "0.001,10,0.001,or_greater,suffix:m"),
               "set_uv_scale", "get_uv_scale");
  ADD_PROPERTY(PropertyInfo(Variant::PACKED_VECTOR3_ARRAY, "stitches"), "set_stitches", "get_stitches");
  ADD_PROPERTY(
      PropertyInfo(Variant::FLOAT, "stitch_stiffness", PROPERTY_HINT_RANGE, "0,1000,0.1,or_greater,suffix:N/m"),
      "set_stitch_stiffness", "get_stitch_stiffness");
}

} // namespace godot
