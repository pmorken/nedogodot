#include "nedo_tet_mesh.h"

#include <algorithm>
#include <cmath>

#include <godot_cpp/classes/array_mesh.hpp>
#include <godot_cpp/classes/file_access.hpp>
#include <godot_cpp/classes/json.hpp>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/utility_functions.hpp>

#include "tet_embedding.h"
#include "tet_io.h"
#include "tet_model.h"

namespace godot {

namespace {

String to_godot_string(const std::string &s) { return String::utf8(s.c_str()); }

bool read_text(const String &path, std::string &out, String &error) {
  if (!FileAccess::file_exists(path)) {
    error = "file not found: " + path;
    return false;
  }
  const String text = FileAccess::get_file_as_string(path);
  const CharString utf8 = text.utf8();
  out.assign(utf8.get_data(), static_cast<size_t>(utf8.length()));
  return true;
}

// Accepts [[x, y, z], ...] or a flat [x, y, z, ...] array.
bool flatten_numbers(const Variant &value, size_t width, std::vector<double> &out) {
  if (value.get_type() != Variant::ARRAY) {
    return false;
  }
  const Array array = value;
  for (int64_t i = 0; i < array.size(); ++i) {
    const Variant &item = array[i];
    if (item.get_type() == Variant::ARRAY) {
      const Array row = item;
      if (static_cast<size_t>(row.size()) != width) {
        return false;
      }
      for (int64_t k = 0; k < row.size(); ++k) {
        out.push_back(static_cast<double>(row[k]));
      }
    } else if (item.get_type() == Variant::FLOAT || item.get_type() == Variant::INT) {
      out.push_back(static_cast<double>(item));
    } else {
      return false;
    }
  }
  return out.size() % width == 0;
}

} // namespace

void NedoTetMesh::set_vertices(const PackedVector3Array &vertices) {
  vertices_ = vertices;
  emit_changed();
}

void NedoTetMesh::set_tets(const PackedInt32Array &tets) {
  tets_ = tets;
  emit_changed();
}

void NedoTetMesh::set_tet_density(const PackedFloat32Array &density) {
  tet_density_ = density;
  emit_changed();
}

void NedoTetMesh::set_tet_stiffness_scale(const PackedFloat32Array &scale) {
  tet_stiffness_scale_ = scale;
  emit_changed();
}

void NedoTetMesh::set_vertex_colors(const PackedColorArray &colors) {
  vertex_colors_ = colors;
  emit_changed();
}

void NedoTetMesh::set_source_file(const String &path) {
  source_file_ = path;
  if (path.is_empty()) {
    return;
  }
  if (!read_file(path)) {
    UtilityFunctions::push_error("NedoTetMesh: " + last_error_);
  }
}

nedo::TetMesh NedoTetMesh::to_core() const {
  nedo::TetMesh mesh;
  mesh.vertices.reserve(static_cast<size_t>(vertices_.size()));
  for (int64_t i = 0; i < vertices_.size(); ++i) {
    const Vector3 &v = vertices_[i];
    mesh.vertices.emplace_back(static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z));
  }
  for (int64_t t = 0; t + 3 < tets_.size(); t += 4) {
    mesh.tets.push_back({tets_[t], tets_[t + 1], tets_[t + 2], tets_[t + 3]});
  }
  return mesh;
}

void NedoTetMesh::from_core(const nedo::TetMesh &mesh) {
  vertices_.resize(static_cast<int64_t>(mesh.vertices.size()));
  for (size_t v = 0; v < mesh.vertices.size(); ++v) {
    vertices_.set(static_cast<int64_t>(v), Vector3(mesh.vertices[v].x, mesh.vertices[v].y, mesh.vertices[v].z));
  }
  tets_.resize(static_cast<int64_t>(mesh.tets.size() * 4));
  for (size_t t = 0; t < mesh.tets.size(); ++t) {
    for (size_t c = 0; c < 4; ++c) {
      tets_.set(static_cast<int64_t>(4 * t + c), mesh.tets[t][c]);
    }
  }
  emit_changed();
}

bool NedoTetMesh::read_file(const String &path) {
  last_error_ = String();
  const String extension = path.get_extension().to_lower();
  nedo::TetMesh mesh;
  nedo::Status status;
  PackedFloat32Array density;
  PackedFloat32Array stiffness;
  if (extension == "node" || extension == "ele") {
    const String base = path.get_basename();
    std::string node;
    std::string ele;
    String error;
    if (!read_text(base + String(".node"), node, error) || !read_text(base + String(".ele"), ele, error)) {
      last_error_ = error + " (TetGen meshes need both the .node and the .ele file)";
      return false;
    }
    status = nedo::parse_tetgen(node, ele, mesh);
  } else if (extension == "msh") {
    std::string text;
    if (!read_text(path, text, last_error_)) {
      return false;
    }
    status = nedo::parse_gmsh(text, mesh);
  } else if (extension == "json") {
    if (!FileAccess::file_exists(path)) {
      last_error_ = "file not found: " + path;
      return false;
    }
    const Variant parsed = JSON::parse_string(FileAccess::get_file_as_string(path));
    if (parsed.get_type() != Variant::DICTIONARY) {
      last_error_ = "JSON: expected an object with \"vertices\" and \"tets\"";
      return false;
    }
    const Dictionary root = parsed;
    std::vector<double> vertices;
    std::vector<double> tets;
    if (!flatten_numbers(root.get("vertices", Variant()), 3, vertices) ||
        !flatten_numbers(root.get("tets", Variant()), 4, tets)) {
      last_error_ = "JSON: \"vertices\" must be [[x, y, z], ...] and \"tets\" [[a, b, c, d], ...]";
      return false;
    }
    for (size_t i = 0; i < vertices.size(); i += 3) {
      mesh.vertices.emplace_back(static_cast<float>(vertices[i]), static_cast<float>(vertices[i + 1]),
                                 static_cast<float>(vertices[i + 2]));
    }
    for (size_t i = 0; i < tets.size(); i += 4) {
      mesh.tets.push_back({static_cast<int32_t>(tets[i]), static_cast<int32_t>(tets[i + 1]),
                           static_cast<int32_t>(tets[i + 2]), static_cast<int32_t>(tets[i + 3])});
    }
    for (const char *key : {"density", "stiffness_scale"}) {
      std::vector<double> values;
      if (root.has(key)) {
        if (!flatten_numbers(root[key], 1, values) || values.size() != mesh.tets.size()) {
          last_error_ = String("JSON: \"") + key + "\" needs one number per tet";
          return false;
        }
        PackedFloat32Array &target = String(key) == "density" ? density : stiffness;
        for (const double v : values) {
          target.push_back(static_cast<float>(v));
        }
      }
    }
    status = nedo::finish_tet_mesh(mesh);
  } else {
    last_error_ = "unsupported file type ." + extension + " (use .node / .ele, .msh or .json)";
    return false;
  }
  if (!status.ok()) {
    last_error_ = to_godot_string(status.message());
    return false;
  }
  tet_density_ = density;
  tet_stiffness_scale_ = stiffness;
  vertex_colors_.clear(); // vertices may have been dropped or renumbered
  from_core(mesh);
  return true;
}

PackedInt32Array NedoTetMesh::get_surface_faces() const {
  PackedInt32Array out;
  nedo::ClothModel model;
  const nedo::TetMesh mesh = to_core();
  if (!nedo::build_tet_model(mesh.vertices, mesh.tets, {}, nedo::TetMaterial{}, model).ok()) {
    return out;
  }
  for (const auto &f : model.faces) {
    out.push_back(f[0]);
    out.push_back(f[1]);
    out.push_back(f[2]);
  }
  return out;
}

String NedoTetMesh::validate() const {
  if (tets_.size() % 4 != 0) {
    return "tets must hold 4 indices per tet";
  }
  const nedo::TetMesh mesh = to_core();
  if (!tet_density_.is_empty() && static_cast<size_t>(tet_density_.size()) != mesh.tets.size()) {
    return "tet_density must be empty or hold one value per tet";
  }
  if (!tet_stiffness_scale_.is_empty() && static_cast<size_t>(tet_stiffness_scale_.size()) != mesh.tets.size()) {
    return "tet_stiffness_scale must be empty or hold one value per tet";
  }
  if (!vertex_colors_.is_empty() && vertex_colors_.size() != vertices_.size()) {
    return "vertex_colors must be empty or hold one colour per vertex";
  }
  nedo::ClothModel model;
  const nedo::Status status = nedo::build_tet_model(mesh.vertices, mesh.tets, {}, nedo::TetMaterial{}, model);
  return status.ok() ? String() : to_godot_string(status.message());
}

Ref<NedoTetMesh> NedoTetMesh::create_box(const Vector3 &size, int resolution) {
  const real_t longest = std::max({size.x, size.y, size.z});
  if (!(longest > 0.0) || resolution < 1 || resolution > 128) {
    UtilityFunctions::push_error("NedoTetMesh.create_box: size must be positive and resolution in [1, 128]");
    return {};
  }
  std::array<int, 3> cells{};
  for (int a = 0; a < 3; ++a) {
    cells[static_cast<size_t>(a)] =
        std::max(1, static_cast<int>(std::lround(static_cast<double>(size[a] / longest) * resolution)));
  }
  nedo::TetMesh mesh;
  if (!nedo::make_tet_box(cells[0], cells[1], cells[2], 1.0F, mesh).ok()) {
    return {};
  }
  // Unit cells scaled per axis to the exact size (positive scaling keeps the tets positive).
  for (nedo::Vec3 &p : mesh.vertices) {
    p = {static_cast<float>((p.x / cells[0] - 0.5) * size.x), static_cast<float>((p.y / cells[1] - 0.5) * size.y),
         static_cast<float>((p.z / cells[2] - 0.5) * size.z)};
  }
  Ref<NedoTetMesh> out;
  out.instantiate();
  out->from_core(mesh);
  return out;
}

Ref<NedoTetMesh> NedoTetMesh::create_ball(float radius, int resolution) {
  nedo::TetMesh mesh;
  const nedo::Status status = nedo::make_tet_ball(radius, resolution, mesh);
  if (!status.ok()) {
    UtilityFunctions::push_error("NedoTetMesh.create_ball: " + to_godot_string(status.message()));
    return {};
  }
  Ref<NedoTetMesh> out;
  out.instantiate();
  out->from_core(mesh);
  return out;
}

bool NedoTetMesh::mesh_triangles(const Ref<Mesh> &mesh, std::vector<nedo::Vec3> &positions,
                                 std::vector<std::array<int32_t, 3>> &triangles, String &error) {
  positions.clear();
  triangles.clear();
  if (mesh.is_null() || mesh->get_surface_count() == 0) {
    error = "the mesh has no surfaces";
    return false;
  }
  const auto *array_mesh = Object::cast_to<ArrayMesh>(mesh.ptr());
  for (int32_t s = 0; s < mesh->get_surface_count(); ++s) {
    if (array_mesh != nullptr && array_mesh->surface_get_primitive_type(s) != Mesh::PRIMITIVE_TRIANGLES) {
      error = vformat("surface %d is not made of triangles", s);
      return false;
    }
    const Array arrays = mesh->surface_get_arrays(s);
    const PackedVector3Array vertices = arrays[Mesh::ARRAY_VERTEX];
    const PackedInt32Array indices = arrays[Mesh::ARRAY_INDEX];
    const auto base = static_cast<int32_t>(positions.size());
    for (const Vector3 &v : vertices) {
      positions.emplace_back(static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z));
    }
    const int64_t corners = indices.is_empty() ? vertices.size() : indices.size();
    for (int64_t c = 0; c + 2 < corners; c += 3) {
      const auto corner = [&](int64_t i) { return base + (indices.is_empty() ? static_cast<int32_t>(i) : indices[i]); };
      triangles.push_back({corner(c), corner(c + 1), corner(c + 2)});
    }
  }
  if (triangles.empty()) {
    error = "the mesh has no triangles";
    return false;
  }
  return true;
}

Ref<NedoTetMesh> NedoTetMesh::create_from_mesh(const Ref<Mesh> &mesh, int resolution, bool fit) {
  std::vector<nedo::Vec3> positions;
  std::vector<std::array<int32_t, 3>> triangles;
  String error;
  if (!mesh_triangles(mesh, positions, triangles, error)) {
    UtilityFunctions::push_error("NedoTetMesh.create_from_mesh: " + error);
    return {};
  }
  nedo::TetMesh tets;
  const nedo::Status status = nedo::make_tet_voxels(positions, triangles, resolution, tets);
  if (!status.ok()) {
    UtilityFunctions::push_error("NedoTetMesh.create_from_mesh: " + to_godot_string(status.message()));
    return {};
  }
  if (fit) {
    nedo::fit_to_surface(tets, positions, triangles);
  }
  Ref<NedoTetMesh> out;
  out.instantiate();
  out->from_core(tets);
  return out;
}

Ref<NedoTetMesh> NedoTetMesh::load_file(const String &path) {
  Ref<NedoTetMesh> out;
  out.instantiate();
  if (!out->read_file(path)) {
    UtilityFunctions::push_error("NedoTetMesh.load_file: " + out->get_last_error());
    return {};
  }
  return out;
}

void NedoTetMesh::_bind_methods() {
  ClassDB::bind_method(D_METHOD("set_vertices", "vertices"), &NedoTetMesh::set_vertices);
  ClassDB::bind_method(D_METHOD("get_vertices"), &NedoTetMesh::get_vertices);
  ClassDB::bind_method(D_METHOD("set_tets", "tets"), &NedoTetMesh::set_tets);
  ClassDB::bind_method(D_METHOD("get_tets"), &NedoTetMesh::get_tets);
  ClassDB::bind_method(D_METHOD("set_tet_density", "density"), &NedoTetMesh::set_tet_density);
  ClassDB::bind_method(D_METHOD("get_tet_density"), &NedoTetMesh::get_tet_density);
  ClassDB::bind_method(D_METHOD("set_tet_stiffness_scale", "scale"), &NedoTetMesh::set_tet_stiffness_scale);
  ClassDB::bind_method(D_METHOD("get_tet_stiffness_scale"), &NedoTetMesh::get_tet_stiffness_scale);
  ClassDB::bind_method(D_METHOD("set_vertex_colors", "colors"), &NedoTetMesh::set_vertex_colors);
  ClassDB::bind_method(D_METHOD("get_vertex_colors"), &NedoTetMesh::get_vertex_colors);
  ClassDB::bind_method(D_METHOD("set_source_file", "path"), &NedoTetMesh::set_source_file);
  ClassDB::bind_method(D_METHOD("get_source_file"), &NedoTetMesh::get_source_file);
  ClassDB::bind_method(D_METHOD("get_vertex_count"), &NedoTetMesh::get_vertex_count);
  ClassDB::bind_method(D_METHOD("get_tet_count"), &NedoTetMesh::get_tet_count);
  ClassDB::bind_method(D_METHOD("get_surface_faces"), &NedoTetMesh::get_surface_faces);
  ClassDB::bind_method(D_METHOD("validate"), &NedoTetMesh::validate);
  ClassDB::bind_method(D_METHOD("get_last_error"), &NedoTetMesh::get_last_error);
  ClassDB::bind_method(D_METHOD("read_file", "path"), &NedoTetMesh::read_file);
  ClassDB::bind_static_method("NedoTetMesh", D_METHOD("create_box", "size", "resolution"), &NedoTetMesh::create_box);
  ClassDB::bind_static_method("NedoTetMesh", D_METHOD("create_ball", "radius", "resolution"),
                              &NedoTetMesh::create_ball);
  ClassDB::bind_static_method("NedoTetMesh", D_METHOD("load_file", "path"), &NedoTetMesh::load_file);
  ClassDB::bind_static_method("NedoTetMesh", D_METHOD("create_from_mesh", "mesh", "resolution", "fit"),
                              &NedoTetMesh::create_from_mesh, DEFVAL(true));

  // The source file is loaded when set (editor) and is not saved: the data is, so loading a scene
  // never re-reads the file and the file is not needed at runtime.
  ADD_PROPERTY(PropertyInfo(Variant::PACKED_VECTOR3_ARRAY, "vertices"), "set_vertices", "get_vertices");
  ADD_PROPERTY(PropertyInfo(Variant::PACKED_INT32_ARRAY, "tets"), "set_tets", "get_tets");
  ADD_PROPERTY(PropertyInfo(Variant::PACKED_FLOAT32_ARRAY, "tet_density"), "set_tet_density", "get_tet_density");
  ADD_PROPERTY(PropertyInfo(Variant::PACKED_FLOAT32_ARRAY, "tet_stiffness_scale"), "set_tet_stiffness_scale",
               "get_tet_stiffness_scale");
  ADD_PROPERTY(PropertyInfo(Variant::PACKED_COLOR_ARRAY, "vertex_colors"), "set_vertex_colors", "get_vertex_colors");
  ADD_PROPERTY(PropertyInfo(Variant::STRING, "source_file", PROPERTY_HINT_FILE, "*.msh,*.node,*.ele,*.json",
                            PROPERTY_USAGE_EDITOR),
               "set_source_file", "get_source_file");
}

} // namespace godot
