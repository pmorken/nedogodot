// NedoTetMesh: a tetrahedral mesh resource for NedoSoftBody3D.
//
// Holds the vertices and tets (4 indices each, positive volume), and optionally a density and an
// elastic stiffness scale per tet and a colour per vertex (drawn by a vertex-colour material).
// Fill it from a file (`source_file`: TetGen .node / .ele, Gmsh .msh in ASCII format 2 or 4, or
// JSON {"vertices": [[x, y, z], ...], "tets": [[a, b, c, d], ...], "density": [...],
// "stiffness_scale": [...]}), from the generators, or from script. Setting `source_file` in the
// inspector loads the file into the resource, so the saved resource no longer needs it.
#pragma once

#include <godot_cpp/classes/mesh.hpp>
#include <godot_cpp/classes/resource.hpp>
#include <godot_cpp/variant/packed_color_array.hpp>
#include <godot_cpp/variant/packed_float32_array.hpp>
#include <godot_cpp/variant/packed_int32_array.hpp>
#include <godot_cpp/variant/packed_vector3_array.hpp>

#include "status.h"
#include "tet_meshes.h"

namespace godot {

class NedoTetMesh : public Resource {
  GDCLASS(NedoTetMesh, Resource)

public:
  void set_vertices(const PackedVector3Array &vertices);
  [[nodiscard]] PackedVector3Array get_vertices() const { return vertices_; }
  void set_tets(const PackedInt32Array &tets);
  [[nodiscard]] PackedInt32Array get_tets() const { return tets_; }
  void set_tet_density(const PackedFloat32Array &density);
  [[nodiscard]] PackedFloat32Array get_tet_density() const { return tet_density_; }
  void set_tet_stiffness_scale(const PackedFloat32Array &scale);
  [[nodiscard]] PackedFloat32Array get_tet_stiffness_scale() const { return tet_stiffness_scale_; }
  void set_vertex_colors(const PackedColorArray &colors);
  [[nodiscard]] PackedColorArray get_vertex_colors() const { return vertex_colors_; }
  void set_source_file(const String &path);
  [[nodiscard]] String get_source_file() const { return source_file_; }

  [[nodiscard]] int get_vertex_count() const { return static_cast<int>(vertices_.size()); }
  [[nodiscard]] int get_tet_count() const { return static_cast<int>(tets_.size() / 4); }
  // Boundary triangles (3 indices each, counter-clockwise seen from outside).
  [[nodiscard]] PackedInt32Array get_surface_faces() const;
  // Why the mesh cannot be simulated (bad indices, flat tets, vertices in no tet...), or "".
  [[nodiscard]] String validate() const;
  // The last error of set_source_file / load_file, or "".
  [[nodiscard]] String get_last_error() const { return last_error_; }

  // A box of `size` centred at the origin, `resolution` cells along its longest side.
  static Ref<NedoTetMesh> create_box(const Vector3 &size, int resolution);
  // A ball of `radius` centred at the origin, `resolution` cells across (rounded up to even).
  static Ref<NedoTetMesh> create_ball(float radius, int resolution);
  // Loads a .node / .ele, .msh or .json file; null (with an error printed) on failure.
  static Ref<NedoTetMesh> load_file(const String &path);
  // Voxels enclosing a closed triangle mesh (all its surfaces), `resolution` cells along its
  // longest side: the tet mesh NedoSoftBody3D's Mesh shape embeds the mesh in. With `fit`, the
  // boundary vertices are pulled onto the surface (as far as the tets stay well shaped).
  static Ref<NedoTetMesh> create_from_mesh(const Ref<Mesh> &mesh, int resolution, bool fit = true);

  // The triangles of every surface of `mesh`, the surfaces' vertices concatenated in order;
  // false (with `error`) when the mesh is empty or has a non-triangle surface.
  static bool mesh_triangles(const Ref<Mesh> &mesh, std::vector<nedo::Vec3> &positions,
                             std::vector<std::array<int32_t, 3>> &triangles, String &error);

  // For C++ callers.
  [[nodiscard]] nedo::TetMesh to_core() const;
  void from_core(const nedo::TetMesh &mesh);
  // Reads `path` into this resource; false (see get_last_error) on failure.
  bool read_file(const String &path);

protected:
  static void _bind_methods();

private:
  PackedVector3Array vertices_;
  PackedInt32Array tets_;
  PackedFloat32Array tet_density_;
  PackedFloat32Array tet_stiffness_scale_;
  PackedColorArray vertex_colors_;
  String source_file_;
  String last_error_;
};

} // namespace godot
