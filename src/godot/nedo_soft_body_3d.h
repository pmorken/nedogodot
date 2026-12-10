// NedoSoftBody3D: a volumetric soft body (tetrahedra, Stable Neo-Hookean elasticity) simulated by
// the NeDO learned optimizer. Backends (GPU by default), pins and colliders work as for
// NedoCloth3D (NedoDeformable3D).
//
// The body is a generated box or ball, any NedoTetMesh (imported from TetGen, Gmsh or JSON), or
// a closed Mesh: voxelised into tets (`resolution` cells along its longest side) that the mesh is
// embedded in and drawn with (each vertex follows its tet). Box, ball and tet mesh render their
// boundary surface with `surface_material`; a Mesh keeps its own surface materials unless
// `surface_material` is set, and `show_tets` draws its tets instead. `pinned_vertices` index the
// tet mesh's vertices. Material presets set Young's modulus, Poisson's ratio and density; editing one
// of them switches the preset to Custom.
//
// With `share_solver` (default), bodies of the same settings share one solver (BodyGroup): on the
// GPU the group costs about as much as one body, and its bodies collide with each other.
#pragma once

#include <godot_cpp/classes/material.hpp>
#include <godot_cpp/classes/mesh.hpp>

#include "nedo_deformable_3d.h"
#include "nedo_tet_mesh.h"
#include "tet_model.h"

namespace godot {

class NedoSoftBody3D : public NedoDeformable3D {
  GDCLASS(NedoSoftBody3D, NedoDeformable3D)

public:
  enum Shape {
    SHAPE_BOX = 0,
    SHAPE_BALL = 1,
    SHAPE_TET_MESH = 2,
    SHAPE_MESH = 3,
  };
  enum MaterialPreset {
    PRESET_CUSTOM = 0,
    PRESET_GEL = 1,         // 15 kPa, Poisson 0.45, 1000 kg/m^3: wobbly, sags under its own weight
    PRESET_SOFT_RUBBER = 2, // 100 kPa, 0.4, 1000: upstream's squishy ball
    PRESET_RUBBER = 3,      // 1 MPa, 0.45, 1100
    PRESET_FOAM = 4,        // 50 kPa, 0.2, 100: light and compressible
  };

  NedoSoftBody3D();
  ~NedoSoftBody3D() override;

  void set_shape(Shape shape);
  [[nodiscard]] Shape get_shape() const { return shape_; }
  void set_size(const Vector3 &size);
  [[nodiscard]] Vector3 get_size() const { return size_; }
  void set_radius(float radius);
  [[nodiscard]] float get_radius() const { return radius_; }
  void set_resolution(int resolution);
  [[nodiscard]] int get_resolution() const { return resolution_; }
  void set_tet_mesh(const Ref<NedoTetMesh> &mesh);
  [[nodiscard]] Ref<NedoTetMesh> get_tet_mesh() const { return tet_mesh_; }
  void set_source_mesh(const Ref<Mesh> &mesh);
  [[nodiscard]] Ref<Mesh> get_source_mesh() const { return source_mesh_; }
  void set_fit_surface(bool enabled);
  [[nodiscard]] bool get_fit_surface() const { return fit_surface_; }
  void set_show_tets(bool enabled);
  [[nodiscard]] bool get_show_tets() const { return show_tets_; }
  void set_surface_material(const Ref<Material> &material);
  [[nodiscard]] Ref<Material> get_surface_material() const { return surface_material_; }

  void set_material_preset(MaterialPreset preset);
  [[nodiscard]] MaterialPreset get_material_preset() const { return preset_; }
  void set_young_modulus(float v);
  [[nodiscard]] float get_young_modulus() const { return material_.young_modulus; }
  void set_poisson_ratio(float v);
  [[nodiscard]] float get_poisson_ratio() const { return material_.poisson_ratio; }
  void set_density(float v);
  [[nodiscard]] float get_density() const { return material_.density; }
  void set_lame_shift(bool enabled);
  [[nodiscard]] bool get_lame_shift() const { return material_.lame_shift; }
  void set_friction(float v);
  [[nodiscard]] float get_friction() const { return material_.friction; }
  void set_self_friction(float v);
  [[nodiscard]] float get_self_friction() const { return material_.cloth_friction; }
  void set_rest_exclusion_radius(float v);
  [[nodiscard]] float get_rest_exclusion_radius() const { return config_.rest_exclusion_radius; }
  // Share one solver with the other soft bodies of the same settings (faster on the GPU; they
  // collide with each other). Off: this body is simulated on its own and passes through others.
  void set_share_solver(bool enabled);
  [[nodiscard]] bool get_share_solver() const { return share_solver_; }

  // The tet mesh the body simulates, in node-local space (generated, or a copy of tet_mesh).
  [[nodiscard]] Ref<NedoTetMesh> get_generated_tet_mesh() const;
  [[nodiscard]] int get_tet_count() const { return static_cast<int>(model_.tets.size()); }
  // Tets with negative volume right now.
  [[nodiscard]] int count_inverted_tets() const;
  // Mesh shape: vertices of source_mesh outside every tet (they extrapolate). Without
  // fit_surface 0; with it, those on convex parts just outside the fitted boundary.
  [[nodiscard]] int get_embedding_outside_count() const { return static_cast<int>(render_embedding_.outside); }

protected:
  static void _bind_methods();
  void _validate_property(PropertyInfo &property) const;

  bool build_model() override;
  void apply_material_to_model() override;
  [[nodiscard]] String source_error() const override;
  [[nodiscard]] Ref<Material> source_material() const override;
  [[nodiscard]] PackedVector3Array source_vertices() const override;
  void update_editor_preview() override;
  [[nodiscard]] bool can_share_solver() const override { return share_solver_; }

private:
  // The local tet mesh for the current shape settings (+ per-tet overrides); false if invalid.
  bool local_mesh(nedo::TetMesh &mesh, nedo::TetOverrides &overrides, String &error,
                  PackedColorArray *colors = nullptr) const;
  void material_edited();
  void source_changed();
  // Mesh shape: embeds source_mesh's surfaces in `mesh` (node-local) for rendering.
  bool embed_source_mesh(const nedo::TetMesh &mesh, const Transform3D &xform);
  void clear_embedding();
  [[nodiscard]] Ref<Material> embedded_surface_material(int surface) const;

  Shape shape_ = SHAPE_BALL;
  Vector3 size_{0.3F, 0.3F, 0.3F};
  float radius_ = 0.15F;
  int resolution_ = 6;
  Ref<NedoTetMesh> tet_mesh_;
  Ref<Mesh> source_mesh_;
  bool fit_surface_ = true;
  bool show_tets_ = false;
  mutable Ref<NedoTetMesh> voxel_cache_; // Mesh shape: voxelised source_mesh (cleared on changes)
  Ref<Material> surface_material_;
  mutable Ref<Material> default_material_; // when surface_material is not set
  bool share_solver_ = true;
  MaterialPreset preset_ = PRESET_SOFT_RUBBER;
  nedo::TetMaterial material_;
  nedo::TetOverrides overrides_; // of the built model
};

} // namespace godot

VARIANT_ENUM_CAST(NedoSoftBody3D::Shape);
VARIANT_ENUM_CAST(NedoSoftBody3D::MaterialPreset);
