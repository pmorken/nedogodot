// NedoCloth3D: cloth simulated by the NeDO learned optimizer (see NedoDeformable3D for the
// backends, pins and colliders shared with NedoSoftBody3D).
//
// The node simulates `cloth_mesh` in world space and renders the result through its own
// MeshInstance3D mesh. Vertices sharing a position are welded into one simulated vertex.
// `pinned_vertices` index the cloth mesh's vertices; `pin_from_vertex_color` also pins those
// whose colour has red > 0.5.
#pragma once

#include <godot_cpp/classes/mesh.hpp>

#include "nedo_deformable_3d.h"

namespace godot {

class NedoCloth3D : public NedoDeformable3D {
  GDCLASS(NedoCloth3D, NedoDeformable3D)

public:
  NedoCloth3D();
  ~NedoCloth3D() override;

  void set_cloth_mesh(const Ref<Mesh> &mesh);
  [[nodiscard]] Ref<Mesh> get_cloth_mesh() const { return cloth_mesh_; }
  void set_pin_from_vertex_color(bool enabled);
  [[nodiscard]] bool get_pin_from_vertex_color() const { return pin_from_vertex_color_; }

  void set_density(float v);
  [[nodiscard]] float get_density() const { return material_.density; }
  void set_stretch_stiffness(float v);
  [[nodiscard]] float get_stretch_stiffness() const { return material_.tri_ke; }
  void set_area_stiffness(float v);
  [[nodiscard]] float get_area_stiffness() const { return material_.tri_ka; }
  void set_bending_stiffness(float v);
  [[nodiscard]] float get_bending_stiffness() const { return material_.edge_ke; }
  void set_friction(float v);
  [[nodiscard]] float get_friction() const { return material_.friction; }
  void set_self_friction(float v);
  [[nodiscard]] float get_self_friction() const { return material_.cloth_friction; }

protected:
  static void _bind_methods();

  bool build_model() override;
  void apply_material_to_model() override;
  [[nodiscard]] String source_error() const override;
  [[nodiscard]] Ref<Material> source_material() const override;
  [[nodiscard]] PackedVector3Array source_vertices() const override;
  void update_editor_preview() override;

private:
  Ref<Mesh> cloth_mesh_;
  bool pin_from_vertex_color_ = false;
  nedo::ClothMaterial material_;
};

} // namespace godot
