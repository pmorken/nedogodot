// NedoCloth3D: cloth simulated by the NeDO learned optimizer (see NedoDeformable3D for the
// backends, pins and colliders shared with NedoSoftBody3D).
//
// The node simulates `cloth_mesh` in world space and renders the result through its own
// MeshInstance3D mesh. Vertices sharing a position are welded into one simulated vertex.
// `pinned_vertices` index the cloth mesh's vertices; `pin_from_vertex_color` also pins those
// whose colour has red > 0.5.
//
// Garments: with `rest_from_uv` each triangle's rest shape is its UV triangle times `uv_scale`
// (the sewing pattern, in metres) instead of its shape in the mesh, so a garment modelled in 3D
// keeps its pattern's proportions (vertices split only by UV seams are welded, as above).
// `stitches` holds pairs of points in the mesh's space: the first of each pair is taken to the
// nearest simulated vertex and the second to the nearest point of an edge not touching it, and a
// stitch of `stitch_stiffness` N/m (upstream StitchEnergy) pulls the vertex onto that point, so
// panels that start apart are sewn together by the simulation; stitched vertices are not
// contacts.
#pragma once

#include <array>
#include <vector>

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

  void set_rest_from_uv(bool enabled);
  [[nodiscard]] bool get_rest_from_uv() const { return rest_from_uv_; }
  void set_uv_scale(float metres);
  [[nodiscard]] float get_uv_scale() const { return uv_scale_; }
  void set_stitches(const PackedVector3Array &pairs);
  [[nodiscard]] PackedVector3Array get_stitches() const { return stitch_points_; }
  void set_stitch_stiffness(float v);
  [[nodiscard]] float get_stitch_stiffness() const { return stitch_stiffness_; }
  // The stitches of the built model (pairs whose points could be placed).
  [[nodiscard]] int get_stitch_count() const { return static_cast<int>(model_.stitches.size()); }
  // The largest distance between a stitched vertex and its point, in metres (GPU: reads back).
  [[nodiscard]] float get_max_stitch_gap() const;

protected:
  static void _bind_methods();

  bool build_model() override;
  void apply_material_to_model() override;
  [[nodiscard]] String source_error() const override;
  [[nodiscard]] Ref<Material> source_material() const override;
  [[nodiscard]] PackedVector3Array source_vertices() const override;
  void update_editor_preview() override;

private:
  // Builds `out` from the welded mesh with the material and the pattern (rest_from_uv).
  bool assemble_model(const std::vector<nedo::Vec3> &rest_world, const std::vector<std::array<int32_t, 3>> &faces,
                      const std::vector<uint8_t> &pinned, nedo::ClothModel &out);
  // Places the stitch points on `model` (its rest_local_ vertices and edges) into stitch rows.
  void place_stitches(const nedo::ClothModel &model);

  Ref<Mesh> cloth_mesh_;
  bool reading_mesh_ = false; // build_model reads cloth_mesh_ (its changes then are not edits)
  void cloth_mesh_changed();
  bool pin_from_vertex_color_ = false;
  nedo::ClothMaterial material_;
  bool rest_from_uv_ = false;
  float uv_scale_ = 1.0F;
  PackedVector3Array stitch_points_;
  float stitch_stiffness_ = 100.0F;
  std::vector<nedo::PatternTriangle> pattern_;      // per face (rest_from_uv), else empty
  std::vector<std::array<int32_t, 3>> stitch_rows_; // placed stitches
  std::vector<float> stitch_ratios_;
};

} // namespace godot
