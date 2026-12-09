// NedoCloth3D: cloth simulated by the NeDO learned optimizer.
//
// The node simulates `cloth_mesh` in world space and renders the result through its own
// MeshInstance3D mesh. Vertices sharing a position are welded into one simulated vertex.
//
// Backends: GPU (default) runs the whole step in compute shaders on the main RenderingDevice and
// draws the cloth from textures in a vertex shader, with no readback; CPU runs src/core with
// WorkerThreadPool and rebuilds the mesh each tick. The GPU backend falls back to the CPU (with a
// warning) when the renderer has no RenderingDevice (Compatibility, --headless). Switching backend
// at runtime carries the simulation state over.
// Pinned vertices follow the node's transform. Colliders are the CollisionShape3D children of
// CollisionObject3D nodes whose collision layer intersects `collision_mask` (sphere, capsule,
// box and world-boundary shapes).
#pragma once

#include <memory>
#include <unordered_map>
#include <vector>

#include <godot_cpp/classes/array_mesh.hpp>
#include <godot_cpp/classes/mesh.hpp>
#include <godot_cpp/classes/mesh_instance3d.hpp>
#include <godot_cpp/variant/dictionary.hpp>
#include <godot_cpp/variant/packed_int32_array.hpp>
#include <godot_cpp/variant/packed_vector3_array.hpp>

#include "cloth_solver.h"

namespace godot {

class GpuClothBackend;

class NedoCloth3D : public MeshInstance3D {
  GDCLASS(NedoCloth3D, MeshInstance3D)

public:
  enum Backend {
    BACKEND_CPU = 0,
    BACKEND_GPU = 1,
  };

  NedoCloth3D();
  ~NedoCloth3D() override;

  void _ready() override;
  void _physics_process(double delta) override;
  PackedStringArray _get_configuration_warnings() const override;

  // --- properties ---
  void set_cloth_mesh(const Ref<Mesh> &mesh);
  [[nodiscard]] Ref<Mesh> get_cloth_mesh() const { return cloth_mesh_; }
  void set_weights_path(const String &path);
  [[nodiscard]] String get_weights_path() const { return weights_path_; }
  void set_simulating(bool enabled) { simulating_ = enabled; }
  [[nodiscard]] bool is_simulating() const { return simulating_; }
  void set_backend(Backend backend);
  [[nodiscard]] Backend get_backend() const { return backend_; }
  // The backend actually running (GPU may fall back to CPU); CPU before the first step.
  [[nodiscard]] Backend get_active_backend() const;

  void set_pinned_vertices(const PackedInt32Array &indices);
  [[nodiscard]] PackedInt32Array get_pinned_vertices() const { return pinned_vertices_; }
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

  void set_iterations(int v);
  [[nodiscard]] int get_iterations() const { return config_.iterations; }
  void set_substeps(int v) { substeps_ = v < 0 ? 0 : v; }
  [[nodiscard]] int get_substeps() const { return substeps_; }
  void set_self_collision(bool v);
  [[nodiscard]] bool get_self_collision() const { return config_.self_collision; }
  void set_contact_radius(float v);
  [[nodiscard]] float get_contact_radius() const { return physics_.cloth_contact_radius; }
  void set_collider_radius(float v);
  [[nodiscard]] float get_collider_radius() const { return physics_.body_contact_radius; }
  void set_query_radius(float v);
  [[nodiscard]] float get_query_radius() const { return config_.dat.query_radius; }
  void set_self_contact_filter_rings(int v);
  [[nodiscard]] int get_self_contact_filter_rings() const { return config_.filter_rings; }
  void set_damping(float v);
  [[nodiscard]] float get_damping() const { return config_.damping_rate; }
  void set_gravity_scale(float v) { gravity_scale_ = v; }
  [[nodiscard]] float get_gravity_scale() const { return gravity_scale_; }
  void set_external_acceleration(const Vector3 &v) { external_acceleration_ = v; }
  [[nodiscard]] Vector3 get_external_acceleration() const { return external_acceleration_; }
  void set_collision_mask(uint32_t mask) { collision_mask_ = mask; }
  [[nodiscard]] uint32_t get_collision_mask() const { return collision_mask_; }

  // --- methods ---
  void reset_simulation();
  // Runs `count` solver substeps immediately (ignores `simulating`); returns false if not ready.
  bool simulate_steps(int count);
  int pin_vertices_in_box(const AABB &local_box);
  [[nodiscard]] int get_simulated_vertex_count() const;
  [[nodiscard]] int get_simulated_face_count() const;
  [[nodiscard]] PackedVector3Array get_simulated_positions() const; // world space (GPU: reads back, stalls)
  [[nodiscard]] Dictionary get_last_step_stats() const;
  [[nodiscard]] int count_self_intersections() const;
  [[nodiscard]] String get_last_error() const { return last_error_; }

protected:
  static void _bind_methods();
  void _notification(int what);
  void _validate_property(PropertyInfo &property) const;

private:
  struct ColliderSource {
    uint64_t shape_id = 0;
    Transform3D previous;
    bool has_previous = false;
  };

  bool ensure_ready();
  bool build_model();
  void rebuild_solver();
  void apply_material_to_model();
  void gather_colliders(double tick_fraction_start, double tick_fraction_end);
  void update_pin_targets(double fraction);
  void step_once();
  void finish_tick(double ms, int substeps);
  void update_render_mesh();
  void update_gpu_render();
  void release_gpu();
  // Before a rebuild that keeps the mesh (backend or weights change): carry the running
  // simulation over to the rebuilt solver.
  void keep_state_for_rebuild();
  [[nodiscard]] std::vector<nedo::Vec3> simulated_positions() const;
  nedo::SolverConfig *live_config();
  nedo::PhysicsParams *live_physics();
  void mark_dirty() { dirty_ = true; }

  // Settings.
  Ref<Mesh> cloth_mesh_;
  String weights_path_ = "res://addons/nedogodot/weights/nedo_2026-12-05.nedow";
  bool simulating_ = true;
  Backend backend_ = BACKEND_GPU;
  PackedInt32Array pinned_vertices_;
  bool pin_from_vertex_color_ = false;
  nedo::ClothMaterial material_;
  nedo::PhysicsParams physics_;
  nedo::SolverConfig config_;
  int substeps_ = 0; // 0: auto (physics tick / solver dt)
  float gravity_scale_ = 1.0F;
  Vector3 external_acceleration_;
  uint32_t collision_mask_ = 1;

  // Runtime.
  bool dirty_ = true;
  String last_error_;
  std::shared_ptr<const nedo::NetworkWeights> weights_;
  std::unique_ptr<nedo::ClothSolver> solver_;
  std::unique_ptr<GpuClothBackend> gpu_;
  std::unique_ptr<nedo::SolverState> handover_; // state carried over when the backend or weights change
  std::vector<int32_t> pin_indices_;
  Ref<Material> user_material_override_; // replaced at runtime by its GPU version
  bool gpu_render_mesh_ = false;         // render_mesh_ holds the static GPU-drawn surface
  nedo::ClothModel model_;
  std::vector<int32_t> render_to_sim_; // render vertex -> simulated vertex
  std::vector<nedo::Vec3> rest_local_; // simulated vertices in node-local space
  Array render_arrays_;                // source surface arrays (UVs, colours, indices)
  Ref<ArrayMesh> render_mesh_;
  std::vector<nedo::Vec3> pin_targets_;
  std::vector<nedo::Collider> colliders_;
  std::unordered_map<uint64_t, Transform3D> collider_previous_;
  std::unordered_map<uint64_t, Transform3D> collider_current_;
  Transform3D node_previous_;
  Transform3D node_current_;
  Dictionary last_stats_;
};

} // namespace godot

VARIANT_ENUM_CAST(NedoCloth3D::Backend);
