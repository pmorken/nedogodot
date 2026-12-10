// NedoDeformable3D: the base of the bodies simulated by the NeDO learned optimizer (NedoCloth3D,
// NedoSoftBody3D). Not instantiable.
//
// It simulates in world space and renders the result through its own MeshInstance3D mesh: each
// render vertex follows one simulated vertex (render_to_sim_), or, for an embedded mesh, the tet it
// lies in (render_embedding_). Subclasses build the model, the rest pose and the render arrays
// (build_model) and own their material.
//
// Backends: GPU (default) runs the whole step in compute shaders on the main RenderingDevice and
// draws from textures in a vertex shader, with no readback; CPU runs src/core with
// WorkerThreadPool and rebuilds the mesh each tick. GPU falls back to the CPU (with a warning) when
// the renderer has no RenderingDevice (Compatibility, --headless) or the subclass has no GPU path.
// Switching backend or weights at runtime carries the simulation state over.
// The solver lives in a BodyGroup (body_group.h): the body's own, or one shared with other bodies
// (cloth or soft) of the same settings (share_solver).
// Pinned vertices follow the node's transform. Colliders are the CollisionShape3D children of
// CollisionObject3D nodes whose collision layer intersects `collision_mask` (sphere, capsule,
// box and world-boundary shapes).
#pragma once

#include <memory>
#include <vector>

#include <godot_cpp/classes/array_mesh.hpp>
#include <godot_cpp/classes/material.hpp>
#include <godot_cpp/classes/mesh_instance3d.hpp>
#include <godot_cpp/variant/dictionary.hpp>
#include <godot_cpp/variant/packed_int32_array.hpp>
#include <godot_cpp/variant/packed_vector3_array.hpp>

#include "cloth_solver.h"
#include "tet_embedding.h"

namespace godot {

class BodyGroup;
class GpuBodyRender;

class NedoDeformable3D : public MeshInstance3D {
  GDCLASS(NedoDeformable3D, MeshInstance3D)
  friend class BodyGroup;

public:
  enum Backend {
    BACKEND_CPU = 0,
    BACKEND_GPU = 1,
  };

  NedoDeformable3D();
  ~NedoDeformable3D() override;

  void _ready() override;
  void _physics_process(double delta) override;
  PackedStringArray _get_configuration_warnings() const override;

  // --- properties ---
  void set_weights_path(const String &path);
  [[nodiscard]] String get_weights_path() const { return weights_path_; }
  void set_simulating(bool enabled);
  [[nodiscard]] bool is_simulating() const { return simulating_; }
  void set_backend(Backend backend);
  [[nodiscard]] Backend get_backend() const { return backend_; }
  // The backend actually running (GPU may fall back to CPU); CPU before the first step.
  [[nodiscard]] Backend get_active_backend() const;
  // Indices into the source vertices (the cloth mesh's vertices, the tet mesh's vertices).
  void set_pinned_vertices(const PackedInt32Array &indices);
  [[nodiscard]] PackedInt32Array get_pinned_vertices() const { return pinned_vertices_; }

  void set_iterations(int v);
  [[nodiscard]] int get_iterations() const { return config_.iterations; }
  // Solver time step in seconds; with substeps = 0 each physics tick runs tick / time_step steps.
  void set_time_step(float v);
  [[nodiscard]] float get_time_step() const { return physics_.dt; }
  void set_substeps(int v);
  [[nodiscard]] int get_substeps() const { return substeps_; }
  void set_self_collision(bool v);
  [[nodiscard]] bool get_self_collision() const { return config_.self_collision; }
  void set_contact_radius(float v);
  [[nodiscard]] float get_contact_radius() const { return physics_.cloth_contact_radius; }
  void set_collider_radius(float v);
  [[nodiscard]] float get_collider_radius() const { return physics_.body_contact_radius; }
  // Penalty stiffness of collider contact (per vertex; heavy bodies press further in) and of
  // self-contact. Upstream's default is 1000 for both.
  void set_collider_stiffness(float v);
  [[nodiscard]] float get_collider_stiffness() const { return physics_.body_contact_stiffness; }
  void set_contact_stiffness(float v);
  [[nodiscard]] float get_contact_stiffness() const { return physics_.cloth_contact_stiffness; }
  void set_query_radius(float v);
  [[nodiscard]] float get_query_radius() const { return config_.dat.query_radius; }
  void set_self_contact_filter_rings(int v);
  [[nodiscard]] int get_self_contact_filter_rings() const { return config_.filter_rings; }
  void set_damping(float v);
  [[nodiscard]] float get_damping() const { return config_.damping_rate; }
  void set_gravity_scale(float v);
  [[nodiscard]] float get_gravity_scale() const { return gravity_scale_; }
  void set_external_acceleration(const Vector3 &v);
  [[nodiscard]] Vector3 get_external_acceleration() const { return external_acceleration_; }
  void set_collision_mask(uint32_t mask);
  // Share one solver with the other bodies (cloth or soft) of the same settings: on the GPU the
  // group costs about as much as one body, and its bodies collide with each other. Off: this body
  // is simulated on its own and passes through other bodies.
  void set_share_solver(bool enabled);
  [[nodiscard]] bool get_share_solver() const { return share_solver_; }
  [[nodiscard]] uint32_t get_collision_mask() const { return collision_mask_; }

  // --- methods ---
  // Copies every solver setting that bodies must share to share a solver (and so to collide):
  // backend, weights, iterations, time step, substeps, damping, self-collision, query radius,
  // filter rings, contact and collider radius and stiffness, rest exclusion, gravity scale,
  // external acceleration and collision mask. Materials stay as they are.
  void copy_solver_settings(NedoDeformable3D *from);
  void reset_simulation();
  // Runs `count` solver substeps immediately (ignores `simulating`); returns false if not ready.
  bool simulate_steps(int count);
  // Pins the source vertices inside `local_box` (node-local space); returns how many.
  int pin_vertices_in_box(const AABB &local_box);
  [[nodiscard]] int get_simulated_vertex_count() const;
  [[nodiscard]] int get_simulated_face_count() const;
  [[nodiscard]] PackedVector3Array get_simulated_positions() const; // world space (GPU: reads back, stalls)
  // Moves the simulated vertices to `positions` (world space, one per simulated vertex) at zero
  // velocity; the optimizer history and contact snapshot start over. Pinned vertices return to
  // their pins on the next step. False if the body is not ready or the count differs.
  bool set_simulated_positions(const PackedVector3Array &positions);
  [[nodiscard]] Dictionary get_last_step_stats() const;
  [[nodiscard]] int count_self_intersections() const;
  // What is drawn after the last tick, in world space, one entry per render vertex (every surface
  // in order): positions and unit normals. On the GPU backend these are read back from the render
  // textures (stalls); for tests and debugging.
  [[nodiscard]] PackedVector3Array get_rendered_positions() const;
  [[nodiscard]] PackedVector3Array get_rendered_normals() const;
  [[nodiscard]] String get_last_error() const { return last_error_; }

protected:
  static void _bind_methods();
  void _notification(int what);
  void _validate_property(PropertyInfo &property) const;

  // --- subclass hooks ---
  // Fills model_ (rest in world space), rest_local_ (node-local rest of each simulated vertex),
  // render_arrays_ (surface arrays with ARRAY_INDEX) and render_to_sim_, honouring
  // pinned_vertices_. Sets last_error_ and returns false on failure.
  virtual bool build_model();
  // Material properties changed while running: update the model, keeping the state if possible.
  virtual void apply_material_to_model() {}
  // Why the body cannot be built (e.g. no source mesh), or empty.
  [[nodiscard]] virtual String source_error() const { return {}; }
  // Material of the rendered surface (when material_override is not set).
  [[nodiscard]] virtual Ref<Material> source_material() const { return {}; }
  // Node-local positions of the vertices pinned_vertices indexes.
  [[nodiscard]] virtual PackedVector3Array source_vertices() const { return {}; }
  [[nodiscard]] virtual bool supports_gpu() const { return true; }
  // Whether this body may share a solver with other bodies of the same settings (see BodyGroup).
  [[nodiscard]] bool can_share_solver() const { return share_solver_; }
  // Editor: show the rest shape.
  virtual void update_editor_preview() {}

  [[nodiscard]] static bool is_editor();
  void mark_dirty() { dirty_ = true; }
  // Before a rebuild that keeps the topology (backend, weights, material): carry the running
  // simulation over to the rebuilt solver.
  void keep_state_for_rebuild();
  [[nodiscard]] bool is_running() const;
  // Applies a rebuilt model with the same topology to the running solver (state kept).
  void replace_running_model(const nedo::ClothModel &model);
  // A solver setting changed: applied to the running solver, or the body moves to another group,
  // at the next use.
  void settings_changed();
  // Builds a node-local world transform for build_model (rest shape in world scale).
  [[nodiscard]] Transform3D build_transform();

  // Settings shared by every body.
  String weights_path_ = "res://addons/nedogodot/weights/nedo_2026-12-05.nedow";
  PackedInt32Array pinned_vertices_;
  nedo::PhysicsParams physics_;
  nedo::SolverConfig config_;

  // Built by the subclass in build_model.
  nedo::ClothModel model_;
  std::vector<nedo::Vec3> rest_local_; // simulated vertices in node-local space
  std::vector<int32_t> render_to_sim_; // render vertex -> simulated vertex
  Array render_arrays_;                // source surface arrays (UVs, colours, indices)
  // Winding of model_.faces: Godot's clockwise front faces (cloth meshes) or counter-clockwise
  // seen from outside (tet boundaries). Decides the sign of the rendered normals.
  bool faces_clockwise_ = true;
  // Embedded rendering, used instead of render_arrays_ when embedded_surfaces_ is not empty: the
  // surfaces of a source mesh (node-local rest arrays, a material each; null: source_material())
  // whose vertices, all surfaces in order, are skinned to the tets by render_embedding_. Rest
  // normals and tangents are in the world rest frame of model_ (empty: not deformed).
  std::vector<Array> embedded_surfaces_;
  std::vector<Ref<Material>> embedded_materials_;
  nedo::TetEmbedding render_embedding_;
  std::vector<nedo::Vec3> render_rest_normals_;
  std::vector<nedo::Vec3> render_rest_tangents_;

  String last_error_;

private:
  struct ColliderSource {
    uint64_t shape_id = 0;
    Transform3D previous;
    bool has_previous = false;
  };

  bool ensure_ready();
  void join_group();
  void leave_group(bool keep_state);
  // World bounds of the simulated vertices now (late on the GPU), or of the start state.
  bool current_world_bounds(AABB &out) const;
  void update_render_mesh();
  void update_embedded_render();
  void update_gpu_render();
  void release_gpu();
  [[nodiscard]] std::vector<nedo::Vec3> simulated_positions() const;

  bool simulating_ = true;
  Backend backend_ = BACKEND_GPU;
  int substeps_ = 0; // 0: auto (physics tick / solver dt)
  float gravity_scale_ = 1.0F;
  Vector3 external_acceleration_;
  uint32_t collision_mask_ = 1;
  bool share_solver_ = true;

  // Runtime.
  bool dirty_ = true;
  bool regroup_ = false;    // settings or tree changed: find the group again
  bool keep_state_ = false; // the next rebuild or regroup carries the simulation over
  std::shared_ptr<const nedo::NetworkWeights> weights_;
  std::shared_ptr<BodyGroup> group_;
  std::unique_ptr<GpuBodyRender> gpu_render_;   // GPU groups: draws this body
  std::unique_ptr<nedo::SolverState> handover_; // state carried into the next group
  std::vector<int32_t> pin_indices_;            // set by the group
  Ref<Material> user_material_override_;        // replaced at runtime by its GPU version
  bool override_hidden_ = false;                // embedded GPU mesh: the override is applied per surface
  bool gpu_render_mesh_ = false;                // render_mesh_ holds the static GPU-drawn surface
  Ref<ArrayMesh> render_mesh_;
  Transform3D node_previous_;
  Transform3D node_current_;
  Dictionary last_stats_;
};

} // namespace godot

VARIANT_ENUM_CAST(NedoDeformable3D::Backend);
