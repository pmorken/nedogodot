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
// Pinned vertices follow the node's transform: exactly (pin_stiffness 0), or pulled by springs.
// grab() / drag_to() / release() hold the vertices around a ray's hit point with springs (mouse
// grabbing, see NedoGrabber). Colliders are the CollisionShape3D children of
// CollisionObject3D nodes whose collision layer intersects `collision_mask` (sphere, capsule,
// box, world-boundary, concave and convex polygon shapes). With colliders_in_dat, the triangles of
// box and polygon colliders also take part in DAT: no simulated vertex or edge passes through
// them, however thin or fast they are (a collider blocked by pinned or trapped cloth lags behind
// in the simulation until the cloth gives way).
#pragma once

#include <algorithm>
#include <array>
#include <memory>
#include <vector>

#include <godot_cpp/classes/array_mesh.hpp>
#include <godot_cpp/classes/material.hpp>
#include <godot_cpp/classes/mesh_instance3d.hpp>
#include <godot_cpp/classes/visible_on_screen_notifier3d.hpp>
#include <godot_cpp/variant/dictionary.hpp>
#include <godot_cpp/variant/packed_int32_array.hpp>
#include <godot_cpp/variant/packed_vector3_array.hpp>
#include <godot_cpp/variant/typed_array.hpp>

#include "cloth_solver.h"
#include "surface_attachments.h"
#include "tet_embedding.h"

namespace godot {

class BodyGroup;
class GpuBodyRender;
class GpuPick;

class NedoDeformable3D : public MeshInstance3D {
  GDCLASS(NedoDeformable3D, MeshInstance3D)
  friend class BodyGroup;

public:
  enum Backend {
    BACKEND_CPU = 0,
    BACKEND_GPU = 1,
  };
  enum OffScreen {
    OFF_SCREEN_KEEP = 0,
    OFF_SCREEN_REDUCE = 1,
    OFF_SCREEN_FREEZE = 2,
  };

  NedoDeformable3D();
  ~NedoDeformable3D() override;

  void _ready() override;
  void _physics_process(double delta) override;
  PackedStringArray _get_configuration_warnings() const override;

  // --- properties ---
  void set_weights_path(const String &path);
  [[nodiscard]] String get_weights_path() const { return weights_path_; }
  // The starting shape (a drape kept in the editor): node-local positions, one per simulated
  // vertex. Empty (default): the body starts at its rest shape. The rest shape stays the mesh's (or
  // the pattern's) either way. Ignored, with a warning, when the count no longer matches the mesh.
  // Setting it while running starts the body again from it.
  void set_initial_positions(const PackedVector3Array &positions);
  [[nodiscard]] PackedVector3Array get_initial_positions() const { return initial_positions_; }
  void set_simulating(bool enabled);
  [[nodiscard]] bool is_simulating() const { return simulating_; }
  void set_backend(Backend backend);
  [[nodiscard]] Backend get_backend() const { return backend_; }
  // The backend actually running (GPU may fall back to CPU); CPU before the first step.
  [[nodiscard]] Backend get_active_backend() const;
  // Indices into the source vertices (the cloth mesh's vertices, the tet mesh's vertices).
  void set_pinned_vertices(const PackedInt32Array &indices);
  [[nodiscard]] PackedInt32Array get_pinned_vertices() const { return pinned_vertices_; }
  // 0 (default): pinned vertices follow their pins exactly. Above 0: each is pulled towards its
  // pin by a spring of this stiffness (N/m), so pins can give, and the pinned vertices take part
  // in the simulation (switching between 0 and non-zero rebuilds the solver, keeping its state).
  void set_pin_stiffness(float v);
  [[nodiscard]] float get_pin_stiffness() const { return pin_stiffness_; }
  // Grabbing: the springs' total stiffness per kilogram of the body (N/m/kg, so light and heavy
  // bodies follow alike: 400 lets a hanging body sag g / 400, about 2.5 cm), and the radius around
  // the hit point within which vertices are held (besides the hit face's corners).
  // grab_reach: each grab spring's largest stretch (m); beyond it the spring pulls with a constant
  // force (its stiffness * reach), so a drag that leads the body far pulls no harder than
  // grab_stiffness * reach per kilogram of the body (5 cm, the default: 400 * 0.05 = 20 N/kg, 2 g).
  // 0: unlimited, which lets a fast drag race the grabbed vertices ahead of the rest faster than
  // the solver passes the tension on, tearing the grabbed patch out to many times its size (a
  // curtain shaken by the mouse; Phase 7 chunk 3). A free body needs more than its weight (over
  // 2.5 cm) to be lifted. A garment attached to a moving body needs less: a pull of more than about
  // its weight stretches it until the solver gives way (NedoCharacter uses 1 cm).
  void set_grab_stiffness(float v);
  [[nodiscard]] float get_grab_stiffness() const { return grab_stiffness_; }
  void set_grab_radius(float v);
  [[nodiscard]] float get_grab_radius() const { return grab_radius_; }
  void set_grab_reach(float v);
  [[nodiscard]] float get_grab_reach() const { return grab_reach_; }

  void set_iterations(int v);
  [[nodiscard]] int get_iterations() const { return config_.iterations; }
  // Ends a step early once the largest residual (|gradient| * dt^2 / mass) is below this fraction of
  // the gravity step |gravity| * dt^2; 0 runs every iteration. Clamped to [0, 0.5].
  void set_convergence_tolerance(float v);
  // Sleeping (BodyGroup::is_sleeping): a body whose vertices all stay below sleep_speed (m/s) for
  // half a second while nothing near it moves stops simulating until disturbed. Bodies sharing a
  // solver sleep together and need the same settings.
  static constexpr float kDefaultSleepSpeed = 0.02F;
  // The convergence gate's default fraction: half the iterations at rest with no measurable change
  // in behaviour (PLAN, Phase 4 chunk 7). The core's default stays 0 (upstream's fixed count).
  static constexpr float kDefaultConvergenceTolerance = 0.1F;
  void set_can_sleep(bool enabled);
  [[nodiscard]] bool get_can_sleep() const { return can_sleep_; }
  void set_sleep_speed(float v);
  [[nodiscard]] float get_sleep_speed() const { return sleep_speed_; }
  [[nodiscard]] bool is_sleeping() const;
  void wake_up();
  // Off screen (BodyGroup::advance): Keep simulates as usual; Reduce runs off_screen_iterations
  // (at most `iterations`) while no viewport shows the body; Freeze stops it until one does (it
  // keeps its pose relative to its node: a node that moved meanwhile carries it along rigidly). A
  // VisibleOnScreenNotifier3D child (internal) watches the body's bounds, so the view frustum and,
  // where the viewport uses it, occlusion culling count; a shared group is on screen if any member
  // is. Headless (no drawing) every body counts as on screen.
  void set_when_off_screen(OffScreen mode);
  [[nodiscard]] OffScreen get_when_off_screen() const { return when_off_screen_; }
  void set_off_screen_iterations(int v);
  [[nodiscard]] int get_off_screen_iterations() const { return off_screen_iterations_; }
  // Whether a viewport shows the body (true with Keep, which watches nothing, and headless).
  [[nodiscard]] bool is_on_screen() const;
  // With off_screen_shadows (default), the body also counts as on screen while its shadow from a
  // shadow-casting DirectionalLight3D may be: the watched box is stretched along each such light
  // as far as a physics ray from the body meets a collider (else the light's shadow max distance).
  void set_off_screen_shadows(bool enabled);
  [[nodiscard]] bool get_off_screen_shadows() const { return off_screen_shadows_; }
  [[nodiscard]] float get_convergence_tolerance() const { return config_.convergence_tolerance; }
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
  // A damping ratio on collider contacts' motion along the contact normal (0, the default: none).
  // Takes out the bounce off the collider's penalty spring that stiff, heavily damped soft bodies
  // keep (internal_damping takes out the body's own). Per body (ClothModel::contact_damping): bodies
  // with different values share a solver and collide as usual.
  void set_collider_damping(float v);
  [[nodiscard]] float get_collider_damping() const { return collider_damping_; }
  void set_contact_stiffness(float v);
  [[nodiscard]] float get_contact_stiffness() const { return physics_.cloth_contact_stiffness; }
  void set_query_radius(float v);
  [[nodiscard]] float get_query_radius() const { return config_.dat.query_radius; }
  void set_self_contact_filter_rings(int v);
  [[nodiscard]] int get_self_contact_filter_rings() const { return config_.filter_rings; }
  void set_damping(float v);
  [[nodiscard]] float get_damping() const { return damping_; }
  // Damping for a while (per second, as `damping`; the larger of the two applies), not saved: the
  // editor's drape settles bodies with it, since only where they come to rest matters there.
  void set_extra_damping(float v);
  [[nodiscard]] float get_extra_damping() const { return extra_damping_; }
  void set_gravity_scale(float v);
  [[nodiscard]] float get_gravity_scale() const { return gravity_scale_; }
  void set_external_acceleration(const Vector3 &v);
  [[nodiscard]] Vector3 get_external_acceleration() const { return external_acceleration_; }
  // Characters moving through the world: `motion_frame` names the Node3D the body moves with (a
  // character's root), and the solver sees only `inertia_scale` of that node's acceleration (1, the
  // default: all of it, as without a frame; 0: none, the body moves with the frame as if it stood
  // still). With a frame, damping slows the body's velocity relative to the frame rather than to
  // the world, so a frame moving steadily drags nothing. Only the frame's origin counts (its
  // turning does not). The frame's motion is estimated from its origin over the last ticks:
  // reset_motion_frame() after teleporting it, or the jump reads as an acceleration.
  void set_motion_frame(const NodePath &path);
  [[nodiscard]] NodePath get_motion_frame() const { return motion_frame_; }
  void set_inertia_scale(float v);
  [[nodiscard]] float get_inertia_scale() const { return inertia_scale_; }
  void reset_motion_frame();
  // The motion_frame node, or null.
  [[nodiscard]] Node3D *motion_frame_node() const;
  void set_collision_mask(uint32_t mask);
  void set_colliders_in_dat(bool enabled);
  // Contact signals: the collision objects (StaticBody3D, AnimatableBody3D, ...) whose shapes this
  // body touched in the last tick (on the GPU a frame or two late). collider_entered(node) /
  // collider_exited(node) are emitted when that set changes.
  [[nodiscard]] TypedArray<Node3D> get_colliders_in_contact() const;
  void set_contacts(const std::vector<uint64_t> &touching);
  [[nodiscard]] bool get_colliders_in_dat() const { return colliders_in_dat_; }
  // Share one solver with the other bodies (cloth or soft) of the same settings: on the GPU the
  // group costs about as much as one body, and its bodies collide with each other. Off: this body
  // is simulated on its own and passes through other bodies.
  void set_share_solver(bool enabled);
  [[nodiscard]] bool get_share_solver() const { return share_solver_; }
  [[nodiscard]] uint32_t get_collision_mask() const { return collision_mask_; }

  // --- methods ---
  // Copies every solver setting that bodies must share to share a solver (and so to collide):
  // backend, weights, iterations, convergence tolerance, time step, substeps, damping, self-collision, query radius,
  // filter rings, contact and collider radius and stiffness, rest exclusion, gravity scale,
  // external acceleration, collision mask and colliders_in_dat. Materials stay as they are.
  void copy_solver_settings(NedoDeformable3D *from);
  void reset_simulation();
  // Leaves the solver: the body starts again from its initial state when it next steps. In the
  // editor (where bodies step only when asked, see simulate_bodies) it shows its starting shape
  // again.
  void stop_simulation();
  // Runs `count` solver substeps immediately (ignores `simulating`); returns false if not ready.
  // Works in the editor too (a drape), where bodies otherwise do not simulate.
  bool simulate_steps(int count);
  // Runs `count` substeps of every solver the given bodies are in, each once (bodies sharing a
  // solver are stepped together); they all join their solvers before any is built. False if any
  // body is not ready (the others still step).
  static bool simulate_bodies(const Array &bodies, int count);
  // Pins the source vertices inside `local_box` (node-local space); returns how many.
  int pin_vertices_in_box(const AABB &local_box);
  [[nodiscard]] int get_simulated_vertex_count() const;
  [[nodiscard]] int get_simulated_face_count() const;
  // The simulated faces' vertex indices, three per face (into get_simulated_positions).
  [[nodiscard]] PackedInt32Array get_simulated_faces() const;
  [[nodiscard]] PackedVector3Array get_simulated_positions() const; // world space (GPU: reads back, stalls)
  // Moves the simulated vertices to `positions` (world space, one per simulated vertex) at zero
  // velocity; the optimizer history and contact snapshot start over. Pinned vertices return to
  // their pins on the next step. False if the body is not ready or the count differs.
  bool set_simulated_positions(const PackedVector3Array &positions);
  [[nodiscard]] Dictionary get_last_step_stats() const;
  [[nodiscard]] int count_self_intersections() const;
  // Strict crossings between the body's surface and a triangle mesh (world positions, three indices
  // per triangle), such as a NedoSkinnedCollider3D's current one: edges of either through faces of
  // the other.
  [[nodiscard]] int count_collider_crossings(const PackedVector3Array &vertices,
                                             const PackedInt32Array &triangles) const;
  // What is drawn after the last tick, in world space, one entry per render vertex (every surface
  // in order): positions and unit normals. On the GPU backend these are read back from the render
  // textures (stalls); for tests and debugging.
  [[nodiscard]] PackedVector3Array get_rendered_positions() const;
  [[nodiscard]] PackedVector3Array get_rendered_normals() const;
  // The material the user gave render surface `surface` (material_override first, then the
  // surface's own, then the body's), never the copy the GPU backend draws with; for bakers.
  [[nodiscard]] Ref<Material> get_source_material(int surface) const;
  [[nodiscard]] String get_last_error() const { return last_error_; }

  // Grabs the body where the ray (world space) first hits its surface, at the next tick (on the
  // GPU a frame or two later: the hit is read back asynchronously). Then emits `grabbed(point,
  // distance)` and holds the vertices there, or emits `grab_missed()`. A new grab replaces the old.
  void grab(const Vector3 &ray_origin, const Vector3 &ray_direction);
  // Moves the grab's target: the grabbed vertices are pulled to keep their offsets from `point`.
  void drag_to(const Vector3 &point);
  void release();
  [[nodiscard]] bool is_grabbed() const { return grab_.phase == GrabPhase::Active; }
  [[nodiscard]] bool is_grab_pending() const {
    return grab_.phase == GrabPhase::Requested || grab_.phase == GrabPhase::Waiting;
  }
  // Where the ray hit, and the distance along it (in units of the direction's length).
  [[nodiscard]] Vector3 get_grab_point() const;
  [[nodiscard]] float get_grab_distance() const { return grab_.distance; }
  [[nodiscard]] PackedInt32Array get_grabbed_vertices() const;

  // Springs from script: pulls each simulated vertex `vertices[i]` towards `targets[i]` (world
  // space) with `stiffness` (N/m), until replaced or cleared (e.g. holding a shape, then letting go).
  // False if the sizes differ or an index is out of range.
  bool set_attachments(const PackedInt32Array &vertices, const PackedVector3Array &targets, float stiffness);
  void clear_attachments();
  [[nodiscard]] int get_attachment_count() const { return static_cast<int>(script_springs_.size()); }

  // Surface attachments: binds simulated vertices to the nearest point of `collider`'s skinned
  // surface, where they are now, and from then on pulls each towards that point as the collider
  // moves (a spring of `stiffness` N/m per vertex), so a waistband or a collar stays put. A
  // stiffness of 0 attaches them hard, as pins with pin_stiffness 0: the vertices are placed on
  // their points every substep (an object fixed to the body; the body is rebuilt, keeping its
  // state). Empty `vertices`: those whose vertex colour has green above 0.5 (cloth, as pins use
  // red). Adds to earlier attachments; returns how many vertices were bound (0 on failure, with an
  // error).
  // The first attach_to also makes that collider the body's recovery collider (see
  // recover_crossings): attach while the body is in its start state on the collider's rest pose.
  int attach_to(Node *collider, const PackedInt32Array &vertices = PackedInt32Array(), float stiffness = 1000.0F);
  // Recovery: cloth thrown to the wrong side of a body's surface (inside a body part) is pushed
  // further in by contact and never comes back. With recover_crossings (the default), a body whose
  // cloth has crossed its recovery collider's surface at every check (about every 0.25 s) for
  // recover_time seconds is re-placed: every body sharing its solver with that recovery collider
  // goes back to its start state (initial_positions, else its rest shape, in its node's frame) at
  // rest, and the collider's pose blends from the skeleton's rest pose to the live one over
  // recover_blend_time seconds, so DAT pushes the cloth back into place as at the start; a grab is
  // let go, and each body emits recovered(). The garments must start clear of the collider's rest pose (as garments
  // modelled on it do). Checking reads the positions back from the GPU.
  void set_recover_crossings(bool enabled) { recover_crossings_ = enabled; }
  [[nodiscard]] bool get_recover_crossings() const { return recover_crossings_; }
  void set_recover_time(float seconds) { recover_time_ = std::max(seconds, 0.0F); }
  [[nodiscard]] float get_recover_time() const { return recover_time_; }
  void set_recover_blend_time(float seconds) { recover_blend_time_ = std::max(seconds, 0.0F); }
  [[nodiscard]] float get_recover_blend_time() const { return recover_blend_time_; }
  // Re-places now (as a recovery would). False when the body has no recovery collider or is not
  // running.
  bool recover();
  // How many times this body has been re-placed (recover() and automatic recoveries).
  [[nodiscard]] int get_recovery_count() const { return recovery_count_; }
  // The recovery collider (set by the first attach_to), or null.
  [[nodiscard]] Node *get_recovery_collider() const;
  // Drops the attachments to `collider`, or all of them when null.
  void detach_from(Node *collider = nullptr);
  [[nodiscard]] int get_surface_attachment_count() const;
  [[nodiscard]] PackedInt32Array get_surface_attached_vertices() const;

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
  // Editor: update_editor_preview(), then the initial positions over it if there are any.
  void editor_preview();

  [[nodiscard]] static bool is_editor();
  void mark_dirty() { dirty_ = true; }
  // Before a rebuild that keeps the topology (backend, weights, material): carry the running
  // simulation over to the rebuilt solver.
  void keep_state_for_rebuild();
  [[nodiscard]] bool is_running() const;
  // The model is built and in a group (whose solver may not be built yet).
  [[nodiscard]] bool has_model() const { return group_ != nullptr && !dirty_; }
  // Applies a rebuilt model with the same topology to the running solver (state kept), or to the
  // model the group will build with.
  void replace_running_model(const nedo::ClothModel &model);
  // The running group takes up a change to this body's part of the merged model (or, if it cannot,
  // the body regroups, keeping its state).
  void running_model_changed();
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
  float collider_damping_ = 0.0F; // per body: the group fills ClothModel::contact_damping with it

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
  enum class GrabPhase { None, Requested, Waiting, Active };
  struct GrabState {
    GrabPhase phase = GrabPhase::None;
    nedo::Vec3 origin;
    nedo::Vec3 direction;
    nedo::Vec3 point;
    float distance = 0.0F;
    std::vector<int32_t> vertices;   // simulated vertices held
    std::vector<nedo::Vec3> offsets; // their offsets from the hit point when grabbed
    nedo::Vec3 drag;                 // requested target
    bool dragged = false;            // drag_to() was called since the grab
    nedo::Vec3 drag_previous;        // target at the start and end of the current tick
    nedo::Vec3 drag_current;
  };

  struct ColliderSource {
    uint64_t shape_id = 0;
    Transform3D previous;
    bool has_previous = false;
  };

  // Builds the model if it changed, joins a group and (with `build`) builds the group's solver.
  // False when this body cannot run (or, without `build`, has no group).
  bool ensure_ready(bool build = true);
  // Joins without building and builds at the end of the frame (a deferred call, before drawing),
  // so bodies added or reset in the same frame build their shared solver once, not once each.
  void prepare_and_schedule_build();
  void build_scheduled();
  // ensure_ready() for this body and then every other member of its group, so the group steps their
  // current models (a member changed this frame, e.g. pinned after joining, may not have processed
  // yet; simulate_steps would otherwise never apply it). False when this body cannot run.
  bool ensure_group_ready();
  void join_group();
  void leave_group(bool keep_state);
  // World bounds of the simulated vertices now (late on the GPU), or of the start state.
  bool current_world_bounds(AABB &out) const;
  // Creates or removes the screen notifiers for when_off_screen.
  void update_screen_notifier();
  // After a run: the body's bounds (node space, so a frozen body's travel with its node), then
  // update_screen_box.
  void update_screen_bounds();
  // The notifiers' boxes: the body's bounds, and where its directional shadows fall (every tick,
  // frozen too: a light can turn or start casting shadows meanwhile).
  void update_screen_box();
  // Where the shadows of `world` from the directional lights may fall; false if there are none.
  // Kept apart from the body's box: occlusion culling tests a box's whole screen rectangle, and
  // one big box (body and shadow) shows past the edge of an occluder that hides each part.
  [[nodiscard]] bool shadow_box(const AABB &world, AABB &out) const;
  void update_render_mesh();
  // Draws the simulated vertices at `world` (CPU drawing: the render mesh rebuilt).
  void draw_positions(const std::vector<nedo::Vec3> &world);
  void update_embedded_render(const std::vector<nedo::Vec3> &world);
  // After a fresh build (no state carried over): the initial positions as the start state.
  void start_from_initial_positions();
  [[nodiscard]] std::vector<nedo::Vec3> initial_world_positions() const;
  // The start state's positions (world): initial_positions if they match, else the rest shape, in
  // the node's frame now.
  [[nodiscard]] std::vector<nedo::Vec3> start_world_positions() const;
  void update_gpu_render();
  void release_gpu();
  [[nodiscard]] std::vector<nedo::Vec3> simulated_positions() const;

  bool simulating_ = true;
  float damping_ = 0.0F;       // the `damping` property
  float extra_damping_ = 0.0F; // set_extra_damping; config_.damping_rate is the larger
  PackedVector3Array initial_positions_;
  int64_t initial_mismatch_ = -1; // the simulated vertex count when initial_positions did not match
  Backend backend_ = BACKEND_GPU;
  int substeps_ = 0; // 0: auto (physics tick / solver dt)
  float gravity_scale_ = 1.0F;
  Vector3 external_acceleration_;
  NodePath motion_frame_;
  float inertia_scale_ = 1.0F;
  uint32_t collision_mask_ = 1;
  bool colliders_in_dat_ = true;
  std::vector<uint64_t> contacts_; // object ids of the colliders touched in the last tick
  bool share_solver_ = true;
  bool can_sleep_ = true;
  float sleep_speed_ = kDefaultSleepSpeed;
  OffScreen when_off_screen_ = OFF_SCREEN_KEEP;
  int off_screen_iterations_ = 3;
  bool off_screen_shadows_ = true;
  AABB screen_bounds_; // the body's bounds in node space, with a margin (update_screen_bounds)
  VisibleOnScreenNotifier3D *screen_notifier_ = nullptr; // internal child, with Reduce or Freeze
  VisibleOnScreenNotifier3D *shadow_notifier_ = nullptr; // likewise; hidden when there's no shadow
  float pin_stiffness_ = 0.0F;
  float grab_stiffness_ = 400.0F;
  float grab_radius_ = 0.03F;
  float grab_reach_ = 0.05F;
  GrabState grab_;
  nedo::Attachments script_springs_; // set_attachments (body-local vertex indices)
  struct SurfaceAttachment {
    uint64_t collider = 0;                        // the NedoSkinnedCollider3D's instance id
    uint64_t generation = 0;                      // its surface_generation() when bound
    float stiffness = 0.0F;                       // 0: hard (the vertices are pinned to their points)
    std::vector<nedo::SurfaceBinding> bindings;   // body-local vertex indices, welded surface vertices
    mutable std::vector<nedo::Vec3> last_targets; // each vertex's target at the last substep
    mutable bool warned = false;                  // stale (the collider rebuilt or left): said once
    [[nodiscard]] bool hard() const { return stiffness <= 0.0F; }
  };
  std::vector<SurfaceAttachment> surface_attachments_;
  // The collider a recovery checks against and re-places on (the first attach_to's).
  struct RecoveryBinding {
    uint64_t collider = 0;                             // the NedoSkinnedCollider3D's instance id; 0: none
    uint64_t generation = 0;                           // its surface_generation() when bound
    std::vector<std::array<int32_t, 2>> surface_edges; // the collider's welded edges (crossing checks)
  };
  RecoveryBinding recovery_;
  bool recover_crossings_ = true;
  float recover_time_ = 1.0F;
  float recover_blend_time_ = 1.0F;
  double crossed_time_ = 0.0; // seconds of checks in a row that found the body crossing its collider
  int recovery_count_ = 0;
  // The hard surface attachments changed: the group rebuilds with the new pins, keeping the state.
  void repin();
  // Per simulated vertex: whether a hard surface attachment holds it (sized to the model).
  [[nodiscard]] std::vector<uint8_t> hard_attached() const;
  std::vector<uint8_t> solver_hard_;  // the hard_attached() the group was built with
  std::unique_ptr<GpuPick> gpu_pick_; // GPU groups: the grab's ray query

  // Runtime.
  bool dirty_ = true;
  bool regroup_ = false;         // settings or tree changed: find the group again
  bool build_scheduled_ = false; // prepare_and_schedule_build: a deferred build_scheduled is queued
  bool keep_state_ = false;      // the next rebuild or regroup carries the simulation over
  std::shared_ptr<const nedo::NetworkWeights> weights_;
  std::shared_ptr<BodyGroup> group_;
  std::unique_ptr<GpuBodyRender> gpu_render_;   // GPU groups: draws this body
  std::unique_ptr<nedo::SolverState> handover_; // state carried into the next group
  // GPU: the world bounds at the last build (from its start state) or as last read back, for the
  // frames before the new render's bounds arrive.
  mutable AABB known_bounds_;
  mutable bool has_known_bounds_ = false;
  std::vector<int32_t> pin_indices_;     // set by the group
  Ref<Material> user_material_override_; // replaced at runtime by its GPU version
  bool override_hidden_ = false;         // embedded GPU mesh: the override is applied per surface
  bool gpu_render_mesh_ = false;         // render_mesh_ holds the static GPU-drawn surface
  Ref<ArrayMesh> render_mesh_;
  Transform3D node_previous_;
  Transform3D node_current_;
  Dictionary last_stats_;
};

} // namespace godot

VARIANT_ENUM_CAST(NedoDeformable3D::Backend);
VARIANT_ENUM_CAST(NedoDeformable3D::OffScreen);
