// The cloth time step on the GPU: the counterpart of nedo::ClothSolver (src/core/cloth_solver.h),
// with all state in buffers on one Device. Volumetric models (soft bodies) run the same step with
// the tet gradient, the tet-graph network, surface-only contact queries and rest exclusions.
//
// step() records a whole substep (predict, start-of-step projection, K iterations of gradient ->
// network -> proposal -> DAT, finish) without reading anything back. DAT's requests for a fresh
// contact snapshot are handled on the GPU: a one-workgroup "gate" kernel reads DAT's result and
// writes the indirect dispatch arguments that switch the detection kernels on or off (and, at the
// start of a step, the further projection attempts). The CPU solver's control flow is reproduced
// exactly; only float rounding differs.
//
// Convergence gate (SolverConfig::convergence_tolerance > 0): after each iteration's gradient a
// one-workgroup kernel (solver_converge) compares the largest residual with the tolerance and, once
// below, switches the rest of the step's iterations off through a second gated region ("iterate":
// network -> proposal -> DAT, and the later iterations' gradients), as ClothSolver ends its loop.
//
// Statistics for the last step (detections, truncated vertices, pair totals, overflow) are kept in
// stats_buffer(): read them with read_stats() (stalls) or an asynchronous readback.
//
// Contact capacity: when a detection finds more pairs than fit, DAT holds every vertex still (so
// the cloth stays intersection-free) and the stats report overflow; the owner then calls
// grow_contacts() and the next step detects again with the larger capacity.
//
// Collider triangles in DAT (StepControl::dat_bodies, src/core/dat_bodies.h): the colliders'
// vertices follow the simulated ones in the position buffers DAT and detection use, and their
// copies' poses live on the GPU (dat_bodies.glsl). When the set of bodies changes, the copies'
// state is read back (a stall) and the contact buffers are rebuilt for the new contact mesh.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "cloth_buffers.h"
#include "cloth_solver.h"
#include "contact_buffers.h"
#include "dat_buffers.h"
#include "gpu_device.h"
#include "kernels.h"
#include "network_buffers.h"

namespace nedo::gpu {

struct GpuStepStats {
  uint32_t detections = 0;
  uint32_t truncated_vertices = 0; // summed over the step's projections
  uint32_t vt_pairs = 0;           // pairs found by the last detection (may exceed the capacity)
  uint32_t ee_pairs = 0;
  bool overflow = false;
  uint32_t total_detections = 0; // since the solver was created
  uint32_t held_bodies = 0;      // DAT colliders whose copy ends the step over 1 mm behind the collider
  uint32_t iterations_run = 0;   // with SolverConfig::convergence_tolerance > 0 (else 0)
  float max_speed = 0.0F;        // the largest vertex speed at the end of the step (m/s)

  // Decodes stats_buffer() contents (at least kStatsWords words).
  static GpuStepStats from_words(const uint32_t *words);
};

class GpuClothSolver {
public:
  static constexpr uint32_t kStatsWords = 9;
  static constexpr uint32_t kDefaultPairsPerOwner = 64;

  // Uploads the model and network; nullptr with `error` set on failure. The model's pinned flags
  // define the pins (StepControl::pin_targets lists one target per pin, in pin_indices() order).
  // `pairs_per_owner` is the initial contact capacity (see ContactBuffers::create).
  static std::unique_ptr<GpuClothSolver> create(std::shared_ptr<Device> device, const ClothModel &model,
                                                const NetworkWeights &weights, const PhysicsParams &physics,
                                                const SolverConfig &config, godot::String &error,
                                                uint32_t pairs_per_owner = kDefaultPairsPerOwner);
  GpuClothSolver(const GpuClothSolver &) = delete;
  GpuClothSolver &operator=(const GpuClothSolver &) = delete;
  ~GpuClothSolver();

  void reset(const std::vector<Vec3> &positions, const std::vector<Vec3> &velocity);
  // Uploads this step's pin targets and colliders, then records one substep in its own compute
  // list. Must not be called while another compute list is open on the device.
  bool step(const StepControl &control, godot::String &error);

  // Same topology, new material (masses, stiffness): re-uploads the static cloth data.
  void set_model(const ClothModel &model);
  PhysicsParams &physics() { return physics_; }
  // query_radius, iterations, self_collision, reuse_contacts, initialization, damping_rate and
  // dat.gamma take effect at the next step. filter_rings needs a new solver.
  SolverConfig &config() { return config_; }

  // Enlarges the pair capacity to fit `stats` (at least doubling it) and detects again at the next
  // step. Returns false if that would exceed the memory limit.
  bool grow_contacts(const GpuStepStats &stats);
  [[nodiscard]] uint32_t pairs_per_owner() const { return pairs_per_owner_; }
  [[nodiscard]] uint64_t contact_bytes() const;

  // Reads back (stalls).
  [[nodiscard]] SolverState state() const;
  [[nodiscard]] std::vector<Vec3> positions() const;
  // The DAT copies' vertices (world) after the last step, body after body in admission order (a
  // stall, for checks).
  [[nodiscard]] std::vector<Vec3> dat_body_positions() const;
  [[nodiscard]] GpuStepStats read_stats() const;
  void set_state(const SolverState &state);

  // Profiling: when on, step() records a GPU timestamp after each stage (Commands::stage), each ending the stage it
  // names: bodies (the body copies' new poses and bounds), predict, detect (a forced detection), project and redetect
  // (each initial projection attempt and the detection it gates; up to 8 attempts with a separate target), planes (the
  // rest of the start: the body copies' contact planes), then per iteration gradient, network, propose, dat (the
  // projection), iteration_detect (the detection it gates) and refresh (the copies' contact planes rebuilt when one
  // moved), and finish. A contact detection inside a stage marks its own parts (detect_contacts: detect_grid,
  // detect_pairs, detect_incidence), which the enclosing stage's time then leaves out. Read them with
  // read_stage_times() after the work completed.
  // With `window_count` > 0, the dispatches [window_first, window_first + window_count) of the step
  // are timed one by one instead, each named after its kernel (Commands::set_dispatch_window).
  void set_profiling(bool enabled, uint32_t window_first = 0, uint32_t window_count = 0) {
    profiling_ = enabled;
    window_first_ = window_first;
    window_count_ = window_count;
  }
  // The dispatches the last recorded step made (its whole sequence, for dispatch windows).
  [[nodiscard]] uint32_t last_step_dispatches() const { return last_step_dispatches_; }
  // GPU milliseconds per stage of this solver's profiled steps among the captured timestamps (local
  // device: call after wait()), and in `steps` how many steps they cover. Empty if the driver
  // reports no timestamps.
  // With dispatch windows, `window` receives the newest window's first dispatch (-1 if none) and
  // `calls` how many marks each entry summed.
  [[nodiscard]] std::vector<std::pair<std::string, double>>
  read_stage_times(int *steps = nullptr, int *window = nullptr, std::vector<int> *calls = nullptr) const;

  [[nodiscard]] Device &device() const { return *device_; }
  [[nodiscard]] const ClothModel &model() const { return model_; }
  [[nodiscard]] const ClothBuffers &cloth() const { return *cloth_; }
  [[nodiscard]] const std::vector<int32_t> &pin_indices() const { return pin_indices_; }
  [[nodiscard]] const Buffer &positions_buffer() const { return positions_; }
  [[nodiscard]] const Buffer &stats_buffer() const { return stats_; }
  // Contact with colliders (ClothSolver::count_collider_contacts) after the last step, recorded into
  // `counts` (uint[1 + members x colliders], grown as needed; [0] = `sequence`). `member_of_vertex`
  // is int[N]. Returns the number of colliders counted (0: none, nothing recorded).
  uint32_t record_collider_contacts(const Buffer &member_of_vertex, uint32_t members, float distance, uint32_t sequence,
                                    Buffer &counts, godot::String &error);
  // The largest vertex speed of each member after the last step, recorded into `speeds`
  // (uint[1 + members], grown as needed; [0] = `sequence`, then each member's speed as float bits).
  bool record_member_speeds(const Buffer &member_of_vertex, uint32_t members, uint32_t sequence, Buffer &speeds,
                            godot::String &error);
  // DAT colliders kept out at the last step because they cross the cloth (admit_dat_bodies).
  [[nodiscard]] size_t waiting_bodies() const { return waiting_bodies_; }
  // How many times the set of colliders in DAT changed (each change rebuilds the contact buffers).
  [[nodiscard]] uint64_t body_set_changes() const { return body_set_changes_; }

private:
  GpuClothSolver(std::shared_ptr<Device> device, const ClothModel &model, const PhysicsParams &physics,
                 const SolverConfig &config);
  bool allocate_contacts(godot::String &error);
  bool build_gates(godot::String &error);
  void ensure_colliders(const StepControl &control);
  // Matches the DAT bodies to `bodies` (null: none), admitting new ones only when clear of the
  // cloth (admit_dat_bodies); a changed set reads the copies back and rebuilds the contact mesh and
  // buffers. upload_body_targets then uploads this step's targets (after ensure_colliders).
  bool sync_bodies(const std::vector<DatBody> *bodies, godot::String &error);
  bool upload_body_targets(godot::String &error);
  // Grows the buffers DAT and detection read to `count` vertices, keeping their contents.
  void ensure_vertex_capacity(uint32_t count);
  bool bodies_kernel(Commands &commands, uint32_t mode, const std::vector<const Buffer *> &buffers, uint32_t elements,
                     godot::String &error);
  // Finds each deforming body's MeshPool entry and lays out its BVH refit (when either changed).
  void layout_body_refit(const std::vector<Collider> &colliders, const std::vector<int32_t> &links);
  // Writes the deforming copies into their pool entries, then the colliders' poses (dat_bodies.glsl
  // COPY, POSE).
  bool pose_bodies(Commands &commands, godot::String &error);
  // Refits the deforming copies' BVH nodes around their vertices' paths this step.
  bool refit_bodies(Commands &commands, godot::String &error);
  // Replaces `slot` with `next`, keeping the old value alive until recorded work no longer uses it.
  template <typename T> void replace(T &slot, T &&next) {
    device_->retire(std::move(slot));
    slot = std::move(next);
  }
  [[nodiscard]] uint32_t contact_vertex_count() const { return n_ + body_vertices_; }
  [[nodiscard]] const ClothBuffers &contact_cloth() const { return contact_cloth_ ? *contact_cloth_ : *cloth_; }
  // Uploads the step's attachment springs; false when there are none.
  bool upload_attachments(const StepControl &control);
  bool gate(Commands &commands, uint32_t mode, godot::String &error);
  void mark(Commands &commands, const char *stage);
  bool detect_gated(Commands &commands, const Buffer &x, godot::String &error);
  bool project(Commands &commands, const Buffer &proposed, godot::String &error) {
    return project_from(commands, proposed, candidate_, error);
  }
  bool project_from(Commands &commands, const Buffer &proposed, const Buffer &current, godot::String &error);
  bool build_planes(Commands &commands, const BodyPlaneBuffers &body, godot::String &error);
  bool accept(Commands &commands, const Buffer &projected, bool write_update, godot::String &error);
  // An iteration's gated parts: the gradient, and network -> proposal -> DAT -> accept.
  [[nodiscard]] GradientInputs gradient_inputs(const BodyPlaneBuffers &body, bool has_attachments) const;
  bool record_solve(Commands &commands, bool has_pins, godot::String &error);
  // Rebuilds the iterate region's grids when this step's parts dispatch differently (a dry run).
  bool ensure_iterate_gate(const BodyPlaneBuffers &body, bool has_pins, bool has_attachments, godot::String &error);
  bool converge(Commands &commands, godot::String &error);
  bool record_step(Commands &commands, bool separate_target, const PredictParams &predict_params,
                   const BodyPlaneBuffers &body, bool has_pins, bool has_attachments, godot::String &error);

  std::shared_ptr<Device> device_; // declared first: destroyed after every buffer below
  ClothModel model_;
  PhysicsParams physics_;
  SolverConfig config_;
  ContactFilter filter_;
  std::vector<int32_t> query_vertices_; // volumetric models: surface vertices (contact queries)
  std::vector<int32_t> pin_indices_;
  uint32_t n_ = 0;
  uint32_t pairs_per_owner_ = kDefaultPairsPerOwner;
  bool has_snapshot_ = false;
  bool force_detect_ = false;
  bool detect_from_source_ = false;
  bool profiling_ = false;
  uint32_t window_first_ = 0;
  uint32_t window_count_ = 0;
  uint32_t last_step_dispatches_ = 0;
  godot::String stage_tag_; // this solver's stage marks (its address in hex)

  Network network_;
  std::unique_ptr<NetworkState> network_state_;
  std::unique_ptr<ClothBuffers> cloth_;
  std::unique_ptr<ContactBuffers> contacts_;
  std::unique_ptr<DatBuffers> dat_;

  Buffer row_ptr_;
  Buffer neighbors_;
  Buffer pinned_;
  Buffer pin_slot_;
  Buffer no_pin_slot_;
  Buffer pin_targets_;
  // Attachment springs: the attached vertices' slots (re-uploaded when the set changes) and their
  // merged targets and stiffness (uploaded every step).
  std::vector<int32_t> attach_scratch_; // -1 per vertex (pack_attachments)
  std::vector<int32_t> attach_vertices_;
  std::vector<int32_t> attach_uploaded_; // vertices whose slots attach_slot_ holds
  std::vector<float> attach_packed_;
  Buffer attach_slot_;
  Buffer attach_data_;
  uint32_t attach_capacity_ = 0;
  Buffer colliders_;
  MeshPool mesh_pool_; // mesh colliders' triangles, re-packed when the set of meshes changes
  Buffer mesh_data_;
  uint32_t collider_capacity_ = 0;
  uint32_t collider_count_ = 0;
  Buffer body_points_;
  Buffer body_displacement_;
  Buffer body_normals_;

  Buffer positions_;
  Buffer velocity_;
  Buffer previous_velocity_;
  Buffer inertial_;
  Buffer target_;
  Buffer candidate_;
  Buffer proposal_;
  Buffer projected_;
  Buffer gradient_;
  Buffer update_;
  Buffer snapshot_source_;

  Buffer control_;
  Buffer stats_;
  Buffer gate_base_;
  Buffer gate_args_;
  uint32_t refresh_slots_ = 0;
  uint32_t project_slots_ = 0;
  uint32_t planes_slots_ = 0;
  uint32_t gated_planes_shapes_ = 0; // collider count the planes region's grid was built for
  // The convergence gate's region: solve_slots_ for network -> accept, then gradient_slots_.
  Buffer iterate_base_;
  Buffer iterate_args_;
  std::vector<uint32_t> iterate_grids_;
  uint32_t solve_slots_ = 0;
  uint32_t gradient_slots_ = 0;

  // Collider triangles in DAT.
  struct BodySlot {
    uint64_t key = 0;
    std::shared_ptr<const DatMesh> mesh;
    uint32_t first = 0; // first body vertex (after the simulated ones)
    // Deforming: the motion whose vertices body_local / body_local_to hold, and the collider mesh.
    std::shared_ptr<const MeshMotion> motion;
    std::shared_ptr<const ColliderMesh> surface;
  };
  std::vector<BodySlot> bodies_;
  std::vector<const DatBody *> admitted_; // this step's admitted bodies (StepControl::dat_bodies entries)
  std::vector<int> body_slots_;           // per StepControl::dat_bodies entry: its index in bodies_, or -1
  size_t waiting_bodies_ = 0;
  uint64_t body_set_changes_ = 0;
  uint32_t admission_countdown_ = 0; // steps until waiting colliders are checked again
  uint32_t body_vertices_ = 0;
  uint32_t vertex_capacity_ = 0; // size of the DAT / detection position buffers
  ContactMesh contact_mesh_;
  std::unique_ptr<ClothBuffers> contact_cloth_; // faces / edges of contact_mesh_; null without bodies
  Buffer body_local_;                           // vec3 per body vertex (local; deforming: the tick's start)
  Buffer body_local_to_;                        // vec3 per body vertex (deforming: the tick's end; else as body_local_)
  uint32_t deforming_vertices_ = 0;             // the deforming bodies' vertices (they come first)
  bool bodies_changed_ = false;                 // reset / set_state: rebuild the contact layout
  std::vector<int64_t> body_headers_;           // per body: its deforming MeshPool entry's header, or -1
  std::vector<std::pair<int64_t, const ColliderMesh *>> body_nodes_for_; // what body_nodes_ was laid out for
  Buffer body_nodes_;                                                    // ivec4 per refit node (dat_bodies.glsl)
  uint32_t node_count_ = 0;
  Buffer body_index_;    // int per body vertex
  Buffer body_targets_;  // 5 vec4 per body: the colliders' poses at the end of the step, ...
  Buffer body_state_;    // 9 vec4 per body (dat_bodies.glsl)
  Buffer body_scratch_;  // 2 uint per body
  Buffer collider_body_; // int per collider: its body, or -1
  std::vector<float> body_targets_data_;
  std::vector<Vec3> pending_reference_; // set_state's extended snapshot reference
};

} // namespace nedo::gpu
