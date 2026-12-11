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
// Statistics for the last step (detections, truncated vertices, pair totals, overflow) are kept in
// stats_buffer(): read them with read_stats() (stalls) or an asynchronous readback.
//
// Contact capacity: when a detection finds more pairs than fit, DAT holds every vertex still (so
// the cloth stays intersection-free) and the stats report overflow; the owner then calls
// grow_contacts() and the next step detects again with the larger capacity.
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

  // Decodes stats_buffer() contents (at least kStatsWords words).
  static GpuStepStats from_words(const uint32_t *words);
};

class GpuClothSolver {
public:
  static constexpr uint32_t kStatsWords = 8;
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
  [[nodiscard]] GpuStepStats read_stats() const;
  void set_state(const SolverState &state);

  // Profiling: when on, step() records a GPU timestamp after each stage, named
  // "nedo_stage:<sequence>:<stage>" (stages: predict, detect, start_projection, gradient, network,
  // propose, dat, refresh, finish). Read them with read_stage_times() after the work completed.
  void set_profiling(bool enabled) { profiling_ = enabled; }
  // GPU milliseconds per stage, summed over the profiled steps since the last call (local device:
  // call after wait()). Empty if the driver reports no timestamps.
  [[nodiscard]] std::vector<std::pair<std::string, double>> read_stage_times() const;

  [[nodiscard]] Device &device() const { return *device_; }
  [[nodiscard]] const ClothModel &model() const { return model_; }
  [[nodiscard]] const ClothBuffers &cloth() const { return *cloth_; }
  [[nodiscard]] const std::vector<int32_t> &pin_indices() const { return pin_indices_; }
  [[nodiscard]] const Buffer &positions_buffer() const { return positions_; }
  [[nodiscard]] const Buffer &stats_buffer() const { return stats_; }

private:
  GpuClothSolver(std::shared_ptr<Device> device, const ClothModel &model, const PhysicsParams &physics,
                 const SolverConfig &config);
  bool allocate_contacts(godot::String &error);
  bool build_gates(godot::String &error);
  void ensure_colliders(const StepControl &control);
  // Uploads the step's attachment springs; false when there are none.
  bool upload_attachments(const StepControl &control);
  bool gate(Commands &commands, uint32_t mode, godot::String &error);
  void mark(Commands &commands, const char *stage);
  bool detect_gated(Commands &commands, const Buffer &x, godot::String &error);
  bool project(Commands &commands, const Buffer &proposed, godot::String &error);
  bool accept(Commands &commands, const Buffer &projected, bool write_update, godot::String &error);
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
  uint32_t mark_sequence_ = 0;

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
};

} // namespace nedo::gpu
