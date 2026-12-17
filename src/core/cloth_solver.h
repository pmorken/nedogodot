// Cloth time stepper: implicit Euler solved by the learned optimizer with DAT truncation
// (upstream: nedo/solver/solver.py, non-CUDA-graph path).
//
// step():
//   prepare  - predict the inertial target (inertial / adaptive / gravity initialisation), place
//              pins, take a contact snapshot and move to an intersection-free starting candidate;
//   iterate  - K times: energy gradient -> network update -> pins -> DAT truncation;
//   finish   - velocity = (candidate - positions) / dt.
#pragma once

#include <cstdint>
#include <functional>
#include <vector>

#include "cloth_energy.h"
#include "cloth_model.h"
#include "colliders.h"
#include "contact_detection.h"
#include "cross_contact.h"
#include "dat.h"
#include "dat_bodies.h"
#include "network.h"
#include "parallel.h"
#include "predict.h"
#include "vec3.h"

namespace nedo {

struct SolverConfig {
  int iterations = 10;
  Initialization initialization = Initialization::Adaptive;
  bool self_collision = true; // DAT truncation + cloth self-contact energy
  bool reuse_contacts = true; // keep the contact snapshot across steps until DAT asks for a refresh
  DatParams dat;              // query radius (snapshot distance) and gamma
  int filter_rings = 2;       // topological neighbourhood excluded from self-contact
  float damping_rate = 0.0F;  // velocity damping per second: v *= exp(-rate * dt)
  // Volumetric models: surface pairs closer than this at rest never become contacts (concave
  // regions that touch at rest). 0 disables (upstream SolverConfig.rest_exclusion_radius).
  float rest_exclusion_radius = 0.0F;
  // Convergence gate (Phase 4 chunk 7): before each iteration, when the largest residual of the free
  // vertices (StepStats::residual_max: |gradient| * dt^2 / mass, metres) is below this fraction of
  // the gravity step |gravity + external acceleration| * dt^2 (convergence_threshold), the step
  // ends without the remaining iterations. 0 always runs `iterations` (upstream's fixed count), as
  // does zero gravity. Keep it below 1: an unsupported body at rest starts each step with exactly the
  // gravity step as its residual, so at 1 or more it would never start to fall (NedoDeformable3D
  // caps it at 0.5).
  float convergence_tolerance = 0.0F;
};

// Upper bound on the log step size the optimizer history carries to the next iteration: with DAT,
// log(gamma * query_radius / 2), DAT's per-step motion budget, so the learned scale cannot run away
// (upstream Solver.max_log_scale); unbounded (+inf) without DAT. The iteration that produced a
// larger scale still applies it; only the stored history is capped.
[[nodiscard]] float max_log_scale(const SolverConfig &config);

// The convergence gate's residual threshold in metres: config.convergence_tolerance times the gravity
// step |gravity + external acceleration| * dt^2 (0: no gate).
[[nodiscard]] float convergence_threshold(const SolverConfig &config, const PhysicsParams &physics);

// Vertices that take part in self-contact as VT queries: empty for cloth (every vertex), the sorted
// vertices of the boundary faces for volumetric models (upstream SurfaceDetector).
[[nodiscard]] std::vector<int32_t> contact_query_vertices(const ClothModel &model);

// The self-contact filter of a solver: topological neighbours (config.filter_rings) and, for
// volumetric models with rest_exclusion_radius > 0, every pair already that close at rest.
[[nodiscard]] ContactFilter build_contact_filter(const ClothModel &model, const SolverConfig &config,
                                                 const PhysicsParams &physics);

// Fills `out` with the contact snapshot pairs for `positions`.
using ContactDetector = std::function<void(const std::vector<Vec3> &positions, ContactPairs &out)>;

struct StepControl {
  const std::vector<Vec3> *pin_targets = nullptr; // one per pinned vertex, in pin_indices() order
  const BodyPlanes *body = nullptr;               // per-vertex collider planes (may be null)
  // Analytic colliders; when non-empty they replace `body` with planes built at the start-of-step
  // positions (as upstream queries body contact once per step).
  const std::vector<Collider> *colliders = nullptr;
  // Attachment springs (compliant pins, grabbing), targets at the end of the step (may be null).
  const Attachments *attachments = nullptr;
  // Colliders whose triangles take part in DAT (dat_bodies.h; needs self_collision). Their copies
  // carry over between steps by key. With any, every collider's contact planes are built after the
  // start-of-step projection, from the candidate (upstream JointBody), and again after any
  // iteration in which a copy moved; the snapshot's collider-vertex / simulated-face and
  // simulated / collider edge pairs add cross contact (cross_contact.h) with the collider contact
  // radius, stiffness and friction.
  const std::vector<DatBody> *dat_bodies = nullptr;
};

// Complete dynamic state, for save/restore and step-by-step comparison against references.
struct SolverState {
  std::vector<Vec3> positions;
  std::vector<Vec3> velocity;
  std::vector<Vec3> previous_velocity;  // empty: none yet (first step uses velocity)
  History history;                      // empty last_gradient: none yet (first step starts fresh)
  std::vector<Vec3> snapshot_reference; // empty: no snapshot yet; pairs are re-detected on restore
  // With DAT colliders the reference also holds their copies' vertices; restored only when the next
  // step has the same colliders (else the pairs are detected afresh). The copies themselves start
  // over at their colliders' DatBody::start.
};

struct StepStats {
  int iterations = 0; // iterations run (fewer than SolverConfig::iterations when the gate ended the step)
  int detections = 0; // snapshots taken during the step
  size_t vt_pairs = 0;
  size_t ee_pairs = 0;
  size_t truncated_vertices = 0; // summed over iterations
  size_t held_bodies = 0;        // DAT colliders whose copy ends the step over 1 mm behind the collider
  size_t waiting_bodies = 0;     // DAT colliders kept out because they cross the cloth (planes only)
  float max_speed = 0.0F;        // the largest vertex speed at the end of the step (m/s; sleeping)
  // Per iteration, the applied update (after pins and DAT) over the unpinned vertices: its RMS and
  // largest length, in metres (chunk 7: do the updates shrink at rest?).
  std::vector<float> update_rms;
  std::vector<float> update_max;
  // Per iteration, the residual the network starts from: |gradient| * dt^2 / mass per unpinned
  // vertex (the distance a Newton step on the inertia alone would move it), RMS and largest, metres.
  std::vector<float> residual_rms;
  std::vector<float> residual_max;
};

class ClothSolver {
public:
  ClothSolver(const ClothModel &model, const NetworkWeights &weights, PhysicsParams physics, SolverConfig config);
  // The default detector captures `this`; the solver is therefore neither copyable nor movable.
  ClothSolver(const ClothSolver &) = delete;
  ClothSolver &operator=(const ClothSolver &) = delete;
  ClothSolver(ClothSolver &&) = delete;
  ClothSolver &operator=(ClothSolver &&) = delete;
  ~ClothSolver() = default;

  // Replaces the default hash-grid detector (used by tests to inject fixed pair sets).
  void set_detector(ContactDetector detector) { detector_ = std::move(detector); }
  void set_parallel(Parallel parallel) { parallel_ = std::move(parallel); }

  void reset(const std::vector<Vec3> &positions, const std::vector<Vec3> &velocity);
  StepStats step(const StepControl &control);

  [[nodiscard]] SolverState state() const;
  void set_state(const SolverState &state);

  [[nodiscard]] const ClothModel &model() const { return model_; }
  [[nodiscard]] const std::vector<Vec3> &positions() const { return positions_; }
  [[nodiscard]] const std::vector<Vec3> &velocity() const { return velocity_; }
  [[nodiscard]] const History &history() const { return history_; }
  [[nodiscard]] const std::vector<int32_t> &pin_indices() const { return pin_indices_; }
  [[nodiscard]] const ContactSnapshot &snapshot() const { return snapshot_; }
  // The snapshot's cross pairs (empty without DAT colliders).
  [[nodiscard]] const CrossContactPairs &cross_pairs() const { return cross_pairs_; }
  // The snapshot's pairs of simulated primitives (all of them without DAT colliders).
  [[nodiscard]] const ContactPairs &energy_pairs() const { return bodies_.empty() ? snapshot_.pairs : energy_pairs_; }
  // Vertices that take part in self-contact: all for cloth, the surface for volumetric models.
  [[nodiscard]] const std::vector<int32_t> *contact_vertices() const {
    return model_.is_volumetric() ? &surface_vertices_ : nullptr;
  }
  [[nodiscard]] const ContactFilter &contact_filter() const { return filter_; }
  // The DAT colliders of the last step, in StepControl::dat_bodies order (those admitted: a collider
  // crossing the cloth waits outside DAT until it is clear).
  [[nodiscard]] const std::vector<DatBodyState> &dat_bodies() const { return bodies_; }
  // Their copies' vertices (world), body after body.
  [[nodiscard]] const std::vector<Vec3> &dat_body_positions() const { return body_current_; }
  // Contact with colliders (contact signals): for each group member m and collider c of the last
  // step, the number of simulated vertices that end it within `distance` of c's contact plane,
  // into counts[m * colliders + c]. `member_of_vertex` gives each vertex's member (-1: none).
  // Returns the number of colliders (0 when the last step had none).
  size_t count_collider_contacts(const std::vector<int32_t> &member_of_vertex, size_t members, float distance,
                                 std::vector<uint32_t> &counts) const;
  // The contact mesh with the DAT colliders' triangles (valid while dat_bodies() is non-empty).
  [[nodiscard]] const ContactMesh &contact_mesh() const { return contact_mesh_; }

  PhysicsParams &physics() { return physics_; }
  SolverConfig &config() { return config_; }
  // Material changes (masses, stiffness) require a rebuilt model; this updates in place.
  ClothModel &mutable_model() { return model_; }

private:
  // Takes a snapshot at simulated positions `positions` (with the DAT copies where they are).
  void take_snapshot(const std::vector<Vec3> &positions);
  void take_extended_snapshot(const std::vector<Vec3> &extended);
  // DAT from `current` towards `proposed` (simulated vertices; the DAT copies move towards their
  // colliders, each held back as a whole). Refreshes the snapshot when DAT asks.
  void truncate(const std::vector<Vec3> &proposed, const std::vector<Vec3> &current, std::vector<Vec3> &out);
  DatResult project(const std::vector<Vec3> &proposed, const std::vector<Vec3> &current, std::vector<Vec3> &out);
  void apply_pins(std::vector<Vec3> &x, const StepControl &control) const;
  // Appends the RMS and largest length of an iteration's applied update (unpinned vertices) to stats_.
  void record_update(const std::vector<Vec3> &update);
  // velocity = (candidate - positions) / dt (the old one becomes previous_velocity_); stats_.max_speed.
  void update_velocity(const std::vector<Vec3> &candidate);
  // Appends the RMS and largest residual (StepStats::residual_rms) of an iteration's gradient;
  // returns the largest.
  float record_residual(const std::vector<Vec3> &gradient);
  // Matches the DAT copies to this step's bodies (carrying copies over by key); a changed set
  // rebuilds the contact mesh and drops the snapshot.
  void sync_bodies(const std::vector<DatBody> *bodies);
  void build_planes(const StepControl &control, const std::vector<Vec3> &at);
  // The deforming copies' motions for this step: from where they start, bounds that hold each
  // vertex's path to its target (once per step, after sync_bodies).
  void refit_copies();

  ClothModel model_;
  const NetworkWeights &weights_;
  PhysicsParams physics_;
  SolverConfig config_;
  MeshGraph graph_;
  LearnedOptimizer optimizer_;
  Dat dat_;
  ContactFilter filter_;
  std::vector<int32_t> surface_vertices_; // volumetric models: sorted vertices of the boundary faces
  ContactDetector detector_;
  Parallel parallel_;
  std::vector<int32_t> pin_indices_;

  std::vector<Vec3> positions_;
  std::vector<Vec3> velocity_;
  std::vector<Vec3> previous_velocity_;
  bool has_previous_velocity_ = false;
  History history_;
  bool has_history_ = false;
  ContactSnapshot snapshot_;
  bool has_snapshot_ = false;
  StepStats stats_;
  BodyPlanes collider_planes_;
  bool collider_planes_used_ = false; // the last step's contact planes came from colliders
  std::vector<Collider> posed_colliders_;

  std::vector<DatBodyState> bodies_;
  std::vector<int> body_slots_; // per StepControl::dat_bodies entry: its index in bodies_, or -1
  ContactMesh contact_mesh_;
  std::vector<Vec3> body_current_; // the copies' vertices
  std::vector<Vec3> body_target_;  // the colliders' vertices at the end of the step
  size_t deforming_vertices_ = 0;  // the deforming bodies' vertices (they come first)
  bool bodies_moved_ = false;      // a copy moved in the last projection
  std::vector<Vec3> ext_current_;
  std::vector<Vec3> ext_proposed_;
  std::vector<Vec3> ext_out_;
  ContactPairs energy_pairs_;
  CrossContactPairs cross_pairs_;
  std::vector<Vec3> body_start_; // the copies' vertices at the start of the step
  std::vector<Vec3> ext_x_;
  std::vector<Vec3> ext_previous_;
  std::vector<Vec3> pending_reference_; // set_state's extended snapshot reference, for the next step
};

} // namespace nedo
