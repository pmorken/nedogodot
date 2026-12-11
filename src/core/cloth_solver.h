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
#include "dat.h"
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
};

// Upper bound on the log step size the optimizer history carries to the next iteration: with DAT,
// log(gamma * query_radius / 2), DAT's per-step motion budget, so the learned scale cannot run away
// (upstream Solver.max_log_scale); unbounded (+inf) without DAT. The iteration that produced a
// larger scale still applies it; only the stored history is capped.
[[nodiscard]] float max_log_scale(const SolverConfig &config);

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
};

// Complete dynamic state, for save/restore and step-by-step comparison against references.
struct SolverState {
  std::vector<Vec3> positions;
  std::vector<Vec3> velocity;
  std::vector<Vec3> previous_velocity;  // empty: none yet (first step uses velocity)
  History history;                      // empty last_gradient: none yet (first step starts fresh)
  std::vector<Vec3> snapshot_reference; // empty: no snapshot yet; pairs are re-detected on restore
};

struct StepStats {
  int iterations = 0;
  int detections = 0; // snapshots taken during the step
  size_t vt_pairs = 0;
  size_t ee_pairs = 0;
  size_t truncated_vertices = 0; // summed over iterations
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
  // Vertices that take part in self-contact: all for cloth, the surface for volumetric models.
  [[nodiscard]] const std::vector<int32_t> *contact_vertices() const {
    return model_.is_volumetric() ? &surface_vertices_ : nullptr;
  }
  [[nodiscard]] const ContactFilter &contact_filter() const { return filter_; }

  PhysicsParams &physics() { return physics_; }
  SolverConfig &config() { return config_; }
  // Material changes (masses, stiffness) require a rebuilt model; this updates in place.
  ClothModel &mutable_model() { return model_; }

private:
  void take_snapshot(const std::vector<Vec3> &positions);
  void truncate(const std::vector<Vec3> &proposed, const std::vector<Vec3> &current, std::vector<Vec3> &out);
  void apply_pins(std::vector<Vec3> &x, const StepControl &control) const;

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
};

} // namespace nedo
