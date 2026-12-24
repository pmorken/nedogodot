// BodyGroup: the simulation behind one or several NedoDeformable3D bodies. Bodies whose solver
// settings match (same backend, weights, time step, iterations, contact parameters, colliders,
// world) and whose models can be merged share one solver: their models are concatenated
// (nedo::merge_tet_models), so the whole group costs about as much as one body on the GPU (whose
// step is latency-bound) and the bodies collide with each other. Bodies that overlap when they
// join, or that opt out (NedoSoftBody3D.share_solver = false; cloth always), get a group of their
// own.
//
// Sharing couples the bodies slightly: DAT re-detects contacts for the whole group when any vertex
// reaches its motion budget, and the network's pooled step size is shared.
//
// Membership changes are lazy: join() and leave() only mark the group, and ensure_built() rebuilds
// the merged solver at the next use, carrying every remaining body's positions and velocities over
// (and the whole solver state when a body is alone before and after). tick() steps the group once
// per physics frame, from whichever member's _physics_process comes first.
//
// Per-body sleep: a member that stays quiet (its vertices below sleep_speed, nothing near it
// changing) for kParkAfter seconds while others keep the group awake, and that no awake member is
// near, is parked: taken out of the solver (the group rebuilds without it) and drawn where it
// stopped. It still belongs to the group (member_count) and counts as asleep. It is put back when
// disturbed (its node moves, a collider near it moves, appears or leaves, gravity changes, a grab,
// wake_up(), set_simulated_positions) or when an awake member comes near, before they can touch.
#pragma once

#include <algorithm>
#include <cstdint>
#include <deque>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include <godot_cpp/variant/aabb.hpp>
#include <godot_cpp/variant/dictionary.hpp>
#include <godot_cpp/variant/packed_string_array.hpp>
#include <godot_cpp/variant/string.hpp>
#include <godot_cpp/variant/transform3d.hpp>

#include "cloth_solver.h"

namespace godot {

class GpuSimulation;
class NedoDeformable3D;

class BodyGroup {
public:
  // Puts a built body (model_ set) into a compatible group, or a new one.
  static std::shared_ptr<BodyGroup> join(NedoDeformable3D *body);
  // Whether a group other than `current` would take `body` now.
  static bool other_group_accepts(const NedoDeformable3D *body, const BodyGroup *current);

  BodyGroup() = default;
  BodyGroup(const BodyGroup &) = delete;
  BodyGroup &operator=(const BodyGroup &) = delete;
  ~BodyGroup();

  // Removes `body`. With `keep`, its simulated state is saved there first (the whole solver state if
  // it was simulated alone, else positions and velocities); reads back on the GPU.
  void leave(NedoDeformable3D *body, std::unique_ptr<nedo::SolverState> *keep);

  // Builds the solver for the current members if they changed. False with `error` set on failure.
  bool ensure_built(String &error);
  [[nodiscard]] bool is_built() const { return !dirty_ && (cpu_ || gpu_); }
  [[nodiscard]] bool is_gpu() const { return gpu_ != nullptr; }
  // Members, parked or not.
  [[nodiscard]] size_t member_count() const { return members_.size() + parked_.size(); }
  // The members in the solver (not parked).
  [[nodiscard]] const std::vector<NedoDeformable3D *> &members() const { return members_; }
  [[nodiscard]] bool is_parked(const NedoDeformable3D *body) const { return find_parked(body) != parked_.end(); }

  // Steps the group by one physics tick of `delta` seconds, once per physics frame.
  void tick(double delta);
  // Runs `count` substeps now (a sleeping group only if something disturbs it).
  void simulate(int count);

  // Sleeping: a group whose vertices all stay below the lead's sleep_speed for kSleepAfter seconds
  // of quiet (nothing near it moved) skips its ticks until something disturbs it: a collider near it
  // moves, appears or leaves, a member node moves (its pins follow), gravity changes, a grab, or
  // wake() (settings, positions, attachments, a rebuild).
  static constexpr double kSleepAfter = 0.5;
  // Quiet seconds before a member is parked (per-body sleep).
  static constexpr double kParkAfter = 2.5;
  [[nodiscard]] bool is_sleeping() const { return sleeping_; }
  // `body` asleep: parked, or the whole group asleep.
  [[nodiscard]] bool is_sleeping(const NedoDeformable3D *body) const { return sleeping_ || is_parked(body); }
  void wake();
  // Wakes the group and `body` (puts it back if parked; its quiet time starts over).
  void wake(NedoDeformable3D *body);

  // Off screen (NedoDeformable3D::when_off_screen, the lead's): Freeze stops the group while no
  // member is on screen (it still follows the colliders and nodes) and carries each member along by
  // the motion of its node when it resumes; Reduce runs fewer iterations.
  [[nodiscard]] bool is_frozen() const { return frozen_; }

  // The only member's solver settings changed: applies them to the running solver.
  void apply_settings();
  // A member's model changed with the same topology (material): updates the running solver.
  // False if the bodies can no longer share a model (the member must regroup).
  bool model_changed();

  // World positions of `body`'s simulated vertices (GPU: reads back, stalls).
  [[nodiscard]] std::vector<nedo::Vec3> positions(const NedoDeformable3D *body) const;
  // Moves `body`'s vertices to `positions` at zero velocity; the group's optimizer history and
  // contact snapshot start over.
  void set_positions(const NedoDeformable3D *body, const std::vector<nedo::Vec3> &positions);
  // Re-places every member whose recovery collider is `collider` (instance id) at its start state,
  // at rest (one state for the group: its colliders' DAT copies start over), and blends that
  // collider from its rest pose to its live pose over the members' recover_blend_time; each emits
  // recovered(). False if no member could be placed.
  bool recover(uint64_t collider);

  [[nodiscard]] GpuSimulation *gpu() const { return gpu_.get(); }
  // Forgets the motion frame's past ticks (after a teleport).
  void reset_motion_frame() { frame_samples_ = 0; }

private:
  // Where a collider is this tick: its shape's transform, or a skinned collider's motion serial
  // (which changes whenever its vertices move).
  struct ColliderPose {
    Transform3D xform;
    uint64_t serial = 0;
    [[nodiscard]] bool same(const ColliderPose &o) const {
      return serial == o.serial && xform.is_equal_approx(o.xform);
    }
  };
  struct Placed {
    NedoDeformable3D *body = nullptr;
    size_t offset = 0;
    size_t count = 0;
  };
  // A parked member: where it stopped, and what it would notice changing.
  struct Parked {
    NedoDeformable3D *body = nullptr;
    AABB box;                                            // world bounds where it stopped
    Transform3D node;                                    // its node's transform when parked
    bool baseline = false;                               // `near` taken (the tick after parking)
    std::vector<std::pair<uint64_t, ColliderPose>> near; // colliders near it then (sorted ids)
    std::vector<uint64_t> near_now;                      // colliders near it this tick (sorted)
  };

  [[nodiscard]] bool accepts(const NedoDeformable3D *body) const;
  // The settings (property name and both values) that keep `a` and `b` in different solvers;
  // empty if they match.
  [[nodiscard]] static PackedStringArray settings_mismatch(const NedoDeformable3D *a, const NedoDeformable3D *b);
  // After a tick: warns once per pair when a member touches a body of another group whose settings
  // differ (they pass through each other).
  void warn_about_separate_groups();
  [[nodiscard]] const Placed *placed(const NedoDeformable3D *body) const;
  [[nodiscard]] std::vector<Parked>::const_iterator find_parked(const NedoDeformable3D *body) const {
    return std::find_if(parked_.begin(), parked_.end(), [body](const Parked &p) { return p.body == body; });
  }
  // Per-body sleep (see the top of the file).
  [[nodiscard]] bool parking_enabled() const;
  // How near an awake member may come to a parked body before it is put back.
  [[nodiscard]] float wake_reach(const NedoDeformable3D *member) const;
  // Puts back the parked bodies that are disturbed or that an awake member comes near; true if any.
  bool unpark_disturbed();
  void unpark(size_t index);
  // After a run: each member's quiet time from its largest speed; parks the members quiet long
  // enough that no awake member is near.
  void update_parking(int substeps);
  [[nodiscard]] bool member_disturbed(const NedoDeformable3D *member) const;
  void park(NedoDeformable3D *body);
  [[nodiscard]] nedo::SolverState full_state() const;
  void set_full_state(const nedo::SolverState &state);
  [[nodiscard]] bool merge_models(nedo::ClothModel &out, std::vector<size_t> &offsets) const;
  [[nodiscard]] nedo::PhysicsParams lead_physics() const;
  [[nodiscard]] nedo::SolverConfig group_config() const;
  // Steps unless asleep and undisturbed (then only follows the colliders and nodes).
  void advance(int substeps);
  [[nodiscard]] bool any_member_on_screen() const;
  void freeze();
  // Resumes a frozen group: moves each member rigidly by its node's motion since the freeze (reads
  // back on the GPU), and wakes it (what changed meanwhile went unseen).
  void thaw();
  void run(int substeps);
  // Shifts this tick's member and collider transforms in (the solver's motion interpolates from the
  // last tick's) and gathers the colliders near the group.
  void begin_tick(double seconds);
  // From the lead's motion_frame over the last ticks (`seconds` per tick): the frame's velocity V
  // and acceleration A, and the extra acceleration of the solver this tick, (1 - inertia_scale) A
  // (the body sees inertia_scale of A) plus (1 - d) V / dt (damping, d per substep of dt, relative
  // to the frame: the inertial target moves by dt (d v + (1 - d) V) instead of dt d v).
  void update_motion_frame(double seconds);
  // Whether something near the group changed since the last tick (see is_sleeping).
  [[nodiscard]] bool disturbed() const;
  // After a run: quiet time and falling asleep.
  void update_sleep(int substeps);
  // Recovery (NedoDeformable3D::recover_crossings): every kRecoveryCheck seconds of simulated time,
  // counts each bound member's crossings with its collider's surface and re-places the group when
  // one has stayed crossed for its recover_time.
  void update_recovery(int substeps);
  // Moves the recovery's rest-pose blend on by `seconds` (before the tick's colliders are sampled).
  void advance_recovery_blend(double seconds);
  static constexpr double kRecoveryCheck = 0.25;
  double recovery_clock_ = 0.0; // simulated seconds since the last check
  uint64_t blend_collider_ = 0; // the collider blending from its rest pose after a recovery; 0: none
  double blend_time_ = 0.0;     // its blend's length and how far it has got (simulated seconds)
  double blend_elapsed_ = 0.0;
  void gather_colliders(double f0, double f1);
  // This tick's colliders (once per tick) and the shapes near the group.
  void gather_tick_colliders();
  // World box of the members' simulated vertices (late on the GPU); false if none is known.
  bool member_bounds(AABB &out) const;
  // Hard pins' targets and the attachment springs (compliant pins, grabs) at `fraction` of the tick.
  void update_pin_targets(double fraction);
  // Moves each body attached to a collider that jumped this tick along with it (before stepping).
  void carry_attached();
  // The hard surface attachments' targets of `member` at `fraction` of the tick, into hard_set_ /
  // hard_target_ (per member vertex).
  void hard_targets(const NedoDeformable3D &member, double fraction);
  // Whether a skinned collider `member` is attached to moved this tick (or is gone).
  [[nodiscard]] bool attachments_moved(const NedoDeformable3D *member) const;
  // Starts, polls or finishes the members' grab picks; moves active grabs' targets to this tick.
  void resolve_grabs();

  std::vector<NedoDeformable3D *> members_;
  std::vector<Placed> placed_; // members at the last build, where their vertices are
  std::vector<Parked> parked_;
  std::unordered_map<const NedoDeformable3D *, double> member_quiet_; // seconds quiet (in the solver)
  std::unordered_map<const NedoDeformable3D *, float> member_speed_;  // newest largest speed (m/s)
  uint32_t speed_sequence_ = 0;                                       // GPU speed requests so far
  uint32_t speeds_valid_from_ = 0;                                    // the first request of the current build
  std::vector<uint32_t> speed_words_;
  bool dirty_ = true;
  int64_t builds_ = 0; // solver builds so far (stats: group_builds)
  std::unique_ptr<nedo::ClothSolver> cpu_;
  std::unique_ptr<GpuSimulation> gpu_;
  uint64_t last_tick_frame_ = UINT64_MAX;

  std::vector<nedo::Vec3> pin_targets_;
  nedo::Attachments attachments_;
  std::vector<nedo::Vec3> surface_scratch_; // a skinned collider's surface at a substep
  std::vector<uint8_t> hard_set_;           // hard_targets: per member vertex, attached hard
  std::vector<nedo::Vec3> hard_target_;
  // Colliders of this tick: every matching shape's transform (for the next tick's motion), and the
  // colliders built from the shapes near the group (a mesh shape gives one per connected part).
  struct TickCollider {
    uint64_t shape_id = 0;
    uint64_t owner_id = 0;   // the CollisionObject3D the shape belongs to (contact signals)
    nedo::Collider collider; // shape only; poses are set per substep (dat_body: tick_bodies_ index)
  };
  // Box and polygon shapes, and skinned colliders' parts, whose triangles take part in DAT this tick
  // (colliders_in_dat).
  struct TickBody {
    uint64_t shape_id = 0;
    std::shared_ptr<const nedo::DatMesh> mesh;
    // A skinned collider's part: its DAT key (renewed after a jump, so the copy starts afresh), mesh
    // and motion over the tick.
    uint64_t key = 0;
    std::shared_ptr<const nedo::ColliderMesh> surface;
    std::shared_ptr<const nedo::MeshMotion> motion;
  };
  bool tick_gathered_ = false;
  std::vector<TickCollider> tick_colliders_;
  std::vector<TickBody> tick_bodies_;
  std::vector<nedo::Collider> colliders_;
  std::vector<nedo::DatBody> dat_bodies_;
  std::unordered_map<uint64_t, ColliderPose> collider_previous_;
  // Per skinned collider: how many jumps (reset, missed samples) this group has seen; part of its
  // parts' DAT keys.
  std::unordered_map<uint64_t, uint64_t> skinned_jumps_;
  std::unordered_map<uint64_t, ColliderPose> collider_current_;
  Dictionary stats_;

  bool sleeping_ = false;
  double quiet_time_ = 0.0;             // seconds of simulated time below sleep_speed, undisturbed
  bool woken_ = false;                  // wake() since the last tick: not quiet
  std::vector<uint64_t> near_shapes_;   // the last tick's colliders near the group (sorted ids)
  std::vector<uint64_t> previous_near_; // the tick before's
  nedo::Vec3 acceleration_;             // gravity + external acceleration of the last tick
  nedo::Vec3 previous_acceleration_;

  // The lead's motion_frame: its origin over the last three ticks (newest last), how many of those
  // are known, and the acceleration it adds to the solver this tick (see update_motion_frame).
  uint64_t frame_id_ = 0;
  int frame_samples_ = 0;
  Vector3 frame_origins_[3];
  nedo::Vec3 frame_acceleration_;

  bool on_screen_ = true; // this tick: any member on screen
  bool frozen_ = false;
  std::vector<std::pair<const NedoDeformable3D *, Transform3D>> frozen_from_; // node transform per member

  // Contact signals: after each tick, which colliders each member touches. On the GPU the counts
  // arrive a frame or two late, tagged with the sequence of the tick they belong to.
  void update_contacts();
  void request_gpu_contacts(); // GPU: records the count for this tick (before finish_tick)
  void apply_contacts(const std::vector<uint64_t> &owners, const uint32_t *counts, size_t colliders);
  std::vector<int32_t> member_of_vertex_; // the placed_ index of each vertex of the model
  uint32_t contact_sequence_ = 0;
  std::deque<std::pair<uint32_t, std::vector<uint64_t>>> contact_owners_; // per requested tick
  std::vector<uint32_t> contact_words_;
  std::vector<AABB> member_boxes_; // members' world bounds at the end of the last tick
};

} // namespace godot
