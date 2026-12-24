// NedoSkinnedCollider3D: a collider that follows a skinned MeshInstance3D (a character's body, or a
// lower-resolution proxy skinned to the same skeleton). Godot has no skinned collision shape, so
// this node is found like the CollisionShape3Ds are: by its collision_layer against each body's
// collision_mask.
//
// Godot skins in its renderer and that result cannot be read back, so the node skins its own copy
// (linear blend skinning on the CPU, from the Skeleton3D's bone poses and the Skin's bind poses)
// when a body steps and the pose changed since the last time (a sample; bodies sharing the
// collider share it). The cloth sees each connected part of the mesh as a mesh collider whose
// vertices move from the sample its body saw at the last tick to the current one, interpolated per
// vertex over the substeps. Vertices at the same position (UV and normal seams) are welded.
//
// The pose is read when a body steps, so animations should run in the physics process
// (AnimationMixer.callback_mode_process = Physics); otherwise the collider is a tick behind or
// ahead of what is drawn. reset() (teleports, animation cuts) makes the next tick start from the
// new pose instead of sweeping the cloth across the jump; so does a body that missed a sample (two
// pose changes between its ticks).
// Triangles whose corners mostly follow excluded_bones (or their children) are left out of contact,
// such as the hands (upstream's exclude_hand_contact). Leaving a part out opens the surface where it
// joined (the forearm at the wrist): cloth that reaches the inside of an open part is pushed by
// contact planes it is deep behind, with a force growing as the square of the depth, and the solver
// blows up (PLAN, Phase 7 chunk 2). Leave out only parts that cloth cannot reach, or whose
// neighbours stay closed. A lower-resolution proxy (the mesh_instance a hidden MeshInstance3D skinned
// to the same skeleton) is cheaper: its contact planes cost per triangle; it too must be closed
// wherever cloth can reach (NedoCharacter's replaces each hand by a convex hull per bone).
//
// Each part is in DAT like a rigid collider (its copy truncated per vertex), so a fast limb cannot
// pass through cloth; where cloth is pinched between two parts the copies are held back.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include <godot_cpp/classes/mesh.hpp>
#include <godot_cpp/classes/node3d.hpp>
#include <godot_cpp/classes/skin.hpp>
#include <godot_cpp/variant/node_path.hpp>
#include <godot_cpp/variant/packed_int32_array.hpp>
#include <godot_cpp/variant/packed_string_array.hpp>
#include <godot_cpp/variant/packed_vector3_array.hpp>

#include "collider_mesh.h"
#include "dat_bodies.h"
#include "skinning.h"

namespace godot {

class MeshInstance3D;
class Skeleton3D;

class NedoSkinnedCollider3D : public Node3D {
  GDCLASS(NedoSkinnedCollider3D, Node3D)

public:
  // One connected part of the collider at this tick.
  struct Part {
    std::shared_ptr<const nedo::ColliderMesh> mesh;
    std::shared_ptr<const nedo::MeshMotion> motion;
    std::shared_ptr<const nedo::DatMesh> dat; // its triangles for DAT (the mesh's vertices and faces)
  };

  NedoSkinnedCollider3D() = default;
  ~NedoSkinnedCollider3D() override = default;

  void set_mesh_instance(const NodePath &path);
  [[nodiscard]] NodePath get_mesh_instance() const { return mesh_instance_path_; }
  void set_collision_layer(uint32_t layer) { collision_layer_ = layer; }
  [[nodiscard]] uint32_t get_collision_layer() const { return collision_layer_; }
  void set_margin(float margin) { margin_ = margin; }
  [[nodiscard]] float get_margin() const { return margin_; }
  void set_excluded_bones(const PackedStringArray &bones);
  [[nodiscard]] PackedStringArray get_excluded_bones() const { return excluded_bones_; }
  void set_enabled(bool enabled) { enabled_ = enabled; }
  [[nodiscard]] bool is_enabled() const { return enabled_; }

  // The next tick starts from the pose of that tick: the collider jumps there without dragging
  // cloth along.
  void reset();
  // For recovery (BodyGroup): the collider's pose blended in bone space from the skeleton's rest
  // pose (0) to its live pose (1, the default). begin_rest_blend() jumps to the rest pose (as
  // reset()); set_rest_blend() moves it on (continuously: no jump).
  void begin_rest_blend();
  void set_rest_blend(float live);
  [[nodiscard]] float get_rest_blend() const { return rest_blend_; }
  // World positions of the collider's (welded) vertices at the current pose, and its triangles (three
  // indices each, wound counter-clockwise seen from outside), every part together.
  [[nodiscard]] PackedVector3Array get_skinned_vertices();
  [[nodiscard]] PackedInt32Array get_triangles();
  [[nodiscard]] int64_t get_part_count();
  // Why the collider is not working ("" when it is).
  [[nodiscard]] String get_error();

  PackedStringArray _get_configuration_warnings() const override;

  // For BodyGroup: the current sample (skins if the pose changed), and its number, which changes
  // whenever the collider moves (or resets, or is rebuilt), not while it stands still; 0 when
  // broken. A disabled collider still samples (surface attachments follow it).
  uint64_t sample();
  // The parts moving from sample `seen` (the one a body saw at its last tick) to the current one:
  // still at the current pose when `seen` is not the sample just before (a jump, a first tick).
  // Call sample() first. Empty when disabled or broken.
  const std::vector<Part> &tick_parts(uint64_t seen);
  // For surface attachments (C++): the welded vertices (world) at fraction `t` of the motion a body
  // sees from sample `seen` (as tick_parts: from the sample before to the current one, or still at
  // the current one), into `out`, also while disabled. False when broken or not sampled. Call
  // sample() first.
  bool surface_at(uint64_t seen, float t, std::vector<nedo::Vec3> &out) const;
  // The welded triangles (excluded bones left out; counter-clockwise seen from outside), or null.
  [[nodiscard]] const std::vector<std::array<int32_t, 3>> *surface_faces() const;
  // Changes whenever the welded mesh is rebuilt (bindings to it are then stale); 0 when broken.
  [[nodiscard]] uint64_t surface_generation() const { return source_ ? generation_ : 0; }

protected:
  static void _bind_methods();
  void _notification(int what);

private:
  struct Source {
    std::vector<nedo::Vec3> rest; // welded vertices, mesh space
    nedo::SkinWeights weights;    // per welded vertex, bind indices
    std::vector<std::array<int32_t, 3>> triangles;
    std::vector<int32_t> bind_bones; // skeleton bone of each bind
    std::vector<Transform3D> bind_poses;
    struct PartSource {
      std::vector<int32_t> vertices; // welded ids, in the part's order
      std::shared_ptr<const nedo::ColliderMesh> mesh;
      std::shared_ptr<const nedo::DatMesh> dat;
    };
    std::vector<PartSource> parts;
  };

  [[nodiscard]] MeshInstance3D *mesh_instance_node() const;
  [[nodiscard]] Skeleton3D *skeleton_node() const;
  // Rebuilds the source when the mesh, skin, skeleton or settings changed; false if broken.
  bool ensure_source();
  bool build_source(MeshInstance3D *instance, Skeleton3D *skeleton);
  void fail(const String &message);
  void build_parts(std::vector<Part> &out, const std::vector<nedo::Vec3> &from) const;

  NodePath mesh_instance_path_;
  uint32_t collision_layer_ = 1;
  float margin_ = 0.0F;
  PackedStringArray excluded_bones_;
  bool enabled_ = true;

  // What the source was built from.
  bool dirty_ = true;
  uint64_t built_instance_ = 0;
  uint64_t built_mesh_ = 0;
  uint64_t built_skin_ = 0;
  uint64_t built_skeleton_ = 0;
  int64_t built_bones_ = -1;
  Ref<Skin> rest_skin_; // when the instance has no Skin: the skeleton's rest, as Godot uses
  std::unique_ptr<Source> source_;
  uint64_t generation_ = 0; // counts rebuilds of source_
  String error_;
  String warned_;

  // Samples: numbered from 2, skipping one after a jump (so that no body sees it as a step).
  bool sampled_ = false;
  bool reset_ = false;
  float rest_blend_ = 1.0F;              // 1: the live pose; below: blended from the rest pose
  std::vector<Transform3D> blend_poses_; // scratch: each skeleton bone's blended pose (skeleton space)
  std::vector<uint8_t> blend_done_;
  uint64_t sample_ = 0;
  std::vector<nedo::Affine> bones_; // world matrix per bind, this sample
  std::vector<nedo::Vec3> current_; // welded world positions, this sample
  std::vector<nedo::Vec3> last_;    // the sample before (sample_ - 1)
  std::vector<Part> moving_;        // last_ to current_, built when first asked for
  std::vector<Part> still_;         // current_ to current_, built when first asked for
};

} // namespace godot
