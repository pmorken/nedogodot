// Rigid collider triangles in DAT (upstream: nedo/collision/joint.py BodyDAT and
// solver/joint_body.py JointBody, adapted to rigid colliders).
//
// A collider's triangles are appended to the contact mesh after the simulated vertices, faces and
// edges, so contact detection pairs simulated primitives with collider primitives and DAT truncates
// motion against them exactly as against cloth: no simulated vertex or edge passes through the
// collider's triangles, however thin or fast the collider is. Pairs between two collider primitives
// are never formed.
//
// DAT can only guarantee that if the collider's motion may be truncated too (cloth pinned in front
// of a blade cannot get out of the way). So DAT moves a *copy* of each collider, proposing the
// collider's real pose every iteration; where cloth blocks it, the copy is held back and catches up
// once the cloth moves. Upstream truncates each body vertex separately (the copy deforms); here a
// collider is rigid, so its copy is held back as a whole: every vertex takes the smallest step
// fraction of any of its vertices. Its pose is then the blend lerp(start, target, s) of the matrices,
// where s accumulates the fractions, which reproduces the vertices' straight-line DAT motion exactly
// (it is rigid again once caught up, s = 1). Contact planes are built against the copy's pose.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "colliders.h"
#include "vec3.h"

namespace nedo {

// A collider's triangles in its local space.
struct DatMesh {
  std::vector<Vec3> vertices;
  std::vector<std::array<int32_t, 3>> faces;
  std::vector<std::array<int32_t, 2>> edges; // unique, a < b

  // Fills `edges` from `faces`.
  void build_edges();
  // The 12 triangles of a box centred at the origin.
  static DatMesh box(const Vec3 &half_extents);
  // Several meshes (the parts of one shape) as one.
  static DatMesh concatenate(const std::vector<const ColliderMesh *> &parts);
};

// A collider taking part in DAT for one step.
struct DatBody {
  uint64_t key = 0; // identifies the collider across steps (its copy carries over)
  std::shared_ptr<const DatMesh> mesh;
  RigidTransform start;  // where its copy starts when the collider is new to the solver
  RigidTransform target; // the collider's pose at the end of the step
};

// The DAT copy of a collider inside a solver.
struct DatBodyState {
  uint64_t key = 0;
  std::shared_ptr<const DatMesh> mesh;
  RigidTransform start;  // the copy at the start of the step (a blend if it lagged)
  RigidTransform target; // the collider at the end of the step
  float reached = 1.0F;  // s: the copy is at lerp(start, target, s)
  size_t first_vertex = 0;

  [[nodiscard]] RigidTransform pose() const;
};

// Element-wise blend of two poses (not rigid in general).
RigidTransform lerp_pose(const RigidTransform &a, const RigidTransform &b, float t);
// The nearest rotation-times-uniform-scale pose (Gram-Schmidt on the basis columns, mean scale).
RigidTransform rigid_part(const RigidTransform &pose);

constexpr size_t kMaxLargePrimitives = 64;

// The contact mesh of a solver with DAT colliders: the simulated faces and edges, then each body's.
struct ContactMesh {
  size_t simulated_vertices = 0;
  size_t simulated_faces = 0;
  size_t simulated_edges = 0;
  size_t vertex_count = 0;
  std::vector<std::array<int32_t, 3>> faces;
  std::vector<std::array<int32_t, 2>> edges;
  std::vector<int32_t> query_vertices; // simulated query vertices, then every body vertex
  // Collider faces / edges too large for the detection grid (upstream: wider than 4 x the largest
  // simulated face, or 8 cm); each simulated query tests them directly. At most
  // kMaxLargePrimitives of each (the largest): testing thousands for every simulated vertex would
  // cost more than a coarser grid.
  std::vector<int32_t> large_faces;
  std::vector<int32_t> large_edges;
  std::vector<int32_t> body_of_vertex; // per body vertex (index - simulated_vertices): its body

  // `simulated_queries`: the simulated vertices queried against faces (null: all);
  // `rest` gives the simulated faces' size for the large threshold.
  static ContactMesh build(const std::vector<Vec3> &rest, const std::vector<std::array<int32_t, 3>> &faces,
                           const std::vector<std::array<int32_t, 2>> &edges,
                           const std::vector<int32_t> *simulated_queries, const std::vector<DatBodyState> &bodies);
};

// Upstream's large-primitive threshold for a simulated mesh at rest.
float large_primitive_extent(const std::vector<Vec3> &rest, const std::vector<std::array<int32_t, 3>> &faces);

} // namespace nedo
