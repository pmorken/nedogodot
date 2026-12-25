// Rigid colliders (plane, sphere, capsule, box, triangle mesh) producing per-vertex contact planes,
// the same representation upstream derives from body meshes (nedo/collision/body.py contact_point):
// for each vertex, the closest surface point at the collider's *current* pose, the outward
// normal there, and that surface point's motion over the step (for friction).
#pragma once

#include <array>
#include <memory>
#include <vector>

#include "cloth_energy.h"
#include "collider_mesh.h"
#include "vec3.h"

namespace nedo {

// Rotation (orthonormal columns) times uniform scale, plus translation.
struct RigidTransform {
  std::array<Vec3, 3> basis = {Vec3{1, 0, 0}, Vec3{0, 1, 0}, Vec3{0, 0, 1}}; // columns
  Vec3 origin;

  [[nodiscard]] Vec3 apply(const Vec3 &p) const { return basis[0] * p.x + basis[1] * p.y + basis[2] * p.z + origin; }
  [[nodiscard]] Vec3 apply_vector(const Vec3 &v) const { return basis[0] * v.x + basis[1] * v.y + basis[2] * v.z; }
  // Inverse for an orthogonal basis with uniform scale.
  [[nodiscard]] Vec3 inverse_apply(const Vec3 &p) const;
  [[nodiscard]] float scale() const { return length(basis[0]); }
};

enum class ColliderShape : int { Plane = 0, Sphere = 1, Capsule = 2, Box = 3, Mesh = 4 };

struct Collider {
  ColliderShape shape = ColliderShape::Sphere;
  float radius = 0.5F;                 // sphere, capsule (local units)
  float half_height = 0.5F;            // capsule: half length of the core segment along local Y (excluding caps)
  Vec3 half_extents{0.5F, 0.5F, 0.5F}; // box
  Vec3 plane_normal{0, 1, 0};          // plane: {x : dot(n, x) = d} in local space, solid below
  float plane_d = 0.0F;
  std::shared_ptr<const ColliderMesh> mesh; // Mesh (local space; one connected part)
  // Mesh: set when the mesh deforms (a skinned mesh). Its vertices move from motion->from to
  // motion->to over the tick, and this step covers fractions [motion_start, motion_end] of it (a
  // substep); `mesh` then gives only the faces, topology and BVH layout. The poses still apply on
  // top (the motion is in local space). In DAT (dat_body >= 0) the planes follow the DAT copy.
  std::shared_ptr<const MeshMotion> motion;
  float motion_start = 0.0F;
  float motion_end = 1.0F;
  // Mesh: a vertex farther than this (world units) outside the mesh's bounds skips the closest-point
  // search and gets a plane 1e8 below it, which exerts no force (upstream cull_radius). 0 searches
  // for every vertex.
  float cull_distance = 0.0F;
  float margin = 0.0F;     // world-space offset of the surface along its normal (inflates the shape)
  RigidTransform previous; // pose at the start of the step
  RigidTransform current;  // pose at the end of the step
  // Index into StepControl::dat_bodies of this collider's triangles in DAT, or -1. The solver then
  // builds its contact planes against the DAT copy's pose (held back where cloth blocks it). A mesh
  // in DAT then pushes every vertex out along the line from its closest point, never in: DAT keeps
  // the cloth outside the copy, and the inside test (the closest feature's pseudo-normal) errs where
  // a skinned surface folds (a neck bent forward called a collar 16 cm off it 16 cm deep inside,
  // and the cubic force blew the cloth up; PLAN, Phase 9 chunk 2).
  int dat_body = -1;
};

struct SurfaceHit {
  Vec3 point;  // closest surface point (world)
  Vec3 normal; // outward unit normal (world)
  float signed_distance = 0.0F;
};

// Closest point / outward normal / signed distance of a world point against a collider at `pose`.
SurfaceHit closest_surface(const Collider &collider, const RigidTransform &pose, const Vec3 &x);

// Whether `collider` (at its current pose) comes within `margin` of the box [lo, hi]; planes are
// unbounded and always do. For dropping far colliders before a step.
bool collider_near(const Collider &collider, const Vec3 &lo, const Vec3 &hi, float margin);

// Fills one contact plane per (vertex, collider): out.shapes = colliders.size().
void build_body_planes(const std::vector<Collider> &colliders, const std::vector<Vec3> &positions, BodyPlanes &out);

// The same computation in double precision (BodyPlanes layout), the reference for GPU checks.
struct BodyPlanesReference {
  std::vector<Vec3d> points;
  std::vector<Vec3d> displacement;
  std::vector<Vec3d> normals;
};
void build_body_planes_reference(const std::vector<Collider> &colliders, const std::vector<Vec3> &positions,
                                 BodyPlanesReference &out);

} // namespace nedo
