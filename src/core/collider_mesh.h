// Triangle-mesh colliders (upstream: nedo/collision/body.py contact_point, adapted from Newton):
// the closest point of a mesh to a query point, with the outward normal there, in the mesh's own
// (local) space. Rigid motion is applied by the caller (colliders.h), so the BVH is built once.
//
// The normal follows upstream: the unit vector from the closest point to the query point, flipped
// when the query point is inside; on the surface itself, the face normal. Upstream decides inside
// by ray parity; here the sign comes from the angle-weighted pseudo-normal of the closest feature
// (face, edge or vertex; Baerentzen and Aanaes 2005), which agrees on closed meshes; an open mesh
// (terrain, a single sheet) is solid behind its faces, so points there are pushed out through them.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "status.h"
#include "vec3.h"

namespace nedo {

struct ColliderMesh {
  // Depth-first BVH node: an inner node's left child follows it, its right child is at `index`;
  // a leaf (count > 0) holds faces [index, index + count).
  struct Node {
    Vec3 lo;
    Vec3 hi;
    int32_t index = 0;
    int32_t count = 0;
  };
  static constexpr int kLeafFaces = 4;
  static constexpr int kMaxDepth = 32; // traversal stack size (a median split stays far below)

  std::vector<Vec3> vertices;
  std::vector<std::array<int32_t, 3>> faces;     // in leaf order
  std::vector<Vec3> face_normals;                // unit
  std::vector<std::array<Vec3, 3>> edge_normals; // per face, edge k from corner k to corner k + 1
  std::vector<Vec3> vertex_normals;              // angle-weighted, per vertex
  std::vector<Node> nodes;
  Vec3 lo;
  Vec3 hi;

  // Builds the BVH and pseudo-normals. Fails on no faces, out-of-range indices or a degenerate
  // mesh (every face of zero area).
  static Status build(const std::vector<Vec3> &vertices, const std::vector<std::array<int32_t, 3>> &faces,
                      ColliderMesh &out);
};

// A triangle soup (three corners per triangle, as Godot's ConcavePolygonShape3D stores it): corners
// at the same position are welded, degenerate triangles dropped, and each connected part becomes
// its own mesh (one contact plane per part, as upstream queries body components separately).
Status collider_meshes_from_triangles(const std::vector<Vec3> &corners, std::vector<ColliderMesh> &parts);

// The convex hull of `points` (Godot's ConvexPolygonShape3D stores only points): triangles wound
// outwards over the hull's vertices. Fails when the points are flat (no volume).
Status convex_hull(const std::vector<Vec3> &points, std::vector<Vec3> &vertices,
                   std::vector<std::array<int32_t, 3>> &faces);

template <typename T> struct MeshClosest {
  Vec3T<T> point;  // closest point on the mesh
  Vec3T<T> normal; // outward unit normal there (see the file comment)
  int32_t face = -1;
};

// Closest point of `mesh` to `q` (both local). Float for the solver, double for GPU references.
template <typename T> MeshClosest<T> closest_on_mesh(const ColliderMesh &mesh, const Vec3T<T> &q);

// Every face tested, no BVH (for tests).
template <typename T> MeshClosest<T> closest_on_mesh_brute_force(const ColliderMesh &mesh, const Vec3T<T> &q);

} // namespace nedo
