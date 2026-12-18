// Proximity contact detection between cloth primitives
// (upstream: nedo/collision/hash.py, hash_kernels.py, topology.py contact_filter_keys).
//
// A contact snapshot holds every
//   - vertex-triangle (VT) pair (v, f) with v not in f and dist(v, f) < radius, and every
//   - edge-edge (EE) pair (e1 < e2) sharing no vertex with segment distance < radius,
// excluding pairs that are topologically close (within `rings` rings), as upstream.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "parallel.h"
#include "vec3.h"

namespace nedo {

struct ContactPairs {
  std::vector<int32_t> vt_vertex;
  std::vector<int32_t> vt_face;
  std::vector<int32_t> ee_a; // ee_a[i] < ee_b[i]
  std::vector<int32_t> ee_b;

  [[nodiscard]] size_t vt_count() const { return vt_vertex.size(); }
  [[nodiscard]] size_t ee_count() const { return ee_a.size(); }
  void clear();
};

// Topologically excluded pairs, as sorted keys: VT key = v * face_count + f,
// EE key = e1 * edge_count + e2 with e1 < e2.
struct ContactFilter {
  size_t face_count = 0;
  size_t edge_count = 0;
  std::vector<int64_t> vt_keys;
  std::vector<int64_t> ee_keys;

  [[nodiscard]] bool excludes_vt(int32_t vertex, int32_t face) const;
  [[nodiscard]] bool excludes_ee(int32_t e1, int32_t e2) const; // any order

  // The same exclusions as sorted rows (for the GPU, which avoids 64-bit keys): faces excluded for
  // vertex v are vt_faces[vt_offsets[v] .. vt_offsets[v+1]); edges e2 > e excluded for edge e are
  // ee_others[ee_offsets[e] .. ee_offsets[e+1]). Both ascending.
  struct Rows {
    std::vector<int32_t> vt_offsets;
    std::vector<int32_t> vt_faces;
    std::vector<int32_t> ee_offsets;
    std::vector<int32_t> ee_others;
  };
  [[nodiscard]] Rows rows(size_t vertex_count) const;

  // Adds every pair in `pairs` to the exclusions (upstream SurfaceDetector._add_rest_exclusions).
  void exclude(const ContactPairs &pairs);

  // rings = 1 excludes only pairs sharing a vertex; rings = 2 also excludes 1-ring neighbours, etc.
  // With stitches (ClothModel::stitches and their ratios; upstream stitch_contact_filter_keys)
  // vertices stitched end to end (ratio 0 or 1) count as one, and a vertex stitched inside an
  // edge counts as a vertex of that edge and of its faces, so a seam is not a contact.
  static ContactFilter build(const std::vector<std::array<int32_t, 3>> &faces,
                             const std::vector<std::array<int32_t, 2>> &edges, size_t vertex_count, int rings,
                             const std::vector<std::array<int32_t, 3>> *stitches = nullptr,
                             const std::vector<float> *ratios = nullptr);
};

struct DetectionInput {
  const std::vector<Vec3> *positions = nullptr;
  const std::vector<std::array<int32_t, 3>> *faces = nullptr;
  const std::vector<std::array<int32_t, 2>> *edges = nullptr;
  const ContactFilter *filter = nullptr; // optional
  // Vertices queried against faces (VT); null queries every vertex. Volumetric models query only
  // their surface vertices (upstream SurfaceDetector).
  const std::vector<int32_t> *query_vertices = nullptr;
  float radius = 0.02F;
  float edge_epsilon = 1e-5F; // squared-length threshold for degenerate edges
  // Collider triangles appended for DAT (dat_bodies.h): vertices, faces and edges at or past these
  // counts belong to colliders. Pairs of two collider primitives are skipped, and the filter is
  // consulted only for pairs of simulated primitives.
  size_t simulated_vertices = SIZE_MAX;
  size_t simulated_faces = SIZE_MAX;
  size_t simulated_edges = SIZE_MAX;
  // Collider faces / edges kept out of the grid (too large for it): every simulated query vertex /
  // edge tests them directly. Optional.
  const std::vector<int32_t> *large_faces = nullptr;
  const std::vector<int32_t> *large_edges = nullptr;
};

// Spatial-hash detection. Output pairs are sorted (VT by vertex then face; EE by a then b).
void detect_contacts(const DetectionInput &input, ContactPairs &out, const Parallel &parallel = Parallel());

// O(n^2) reference used by tests.
void detect_contacts_brute_force(const DetectionInput &input, ContactPairs &out);

// Counts (edge, triangle) pairs that cross strictly (sharing no vertex): touching or grazing
// within float precision is not counted. Zero means intersection-free. With `filter` (a stitched
// model's, ContactFilter::build with its stitches and 1 ring) an edge and a triangle also count as
// sharing a vertex when the filter excludes the edge with one of the triangle's: stitched
// vertices count as one, so a closed seam is not an intersection. `edges` must then be sorted.
size_t count_intersections(const std::vector<Vec3> &positions, const std::vector<std::array<int32_t, 3>> &faces,
                           const std::vector<std::array<int32_t, 2>> &edges, const ContactFilter *filter = nullptr);

// Counts strict crossings (as count_intersections) between two meshes: edges of `a` through faces
// of `b` and edges of `b` through faces of `a`. For checking that a collider is clear of cloth.
size_t count_crossings(const std::vector<Vec3> &a, const std::vector<std::array<int32_t, 3>> &a_faces,
                       const std::vector<std::array<int32_t, 2>> &a_edges, const std::vector<Vec3> &b,
                       const std::vector<std::array<int32_t, 3>> &b_faces,
                       const std::vector<std::array<int32_t, 2>> &b_edges);

} // namespace nedo
