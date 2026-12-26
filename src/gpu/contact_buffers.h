// Contact detection on the GPU: spatial hashes and VT / EE pair rows for a cloth, the GPU
// counterpart of a ContactSnapshot's pairs (src/core/contact_detection).
//
// Pairs are stored as CSR rows: VT row v lists faces near vertex v; EE row e lists edges e2 > e near
// edge e. Each row is filled by one thread and sorted, so flattening the rows reproduces the CPU's
// pair order exactly. Rows live in fixed-capacity arrays; when a detection finds more pairs than fit,
// status reports overflow (the caller must enlarge the capacity and detect again).
#pragma once

#include <cstdint>
#include <vector>

#include "cloth_buffers.h"
#include "cloth_model.h"
#include "contact_detection.h"
#include "dat_bodies.h"
#include "gpu_device.h"

namespace nedo::gpu {

struct ContactBuffers {
  // Rows of up to this many pairs are kept, sorted, by the counting pass for the filling pass
  // (SCRATCH_WIDTH in contact_pairs.glsl); longer rows are found again.
  static constexpr uint32_t kScratchWidth = 128;

  uint32_t vertex_count = 0;
  uint32_t face_count = 0;
  uint32_t edge_count = 0;
  uint32_t face_table = 0; // hash table sizes (powers of two)
  uint32_t edge_table = 0;
  uint32_t vt_capacity = 0;
  uint32_t ee_capacity = 0;
  float radius = 0.02F;
  float edge_epsilon = 1e-5F;
  bool use_filter = false;
  bool use_query = false; // VT rows only for query_mask vertices
  // Collider triangles in DAT (a ContactMesh): primitives at or past these counts are colliders'.
  uint32_t simulated_vertices = 0;
  uint32_t simulated_faces = 0;
  uint32_t simulated_edges = 0;
  uint32_t large_face_count = 0;
  uint32_t large_edge_count = 0;
  Buffer large_mask;  // uint[F + E]: 1 for faces, then edges, kept out of the grids
  Buffer large_faces; // int[]: those faces (simulated vertices test them directly)
  Buffer large_edges; // int[]: those edges

  // Topological exclusions (ContactFilter::Rows).
  Buffer filter_vt_offsets;
  Buffer filter_vt_faces;
  Buffer filter_ee_offsets;
  Buffer filter_ee_others;
  Buffer query_mask; // uint[N]: 1 for vertices queried against faces (use_query)

  // Per detection.
  Buffer extents;     // uint[4]: float bits of the largest simulated face, edge, collider face, edge extent
  Buffer face_bounds; // vec3[2F]: lo, hi
  Buffer edge_bounds; // vec3[2E]
  Buffer face_bucket_count;
  Buffer face_bucket_offsets;
  Buffer face_bucket_cursor;
  Buffer face_items;       // int[simulated faces + 64 x collider faces]: a spanning face fills several
  Buffer face_slot_bounds; // vec3[2F]: face bounds in bucket order
  Buffer edge_bucket_count;
  Buffer edge_bucket_offsets;
  Buffer edge_bucket_cursor;
  Buffer edge_items;
  Buffer edge_slot_bounds; // vec3[2E]

  Buffer reference; // vec3[N]: positions the pairs were detected at (DAT's motion budget centre)

  // The pair rows (the snapshot's pairs).
  Buffer vt_count;   // uint[N]
  Buffer vt_offsets; // uint[N + 1]; vt_offsets[N] = VT pair total
  Buffer vt_faces;   // int[vt_capacity]
  Buffer vt_owner;   // int[vt_capacity]: the vertex of each pair
  Buffer ee_count;   // uint[E]
  Buffer ee_offsets; // uint[E + 1]
  Buffer ee_others;  // int[ee_capacity]: second edge of each pair
  Buffer ee_owner;   // int[ee_capacity]: first edge of each pair
  Buffer vt_scratch; // int[N * kScratchWidth]
  Buffer ee_scratch; // int[E * kScratchWidth]
  Buffer status;     // uint[4]: [VT overflow, EE overflow, unused, unused]

  // Contact forces: pair P (VT row index, or vt_capacity + EE row index) writes its corner c to
  // contact_slots[4P + c]; the incidence index lists each vertex's slots in pair order.
  Buffer inc_count;     // uint[N]
  Buffer inc_offsets;   // uint[N + 1]
  Buffer inc_cursor;    // uint[N]
  Buffer inc_slots;     // uint[4 * (vt_capacity + ee_capacity)]
  Buffer contact_slots; // vec3[4 * (vt_capacity + ee_capacity)]
  Buffer contact_sum;   // vec3[N]: each vertex's contact slots summed (contact_gather)

  // `filter` may be null (no topological exclusion). Capacities are pairs per vertex / per edge on
  // average (total capacity = per_owner * owners). Snapshots at the default 2 cm query radius hold
  // about 100 pairs per vertex where cloth lies on itself; each pair of capacity costs 72 bytes.
  // `query_vertices` (DetectionInput::query_vertices) may be null: every vertex is queried.
  // With `contact_mesh` (collider triangles in DAT) the pairs are over that mesh instead of the
  // model's, and its query vertices replace `query_vertices`.
  static ContactBuffers create(Device &device, const ClothModel &model, const ContactFilter *filter, float radius,
                               float edge_epsilon, uint32_t pairs_per_owner = 64,
                               const std::vector<int32_t> *query_vertices = nullptr,
                               const ContactMesh *contact_mesh = nullptr);

  // Reads the pair rows back (stalls); `overflow` is set when a detection overflowed.
  [[nodiscard]] ContactPairs download_pairs(bool *overflow = nullptr) const;
  // Writes a CPU snapshot (pairs sorted as detect_contacts produces them, and the positions they
  // were detected at) into the rows. Returns false if the pairs exceed the capacity. Follow with
  // build_contact_incidence before computing contact forces.
  bool upload_pairs(const ContactPairs &pairs, const std::vector<Vec3> &reference);
};

// Rebuilds the incidence index from the pair rows (after upload_pairs; detect_contacts does it).
bool build_contact_incidence(Device &device, Commands &commands, const ClothBuffers &cloth, ContactBuffers &contacts,
                             godot::String &error);

// Detects the contact pairs at positions `x` (vec3[N]) into `contacts` (GPU detect_contacts), and
// builds their incidence index.
bool detect_contacts(Device &device, Commands &commands, const ClothBuffers &cloth, ContactBuffers &contacts,
                     const Buffer &x, godot::String &error);

} // namespace nedo::gpu
