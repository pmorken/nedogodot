// Contact detection on the GPU: spatial hashes and VT / EE pair rows for a cloth, the GPU
// counterpart of a ContactSnapshot's pairs (src/core/contact_detection).
//
// Pairs are stored as CSR rows: VT row v lists faces near vertex v; EE row e lists edges e2 > e near
// edge e. Each row is filled by one thread and sorted, so flattening the rows reproduces the CPU's
// pair order exactly. Rows live in fixed-capacity arrays; when a detection finds more pairs than fit,
// status reports overflow (the caller must enlarge the capacity and detect again).
#pragma once

#include <cstdint>

#include "cloth_buffers.h"
#include "cloth_model.h"
#include "contact_detection.h"
#include "gpu_device.h"

namespace nedo::gpu {

struct ContactBuffers {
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

  // Topological exclusions (ContactFilter::Rows).
  Buffer filter_vt_offsets;
  Buffer filter_vt_faces;
  Buffer filter_ee_offsets;
  Buffer filter_ee_others;

  // Per detection.
  Buffer extents;     // uint[2]: float bits of the largest face / edge extent
  Buffer face_bounds; // vec3[2F]: lo, hi
  Buffer edge_bounds; // vec3[2E]
  Buffer face_bucket_count;
  Buffer face_bucket_offsets;
  Buffer face_bucket_cursor;
  Buffer face_items;
  Buffer edge_bucket_count;
  Buffer edge_bucket_offsets;
  Buffer edge_bucket_cursor;
  Buffer edge_items;

  // The pair rows (the snapshot's pairs).
  Buffer vt_count;   // uint[N]
  Buffer vt_offsets; // uint[N + 1]; vt_offsets[N] = VT pair total
  Buffer vt_faces;   // int[vt_capacity]
  Buffer vt_owner;   // int[vt_capacity]: the vertex of each pair
  Buffer ee_count;   // uint[E]
  Buffer ee_offsets; // uint[E + 1]
  Buffer ee_others;  // int[ee_capacity]: second edge of each pair
  Buffer ee_owner;   // int[ee_capacity]: first edge of each pair
  Buffer status;     // uint[4]: [VT overflow, EE overflow, unused, unused]

  // `filter` may be null (no topological exclusion). Capacities are pairs per vertex / per edge on
  // average (total capacity = per_owner * owners).
  static ContactBuffers create(Device &device, const ClothModel &model, const ContactFilter *filter, float radius,
                               float edge_epsilon, uint32_t pairs_per_owner = 32);

  // Reads the pair rows back (stalls); `overflow` is set when a detection overflowed.
  [[nodiscard]] ContactPairs download_pairs(bool *overflow = nullptr) const;
  // Writes CPU pairs (sorted as detect_contacts produces them) into the rows. Returns false if they
  // exceed the capacity.
  bool upload_pairs(const ContactPairs &pairs);
};

// Detects the contact pairs at positions `x` (vec3[N]) into `contacts` (GPU detect_contacts).
bool detect_contacts(Device &device, Commands &commands, const ClothBuffers &cloth, ContactBuffers &contacts,
                     const Buffer &x, godot::String &error);

} // namespace nedo::gpu
