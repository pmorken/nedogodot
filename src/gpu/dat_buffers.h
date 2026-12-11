// DAT (divide and truncate) on the GPU: GPU counterpart of nedo::Dat::project (src/core/dat.h),
// using the pair rows and snapshot reference of a ContactBuffers.
#pragma once

#include <cstdint>

#include "cloth_buffers.h"
#include "contact_buffers.h"
#include "dat.h"
#include "gpu_device.h"

namespace nedo::gpu {

struct DatBuffers {
  uint32_t vertex_count = 0;
  Buffer displacement;  // vec3[N]
  Buffer vertex_bounds; // vec3[2N]: swept lo, hi
  Buffer face_bounds;   // vec3[2F]
  Buffer edge_bounds;   // vec3[2E]
  Buffer fractions;     // uint[N]: step fraction as float bits
  Buffer steps;         // uint[N]: fraction of the step finally taken (Dat::steps), float bits
  Buffer result;        // uint[4]: [needs_refresh, truncated_vertices, unused, unused]

  static DatBuffers create(Device &device, const ClothModel &model);
  // Reads the result of the last projection (stalls).
  [[nodiscard]] DatResult read_result() const;
};

// Projects `proposed` from `current` (both vec3[N]) into `out` (may not alias `current`), against the
// pairs and reference in `contacts`. The caller adds a barrier before reading `out` or `dat.result`.
// Only vertices below `refresh_count` decide whether the snapshot needs refreshing (Dat::project).
bool dat_project(Device &device, Commands &commands, const ClothBuffers &cloth, const ContactBuffers &contacts,
                 DatBuffers &dat, const DatParams &params, const Buffer &proposed, const Buffer &current,
                 const Buffer &out, godot::String &error, uint32_t refresh_count = UINT32_MAX);

} // namespace nedo::gpu
