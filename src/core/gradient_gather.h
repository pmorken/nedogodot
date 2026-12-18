// Deterministic accumulation of per-element gradients, as the GPU does it.
//
// The GPU computes each triangle's, hinge's and tet's corner gradients in parallel into a slot
// array (faces first, 3 slots each; then hinges, 4 slots each; then tets, 4 slots each; then
// stitches, 3 slots each), then each vertex sums its slots in a fixed order through a CSR index. No
// float atomics are needed, the result is deterministic, and the order matches the CPU's
// cloth_gradient (faces, hinges, tets, stitches, each in order), so the CPU mirror below reproduces
// cloth_gradient's elastic terms bit for bit.
// Volumetric models have no stretching: their face slots stay zero (adding them changes nothing),
// and the render normals still find each vertex's faces through them.
#pragma once

#include <cstdint>
#include <vector>

#include "cloth_model.h"
#include "vec3.h"

namespace nedo {

struct GradientGather {
  std::vector<int32_t> offsets; // vertex_count + 1: slots of vertex v are slots[offsets[v] .. offsets[v+1])
  std::vector<int32_t> slots;   // indices into the element slot array, ascending per vertex
  size_t face_slots = 0;        // 3 * faces; hinge slots start here
  size_t tet_slots = 0;         // 3 * faces + 4 * hinges; tet slots start here
  size_t stitch_slots = 0;      // tet_slots + 4 * tets; stitch slots start here
  size_t slot_count = 0;        // 3 * faces + 4 * hinges + 4 * tets + 3 * stitches
};

GradientGather build_gradient_gather(const ClothModel &model);

// CPU mirror of the GPU stretching, bending, tet and stitch kernels: corner gradients in slot layout.
void element_gradients(const ClothModel &model, const std::vector<Vec3> &x, std::vector<Vec3> &slots);

// gradient[v] += sum of its slots, in slot order.
void gather_gradients(const GradientGather &gather, const std::vector<Vec3> &slots, std::vector<Vec3> &gradient);

} // namespace nedo
