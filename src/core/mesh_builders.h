// Procedural cloth meshes for benchmarks, diagnostics and GPU checks.
#pragma once

#include "cloth_model.h"
#include "status.h"

namespace nedo {

// Flat grid in the XZ plane (y = 0) with n x n vertices spanning `size` metres, two triangles per cell.
Status make_grid_cloth(int n, float size, const ClothMaterial &material, ClothModel &out);

// `layers` copies of an n x n grid (size metres, in XZ) stacked `spacing` apart in y, each vertex
// jittered vertically by up to `jitter` (deterministic from `seed`). Intersection-free when
// jitter < spacing / 2. One model with disconnected layers: dense VT / EE contacts for tests.
Status make_layered_cloth(int n, float size, int layers, float spacing, float jitter, unsigned seed,
                          const ClothMaterial &material, ClothModel &out);

} // namespace nedo
