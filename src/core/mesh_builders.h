// Procedural cloth meshes for benchmarks, diagnostics and GPU checks.
#pragma once

#include "cloth_model.h"
#include "status.h"

namespace nedo {

// Flat grid in the XZ plane (y = 0) with n x n vertices spanning `size` metres, two triangles per cell.
Status make_grid_cloth(int n, float size, const ClothMaterial &material, ClothModel &out);

} // namespace nedo
