// Generated tetrahedral meshes: a Kuhn-split box (upstream examples/scenes.py _cuboid_tets, same
// vertex and tet order) and a ball made by mapping a Kuhn-split cube onto it.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "status.h"
#include "vec3.h"

namespace nedo {

struct TetMesh {
  std::vector<Vec3> vertices;
  std::vector<std::array<int32_t, 4>> tets; // positive volume (det > 0) in rest
};

// nx x ny x nz cubic cells of `cell_size`, six tets per cell, from the origin to
// (nx, ny, nz) * cell_size. Vertex (i, j, k) has index (i * (ny + 1) + j) * (nz + 1) + k.
Status make_tet_box(int nx, int ny, int nz, float cell_size, TetMesh &out);

// Ball of `radius` centred at the origin: a Kuhn-split cube of `resolution`^3 cells (rounded up to
// even), mirrored per octant, mapped shell by shell onto the ball (spherified cube). Every surface
// vertex lies on the sphere; tet volumes stay within a factor of about 1.5 of each other.
Status make_tet_ball(float radius, int resolution, TetMesh &out);

} // namespace nedo
