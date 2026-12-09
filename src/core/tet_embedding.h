// Embedding a render mesh in a tet mesh: each render point follows the four corners of the tet it
// lies in, with fixed barycentric weights. Normals and tangents follow the local deformation
// gradient (a volume-weighted mean per tet-mesh vertex, interpolated with the same weights), so
// they stay smooth across tets and the source mesh's own normals, including hard edges, are kept.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "cloth_model.h"
#include "status.h"
#include "tet_meshes.h"
#include "vec3.h"

namespace nedo {

struct TetEmbedding {
  std::vector<std::array<int32_t, 4>> vertices; // tet-mesh vertices of each point's tet
  std::vector<std::array<float, 4>> weights;    // barycentric weights (sum 1)
  size_t outside = 0;                           // points outside every tet (weights extrapolate)
};

// Deformation gradient as its three columns.
using Mat3Columns = std::array<Vec3, 3>;

// Pulls the boundary vertices of `mesh` (e.g. voxels from make_tet_voxels) towards the nearest
// point of the triangle surface, so the tets' boundary follows the surface instead of sticking out
// by up to a cell. Over a few passes, each vertex moves the whole remaining way, or 3/4, 1/2 or
// 1/4 of it, whichever first keeps every tet around it above `min_volume_ratio` of its voxel
// volume. Returns how many vertices moved. Surface points may then lie slightly outside the tets (convex parts);
// embed_points extrapolates for them.
size_t fit_to_surface(TetMesh &mesh, const std::vector<Vec3> &positions,
                      const std::vector<std::array<int32_t, 3>> &triangles, float min_volume_ratio = 0.25F);

// Embeds `points` (same space as `mesh`) in the tets of `mesh`. A point inside several tets (on a
// shared face) takes the one it is deepest in; a point outside every tet takes the nearest one by
// face-plane distance, with extrapolated (partly negative) weights.
Status embed_points(const TetMesh &mesh, const std::vector<Vec3> &points, TetEmbedding &out);

// Volume-weighted mean deformation gradient of the tets around each vertex of `model` at
// positions `x` (rest -> x); identity at rest.
void vertex_deformation(const ClothModel &model, const std::vector<Vec3> &x, std::vector<Mat3Columns> &out);

// Places embedded points: position = sum of weights * x. With `vertex_f` (from
// vertex_deformation), `rest_normals` and `rest_tangents` (same frame as the rest of `model`; may
// be empty) are deformed too: normals by the cofactor of F (F^-T up to scale), tangents by F; both
// normalised.
void skin_points(const TetEmbedding &embedding, const std::vector<Vec3> &x, const std::vector<Mat3Columns> &vertex_f,
                 const std::vector<Vec3> &rest_normals, const std::vector<Vec3> &rest_tangents,
                 std::vector<Vec3> &positions, std::vector<Vec3> &normals, std::vector<Vec3> &tangents);

} // namespace nedo
