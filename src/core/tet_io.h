// Readers for tetrahedral mesh files: TetGen (.node + .ele) and Gmsh (.msh, ASCII formats 2.2 and
// 4.1). Both keep only the corner nodes of higher-order tets, drop vertices used by no tet, and
// orient every tet to positive volume (TetGen and Gmsh disagree on the corner order).
#pragma once

#include <string>

#include "status.h"
#include "tet_meshes.h"

namespace nedo {

struct TetImportReport {
  size_t flipped = 0;          // tets whose corner order was swapped to make their volume positive
  size_t dropped_vertices = 0; // vertices referenced by no tet (e.g. Gmsh geometry points)
};

// `node_text` and `ele_text`: the contents of a TetGen .node and .ele file (0- or 1-based).
Status parse_tetgen(const std::string &node_text, const std::string &ele_text, TetMesh &out,
                    TetImportReport *report = nullptr);

// `text`: the contents of an ASCII Gmsh .msh file, version 2.x or 4.x. Elements other than tets
// (points, lines, triangles of physical groups) are ignored.
Status parse_gmsh(const std::string &text, TetMesh &out, TetImportReport *report = nullptr);

// Shared post-processing: drops unreferenced vertices, orients tets to positive volume, and fails
// on out-of-range indices or flat tets. `vertices` and `tets` are replaced by the result.
Status finish_tet_mesh(TetMesh &mesh, TetImportReport *report = nullptr);

} // namespace nedo
