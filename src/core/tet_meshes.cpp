#include "tet_meshes.h"

#include <algorithm>
#include <cmath>

namespace nedo {

namespace {

// The six Kuhn tets of the cell with lowest corner (i, j, k): walk from that corner to the
// opposite one, one axis at a time, for each axis order (upstream _cuboid_tets order).
constexpr std::array<std::array<int, 3>, 6> kAxisOrders = {
    {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}}};

double signed_volume6(const std::vector<Vec3d> &p, const std::array<int32_t, 4> &t) {
  const Vec3d a = p[static_cast<size_t>(t[0])];
  return dot(p[static_cast<size_t>(t[1])] - a,
             cross(p[static_cast<size_t>(t[2])] - a, p[static_cast<size_t>(t[3])] - a));
}

// Kuhn tets of the given cells (each as its lowest grid corner), in upstream's order: all cells
// for the first axis order, then all cells for the next. `id` maps a grid corner to a vertex.
// With `mirror_at` > 0, cells below index `mirror_at` on an axis walk that axis downwards, so the
// diagonal of every cell starts at its corner nearest the grid centre (still conforming, since
// the mirror planes are grid planes and mirroring keeps the face diagonals on them).
template <typename IdFn>
std::vector<std::array<int32_t, 4>> kuhn_tets(const std::vector<std::array<int, 3>> &cells, IdFn id,
                                              const std::vector<Vec3d> &grid_positions, int mirror_at = 0) {
  std::vector<std::array<int32_t, 4>> tets;
  tets.reserve(cells.size() * 6);
  for (const auto &order : kAxisOrders) {
    for (const auto &cell : cells) {
      std::array<int, 3> corner = cell;
      std::array<int, 3> step_sign = {1, 1, 1};
      for (size_t a = 0; a < 3; ++a) {
        if (mirror_at > 0 && cell[a] < mirror_at) {
          step_sign[a] = -1;
          ++corner[a];
        }
      }
      std::array<int32_t, 4> tet{};
      tet[0] = id(corner);
      for (size_t step = 0; step < 3; ++step) {
        const auto axis = static_cast<size_t>(order[step]);
        corner[axis] += step_sign[axis];
        tet[step + 1] = id(corner);
      }
      if (signed_volume6(grid_positions, tet) < 0.0) {
        std::swap(tet[1], tet[2]);
      }
      tets.push_back(tet);
    }
  }
  return tets;
}

} // namespace

Status make_tet_box(int nx, int ny, int nz, float cell_size, TetMesh &out) {
  if (nx < 1 || ny < 1 || nz < 1 || !(cell_size > 0.0F)) {
    return Status::error("tet box: cell counts must be at least 1 and the cell size positive");
  }
  const auto id = [ny, nz](const std::array<int, 3> &c) { return (c[0] * (ny + 1) + c[1]) * (nz + 1) + c[2]; };
  std::vector<Vec3d> grid;
  grid.reserve(static_cast<size_t>(nx + 1) * static_cast<size_t>(ny + 1) * static_cast<size_t>(nz + 1));
  for (int i = 0; i <= nx; ++i) {
    for (int j = 0; j <= ny; ++j) {
      for (int k = 0; k <= nz; ++k) {
        grid.emplace_back(i, j, k);
      }
    }
  }
  std::vector<std::array<int, 3>> cells;
  for (int i = 0; i < nx; ++i) {
    for (int j = 0; j < ny; ++j) {
      for (int k = 0; k < nz; ++k) {
        cells.push_back({i, j, k});
      }
    }
  }
  TetMesh mesh;
  mesh.tets = kuhn_tets(cells, id, grid);
  mesh.vertices.reserve(grid.size());
  for (const Vec3d &g : grid) {
    // Upstream scales in float64, then stores float32.
    mesh.vertices.emplace_back(static_cast<float>(g.x * static_cast<double>(cell_size)),
                               static_cast<float>(g.y * static_cast<double>(cell_size)),
                               static_cast<float>(g.z * static_cast<double>(cell_size)));
  }
  out = std::move(mesh);
  return {};
}

Status make_tet_ball(float radius, int resolution, TetMesh &out) {
  if (!(radius > 0.0F) || resolution < 2 || resolution > 256) {
    return Status::error("tet ball: radius must be positive and resolution in [2, 256]");
  }
  const int n = resolution + (resolution % 2); // even, so the mirror planes are grid planes
  const int side = n + 1;
  // A Kuhn-split cube over [-1, 1]^3, mirrored per octant so every tet keeps a vertex off the
  // surface (an unmirrored split leaves tets with four surface corners at the cube's corners,
  // which turn into slivers on the sphere).
  const auto id = [side](const std::array<int, 3> &c) { return (c[0] * side + c[1]) * side + c[2]; };
  std::vector<Vec3d> grid;
  grid.reserve(static_cast<size_t>(side) * static_cast<size_t>(side) * static_cast<size_t>(side));
  for (int i = 0; i < side; ++i) {
    for (int j = 0; j < side; ++j) {
      for (int k = 0; k < side; ++k) {
        grid.emplace_back(2.0 * i / n - 1.0, 2.0 * j / n - 1.0, 2.0 * k / n - 1.0);
      }
    }
  }
  std::vector<std::array<int, 3>> cells;
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      for (int k = 0; k < n; ++k) {
        cells.push_back({i, j, k});
      }
    }
  }
  TetMesh mesh;
  mesh.tets = kuhn_tets(cells, id, grid, n / 2);

  // Each cube shell (L-inf radius s) goes to the sphere of radius s * radius through the
  // spherified-cube map: the cube surface lands exactly on the sphere.
  std::vector<Vec3d> mapped;
  mapped.reserve(grid.size());
  for (const Vec3d &p : grid) {
    const double shell = std::max({std::fabs(p.x), std::fabs(p.y), std::fabs(p.z)});
    Vec3d q;
    if (shell > 0.0) {
      const Vec3d c = p / shell; // on the unit cube surface
      const double x2 = c.x * c.x;
      const double y2 = c.y * c.y;
      const double z2 = c.z * c.z;
      const Vec3d sphere(c.x * std::sqrt(1.0 - y2 / 2.0 - z2 / 2.0 + y2 * z2 / 3.0),
                         c.y * std::sqrt(1.0 - z2 / 2.0 - x2 / 2.0 + z2 * x2 / 3.0),
                         c.z * std::sqrt(1.0 - x2 / 2.0 - y2 / 2.0 + x2 * y2 / 3.0));
      q = sphere * (shell * static_cast<double>(radius));
    }
    mapped.push_back(q);
  }
  for (const auto &t : mesh.tets) {
    if (!(signed_volume6(mapped, t) > 0.0)) {
      return Status::error("tet ball: the mapping produced a flat tetrahedron (internal error)");
    }
  }
  mesh.vertices.reserve(mapped.size());
  for (const Vec3d &q : mapped) {
    mesh.vertices.emplace_back(static_cast<float>(q.x), static_cast<float>(q.y), static_cast<float>(q.z));
  }
  out = std::move(mesh);
  return {};
}

} // namespace nedo
