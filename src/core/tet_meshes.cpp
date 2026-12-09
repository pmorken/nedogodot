#include "tet_meshes.h"

#include <algorithm>
#include <cmath>
#include <map>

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

// Occupancy of an nx x ny x nz cell grid.
struct VoxelGrid {
  std::array<int, 3> n{};
  Vec3d origin;
  double cell = 0.0;
  std::vector<uint8_t> occupied;

  [[nodiscard]] size_t index(int i, int j, int k) const {
    return (static_cast<size_t>(i) * static_cast<size_t>(n[1]) + static_cast<size_t>(j)) * static_cast<size_t>(n[2]) +
           static_cast<size_t>(k);
  }
  [[nodiscard]] bool inside_grid(const std::array<int, 3> &c) const {
    return c[0] >= 0 && c[1] >= 0 && c[2] >= 0 && c[0] < n[0] && c[1] < n[1] && c[2] < n[2];
  }
  [[nodiscard]] bool at(const std::array<int, 3> &c) const {
    return inside_grid(c) && occupied[index(c[0], c[1], c[2])] != 0;
  }
  void set(const std::array<int, 3> &c) { occupied[index(c[0], c[1], c[2])] = 1; }
  [[nodiscard]] std::array<int, 3> cell_of(const Vec3d &p) const {
    std::array<int, 3> c{};
    for (int a = 0; a < 3; ++a) {
      c[static_cast<size_t>(a)] =
          std::clamp(static_cast<int>(std::floor((p[a] - origin[a]) / cell)), 0, n[static_cast<size_t>(a)] - 1);
    }
    return c;
  }
};

// Marks the cells whose centre is inside: per row of centres along x, the signed crossings of the
// surface with the row's line (offset by an irrational fraction of a cell, so it misses vertices
// and edges); a centre is inside when the crossings before it do not cancel.
void mark_inside_cells(const std::vector<Vec3d> &p, const std::vector<std::array<int32_t, 3>> &triangles,
                       VoxelGrid &grid) {
  const double offset_y = 0.5 + 1.0e-4 * std::sqrt(2.0);
  const double offset_z = 0.5 + 1.0e-4 * std::sqrt(3.0);
  const int ny = grid.n[1];
  const int nz = grid.n[2];
  std::vector<std::vector<std::pair<double, int>>> rows(static_cast<size_t>(ny) * static_cast<size_t>(nz));
  for (const auto &t : triangles) {
    const Vec3d &a = p[static_cast<size_t>(t[0])];
    const Vec3d &b = p[static_cast<size_t>(t[1])];
    const Vec3d &c = p[static_cast<size_t>(t[2])];
    // Signed area of the triangle projected onto the yz plane.
    const double area = (b.y - a.y) * (c.z - a.z) - (b.z - a.z) * (c.y - a.y);
    if (area == 0.0) {
      continue;
    }
    const auto row_range = [&grid](double lo, double hi, int axis, double offset) {
      const int first = static_cast<int>(std::ceil((lo - grid.origin[axis]) / grid.cell - offset));
      const int last = static_cast<int>(std::floor((hi - grid.origin[axis]) / grid.cell - offset));
      return std::make_pair(std::max(first, 0), std::min(last, grid.n[static_cast<size_t>(axis)] - 1));
    };
    const auto [j0, j1] = row_range(std::min({a.y, b.y, c.y}), std::max({a.y, b.y, c.y}), 1, offset_y);
    const auto [k0, k1] = row_range(std::min({a.z, b.z, c.z}), std::max({a.z, b.z, c.z}), 2, offset_z);
    for (int j = j0; j <= j1; ++j) {
      const double y = grid.origin.y + (j + offset_y) * grid.cell;
      for (int k = k0; k <= k1; ++k) {
        const double z = grid.origin.z + (k + offset_z) * grid.cell;
        // Barycentric coordinates of (y, z) in the projected triangle.
        const double wa = ((b.y - y) * (c.z - z) - (b.z - z) * (c.y - y)) / area;
        const double wb = ((c.y - y) * (a.z - z) - (c.z - z) * (a.y - y)) / area;
        const double wc = 1.0 - wa - wb;
        if (wa < 0.0 || wb < 0.0 || wc < 0.0) {
          continue;
        }
        rows[static_cast<size_t>(j) * static_cast<size_t>(nz) + static_cast<size_t>(k)].emplace_back(
            wa * a.x + wb * b.x + wc * c.x, area > 0.0 ? 1 : -1);
      }
    }
  }
  for (int j = 0; j < ny; ++j) {
    for (int k = 0; k < nz; ++k) {
      auto &hits = rows[static_cast<size_t>(j) * static_cast<size_t>(nz) + static_cast<size_t>(k)];
      std::sort(hits.begin(), hits.end());
      int winding = 0;
      size_t next = 0;
      for (int i = 0; i < grid.n[0]; ++i) {
        const double x = grid.origin.x + (i + 0.5) * grid.cell;
        while (next < hits.size() && hits[next].first < x) {
          winding += hits[next++].second;
        }
        if (winding != 0) {
          grid.set({i, j, k});
        }
      }
    }
  }
}

// Whether p lies in (or on the boundary of) a cell marked inside.
bool covered(const VoxelGrid &inside, const Vec3d &p) {
  const double eps = 1e-6;
  std::array<std::array<int, 2>, 3> range{};
  for (int a = 0; a < 3; ++a) {
    const double u = (p[a] - inside.origin[a]) / inside.cell;
    const int lo = static_cast<int>(std::floor(u + eps));
    const int hi = static_cast<int>(std::floor(u - eps));
    range[static_cast<size_t>(a)] = {std::min(lo, hi), std::max(lo, hi)};
  }
  for (int i = range[0][0]; i <= range[0][1]; ++i) {
    for (int j = range[1][0]; j <= range[1][1]; ++j) {
      for (int k = range[2][0]; k <= range[2][1]; ++k) {
        if (inside.at({i, j, k})) {
          return true;
        }
      }
    }
  }
  return false;
}

// Marks the cells the surface passes through, sampling each triangle at under half a cell. A
// sample on a grid plane next to an inside cell is already covered by it (a surface lying on grid
// planes, like a box's, adds no outer layer).
void mark_surface_cells(const std::vector<Vec3d> &p, const std::vector<std::array<int32_t, 3>> &triangles,
                        VoxelGrid &grid) {
  const VoxelGrid inside = grid;
  for (const auto &t : triangles) {
    const Vec3d &a = p[static_cast<size_t>(t[0])];
    const Vec3d &b = p[static_cast<size_t>(t[1])];
    const Vec3d &c = p[static_cast<size_t>(t[2])];
    const double longest = std::sqrt(std::max({length_sq(b - a), length_sq(c - b), length_sq(a - c)}));
    const int m = std::min(4096, std::max(1, static_cast<int>(std::ceil(longest / (0.45 * grid.cell)))));
    for (int u = 0; u <= m; ++u) {
      for (int v = 0; u + v <= m; ++v) {
        const double wu = static_cast<double>(u) / m;
        const double wv = static_cast<double>(v) / m;
        const Vec3d q = a + (b - a) * wu + (c - a) * wv;
        if (!covered(inside, q)) {
          grid.set(grid.cell_of(q));
        }
      }
    }
  }
}

// Adds cells until no two kept cells touch only along an edge or at a corner (the boundary would
// be non-manifold there): for such a pair, the cells along one axis-by-axis path between them.
void make_cells_manifold(VoxelGrid &grid) {
  std::vector<std::array<int, 3>> offsets;
  for (int dx = -1; dx <= 1; ++dx) {
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dz = -1; dz <= 1; ++dz) {
        if (std::abs(dx) + std::abs(dy) + std::abs(dz) >= 2) {
          offsets.push_back({dx, dy, dz});
        }
      }
    }
  }
  bool changed = true;
  while (changed) {
    changed = false;
    for (int i = 0; i < grid.n[0]; ++i) {
      for (int j = 0; j < grid.n[1]; ++j) {
        for (int k = 0; k < grid.n[2]; ++k) {
          const std::array<int, 3> c = {i, j, k};
          if (!grid.at(c)) {
            continue;
          }
          for (const auto &d : offsets) {
            const std::array<int, 3> other = {i + d[0], j + d[1], k + d[2]};
            if (!grid.at(other)) {
              continue;
            }
            std::array<int, 3> axes{};
            int count = 0;
            for (int a = 0; a < 3; ++a) {
              if (d[static_cast<size_t>(a)] != 0) {
                axes[static_cast<size_t>(count++)] = a;
              }
            }
            // Connected through faces along some axis order (all orders of the moving axes)?
            bool connected = false;
            std::array<int, 3> order = axes;
            std::sort(order.begin(), order.begin() + count);
            do {
              std::array<int, 3> path = c;
              bool ok = true;
              for (int s = 0; s + 1 < count && ok; ++s) {
                const auto axis = static_cast<size_t>(order[static_cast<size_t>(s)]);
                path[axis] += d[axis];
                ok = grid.at(path);
              }
              connected = ok;
            } while (!connected && std::next_permutation(order.begin(), order.begin() + count));
            if (!connected) {
              std::array<int, 3> path = c;
              for (int s = 0; s + 1 < count; ++s) {
                const auto axis = static_cast<size_t>(axes[static_cast<size_t>(s)]);
                path[axis] += d[axis];
                grid.set(path);
              }
              changed = true;
            }
          }
        }
      }
    }
  }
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

Status make_tet_voxels(const std::vector<Vec3> &positions, const std::vector<std::array<int32_t, 3>> &triangles,
                       int resolution, TetMesh &out) {
  if (resolution < 1 || resolution > 256) {
    return Status::error("tet voxels: resolution must be in [1, 256]");
  }
  if (positions.empty() || triangles.empty()) {
    return Status::error("tet voxels: the mesh has no triangles");
  }
  std::vector<Vec3d> p;
  p.reserve(positions.size());
  Vec3d lo(positions[0]);
  Vec3d hi = lo;
  for (const Vec3 &v : positions) {
    p.emplace_back(v);
    lo = vmin(lo, p.back());
    hi = vmax(hi, p.back());
  }
  for (const auto &t : triangles) {
    for (const int32_t v : t) {
      if (v < 0 || static_cast<size_t>(v) >= positions.size()) {
        return Status::error("tet voxels: triangle index out of range");
      }
    }
  }
  const Vec3d extent = hi - lo;
  const double longest = std::max({extent.x, extent.y, extent.z});
  if (!(longest > 0.0) || !std::isfinite(longest)) {
    return Status::error("tet voxels: the mesh has no extent");
  }
  VoxelGrid grid;
  grid.cell = longest / resolution;
  for (int a = 0; a < 3; ++a) {
    grid.n[static_cast<size_t>(a)] = std::max(1, static_cast<int>(std::ceil(extent[a] / grid.cell - 1e-6)));
  }
  const Vec3d centre = (lo + hi) * 0.5;
  grid.origin = centre - Vec3d(grid.n[0], grid.n[1], grid.n[2]) * (0.5 * grid.cell);
  grid.occupied.assign(static_cast<size_t>(grid.n[0]) * static_cast<size_t>(grid.n[1]) * static_cast<size_t>(grid.n[2]),
                       0);
  mark_inside_cells(p, triangles, grid);
  mark_surface_cells(p, triangles, grid);
  make_cells_manifold(grid);

  // Number the corners of the kept cells in grid order, then split the cells.
  std::vector<std::array<int, 3>> cells;
  std::map<std::array<int, 3>, int32_t> ids;
  for (int i = 0; i < grid.n[0]; ++i) {
    for (int j = 0; j < grid.n[1]; ++j) {
      for (int k = 0; k < grid.n[2]; ++k) {
        if (grid.at({i, j, k})) {
          cells.push_back({i, j, k});
          for (int c = 0; c < 8; ++c) {
            ids.emplace(std::array<int, 3>{i + (c & 1), j + ((c >> 1) & 1), k + ((c >> 2) & 1)}, 0);
          }
        }
      }
    }
  }
  std::vector<Vec3d> corners;
  corners.reserve(ids.size());
  for (auto &[corner, id] : ids) {
    id = static_cast<int32_t>(corners.size());
    corners.emplace_back(corner[0], corner[1], corner[2]);
  }
  TetMesh mesh;
  mesh.tets = kuhn_tets(cells, [&ids](const std::array<int, 3> &c) { return ids.at(c); }, corners);
  mesh.vertices.reserve(corners.size());
  for (const Vec3d &c : corners) {
    const Vec3d q = grid.origin + c * grid.cell;
    mesh.vertices.emplace_back(static_cast<float>(q.x), static_cast<float>(q.y), static_cast<float>(q.z));
  }
  out = std::move(mesh);
  return {};
}

} // namespace nedo
