#include "tet_model.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <string>
#include <utility>

namespace nedo {

namespace {

using Edge = std::array<int32_t, 2>;

// Unique (a < b) edges of a set of cells, lexicographically sorted (upstream _unique_edges).
template <size_t N> std::vector<Edge> unique_edges(const std::vector<std::array<int32_t, N>> &cells) {
  std::set<Edge> edges;
  for (const auto &cell : cells) {
    for (size_t i = 0; i < N; ++i) {
      for (size_t j = i + 1; j < N; ++j) {
        edges.insert({std::min(cell[i], cell[j]), std::max(cell[i], cell[j])});
      }
    }
  }
  return {edges.begin(), edges.end()};
}

// 3x3 inverse in double (row-major); returns false for a singular matrix.
bool invert(const std::array<double, 9> &m, std::array<double, 9> &inv) {
  const double c00 = m[4] * m[8] - m[5] * m[7];
  const double c01 = m[5] * m[6] - m[3] * m[8];
  const double c02 = m[3] * m[7] - m[4] * m[6];
  const double det = m[0] * c00 + m[1] * c01 + m[2] * c02;
  if (det == 0.0) {
    return false;
  }
  const double s = 1.0 / det;
  inv = {c00 * s, (m[2] * m[7] - m[1] * m[8]) * s, (m[1] * m[5] - m[2] * m[4]) * s,
         c01 * s, (m[0] * m[8] - m[2] * m[6]) * s, (m[2] * m[3] - m[0] * m[5]) * s,
         c02 * s, (m[1] * m[6] - m[0] * m[7]) * s, (m[0] * m[4] - m[1] * m[3]) * s};
  return true;
}

} // namespace

void TetMaterial::lame(double &mu, double &lambda) const {
  const double e = young_modulus;
  const double nu = poisson_ratio;
  mu = e / (2.0 * (1.0 + nu));
  lambda = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
  if (lame_shift) {
    lambda += mu;
  }
}

Status build_tet_model(const std::vector<Vec3> &rest, const std::vector<std::array<int32_t, 4>> &tets,
                       const std::vector<uint8_t> &pinned, const TetMaterial &material, ClothModel &out,
                       const TetOverrides &overrides) {
  const size_t vertex_count = rest.size();
  if (tets.empty()) {
    return Status::error("tet model: no tetrahedra");
  }
  if (!pinned.empty() && pinned.size() != vertex_count) {
    return Status::error("tet model: pinned mask size does not match vertex count");
  }
  if ((!overrides.density.empty() && overrides.density.size() != tets.size()) ||
      (!overrides.stiffness_scale.empty() && overrides.stiffness_scale.size() != tets.size())) {
    return Status::error("tet model: per-tet density / stiffness size does not match tet count");
  }
  if (!(material.young_modulus > 0.0F) || !std::isfinite(material.poisson_ratio) || material.poisson_ratio <= -1.0F ||
      material.poisson_ratio >= 0.5F) {
    return Status::error("tet model: Young's modulus must be positive and Poisson's ratio in (-1, 0.5)");
  }
  double mu = 0.0;
  double lambda = 0.0;
  material.lame(mu, lambda);
  if (!(lambda > 0.0)) {
    return Status::error("tet model: lambda must be positive (use lame_shift or a positive Poisson's ratio)");
  }
  for (const auto &tet : tets) {
    for (size_t c = 0; c < 4; ++c) {
      if (tet[c] < 0 || static_cast<size_t>(tet[c]) >= vertex_count) {
        return Status::error("tet model: tetrahedron references vertex out of range");
      }
      for (size_t d = c + 1; d < 4; ++d) {
        if (tet[c] == tet[d]) {
          return Status::error("tet model: tetrahedron has repeated vertex");
        }
      }
    }
  }

  ClothModel model;
  model.rest = rest;
  model.tets = tets;
  model.pinned = pinned.empty() ? std::vector<uint8_t>(vertex_count, 0) : pinned;
  model.material.friction = material.friction;
  model.material.cloth_friction = material.cloth_friction;
  model.tet_mu = static_cast<float>(mu);
  model.tet_lambda = static_cast<float>(lambda);

  // Rest geometry: det and inverse in double, volume = float(det) / 6 (as upstream).
  model.tet_dm_inverse.reserve(tets.size());
  model.tet_volume.reserve(tets.size());
  model.tet_weight.reserve(tets.size());
  for (size_t t = 0; t < tets.size(); ++t) {
    // Edges subtracted in float, then widened (upstream: corners[1:] - corners[0], then .double()).
    const Vec3 &p0 = rest[static_cast<size_t>(tets[t][0])];
    const Vec3d e1(rest[static_cast<size_t>(tets[t][1])] - p0);
    const Vec3d e2(rest[static_cast<size_t>(tets[t][2])] - p0);
    const Vec3d e3(rest[static_cast<size_t>(tets[t][3])] - p0);
    const std::array<double, 9> dm = {e1.x, e2.x, e3.x, e1.y, e2.y, e3.y, e1.z, e2.z, e3.z}; // columns are edges
    const double det = dot(e1, cross(e2, e3));
    const float volume = static_cast<float>(det) / 6.0F;
    std::array<double, 9> inv{};
    if (!(volume > 0.0F) || !invert(dm, inv)) {
      return Status::error("tet model: rest tetrahedron " + std::to_string(t) +
                           " has non-positive volume (corners must be ordered so det > 0)");
    }
    std::array<float, 9> inv_f{};
    std::transform(inv.begin(), inv.end(), inv_f.begin(), [](double v) { return static_cast<float>(v); });
    model.tet_dm_inverse.push_back(inv_f);
    model.tet_volume.push_back(volume);
    model.tet_weight.push_back(overrides.stiffness_scale.empty() ? volume : volume * overrides.stiffness_scale[t]);
  }

  // Lumped masses, accumulated in float corner by corner as upstream's index_add.
  std::vector<float> vertex_volume(vertex_count, 0.0F);
  model.vertex_mass.assign(vertex_count, 0.0F);
  for (size_t c = 0; c < 4; ++c) {
    for (size_t t = 0; t < tets.size(); ++t) {
      const auto v = static_cast<size_t>(tets[t][c]);
      vertex_volume[v] += model.tet_volume[t] / 4.0F;
      if (!overrides.density.empty()) {
        model.vertex_mass[v] += model.tet_volume[t] * overrides.density[t] / 4.0F;
      }
    }
  }
  for (size_t v = 0; v < vertex_count; ++v) {
    if (!(vertex_volume[v] > 0.0F)) {
      return Status::error("tet model: vertex " + std::to_string(v) + " belongs to no tetrahedron");
    }
    if (overrides.density.empty()) {
      model.vertex_mass[v] = vertex_volume[v] * material.density;
    }
  }

  // Boundary faces: the tet faces that appear once, outward winding, in tet order.
  static constexpr std::array<std::array<size_t, 3>, 4> kLocalFaces = {{{0, 2, 1}, {0, 3, 2}, {0, 1, 3}, {1, 2, 3}}};
  std::map<std::array<int32_t, 3>, int> counts;
  auto key_of = [](std::array<int32_t, 3> f) {
    std::sort(f.begin(), f.end());
    return f;
  };
  for (const auto &tet : tets) {
    for (const auto &local : kLocalFaces) {
      ++counts[key_of({tet[local[0]], tet[local[1]], tet[local[2]]})];
    }
  }
  for (size_t t = 0; t < tets.size(); ++t) {
    for (const auto &local : kLocalFaces) {
      const std::array<int32_t, 3> face = {tets[t][local[0]], tets[t][local[1]], tets[t][local[2]]};
      const int count = counts[key_of(face)];
      if (count > 2) {
        return Status::error("tet model: a triangle is shared by more than two tetrahedra");
      }
      if (count == 1) {
        model.faces.push_back(face);
        model.face_tet.push_back(static_cast<int32_t>(t));
      }
    }
  }
  model.dm_inverse.assign(model.faces.size(), {1.0F, 0.0F, 0.0F, 1.0F});
  model.face_area.assign(model.faces.size(), 0.0F);

  model.edges = unique_edges(model.faces);
  model.rest_edge_length.reserve(model.edges.size());
  for (const auto &e : model.edges) {
    model.rest_edge_length.push_back(length(rest[static_cast<size_t>(e[1])] - rest[static_cast<size_t>(e[0])]));
  }
  model.graph_edges = unique_edges(tets);

  out = std::move(model);
  return {};
}

} // namespace nedo
