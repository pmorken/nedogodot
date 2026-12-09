#include "tet_embedding.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>

namespace nedo {

namespace {

// Barycentric coordinates of p in tet t and, as the score, the smallest signed distance from p to
// the tet's face planes (positive inside; the larger, the deeper).
struct TetFit {
  std::array<double, 4> w{};
  double score = -std::numeric_limits<double>::infinity();
};

TetFit fit_tet(const std::vector<Vec3d> &v, const std::array<int32_t, 4> &t, const Vec3d &p) {
  const Vec3d &a = v[static_cast<size_t>(t[0])];
  const Vec3d e1 = v[static_cast<size_t>(t[1])] - a;
  const Vec3d e2 = v[static_cast<size_t>(t[2])] - a;
  const Vec3d e3 = v[static_cast<size_t>(t[3])] - a;
  const double det = dot(e1, cross(e2, e3));
  TetFit fit;
  if (!(std::fabs(det) > 0.0)) {
    return fit;
  }
  const Vec3d d = p - a;
  // Cramer's rule; c1..c3 are the face normals opposite corners 1..3 (scaled by the face areas).
  const Vec3d c1 = cross(e2, e3);
  const Vec3d c2 = cross(e3, e1);
  const Vec3d c3 = cross(e1, e2);
  const Vec3d c0 = cross(e3 - e1, e2 - e1);
  fit.w[1] = dot(d, c1) / det;
  fit.w[2] = dot(d, c2) / det;
  fit.w[3] = dot(d, c3) / det;
  fit.w[0] = 1.0 - fit.w[1] - fit.w[2] - fit.w[3];
  // Height of corner i above its opposite face = |det| / |c_i|; distance = w_i * height.
  const std::array<double, 4> norms = {length(c0), length(c1), length(c2), length(c3)};
  fit.score = std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < 4; ++i) {
    fit.score = std::min(fit.score, fit.w[i] * std::fabs(det) / std::max(norms[i], 1e-300));
  }
  return fit;
}

// Uniform grid of buckets holding the tets whose bounding box overlaps them.
struct TetBuckets {
  Vec3d origin;
  double size = 1.0;
  std::array<int, 3> n{};
  std::vector<std::vector<int32_t>> tets;

  [[nodiscard]] std::array<int, 3> cell_of(const Vec3d &p) const {
    std::array<int, 3> c{};
    for (int a = 0; a < 3; ++a) {
      c[static_cast<size_t>(a)] =
          std::clamp(static_cast<int>(std::floor((p[a] - origin[a]) / size)), 0, n[static_cast<size_t>(a)] - 1);
    }
    return c;
  }
  [[nodiscard]] size_t index(const std::array<int, 3> &c) const {
    return (static_cast<size_t>(c[0]) * static_cast<size_t>(n[1]) + static_cast<size_t>(c[1])) *
               static_cast<size_t>(n[2]) +
           static_cast<size_t>(c[2]);
  }
};

TetBuckets make_buckets(const std::vector<Vec3d> &v, const std::vector<std::array<int32_t, 4>> &tets) {
  TetBuckets b;
  Vec3d lo = v[0];
  Vec3d hi = lo;
  double mean_extent = 0.0;
  for (const auto &t : tets) {
    Vec3d tlo = v[static_cast<size_t>(t[0])];
    Vec3d thi = tlo;
    for (const int32_t c : t) {
      tlo = vmin(tlo, v[static_cast<size_t>(c)]);
      thi = vmax(thi, v[static_cast<size_t>(c)]);
    }
    const Vec3d e = thi - tlo;
    mean_extent += std::max({e.x, e.y, e.z});
    lo = vmin(lo, tlo);
    hi = vmax(hi, thi);
  }
  mean_extent /= static_cast<double>(tets.size());
  const Vec3d extent = hi - lo;
  b.size = std::max({mean_extent, extent.x / 128.0, extent.y / 128.0, extent.z / 128.0, 1e-9});
  for (int a = 0; a < 3; ++a) {
    b.n[static_cast<size_t>(a)] = std::max(1, static_cast<int>(std::ceil(extent[a] / b.size)));
  }
  b.origin = lo;
  b.tets.resize(static_cast<size_t>(b.n[0]) * static_cast<size_t>(b.n[1]) * static_cast<size_t>(b.n[2]));
  for (size_t ti = 0; ti < tets.size(); ++ti) {
    Vec3d tlo = v[static_cast<size_t>(tets[ti][0])];
    Vec3d thi = tlo;
    for (const int32_t c : tets[ti]) {
      tlo = vmin(tlo, v[static_cast<size_t>(c)]);
      thi = vmax(thi, v[static_cast<size_t>(c)]);
    }
    const std::array<int, 3> c0 = b.cell_of(tlo);
    const std::array<int, 3> c1 = b.cell_of(thi);
    for (int i = c0[0]; i <= c1[0]; ++i) {
      for (int j = c0[1]; j <= c1[1]; ++j) {
        for (int k = c0[2]; k <= c1[2]; ++k) {
          b.tets[b.index({i, j, k})].push_back(static_cast<int32_t>(ti));
        }
      }
    }
  }
  return b;
}

// Closest point to p on triangle abc (Ericson, Real-Time Collision Detection 5.1.5).
Vec3d closest_on_triangle(const Vec3d &p, const Vec3d &a, const Vec3d &b, const Vec3d &c) {
  const Vec3d ab = b - a;
  const Vec3d ac = c - a;
  const Vec3d ap = p - a;
  const double d1 = dot(ab, ap);
  const double d2 = dot(ac, ap);
  if (d1 <= 0.0 && d2 <= 0.0) {
    return a;
  }
  const Vec3d bp = p - b;
  const double d3 = dot(ab, bp);
  const double d4 = dot(ac, bp);
  if (d3 >= 0.0 && d4 <= d3) {
    return b;
  }
  const double vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
    return a + ab * (d1 / (d1 - d3));
  }
  const Vec3d cp = p - c;
  const double d5 = dot(ab, cp);
  const double d6 = dot(ac, cp);
  if (d6 >= 0.0 && d5 <= d6) {
    return c;
  }
  const double vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
    return a + ac * (d2 / (d2 - d6));
  }
  const double va = d3 * d6 - d5 * d4;
  if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
    return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
  }
  const double denom = 1.0 / (va + vb + vc);
  return a + ab * (vb * denom) + ac * (vc * denom);
}

double volume6(const std::vector<Vec3d> &v, const std::array<int32_t, 4> &t) {
  const Vec3d &a = v[static_cast<size_t>(t[0])];
  return dot(v[static_cast<size_t>(t[1])] - a,
             cross(v[static_cast<size_t>(t[2])] - a, v[static_cast<size_t>(t[3])] - a));
}

} // namespace

size_t fit_to_surface(TetMesh &mesh, const std::vector<Vec3> &positions,
                      const std::vector<std::array<int32_t, 3>> &triangles, float min_volume_ratio) {
  if (mesh.tets.empty() || triangles.empty()) {
    return 0;
  }
  std::vector<Vec3d> v;
  v.reserve(mesh.vertices.size());
  for (const Vec3 &q : mesh.vertices) {
    v.emplace_back(q);
  }
  std::vector<Vec3d> p;
  p.reserve(positions.size());
  for (const Vec3 &q : positions) {
    p.emplace_back(q);
  }
  // Boundary vertices (on faces of one tet), the tets around each vertex, their volumes before.
  std::map<std::array<int32_t, 3>, int> faces;
  std::vector<std::vector<int32_t>> vertex_tets(v.size());
  std::vector<double> before(mesh.tets.size());
  for (size_t t = 0; t < mesh.tets.size(); ++t) {
    const auto &tet = mesh.tets[t];
    before[t] = volume6(v, tet);
    for (size_t skip = 0; skip < 4; ++skip) {
      std::array<int32_t, 3> f{};
      size_t n = 0;
      for (size_t c = 0; c < 4; ++c) {
        if (c != skip) {
          f[n++] = tet[c];
        }
      }
      std::sort(f.begin(), f.end());
      ++faces[f];
    }
    for (const int32_t c : tet) {
      vertex_tets[static_cast<size_t>(c)].push_back(static_cast<int32_t>(t));
    }
  }
  std::vector<uint8_t> boundary(v.size(), 0);
  for (const auto &[f, count] : faces) {
    if (count == 1) {
      for (const int32_t c : f) {
        boundary[static_cast<size_t>(c)] = 1;
      }
    }
  }
  // Nearest surface point of every boundary vertex (the target does not change between passes).
  std::vector<Vec3d> target(v.size());
  for (size_t i = 0; i < v.size(); ++i) {
    if (boundary[i] == 0) {
      continue;
    }
    double best = std::numeric_limits<double>::infinity();
    for (const auto &t : triangles) {
      const Vec3d q = closest_on_triangle(v[i], p[static_cast<size_t>(t[0])], p[static_cast<size_t>(t[1])],
                                          p[static_cast<size_t>(t[2])]);
      const double d = length_sq(q - v[i]);
      if (d < best) {
        best = d;
        target[i] = q;
      }
    }
  }
  // A few passes: a vertex blocked by a neighbour that has not moved yet gets room later.
  const std::vector<Vec3d> start = v;
  for (int pass = 0; pass < 4; ++pass) {
    for (size_t i = 0; i < v.size(); ++i) {
      if (boundary[i] == 0) {
        continue;
      }
      const Vec3d from = v[i];
      for (const double fraction : {1.0, 0.75, 0.5, 0.25}) {
        v[i] = from + (target[i] - from) * fraction;
        const bool good = std::all_of(vertex_tets[i].begin(), vertex_tets[i].end(), [&](int32_t t) {
          return volume6(v, mesh.tets[static_cast<size_t>(t)]) >= min_volume_ratio * before[static_cast<size_t>(t)];
        });
        if (good) {
          break;
        }
        v[i] = from;
      }
    }
  }
  size_t moved = 0;
  for (size_t i = 0; i < v.size(); ++i) {
    moved += length_sq(v[i] - start[i]) > 0.0 ? 1 : 0;
  }
  for (size_t i = 0; i < v.size(); ++i) {
    mesh.vertices[i] = Vec3(static_cast<float>(v[i].x), static_cast<float>(v[i].y), static_cast<float>(v[i].z));
  }
  return moved;
}

Status embed_points(const TetMesh &mesh, const std::vector<Vec3> &points, TetEmbedding &out) {
  if (mesh.tets.empty()) {
    return Status::error("embedding: the tet mesh has no tets");
  }
  for (const auto &t : mesh.tets) {
    for (const int32_t c : t) {
      if (c < 0 || static_cast<size_t>(c) >= mesh.vertices.size()) {
        return Status::error("embedding: tet index out of range");
      }
    }
  }
  std::vector<Vec3d> v;
  v.reserve(mesh.vertices.size());
  for (const Vec3 &q : mesh.vertices) {
    v.emplace_back(q);
  }
  const TetBuckets buckets = make_buckets(v, mesh.tets);
  // Inside within rounding (relative to the tet size).
  const double tolerance = -1e-6 * buckets.size;

  TetEmbedding result;
  result.vertices.reserve(points.size());
  result.weights.reserve(points.size());
  for (const Vec3 &point : points) {
    const Vec3d p(point);
    TetFit best;
    int32_t best_tet = -1;
    for (const int32_t ti : buckets.tets[buckets.index(buckets.cell_of(p))]) {
      const TetFit fit = fit_tet(v, mesh.tets[static_cast<size_t>(ti)], p);
      if (fit.score > best.score) {
        best = fit;
        best_tet = ti;
      }
    }
    if (best_tet < 0 || best.score < tolerance) {
      // Outside every nearby tet: the nearest tet anywhere.
      for (size_t ti = 0; ti < mesh.tets.size(); ++ti) {
        const TetFit fit = fit_tet(v, mesh.tets[ti], p);
        if (fit.score > best.score) {
          best = fit;
          best_tet = static_cast<int32_t>(ti);
        }
      }
      result.outside += best.score < tolerance ? 1 : 0;
    }
    if (best_tet < 0) {
      return Status::error("embedding: every tet is flat");
    }
    result.vertices.push_back(mesh.tets[static_cast<size_t>(best_tet)]);
    result.weights.push_back({static_cast<float>(best.w[0]), static_cast<float>(best.w[1]),
                              static_cast<float>(best.w[2]), static_cast<float>(best.w[3])});
  }
  out = std::move(result);
  return {};
}

void vertex_deformation(const ClothModel &model, const std::vector<Vec3> &x, std::vector<Mat3Columns> &out) {
  const size_t n = model.vertex_count();
  out.assign(n, Mat3Columns{});
  std::vector<float> volume(n, 0.0F);
  for (size_t t = 0; t < model.tets.size(); ++t) {
    const auto &tet = model.tets[t];
    const Vec3 &x0 = x[static_cast<size_t>(tet[0])];
    const Vec3 e1 = x[static_cast<size_t>(tet[1])] - x0;
    const Vec3 e2 = x[static_cast<size_t>(tet[2])] - x0;
    const Vec3 e3 = x[static_cast<size_t>(tet[3])] - x0;
    const auto &dm = model.tet_dm_inverse[t];
    const Mat3Columns f = {e1 * dm[0] + e2 * dm[3] + e3 * dm[6], e1 * dm[1] + e2 * dm[4] + e3 * dm[7],
                           e1 * dm[2] + e2 * dm[5] + e3 * dm[8]};
    const float w = model.tet_volume[t];
    for (const int32_t c : tet) {
      auto &acc = out[static_cast<size_t>(c)];
      for (size_t col = 0; col < 3; ++col) {
        acc[col] += f[col] * w;
      }
      volume[static_cast<size_t>(c)] += w;
    }
  }
  for (size_t v = 0; v < n; ++v) {
    if (volume[v] > 0.0F) {
      for (Vec3 &col : out[v]) {
        col = col / volume[v];
      }
    } else {
      out[v] = {Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, 1)};
    }
  }
}

void skin_points(const TetEmbedding &embedding, const std::vector<Vec3> &x, const std::vector<Mat3Columns> &vertex_f,
                 const std::vector<Vec3> &rest_normals, const std::vector<Vec3> &rest_tangents,
                 std::vector<Vec3> &positions, std::vector<Vec3> &normals, std::vector<Vec3> &tangents) {
  const size_t n = embedding.vertices.size();
  positions.resize(n);
  const bool deform_normals = !vertex_f.empty() && rest_normals.size() == n;
  const bool deform_tangents = !vertex_f.empty() && rest_tangents.size() == n;
  normals.resize(deform_normals ? n : 0);
  tangents.resize(deform_tangents ? n : 0);
  for (size_t i = 0; i < n; ++i) {
    const auto &corners = embedding.vertices[i];
    const auto &w = embedding.weights[i];
    Vec3 p;
    Mat3Columns f{};
    for (size_t c = 0; c < 4; ++c) {
      const auto v = static_cast<size_t>(corners[c]);
      p += x[v] * w[c];
      if (deform_normals || deform_tangents) {
        for (size_t col = 0; col < 3; ++col) {
          f[col] += vertex_f[v][col] * w[c];
        }
      }
    }
    positions[i] = p;
    if (deform_normals) {
      // cof(F) n, with the columns of cof(F) = f1 x f2, f2 x f0, f0 x f1.
      const Vec3 &r = rest_normals[i];
      normals[i] = normalized(cross(f[1], f[2]) * r.x + cross(f[2], f[0]) * r.y + cross(f[0], f[1]) * r.z);
    }
    if (deform_tangents) {
      const Vec3 &t = rest_tangents[i];
      tangents[i] = normalized(f[0] * t.x + f[1] * t.y + f[2] * t.z);
    }
  }
}

} // namespace nedo
