#include <cmath>
#include <map>
#include <set>

#include "test_support.h"
#include "tet_embedding.h"
#include "tet_meshes.h"
#include "tet_model.h"

using namespace nedo;

namespace {

constexpr double kPi = 3.14159265358979323846;

struct TriMesh {
  std::vector<Vec3> positions;
  std::vector<std::array<int32_t, 3>> triangles;
};

// Axis-aligned box from lo to hi, outward counter-clockwise triangles, separate vertices per face
// (like a render mesh with hard edges).
void add_box(TriMesh &m, const Vec3 &lo, const Vec3 &hi) {
  for (int axis = 0; axis < 3; ++axis) {
    for (int side = 0; side < 2; ++side) {
      const int u = (axis + 1) % 3;
      const int v = (axis + 2) % 3;
      const auto base = static_cast<int32_t>(m.positions.size());
      for (int c = 0; c < 4; ++c) {
        Vec3 p;
        p[axis] = side == 1 ? hi[axis] : lo[axis];
        p[u] = (c == 1 || c == 2) ? hi[u] : lo[u];
        p[v] = (c >= 2) ? hi[v] : lo[v];
        m.positions.push_back(p);
      }
      if (side == 1) {
        m.triangles.push_back({base, base + 1, base + 2});
        m.triangles.push_back({base, base + 2, base + 3});
      } else {
        m.triangles.push_back({base, base + 2, base + 1});
        m.triangles.push_back({base, base + 3, base + 2});
      }
    }
  }
}

// Latitude-longitude sphere with a duplicated seam column (as a UV-mapped render mesh has).
TriMesh uv_sphere(float radius, int rings, int segments) {
  TriMesh m;
  for (int r = 0; r <= rings; ++r) {
    const double theta = kPi * r / rings;
    for (int s = 0; s <= segments; ++s) {
      const double phi = 2.0 * kPi * s / segments;
      m.positions.emplace_back(static_cast<float>(radius * std::sin(theta) * std::cos(phi)),
                               static_cast<float>(radius * std::cos(theta)),
                               static_cast<float>(radius * std::sin(theta) * std::sin(phi)));
    }
  }
  const int row = segments + 1;
  for (int r = 0; r < rings; ++r) {
    for (int s = 0; s < segments; ++s) {
      const int a = r * row + s;
      m.triangles.push_back({a, a + 1, a + row});
      m.triangles.push_back({a + 1, a + row + 1, a + row});
    }
  }
  return m;
}

double tet_volume6(const TetMesh &mesh, const std::array<int32_t, 4> &t) {
  const Vec3d a(mesh.vertices[static_cast<size_t>(t[0])]);
  return dot(
      Vec3d(mesh.vertices[static_cast<size_t>(t[1])]) - a,
      cross(Vec3d(mesh.vertices[static_cast<size_t>(t[2])]) - a, Vec3d(mesh.vertices[static_cast<size_t>(t[3])]) - a));
}

// Every boundary edge borders exactly two boundary faces.
bool boundary_is_edge_manifold(const TetMesh &mesh) {
  std::map<std::array<int32_t, 3>, int> faces;
  for (const auto &t : mesh.tets) {
    for (int skip = 0; skip < 4; ++skip) {
      std::array<int32_t, 3> f{};
      int n = 0;
      for (int c = 0; c < 4; ++c) {
        if (c != skip) {
          f[static_cast<size_t>(n++)] = t[static_cast<size_t>(c)];
        }
      }
      std::sort(f.begin(), f.end());
      ++faces[f];
    }
  }
  std::map<std::pair<int32_t, int32_t>, int> edges;
  for (const auto &[f, count] : faces) {
    if (count == 1) {
      ++edges[{f[0], f[1]}];
      ++edges[{f[1], f[2]}];
      ++edges[{f[0], f[2]}];
    }
  }
  return std::all_of(edges.begin(), edges.end(), [](const auto &e) { return e.second == 2; });
}

} // namespace

TEST_CASE("voxels: a box mesh fills its grid exactly") {
  TriMesh box;
  add_box(box, Vec3(-1, -0.5F, -0.25F), Vec3(1, 0.5F, 0.25F));
  TetMesh mesh;
  REQUIRE(make_tet_voxels(box.positions, box.triangles, 8, mesh).ok());
  // 8 x 4 x 2 cells, no extra layer from the faces lying on grid planes.
  CHECK(mesh.tets.size() == 8 * 4 * 2 * 6);
  CHECK(mesh.vertices.size() == 9 * 5 * 3);
  for (const auto &t : mesh.tets) {
    CHECK(tet_volume6(mesh, t) > 0.0);
  }
}

TEST_CASE("voxels: a UV sphere is enclosed and every surface point embeds inside") {
  const TriMesh sphere = uv_sphere(0.2F, 12, 24);
  for (const int resolution : {3, 6, 11}) {
    CAPTURE(resolution);
    TetMesh mesh;
    REQUIRE(make_tet_voxels(sphere.positions, sphere.triangles, resolution, mesh).ok());
    CHECK(boundary_is_edge_manifold(mesh));
    double volume = 0.0;
    for (const auto &t : mesh.tets) {
      const double v6 = tet_volume6(mesh, t);
      CHECK(v6 > 0.0);
      volume += v6 / 6.0;
    }
    const double sphere_volume = 4.0 / 3.0 * kPi * 0.008;
    CHECK(volume > sphere_volume); // encloses the sphere
    TetEmbedding embedding;
    REQUIRE(embed_points(mesh, sphere.positions, embedding).ok());
    CHECK(embedding.outside == 0);
    std::vector<Vec3> positions;
    std::vector<Vec3> unused_n;
    std::vector<Vec3> unused_t;
    skin_points(embedding, mesh.vertices, {}, {}, {}, positions, unused_n, unused_t);
    for (size_t i = 0; i < positions.size(); ++i) {
      const auto &w = embedding.weights[i];
      CHECK(std::min({w[0], w[1], w[2], w[3]}) > -1e-5F);
      CHECK(std::fabs(w[0] + w[1] + w[2] + w[3] - 1.0F) < 1e-5F);
      CHECK(length(positions[i] - sphere.positions[i]) < 1e-6F);
    }
  }
}

TEST_CASE("voxels: cells touching only along an edge or at a corner are joined") {
  TriMesh edge;
  add_box(edge, Vec3(0, 0, 0), Vec3(1, 1, 1));
  add_box(edge, Vec3(1, 1, 0), Vec3(2, 2, 1));
  TetMesh mesh;
  REQUIRE(make_tet_voxels(edge.positions, edge.triangles, 2, mesh).ok());
  CHECK(mesh.tets.size() == 3 * 6);
  CHECK(boundary_is_edge_manifold(mesh));

  TriMesh corner;
  add_box(corner, Vec3(0, 0, 0), Vec3(1, 1, 1));
  add_box(corner, Vec3(1, 1, 1), Vec3(2, 2, 2));
  REQUIRE(make_tet_voxels(corner.positions, corner.triangles, 2, mesh).ok());
  CHECK(mesh.tets.size() == 4 * 6); // a path of two cells between them
  CHECK(boundary_is_edge_manifold(mesh));
}

TEST_CASE("voxels: invalid input is reported") {
  TetMesh mesh;
  CHECK_FALSE(make_tet_voxels({}, {}, 4, mesh).ok());
  CHECK_FALSE(make_tet_voxels({Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(0, 1, 0)}, {{0, 1, 5}}, 4, mesh).ok());
  CHECK_FALSE(make_tet_voxels({Vec3(1, 1, 1), Vec3(1, 1, 1), Vec3(1, 1, 1)}, {{0, 1, 2}}, 4, mesh).ok());
  CHECK_FALSE(make_tet_voxels({Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(0, 1, 0)}, {{0, 1, 2}}, 0, mesh).ok());
}

TEST_CASE("embedding: an affine deformation moves points, normals and tangents exactly") {
  TetMesh mesh;
  REQUIRE(make_tet_box(3, 2, 2, 0.1F, mesh).ok());
  ClothModel model;
  REQUIRE(build_tet_model(mesh.vertices, mesh.tets, {}, TetMaterial{}, model).ok());
  const std::vector<Vec3> points = {Vec3(0.05F, 0.05F, 0.05F), Vec3(0.3F, 0.2F, 0.2F), Vec3(0.17F, 0.031F, 0.12F),
                                    Vec3(0.35F, 0.1F, 0.1F)}; // the last is outside (x > 0.3)
  TetEmbedding embedding;
  REQUIRE(embed_points(mesh, points, embedding).ok());
  CHECK(embedding.outside == 1);

  // x' = A x + b, A sheared and stretched.
  const Mat3Columns a = {Vec3(1.2F, 0.1F, 0.0F), Vec3(0.3F, 0.8F, 0.0F), Vec3(0.0F, 0.2F, 1.1F)};
  const Vec3 b(0.5F, -0.2F, 1.0F);
  const auto apply = [&a](const Vec3 &p) { return a[0] * p.x + a[1] * p.y + a[2] * p.z; };
  std::vector<Vec3> x;
  for (const Vec3 &p : mesh.vertices) {
    x.push_back(apply(p) + b);
  }
  std::vector<Mat3Columns> f;
  vertex_deformation(model, x, f);
  for (const auto &fv : f) {
    for (size_t c = 0; c < 3; ++c) {
      CHECK(length(fv[c] - a[c]) < 1e-5F);
    }
  }
  const std::vector<Vec3> normals = {Vec3(1, 0, 0), Vec3(0, 1, 0), normalized(Vec3(1, 1, 1)), Vec3(0, 0, 1)};
  const std::vector<Vec3> tangents = {Vec3(0, 1, 0), Vec3(0, 0, 1), Vec3(1, 0, 0), normalized(Vec3(1, -1, 0))};
  std::vector<Vec3> positions;
  std::vector<Vec3> skinned_n;
  std::vector<Vec3> skinned_t;
  skin_points(embedding, x, f, normals, tangents, positions, skinned_n, skinned_t);
  for (size_t i = 0; i < points.size(); ++i) {
    CAPTURE(i);
    CHECK(length(positions[i] - (apply(points[i]) + b)) < 1e-5F);
    // n' is A^-T n up to scale: A^T n' is parallel to n (and on its side).
    const Vec3 back(dot(a[0], skinned_n[i]), dot(a[1], skinned_n[i]), dot(a[2], skinned_n[i]));
    CHECK(length(cross(back, normals[i])) < 1e-5F);
    CHECK(dot(back, normals[i]) > 0.0F);
    CHECK(length(skinned_t[i] - normalized(apply(tangents[i]))) < 1e-5F);
    CHECK(std::fabs(length(skinned_n[i]) - 1.0F) < 1e-5F);
  }
}

TEST_CASE("fit: boundary vertices move onto the surface without flattening tets") {
  const float radius = 0.2F;
  const TriMesh sphere = uv_sphere(radius, 16, 32);
  TetMesh mesh;
  REQUIRE(make_tet_voxels(sphere.positions, sphere.triangles, 6, mesh).ok());
  const TetMesh voxels = mesh;
  const float cell = 2.0F * radius / 6.0F;
  // Mean distance of the boundary vertices from the sphere.
  std::map<std::array<int32_t, 3>, int> faces;
  for (const auto &t : voxels.tets) {
    for (int skip = 0; skip < 4; ++skip) {
      std::array<int32_t, 3> f{};
      int n = 0;
      for (int c = 0; c < 4; ++c) {
        if (c != skip) {
          f[static_cast<size_t>(n++)] = t[static_cast<size_t>(c)];
        }
      }
      std::sort(f.begin(), f.end());
      ++faces[f];
    }
  }
  std::set<int32_t> boundary;
  for (const auto &[f, count] : faces) {
    if (count == 1) {
      boundary.insert(f.begin(), f.end());
    }
  }
  const auto mean_gap = [&](const TetMesh &m) {
    double sum = 0.0;
    for (const int32_t v : boundary) {
      sum += std::fabs(length(m.vertices[static_cast<size_t>(v)]) - radius);
    }
    return sum / static_cast<double>(boundary.size());
  };
  const size_t moved = fit_to_surface(mesh, sphere.positions, sphere.triangles);
  CHECK(moved > 0);
  // Measured: 0.64 cells before, 0.17 after (the rest is at the voxel staircase's corners, where
  // moving further would squash tets below a quarter of their volume).
  CHECK(moved >= boundary.size() * 9 / 10);
  CHECK(mean_gap(voxels) > 0.5 * cell);
  CHECK(mean_gap(mesh) < 0.3 * mean_gap(voxels));
  for (size_t t = 0; t < mesh.tets.size(); ++t) {
    CHECK(tet_volume6(mesh, mesh.tets[t]) >= 0.25 * tet_volume6(voxels, voxels.tets[t]) * 0.999);
  }
  // Points outside the fitted tets extrapolate, and still sit exactly where they were at rest.
  TetEmbedding embedding;
  REQUIRE(embed_points(mesh, sphere.positions, embedding).ok());
  std::vector<Vec3> positions;
  std::vector<Vec3> unused_n;
  std::vector<Vec3> unused_t;
  skin_points(embedding, mesh.vertices, {}, {}, {}, positions, unused_n, unused_t);
  for (size_t i = 0; i < positions.size(); ++i) {
    CHECK(length(positions[i] - sphere.positions[i]) < 1e-5F);
  }
}
