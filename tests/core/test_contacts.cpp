#include <random>

#include "cloth_model.h"
#include "contact_detection.h"
#include "geometry.h"
#include "mesh_builders.h"

#include "test_support.h"
#include "thread_executor.h"

using namespace nedo;
using namespace nedo::test;

namespace {

Vec3d random_point(std::mt19937 &rng, double scale) {
  std::uniform_real_distribution<double> u(-scale, scale);
  return {u(rng), u(rng), u(rng)};
}

// n x n grid sheet (1 m) crumpled by a fold and noise, so it has plenty of self-proximity.
ClothModel crumpled_sheet(int n, float noise, uint32_t seed, std::vector<Vec3> &positions) {
  std::vector<Vec3> rest;
  std::vector<std::array<int32_t, 3>> faces;
  const float step = 1.0F / static_cast<float>(n - 1);
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      rest.emplace_back(static_cast<float>(i) * step, 0.0F, static_cast<float>(j) * step);
    }
  }
  for (int j = 0; j + 1 < n; ++j) {
    for (int i = 0; i + 1 < n; ++i) {
      const int32_t a = j * n + i;
      faces.push_back({a, a + n, a + 1});
      faces.push_back({a + 1, a + n, a + n + 1});
    }
  }
  ClothModel model;
  REQUIRE(build_cloth_model(rest, faces, {}, ClothMaterial{}, model).ok());
  std::mt19937 rng(seed);
  std::normal_distribution<float> gauss(0.0F, noise);
  positions = rest;
  for (Vec3 &p : positions) {
    // Fold the sheet over itself around x = 0.5 into a tight "S".
    const float angle = 6.0F * (p.x - 0.5F);
    const Vec3 folded{0.08F * std::sin(angle), 0.08F * (1.0F - std::cos(angle)), p.z};
    p = folded + Vec3{gauss(rng), gauss(rng), gauss(rng)};
  }
  return model;
}

std::vector<int64_t> keys_from_fixture(const Tensor &t) {
  std::vector<int64_t> keys;
  for (size_t i = 0; i + 1 < t.i32.size(); i += 2) {
    keys.push_back(int64_t{t.i32[i]} * (int64_t{1} << 31) + t.i32[i + 1]);
  }
  return keys;
}

} // namespace

TEST_CASE("triangle_closest_point is the closest point (vs dense sampling)") {
  std::mt19937 rng(3);
  for (int trial = 0; trial < 200; ++trial) {
    const Vec3d a = random_point(rng, 1.0);
    const Vec3d b = random_point(rng, 1.0);
    const Vec3d c = random_point(rng, 1.0);
    const Vec3d p = random_point(rng, 1.5);
    const ClosestPoint<double> cp = triangle_closest_point(a, b, c, p);
    const Vec3d from_bary = cp.bary.x * a + cp.bary.y * b + cp.bary.z * c;
    CHECK(length(from_bary - cp.point) < 1e-9);
    CHECK(cp.bary.x + cp.bary.y + cp.bary.z == doctest::Approx(1.0));
    double best = 1e30;
    const int steps = 60;
    for (int i = 0; i <= steps; ++i) {
      for (int j = 0; i + j <= steps; ++j) {
        const double v = static_cast<double>(i) / steps;
        const double w = static_cast<double>(j) / steps;
        best = std::min(best, length(p - (a + v * (b - a) + w * (c - a))));
      }
    }
    CHECK(length(p - cp.point) <= best + 1e-12);
  }
}

TEST_CASE("closest_point_edge_edge is the closest pair (vs dense sampling)") {
  std::mt19937 rng(5);
  for (int trial = 0; trial < 200; ++trial) {
    const Vec3d p1 = random_point(rng, 1.0);
    const Vec3d q1 = random_point(rng, 1.0);
    const Vec3d p2 = random_point(rng, 1.0);
    const Vec3d q2 = trial % 10 == 0 ? p2 + (q1 - p1) * 0.5 : random_point(rng, 1.0); // some parallel
    const EdgeEdgeClosest<double> c = closest_point_edge_edge(p1, q1, p2, q2, 1e-12);
    CHECK(c.s >= 0.0);
    CHECK(c.s <= 1.0);
    CHECK(c.t >= 0.0);
    CHECK(c.t <= 1.0);
    double best = 1e30;
    for (int i = 0; i <= 200; ++i) {
      for (int j = 0; j <= 200; ++j) {
        best = std::min(best, length((p1 + (i / 200.0) * (q1 - p1)) - (p2 + (j / 200.0) * (q2 - p2))));
      }
    }
    CHECK(c.dist <= best + 1e-9);
  }
}

TEST_CASE("contact filter matches upstream contact_filter_keys (golden)") {
  const TensorArchive fx = load_fixture("cloth_model.nta");
  ClothModel model;
  REQUIRE(build_cloth_model(vec3s(get(fx, "rest")), int_rows<3>(get(fx, "faces")), {}, ClothMaterial{}, model).ok());
  for (int rings = 1; rings <= 3; ++rings) {
    CAPTURE(rings);
    const ContactFilter filter = ContactFilter::build(model.faces, model.edges, model.vertex_count(), rings);
    CHECK(filter.vt_keys == keys_from_fixture(get(fx, "filter" + std::to_string(rings) + ".vt")));
    CHECK(filter.ee_keys == keys_from_fixture(get(fx, "filter" + std::to_string(rings) + ".ee")));
  }
}

TEST_CASE("hash-grid detection finds exactly the brute-force pair set") {
  for (const float radius : {0.005F, 0.02F, 0.05F}) {
    for (const int rings : {0, 1, 2}) {
      CAPTURE(radius);
      CAPTURE(rings);
      std::vector<Vec3> x;
      const ClothModel model = crumpled_sheet(14, 0.01F, 17, x);
      const ContactFilter filter = ContactFilter::build(model.faces, model.edges, x.size(), rings);
      DetectionInput in;
      in.positions = &x;
      in.faces = &model.faces;
      in.edges = &model.edges;
      in.filter = rings > 0 ? &filter : nullptr;
      in.radius = radius;
      ContactPairs grid;
      ContactPairs threaded;
      ContactPairs brute;
      detect_contacts(in, grid);
      detect_contacts(in, threaded, thread_parallel(8));
      detect_contacts_brute_force(in, brute);
      CHECK(brute.vt_count() > 0);
      CHECK(brute.ee_count() > 0);
      CHECK(grid.vt_vertex == brute.vt_vertex);
      CHECK(grid.vt_face == brute.vt_face);
      CHECK(grid.ee_a == brute.ee_a);
      CHECK(grid.ee_b == brute.ee_b);
      CHECK(threaded.vt_face == brute.vt_face);
      CHECK(threaded.ee_b == brute.ee_b);
    }
  }
}

TEST_CASE("count_intersections detects crossing triangles and nothing else") {
  // Two triangles, the second pierces the first.
  std::vector<Vec3> x = {{0, 0, 0}, {1, 0, 0}, {0, 0, 1}, {0.2F, -0.5F, 0.2F}, {0.2F, 0.5F, 0.2F}, {0.6F, 0.5F, 0.2F}};
  const std::vector<std::array<int32_t, 3>> faces = {{{0, 1, 2}}, {{3, 4, 5}}};
  const std::vector<std::array<int32_t, 2>> edges = {{{0, 1}}, {{1, 2}}, {{0, 2}}, {{3, 4}}, {{4, 5}}, {{3, 5}}};
  CHECK(count_intersections(x, faces, edges) > 0);
  for (size_t i = 3; i < 6; ++i) {
    x[i].y += 1.0F; // lift the second triangle clear
  }
  CHECK(count_intersections(x, faces, edges) == 0);
  // Touching (an endpoint exactly on the triangle) and grazing within float precision are not
  // intersections; a crossing 1 mm deep is.
  for (size_t i = 3; i < 6; ++i) {
    x[i].y -= 1.5F; // second triangle from y = -1 to y = 0: its top edge lies in the first's plane
  }
  CHECK(count_intersections(x, faces, edges) == 0);
  for (size_t i = 3; i < 6; ++i) {
    x[i].y += 1e-9F;
  }
  CHECK(count_intersections(x, faces, edges) == 0);
  for (size_t i = 3; i < 6; ++i) {
    x[i].y += 1e-3F;
  }
  CHECK(count_intersections(x, faces, edges) > 0);

  std::vector<Vec3> sheet;
  const ClothModel model = crumpled_sheet(10, 0.0F, 1, sheet);
  CHECK(count_intersections(model.rest, model.faces, model.edges) == 0);
}

TEST_CASE("contact filter rows hold exactly the excluded pairs, ascending") {
  ClothModel model;
  REQUIRE(make_grid_cloth(7, 0.3F, ClothMaterial{}, model).ok());
  for (const int rings : {1, 2}) {
    CAPTURE(rings);
    const ContactFilter filter = ContactFilter::build(model.faces, model.edges, model.vertex_count(), rings);
    const ContactFilter::Rows rows = filter.rows(model.vertex_count());
    REQUIRE(rows.vt_offsets.size() == model.vertex_count() + 1);
    REQUIRE(rows.ee_offsets.size() == model.edges.size() + 1);
    CHECK(rows.vt_faces.size() == filter.vt_keys.size());
    CHECK(rows.ee_others.size() == filter.ee_keys.size());
    for (size_t v = 0; v < model.vertex_count(); ++v) {
      for (auto k = static_cast<size_t>(rows.vt_offsets[v]); k < static_cast<size_t>(rows.vt_offsets[v + 1]); ++k) {
        CHECK(filter.excludes_vt(static_cast<int32_t>(v), rows.vt_faces[k]));
        if (k > static_cast<size_t>(rows.vt_offsets[v])) {
          CHECK(rows.vt_faces[k - 1] < rows.vt_faces[k]);
        }
      }
    }
    for (size_t e = 0; e < model.edges.size(); ++e) {
      for (auto k = static_cast<size_t>(rows.ee_offsets[e]); k < static_cast<size_t>(rows.ee_offsets[e + 1]); ++k) {
        CHECK(rows.ee_others[k] > static_cast<int32_t>(e));
        CHECK(filter.excludes_ee(static_cast<int32_t>(e), rows.ee_others[k]));
      }
    }
  }
}

TEST_CASE("layered cloth is intersection-free and dense in contacts") {
  ClothModel model;
  REQUIRE(make_layered_cloth(12, 0.2F, 3, 0.006F, 0.002F, 5, ClothMaterial{}, model).ok());
  CHECK(model.vertex_count() == 3 * 144);
  CHECK(count_intersections(model.rest, model.faces, model.edges) == 0);
  ContactPairs pairs;
  DetectionInput in;
  in.positions = &model.rest;
  in.faces = &model.faces;
  in.edges = &model.edges;
  in.radius = 0.02F;
  detect_contacts(in, pairs);
  CHECK(pairs.vt_count() > 1000);
  CHECK(pairs.ee_count() > 1000);
}
