#include <random>

#include "cloth_model.h"
#include "contact_detection.h"
#include "dat.h"

#include "test_support.h"

using namespace nedo;
using namespace nedo::test;

namespace {

struct DatCase {
  ClothModel model;
  std::vector<Vec3> x;
  std::vector<Vec3> proposed;
  ContactSnapshot snapshot;
  DatParams params;
};

DatCase load_dat_case(const std::string &name) {
  const TensorArchive fx = load_fixture(name);
  DatCase c;
  REQUIRE(build_cloth_model(vec3s(get(fx, "rest")), int_rows<3>(get(fx, "faces")), {}, ClothMaterial{}, c.model).ok());
  c.x = vec3s(get(fx, "x"));
  c.proposed = vec3s(get(fx, "proposed"));
  c.snapshot.reference = c.x;
  for (const auto &row : int_rows<2>(get(fx, "vt"))) {
    c.snapshot.pairs.vt_vertex.push_back(row[0]);
    c.snapshot.pairs.vt_face.push_back(row[1]);
  }
  for (const auto &row : int_rows<2>(get(fx, "ee"))) {
    c.snapshot.pairs.ee_a.push_back(row[0]);
    c.snapshot.pairs.ee_b.push_back(row[1]);
  }
  const auto &p = get(fx, "params").f32;
  c.params.query_radius = p.at(0);
  c.params.gamma = p.at(1);
  return c;
}

} // namespace

TEST_CASE("DAT projection matches upstream Warp kernels (golden)") {
  for (const char *name : {"dat_push.nta", "dat_random.nta"}) {
    const std::string case_name = name;
    CAPTURE(case_name);
    const DatCase c = load_dat_case(name);
    REQUIRE(count_intersections(c.x, c.model.faces, c.model.edges) == 0);
    Dat dat(c.params);
    std::vector<Vec3> out;
    const DatResult result = dat.project(c.model, c.snapshot, c.proposed, c.x, out);
    const TensorArchive fx = load_fixture(name);
    CHECK(closeness(dat.fractions(), get(fx, "expected.fractions").f32, 1e-5, 1e-4) <= 1.0);
    CHECK(closeness(flatten(out), get(fx, "expected.positions").f32, 1e-6, 1e-5) <= 1.0);
    CHECK(result.needs_refresh == (get(fx, "expected.refresh").i32.at(0) != 0));
    CHECK(count_intersections(out, c.model.faces, c.model.edges) == 0);
  }
}

TEST_CASE("DAT leaves an unobstructed update untouched") {
  DatCase c = load_dat_case("dat_random.nta");
  c.params.query_radius = 1.0F; // budget far larger than the step
  std::vector<Vec3> proposed = c.x;
  for (Vec3 &p : proposed) {
    p.x += 1e-4F; // rigid translation: no pair gets closer
  }
  Dat dat(c.params);
  std::vector<Vec3> out;
  const DatResult result = dat.project(c.model, c.snapshot, proposed, c.x, out);
  CHECK_FALSE(result.needs_refresh);
  CHECK(result.truncated_vertices == 0);
  CHECK(closeness(flatten(out), flatten(proposed), 1e-7, 0.0) <= 1.0);
}

TEST_CASE("DAT keeps a sheet intersection-free under 300 random colliding updates") {
  DatCase c = load_dat_case("dat_push.nta");
  const ContactFilter filter = ContactFilter::build(c.model.faces, c.model.edges, c.x.size(), 1);
  DetectionInput in;
  in.faces = &c.model.faces;
  in.edges = &c.model.edges;
  in.filter = &filter;
  in.radius = c.params.query_radius;
  std::vector<Vec3> x = c.x;
  auto redetect = [&] {
    in.positions = &x;
    c.snapshot.reference = x;
    detect_contacts(in, c.snapshot.pairs);
  };
  redetect();

  std::mt19937 rng(99);
  std::normal_distribution<float> gauss(0.0F, 0.004F);
  Dat dat(c.params);
  std::vector<Vec3> proposed(x.size());
  std::vector<Vec3> out;
  size_t refreshes = 0;
  size_t truncations = 0;
  for (int step = 0; step < 300; ++step) {
    for (size_t v = 0; v < x.size(); ++v) {
      // Squeeze the layers together (top down, bottom up) with jitter.
      const float squeeze = x[v].y > 0.006F ? -0.004F : 0.004F;
      proposed[v] = x[v] + Vec3{gauss(rng), gauss(rng) + squeeze, gauss(rng)};
    }
    const DatResult result = dat.project(c.model, c.snapshot, proposed, x, out);
    truncations += result.truncated_vertices;
    x = out;
    REQUIRE(count_intersections(x, c.model.faces, c.model.edges) == 0);
    if (result.needs_refresh) {
      ++refreshes;
      redetect();
    }
  }
  CHECK(refreshes > 0);
  CHECK(truncations > 0);
}

TEST_CASE("plane_truncation_t stops a point before crossing the plane") {
  const Vec3 n{0, 1, 0};
  const Vec3 plane{0, 0, 0};
  // Moving from y = 1 to y = -1 crosses at t = 0.5; gamma shortens that.
  CHECK(separators::plane_truncation_t({0, 1, 0}, {0, -2, 0}, n, plane, 0.85F, 0.0F) == doctest::Approx(0.425F));
  // Moving away is never truncated.
  CHECK(separators::plane_truncation_t({0, 1, 0}, {0, 2, 0}, n, plane, 0.85F, 0.0F) == 1.0F);
  // Already on the wrong side and moving deeper: frozen.
  CHECK(separators::plane_truncation_t({0, -1, 0}, {0, -1, 0}, n, plane, 0.85F, 0.0F) == 0.0F);
}
