#include "cloth_energy.h"
#include "cloth_model.h"
#include "mesh_builders.h"

#include "test_support.h"

#include <random>

using namespace nedo;
using namespace nedo::test;

namespace {

ClothModel load_model() {
  const TensorArchive fx = load_fixture("cloth_model.nta");
  const auto &m = get(fx, "material").f32;
  ClothMaterial material;
  material.density = m.at(0);
  material.tri_ke = m.at(1);
  material.tri_ka = m.at(2);
  material.edge_ke = m.at(3);
  material.friction = m.at(4);
  ClothModel model;
  const Status s = build_cloth_model(vec3s(get(fx, "rest")), int_rows<3>(get(fx, "faces")), mask(get(fx, "pinned")),
                                     material, model);
  INFO(s.message());
  REQUIRE(s.ok());
  return model;
}

PhysicsParams load_params(const TensorArchive &fx) {
  const auto &p = get(fx, "physics").f32;
  PhysicsParams params;
  params.dt = p.at(0);
  params.gravity = p.at(1);
  params.body_contact_radius = p.at(2);
  params.body_contact_stiffness = p.at(3);
  params.friction_eps = p.at(4);
  return params;
}

std::vector<Vec3d> to_double(const std::vector<Vec3> &v) {
  std::vector<Vec3d> out(v.size());
  std::transform(v.begin(), v.end(), out.begin(), [](const Vec3 &p) { return Vec3d(p); });
  return out;
}

} // namespace

TEST_CASE("cloth model matches upstream ModelBuilder (golden)") {
  const ClothModel model = load_model();
  const TensorArchive fx = load_fixture("cloth_model.nta");
  CHECK(model.edges == int_rows<2>(get(fx, "expected.edges")));
  CHECK(model.hinges == int_rows<4>(get(fx, "expected.bending_indices")));

  std::vector<float> dm;
  for (const auto &d : model.dm_inverse) {
    dm.insert(dm.end(), d.begin(), d.end());
  }
  CHECK(closeness(dm, get(fx, "expected.dm_inverse").f32, 1e-4, 1e-5) <= 1.0);
  CHECK(closeness(model.face_area, get(fx, "expected.face_area").f32, 0.0, 1e-5) <= 1.0);
  CHECK(closeness(model.vertex_mass, get(fx, "expected.vertex_mass").f32, 0.0, 1e-5) <= 1.0);
  CHECK(closeness(model.bending_weight, get(fx, "expected.bending_weight").f32, 0.0, 1e-5) <= 1.0);
  CHECK(closeness(model.rest_edge_length, get(fx, "expected.rest_edge_length").f32, 0.0, 1e-6) <= 1.0);
}

TEST_CASE("cloth model rejects invalid input") {
  const std::vector<Vec3> rest = {{0, 0, 0}, {1, 0, 0}, {0, 0, 1}, {1, 0, 1}};
  ClothModel model;
  SUBCASE("degenerate triangle") {
    const std::vector<Vec3> line = {{0, 0, 0}, {1, 0, 0}, {2, 0, 0}};
    CHECK_FALSE(build_cloth_model(line, {{{0, 1, 2}}}, {}, {}, model).ok());
  }
  SUBCASE("index out of range") { CHECK_FALSE(build_cloth_model(rest, {{{0, 1, 7}}}, {}, {}, model).ok()); }
  SUBCASE("non-manifold edge") {
    const std::vector<Vec3> fan = {{0, 0, 0}, {1, 0, 0}, {0, 0, 1}, {0, 1, 0}, {0, -1, 0}};
    CHECK_FALSE(build_cloth_model(fan, {{{0, 1, 2}}, {{0, 1, 3}}, {{0, 1, 4}}}, {}, {}, model).ok());
  }
  SUBCASE("pinned mask size") { CHECK_FALSE(build_cloth_model(rest, {{{0, 1, 2}}}, {1, 0}, {}, model).ok()); }
  SUBCASE("valid quad") {
    REQUIRE(build_cloth_model(rest, {{{0, 2, 1}}, {{1, 2, 3}}}, {}, {}, model).ok());
    CHECK(model.edges.size() == 5);
    CHECK(model.hinges.size() == 1);
  }
}

TEST_CASE("cloth energy and gradient match upstream Warp kernels (golden)") {
  const ClothModel model = load_model();
  for (const char *name : {"cloth_energy_free.nta", "cloth_energy_compressed.nta", "cloth_energy_body.nta"}) {
    const std::string case_name = name;
    CAPTURE(case_name);
    const TensorArchive fx = load_fixture(name);
    const PhysicsParams params = load_params(fx);
    BodyPlanes body;
    const BodyPlanes *body_ptr = nullptr;
    if (fx.has("body.points")) {
      body.shapes = get(fx, "body.points").dim(1);
      body.points = vec3s(get(fx, "body.points"));
      body.displacement = vec3s(get(fx, "body.displacement"));
      body.normals = vec3s(get(fx, "body.normals"));
      body_ptr = &body;
    }
    const auto x = vec3s(get(fx, "x"));
    const auto inertial = vec3s(get(fx, "inertial"));
    const auto current = vec3s(get(fx, "current"));

    std::vector<Vec3> gradient;
    cloth_gradient(model, params, x, inertial, current, body_ptr, gradient);
    const auto &expected = get(fx, "expected.gradient").f32;
    double scale = 0.0;
    for (const float v : expected) {
      scale = std::max(scale, static_cast<double>(std::fabs(v)));
    }
    CHECK(closeness(flatten(gradient), expected, 1e-5 * scale, 1e-4) <= 1.0);

    const EnergyTerms terms = cloth_energy(model, params, x, inertial, current, body_ptr);
    const auto &expected_terms = get(fx, "expected.terms").f32;
    for (int t = 0; t < kTetElasticity; ++t) { // upstream's 8 cloth terms
      CAPTURE(t);
      CHECK(terms[static_cast<size_t>(t)] ==
            doctest::Approx(expected_terms.at(static_cast<size_t>(t))).epsilon(1e-4).scale(1e-6));
    }
  }
}

TEST_CASE("cloth gradient matches central finite differences of the energy") {
  const ClothModel model = load_model();
  const TensorArchive fx = load_fixture("cloth_energy_body.nta");
  PhysicsParams params = load_params(fx);
  params.external_acceleration = {1.5F, -0.5F, 2.0F}; // exercise the (non-upstream) wind term too
  auto x = to_double(vec3s(get(fx, "x")));
  const auto inertial = to_double(vec3s(get(fx, "inertial")));
  const auto current = to_double(vec3s(get(fx, "current")));

  // Friction uses a lagged load, so it is not an exact gradient: test contact without friction.
  ClothModel frictionless = model;
  frictionless.material.friction = 0.0F;
  BodyPlanes body;
  body.shapes = get(fx, "body.points").dim(1);
  body.points = vec3s(get(fx, "body.points"));
  body.displacement = vec3s(get(fx, "body.displacement"));
  body.normals = vec3s(get(fx, "body.normals"));

  for (const BodyPlanes *b : {static_cast<const BodyPlanes *>(nullptr), static_cast<const BodyPlanes *>(&body)}) {
    CAPTURE(b != nullptr);
    std::vector<Vec3d> gradient;
    cloth_gradient(frictionless, params, x, inertial, current, b, gradient);
    const double h = 1e-7;
    double worst = 0.0;
    for (size_t v = 0; v < x.size(); ++v) {
      for (int k = 0; k < 3; ++k) {
        const double saved = x[v][k];
        x[v][k] = saved + h;
        const double plus = total(cloth_energy(frictionless, params, x, inertial, current, b));
        x[v][k] = saved - h;
        const double minus = total(cloth_energy(frictionless, params, x, inertial, current, b));
        x[v][k] = saved;
        const double fd = (plus - minus) / (2 * h);
        worst = std::max(worst, std::fabs(fd - gradient[v][k]) / (1e-3 + std::fabs(gradient[v][k])));
      }
    }
    CHECK(worst < 1e-3);
  }
}

TEST_CASE("flat cloth at rest with no motion has only gravity in its gradient") {
  // Upstream bending has no rest angle (energy is measured from flat), so use a flat sheet.
  std::vector<Vec3> rest;
  std::vector<std::array<int32_t, 3>> faces;
  const int n = 6;
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      rest.emplace_back(0.1F * static_cast<float>(i), 0.0F, 0.1F * static_cast<float>(j));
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
  PhysicsParams params;
  std::vector<Vec3> gradient;
  cloth_gradient(model, params, rest, rest, rest, nullptr, gradient);
  for (size_t v = 0; v < rest.size(); ++v) {
    // Float round-off in the elastic terms is ~1e-7; gravity force is ~1e-3.
    CHECK(std::fabs(gradient[v].x) < 1e-5);
    CHECK(std::fabs(gradient[v].y - params.gravity * model.vertex_mass[v]) < 1e-5);
    CHECK(std::fabs(gradient[v].z) < 1e-5);
  }
  const EnergyTerms terms = cloth_energy(model, params, rest, rest, rest, nullptr);
  CHECK(terms[kInertia] == 0.0);
  CHECK(std::fabs(terms[kBending]) < 1e-12);
}

namespace {

// One right triangle with legs of 1 m (area 0.5), no gravity, inertia neutralised by x == inertial.
struct SingleTriangle {
  ClothModel model;
  PhysicsParams params;
  SingleTriangle() {
    const std::vector<Vec3> rest = {{0, 0, 0}, {1, 0, 0}, {0, 0, 1}};
    REQUIRE(build_cloth_model(rest, {{{0, 2, 1}}}, {}, ClothMaterial{}, model).ok());
    params.gravity = 0.0F;
  }
  // Uniformly scaled copy of the rest triangle: F = s * Q with Q orthonormal, so det(F^T F) = s^4.
  [[nodiscard]] std::vector<Vec3d> scaled(double s) const {
    std::vector<Vec3d> x;
    for (const Vec3 &p : model.rest) {
      x.push_back(Vec3d(p) * s);
    }
    return x;
  }
  [[nodiscard]] double stretching(const std::vector<Vec3d> &x) const {
    return cloth_energy(model, params, x, x, x, nullptr)[kStretching];
  }
};

} // namespace

TEST_CASE("stretching energy of a triangle collapsed to a point uses the C1 extension") {
  const SingleTriangle tri;
  const std::vector<Vec3d> point(3, Vec3d(0.3, 0.2, 0.1));
  const double mu = 10.0;
  const double bulk = 30.0;
  const double slope = (bulk * (1e-10 - 1.0) - mu) / 2e-10;
  const double expected =
      0.5 * (0.5 * mu * (0.0 - 2e-10) + 0.5 * bulk * (1e-10 - 1.0) * (1e-10 - 1.0) + slope * -1e-20);
  CHECK(tri.stretching(point) == doctest::Approx(expected).epsilon(1e-12));

  std::vector<Vec3d> gradient;
  cloth_gradient(tri.model, tri.params, point, point, point, nullptr, gradient);
  for (const Vec3d &g : gradient) {
    CHECK(length(g) == 0.0);
  }
}

TEST_CASE("stretching energy is C1 across the det = 1e-20 extension threshold") {
  const SingleTriangle tri;
  const double s_star = 1e-5; // det = s^4 = 1e-20
  const double h = 1e-9;
  // Energy is continuous at the threshold...
  const double below = tri.stretching(tri.scaled(s_star * (1 - 1e-9)));
  const double above = tri.stretching(tri.scaled(s_star * (1 + 1e-9)));
  CHECK(std::fabs(above - below) < 1e-9);
  // ...and so is its derivative with respect to the scale.
  auto slope_at = [&](double s) {
    return (tri.stretching(tri.scaled(s + h * s)) - tri.stretching(tri.scaled(s - h * s))) / (2 * h * s);
  };
  const double d_below = slope_at(s_star * 0.999);
  const double d_above = slope_at(s_star * 1.001);
  CHECK(d_above == doctest::Approx(d_below).epsilon(1e-2));
}

namespace {

struct ContactCase {
  ClothModel model;
  PhysicsParams params;
  ContactPairs pairs;
  std::vector<Vec3> x;
  std::vector<Vec3> current;
};

ContactCase load_contact_case() {
  const TensorArchive fx = load_fixture("cloth_contact.nta");
  ContactCase c;
  const auto &p = get(fx, "contact").f32;
  ClothMaterial material;
  material.friction = p.at(2);
  material.cloth_friction = p.at(3);
  REQUIRE(build_cloth_model(vec3s(get(fx, "rest")), int_rows<3>(get(fx, "faces")), {}, material, c.model).ok());
  c.params.cloth_contact_radius = p.at(0);
  c.params.cloth_contact_stiffness = p.at(1);
  c.params.edge_epsilon = p.at(4);
  c.params.dt = p.at(5);
  c.params.friction_eps = p.at(6);
  for (const auto &row : int_rows<2>(get(fx, "vt"))) {
    c.pairs.vt_vertex.push_back(row[0]);
    c.pairs.vt_face.push_back(row[1]);
  }
  for (const auto &row : int_rows<2>(get(fx, "ee"))) {
    c.pairs.ee_a.push_back(row[0]);
    c.pairs.ee_b.push_back(row[1]);
  }
  c.x = vec3s(get(fx, "x"));
  c.current = vec3s(get(fx, "current"));
  return c;
}

} // namespace

TEST_CASE("cloth self-contact gradient and energy match upstream Warp kernels (golden)") {
  const ContactCase c = load_contact_case();
  std::vector<Vec3> with_contact;
  std::vector<Vec3> without_contact;
  cloth_gradient(c.model, c.params, c.x, c.x, c.current, nullptr, with_contact, &c.pairs);
  cloth_gradient(c.model, c.params, c.x, c.x, c.current, nullptr, without_contact, nullptr);
  std::vector<Vec3> contact_only(c.x.size());
  for (size_t v = 0; v < c.x.size(); ++v) {
    contact_only[v] = with_contact[v] - without_contact[v];
  }
  const TensorArchive fx = load_fixture("cloth_contact.nta");
  const auto &expected = get(fx, "expected.contact_gradient").f32;
  double scale = 0.0;
  for (const float v : expected) {
    scale = std::max(scale, static_cast<double>(std::fabs(v)));
  }
  CHECK(closeness(flatten(contact_only), expected, 1e-4 * scale, 1e-3) <= 1.0);

  const EnergyTerms terms = cloth_energy(c.model, c.params, c.x, c.x, c.current, nullptr, &c.pairs);
  const auto &expected_terms = get(fx, "expected.cloth_terms").f32;
  CHECK(terms[kClothContact] == doctest::Approx(expected_terms.at(0)).epsilon(1e-4));
  CHECK(terms[kClothFriction] == doctest::Approx(expected_terms.at(1)).epsilon(1e-4));
}

TEST_CASE("cloth self-contact gradient matches finite differences (frictionless, double)") {
  ContactCase c = load_contact_case();
  c.model.material.cloth_friction = 0.0F;
  std::vector<Vec3d> x = to_double(c.x);
  const std::vector<Vec3d> current = to_double(c.current);
  std::vector<Vec3d> gradient;
  cloth_gradient(c.model, c.params, x, x, current, nullptr, gradient, &c.pairs);
  auto contact_energy = [&](const std::vector<Vec3d> &p) {
    return cloth_energy(c.model, c.params, p, p, current, nullptr, &c.pairs)[kClothContact];
  };
  std::vector<Vec3d> elastic;
  cloth_gradient(c.model, c.params, x, x, current, nullptr, elastic, nullptr);
  const double h = 1e-7;
  double worst = 0.0;
  for (size_t v = 0; v < x.size(); ++v) {
    for (int k = 0; k < 3; ++k) {
      const double saved = x[v][k];
      x[v][k] = saved + h;
      const double plus = contact_energy(x);
      x[v][k] = saved - h;
      const double minus = contact_energy(x);
      x[v][k] = saved;
      const double analytic = gradient[v][k] - elastic[v][k];
      worst = std::max(worst, std::fabs((plus - minus) / (2 * h) - analytic) / (1e-2 + std::fabs(analytic)));
    }
  }
  CHECK(worst < 1e-3);
}

TEST_CASE("cloth self-contact is inactive beyond the contact radius and with zero stiffness") {
  ContactCase c = load_contact_case();
  c.params.cloth_contact_radius = 1e-4F; // layers are ~1 cm apart
  CHECK(cloth_energy(c.model, c.params, c.x, c.x, c.current, nullptr, &c.pairs)[kClothContact] == 0.0);
  c.params.cloth_contact_radius = 0.03F;
  c.params.cloth_contact_stiffness = 0.0F;
  CHECK(cloth_energy(c.model, c.params, c.x, c.x, c.current, nullptr, &c.pairs)[kClothContact] == 0.0);
}

TEST_CASE("attachment springs: energy and gradient match finite differences") {
  ClothModel model;
  REQUIRE(make_grid_cloth(5, 0.1F, ClothMaterial{}, model).ok());
  std::mt19937 rng(11);
  std::uniform_real_distribution<float> jitter(-0.01F, 0.01F);
  std::vector<Vec3d> x(model.vertex_count());
  for (size_t v = 0; v < x.size(); ++v) {
    x[v] = Vec3d(model.rest[v] + Vec3{jitter(rng), jitter(rng), jitter(rng)});
  }
  const std::vector<Vec3d> inertial = x;
  Attachments springs;
  springs.add(0, {0.01F, 0.02F, -0.01F}, 50.0F);
  springs.add(7, {0.05F, 0.1F, 0.03F}, 300.0F);
  springs.add(7, {0.06F, 0.0F, 0.02F}, 100.0F);                              // a vertex held by two springs
  springs.add(12, {0.3F, 0.2F, 0.1F}, 200.0F, 0.02F);                        // capped, stretched beyond its reach
  springs.add(18, model.rest[18] + Vec3{0.002F, 0.0F, 0.0F}, 200.0F, 0.05F); // capped, within it
  const PhysicsParams params;

  // A capped spring beyond its reach: energy k r (|d| - r / 2).
  Attachments capped;
  capped.add(12, {0.3F, 0.2F, 0.1F}, 200.0F, 0.02F);
  const double far = length(x[12] - Vec3d(Vec3{0.3F, 0.2F, 0.1F}));
  CHECK(far > 0.02);
  CHECK(cloth_energy(model, params, x, x, x, nullptr, nullptr, &capped)[kAttachment] ==
        doctest::Approx(200.0 * double(0.02F) * (far - 0.5 * double(0.02F))));

  // Energy of a single spring: 0.5 k |x - t|^2.
  Attachments one;
  one.add(0, {0.01F, 0.02F, -0.01F}, 50.0F);
  const Vec3d d = x[0] - Vec3d(Vec3{0.01F, 0.02F, -0.01F});
  CHECK(cloth_energy(model, params, x, inertial, x, nullptr, nullptr, &one)[kAttachment] ==
        doctest::Approx(0.5 * 50.0 * dot(d, d)));

  std::vector<Vec3d> with;
  std::vector<Vec3d> without;
  cloth_gradient(model, params, x, inertial, x, nullptr, with, nullptr, &springs);
  cloth_gradient(model, params, x, inertial, x, nullptr, without);
  const double h = 1e-7;
  double worst = 0.0;
  for (size_t v = 0; v < x.size(); ++v) {
    for (int k = 0; k < 3; ++k) {
      const double saved = x[v][k];
      x[v][k] = saved + h;
      const double plus = cloth_energy(model, params, x, inertial, x, nullptr, nullptr, &springs)[kAttachment];
      x[v][k] = saved - h;
      const double minus = cloth_energy(model, params, x, inertial, x, nullptr, nullptr, &springs)[kAttachment];
      x[v][k] = saved;
      const double fd = (plus - minus) / (2 * h);
      const double analytic = with[v][k] - without[v][k];
      worst = std::max(worst, std::fabs(fd - analytic) / (1e-3 + std::fabs(analytic)));
    }
  }
  CHECK(worst < 1e-5);
  // Vertices without springs are unaffected.
  CHECK(with[1][0] == without[1][0]);
}
