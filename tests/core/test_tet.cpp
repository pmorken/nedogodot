#include <algorithm>
#include <cmath>
#include <map>
#include <set>

#include "cloth_elements.h"
#include "cloth_energy.h"
#include "test_support.h"
#include "tet_meshes.h"
#include "tet_model.h"

using namespace nedo;
using namespace nedo::test;

namespace {

struct TetCase {
  ClothModel model;
  PhysicsParams params;
  std::vector<Vec3> x, inertial, current;
};

TetCase load_tet_case(const std::string &name) {
  const TensorArchive box = load_fixture("tet_box.nta");
  const TensorArchive fx = load_fixture("tet_energy_" + name + ".nta");
  const auto &m = get(fx, "material").f32;
  TetMaterial material;
  material.young_modulus = m.at(0);
  material.poisson_ratio = m.at(1);
  material.lame_shift = m.at(2) != 0.0F;
  material.density = m.at(3);
  TetOverrides overrides;
  overrides.density = get(fx, "density").f32;
  overrides.stiffness_scale = get(fx, "stiffness_scale").f32;
  TetCase c;
  const Status s =
      build_tet_model(vec3s(get(box, "rest")), int_rows<4>(get(box, "tets")), {}, material, c.model, overrides);
  INFO(s.message());
  REQUIRE(s.ok());
  const auto &p = get(fx, "physics").f32;
  c.params.dt = p.at(0);
  c.params.gravity = p.at(1);
  c.x = vec3s(get(fx, "x"));
  c.inertial = vec3s(get(fx, "inertial"));
  c.current = vec3s(get(fx, "current"));
  return c;
}

double tet_det(const std::vector<Vec3d> &x, const std::array<int32_t, 4> &t) {
  const Vec3d a = x[static_cast<size_t>(t[0])];
  return dot(x[static_cast<size_t>(t[1])] - a,
             cross(x[static_cast<size_t>(t[2])] - a, x[static_cast<size_t>(t[3])] - a));
}

std::vector<Vec3d> widen(const std::vector<Vec3> &v) {
  std::vector<Vec3d> out;
  out.reserve(v.size());
  for (const Vec3 &p : v) {
    out.emplace_back(p);
  }
  return out;
}

} // namespace

TEST_CASE("tet box matches upstream _cuboid_tets (golden)") {
  const TensorArchive box = load_fixture("tet_box.nta");
  const auto &cells = get(box, "cells").i32;
  TetMesh mesh;
  REQUIRE(make_tet_box(cells.at(0), cells.at(1), cells.at(2), get(box, "cell_size").f32.at(0), mesh).ok());
  CHECK(mesh.tets == int_rows<4>(get(box, "tets")));
  CHECK(flatten(mesh.vertices) == get(box, "rest").f32);
}

TEST_CASE("tet model matches upstream TetModelBuilder (golden)") {
  for (const char *name : {"shift", "noshift"}) {
    CAPTURE(name);
    const TetCase c = load_tet_case(name);
    const TensorArchive fx = load_fixture(std::string("tet_energy_") + name + ".nta");
    const auto &lame = get(fx, "expected.lame").f32;
    CHECK(c.model.tet_mu == doctest::Approx(lame.at(0)).epsilon(1e-6));
    CHECK(c.model.tet_lambda == doctest::Approx(lame.at(1)).epsilon(1e-6));
    CHECK(c.model.faces == int_rows<3>(get(fx, "expected.faces")));
    CHECK(c.model.face_tet == get(fx, "expected.face_tet").i32);
    CHECK(c.model.edges == int_rows<2>(get(fx, "expected.edges")));
    CHECK(c.model.graph_edges == int_rows<2>(get(fx, "expected.graph_edges")));
    CHECK(c.model.hinges.empty());
    std::vector<float> dm;
    for (const auto &d : c.model.tet_dm_inverse) {
      dm.insert(dm.end(), d.begin(), d.end());
    }
    CHECK(closeness(dm, get(fx, "expected.tet_dm_inverse").f32, 1e-3, 1e-5) <= 1.0);
    CHECK(closeness(c.model.tet_volume, get(fx, "expected.tet_volume").f32, 0.0, 1e-6) <= 1.0);
    CHECK(closeness(c.model.tet_weight, get(fx, "expected.tet_weight").f32, 0.0, 1e-6) <= 1.0);
    CHECK(closeness(c.model.vertex_mass, get(fx, "expected.vertex_mass").f32, 0.0, 1e-5) <= 1.0);
    CHECK(closeness(c.model.rest_edge_length, get(fx, "expected.rest_edge_length").f32, 0.0, 1e-6) <= 1.0);
  }
}

TEST_CASE("tet energy and gradient match upstream TetEnergy on a partly inverted box (golden)") {
  for (const char *name : {"shift", "noshift"}) {
    CAPTURE(name);
    const TetCase c = load_tet_case(name);
    const TensorArchive fx = load_fixture(std::string("tet_energy_") + name + ".nta");
    // The fixture really does contain inverted tets.
    const std::vector<Vec3d> xd = widen(c.x);
    int inverted = 0;
    for (const auto &t : c.model.tets) {
      inverted += tet_det(xd, t) < 0.0 ? 1 : 0;
    }
    CHECK(inverted > 0);

    std::vector<Vec3> gradient;
    cloth_gradient(c.model, c.params, c.x, c.inertial, c.current, nullptr, gradient);
    const auto &expected = get(fx, "expected.gradient").f32;
    double scale = 0.0;
    for (const float v : expected) {
      scale = std::max(scale, static_cast<double>(std::fabs(v)));
    }
    CHECK(closeness(flatten(gradient), expected, 1e-5 * scale, 1e-4) <= 1.0);

    const EnergyTerms terms = cloth_energy(c.model, c.params, c.x, c.inertial, c.current, nullptr);
    const auto &expected_terms = get(fx, "expected.terms").f32;
    for (int t = 0; t < kTetElasticity; ++t) {
      CAPTURE(t);
      CHECK(terms[static_cast<size_t>(t)] ==
            doctest::Approx(expected_terms.at(static_cast<size_t>(t))).epsilon(1e-4).scale(1e-6));
    }
    CHECK(terms[kTetElasticity] == doctest::Approx(get(fx, "expected.tet_energy").f32.at(0)).epsilon(1e-4));
  }
}

TEST_CASE("tet gradient matches central finite differences of the energy (double)") {
  const TetCase c = load_tet_case("shift");
  const std::vector<Vec3d> x = widen(c.x);
  const std::vector<Vec3d> inertial = widen(c.inertial);
  const std::vector<Vec3d> current = widen(c.current);
  std::vector<Vec3d> gradient;
  cloth_gradient(c.model, c.params, x, inertial, current, nullptr, gradient);
  const double h = 1e-7;
  double worst = 0.0;
  double scale = 0.0;
  for (const Vec3d &g : gradient) {
    scale = std::max({scale, std::fabs(g.x), std::fabs(g.y), std::fabs(g.z)});
  }
  for (size_t v = 0; v < x.size(); v += 3) {
    for (int k = 0; k < 3; ++k) {
      std::vector<Vec3d> plus = x;
      std::vector<Vec3d> minus = x;
      plus[v][k] += h;
      minus[v][k] -= h;
      const double fd = (total(cloth_energy(c.model, c.params, plus, inertial, current, nullptr)) -
                         total(cloth_energy(c.model, c.params, minus, inertial, current, nullptr))) /
                        (2.0 * h);
      worst = std::max(worst, std::fabs(fd - gradient[v][k]));
    }
  }
  CHECK(worst <= 1e-5 * scale);
}

TEST_CASE("a tet model at rest has zero elastic energy and gradient") {
  TetMesh mesh;
  REQUIRE(make_tet_box(3, 2, 2, 0.05F, mesh).ok());
  for (const bool shift : {true, false}) {
    CAPTURE(shift);
    TetMaterial material;
    material.lame_shift = shift;
    ClothModel model;
    REQUIRE(build_tet_model(mesh.vertices, mesh.tets, {}, material, model).ok());
    PhysicsParams params;
    params.gravity = 0.0F;
    const std::vector<Vec3d> rest = widen(mesh.vertices);
    std::vector<Vec3d> gradient;
    cloth_gradient(model, params, rest, rest, rest, nullptr, gradient);
    double worst = 0.0;
    for (const Vec3d &g : gradient) {
      worst = std::max({worst, std::fabs(g.x), std::fabs(g.y), std::fabs(g.z)});
    }
    // Only float rounding of the rest matrices remains: far below the force at 1% strain on a
    // 5 cm cell.
    const double force_at_1_percent = static_cast<double>(model.tet_mu) * 0.01 * 0.05 * 0.05;
    CHECK(worst <= 1e-4 * force_at_1_percent);
    CHECK(std::fabs(cloth_energy(model, params, rest, rest, rest, nullptr)[kTetElasticity]) <= 1e-12);
  }
}

TEST_CASE("an inverted tet recovers under gradient descent on its elastic energy") {
  const std::vector<Vec3> rest = {{0, 0, 0}, {0.1F, 0, 0}, {0, 0.1F, 0}, {0, 0, 0.1F}};
  ClothModel model;
  REQUIRE(build_tet_model(rest, {{0, 1, 2, 3}}, {}, TetMaterial{}, model).ok());
  std::vector<Vec3d> x = widen(rest);
  x[3].z = -0.05; // pushed through the opposite face
  REQUIRE(tet_det(x, model.tets[0]) < 0.0);
  const auto &dm = model.tet_dm_inverse[0];
  const double mu = model.tet_mu;
  const double lambda = model.tet_lambda;
  const double weight = model.tet_weight[0];
  const double energy_inverted =
      elements::tet_elasticity(x[0], x[1], x[2], x[3], dm, weight, mu, lambda, true, false).value;
  CHECK(std::isfinite(energy_inverted));
  // Plain gradient descent with a step below 1 / (Lipschitz bound of the force).
  const double step = 0.2 / ((mu + lambda) * weight / (0.1 * 0.1));
  for (int it = 0; it < 2000 && tet_det(x, model.tets[0]) <= 0.0; ++it) {
    const auto e = elements::tet_elasticity(x[0], x[1], x[2], x[3], dm, weight, mu, lambda, false, true);
    for (size_t c = 0; c < 4; ++c) {
      x[c] -= step * e.g[c];
    }
  }
  CHECK(tet_det(x, model.tets[0]) > 0.0);
  CHECK(elements::tet_elasticity(x[0], x[1], x[2], x[3], dm, weight, mu, lambda, true, false).value < energy_inverted);
}

TEST_CASE("tet model rejects invalid input") {
  const std::vector<Vec3> rest = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {2, 2, 2}};
  ClothModel model;
  TetMaterial material;
  CHECK_FALSE(build_tet_model(rest, {{0, 2, 1, 3}}, {}, material, model).ok()); // negative volume
  CHECK_FALSE(build_tet_model(rest, {{0, 1, 2, 9}}, {}, material, model).ok()); // out of range
  CHECK_FALSE(build_tet_model(rest, {{0, 1, 1, 3}}, {}, material, model).ok()); // repeated vertex
  CHECK_FALSE(build_tet_model(rest, {{0, 1, 2, 3}}, {}, material, model).ok()); // vertex 4 in no tet
  const std::vector<Vec3> four(rest.begin(), rest.begin() + 4);
  CHECK(build_tet_model(four, {{0, 1, 2, 3}}, {}, material, model).ok());
  material.poisson_ratio = 0.5F;
  CHECK_FALSE(build_tet_model(four, {{0, 1, 2, 3}}, {}, material, model).ok());
  material.poisson_ratio = 0.0F;
  material.lame_shift = false; // lambda = 0
  CHECK_FALSE(build_tet_model(four, {{0, 1, 2, 3}}, {}, material, model).ok());
  material.lame_shift = true;
  CHECK(build_tet_model(four, {{0, 1, 2, 3}}, {}, material, model).ok());
  TetOverrides wrong;
  wrong.density = {1.0F, 2.0F};
  CHECK_FALSE(build_tet_model(four, {{0, 1, 2, 3}}, {}, TetMaterial{}, model, wrong).ok());
}

TEST_CASE("generated tet ball is a valid, closed, round solid") {
  for (const int resolution : {2, 4, 8, 13}) { // 13 rounds up to 14
    CAPTURE(resolution);
    const float radius = 0.15F;
    TetMesh mesh;
    REQUIRE(make_tet_ball(radius, resolution, mesh).ok());
    ClothModel model;
    const Status s = build_tet_model(mesh.vertices, mesh.tets, {}, TetMaterial{}, model);
    INFO(s.message());
    REQUIRE(s.ok());
    double volume = 0.0;
    for (const float v : model.tet_volume) {
      volume += v;
    }
    const double sphere = 4.0 / 3.0 * 3.14159265358979 * radius * radius * radius;
    CHECK(volume == doctest::Approx(sphere).epsilon(resolution >= 8 ? 0.05 : 0.3));
    // Well-shaped: no slivers at the cube's former corners.
    const auto [smallest, largest] = std::minmax_element(model.tet_volume.begin(), model.tet_volume.end());
    CHECK(*largest / *smallest < 1.5F);
    const auto side = static_cast<size_t>(resolution + resolution % 2 + 1);
    CHECK(mesh.vertices.size() == side * side * side);
    // Closed surface: every boundary edge has two boundary faces; genus 0 (V - E + F = 2).
    std::map<std::pair<int32_t, int32_t>, int> edge_faces;
    std::set<int32_t> surface_vertices;
    for (const auto &f : model.faces) {
      for (size_t c = 0; c < 3; ++c) {
        const int32_t a = f[c];
        const int32_t b = f[(c + 1) % 3];
        ++edge_faces[{std::min(a, b), std::max(a, b)}];
        surface_vertices.insert(a);
      }
    }
    bool closed = true;
    for (const auto &[edge, count] : edge_faces) {
      closed = closed && count == 2;
    }
    CHECK(closed);
    CHECK(static_cast<long>(surface_vertices.size()) - static_cast<long>(edge_faces.size()) +
              static_cast<long>(model.faces.size()) ==
          2);
    // Every surface vertex lies on the sphere, every other one inside it.
    for (size_t v = 0; v < mesh.vertices.size(); ++v) {
      const float r = length(mesh.vertices[v]);
      if (surface_vertices.count(static_cast<int32_t>(v)) != 0) {
        CHECK(r == doctest::Approx(radius).epsilon(1e-5));
      } else {
        CHECK(r < radius * 0.999F);
      }
    }
  }
}

TEST_CASE("tet box and ball reject invalid parameters") {
  TetMesh mesh;
  CHECK_FALSE(make_tet_box(0, 1, 1, 0.1F, mesh).ok());
  CHECK_FALSE(make_tet_box(1, 1, 1, 0.0F, mesh).ok());
  CHECK_FALSE(make_tet_ball(0.0F, 8, mesh).ok());
  CHECK_FALSE(make_tet_ball(0.1F, 1, mesh).ok());
}
