// Contact damping (Phase 11 chunk 6): a dashpot on each collider contact's normal motion
// (ClothModel::contact_damping, a ratio per vertex).
#include <algorithm>
#include <cmath>
#include <random>

#include "cloth_energy.h"
#include "cloth_solver.h"
#include "colliders.h"
#include "test_support.h"
#include "tet_meshes.h"
#include "tet_model.h"
#include "thread_executor.h"

using namespace nedo;
using namespace nedo::test;

namespace {

TetMesh small_box() {
  TetMesh mesh;
  REQUIRE(make_tet_box(3, 2, 2, 0.05F, mesh).ok());
  return mesh;
}

ClothModel box_model(const TetMesh &mesh, float friction) {
  TetMaterial material;
  material.friction = friction;
  ClothModel model;
  REQUIRE(build_tet_model(mesh.vertices, mesh.tets, {}, material, model).ok());
  return model;
}

// The box resting in a floor at y = 0 (its vertices' gaps across the barrier radius, so most are
// in contact) and a step's motion: current random about the floor, x moved from it, the floor's
// plane moving a little too (body.displacement).
struct Contact {
  std::vector<Vec3d> current;
  std::vector<Vec3d> x;
  BodyPlanes planes;
};

Contact random_contact(const ClothModel &model, const PhysicsParams &params) {
  std::mt19937 rng(11);
  const double radius = params.body_contact_radius;
  std::uniform_real_distribution<double> gap(-0.5 * radius, 1.5 * radius);
  std::uniform_real_distribution<double> motion(-0.5 * radius, 0.5 * radius);
  std::uniform_real_distribution<float> tilt(-0.2F, 0.2F);
  Contact c;
  double lowest = INFINITY;
  for (const Vec3 &p : model.rest) {
    lowest = std::min(lowest, static_cast<double>(p.y));
  }
  for (const Vec3 &p : model.rest) {
    Vec3d at(p);
    at.y -= lowest;
    if (at.y < 1e-6) {
      at.y = gap(rng); // the bottom layer within reach of the floor
    }
    c.current.push_back(at);
    c.x.push_back(at + Vec3d(motion(rng), motion(rng), motion(rng)));
  }
  c.planes.shapes = 1;
  for (size_t v = 0; v < model.rest.size(); ++v) {
    const Vec3 normal = normalized(Vec3{tilt(rng), 1.0F, tilt(rng)});
    c.planes.normals.push_back(normal);
    c.planes.points.push_back(Vec3{static_cast<float>(c.current[v].x), 0.0F, static_cast<float>(c.current[v].z)});
    c.planes.displacement.push_back(Vec3{0.0F, static_cast<float>(0.2 * motion(rng)), 0.0F});
  }
  return c;
}

// `model` with every vertex's contact damping ratio `zeta` (0: none, the field left empty).
ClothModel damped(ClothModel model, float zeta) {
  if (zeta > 0.0F) {
    model.contact_damping.assign(model.vertex_count(), zeta);
  }
  return model;
}

const NetworkWeights &weights() {
  static const NetworkWeights w = [] {
    TensorArchive archive;
    REQUIRE(archive.load_file(NEDO_WEIGHTS_PATH).ok());
    NetworkWeights loaded;
    REQUIRE(loaded.load(archive).ok());
    return loaded;
  }();
  return w;
}

// A stiff, heavily damped ball (radius 0.1 m, 1 MPa, internal_damping 10) dropped from 0.2 m onto
// a floor at y = 0 at 300 Hz, with NedoSoftBody3D's collider stiffness: the highest its centroid
// rises above its radius after it first comes down to the floor (negative: it never lifts off).
double rebound(float collider_damping) {
  const float radius = 0.1F;
  TetMesh mesh;
  REQUIRE(make_tet_ball(radius, 4, mesh).ok());
  for (Vec3 &p : mesh.vertices) {
    p.y += radius + 0.2F;
  }
  TetMaterial material;
  material.young_modulus = 1.0e6F;
  material.internal_damping = 10.0F;
  ClothModel model;
  REQUIRE(build_tet_model(mesh.vertices, mesh.tets, {}, material, model).ok());
  model = damped(model, collider_damping);
  PhysicsParams physics;
  physics.body_contact_stiffness = 1.0e4F;
  SolverConfig config;
  config.iterations = 15;
  config.self_collision = false;
  ClothSolver solver(model, weights(), physics, config);
  solver.set_parallel(thread_parallel(16));
  Collider floor;
  floor.shape = ColliderShape::Plane;
  const std::vector<Collider> colliders = {floor};
  StepControl control;
  control.colliders = &colliders;
  auto centroid_height = [&] {
    double sum = 0.0;
    for (const Vec3 &p : solver.positions()) {
      sum += static_cast<double>(p.y);
    }
    return sum / static_cast<double>(solver.positions().size());
  };
  bool landed = false;
  double previous = centroid_height();
  double highest = -1.0;
  for (int s = 0; s < 300; ++s) { // 1 s
    solver.step(control);
    const double h = centroid_height();
    if (!landed && h > previous && h < radius + 0.01) {
      landed = true; // the first time it turns back up, at the floor
    }
    if (landed) {
      highest = std::max(highest, h - radius);
    }
    previous = h;
  }
  REQUIRE(landed);
  return highest;
}

} // namespace

TEST_CASE("contact damping: without it the gradient and energy are unchanged, with it a term of its own") {
  const ClothModel model = box_model(small_box(), 0.6F);
  PhysicsParams params;
  params.body_contact_stiffness = 1.0e4F;
  const Contact c = random_contact(model, params);
  std::vector<Vec3d> plain;
  cloth_gradient(model, params, c.x, c.current, c.current, &c.planes, plain);
  const EnergyTerms plain_terms = cloth_energy(model, params, c.x, c.current, c.current, &c.planes);
  CHECK(plain_terms[kContactDamping] == 0.0);

  // Damped vertices but every third (each vertex its own ratio).
  ClothModel some = damped(model, 2.0F);
  for (size_t v = 0; v < some.contact_damping.size(); v += 3) {
    some.contact_damping[v] = 0.0F;
  }
  std::vector<Vec3d> with;
  cloth_gradient(some, params, c.x, c.current, c.current, &c.planes, with);
  const EnergyTerms damped_terms = cloth_energy(some, params, c.x, c.current, c.current, &c.planes);
  CHECK(damped_terms[kContactDamping] > 0.0);
  for (int t = 0; t < kTermCount; ++t) {
    if (t != kContactDamping) {
      CHECK(damped_terms[t] == plain_terms[t]); // the other terms as they were
    }
  }
  // Only damped vertices in contact feel it, and only along their contact's normal.
  int touched = 0;
  for (size_t v = 0; v < with.size(); ++v) {
    const Vec3d extra = with[v] - plain[v];
    const double gap = dot(c.x[v] - Vec3d(c.planes.points[v]), Vec3d(c.planes.normals[v]));
    if (gap >= static_cast<double>(params.body_contact_radius) || some.contact_damping[v] == 0.0F) {
      CHECK(length(extra) == 0.0);
      continue;
    }
    ++touched;
    CHECK(length(cross(extra, Vec3d(c.planes.normals[v]))) <= 1e-9 * std::max(1.0, length(extra)));
  }
  CHECK(touched > 4);
}

TEST_CASE("contact damping gradient is the energy's, its coefficient lagged (double)") {
  // The coefficient depends on the penetration at x and is held fixed in the gradient (as
  // friction's load). x fixed, the energy's dependence on the step's start is the damping's alone
  // (frictionless, the inertia's target given apart), and holds the coefficient fixed: so the
  // damping's gradient in x is minus the energy's derivative in the step's start.
  const ClothModel off = box_model(small_box(), 0.0F);
  // Ratios 1-4 across the vertices.
  ClothModel model = damped(off, 1.0F);
  for (size_t v = 0; v < model.contact_damping.size(); ++v) {
    model.contact_damping[v] = 1.0F + static_cast<float>(v % 4);
  }
  PhysicsParams params;
  params.body_contact_stiffness = 1.0e4F;
  const Contact c = random_contact(model, params);
  std::vector<Vec3d> with;
  std::vector<Vec3d> without;
  cloth_gradient(model, params, c.x, c.current, c.current, &c.planes, with);
  cloth_gradient(off, params, c.x, c.current, c.current, &c.planes, without);
  double scale = 0.0;
  for (size_t v = 0; v < with.size(); ++v) {
    scale = std::max(scale, length(with[v] - without[v]));
  }
  REQUIRE(scale > 0.0);
  const double h = 1e-9;
  double worst = 0.0;
  for (size_t v = 0; v < c.x.size(); ++v) {
    for (int k = 0; k < 3; ++k) {
      std::vector<Vec3d> plus = c.current;
      std::vector<Vec3d> minus = c.current;
      plus[v][k] += h;
      minus[v][k] -= h;
      const double fd = (cloth_energy(model, params, c.x, c.current, plus, &c.planes)[kContactDamping] -
                         cloth_energy(model, params, c.x, c.current, minus, &c.planes)[kContactDamping]) /
                        (2.0 * h);
      worst = std::max(worst, std::fabs(-fd - (with[v][k] - without[v][k])));
    }
  }
  CHECK(worst <= 1e-6 * scale);

  // The coefficient: c = 2 zeta sqrt(k' m), k' = 2 k p / radius, zeta the vertex's own.
  for (size_t v = 0; v < c.x.size(); ++v) {
    const Vec3d n(c.planes.normals[v]);
    const double gap = dot(c.x[v] - Vec3d(c.planes.points[v]), n);
    const double radius = params.body_contact_radius;
    if (gap >= radius) {
      continue;
    }
    const double slope = 2.0 * params.body_contact_stiffness * (radius - gap) / radius;
    const double coefficient = 2.0 * model.contact_damping[v] * std::sqrt(slope * model.vertex_mass[v]);
    const double normal_motion = dot(c.x[v] - c.current[v] - Vec3d(c.planes.displacement[v]), n);
    const Vec3d expected = (coefficient * normal_motion / params.dt) * n;
    CHECK(length(with[v] - without[v] - expected) <= 1e-9 * std::max(1.0, length(expected)));
  }
}

TEST_CASE("contact damping resists motion against the collider, not motion with it") {
  const ClothModel off = box_model(small_box(), 0.6F);
  const ClothModel model = damped(off, 2.0F);
  PhysicsParams params;
  params.body_contact_stiffness = 1.0e4F;
  Contact c = random_contact(model, params);
  std::vector<Vec3d> with;
  std::vector<Vec3d> without;
  cloth_gradient(model, params, c.x, c.current, c.current, &c.planes, with);
  cloth_gradient(off, params, c.x, c.current, c.current, &c.planes, without);
  double work = 0.0;
  for (size_t v = 0; v < with.size(); ++v) {
    work += dot(with[v] - without[v], c.x[v] - c.current[v] - Vec3d(c.planes.displacement[v]));
  }
  CHECK(work > 0.0); // it takes energy out

  // Each vertex moving with its collider (and sliding along it): no damping force.
  for (size_t v = 0; v < c.x.size(); ++v) {
    const Vec3d n(c.planes.normals[v]);
    const Vec3d slide = Vec3d(0.001, 0.0, -0.0007);
    c.x[v] = c.current[v] + Vec3d(c.planes.displacement[v]) + (slide - dot(slide, n) * n);
  }
  cloth_gradient(model, params, c.x, c.current, c.current, &c.planes, with);
  cloth_gradient(off, params, c.x, c.current, c.current, &c.planes, without);
  for (size_t v = 0; v < with.size(); ++v) {
    CHECK(length(with[v] - without[v]) <= 1e-5); // the planes' float rounding (1 um normal: 0.03)
  }
  CHECK(cloth_energy(model, params, c.x, c.current, c.current, &c.planes)[kContactDamping] <= 1e-15);
}

TEST_CASE("merge_models keeps each part's contact damping, 0 for undamped parts") {
  const TetMesh mesh = small_box();
  const ClothModel plain = box_model(mesh, 0.6F);
  const ClothModel a = damped(plain, 3.0F);
  const ClothModel b = damped(plain, 10.0F);
  ClothModel merged;
  std::vector<size_t> offsets;
  REQUIRE(merge_models({&a, &plain, &b}, merged, &offsets).ok());
  const size_t n = plain.vertex_count();
  REQUIRE(merged.contact_damping.size() == 3 * n);
  for (size_t v = 0; v < n; ++v) {
    CHECK(merged.contact_damping[offsets[0] + v] == 3.0F);
    CHECK(merged.contact_damping[offsets[1] + v] == 0.0F);
    CHECK(merged.contact_damping[offsets[2] + v] == 10.0F);
  }
  REQUIRE(merge_models({&plain, &plain}, merged).ok());
  CHECK(merged.contact_damping.empty()); // none damped: none
}

TEST_CASE("contact damping stops a stiff, damped ball bouncing off the floor's contact") {
  // Measured: 20 mm without, 11 mm at 1, 1 mm at 3, never above its radius from 10 up.
  const double plain = rebound(0.0F);
  const double some = rebound(1.0F);
  const double damped = rebound(10.0F);
  MESSAGE("rebound above the radius: " << plain << " m without, " << some << " m at 1, " << damped << " m at 10");
  CHECK(plain > 0.015);
  CHECK(some < 0.7 * plain);
  CHECK(damped < 0.0);
}
