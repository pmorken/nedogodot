#include <random>

#include "cloth_solver.h"
#include "colliders.h"

#include "test_support.h"
#include "thread_executor.h"

using namespace nedo;
using namespace nedo::test;

namespace {

// Analytic signed distance in local space, independent of the implementation under test.
float reference_sdf(const Collider &c, const Vec3 &q) {
  switch (c.shape) {
  case ColliderShape::Plane:
    return dot(normalized(c.plane_normal), q) - c.plane_d;
  case ColliderShape::Sphere:
    return length(q) - c.radius;
  case ColliderShape::Capsule:
    return length(q - Vec3{0, std::clamp(q.y, -c.half_height, c.half_height), 0}) - c.radius;
  case ColliderShape::Box: {
    const Vec3 d{std::fabs(q.x) - c.half_extents.x, std::fabs(q.y) - c.half_extents.y,
                 std::fabs(q.z) - c.half_extents.z};
    const Vec3 outside = vmax(d, Vec3{});
    return length(outside) + std::min(std::max({d.x, d.y, d.z}), 0.0F);
  }
  }
  return 0.0F;
}

RigidTransform rotated_pose(float angle, float scale, const Vec3 &origin) {
  // Rotation about the axis (1, 1, 0)/sqrt(2), times uniform scale.
  const Vec3 axis = normalized(Vec3{1, 1, 0});
  const float c = std::cos(angle);
  const float s = std::sin(angle);
  auto rotate = [&](const Vec3 &v) { return v * c + cross(axis, v) * s + axis * (dot(axis, v) * (1 - c)); };
  RigidTransform t;
  t.basis = {rotate({1, 0, 0}) * scale, rotate({0, 1, 0}) * scale, rotate({0, 0, 1}) * scale};
  t.origin = origin;
  return t;
}

std::vector<Collider> all_shapes() {
  Collider plane;
  plane.shape = ColliderShape::Plane;
  plane.plane_normal = {0, 1, 0};
  plane.plane_d = 0.1F;
  Collider sphere;
  sphere.shape = ColliderShape::Sphere;
  sphere.radius = 0.3F;
  Collider capsule;
  capsule.shape = ColliderShape::Capsule;
  capsule.radius = 0.2F;
  capsule.half_height = 0.4F;
  Collider box;
  box.shape = ColliderShape::Box;
  box.half_extents = {0.3F, 0.2F, 0.5F};
  return {plane, sphere, capsule, box};
}

} // namespace

TEST_CASE("collider closest surface matches analytic SDFs under rotation, scale and translation") {
  std::mt19937 rng(21);
  std::uniform_real_distribution<float> u(-1.2F, 1.2F);
  for (Collider c : all_shapes()) {
    CAPTURE(static_cast<int>(c.shape));
    const RigidTransform pose = rotated_pose(0.7F, 1.5F, {0.2F, -0.3F, 0.4F});
    for (int i = 0; i < 500; ++i) {
      const Vec3 x{u(rng), u(rng), u(rng)};
      const SurfaceHit hit = closest_surface(c, pose, x);
      const float expected = reference_sdf(c, pose.inverse_apply(x)) * pose.scale();
      CHECK(hit.signed_distance == doctest::Approx(expected).epsilon(1e-4).scale(1.0));
      CHECK(length(hit.normal) == doctest::Approx(1.0F).epsilon(1e-5));
      // The closest point lies on the surface.
      CHECK(std::fabs(reference_sdf(c, pose.inverse_apply(hit.point))) < 1e-4F);
    }
  }
}

TEST_CASE("collider margin inflates the surface") {
  Collider sphere = all_shapes()[1];
  sphere.margin = 0.05F;
  const SurfaceHit hit = closest_surface(sphere, RigidTransform{}, {1, 0, 0});
  CHECK(hit.signed_distance == doctest::Approx(1.0F - 0.3F - 0.05F));
}

TEST_CASE("body planes carry the surface motion of a moving collider") {
  Collider sphere = all_shapes()[1];
  sphere.previous.origin = {0, 0, 0};
  sphere.current.origin = {0.01F, 0, 0};
  BodyPlanes planes;
  build_body_planes({sphere}, {{0, 1, 0}, {0, -1, 0}}, planes);
  REQUIRE(planes.shapes == 1);
  for (size_t v = 0; v < 2; ++v) {
    CHECK(planes.displacement[v].x == doctest::Approx(0.01F));
    CHECK(planes.displacement[v].y == doctest::Approx(0.0F).scale(1e-6));
  }
  // Closest point is on the sphere at the *current* pose.
  CHECK(planes.points[0].x == doctest::Approx(0.01F).epsilon(0.05));
}

TEST_CASE("cloth draped over a sphere stays outside it and does not self-intersect") {
  TensorArchive archive;
  REQUIRE(archive.load_file(NEDO_WEIGHTS_PATH).ok());
  NetworkWeights weights;
  REQUIRE(weights.load(archive).ok());

  // 15 x 15 sheet, 0.6 m wide, 5 cm above a 0.2 m sphere resting on a ground plane.
  const int n = 15;
  std::vector<Vec3> rest;
  std::vector<std::array<int32_t, 3>> faces;
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      rest.emplace_back(-0.3F + 0.6F * static_cast<float>(i) / (n - 1), 0.25F,
                        -0.3F + 0.6F * static_cast<float>(j) / (n - 1));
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
  SolverConfig config;
  config.iterations = 8;
  ClothSolver solver(model, weights, PhysicsParams{}, config);
  solver.set_parallel(thread_parallel(16));

  Collider sphere;
  sphere.shape = ColliderShape::Sphere;
  sphere.radius = 0.2F;
  Collider ground;
  ground.shape = ColliderShape::Plane;
  ground.plane_d = -0.2F;
  const std::vector<Collider> colliders = {sphere, ground};
  StepControl control;
  control.colliders = &colliders;

  for (int s = 0; s < 240; ++s) { // 0.8 s
    solver.step(control);
  }
  float min_gap = 1e9F;
  for (const Vec3 &p : solver.positions()) {
    REQUIRE(std::isfinite(p.x + p.y + p.z));
    min_gap = std::min(min_gap, length(p) - sphere.radius);
    CHECK(p.y > -0.2F - 0.002F);
  }
  CHECK(min_gap > -0.002F); // never deeper than the contact radius
  CHECK(count_intersections(solver.positions(), model.faces, model.edges) == 0);
  // The centre vertex rests on top of the sphere.
  const Vec3 &centre = solver.positions()[static_cast<size_t>((n / 2) * n + n / 2)];
  CHECK(centre.y == doctest::Approx(0.2F).epsilon(0.05));
}

// Regression (found by the rig smoke test): upstream's default filter_rings = 2 leaves pairs within
// two rings unprotected by DAT, so a coarse sheet draped over a sphere develops local fold-through
// intersections (~step 96 here). With filter_rings = 1 every non-adjacent pair is protected.
TEST_CASE("filter_rings = 1 keeps a coarse sheet draped over a sphere intersection-free") {
  TensorArchive archive;
  REQUIRE(archive.load_file(NEDO_WEIGHTS_PATH).ok());
  NetworkWeights weights;
  REQUIRE(weights.load(archive).ok());
  const int n = 23;
  const float size = 0.8F;
  std::vector<Vec3> rest;
  std::vector<std::array<int32_t, 3>> faces;
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      rest.emplace_back(-size / 2 + size * static_cast<float>(i) / (n - 1), 0.6F,
                        -size / 2 + size * static_cast<float>(j) / (n - 1));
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
  Collider sphere;
  sphere.shape = ColliderShape::Sphere;
  sphere.radius = 0.18F;
  sphere.previous.origin = sphere.current.origin = {0, 0.18F, 0};
  Collider ground;
  ground.shape = ColliderShape::Plane;
  const std::vector<Collider> colliders = {sphere, ground};
  SolverConfig config;
  config.iterations = 6;
  config.filter_rings = 1;
  ClothSolver solver(model, weights, PhysicsParams{}, config);
  solver.set_parallel(thread_parallel(16));
  StepControl control;
  control.colliders = &colliders;
  for (int s = 0; s < 120; ++s) {
    solver.step(control);
    REQUIRE(count_intersections(solver.positions(), model.faces, model.edges) == 0);
  }
}

TEST_CASE("double-precision body planes agree with the float path") {
  std::vector<Collider> colliders = all_shapes();
  for (Collider &c : colliders) {
    c.margin = 0.01F;
    c.current = rotated_pose(0.4F, 1.2F, {0.1F, 0.2F, -0.1F});
    c.previous = rotated_pose(0.35F, 1.2F, {0.08F, 0.2F, -0.1F});
  }
  std::mt19937 rng(3);
  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
  std::vector<Vec3> positions(500);
  for (Vec3 &p : positions) {
    p = Vec3{dist(rng), dist(rng), dist(rng)};
  }
  BodyPlanes single;
  build_body_planes(colliders, positions, single);
  BodyPlanesReference reference;
  build_body_planes_reference(colliders, positions, reference);
  REQUIRE(reference.points.size() == single.points.size());
  double worst = 0.0;
  for (size_t i = 0; i < single.points.size(); ++i) {
    for (const Vec3d &d :
         {Vec3d(single.points[i]) - reference.points[i], Vec3d(single.normals[i]) - reference.normals[i],
          Vec3d(single.displacement[i]) - reference.displacement[i]}) {
      worst = std::max({worst, std::fabs(d.x), std::fabs(d.y), std::fabs(d.z)});
    }
  }
  CHECK(worst < 1e-4); // float rounding, amplified only near edges / centres
}
