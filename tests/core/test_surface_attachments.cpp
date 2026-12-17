#include "surface_attachments.h"

#include <algorithm>
#include <cmath>
#include <random>

#include "test_support.h"

using namespace nedo;
using namespace nedo::test;

namespace {

// A closed octahedron around the origin, radius 0.1, wound counter-clockwise seen from outside.
void octahedron(std::vector<Vec3> &vertices, std::vector<std::array<int32_t, 3>> &faces) {
  vertices = {{0.1F, 0, 0}, {-0.1F, 0, 0}, {0, 0.1F, 0}, {0, -0.1F, 0}, {0, 0, 0.1F}, {0, 0, -0.1F}};
  faces = {{0, 2, 4}, {2, 1, 4}, {1, 3, 4}, {3, 0, 4}, {2, 0, 5}, {1, 2, 5}, {3, 1, 5}, {0, 3, 5}};
}

} // namespace

TEST_CASE("surface attachment targets match upstream attachment_targets (golden)") {
  const TensorArchive fx = load_fixture("attachment_targets.nta");
  const std::vector<Vec3> surface = vec3s(get(fx, "surface"));
  const auto corners = int_rows<3>(get(fx, "corners"));
  const std::vector<Vec3> weights = vec3s(get(fx, "barycentric"));
  const std::vector<Vec3> offsets = vec3s(get(fx, "offsets"));
  const std::vector<Vec3> expected = vec3s(get(fx, "expected"));
  REQUIRE(corners.size() == expected.size());
  float worst = 0.0F;
  for (size_t i = 0; i < corners.size(); ++i) {
    SurfaceBinding b;
    b.corners = corners[i];
    b.barycentric = weights[i];
    b.offset = offsets[i];
    worst = std::max(worst, length(surface_target(surface, b) - expected[i]));
  }
  CHECK(worst < 1e-6F);
}

TEST_CASE("binding to a surface keeps each vertex where it is, and moves it with the surface") {
  std::vector<Vec3> surface;
  std::vector<std::array<int32_t, 3>> faces;
  octahedron(surface, faces);
  std::mt19937 rng(4);
  std::uniform_real_distribution<float> u(-0.15F, 0.15F);
  std::vector<int32_t> vertices;
  std::vector<Vec3> positions;
  for (int32_t i = 0; i < 50; ++i) {
    vertices.push_back(100 + i);
    positions.emplace_back(u(rng), u(rng), u(rng));
  }
  std::vector<SurfaceBinding> bindings;
  REQUIRE(bind_to_surface(vertices, positions, surface, faces, bindings).ok());
  REQUIRE(bindings.size() == positions.size());
  float worst = 0.0F;
  for (size_t i = 0; i < bindings.size(); ++i) {
    CHECK(bindings[i].vertex == vertices[i]);
    const Vec3 &w = bindings[i].barycentric;
    CHECK(std::fabs(w.x + w.y + w.z - 1.0F) < 1e-5F);
    CHECK(std::min({w.x, w.y, w.z}) >= -1e-6F);
    worst = std::max(worst, length(surface_target(surface, bindings[i]) - positions[i]));
  }
  CHECK(worst < 1e-6F);

  // A rigid motion of the surface (rotation about a tilted axis, then a shift) moves the targets
  // with it.
  const float angle = 0.7F;
  const Vec3 axis = normalized(Vec3{0.3F, 1.0F, -0.2F});
  const Vec3 shift{0.4F, -0.1F, 0.25F};
  const auto rotate = [&](const Vec3 &p) {
    return p * std::cos(angle) + cross(axis, p) * std::sin(angle) + axis * (dot(axis, p) * (1.0F - std::cos(angle)));
  };
  std::vector<Vec3> moved;
  for (const Vec3 &p : surface) {
    moved.push_back(rotate(p) + shift);
  }
  worst = 0.0F;
  for (size_t i = 0; i < bindings.size(); ++i) {
    worst = std::max(worst, length(surface_target(moved, bindings[i]) - (rotate(positions[i]) + shift)));
  }
  CHECK(worst < 1e-5F);
}

TEST_CASE("binding fails on a surface without triangles or a vertex that is not finite") {
  std::vector<Vec3> surface;
  std::vector<std::array<int32_t, 3>> faces;
  octahedron(surface, faces);
  std::vector<SurfaceBinding> bindings;
  CHECK_FALSE(bind_to_surface({0}, {Vec3{}}, surface, {}, bindings).ok());
  CHECK_FALSE(bind_to_surface({0}, {Vec3{NAN, 0, 0}}, surface, faces, bindings).ok());
  CHECK_FALSE(bind_to_surface({0, 1}, {Vec3{}}, surface, faces, bindings).ok());
}

TEST_CASE("the best rigid motion between two point sets is recovered exactly") {
  std::mt19937 rng(9);
  std::uniform_real_distribution<float> u(-0.2F, 0.2F);
  std::vector<Vec3> from;
  for (int i = 0; i < 20; ++i) {
    from.emplace_back(u(rng), u(rng), u(rng));
  }
  // Rotations up to and past a half turn (the quaternion's sign must not matter).
  for (const float angle : {0.0F, 0.3F, 1.7F, 3.1F}) {
    const Vec3 axis = normalized(Vec3{-0.4F, 0.8F, 0.45F});
    const Vec3 shift{0.35F, -0.2F, 0.6F};
    std::vector<Vec3> to;
    for (const Vec3 &p : from) {
      to.push_back(p * std::cos(angle) + cross(axis, p) * std::sin(angle) +
                   axis * (dot(axis, p) * (1.0F - std::cos(angle))) + shift);
    }
    const RigidTransform fit = fit_rigid_motion(from, to);
    float worst = 0.0F;
    for (size_t i = 0; i < from.size(); ++i) {
      worst = std::max(worst, length(fit.apply(from[i]) - to[i]));
    }
    CAPTURE(angle);
    CHECK(worst < 1e-5F);
    CHECK(std::fabs(fit.scale() - 1.0F) < 1e-5F);
  }
  // One point, or points on a line: the shift of their centres, no rotation.
  const RigidTransform one = fit_rigid_motion({Vec3{0.1F, 0, 0}}, {Vec3{0.1F, 0.5F, 0}});
  CHECK(length(one.apply(Vec3{0.1F, 0, 0}) - Vec3{0.1F, 0.5F, 0}) < 1e-6F);
  CHECK(length(one.basis[0] - Vec3{1, 0, 0}) < 1e-6F);
  const RigidTransform line = fit_rigid_motion({Vec3{0, 0, 0}, Vec3{0.1F, 0, 0}, Vec3{0.2F, 0, 0}},
                                               {Vec3{0, 0.3F, 0}, Vec3{0.1F, 0.3F, 0}, Vec3{0.2F, 0.3F, 0}});
  CHECK(length(line.apply(Vec3{0.1F, 0, 0}) - Vec3{0.1F, 0.3F, 0}) < 1e-6F);
}
