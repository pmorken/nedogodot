#include <cmath>
#include <vector>

#include "skinning.h"
#include "test_support.h"

using namespace nedo;

namespace {

Affine rotation_z(float angle, const Vec3 &origin = {}) {
  Affine a;
  a.basis = {Vec3{std::cos(angle), std::sin(angle), 0}, Vec3{-std::sin(angle), std::cos(angle), 0}, Vec3{0, 0, 1}};
  a.origin = origin;
  return a;
}

} // namespace

TEST_CASE("linear blend skinning blends each vertex's bones by weight") {
  const std::vector<Vec3> rest = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {2, 2, 2}};
  SkinWeights w;
  w.influences = 2;
  // Vertex 0: bone 0 only. Vertex 1: half and half. Vertex 2: weights summing to 2 (normalised).
  // Vertex 3: no weight (keeps its rest position).
  w.bones = {0, 0, 0, 1, 1, 0, 0, 1};
  w.weights = {1.0F, 0.0F, 0.5F, 0.5F, 1.5F, 0.5F, 0.0F, 0.0F};
  Affine scale;
  scale.basis = {Vec3{2, 0, 0}, Vec3{0, 1, 0}, Vec3{0, 0, 3}}; // non-uniform
  scale.origin = {0, 0, 1};
  const std::vector<Affine> bones = {rotation_z(0.5F * 3.14159265F, {0, 0, 1}), scale};
  REQUIRE(w.validate(rest.size(), bones.size()).ok());
  std::vector<Vec3> out;
  skin_vertices(rest, w, bones, out);
  REQUIRE(out.size() == rest.size());
  auto near = [](const Vec3 &a, const Vec3 &b) { return length(a - b) <= 1e-5F; };
  CHECK(near(out[0], Vec3{0, 1, 1}));
  CHECK(near(out[1], (Vec3{-1, 0, 1} + Vec3{0, 1, 1}) * 0.5F));
  CHECK(near(out[2], (bones[1].apply(rest[2]) * 1.5F + bones[0].apply(rest[2]) * 0.5F) / 2.0F));
  CHECK((out[3].x == rest[3].x && out[3].y == rest[3].y && out[3].z == rest[3].z));
}

TEST_CASE("skin weights are validated against the mesh and the skeleton") {
  SkinWeights w;
  w.influences = 4;
  w.bones = {0, 1, 0, 0};
  w.weights = {0.5F, 0.5F, 0.0F, 0.0F};
  CHECK(w.validate(1, 2).ok());
  CHECK_FALSE(w.validate(1, 1).ok()); // bone 1 is weighted but missing
  CHECK_FALSE(w.validate(2, 2).ok()); // too few entries for two vertices
  w.bones[2] = 7;                     // out of range but unweighted: ignored
  CHECK(w.validate(1, 2).ok());
}
