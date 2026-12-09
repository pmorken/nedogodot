#include <random>

#include "cloth_energy.h"
#include "gradient_gather.h"
#include "mesh_builders.h"
#include "tet_meshes.h"
#include "tet_model.h"

#include "test_support.h"

using namespace nedo;

TEST_CASE("gradient gather: index lists every element corner once, ascending per vertex") {
  ClothModel model;
  REQUIRE(make_grid_cloth(6, 0.5F, ClothMaterial{}, model).ok());
  const GradientGather gather = build_gradient_gather(model);
  REQUIRE(gather.offsets.size() == model.vertex_count() + 1);
  CHECK(gather.slot_count == 3 * model.faces.size() + 4 * model.hinges.size());
  CHECK(gather.slots.size() == gather.slot_count);
  std::vector<int> seen(gather.slot_count, 0);
  for (size_t v = 0; v < model.vertex_count(); ++v) {
    for (auto k = static_cast<size_t>(gather.offsets[v]); k < static_cast<size_t>(gather.offsets[v + 1]); ++k) {
      const auto slot = static_cast<size_t>(gather.slots[k]);
      ++seen[slot];
      if (k > static_cast<size_t>(gather.offsets[v])) {
        CHECK(gather.slots[k - 1] < gather.slots[k]);
      }
      // The slot belongs to an element that really has v as that corner.
      const int32_t owner = slot < gather.face_slots
                                ? model.faces[slot / 3][slot % 3]
                                : model.hinges[(slot - gather.face_slots) / 4][(slot - gather.face_slots) % 4];
      CHECK(owner == static_cast<int32_t>(v));
    }
  }
  CHECK(std::all_of(seen.begin(), seen.end(), [](int c) { return c == 1; }));
}

namespace {

// The elastic part of cloth_gradient at a crumpled state equals the base terms plus the gathered
// element slots, bit for bit.
void check_gather_matches(const ClothModel &model, std::vector<Vec3> x) {
  PhysicsParams params;
  std::vector<Vec3> expected;
  cloth_gradient(model, params, x, x, x, nullptr, expected); // inertia vanishes at x == inertial

  std::vector<Vec3> gradient(x.size());
  for (size_t i = 0; i < x.size(); ++i) {
    const float mass = model.vertex_mass[i];
    gradient[i] = mass * (x[i] - x[i]) / (params.dt * params.dt);
    gradient[i].y += params.gravity * mass;
    gradient[i] -= mass * params.external_acceleration;
  }
  std::vector<Vec3> slots;
  element_gradients(model, x, slots);
  gather_gradients(build_gradient_gather(model), slots, gradient);
  for (size_t i = 0; i < x.size(); ++i) {
    CHECK(gradient[i].x == expected[i].x);
    CHECK(gradient[i].y == expected[i].y);
    CHECK(gradient[i].z == expected[i].z);
  }
}

} // namespace

TEST_CASE("gradient gather: reproduces cloth_gradient elastic terms bit for bit") {
  ClothModel model;
  REQUIRE(make_grid_cloth(9, 0.4F, ClothMaterial{}, model).ok());
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> jitter(-0.03F, 0.03F);
  std::vector<Vec3> x = model.rest;
  for (Vec3 &p : x) {
    p += Vec3{jitter(rng), jitter(rng) * 3.0F, jitter(rng)}; // crumpled: stretched, compressed, bent
  }
  check_gather_matches(model, x);
}

TEST_CASE("gradient gather: tet slots follow the face and hinge slots and reproduce the tet gradient") {
  TetMesh mesh;
  REQUIRE(make_tet_ball(0.1F, 4, mesh).ok());
  ClothModel model;
  REQUIRE(build_tet_model(mesh.vertices, mesh.tets, {}, TetMaterial{}, model).ok());
  const GradientGather gather = build_gradient_gather(model);
  CHECK(gather.face_slots == 3 * model.faces.size());
  CHECK(gather.tet_slots == gather.face_slots + 4 * model.hinges.size());
  CHECK(gather.slot_count == gather.tet_slots + 4 * model.tets.size());
  CHECK(gather.slots.size() == gather.slot_count);
  for (size_t v = 0; v < model.vertex_count(); ++v) {
    for (auto k = static_cast<size_t>(gather.offsets[v]); k < static_cast<size_t>(gather.offsets[v + 1]); ++k) {
      const auto slot = static_cast<size_t>(gather.slots[k]);
      if (slot >= gather.tet_slots) {
        CHECK(model.tets[(slot - gather.tet_slots) / 4][(slot - gather.tet_slots) % 4] == static_cast<int32_t>(v));
      }
    }
  }
  std::mt19937 rng(3);
  std::uniform_real_distribution<float> jitter(-0.01F, 0.01F);
  std::vector<Vec3> x = model.rest;
  for (Vec3 &p : x) {
    p = Vec3{p.x * 1.2F, p.y * 0.7F, p.z} + Vec3{jitter(rng), jitter(rng), jitter(rng)};
  }
  check_gather_matches(model, x);
}
