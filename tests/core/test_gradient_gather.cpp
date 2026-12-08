#include <random>

#include "cloth_energy.h"
#include "gradient_gather.h"
#include "mesh_builders.h"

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

TEST_CASE("gradient gather: reproduces cloth_gradient elastic terms bit for bit") {
  ClothModel model;
  REQUIRE(make_grid_cloth(9, 0.4F, ClothMaterial{}, model).ok());
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> jitter(-0.03F, 0.03F);
  std::vector<Vec3> x = model.rest;
  for (Vec3 &p : x) {
    p += Vec3{jitter(rng), jitter(rng) * 3.0F, jitter(rng)}; // crumpled: stretched, compressed, bent
  }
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
