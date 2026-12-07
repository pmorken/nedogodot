#include "predict.h"

#include "test_support.h"

using namespace nedo;

namespace {

PredictParams params_for(Initialization init) {
  PredictParams p;
  p.dt = 0.01F;
  p.velocity_scale = 0.01F;
  p.gravity_step = 9.8F * 0.01F * 0.01F;
  p.initialization = init;
  return p;
}

} // namespace

TEST_CASE("predict: inertial target moves along velocity, pins override") {
  const std::vector<Vec3> x{{0, 0, 0}, {1, 2, 3}};
  const std::vector<Vec3> v{{1, 0, 0}, {0, -2, 4}};
  const std::vector<int32_t> pins{1};
  const std::vector<Vec3> pin_targets{{5, 5, 5}};
  std::vector<Vec3> inertial;
  std::vector<Vec3> target;
  predict(params_for(Initialization::Inertial), x, v, v, pins, &pin_targets, inertial, target);
  CHECK_FALSE(has_separate_target(params_for(Initialization::Inertial)));
  CHECK(target.empty());
  CHECK(inertial[0].x == doctest::Approx(0.01));
  CHECK(inertial[1].x == 5.0F);
  CHECK(inertial[1].y == 5.0F);
}

TEST_CASE("predict: gravity initialisation lowers the target by g dt^2") {
  const PredictParams p = params_for(Initialization::Gravity);
  const std::vector<Vec3> x{{0, 1, 0}};
  const std::vector<Vec3> v{{0, 0, 0}};
  std::vector<Vec3> inertial;
  std::vector<Vec3> target;
  predict(p, x, v, v, {}, nullptr, inertial, target);
  REQUIRE(target.size() == 1);
  CHECK(inertial[0].y == 1.0F);
  CHECK(target[0].y == doctest::Approx(1.0F - p.gravity_step));
}

TEST_CASE("predict: adaptive initialisation lowers by the clamped velocity drop") {
  const PredictParams p = params_for(Initialization::Adaptive);
  // Vertex 0 slowed (v_prev.y - v.y < 0): no drop. Vertex 1 accelerating down by half of g dt: half
  // a gravity step. Vertex 2 accelerating faster than gravity: clamped to one gravity step.
  const std::vector<Vec3> x{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
  const std::vector<Vec3> v{{0, 1, 0}, {0, -0.049F, 0}, {0, -10, 0}};
  const std::vector<Vec3> v_prev{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
  std::vector<Vec3> inertial;
  std::vector<Vec3> target;
  predict(p, x, v, v_prev, {}, nullptr, inertial, target);
  CHECK(target[0].y == doctest::Approx(inertial[0].y));
  CHECK(target[1].y == doctest::Approx(inertial[1].y - 0.049F * p.dt));
  CHECK(target[2].y == doctest::Approx(inertial[2].y - p.gravity_step));
}
