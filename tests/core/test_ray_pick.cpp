#include "ray_pick.h"

#include <algorithm>

#include "mesh_builders.h"
#include "test_support.h"

using namespace nedo;

TEST_CASE("ray_pick finds the nearest face and the vertices around the hit") {
  // Two 11 x 11 sheets of 10 cm (1 cm cells), at y = 0 and y = 0.05.
  ClothModel model;
  REQUIRE(make_layered_cloth(11, 0.1F, 2, 0.05F, 0.0F, 1, ClothMaterial{}, model).ok());
  const Vec3 down{0, -1, 0};

  SUBCASE("from above: the upper sheet") {
    const PickResult r = ray_pick(model.rest, model.faces, {0.052F, 1.0F, 0.047F}, down, 0.015F, 128);
    REQUIRE(r.hit);
    CHECK(r.distance == doctest::Approx(0.95F));
    CHECK(r.point.y == doctest::Approx(0.05F));
    // Within 1.5 cm of (0.052, 0.047) on a 1 cm grid: 3 x 3 around it, minus none beyond.
    CHECK(r.vertices.size() >= 4);
    CHECK(std::is_sorted(r.vertices.begin(), r.vertices.end()));
    for (size_t i = 0; i < r.vertices.size(); ++i) {
      CHECK(r.positions[i].y == doctest::Approx(0.05F)); // only the upper sheet
      CHECK(length(r.positions[i] - model.rest[static_cast<size_t>(r.vertices[i])]) == 0.0F);
    }
  }
  SUBCASE("from below: the lower sheet (faces hit from either side)") {
    const PickResult r = ray_pick(model.rest, model.faces, {0.052F, -1.0F, 0.047F}, {0, 1, 0}, 0.015F, 128);
    REQUIRE(r.hit);
    CHECK(r.point.y == doctest::Approx(0.0F));
  }
  SUBCASE("a zero radius still holds the hit face's corners") {
    const PickResult r = ray_pick(model.rest, model.faces, {0.052F, 1.0F, 0.047F}, down, 0.0F, 128);
    REQUIRE(r.hit);
    CHECK(r.vertices.size() == 3);
  }
  SUBCASE("at most max_vertices, the nearest ones") {
    const PickResult r = ray_pick(model.rest, model.faces, {0.05F, 1.0F, 0.05F}, down, 0.1F, 5);
    REQUIRE(r.vertices.size() == 5);
    for (const Vec3 &p : r.positions) {
      CHECK(length(p - r.point) <= 0.0101F);
    }
  }
  SUBCASE("misses: beside the sheet, pointing away, or behind the origin") {
    CHECK_FALSE(ray_pick(model.rest, model.faces, {0.2F, 1.0F, 0.05F}, down, 0.01F, 128).hit);
    CHECK_FALSE(ray_pick(model.rest, model.faces, {0.05F, 1.0F, 0.05F}, {0, 1, 0}, 0.01F, 128).hit);
    CHECK_FALSE(ray_pick(model.rest, model.faces, {0.05F, 0.02F, 0.05F}, {1, 0, 0}, 0.01F, 128).hit);
  }
}
