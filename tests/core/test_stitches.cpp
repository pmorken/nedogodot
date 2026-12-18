// Stitches (energy, gradient, contact filter, merging) and sewing-pattern rest shapes.
#include <algorithm>
#include <cmath>
#include <random>

#include "cloth_energy.h"
#include "cloth_solver.h"
#include "gradient_gather.h"
#include "mesh_builders.h"
#include "tet_model.h"

#include "test_support.h"

using namespace nedo;
using namespace nedo::test;

namespace {

std::vector<int64_t> keys(const Tensor &t) {
  std::vector<int64_t> out;
  for (size_t i = 0; i + 1 < t.i32.size(); i += 2) {
    out.push_back(int64_t{t.i32[i]} * (int64_t{1} << 31) + t.i32[i + 1]);
  }
  return out;
}

ClothModel fixture_model(const TensorArchive &fx) {
  ClothModel model;
  REQUIRE(build_cloth_model(vec3s(get(fx, "rest")), int_rows<3>(get(fx, "faces")), {}, ClothMaterial{}, model).ok());
  return model;
}

std::vector<float> floats(const Tensor &t) { return t.f32; }

// A flat panel in the XZ plane, its pattern the same panel's (x, z) turned by `angle` and mirrored
// when `mirror`.
std::vector<PatternTriangle> panel_pattern(const ClothModel &model, float angle, bool mirror) {
  std::vector<PatternTriangle> pattern;
  const float c = std::cos(angle);
  const float s = std::sin(angle);
  for (const auto &f : model.faces) {
    PatternTriangle t{};
    for (size_t k = 0; k < 3; ++k) {
      const Vec3 &p = model.rest[static_cast<size_t>(f[k])];
      const float u = mirror ? -p.x : p.x;
      t[2 * k] = c * u - s * p.z + 3.0F;
      t[2 * k + 1] = s * u + c * p.z - 1.0F;
    }
    pattern.push_back(t);
  }
  return pattern;
}

} // namespace

TEST_CASE("stitch energy and gradient match upstream StitchEnergy (golden)") {
  const TensorArchive fx = load_fixture("stitches.nta");
  ClothModel model = fixture_model(fx);
  REQUIRE(add_stitches(model, int_rows<3>(get(fx, "energy.stitches")), floats(get(fx, "energy.ratios")),
                       get(fx, "energy.stiffness").f32[0])
              .ok());
  const std::vector<Vec3> x = vec3s(get(fx, "energy.x"));
  PhysicsParams params;
  // Only the stitch part: the gradient minus the same model's without stitches.
  ClothModel plain = model;
  plain.stitches.clear();
  plain.stitch_ratio.clear();
  plain.stitch_stiffness.clear();
  std::vector<Vec3> with;
  std::vector<Vec3> without;
  cloth_gradient(model, params, x, x, x, nullptr, with);
  cloth_gradient(plain, params, x, x, x, nullptr, without);
  std::vector<Vec3> stitch(x.size());
  for (size_t i = 0; i < x.size(); ++i) {
    stitch[i] = with[i] - without[i];
  }
  CHECK(closeness(flatten(stitch), get(fx, "expected.gradient").f32, 1e-4, 1e-4) <= 1.0);
  const EnergyTerms terms = cloth_energy(model, params, x, x, x, nullptr);
  const double expected = get(fx, "expected.value").f32[0];
  CHECK(std::fabs(terms[kStitch] - expected) <= 1e-5 * expected);
  CHECK(cloth_energy(plain, params, x, x, x, nullptr)[kStitch] == 0.0);
}

TEST_CASE("stitch gradient matches finite differences of its energy") {
  const TensorArchive fx = load_fixture("stitches.nta");
  ClothModel model = fixture_model(fx);
  REQUIRE(add_stitches(model, int_rows<3>(get(fx, "energy.stitches")), floats(get(fx, "energy.ratios")), 250.0F).ok());
  std::vector<Vec3d> x;
  for (const Vec3 &p : vec3s(get(fx, "energy.x"))) {
    x.emplace_back(p);
  }
  PhysicsParams params;
  std::vector<Vec3d> with;
  cloth_gradient(model, params, x, x, x, nullptr, with);
  ClothModel plain = model;
  plain.stitches.clear();
  plain.stitch_ratio.clear();
  plain.stitch_stiffness.clear();
  std::vector<Vec3d> without;
  cloth_gradient(plain, params, x, x, x, nullptr, without);
  const double h = 1e-6;
  double worst = 0.0;
  for (size_t v = 0; v < x.size(); ++v) {
    for (int c = 0; c < 3; ++c) {
      std::vector<Vec3d> p = x;
      p[v][c] += h;
      const double plus = cloth_energy(model, params, p, p, p, nullptr)[kStitch];
      p[v][c] -= 2.0 * h;
      const double minus = cloth_energy(model, params, p, p, p, nullptr)[kStitch];
      const double numeric = (plus - minus) / (2.0 * h);
      const double analytic = with[v][c] - without[v][c];
      worst = std::max(worst, std::fabs(numeric - analytic) / (1e-3 + std::fabs(analytic)));
    }
  }
  CHECK(worst < 1e-5);
}

TEST_CASE("gradient gather: stitch slots follow the tet slots and reproduce the stitch gradient") {
  const TensorArchive fx = load_fixture("stitches.nta");
  ClothModel model = fixture_model(fx);
  REQUIRE(add_stitches(model, int_rows<3>(get(fx, "energy.stitches")), floats(get(fx, "energy.ratios")), 80.0F).ok());
  const GradientGather gather = build_gradient_gather(model);
  CHECK(gather.stitch_slots == gather.tet_slots);
  CHECK(gather.slot_count == gather.stitch_slots + 3 * model.stitches.size());
  for (size_t v = 0; v < model.vertex_count(); ++v) {
    for (auto k = static_cast<size_t>(gather.offsets[v]); k < static_cast<size_t>(gather.offsets[v + 1]); ++k) {
      const auto slot = static_cast<size_t>(gather.slots[k]);
      if (slot >= gather.stitch_slots) {
        CHECK(model.stitches[(slot - gather.stitch_slots) / 3][(slot - gather.stitch_slots) % 3] ==
              static_cast<int32_t>(v));
      }
    }
  }
  const std::vector<Vec3> x = vec3s(get(fx, "energy.x"));
  PhysicsParams params;
  std::vector<Vec3> expected;
  cloth_gradient(model, params, x, x, x, nullptr, expected);
  std::vector<Vec3> gradient(x.size());
  for (size_t i = 0; i < x.size(); ++i) {
    const float mass = model.vertex_mass[i];
    gradient[i] = mass * (x[i] - x[i]) / (params.dt * params.dt);
    gradient[i].y += params.gravity * mass;
    gradient[i] -= mass * params.external_acceleration;
  }
  std::vector<Vec3> slots;
  element_gradients(model, x, slots);
  gather_gradients(gather, slots, gradient);
  for (size_t i = 0; i < x.size(); ++i) {
    CHECK(gradient[i].x == expected[i].x);
    CHECK(gradient[i].y == expected[i].y);
    CHECK(gradient[i].z == expected[i].z);
  }
}

TEST_CASE("stitch contact filter matches upstream stitch_contact_filter_keys (golden)") {
  const TensorArchive fx = load_fixture("stitches.nta");
  const ClothModel model = fixture_model(fx);
  const auto stitches = int_rows<3>(get(fx, "stitches"));
  const std::vector<float> ratios = floats(get(fx, "ratios"));
  for (int rings = 1; rings <= 2; ++rings) {
    CAPTURE(rings);
    const ContactFilter filter =
        ContactFilter::build(model.faces, model.edges, model.vertex_count(), rings, &stitches, &ratios);
    CHECK(filter.vt_keys == keys(get(fx, "filter" + std::to_string(rings) + ".vt")));
    CHECK(filter.ee_keys == keys(get(fx, "filter" + std::to_string(rings) + ".ee")));
    // Stitches exclude more than the panels alone.
    const ContactFilter plain = ContactFilter::build(model.faces, model.edges, model.vertex_count(), rings);
    CHECK(filter.vt_keys.size() > plain.vt_keys.size());
    const std::vector<std::array<int32_t, 3>> none;
    const std::vector<float> no_ratios;
    const ContactFilter empty =
        ContactFilter::build(model.faces, model.edges, model.vertex_count(), rings, &none, &no_ratios);
    CHECK(empty.vt_keys == plain.vt_keys);
    CHECK(empty.ee_keys == plain.ee_keys);
  }
}

TEST_CASE("a solver's contact filter uses its model's stitches, also in a merged model") {
  const TensorArchive fx = load_fixture("stitches.nta");
  ClothModel stitched = fixture_model(fx);
  const auto stitches = int_rows<3>(get(fx, "stitches"));
  const std::vector<float> ratios = floats(get(fx, "ratios"));
  REQUIRE(add_stitches(stitched, stitches, ratios, 50.0F).ok());
  SolverConfig config;
  config.filter_rings = 1;
  const PhysicsParams physics;
  const ContactFilter alone = build_contact_filter(stitched, config, physics);
  CHECK(alone.vt_keys ==
        ContactFilter::build(stitched.faces, stitched.edges, stitched.vertex_count(), 1, &stitches, &ratios).vt_keys);

  // A plain sheet first, then the stitched panels: the stitches follow, shifted.
  ClothModel sheet;
  REQUIRE(make_grid_cloth(4, 0.2F, ClothMaterial{}, sheet).ok());
  ClothModel merged;
  std::vector<size_t> offsets;
  REQUIRE(merge_models({&sheet, &stitched}, merged, &offsets).ok());
  REQUIRE(merged.stitches.size() == stitches.size());
  const auto shift = static_cast<int32_t>(offsets[1]);
  for (size_t s = 0; s < stitches.size(); ++s) {
    CHECK(merged.stitches[s][0] == stitches[s][0] + shift);
    CHECK(merged.stitches[s][2] == stitches[s][2] + shift);
    CHECK(merged.stitch_ratio[s] == ratios[s]);
    CHECK(merged.stitch_stiffness[s] == 50.0F);
  }
  const ContactFilter filter = build_contact_filter(merged, config, physics);
  // Each part's own filter, shifted: the stitched part's pairs are excluded in the merged model.
  const auto face0 = static_cast<int32_t>(sheet.faces.size());
  for (const int64_t key : alone.vt_keys) {
    const auto v = static_cast<int32_t>(key / static_cast<int64_t>(alone.face_count));
    const auto f = static_cast<int32_t>(key % static_cast<int64_t>(alone.face_count));
    CHECK(filter.excludes_vt(v + shift, f + face0));
  }
  CHECK(filter.vt_keys.size() == alone.vt_keys.size() + build_contact_filter(sheet, config, physics).vt_keys.size());
}

TEST_CASE("add_stitches rejects bad stitches and adds none") {
  ClothModel model;
  REQUIRE(make_grid_cloth(3, 0.2F, ClothMaterial{}, model).ok());
  const auto n = static_cast<int32_t>(model.vertex_count());
  CHECK_FALSE(add_stitches(model, {{0, 1, n}}, {0.5F}, 10.0F).ok());
  CHECK_FALSE(add_stitches(model, {{0, 1, 2}}, {1.5F}, 10.0F).ok());
  CHECK_FALSE(add_stitches(model, {{0, 1, 2}}, {-0.1F}, 10.0F).ok());
  CHECK_FALSE(add_stitches(model, {{1, 1, 2}}, {0.0F}, 10.0F).ok());
  CHECK_FALSE(add_stitches(model, {{2, 1, 2}}, {0.5F}, 10.0F).ok());
  CHECK_FALSE(add_stitches(model, {{0, 1, 2}}, {0.5F}, -1.0F).ok());
  CHECK_FALSE(add_stitches(model, {{0, 1, 2}}, {}, 10.0F).ok());
  CHECK(model.stitches.empty());
  // A vertex onto its own edge's far end (ratio 1 onto k) is fine when i == j.
  CHECK(add_stitches(model, {{1, 1, 2}, {0, 3, 4}}, {1.0F, 0.25F}, 10.0F).ok());
  CHECK(model.stitches.size() == 2);
  CHECK(model.stitch_stiffness == std::vector<float>{10.0F, 10.0F});
}

TEST_CASE("a flat panel's pattern rest gives the same model as its 3D rest, turned or mirrored") {
  ClothModel flat;
  REQUIRE(make_grid_cloth(7, 0.6F, ClothMaterial{}, flat).ok());
  for (const bool mirror : {false, true}) {
    for (const float angle : {0.0F, 0.7F, 2.5F}) {
      CAPTURE(mirror);
      CAPTURE(angle);
      const std::vector<PatternTriangle> pattern = panel_pattern(flat, angle, mirror);
      // Started crumpled: the rest comes from the pattern alone.
      std::vector<Vec3> start = flat.rest;
      for (size_t v = 0; v < start.size(); ++v) {
        start[v].y += 0.05F * std::sin(static_cast<float>(v));
      }
      ClothModel model;
      REQUIRE(build_cloth_model(start, flat.faces, flat.pinned, flat.material, model, &pattern).ok());
      REQUIRE(model.rest.size() == start.size());
      for (size_t v = 0; v < start.size(); ++v) {
        CHECK(length(model.rest[v] - start[v]) == 0.0F);
      }
      CHECK(model.edges == flat.edges);
      CHECK(model.hinges == flat.hinges);
      // The rest shape matrix depends on the frame; the deformation of the 3D rest does not.
      double worst = 0.0;
      for (size_t f = 0; f < flat.faces.size(); ++f) {
        worst =
            std::max(worst, std::fabs(static_cast<double>(model.face_area[f] - flat.face_area[f])) / flat.face_area[f]);
        const auto &face = flat.faces[f];
        const Vec3 e1 = flat.rest[static_cast<size_t>(face[1])] - flat.rest[static_cast<size_t>(face[0])];
        const Vec3 e2 = flat.rest[static_cast<size_t>(face[2])] - flat.rest[static_cast<size_t>(face[0])];
        // F = [e1 e2] Dm^-1 of the flat rest is a rotation (columns unit and orthogonal).
        const auto &m = model.dm_inverse[f];
        const Vec3 c0 = e1 * m[0] + e2 * m[2];
        const Vec3 c1 = e1 * m[1] + e2 * m[3];
        worst = std::max(worst, static_cast<double>(std::fabs(length(c0) - 1.0F)));
        worst = std::max(worst, static_cast<double>(std::fabs(length(c1) - 1.0F)));
        worst = std::max(worst, static_cast<double>(std::fabs(dot(c0, c1))));
        worst =
            std::max(worst, static_cast<double>(std::fabs(dot(cross(c0, c1), Vec3{0, 1, 0}) -
                                                          dot(cross(e1, e2), Vec3{0, 1, 0}) / length(cross(e1, e2)))));
      }
      for (size_t e = 0; e < flat.edges.size(); ++e) {
        worst = std::max(worst, std::fabs(static_cast<double>(model.rest_edge_length[e] - flat.rest_edge_length[e])) /
                                    flat.rest_edge_length[e]);
      }
      for (size_t v = 0; v < flat.vertex_count(); ++v) {
        worst = std::max(worst, std::fabs(static_cast<double>(model.vertex_mass[v] - flat.vertex_mass[v])) /
                                    flat.vertex_mass[v]);
      }
      for (size_t h = 0; h < flat.hinges.size(); ++h) {
        worst = std::max(worst, std::fabs(static_cast<double>(model.bending_weight[h] - flat.bending_weight[h])) /
                                    flat.bending_weight[h]);
      }
      CHECK(worst < 1e-5);
      // At the flat rest the pattern model has no stretching energy (bar rounding), as the 3D one.
      PhysicsParams params;
      const EnergyTerms a = cloth_energy(model, params, flat.rest, flat.rest, flat.rest, nullptr);
      const EnergyTerms b = cloth_energy(flat, params, flat.rest, flat.rest, flat.rest, nullptr);
      CHECK(a[kStretching] < 1e-6);
      CHECK(b[kStretching] < 1e-6);
    }
  }
}

TEST_CASE("pattern rest: edge lengths are the mean of their triangles', and bad patterns fail") {
  // Two triangles sharing the edge (1, 2), whose pattern length differs by 2 mm between them.
  const std::vector<Vec3> rest = {{0, 0, 0}, {1, 0, 0}, {0, 0, 1}, {1, 0, 1}};
  const std::vector<std::array<int32_t, 3>> faces = {{0, 2, 1}, {1, 2, 3}};
  const float diagonal = std::sqrt(2.0F);
  std::vector<PatternTriangle> pattern = {PatternTriangle{0, 0, 0, 1, 1, 0}, PatternTriangle{1.002F, 0, 0, 1, 1, 1}};
  ClothModel model;
  REQUIRE(build_cloth_model(rest, faces, {}, ClothMaterial{}, model, &pattern).ok());
  for (size_t e = 0; e < model.edges.size(); ++e) {
    if (model.edges[e] == std::array<int32_t, 2>{1, 2}) {
      const float second = std::sqrt(1.002F * 1.002F + 1.0F);
      CHECK(model.rest_edge_length[e] == doctest::Approx(0.5F * (diagonal + second)).epsilon(1e-6));
      CHECK(model.bending_weight[0] == doctest::Approx(model.material.edge_ke * model.rest_edge_length[e]));
    }
  }
  pattern[1] = PatternTriangle{0, 0, 1, 1, 2, 2}; // collinear
  CHECK_FALSE(build_cloth_model(rest, faces, {}, ClothMaterial{}, model, &pattern).ok());
  pattern.pop_back();
  CHECK_FALSE(build_cloth_model(rest, faces, {}, ClothMaterial{}, model, &pattern).ok());
}

TEST_CASE("counting intersections with a stitched model's filter skips its seams, not other crossings") {
  // Triangle A at y = 0; triangle B's edges pierce A but B's vertex 3 is stitched onto A's vertex 0;
  // triangle C pierces A unstitched.
  const std::vector<Vec3> x = {{0, 0, 0},           {1, 0, 0},          {0, 0, 1},
                               {0.2F, -0.1F, 0.2F}, {0.2F, 0.5F, 0.2F}, {0.6F, 0.5F, 0.6F},
                               {0.1F, -0.1F, 0.5F}, {0.1F, 0.1F, 0.5F}, {0.5F, 0.1F, 0.1F}};
  ClothModel model;
  REQUIRE(build_cloth_model(x, {{0, 1, 2}, {3, 4, 5}, {6, 7, 8}}, {}, ClothMaterial{}, model).ok());
  const size_t plain = count_intersections(x, model.faces, model.edges);
  const ContactFilter unstitched = ContactFilter::build(model.faces, model.edges, x.size(), 1);
  CHECK(count_intersections(x, model.faces, model.edges, &unstitched) == plain);
  REQUIRE(add_stitches(model, {{3, 0, 1}}, {0.0F}, 10.0F).ok());
  const ContactFilter stitched =
      ContactFilter::build(model.faces, model.edges, x.size(), 1, &model.stitches, &model.stitch_ratio);
  const size_t seamless = count_intersections(x, model.faces, model.edges, &stitched);
  CHECK(seamless < plain);
  CHECK(seamless > 0); // C still crosses A
  // Only C's crossings with A and A's edges not touching the stitched vertex through B remain:
  // stitching C's vertex 6 onto A's vertex 1 as well removes C's.
  ClothModel both = model;
  REQUIRE(add_stitches(both, {{6, 1, 2}}, {0.0F}, 10.0F).ok());
  const ContactFilter both_filter =
      ContactFilter::build(both.faces, both.edges, x.size(), 1, &both.stitches, &both.stitch_ratio);
  CHECK(count_intersections(x, both.faces, both.edges, &both_filter) < seamless);
}
