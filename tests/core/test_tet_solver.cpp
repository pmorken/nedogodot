#include <algorithm>
#include <cmath>
#include <memory>
#include <set>

#include "cloth_energy.h"
#include "cloth_solver.h"
#include "mesh_builders.h"
#include "test_support.h"
#include "tet_meshes.h"
#include "tet_model.h"

using namespace nedo;
using namespace nedo::test;

namespace {

std::vector<Vec3d> widen(const std::vector<Vec3> &v) {
  std::vector<Vec3d> out;
  out.reserve(v.size());
  for (const Vec3 &p : v) {
    out.emplace_back(p);
  }
  return out;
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

std::vector<Vec3> slice(const Tensor &t, size_t index) {
  const size_t stride = t.size() / t.dim(0);
  std::vector<Vec3> out(stride / 3);
  for (size_t i = 0; i < out.size(); ++i) {
    const size_t base = index * stride + 3 * i;
    out[i] = {t.f32[base], t.f32[base + 1], t.f32[base + 2]};
  }
  return out;
}

double signed_volume(const std::vector<Vec3> &x, const std::array<int32_t, 4> &t) {
  const Vec3d a(x[static_cast<size_t>(t[0])]);
  return dot(Vec3d(x[static_cast<size_t>(t[1])]) - a,
             cross(Vec3d(x[static_cast<size_t>(t[2])]) - a, Vec3d(x[static_cast<size_t>(t[3])]) - a)) /
         6.0;
}

struct TetStepCase {
  ClothModel model;
  PhysicsParams physics;
  SolverConfig config;
  ContactPairs pairs;
  BodyPlanes body;
  bool has_body = false;
  std::vector<Vec3> x;
  std::vector<Vec3> velocity;
  std::vector<Vec3> pin_targets;
};

TetStepCase load_tet_step_case(const TensorArchive &fx) {
  TetStepCase c;
  const auto &m = get(fx, "material").f32;
  TetMaterial material;
  material.young_modulus = m.at(0);
  material.poisson_ratio = m.at(1);
  material.lame_shift = m.at(2) != 0.0F;
  material.density = m.at(3);
  TetOverrides overrides;
  overrides.density = get(fx, "density").f32;
  overrides.stiffness_scale = get(fx, "stiffness_scale").f32;
  const Status s = build_tet_model(vec3s(get(fx, "rest")), int_rows<4>(get(fx, "tets")), mask(get(fx, "pinned")),
                                   material, c.model, overrides);
  INFO(s.message());
  REQUIRE(s.ok());
  const auto &p = get(fx, "physics").f32;
  c.physics.dt = p.at(0);
  c.physics.gravity = p.at(1);
  c.config.damping_rate = p.at(2);
  c.physics.body_contact_stiffness = p.at(3);
  c.physics.cloth_contact_stiffness = p.at(4);
  const auto &cfg = get(fx, "config").i32;
  c.config.iterations = cfg.at(0);
  c.config.initialization = static_cast<Initialization>(cfg.at(1));
  c.config.reuse_contacts = cfg.at(2) != 0;
  c.config.self_collision = cfg.at(3) != 0;
  const auto &dat = get(fx, "dat").f32;
  c.config.dat.query_radius = dat.at(0);
  c.config.dat.gamma = dat.at(1);
  for (const auto &row : int_rows<2>(get(fx, "vt"))) {
    c.pairs.vt_vertex.push_back(row[0]);
    c.pairs.vt_face.push_back(row[1]);
  }
  for (const auto &row : int_rows<2>(get(fx, "ee"))) {
    c.pairs.ee_a.push_back(row[0]);
    c.pairs.ee_b.push_back(row[1]);
  }
  if (fx.find("body.points") != nullptr) {
    c.has_body = true;
    c.body.shapes = 1;
    c.body.points = vec3s(get(fx, "body.points"));
    c.body.displacement = vec3s(get(fx, "body.displacement"));
    c.body.normals = vec3s(get(fx, "body.normals"));
  }
  c.x = vec3s(get(fx, "x"));
  c.velocity = vec3s(get(fx, "velocity"));
  for (size_t v = 0; v < c.model.pinned.size(); ++v) {
    if (c.model.pinned[v] != 0) {
      c.pin_targets.push_back(c.x[v]);
    }
  }
  return c;
}

} // namespace

// Same structure as the cloth golden steps (test_solver.cpp): free-running, and every step from
// the reference's exact pre-step state. These scenes are stiff and the solver unconverged at 15
// iterations, so rounding grows fast (a 1-ulp change of the start positions moves upstream's own
// first beam step by ~40 um). The fixtures record that 1-ulp sensitivity per step; the tolerance
// is 4x it on top of the usual float tolerance (as the GPU solver checks in Phase 2).
TEST_CASE("volumetric solver steps match the upstream-composed reference (golden)") {
  for (const char *name : {"step_beam_stiffness.nta", "step_beam_mass.nta", "step_tet_drop.nta"}) {
    const std::string case_name = name;
    CAPTURE(case_name);
    const TensorArchive fx = load_fixture(name);
    const TetStepCase c = load_tet_step_case(fx);
    const ContactPairs pairs = c.pairs;
    StepControl control;
    control.pin_targets = c.pin_targets.empty() ? nullptr : &c.pin_targets;
    control.body = c.has_body ? &c.body : nullptr;
    const Tensor &expected = get(fx, "expected.positions");
    const size_t steps = expected.dim(0);
    auto make_solver = [&] {
      auto solver = std::make_unique<ClothSolver>(c.model, weights(), c.physics, c.config);
      solver->set_detector([pairs](const std::vector<Vec3> &, ContactPairs &out) { out = pairs; });
      return solver;
    };

    const auto &forced = get(fx, "sensitivity.forced").f32;
    const auto &free = get(fx, "sensitivity.free").f32;
    auto tolerance = [](float sensitivity) { return 2e-6 + 4.0 * static_cast<double>(sensitivity); };

    SUBCASE("free-running") {
      // A free run's divergence accumulates, so the largest sensitivity so far is the scale.
      const auto solver = make_solver();
      solver->reset(c.x, c.velocity);
      float sensitivity = 0.0F;
      for (size_t s = 0; s < steps; ++s) {
        CAPTURE(s);
        sensitivity = std::max(sensitivity, free.at(s));
        solver->step(control);
        CHECK(closeness(flatten(solver->positions()), flatten(slice(expected, s)), tolerance(sensitivity), 1e-4) <=
              1.0);
      }
    }

    SUBCASE("teacher-forced, every step") {
      for (size_t s = 0; s < steps; ++s) {
        CAPTURE(s);
        const auto solver = make_solver();
        SolverState state;
        state.positions = slice(get(fx, "pre.positions"), s);
        state.velocity = slice(get(fx, "pre.velocity"), s);
        state.previous_velocity = slice(get(fx, "pre.previous_velocity"), s);
        state.history.last_gradient = slice(get(fx, "pre.g"), s);
        state.history.last_update = slice(get(fx, "pre.u"), s);
        const auto &ls = get(fx, "pre.log_scale").f32;
        state.history.log_scale = {ls.at(3 * s), ls.at(3 * s + 1), ls.at(3 * s + 2)};
        state.snapshot_reference = slice(get(fx, "pre.snapshot"), s);
        solver->set_state(state);
        solver->step(control);
        CHECK(closeness(flatten(solver->positions()), flatten(slice(expected, s)), tolerance(forced.at(s)), 1e-4) <=
              1.0);
        CHECK(count_intersections(solver->positions(), c.model.faces, c.model.edges) == 0);
        if (s + 1 == steps) {
          CHECK(closeness(flatten(solver->velocity()), get(fx, "expected.velocity").f32, 1e-3, 1e-3) <= 1.0);
          const auto &want = get(fx, "expected.log_scale").f32;
          const double log_tolerance = 4.0 * static_cast<double>(get(fx, "sensitivity.log_scale").f32.at(0));
          for (int k = 0; k < 3; ++k) {
            const double expected_k = want.at(static_cast<size_t>(k));
            CHECK(std::fabs(solver->history().log_scale[k] - expected_k) <=
                  log_tolerance + 1e-4 * std::fabs(expected_k));
          }
        }
      }
    }
  }
}

TEST_CASE("volumetric contact detection queries only surface vertices and honours rest exclusion") {
  TetMesh mesh;
  REQUIRE(make_tet_ball(0.05F, 6, mesh).ok());
  ClothModel model;
  REQUIRE(build_tet_model(mesh.vertices, mesh.tets, {}, TetMaterial{}, model).ok());
  std::set<int32_t> surface;
  for (const auto &f : model.faces) {
    surface.insert(f.begin(), f.end());
  }
  REQUIRE(surface.size() < model.vertex_count()); // the ball has interior vertices

  SolverConfig config;
  config.dat.query_radius = 0.02F; // larger than a cell (1.7 cm): rest pairs exist
  auto snapshot_at = [&](const SolverConfig &cfg, const std::vector<Vec3> &positions) {
    ClothSolver solver(model, weights(), PhysicsParams{}, cfg);
    SolverState state;
    state.positions = positions;
    state.velocity.assign(positions.size(), Vec3{});
    state.snapshot_reference = positions;
    solver.set_state(state);
    REQUIRE(solver.contact_vertices() != nullptr);
    CHECK(solver.contact_vertices()->size() == surface.size());
    return solver.snapshot().pairs;
  };

  const ContactPairs at_rest = snapshot_at(config, model.rest);
  CHECK(at_rest.vt_count() + at_rest.ee_count() > 0);
  for (const int32_t v : at_rest.vt_vertex) {
    CHECK(surface.count(v) == 1);
  }
  // Same pairs as the brute-force reference restricted to the surface.
  const ContactFilter filter =
      ContactFilter::build(model.faces, model.edges, model.vertex_count(), config.filter_rings);
  const std::vector<int32_t> surface_list(surface.begin(), surface.end());
  DetectionInput in;
  in.positions = &model.rest;
  in.faces = &model.faces;
  in.edges = &model.edges;
  in.filter = &filter;
  in.query_vertices = &surface_list;
  in.radius = config.dat.query_radius;
  ContactPairs brute;
  detect_contacts_brute_force(in, brute);
  CHECK(at_rest.vt_vertex == brute.vt_vertex);
  CHECK(at_rest.vt_face == brute.vt_face);
  CHECK(at_rest.ee_a == brute.ee_a);
  CHECK(at_rest.ee_b == brute.ee_b);

  // Excluding everything within the query radius at rest leaves nothing at rest...
  SolverConfig excluded = config;
  excluded.rest_exclusion_radius = config.dat.query_radius;
  const ContactPairs none = snapshot_at(excluded, model.rest);
  CHECK(none.vt_count() + none.ee_count() == 0);
  // ...but pairs brought closer than at rest (the ball shrunk to 60%) are found again, and only
  // those that were not already within the radius at rest.
  std::vector<Vec3> shrunk = model.rest;
  for (Vec3 &p : shrunk) {
    p *= 0.6F;
  }
  const ContactPairs closer = snapshot_at(excluded, shrunk);
  CHECK(closer.vt_count() + closer.ee_count() > 0);
  std::set<std::pair<int32_t, int32_t>> rest_vt;
  for (size_t i = 0; i < at_rest.vt_count(); ++i) {
    rest_vt.insert({at_rest.vt_vertex[i], at_rest.vt_face[i]});
  }
  for (size_t i = 0; i < closer.vt_count(); ++i) {
    CHECK(rest_vt.count({closer.vt_vertex[i], closer.vt_face[i]}) == 0);
  }
}

// Stable Neo-Hookean linearises to Lame parameters (mu, lambda - mu), so with upstream's Lame shift
// (lambda -> lambda + mu) it has the material's Young's modulus, and without it (the beam demos) it
// is softer: E_eff = mu (3 l + 2 mu) / (l + mu) with l = lambda - mu, about 0.9 E at Poisson 0.3.
TEST_CASE("a hanging column stretches by the analytic rho g L^2 / (2 E_eff)") {
  // 5 x 5 cm cross-section, 20 cm long, pinned at the top, under gravity with damping.
  TetMesh mesh;
  REQUIRE(make_tet_box(2, 8, 2, 0.025F, mesh).ok());
  std::vector<uint8_t> pinned(mesh.vertices.size(), 0);
  std::vector<Vec3> pin_targets;
  float top = 0.0F;
  for (const Vec3 &p : mesh.vertices) {
    top = std::max(top, p.y);
  }
  for (size_t v = 0; v < mesh.vertices.size(); ++v) {
    if (mesh.vertices[v].y == top) {
      pinned[v] = 1;
      pin_targets.push_back(mesh.vertices[v]);
    }
  }
  for (const bool shift : {true, false}) {
    CAPTURE(shift);
    TetMaterial material;
    material.young_modulus = 2.0e4F;
    material.poisson_ratio = 0.3F;
    material.lame_shift = shift;
    ClothModel model;
    REQUIRE(build_tet_model(mesh.vertices, mesh.tets, pinned, material, model).ok());
    PhysicsParams physics;
    physics.dt = 1.0F / 120.0F;
    physics.body_contact_stiffness = 0.0F;
    physics.cloth_contact_stiffness = 0.0F;
    SolverConfig config;
    config.iterations = 15;
    config.self_collision = false;
    config.damping_rate = 8.0F;
    ClothSolver solver(model, weights(), physics, config);
    StepControl control;
    control.pin_targets = &pin_targets;
    for (int s = 0; s < 240; ++s) { // 2 s: damped 8 / s, first mode about 5.6 Hz
      solver.step(control);
    }
    double stretch = 0.0;
    int bottom = 0;
    for (size_t v = 0; v < mesh.vertices.size(); ++v) {
      if (mesh.vertices[v].y == 0.0F) {
        stretch += static_cast<double>(mesh.vertices[v].y - solver.positions()[v].y);
        ++bottom;
      }
    }
    stretch /= bottom;
    double mu = 0.0;
    double lambda = 0.0;
    material.lame(mu, lambda);
    const double l = lambda - mu; // linearised first Lame parameter
    const double young = mu * (3.0 * l + 2.0 * mu) / (l + mu);
    const double length_m = 0.2;
    const double analytic = 1000.0 * 9.81 * length_m * length_m / (2.0 * young);
    MESSAGE("hanging column (shift " << shift << ") stretch " << stretch * 1000.0 << " mm, analytic "
                                     << analytic * 1000.0 << " mm (E_eff " << young << " Pa)");
    CHECK(stretch == doctest::Approx(analytic).epsilon(0.05));
    // Settled: the bottom barely moves any more.
    double speed = 0.0;
    for (const Vec3 &v : solver.velocity()) {
      speed = std::max(speed, static_cast<double>(length(v)));
    }
    CHECK(speed < 0.01);
  }
}

TEST_CASE("a box flattened to zero volume recovers its rest shape") {
  TetMesh mesh;
  REQUIRE(make_tet_box(3, 3, 3, 0.02F, mesh).ok());
  ClothModel model;
  TetMaterial material;
  material.young_modulus = 1.0e4F;
  material.poisson_ratio = 0.3F;
  material.lame_shift = false;
  REQUIRE(build_tet_model(mesh.vertices, mesh.tets, {}, material, model).ok());
  PhysicsParams physics;
  physics.dt = 1.0F / 120.0F;
  physics.gravity = 0.0F;
  physics.body_contact_stiffness = 0.0F;
  physics.cloth_contact_stiffness = 0.0F;
  SolverConfig config; // upstream teapot-flat: 5 iterations, damping 8, no DAT
  config.iterations = 5;
  config.self_collision = false;
  config.damping_rate = 8.0F;
  ClothSolver solver(model, weights(), physics, config);
  std::vector<Vec3> flat = mesh.vertices;
  for (Vec3 &p : flat) {
    p.y = 0.0F;
  }
  solver.reset(flat, std::vector<Vec3>(flat.size()));
  for (int s = 0; s < 360; ++s) { // 3 s
    solver.step(StepControl{});
  }
  double total = 0.0;
  double worst_ratio = 1.0;
  for (size_t t = 0; t < model.tets.size(); ++t) {
    const double v = signed_volume(solver.positions(), model.tets[t]);
    total += v;
    worst_ratio = std::min(worst_ratio, v / static_cast<double>(model.tet_volume[t]));
  }
  MESSAGE("recovered volume " << total / (0.06 * 0.06 * 0.06) << " of rest, smallest tet ratio " << worst_ratio);
  CHECK(total == doctest::Approx(0.06 * 0.06 * 0.06).epsilon(0.02));
  CHECK(worst_ratio > 0.8);
}

// Several bodies in one model: the merged gradient is each body's own gradient (the stiffer body's
// tets carry its mu in their weights), and rest exclusions stay within a body.
TEST_CASE("merged tet models keep each body's elasticity and exclude rest pairs only within a body") {
  TetMesh mesh;
  REQUIRE(make_tet_ball(0.05F, 5, mesh).ok());
  TetMaterial soft;
  soft.young_modulus = 3.0e4F;
  TetMaterial stiff = soft;
  stiff.young_modulus = 3.0e5F;
  stiff.density = 500.0F;
  ClothModel a;
  ClothModel b;
  REQUIRE(build_tet_model(mesh.vertices, mesh.tets, {}, soft, a).ok());
  std::vector<Vec3> shifted = mesh.vertices;
  for (Vec3 &p : shifted) {
    p.x += 0.1F + 0.001F; // touching the first ball (1 mm gap)
  }
  REQUIRE(build_tet_model(shifted, mesh.tets, {}, stiff, b).ok());
  ClothModel merged;
  std::vector<size_t> offsets;
  std::vector<size_t> tet_offsets;
  REQUIRE(merge_models({&a, &b}, merged, &offsets, &tet_offsets).ok());
  CHECK(merged.vertex_count() == a.vertex_count() + b.vertex_count());
  CHECK(offsets == std::vector<size_t>{0, a.vertex_count()});
  CHECK(tet_offsets == std::vector<size_t>{0, a.tets.size()});
  CHECK(merged.component.size() == merged.vertex_count());
  CHECK(std::is_sorted(merged.edges.begin(), merged.edges.end()));
  CHECK(merged.faces.size() == a.faces.size() + b.faces.size());
  CHECK(merged.face_tet.back() == b.face_tet.back() + static_cast<int32_t>(a.tets.size()));

  // A twisted state: the merged gradient is the concatenation of the separate ones.
  auto twist = [](std::vector<Vec3> x) {
    for (Vec3 &p : x) {
      const float angle = 4.0F * p.y;
      const float c = std::cos(angle);
      const float s = std::sin(angle);
      p = {c * p.x - s * p.z, 1.1F * p.y, s * p.x + c * p.z};
    }
    return x;
  };
  PhysicsParams params;
  params.gravity = 0.0F;
  const std::vector<Vec3d> xa = widen(twist(a.rest));
  const std::vector<Vec3d> xb = widen(twist(b.rest));
  std::vector<Vec3d> xm = xa;
  xm.insert(xm.end(), xb.begin(), xb.end());
  std::vector<Vec3d> ga;
  std::vector<Vec3d> gb;
  std::vector<Vec3d> gm;
  cloth_gradient(a, params, xa, xa, xa, nullptr, ga);
  cloth_gradient(b, params, xb, xb, xb, nullptr, gb);
  cloth_gradient(merged, params, xm, xm, xm, nullptr, gm);
  double scale = 0.0;
  double worst = 0.0;
  for (size_t v = 0; v < gm.size(); ++v) {
    const Vec3d expected = v < ga.size() ? ga[v] : gb[v - ga.size()];
    scale = std::max(scale, length(expected));
    worst = std::max(worst, length(gm[v] - expected));
  }
  CHECK(scale > 0.0);
  CHECK(worst <= 1e-6 * scale);

  // Rest exclusion: pairs within each ball at rest are excluded, but the 1 mm gap between the
  // balls stays a contact.
  SolverConfig config;
  config.dat.query_radius = 0.005F;
  config.rest_exclusion_radius = 0.02F; // larger than a cell: excludes every rest pair in a ball
  ClothSolver solver(merged, weights(), PhysicsParams{}, config);
  SolverState state;
  state.positions = merged.rest;
  state.velocity.assign(merged.vertex_count(), Vec3{});
  state.snapshot_reference = merged.rest;
  solver.set_state(state);
  const ContactPairs &pairs = solver.snapshot().pairs;
  REQUIRE(pairs.vt_count() > 0);
  for (size_t i = 0; i < pairs.vt_count(); ++i) {
    const int32_t vertex_body = merged.component[static_cast<size_t>(pairs.vt_vertex[i])];
    const int32_t face_body =
        merged.component[static_cast<size_t>(merged.faces[static_cast<size_t>(pairs.vt_face[i])][0])];
    CHECK(vertex_body != face_body);
  }

  // Different Poisson's ratios (mu / lambda) cannot share a model.
  TetMaterial other = soft;
  other.poisson_ratio = 0.3F;
  ClothModel c;
  REQUIRE(build_tet_model(shifted, mesh.tets, {}, other, c).ok());
  CHECK_FALSE(models_mergeable(a, c));
  CHECK_FALSE(merge_models({&a, &c}, merged).ok());
}

// Cloth and a soft body in one model: each keeps its own elasticity (the stiffer cloth's stretching
// goes through its face areas), the network graph has both, and two cloths of different stretch /
// area ratios cannot share a model.
TEST_CASE("merged cloth and tet models keep each part's elasticity") {
  TetMesh mesh;
  REQUIRE(make_tet_ball(0.05F, 4, mesh).ok());
  ClothModel ball;
  REQUIRE(build_tet_model(mesh.vertices, mesh.tets, {}, TetMaterial{}, ball).ok());
  ClothMaterial soft_cloth;
  ClothMaterial stiff_cloth = soft_cloth;
  stiff_cloth.tri_ke *= 3.0F;
  stiff_cloth.tri_ka *= 3.0F;
  stiff_cloth.edge_ke *= 5.0F;
  stiff_cloth.density *= 2.0F;
  ClothModel sheet_a;
  ClothModel sheet_b;
  REQUIRE(make_grid_cloth(6, 0.2F, soft_cloth, sheet_a).ok());
  REQUIRE(make_grid_cloth(5, 0.2F, stiff_cloth, sheet_b).ok());
  for (Vec3 &p : sheet_a.rest) {
    p.y += 0.1F;
  }
  for (Vec3 &p : sheet_b.rest) {
    p.y += 0.2F;
  }
  ClothModel merged;
  std::vector<size_t> offsets;
  REQUIRE(merge_models({&sheet_a, &ball, &sheet_b}, merged, &offsets).ok());
  CHECK(merged.is_volumetric());
  CHECK(merged.face_tet.size() == merged.faces.size());
  CHECK(merged.network_edges().size() == sheet_a.edges.size() + ball.graph_edges.size() + sheet_b.edges.size());
  CHECK(contact_query_vertices(merged).size() ==
        sheet_a.vertex_count() + contact_query_vertices(ball).size() + sheet_b.vertex_count());

  auto wobble = [](std::vector<Vec3> x, float amount) {
    for (Vec3 &p : x) {
      p += Vec3{amount * std::sin(40.0F * p.z), amount * std::cos(30.0F * p.x), amount * std::sin(50.0F * p.x)};
    }
    return x;
  };
  PhysicsParams params;
  params.gravity = 0.0F;
  std::vector<std::vector<Vec3d>> parts_x = {widen(wobble(sheet_a.rest, 0.004F)), widen(wobble(ball.rest, 0.003F)),
                                             widen(wobble(sheet_b.rest, 0.004F))};
  const ClothModel *models[3] = {&sheet_a, &ball, &sheet_b};
  std::vector<Vec3d> xm;
  std::vector<Vec3d> expected;
  for (size_t k = 0; k < 3; ++k) {
    std::vector<Vec3d> g;
    cloth_gradient(*models[k], params, parts_x[k], parts_x[k], parts_x[k], nullptr, g);
    xm.insert(xm.end(), parts_x[k].begin(), parts_x[k].end());
    expected.insert(expected.end(), g.begin(), g.end());
  }
  std::vector<Vec3d> gm;
  cloth_gradient(merged, params, xm, xm, xm, nullptr, gm);
  double scale = 0.0;
  double worst = 0.0;
  for (size_t v = 0; v < gm.size(); ++v) {
    scale = std::max(scale, length(expected[v]));
    worst = std::max(worst, length(gm[v] - expected[v]));
  }
  CHECK(scale > 0.0);
  CHECK(worst <= 1e-6 * scale);

  ClothMaterial other = soft_cloth;
  other.tri_ka *= 2.0F; // a different stretch / area ratio
  ClothModel sheet_c;
  REQUIRE(make_grid_cloth(4, 0.2F, other, sheet_c).ok());
  CHECK_FALSE(models_mergeable(sheet_a, sheet_c));
  CHECK(models_mergeable(sheet_a, ball));
}

// A merged model's self-contact filter is its bodies' own filters, shifted: the topological
// neighbours (the same as for the whole model) and the rest exclusions within each body only.
TEST_CASE("a merged model's contact filter is its bodies' filters") {
  TetMesh mesh;
  REQUIRE(make_tet_ball(0.05F, 4, mesh).ok());
  ClothModel a;
  ClothModel b;
  REQUIRE(build_tet_model(mesh.vertices, mesh.tets, {}, TetMaterial{}, a).ok());
  std::vector<Vec3> shifted = mesh.vertices;
  for (Vec3 &p : shifted) {
    p.x += 0.1F + 0.001F; // touching the first ball (1 mm gap)
  }
  REQUIRE(build_tet_model(shifted, mesh.tets, {}, TetMaterial{}, b).ok());
  ClothModel sheet;
  REQUIRE(make_grid_cloth(5, 0.2F, ClothMaterial{}, sheet).ok());
  ClothModel merged;
  REQUIRE(merge_models({&a, &sheet, &b}, merged).ok());

  SolverConfig config;
  const PhysicsParams physics;
  const ContactFilter topology = build_contact_filter(merged, config, physics);
  const ContactFilter whole =
      ContactFilter::build(merged.faces, merged.edges, merged.vertex_count(), config.filter_rings);
  CHECK(topology.vt_keys == whole.vt_keys);
  CHECK(topology.ee_keys == whole.ee_keys);

  config.rest_exclusion_radius = 0.02F; // larger than a cell: excludes every rest pair in a ball
  REQUIRE(merge_models({&a, &b}, merged).ok());
  const ContactFilter filter = build_contact_filter(merged, config, physics);
  const ContactFilter fa = build_contact_filter(a, config, physics);
  const ContactFilter fb = build_contact_filter(b, config, physics);
  CHECK(fa.vt_keys.size() > whole.vt_keys.size() / 3); // the rest exclusions add pairs
  CHECK(filter.vt_keys.size() == fa.vt_keys.size() + fb.vt_keys.size());
  CHECK(filter.ee_keys.size() == fa.ee_keys.size() + fb.ee_keys.size());
  CHECK(std::is_sorted(filter.vt_keys.begin(), filter.vt_keys.end()));
  CHECK(std::is_sorted(filter.ee_keys.begin(), filter.ee_keys.end()));
  const auto nv = static_cast<int32_t>(a.vertex_count());
  const auto nf = static_cast<int32_t>(a.faces.size());
  const auto ne = static_cast<int32_t>(a.edges.size());
  for (int32_t v = 0; v < nv; ++v) {
    for (int32_t f = 0; f < nf; ++f) {
      CHECK(filter.excludes_vt(v, f) == fa.excludes_vt(v, f));
      CHECK(filter.excludes_vt(v + nv, f + nf) == fb.excludes_vt(v, f));
      CHECK_FALSE(filter.excludes_vt(v, f + nf));
    }
  }
  for (int32_t e = 0; e < ne; ++e) {
    for (int32_t o = 0; o < ne; ++o) {
      CHECK(filter.excludes_ee(e + ne, o + ne) == fb.excludes_ee(e, o));
    }
  }
  // Again (the bodies' filters come from the cache): the same keys.
  const ContactFilter again = build_contact_filter(merged, config, physics);
  CHECK(again.vt_keys == filter.vt_keys);
  CHECK(again.ee_keys == filter.ee_keys);
}
