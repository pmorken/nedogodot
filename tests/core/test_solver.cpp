#include "cloth_solver.h"
#include "mesh_builders.h"

#include <cmath>

#include "test_support.h"
#include "thread_executor.h"

using namespace nedo;
using namespace nedo::test;

namespace {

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

struct StepCase {
  ClothModel model;
  SolverConfig config;
  ContactPairs all_pairs;
  BodyPlanes body;
  std::vector<Vec3> x;
  std::vector<Vec3> velocity;
};

StepCase load_step_case(const TensorArchive &fx) {
  StepCase c;
  REQUIRE(build_cloth_model(vec3s(get(fx, "rest")), int_rows<3>(get(fx, "faces")), mask(get(fx, "pinned")),
                            ClothMaterial{}, c.model)
              .ok());
  const auto &cfg = get(fx, "config").i32;
  c.config.iterations = cfg.at(0);
  c.config.initialization = static_cast<Initialization>(cfg.at(1));
  c.config.reuse_contacts = cfg.at(2) != 0;
  const auto &dat = get(fx, "dat").f32;
  c.config.dat.query_radius = dat.at(0);
  c.config.dat.gamma = dat.at(1);
  for (const auto &row : int_rows<2>(get(fx, "vt"))) {
    c.all_pairs.vt_vertex.push_back(row[0]);
    c.all_pairs.vt_face.push_back(row[1]);
  }
  for (const auto &row : int_rows<2>(get(fx, "ee"))) {
    c.all_pairs.ee_a.push_back(row[0]);
    c.all_pairs.ee_b.push_back(row[1]);
  }
  c.body.shapes = 1;
  c.body.points = vec3s(get(fx, "body.points"));
  c.body.displacement = vec3s(get(fx, "body.displacement"));
  c.body.normals = vec3s(get(fx, "body.normals"));
  c.x = vec3s(get(fx, "x"));
  c.velocity = vec3s(get(fx, "velocity"));
  return c;
}

} // namespace

namespace {

std::vector<Vec3> slice(const Tensor &t, size_t index) {
  const size_t stride = t.size() / t.dim(0);
  std::vector<Vec3> out(stride / 3);
  for (size_t i = 0; i < out.size(); ++i) {
    const size_t base = index * stride + 3 * i;
    out[i] = {t.f32[base], t.f32[base + 1], t.f32[base + 2]};
  }
  return out;
}

} // namespace

// The dynamics amplify round-off: a 1e-7 m input perturbation grows to ~1e-5 m within 4-5 steps
// once DAT truncations kick in. Free-running trajectories are therefore compared strictly only
// for the first steps; every step is additionally checked from the reference's exact pre-step
// state ("teacher forcing"), which isolates per-step correctness from that chaos.
TEST_CASE("solver steps match the upstream-composed reference (golden)") {
  constexpr size_t kStrictFreeRunSteps = 4;
  for (const char *name : {"step_adaptive.nta", "step_inertial.nta"}) {
    const std::string case_name = name;
    CAPTURE(case_name);
    const TensorArchive fx = load_fixture(name);
    const StepCase c = load_step_case(fx);
    const ContactPairs pairs = c.all_pairs;
    const std::vector<Vec3> pin_targets = {c.x[0]};
    StepControl control;
    control.pin_targets = &pin_targets;
    control.body = &c.body;
    const Tensor &expected = get(fx, "expected.positions");
    const size_t steps = expected.dim(0);

    SUBCASE("free-running") {
      ClothSolver solver(c.model, weights(), PhysicsParams{}, c.config);
      solver.set_detector([pairs](const std::vector<Vec3> &, ContactPairs &out) { out = pairs; });
      solver.reset(c.x, c.velocity);
      for (size_t s = 0; s < kStrictFreeRunSteps; ++s) {
        CAPTURE(s);
        solver.step(control);
        CHECK(closeness(flatten(solver.positions()), flatten(slice(expected, s)), 2e-6, 1e-4) <= 1.0);
      }
    }

    SUBCASE("teacher-forced, every step") {
      for (size_t s = 0; s < steps; ++s) {
        CAPTURE(s);
        ClothSolver solver(c.model, weights(), PhysicsParams{}, c.config);
        solver.set_detector([pairs](const std::vector<Vec3> &, ContactPairs &out) { out = pairs; });
        SolverState state;
        state.positions = slice(get(fx, "pre.positions"), s);
        state.velocity = slice(get(fx, "pre.velocity"), s);
        state.previous_velocity = slice(get(fx, "pre.previous_velocity"), s);
        state.history.last_gradient = slice(get(fx, "pre.g"), s);
        state.history.last_update = slice(get(fx, "pre.u"), s);
        const auto &ls = get(fx, "pre.log_scale").f32;
        state.history.log_scale = {ls.at(3 * s), ls.at(3 * s + 1), ls.at(3 * s + 2)};
        state.snapshot_reference = slice(get(fx, "pre.snapshot"), s);
        solver.set_state(state);
        solver.step(control);
        CHECK(closeness(flatten(solver.positions()), flatten(slice(expected, s)), 2e-6, 1e-4) <= 1.0);
        CHECK(solver.positions()[0].x == c.x[0].x); // pin held exactly
        CHECK(count_intersections(solver.positions(), c.model.faces, c.model.edges) == 0);
        if (s + 1 == steps) {
          CHECK(closeness(flatten(solver.velocity()), get(fx, "expected.velocity").f32, 1e-3, 1e-3) <= 1.0);
          const auto &want = get(fx, "expected.log_scale").f32;
          for (int k = 0; k < 3; ++k) {
            CHECK(solver.history().log_scale[k] == doctest::Approx(want.at(static_cast<size_t>(k))).epsilon(1e-4));
          }
        }
      }
    }
  }
}

TEST_CASE("the stored log step is capped at DAT's budget only with self-collision") {
  nedo::SolverConfig config;
  config.dat.query_radius = 0.02F;
  config.dat.gamma = 0.85F;
  CHECK(nedo::max_log_scale(config) == doctest::Approx(std::log(0.5 * 0.85 * 0.02)).epsilon(1e-6));
  config.self_collision = false;
  CHECK(std::isinf(nedo::max_log_scale(config)));
}

TEST_CASE("solver state round-trips through state() / set_state()") {
  const TensorArchive fx = load_fixture("step_adaptive.nta");
  const StepCase c = load_step_case(fx);
  const std::vector<Vec3> pin_targets = {c.x[0]};
  StepControl control;
  control.pin_targets = &pin_targets;
  control.body = &c.body;
  ClothSolver a(c.model, weights(), PhysicsParams{}, c.config);
  a.reset(c.x, c.velocity);
  a.step(control);
  a.step(control);
  ClothSolver b(c.model, weights(), PhysicsParams{}, c.config);
  b.set_state(a.state());
  a.step(control);
  b.step(control);
  CHECK(flatten(a.positions()) == flatten(b.positions()));
}

TEST_CASE("solver with the hash-grid detector stays intersection-free while layers are squeezed") {
  const TensorArchive fx = load_fixture("step_adaptive.nta");
  StepCase c = load_step_case(fx);
  c.config.iterations = 5;
  ClothSolver solver(c.model, weights(), PhysicsParams{}, c.config);
  solver.set_parallel(thread_parallel(16));
  solver.reset(c.x, c.velocity);
  const std::vector<Vec3> pin_targets = {c.x[0]};
  StepControl control;
  control.pin_targets = &pin_targets;
  control.body = &c.body;
  int detections = 0;
  for (int s = 0; s < 60; ++s) {
    const StepStats stats = solver.step(control);
    detections += stats.detections;
    REQUIRE(count_intersections(solver.positions(), c.model.faces, c.model.edges) == 0);
    for (const Vec3 &p : solver.positions()) {
      REQUIRE(std::isfinite(p.x + p.y + p.z));
    }
  }
  CHECK(detections > 0);
  // The ground plane at y = -4 mm (contact radius 2 mm) holds the sheet up.
  for (const Vec3 &p : solver.positions()) {
    CHECK(p.y > -0.004F);
  }
}

TEST_CASE("solver without self-collision free-falls under gravity") {
  ClothModel model;
  const std::vector<Vec3> rest = {{0, 0, 0}, {0.1F, 0, 0}, {0, 0, 0.1F}, {0.1F, 0, 0.1F}};
  REQUIRE(build_cloth_model(rest, {{{0, 2, 1}}, {{1, 2, 3}}}, {}, ClothMaterial{}, model).ok());
  SolverConfig config;
  config.self_collision = false;
  config.iterations = 20;
  ClothSolver solver(model, weights(), PhysicsParams{}, config);
  StepControl control;
  for (int s = 0; s < 30; ++s) {
    solver.step(control);
  }
  // After 0.1 s of free fall the sheet should be ~4.9 cm lower and still flat and unstretched.
  const float t = 30.0F / 300.0F;
  for (const Vec3 &p : solver.positions()) {
    CHECK(p.y == doctest::Approx(-0.5F * 9.81F * t * t).epsilon(0.1));
  }
  CHECK(length(solver.positions()[1] - solver.positions()[0]) == doctest::Approx(0.1F).epsilon(0.01));
}

namespace {

// Every iteration a step ran started above the gate's threshold; a step that stopped early stopped
// below it.
void check_gate(const StepStats &stats, float threshold, int iterations) {
  REQUIRE(stats.update_max.size() == static_cast<size_t>(stats.iterations));
  for (int k = 0; k < stats.iterations; ++k) {
    CHECK(stats.residual_max[static_cast<size_t>(k)] >= threshold);
  }
  if (stats.iterations < iterations) {
    REQUIRE(stats.residual_max.size() == static_cast<size_t>(stats.iterations) + 1);
    CHECK(stats.residual_max.back() < threshold);
  }
}

} // namespace

TEST_CASE("the convergence gate ends steps early without holding a body still") {
  ClothModel model;
  REQUIRE(make_grid_cloth(11, 0.2F, ClothMaterial{}, model).ok());
  SolverConfig config;
  config.iterations = 10;
  config.self_collision = false;
  config.convergence_tolerance = 0.5F; // NedoDeformable3D's cap
  const PhysicsParams physics;
  const float threshold = convergence_threshold(config, physics);
  CHECK(threshold == doctest::Approx(0.5F * physics.gravity * physics.dt * physics.dt));
  ClothSolver solver(model, weights(), physics, config);
  StepControl control;
  // At rest in the air the first residual is the whole gravity step: the sheet starts to fall.
  int skipped = 0;
  for (int s = 0; s < 30; ++s) {
    const StepStats stats = solver.step(control);
    check_gate(stats, threshold, config.iterations);
    skipped += config.iterations - stats.iterations;
  }
  CHECK(skipped > 0); // free fall needs few iterations
  const float t = 30.0F * physics.dt;
  for (const Vec3 &p : solver.positions()) {
    CHECK(p.y == doctest::Approx(-0.5F * physics.gravity * t * t).epsilon(0.1));
  }
  // A spring yanking a corner 10 cm: the step needs the network.
  Attachments springs;
  springs.add(0, solver.positions()[0] + Vec3{0, 0.1F, 0}, 500.0F);
  control.attachments = &springs;
  const StepStats yanked = solver.step(control);
  CHECK(yanked.iterations > 0);
  check_gate(yanked, threshold, config.iterations);
  // Fraction 0: every iteration, as upstream; no gravity: no gate.
  solver.config().convergence_tolerance = 0.0F;
  CHECK(solver.step(control).iterations == 10);
  solver.config().convergence_tolerance = 0.5F;
  solver.physics().gravity = 0.0F;
  CHECK(convergence_threshold(solver.config(), solver.physics()) == 0.0F);
  CHECK(solver.step(control).iterations == 10);
}

TEST_CASE("a vertex held by an attachment spring follows its moving target") {
  // A 20 cm sheet hangs from two compliant corner springs; a third spring grabs the opposite
  // corner and lifts it 10 cm over 0.5 s.
  ClothModel model;
  REQUIRE(make_grid_cloth(11, 0.2F, ClothMaterial{}, model).ok());
  SolverConfig config;
  config.iterations = 10;
  ClothSolver solver(model, weights(), PhysicsParams{}, config);
  const int32_t corner_a = 0;
  const int32_t corner_b = 10;
  const int32_t grabbed = 120;
  const float k = 200.0F;
  Attachments springs;
  springs.add(corner_a, model.rest[corner_a], k);
  springs.add(corner_b, model.rest[corner_b], k);
  springs.add(grabbed, model.rest[grabbed], k);
  StepControl control;
  control.attachments = &springs;
  const int steps = 150;
  for (int s = 1; s <= steps; ++s) {
    springs.targets[2] = model.rest[grabbed] + Vec3{0, 0.1F * static_cast<float>(s) / steps, 0};
    solver.step(control);
    REQUIRE(count_intersections(solver.positions(), model.faces, model.edges) == 0);
  }
  for (int s = 0; s < 60; ++s) { // settle at the final target
    solver.step(control);
  }
  // Each spring holds about a third of the sheet's weight: sag = weight / (3 k), well under 1 mm.
  double mass = 0.0;
  for (const float m : model.vertex_mass) {
    mass += m;
  }
  const double sag = mass * 9.81 / (3.0 * k);
  CAPTURE(sag);
  for (size_t a = 0; a < springs.size(); ++a) {
    const Vec3 &p = solver.positions()[static_cast<size_t>(springs.vertices[a])];
    CAPTURE(a);
    CHECK(length(p - springs.targets[a]) < 3.0 * sag + 1e-3);
  }
  // Without the springs the sheet falls.
  StepControl free_fall;
  for (int s = 0; s < 30; ++s) {
    solver.step(free_fall);
  }
  CHECK(solver.positions()[grabbed].y < springs.targets[2].y - 0.02F);
}
