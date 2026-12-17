#include "cloth_solver.h"
#include "dat_bodies.h"
#include "mesh_builders.h"

#include <cmath>
#include <memory>

#include "test_support.h"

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

RigidTransform translation(const Vec3 &origin) {
  RigidTransform t;
  t.origin = origin;
  return t;
}

// A sheet of n x n vertices spanning `size` in XZ at y = 0, pinned along x = 0 and x = size.
ClothModel pinned_sheet(int n, float size) {
  ClothModel grid;
  REQUIRE(make_grid_cloth(n, size, ClothMaterial{}, grid).ok());
  std::vector<uint8_t> pinned(grid.rest.size(), 0);
  for (size_t v = 0; v < grid.rest.size(); ++v) {
    pinned[v] = grid.rest[v].x < 1e-6F || grid.rest[v].x > size - 1e-6F ? 1 : 0;
  }
  ClothModel model;
  REQUIRE(build_cloth_model(grid.rest, grid.faces, pinned, ClothMaterial{}, model).ok());
  return model;
}

std::vector<Vec3> pin_targets_of(const ClothSolver &solver, const ClothModel &model) {
  std::vector<Vec3> targets;
  for (const int32_t v : solver.pin_indices()) {
    targets.push_back(model.rest[static_cast<size_t>(v)]);
  }
  return targets;
}

std::vector<Vec3> extended(const ClothSolver &solver) {
  std::vector<Vec3> x = solver.positions();
  x.insert(x.end(), solver.dat_body_positions().begin(), solver.dat_body_positions().end());
  return x;
}

} // namespace

TEST_CASE("a box's DAT mesh has 12 triangles and 18 edges") {
  const DatMesh box = DatMesh::box({0.1F, 0.2F, 0.3F});
  CHECK(box.vertices.size() == 8);
  CHECK(box.faces.size() == 12);
  CHECK(box.edges.size() == 18);
}

TEST_CASE("a blended pose matches the straight-line motion of its vertices") {
  RigidTransform a = translation({0.1F, 0.2F, 0.3F});
  RigidTransform b;
  const float angle = 0.3F;
  b.basis = {Vec3{std::cos(angle), 0, -std::sin(angle)}, Vec3{0, 1, 0}, Vec3{std::sin(angle), 0, std::cos(angle)}};
  b.origin = {0.4F, 0.0F, -0.1F};
  const Vec3 p{0.2F, -0.1F, 0.5F};
  for (const float t : {0.0F, 0.25F, 0.7F, 1.0F}) {
    const Vec3 line = a.apply(p) + (b.apply(p) - a.apply(p)) * t;
    CHECK(length(lerp_pose(a, b, t).apply(p) - line) < 1e-6F);
  }
  // Its rigid part is orthonormal (scale 1 here) and close to the blend.
  const RigidTransform half = rigid_part(lerp_pose(a, b, 0.5F));
  CHECK(std::fabs(dot(half.basis[0], half.basis[1])) < 1e-6F);
  CHECK(std::fabs(length(half.basis[2]) - length(half.basis[0])) < 1e-6F);
  CHECK(length(half.apply(p) - lerp_pose(a, b, 0.5F).apply(p)) < 0.01F);
}

TEST_CASE("detection with collider triangles matches brute force and pairs no two collider primitives") {
  ClothModel sheet;
  REQUIRE(make_grid_cloth(9, 0.2F, ClothMaterial{}, sheet).ok());
  // A small box just under the sheet and a large plate 1 cm below it (its faces are "large").
  std::vector<DatBodyState> bodies(2);
  bodies[0].mesh = std::make_shared<DatMesh>(DatMesh::box({0.03F, 0.005F, 0.03F}));
  bodies[0].target = translation({0.1F, -0.008F, 0.1F});
  bodies[1].mesh = std::make_shared<DatMesh>(DatMesh::box({0.5F, 0.002F, 0.5F}));
  bodies[1].target = translation({0.1F, -0.012F, 0.1F});
  bodies[1].first_vertex = bodies[0].mesh->vertices.size();
  const ContactFilter filter = ContactFilter::build(sheet.faces, sheet.edges, sheet.vertex_count(), 2);
  const ContactMesh mesh = ContactMesh::build(sheet.rest, sheet.faces, sheet.edges, nullptr, bodies);
  CHECK(mesh.large_faces.size() == 12);
  CHECK(mesh.large_edges.size() >= 12);

  std::vector<Vec3> x = sheet.rest;
  for (Vec3 &p : x) {
    p.y += 0.002F * std::sin(40.0F * p.x) * std::cos(30.0F * p.z);
  }
  for (const DatBodyState &b : bodies) {
    for (const Vec3 &p : b.mesh->vertices) {
      x.push_back(b.target.apply(p));
    }
  }
  DetectionInput in;
  in.positions = &x;
  in.faces = &mesh.faces;
  in.edges = &mesh.edges;
  in.filter = &filter;
  in.query_vertices = &mesh.query_vertices;
  in.radius = 0.02F;
  in.simulated_vertices = mesh.simulated_vertices;
  in.simulated_faces = mesh.simulated_faces;
  in.simulated_edges = mesh.simulated_edges;
  in.large_faces = &mesh.large_faces;
  in.large_edges = &mesh.large_edges;
  ContactPairs hashed;
  ContactPairs brute;
  detect_contacts(in, hashed);
  detect_contacts_brute_force(in, brute);
  CHECK(hashed.vt_vertex == brute.vt_vertex);
  CHECK(hashed.vt_face == brute.vt_face);
  CHECK(hashed.ee_a == brute.ee_a);
  CHECK(hashed.ee_b == brute.ee_b);
  size_t with_body = 0;
  for (size_t p = 0; p < hashed.vt_count(); ++p) {
    const bool body_vertex = static_cast<size_t>(hashed.vt_vertex[p]) >= mesh.simulated_vertices;
    const bool body_face = static_cast<size_t>(hashed.vt_face[p]) >= mesh.simulated_faces;
    CHECK_FALSE((body_vertex && body_face));
    with_body += body_vertex || body_face ? 1 : 0;
  }
  for (size_t p = 0; p < hashed.ee_count(); ++p) {
    CHECK(static_cast<size_t>(hashed.ee_a[p]) < mesh.simulated_edges);
    with_body += static_cast<size_t>(hashed.ee_b[p]) >= mesh.simulated_edges ? 1 : 0;
  }
  CHECK(with_body > 0);
}

TEST_CASE("a far DAT collider leaves the cloth's motion unchanged") {
  ClothModel sheet = pinned_sheet(9, 0.2F);
  SolverConfig config;
  config.iterations = 6;
  ClothSolver plain(sheet, weights(), PhysicsParams{}, config);
  ClothSolver with_body(sheet, weights(), PhysicsParams{}, config);
  const std::vector<Vec3> pins = pin_targets_of(plain, sheet);
  std::vector<DatBody> bodies(1);
  bodies[0].key = 7;
  bodies[0].mesh = std::make_shared<DatMesh>(DatMesh::box({0.05F, 0.05F, 0.05F}));
  bodies[0].start = translation({0.1F, -1.0F, 0.1F});
  bodies[0].target = bodies[0].start;
  StepControl a;
  a.pin_targets = &pins;
  StepControl b = a;
  b.dat_bodies = &bodies;
  for (int s = 0; s < 20; ++s) {
    plain.step(a);
    bodies[0].target.origin.y += 0.001F; // moving, but far below
    with_body.step(b);
    REQUIRE(plain.positions().size() == with_body.positions().size());
    for (size_t v = 0; v < plain.positions().size(); ++v) {
      REQUIRE(length(plain.positions()[v] - with_body.positions()[v]) == 0.0F);
    }
  }
  REQUIRE(with_body.dat_bodies().size() == 1);
  CHECK(with_body.dat_bodies()[0].reached == 1.0F);
  CHECK(length(with_body.dat_bodies()[0].pose().origin - bodies[0].target.origin) == 0.0F);
}

TEST_CASE("a thin plate swept up through a pinned sheet never crosses it (collider triangles in DAT)") {
  // A 30 cm sheet pinned along two edges; a 4 mm plate under its middle rises at 3 m/s. With its
  // triangles in DAT the sheet stays on top (lifted by cross contact on the plate's edges); with
  // contact planes alone the plate cuts through.
  const float size = 0.3F;
  ClothModel sheet = pinned_sheet(13, size);
  SolverConfig config;
  config.iterations = 8;
  const auto plate = std::make_shared<DatMesh>(DatMesh::box({0.05F, 0.002F, 0.25F}));
  Collider box;
  box.shape = ColliderShape::Box;
  box.half_extents = {0.05F, 0.002F, 0.25F};
  const float speed = 3.0F;
  const float start_y = -0.01F;
  const int steps = 50; // 0.5 m

  float lowest_dat = 1.0F;
  {
    ClothSolver solver(sheet, weights(), PhysicsParams{}, config);
    const std::vector<Vec3> pins = pin_targets_of(solver, sheet);
    std::vector<DatBody> bodies(1);
    bodies[0].key = 1;
    bodies[0].mesh = plate;
    bodies[0].start = translation({size / 2, start_y, size / 2});
    std::vector<Collider> colliders = {box};
    colliders[0].dat_body = 0;
    StepControl control;
    control.pin_targets = &pins;
    control.colliders = &colliders;
    control.dat_bodies = &bodies;
    for (int s = 1; s <= steps; ++s) {
      bodies[0].target = translation({size / 2, start_y + speed * static_cast<float>(s) * 1.0F / 300.0F, size / 2});
      solver.step(control);
      const ContactMesh &mesh = solver.contact_mesh();
      REQUIRE(count_intersections(extended(solver), mesh.faces, mesh.edges) == 0);
    }
    // The middle of the sheet ends above the copy's top face.
    const DatBodyState &copy = solver.dat_bodies()[0];
    for (const Vec3 &p : solver.positions()) {
      if (std::fabs(p.x - size / 2) < 0.04F && p.z > 0.05F && p.z < size - 0.05F) {
        lowest_dat = std::min(lowest_dat, p.y - (copy.pose().origin.y + 0.002F));
      }
    }
  }
  CHECK(lowest_dat > -1e-4F);

  // Contact planes alone: the plate (at its real pose) ends above part of the sheet's middle.
  ClothSolver solver(sheet, weights(), PhysicsParams{}, config);
  const std::vector<Vec3> pins = pin_targets_of(solver, sheet);
  std::vector<Collider> colliders = {box};
  StepControl control;
  control.pin_targets = &pins;
  control.colliders = &colliders;
  float y = start_y;
  for (int s = 1; s <= steps; ++s) {
    colliders[0].previous = translation({size / 2, y, size / 2});
    y = start_y + speed * static_cast<float>(s) / 300.0F;
    colliders[0].current = translation({size / 2, y, size / 2});
    solver.step(control);
  }
  bool below = false;
  for (const Vec3 &p : solver.positions()) {
    below = below || (std::fabs(p.x - size / 2) < 0.04F && p.y < y - 0.002F);
  }
  CHECK(below);
}

TEST_CASE("steps onto a static collider in DAT match upstream BodyDAT / JointBody (golden)") {
  const TensorArchive fx = load_fixture("step_body_dat.nta");
  ClothModel model;
  REQUIRE(build_cloth_model(vec3s(get(fx, "rest")), int_rows<3>(get(fx, "faces")), {}, ClothMaterial{}, model).ok());
  SolverConfig config;
  const auto &cfg = get(fx, "config").i32;
  config.iterations = cfg.at(0);
  config.initialization = static_cast<Initialization>(cfg.at(1));
  config.reuse_contacts = cfg.at(2) != 0;
  config.dat.query_radius = get(fx, "dat").f32.at(0);
  config.dat.gamma = get(fx, "dat").f32.at(1);
  ContactPairs pairs;
  for (const auto &row : int_rows<2>(get(fx, "vt"))) {
    pairs.vt_vertex.push_back(row[0]);
    pairs.vt_face.push_back(row[1]);
  }
  for (const auto &row : int_rows<2>(get(fx, "ee"))) {
    pairs.ee_a.push_back(row[0]);
    pairs.ee_b.push_back(row[1]);
  }
  auto body_mesh = std::make_shared<DatMesh>();
  body_mesh->vertices = vec3s(get(fx, "body.vertices"));
  body_mesh->faces = int_rows<3>(get(fx, "body.faces"));
  body_mesh->edges = int_rows<2>(get(fx, "body.edges"));
  auto collider_mesh = std::make_shared<ColliderMesh>();
  REQUIRE(ColliderMesh::build(body_mesh->vertices, body_mesh->faces, *collider_mesh).ok());
  std::vector<Collider> colliders(1);
  colliders[0].shape = ColliderShape::Mesh;
  colliders[0].mesh = collider_mesh;
  colliders[0].dat_body = 0;
  std::vector<DatBody> bodies(1);
  bodies[0].key = 3;
  bodies[0].mesh = body_mesh;
  StepControl control;
  control.colliders = &colliders;
  control.dat_bodies = &bodies;

  const Tensor &expected = get(fx, "expected.positions");
  const auto frame = [](const Tensor &t, size_t s) {
    const size_t stride = t.size() / t.dim(0);
    std::vector<Vec3> out(stride / 3);
    for (size_t i = 0; i < out.size(); ++i) {
      out[i] = {t.f32[s * stride + 3 * i], t.f32[s * stride + 3 * i + 1], t.f32[s * stride + 3 * i + 2]};
    }
    return out;
  };
  const auto flat = [](const std::vector<Vec3> &v) {
    std::vector<float> out;
    for (const Vec3 &p : v) {
      out.insert(out.end(), {p.x, p.y, p.z});
    }
    return out;
  };
  // Free-running and from the reference's own pre-step state ("teacher-forced"). Hitting the box
  // amplifies rounding (a 1-ulp change of the start positions moves the contact steps by up to
  // 0.1 mm in the reference itself); the fixture records that sensitivity, which sets the tolerance.
  const auto &forced_sensitivity = get(fx, "sensitivity.forced").f32;
  const auto &free_sensitivity = get(fx, "sensitivity.free").f32;
  const auto tolerance = [](float sensitivity) { return 2e-6 + 4.0 * static_cast<double>(sensitivity); };
  float free_scale = 0.0F;
  ClothSolver solver(model, weights(), PhysicsParams{}, config);
  solver.set_detector([pairs](const std::vector<Vec3> &, ContactPairs &out) { out = pairs; });
  solver.reset(vec3s(get(fx, "x")), vec3s(get(fx, "velocity")));
  size_t truncated = 0;
  for (size_t s = 0; s < expected.dim(0); ++s) {
    CAPTURE(s);
    truncated += solver.step(control).truncated_vertices;
    free_scale = std::max(free_scale, free_sensitivity.at(s));
    CHECK(closeness(flat(solver.positions()), flat(frame(expected, s)), tolerance(free_scale), 1e-4) <= 1.0);
    ClothSolver forced(model, weights(), PhysicsParams{}, config);
    forced.set_detector([pairs](const std::vector<Vec3> &, ContactPairs &out) { out = pairs; });
    SolverState state;
    state.positions = frame(get(fx, "pre.positions"), s);
    state.velocity = frame(get(fx, "pre.velocity"), s);
    state.previous_velocity = frame(get(fx, "pre.previous_velocity"), s);
    state.history.last_gradient = frame(get(fx, "pre.g"), s);
    state.history.last_update = frame(get(fx, "pre.u"), s);
    const auto &ls = get(fx, "pre.log_scale").f32;
    state.history.log_scale = {ls.at(3 * s), ls.at(3 * s + 1), ls.at(3 * s + 2)};
    state.snapshot_reference = frame(get(fx, "pre.snapshot"), s);
    forced.set_state(state);
    forced.step(control);
    CHECK(closeness(flat(forced.positions()), flat(frame(expected, s)), tolerance(forced_sensitivity.at(s)), 1e-4) <=
          1.0);
  }
  CHECK(truncated > 0); // the box's triangles truncated the falling sheet
  // The sheet rests on the box top (y = 0).
  float lowest = 1.0F;
  for (const Vec3 &p : solver.positions()) {
    if (std::fabs(p.x - 0.02F) < 0.12F && std::fabs(p.z - 0.01F) < 0.12F) {
      lowest = std::min(lowest, p.y);
    }
  }
  CHECK(lowest > 0.0F);
}

TEST_CASE("steps onto a deforming collider in DAT match upstream BodyDAT / JointBody (golden)") {
  // A box rising and bulging under a falling sheet, faster than the sheet gets out of the way: DAT
  // holds parts of its copy back, vertex by vertex, and the contact planes follow the copy.
  const TensorArchive fx = load_fixture("step_body_dat_deforming.nta");
  ClothModel model;
  REQUIRE(build_cloth_model(vec3s(get(fx, "rest")), int_rows<3>(get(fx, "faces")), {}, ClothMaterial{}, model).ok());
  SolverConfig config;
  const auto &cfg = get(fx, "config").i32;
  config.iterations = cfg.at(0);
  config.initialization = static_cast<Initialization>(cfg.at(1));
  config.reuse_contacts = cfg.at(2) != 0;
  config.dat.query_radius = get(fx, "dat").f32.at(0);
  config.dat.gamma = get(fx, "dat").f32.at(1);
  ContactPairs pairs;
  for (const auto &row : int_rows<2>(get(fx, "vt"))) {
    pairs.vt_vertex.push_back(row[0]);
    pairs.vt_face.push_back(row[1]);
  }
  for (const auto &row : int_rows<2>(get(fx, "ee"))) {
    pairs.ee_a.push_back(row[0]);
    pairs.ee_b.push_back(row[1]);
  }
  const auto frame = [](const Tensor &t, size_t s) {
    const size_t stride = t.size() / t.dim(0);
    std::vector<Vec3> out(stride / 3);
    for (size_t i = 0; i < out.size(); ++i) {
      out[i] = {t.f32[s * stride + 3 * i], t.f32[s * stride + 3 * i + 1], t.f32[s * stride + 3 * i + 2]};
    }
    return out;
  };
  const auto flat = [](const std::vector<Vec3> &v) {
    std::vector<float> out;
    for (const Vec3 &p : v) {
      out.insert(out.end(), {p.x, p.y, p.z});
    }
    return out;
  };
  const Tensor &frames = get(fx, "body.frames");
  auto collider_mesh = std::make_shared<ColliderMesh>();
  REQUIRE(ColliderMesh::build(frame(frames, 0), int_rows<3>(get(fx, "body.faces")), *collider_mesh).ok());
  // The mesh keeps the faces' order and the vertices' (the box has no unused vertices).
  REQUIRE(collider_mesh->vertices.size() == frame(frames, 0).size());
  auto body_mesh = std::make_shared<DatMesh>(DatMesh::concatenate({collider_mesh.get()}));

  const Tensor &expected = get(fx, "expected.positions");
  const Tensor &expected_body = get(fx, "expected.body");
  const auto &sensitivity = get(fx, "sensitivity.free").f32;
  const auto tolerance = [](float s) { return 2e-6 + 4.0 * static_cast<double>(s); };
  ClothSolver solver(model, weights(), PhysicsParams{}, config);
  solver.set_detector([pairs](const std::vector<Vec3> &, ContactPairs &out) { out = pairs; });
  solver.reset(vec3s(get(fx, "x")), vec3s(get(fx, "velocity")));
  float scale = 0.0F;
  float behind = 0.0F;
  for (size_t s = 0; s < expected.dim(0); ++s) {
    CAPTURE(s);
    auto motion = std::make_shared<MeshMotion>();
    REQUIRE(MeshMotion::make(*collider_mesh, frame(frames, s), frame(frames, s + 1), *motion).ok());
    std::vector<Collider> colliders(1);
    colliders[0].shape = ColliderShape::Mesh;
    colliders[0].mesh = collider_mesh;
    colliders[0].motion = motion;
    colliders[0].dat_body = 0;
    std::vector<DatBody> bodies(1);
    bodies[0].key = 3;
    bodies[0].mesh = body_mesh;
    bodies[0].surface = collider_mesh;
    bodies[0].motion = motion;
    StepControl control;
    control.colliders = &colliders;
    control.dat_bodies = &bodies;
    solver.step(control);
    REQUIRE(solver.dat_bodies().size() == 1);
    scale = std::max(scale, sensitivity.at(s));
    CHECK(closeness(flat(solver.positions()), flat(frame(expected, s)), tolerance(scale), 1e-4) <= 1.0);
    CHECK(closeness(flat(solver.dat_body_positions()), flat(frame(expected_body, s)), tolerance(scale), 1e-4) <= 1.0);
    const std::vector<Vec3> target = frame(frames, s + 1);
    for (size_t v = 0; v < target.size(); ++v) {
      behind = std::max(behind, length(solver.dat_body_positions()[v] - target[v]));
    }
  }
  CHECK(behind > 0.005F); // parts of the copy were held back
}

TEST_CASE("cross contact: the barrier's gradient matches finite differences of the energy") {
  // A 3 x 3 sheet; a small triangle body whose vertex dips 1 mm above a sheet face and whose edge
  // passes 1 mm above a sheet edge, all inside the 2 mm contact radius.
  ClothModel sheet;
  REQUIRE(make_grid_cloth(3, 0.04F, ClothMaterial{}, sheet).ok());
  std::vector<DatBodyState> bodies(1);
  auto mesh = std::make_shared<DatMesh>();
  mesh->vertices = {{0.013F, 0.001F, 0.007F}, {0.005F, 0.0012F, 0.031F}, {0.035F, 0.0011F, 0.033F}};
  mesh->faces = {{0, 1, 2}};
  mesh->build_edges();
  bodies[0].mesh = mesh;
  const ContactMesh contact = ContactMesh::build(sheet.rest, sheet.faces, sheet.edges, nullptr, bodies);
  std::vector<Vec3d> x;
  for (const Vec3 &p : sheet.rest) {
    x.emplace_back(p);
  }
  for (const Vec3 &p : mesh->vertices) {
    x.emplace_back(p);
  }
  std::vector<Vec3> xf(x.begin(), x.end());
  DetectionInput in;
  in.positions = &xf;
  in.faces = &contact.faces;
  in.edges = &contact.edges;
  in.query_vertices = &contact.query_vertices;
  in.radius = 0.02F;
  in.simulated_vertices = contact.simulated_vertices;
  in.simulated_faces = contact.simulated_faces;
  in.simulated_edges = contact.simulated_edges;
  ContactPairs all;
  detect_contacts_brute_force(in, all);
  const CrossContactPairs cross =
      CrossContactPairs::select(all, contact.simulated_vertices, contact.simulated_faces, contact.simulated_edges);
  REQUIRE(cross.pairs.vt_count() > 0);
  REQUIRE(cross.pairs.ee_count() > 0);
  std::vector<Vec3d> previous = x;
  for (size_t v = 0; v < sheet.rest.size(); ++v) {
    previous[v] += Vec3d{0.0004 * static_cast<double>(v % 3), 0.0, -0.0003}; // slip, for friction
  }
  // Friction's load is lagged (as upstream), so only the barrier's gradient is the energy's exactly.
  CrossContactParams params;
  params.friction = 0.0F;
  params.friction_epsilon = 0.01F / 300.0F;
  std::vector<Vec3d> gradient(sheet.rest.size());
  cross_contact_gradient(cross, contact.faces, contact.edges, x, previous, params, gradient);
  const double h = 1e-7;
  double worst = 0.0;
  double scale = 0.0;
  for (size_t v = 0; v < sheet.rest.size(); ++v) {
    for (int k = 0; k < 3; ++k) {
      std::vector<Vec3d> plus = x;
      std::vector<Vec3d> minus = x;
      (k == 0 ? plus[v].x : k == 1 ? plus[v].y : plus[v].z) += h;
      (k == 0 ? minus[v].x : k == 1 ? minus[v].y : minus[v].z) -= h;
      const double numeric = (cross_contact_energy(cross, contact.faces, contact.edges, plus, previous, params) -
                              cross_contact_energy(cross, contact.faces, contact.edges, minus, previous, params)) /
                             (2.0 * h);
      const double analytic = k == 0 ? gradient[v].x : k == 1 ? gradient[v].y : gradient[v].z;
      worst = std::max(worst, std::fabs(numeric - analytic));
      scale = std::max(scale, std::fabs(analytic));
    }
  }
  CAPTURE(worst);
  CAPTURE(scale);
  CHECK(scale > 1e-3);
  CHECK(worst < 1e-4 * scale + 1e-8);
}

TEST_CASE("a collider crossing the cloth waits outside DAT until it is clear") {
  // A thin vertical plate stuck through the middle of a pinned sheet: DAT would keep it stuck, so
  // it acts through its contact planes only; lifted clear, it joins.
  ClothModel sheet = pinned_sheet(9, 0.2F);
  SolverConfig config;
  config.iterations = 4;
  ClothSolver solver(sheet, weights(), PhysicsParams{}, config);
  const std::vector<Vec3> pins = pin_targets_of(solver, sheet);
  const Vec3 half{0.002F, 0.05F, 0.06F};
  std::vector<DatBody> bodies(1);
  bodies[0].key = 5;
  bodies[0].mesh = std::make_shared<DatMesh>(DatMesh::box(half));
  bodies[0].start = translation({0.1F, 0.0F, 0.1F});
  bodies[0].target = bodies[0].start;
  std::vector<Collider> colliders(1);
  colliders[0].shape = ColliderShape::Box;
  colliders[0].half_extents = half;
  colliders[0].dat_body = 0;
  colliders[0].previous = bodies[0].start;
  colliders[0].current = bodies[0].start;
  StepControl control;
  control.pin_targets = &pins;
  control.colliders = &colliders;
  control.dat_bodies = &bodies;
  const StepStats crossing = solver.step(control);
  CHECK(crossing.waiting_bodies == 1);
  CHECK(solver.dat_bodies().empty());
  // Lift it 10 cm above the sheet: clear, so it joins.
  bodies[0].start = translation({0.1F, 0.1F, 0.1F});
  bodies[0].target = bodies[0].start;
  colliders[0].previous = bodies[0].start;
  colliders[0].current = bodies[0].start;
  const StepStats clear = solver.step(control);
  CHECK(clear.waiting_bodies == 0);
  REQUIRE(solver.dat_bodies().size() == 1);
  const ContactMesh &mesh = solver.contact_mesh();
  std::vector<Vec3> x = solver.positions();
  x.insert(x.end(), solver.dat_body_positions().begin(), solver.dat_body_positions().end());
  CHECK(count_intersections(x, mesh.faces, mesh.edges) == 0);
}
