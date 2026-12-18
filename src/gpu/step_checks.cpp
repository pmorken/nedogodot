#include "step_checks.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <string>

#include "cloth_solver.h"
#include "colliders.h"
#include "contact_detection.h"
#include "gpu_solver.h"
#include "mesh_builders.h"
#include "tet_meshes.h"
#include "tet_model.h"

namespace nedo::gpu {

namespace {

constexpr uint32_t kMaxStepVertices = 3200; // the CPU reference takes about 0.1 s per step here
constexpr int kWarmupSteps = 15;            // long enough to reach the sphere and fold
constexpr int kComparedSteps = 6;
constexpr int kFreeSteps = 90;
// The GPU differs from the CPU by rounding in every operation, and a step chains 8 iterations of
// gradient, network and DAT, which amplify it. The CPU's own sensitivity to rounding is measured by
// stepping it a second time from the same state with every coordinate perturbed by one ulp; the
// GPU may differ from the CPU by at most this factor times that (plus rounding at the coordinate
// scale), as the kernel checks do (kFloatErrorFactor).
constexpr double kFloatErrorFactor = 4.0;
constexpr double kRoundingTolerance = 1e-6;

// Every coordinate moved by one ulp, in a random direction.
void perturb(std::vector<Vec3> &points, std::mt19937 &rng) {
  std::bernoulli_distribution up(0.5);
  for (Vec3 &p : points) {
    for (float *c : {&p.x, &p.y, &p.z}) {
      *c = std::nextafter(*c,
                          up(rng) ? std::numeric_limits<float>::infinity() : -std::numeric_limits<float>::infinity());
    }
  }
}

SolverState perturbed(const SolverState &state, std::mt19937 &rng) {
  SolverState out = state;
  perturb(out.positions, rng);
  return out;
}

// The colliders with every deforming mesh's vertices moved by one ulp too: the GPU rounds the
// collider's positions and normals differently as well, and the CPU's sensitivity must cover it.
std::vector<Collider> perturbed(const std::vector<Collider> &colliders, std::mt19937 &rng) {
  std::vector<Collider> out = colliders;
  for (Collider &c : out) {
    if (c.motion && c.mesh) {
      std::vector<Vec3> from = c.motion->from;
      std::vector<Vec3> to = c.motion->to;
      perturb(from, rng);
      perturb(to, rng);
      auto motion = std::make_shared<MeshMotion>();
      if (MeshMotion::make(*c.mesh, std::move(from), std::move(to), *motion).ok()) {
        c.motion = std::move(motion);
      }
    }
  }
  return out;
}

struct Scene {
  ClothModel model;
  std::vector<Collider> colliders;
  std::vector<Vec3> pin_targets;
  PhysicsParams physics;
  std::vector<DatBody> bodies; // colliders in DAT (moved by advance_bodies)
  // A deforming mesh collider (colliders[0], its motion renewed by advance_bodies): rest positions
  // and where its vertices ended the last step.
  std::vector<Vec3> deforming_rest;
  std::vector<Vec3> deforming_last;
  float deforming_speed = 1.0F; // multiplies the ball's rise
};

// The DAT plate: under the sheet's middle, rising 1 mm per step.
constexpr float kPlateSpeed = 0.001F; // metres per step
constexpr float kPlateStart = -0.012F;

void add_dat_plate(Scene &scene) {
  Vec3 lo = scene.model.rest.front();
  Vec3 hi = lo;
  for (const Vec3 &p : scene.model.rest) {
    lo = vmin(lo, p);
    hi = vmax(hi, p);
  }
  const Vec3 centre = (lo + hi) * 0.5F;
  const Vec3 half{0.3F * (hi.x - lo.x), 0.002F, 0.6F * (hi.z - lo.z)};
  Collider plate;
  plate.shape = ColliderShape::Box;
  plate.half_extents = half;
  plate.dat_body = 0;
  scene.colliders = {plate};
  DatBody body;
  body.key = 1;
  body.mesh = std::make_shared<DatMesh>(DatMesh::box(half));
  body.start.origin = {centre.x, kPlateStart, centre.z};
  body.target = body.start;
  scene.bodies = {body};
}

// The deforming ball: the sphere's surface as a mesh, swelling, rising and twisting every step.
std::vector<Vec3> deformed_ball(const std::vector<Vec3> &rest, const Vec3 &centre, int step, float speed) {
  const float k = static_cast<float>(step + 1);
  const float scale = 1.0F + 0.004F * k;
  const float twist = 0.02F * k;
  std::vector<Vec3> out;
  out.reserve(rest.size());
  for (const Vec3 &p : rest) {
    const Vec3 d = p - centre;
    out.push_back(
        centre + Vec3{0.0F, 0.0003F * speed * k, 0.0F} +
        Vec3{std::cos(twist) * d.x - std::sin(twist) * d.z, d.y, std::sin(twist) * d.x + std::cos(twist) * d.z} *
            scale);
  }
  return out;
}

bool add_deforming_ball(Scene &scene, bool in_dat, std::string &error) {
  const Collider sphere = scene.colliders.at(0);
  TetMesh ball;
  ClothModel surface;
  ColliderMesh mesh;
  Status status = make_tet_ball(sphere.radius, 5, ball);
  if (status.ok()) {
    status = build_tet_model(ball.vertices, ball.tets, {}, TetMaterial{}, surface);
  }
  std::vector<Vec3> rest;
  if (status.ok()) {
    for (const Vec3 &p : surface.rest) {
      rest.push_back(p + sphere.current.origin);
    }
    status = ColliderMesh::build(rest, surface.faces, mesh);
  }
  if (!status.ok()) {
    error = status.message();
    return false;
  }
  Collider collider;
  collider.shape = ColliderShape::Mesh;
  collider.mesh = std::make_shared<const ColliderMesh>(std::move(mesh));
  scene.deforming_rest = rest;
  scene.deforming_last = rest;
  if (in_dat) {
    // Its triangles in DAT, rising ten times as fast (3 mm per step, 0.9 m/s) into a pinned sheet,
    // so that DAT holds parts of its copy back every step.
    collider.dat_body = 0;
    DatBody body;
    body.key = 1;
    body.mesh = std::make_shared<const DatMesh>(DatMesh::concatenate({collider.mesh.get()}));
    body.surface = collider.mesh;
    scene.bodies = {body};
    scene.deforming_speed = 10.0F;
  }
  scene.colliders = {collider};
  return true;
}

// Moves the plate, or deforms the ball, to its pose after step `step` (counting from 0).
void advance_bodies(Scene &scene, int step) {
  if (!scene.deforming_rest.empty()) {
    Collider &collider = scene.colliders[0];
    const Vec3 centre = collider.mesh->lo * 0.5F + collider.mesh->hi * 0.5F;
    auto motion = std::make_shared<MeshMotion>();
    motion->key = 1;
    std::vector<Vec3> to = deformed_ball(scene.deforming_rest, centre, step, scene.deforming_speed);
    if (MeshMotion::make(*collider.mesh, scene.deforming_last, to, *motion).ok()) {
      scene.deforming_last = std::move(to);
      collider.motion = std::move(motion);
    }
    if (!scene.bodies.empty()) {
      scene.bodies[0].motion = collider.motion;
    }
    return;
  }
  if (scene.bodies.empty()) {
    return;
  }
  DatBody &body = scene.bodies[0];
  body.target.origin.y = kPlateStart + kPlateSpeed * static_cast<float>(step + 1);
}

// Two soft balls in one body (Stable Neo-Hookean tets, about `vertex_count` vertices in all): the
// lower resting on a floor plane, the upper 3 mm above it, inside the 5 mm query radius, so it
// falls onto the lower and the steps include surface self-contact, DAT and snapshot refreshes.
// NedoSoftBody3D's collider stiffness. The lower ball's two bottom-most vertices are pinned when
// `pins` is set.
bool make_soft_scene(uint32_t vertex_count, bool pins, Scene &scene, std::string &error) {
  const uint32_t capped = std::min<uint32_t>(vertex_count, 3000) / 2;
  const int resolution = std::clamp(static_cast<int>(std::cbrt(static_cast<double>(capped))), 4, 10);
  const float radius = 0.04F;
  TetMesh ball;
  Status status = make_tet_ball(radius, resolution, ball);
  std::vector<Vec3> rest = ball.vertices;
  std::vector<std::array<int32_t, 4>> tets = ball.tets;
  const auto offset = static_cast<int32_t>(rest.size());
  for (const Vec3 &p : ball.vertices) {
    rest.push_back(p + Vec3{0.01F, 2.0F * radius + 0.003F, 0.0F});
  }
  for (auto t : ball.tets) {
    for (int32_t &v : t) {
      v += offset;
    }
    tets.push_back(t);
  }
  std::vector<uint8_t> pinned;
  if (status.ok() && pins) {
    pinned.assign(rest.size(), 0);
    std::vector<size_t> order(static_cast<size_t>(offset));
    for (size_t v = 0; v < order.size(); ++v) {
      order[v] = v;
    }
    std::partial_sort(order.begin(), order.begin() + 2, order.end(),
                      [&](size_t a, size_t b) { return rest[a].y < rest[b].y; });
    pinned[order[0]] = 1;
    pinned[order[1]] = 1;
  }
  if (status.ok()) {
    TetMaterial material;
    material.young_modulus = 5.0e4F;
    status = build_tet_model(rest, tets, pinned, material, scene.model);
  }
  if (!status.ok()) {
    error = status.message();
    return false;
  }
  for (size_t v = 0; v < scene.model.pinned.size(); ++v) {
    if (scene.model.pinned[v] != 0) {
      scene.pin_targets.push_back(scene.model.rest[v]);
    }
  }
  Collider floor;
  floor.shape = ColliderShape::Plane;
  floor.plane_d = -radius - 0.001F;
  scene.colliders = {floor};
  scene.physics.body_contact_stiffness = 1.0e4F; // as NedoSoftBody3D
  return true;
}

bool make_scene(uint32_t vertex_count, uint32_t seed, bool pins, Scene &scene, std::string &error) {
  const uint32_t capped = std::min(vertex_count, kMaxStepVertices);
  const int side = std::max(4, static_cast<int>(std::sqrt(static_cast<double>(capped) / 2.0)));
  const float size = 0.016F * static_cast<float>(side - 1);
  ClothModel layered;
  Status status = make_layered_cloth(side, size, 2, 0.006F, 0.001F, seed, ClothMaterial{}, layered);
  if (status.ok() && pins) {
    // Two corners of the top layer.
    std::vector<uint8_t> pinned(layered.vertex_count(), 0);
    const size_t top = static_cast<size_t>(side) * static_cast<size_t>(side);
    pinned[top] = 1;
    pinned[top + static_cast<size_t>(side) - 1] = 1;
    status = build_cloth_model(layered.rest, layered.faces, pinned, ClothMaterial{}, scene.model);
    for (size_t v = 0; v < pinned.size(); ++v) {
      if (pinned[v] != 0) {
        scene.pin_targets.push_back(layered.rest[v]);
      }
    }
  } else {
    scene.model = layered;
  }
  if (!status.ok()) {
    error = status.message();
    return false;
  }
  Collider sphere;
  sphere.shape = ColliderShape::Sphere;
  sphere.radius = 0.3F * size;
  sphere.previous.origin = Vec3{0.0F, -sphere.radius - 0.004F, 0.0F};
  sphere.current = sphere.previous;
  scene.colliders = {sphere};
  return true;
}

double max_difference(const std::vector<Vec3> &a, const std::vector<Vec3> &b) {
  double worst = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const Vec3 d = a[i] - b[i];
    worst = std::max({worst, static_cast<double>(std::fabs(d.x)), static_cast<double>(std::fabs(d.y)),
                      static_cast<double>(std::fabs(d.z))});
  }
  return worst;
}

bool all_finite(const std::vector<Vec3> &a) {
  return std::all_of(a.begin(), a.end(),
                     [](const Vec3 &v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); });
}

struct Variant {
  const char *name;
  Initialization initialization;
  bool self_collision;
  bool pins;
  bool soft = false;        // a soft ball on the floor instead of the falling sheet
  bool dat_plate = false;   // a rising plate in DAT instead of the sphere
  float convergence = 0.0F; // SolverConfig::convergence_tolerance
  bool deforming = false;   // the sphere as a deforming mesh (swelling, rising, twisting)
  bool in_dat = false;      // that mesh's triangles in DAT
  bool stitched = false;    // the two layers' edges stitched together (add_layer_stitches)
};

// Stitches the top layer's border onto the bottom layer's (6 mm below): alternately vertex onto
// vertex (ratio 0) and onto the middle of the bottom border's next edge, as a seam closing.
Status add_layer_stitches(ClothModel &model, size_t side) {
  const size_t layer = side * side;
  std::vector<std::array<int32_t, 3>> stitches;
  std::vector<float> ratios;
  for (size_t r = 0; r < side; ++r) {
    for (size_t c = 0; c < side; ++c) {
      if (r != 0 && c != 0 && r != side - 1 && c != side - 1) {
        continue;
      }
      const size_t v = r * side + c;
      const size_t next = c + 1 < side ? v + 1 : (r + 1 < side ? v + side : v - side);
      const bool middle = (r + c) % 2 == 1;
      stitches.push_back({static_cast<int32_t>(layer + v), static_cast<int32_t>(v), static_cast<int32_t>(next)});
      ratios.push_back(middle ? 0.5F : 0.0F);
    }
  }
  return add_stitches(model, stitches, ratios, 200.0F);
}

SolverConfig config_for(const Variant &variant) {
  SolverConfig config;
  config.iterations = 8;
  config.filter_rings = 1; // as NedoCloth3D and NedoSoftBody3D
  config.initialization = variant.initialization;
  config.self_collision = variant.self_collision;
  config.convergence_tolerance = variant.convergence;
  if (variant.soft) { // as NedoSoftBody3D (upstream's squishy ball)
    config.iterations = 15;
    config.dat.query_radius = 0.005F;
    config.filter_rings = 2;
    config.rest_exclusion_radius = 0.0025F;
  }
  return config;
}

bool make_variant_scene(const Variant &variant, uint32_t vertex_count, uint32_t seed, Scene &scene,
                        std::string &error) {
  const bool ok = variant.soft ? make_soft_scene(vertex_count, variant.pins, scene, error)
                               : make_scene(vertex_count, seed, variant.pins, scene, error);
  if (ok && variant.dat_plate) {
    add_dat_plate(scene);
  }
  if (ok && variant.stitched) {
    const auto side =
        static_cast<size_t>(std::lround(std::sqrt(static_cast<double>(scene.model.vertex_count()) / 2.0)));
    const Status status = add_layer_stitches(scene.model, side);
    if (!status.ok()) {
      error = status.message();
      return false;
    }
  }
  if (ok && variant.deforming) {
    return add_deforming_ball(scene, variant.in_dat, error);
  }
  return ok;
}

size_t inverted_tets(const ClothModel &model, const std::vector<Vec3> &x) {
  size_t count = 0;
  for (const auto &t : model.tets) {
    const Vec3 &a = x[static_cast<size_t>(t[0])];
    const Vec3 e1 = x[static_cast<size_t>(t[1])] - a;
    const Vec3 e2 = x[static_cast<size_t>(t[2])] - a;
    const Vec3 e3 = x[static_cast<size_t>(t[3])] - a;
    count += dot(e1, cross(e2, e3)) < 0.0F ? 1 : 0;
  }
  return count;
}

CheckResult compare_steps(const std::shared_ptr<Device> &device, const Variant &variant, uint32_t vertex_count,
                          uint32_t seed, const NetworkWeights &weights) {
  CheckResult result;
  result.kernel = "solver step";
  Scene scene;
  if (!make_variant_scene(variant, vertex_count, seed, scene, result.error)) {
    return result;
  }
  const PhysicsParams physics = scene.physics;
  const SolverConfig config = config_for(variant);
  // The convergence gate only in the compared steps: warmed up with it, the scene could stay in
  // free fall (the initial guess solves it) and never reach contact.
  SolverConfig warmup = config;
  warmup.convergence_tolerance = 0.0F;
  ClothSolver cpu(scene.model, weights, physics, warmup);
  ClothSolver cpu_perturbed(scene.model, weights, physics, config);
  std::mt19937 rng(seed);
  double cpu_error = 0.0;
  godot::String error;
  const auto gpu = GpuClothSolver::create(device, scene.model, weights, physics, config, error);
  if (!gpu) {
    result.error = error.utf8().get_data();
    return result;
  }
  StepControl control;
  control.colliders = &scene.colliders;
  control.pin_targets = variant.pins ? &scene.pin_targets : nullptr;
  control.dat_bodies = scene.bodies.empty() ? nullptr : &scene.bodies;
  for (int s = 0; s < kWarmupSteps; ++s) {
    advance_bodies(scene, s);
    cpu.step(control);
  }
  cpu.config().convergence_tolerance = config.convergence_tolerance;
  int cpu_detections = 0;
  int gpu_detections = 0;
  size_t cpu_truncated = 0;
  size_t gpu_truncated = 0;
  size_t cpu_held = 0;
  size_t gpu_held = 0;
  int cpu_iterations = 0;
  int gpu_iterations = 0;
  double gpu_seconds = 0.0;
  for (int s = 0; s < kComparedSteps; ++s) {
    advance_bodies(scene, kWarmupSteps + s);
    // Restored solvers start their DAT copies afresh: where the copies are in the CPU solver.
    for (size_t b = 0; b < cpu.dat_bodies().size(); ++b) {
      const DatBodyState &copy = cpu.dat_bodies()[b];
      scene.bodies[b].start = copy.pose();
      if (copy.deforming()) {
        const auto at = cpu.dat_body_positions().begin() + static_cast<std::ptrdiff_t>(copy.first_vertex);
        scene.bodies[b].start_copy =
            std::make_shared<const std::vector<Vec3>>(at, at + static_cast<std::ptrdiff_t>(copy.mesh->vertices.size()));
      }
    }
    const SolverState start = cpu.state();
    gpu->set_state(start);
    cpu_perturbed.set_state(perturbed(start, rng));
    const std::vector<Collider> nudged = perturbed(scene.colliders, rng);
    StepControl perturbed_control = control;
    perturbed_control.colliders = &nudged;
    std::vector<DatBody> nudged_bodies = scene.bodies;
    for (const Collider &c : nudged) {
      if (c.dat_body >= 0 && nudged_bodies[static_cast<size_t>(c.dat_body)].motion) {
        nudged_bodies[static_cast<size_t>(c.dat_body)].motion = c.motion;
      }
    }
    for (DatBody &b : nudged_bodies) {
      if (b.start_copy) {
        std::vector<Vec3> copy = *b.start_copy;
        perturb(copy, rng);
        b.start_copy = std::make_shared<const std::vector<Vec3>>(std::move(copy));
      }
    }
    if (!nudged_bodies.empty()) {
      perturbed_control.dat_bodies = &nudged_bodies;
    }
    cpu_perturbed.step(perturbed_control);
    const StepStats cpu_stats = cpu.step(control);
    cpu_error = std::max(cpu_error, max_difference(cpu_perturbed.positions(), cpu.positions()));
    const auto begin = std::chrono::steady_clock::now();
    if (!gpu->step(control, error)) {
      result.error = error.utf8().get_data();
      return result;
    }
    device->wait();
    gpu_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    const GpuStepStats gpu_stats = gpu->read_stats();
    const std::vector<Vec3> g = gpu->positions();
    const std::vector<Vec3> &c = cpu.positions();
    if (!all_finite(g)) {
      result.error = "non-finite GPU positions";
      return result;
    }
    result.max_error = std::max(result.max_error, max_difference(g, c));
    result.max_reference = std::max(result.max_reference, max_difference(c, start.positions));
    cpu_detections += cpu_stats.detections;
    // The GPU re-detects the restored snapshot (set_state) at the start of each compared step.
    const int restored = start.snapshot_reference.empty() ? 0 : 1;
    gpu_detections += static_cast<int>(gpu_stats.detections) - restored;
    cpu_truncated += cpu_stats.truncated_vertices;
    gpu_truncated += gpu_stats.truncated_vertices;
    cpu_held += cpu_stats.held_bodies;
    gpu_held += gpu_stats.held_bodies;
    cpu_iterations += cpu_stats.iterations;
    gpu_iterations += static_cast<int>(gpu_stats.iterations_run);
  }
  double scale = 0.0;
  for (const Vec3 &p : cpu.positions()) {
    scale = std::max({scale, static_cast<double>(std::fabs(p.x)), static_cast<double>(std::fabs(p.y)),
                      static_cast<double>(std::fabs(p.z))});
  }
  result.variant = std::string(variant.name) + ", " + std::to_string(scene.model.vertex_count()) + " vertices, " +
                   std::to_string(kComparedSteps) + " steps: detections cpu " + std::to_string(cpu_detections) +
                   " / gpu " + std::to_string(gpu_detections) + ", truncated cpu " + std::to_string(cpu_truncated) +
                   " / gpu " + std::to_string(gpu_truncated) + "; cpu rounding sensitivity " +
                   std::to_string(cpu_error);
  if (config.convergence_tolerance > 0.0F) {
    // May differ by one where a residual sits at the tolerance (rounding); positions still compare.
    result.variant += "; iterations cpu " + std::to_string(cpu_iterations) + " / gpu " +
                      std::to_string(gpu_iterations) + " of " + std::to_string(config.iterations * kComparedSteps);
  }
  if (!scene.bodies.empty()) {
    result.variant +=
        "; DAT copy held back cpu " + std::to_string(cpu_held) + " / gpu " + std::to_string(gpu_held) + " steps";
  }
  result.tolerance = kFloatErrorFactor * cpu_error + kRoundingTolerance * std::max(1.0, scale);
  result.gpu_ms = 1000.0 * gpu_seconds / kComparedSteps;
  result.passed = result.max_error <= result.tolerance;
  return result;
}

CheckResult free_run(const std::shared_ptr<Device> &device, uint32_t vertex_count, uint32_t seed,
                     const NetworkWeights &weights, bool soft) {
  CheckResult result;
  result.kernel = "solver step";
  const Variant variant{"free run", Initialization::Adaptive, true, false, soft};
  Scene scene;
  if (!make_variant_scene(variant, vertex_count, seed, scene, result.error)) {
    return result;
  }
  godot::String error;
  const auto gpu = GpuClothSolver::create(device, scene.model, weights, scene.physics, config_for(variant), error);
  if (!gpu) {
    result.error = error.utf8().get_data();
    return result;
  }
  StepControl control;
  control.colliders = &scene.colliders;
  const auto begin = std::chrono::steady_clock::now();
  int detections = 0;
  for (int s = 0; s < kFreeSteps; ++s) {
    if (!gpu->step(control, error)) {
      result.error = error.utf8().get_data();
      return result;
    }
    device->wait();
    detections += static_cast<int>(gpu->read_stats().detections);
  }
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
  const std::vector<Vec3> x = gpu->positions();
  if (!all_finite(x)) {
    result.error = "non-finite GPU positions";
    return result;
  }
  const size_t intersections = count_intersections(x, scene.model.faces, scene.model.edges);
  const size_t inverted = inverted_tets(scene.model, x);
  double drop = 0.0;
  for (size_t v = 0; v < x.size(); ++v) {
    drop = std::max(drop, static_cast<double>(scene.model.rest[v].y - x[v].y));
  }
  // The soft balls must not sink through the floor (collider radius 2 mm).
  double lowest = std::numeric_limits<double>::infinity();
  for (const Vec3 &p : x) {
    lowest = std::min(lowest, static_cast<double>(p.y));
  }
  const bool sank = soft && lowest < static_cast<double>(scene.colliders[0].plane_d) - 0.005;
  result.variant = std::string(soft ? "soft balls: " : "") + std::to_string(kFreeSteps) + " GPU steps from rest, " +
                   std::to_string(x.size()) + " vertices: intersections" + (soft ? ", inverted tets" : "") +
                   " (max_error) must be 0; dropped " + std::to_string(static_cast<int>(1000.0 * drop)) + " mm, " +
                   std::to_string(detections) + " detections" + (sank ? "; SANK THROUGH THE FLOOR" : "");
  result.max_error = static_cast<double>(intersections + inverted) + (sank ? 1.0 : 0.0);
  result.max_reference = drop;
  result.tolerance = 0.0;
  result.gpu_ms = 1000.0 * seconds / kFreeSteps;
  // The sheet must actually have moved (fallen onto the sphere), or the check proves nothing.
  result.passed = result.max_error == 0.0 && drop > (soft ? 0.0025 : 0.005); // it really moved
  return result;
}

// Contact capacity overflow: with room for 1 pair per owner the first detection overflows. The step
// must then hold every vertex still (incomplete pairs certify nothing) and report overflow; after
// grow_contacts the next steps run normally. max_error counts the failed expectations.
// The deforming ball in DAT, rising into the pinned sheet, run freely on the GPU: DAT's copies carry
// over from step to step and through the ball's new motions. No cloth edge may cross a face of the
// copy, nor a copy edge a cloth face, after any step; nor the ball itself once its copy has caught
// up with it (a copy up to 1 mm behind does not count as held, and cloth can lie in between).
CheckResult dat_free_run(const std::shared_ptr<Device> &device, uint32_t vertex_count, uint32_t seed,
                         const NetworkWeights &weights) {
  CheckResult result;
  result.kernel = "solver step";
  const Variant variant{"deforming DAT free run", Initialization::Adaptive, true, true, false, false, 0.0F, true, true};
  Scene scene;
  if (!make_variant_scene(variant, vertex_count, seed, scene, result.error)) {
    return result;
  }
  godot::String error;
  const auto gpu = GpuClothSolver::create(device, scene.model, weights, scene.physics, config_for(variant), error);
  if (!gpu) {
    result.error = error.utf8().get_data();
    return result;
  }
  StepControl control;
  control.colliders = &scene.colliders;
  control.pin_targets = &scene.pin_targets;
  control.dat_bodies = &scene.bodies;
  const DatMesh &mesh = *scene.bodies[0].mesh;
  size_t copy_crossings = 0;
  size_t ball_crossings = 0;
  int held = 0;
  int caught_up = 0;
  int admitted = 0;
  const auto begin = std::chrono::steady_clock::now();
  for (int s = 0; s < kFreeSteps; ++s) {
    advance_bodies(scene, s);
    if (!gpu->step(control, error)) {
      result.error = error.utf8().get_data();
      return result;
    }
    device->wait();
    const GpuStepStats stats = gpu->read_stats();
    const std::vector<Vec3> x = gpu->positions();
    const std::vector<Vec3> copy = gpu->dat_body_positions();
    if (copy.size() != mesh.vertices.size()) {
      continue; // waiting to join DAT
    }
    ++admitted;
    copy_crossings += count_crossings(x, scene.model.faces, scene.model.edges, copy, mesh.faces, mesh.edges);
    held += stats.held_bodies > 0 ? 1 : 0;
    float behind = 0.0F;
    for (size_t v = 0; v < copy.size(); ++v) {
      behind = std::max(behind, length(copy[v] - scene.deforming_last[v]));
    }
    if (behind < 1e-5F) {
      ++caught_up;
      ball_crossings +=
          count_crossings(x, scene.model.faces, scene.model.edges, scene.deforming_last, mesh.faces, mesh.edges);
    }
  }
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
  const std::vector<Vec3> x = gpu->positions();
  const size_t intersections = count_intersections(x, scene.model.faces, scene.model.edges);
  result.variant = "deforming mesh ball in DAT, pins: " + std::to_string(kFreeSteps) + " GPU steps (" +
                   std::to_string(admitted) + " in DAT, copy held back on " + std::to_string(held) + ", caught up on " +
                   std::to_string(caught_up) + "): crossings of the copy " + std::to_string(copy_crossings) +
                   ", of the ball when caught up " + std::to_string(ball_crossings) + ", self-intersections " +
                   std::to_string(intersections) + " (max_error, must be 0)";
  result.max_error = static_cast<double>(copy_crossings + ball_crossings + intersections);
  result.tolerance = 0.0;
  result.gpu_ms = 1000.0 * seconds / kFreeSteps;
  // The copy must have been in DAT and held back, or the check proves nothing.
  result.passed = result.max_error == 0.0 && admitted > kFreeSteps / 2 && held > 0;
  return result;
}

CheckResult capacity_growth(const std::shared_ptr<Device> &device, uint32_t vertex_count, uint32_t seed,
                            const NetworkWeights &weights) {
  CheckResult result;
  result.kernel = "solver step";
  Scene scene;
  if (!make_scene(std::min<uint32_t>(vertex_count, 800), seed, false, scene, result.error)) {
    return result;
  }
  const Variant variant{"capacity growth", Initialization::Adaptive, true, false};
  godot::String error;
  const auto gpu = GpuClothSolver::create(device, scene.model, weights, PhysicsParams{}, config_for(variant), error, 1);
  if (!gpu) {
    result.error = error.utf8().get_data();
    return result;
  }
  StepControl control;
  control.colliders = &scene.colliders;
  int failures = 0;
  if (!gpu->step(control, error)) {
    result.error = error.utf8().get_data();
    return result;
  }
  device->wait();
  const GpuStepStats overflowed = gpu->read_stats();
  const double held = max_difference(gpu->positions(), scene.model.rest);
  failures += overflowed.overflow ? 0 : 1;
  failures += held == 0.0 ? 0 : 1;
  const uint32_t before = gpu->pairs_per_owner();
  failures += gpu->grow_contacts(overflowed) ? 0 : 1;
  const uint32_t after = gpu->pairs_per_owner();
  bool overflow_after = false;
  for (int s = 0; s < 10; ++s) {
    if (!gpu->step(control, error)) {
      result.error = error.utf8().get_data();
      return result;
    }
    device->wait();
    overflow_after = overflow_after || gpu->read_stats().overflow;
  }
  const std::vector<Vec3> x = gpu->positions();
  const double moved = max_difference(x, scene.model.rest);
  failures += overflow_after ? 1 : 0;
  failures += moved > 1e-3 ? 0 : 1;
  failures += count_intersections(x, scene.model.faces, scene.model.edges) == 0 ? 0 : 1;
  result.variant = "capacity 1 pair per owner: overflow " + std::string(overflowed.overflow ? "reported" : "MISSED") +
                   ", held still (moved " + std::to_string(held) + " m), grown " + std::to_string(before) + " -> " +
                   std::to_string(after) + " pairs per owner, then 10 steps without overflow, moved " +
                   std::to_string(static_cast<int>(1000.0 * moved)) + " mm, no intersections";
  result.max_error = failures;
  result.tolerance = 0.0;
  result.passed = failures == 0;
  return result;
}

} // namespace

CheckResult run_step_check(const std::shared_ptr<Device> &device, uint32_t index, uint32_t vertex_count, uint32_t seed,
                           const NetworkWeights &weights) {
  static const Variant variants[] = {
      {"adaptive, self-contact", Initialization::Adaptive, true, false},
      {"inertial, self-contact, pins", Initialization::Inertial, true, true},
      {"gravity, no self-contact", Initialization::Gravity, false, false},
      {"soft balls, adaptive, self-contact", Initialization::Adaptive, true, false, true},
      {"soft balls, inertial, self-contact, pins", Initialization::Inertial, true, true, true},
      {"plate in DAT, adaptive, self-contact", Initialization::Adaptive, true, false, false, true},
      // Far above NedoDeformable3D's cap, so that the gate ends steps of these moving scenes early.
      {"converge 180 gravity steps, adaptive, self-contact", Initialization::Adaptive, true, false, false, false,
       180.0F},
      {"soft balls, converge 27 gravity steps", Initialization::Adaptive, true, false, true, false, 27.0F},
      {"deforming mesh ball, adaptive, self-contact", Initialization::Adaptive, true, false, false, false, 0.0F, true},
      {"deforming mesh ball in DAT, adaptive, self-contact, pins", Initialization::Adaptive, true, true, false, false,
       0.0F, true, true},
      {"stitched layers, adaptive, self-contact, pins", Initialization::Adaptive, true, true, false, false, 0.0F, false,
       false, true},
  };
  switch (index) {
  case 0:
  case 1:
  case 2:
    return compare_steps(device, variants[index], vertex_count, seed, weights);
  case 3:
    return free_run(device, vertex_count, seed, weights, false);
  case 4:
    return capacity_growth(device, vertex_count, seed, weights);
  case 5:
  case 6:
    return compare_steps(device, variants[index - 2], vertex_count, seed, weights);
  case 7:
    return free_run(device, vertex_count, seed, weights, true);
  case 8:
    return compare_steps(device, variants[5], vertex_count, seed, weights);
  case 9:
  case 10:
  case 11:
  case 12:
    return compare_steps(device, variants[index - 3], vertex_count, seed, weights);
  case 13:
    return dat_free_run(device, vertex_count, seed, weights);
  case 14:
    return compare_steps(device, variants[10], vertex_count, seed, weights);
  default: {
    CheckResult result;
    result.kernel = "solver step";
    result.error = "no step check " + std::to_string(index);
    return result;
  }
  }
}

std::vector<CheckResult> run_step_checks(const std::shared_ptr<Device> &device, uint32_t vertex_count, uint32_t seed,
                                         const NetworkWeights &weights) {
  std::vector<CheckResult> results;
  for (uint32_t i = 0; i < kStepCheckCount; ++i) {
    results.push_back(run_step_check(device, i, vertex_count, seed, weights));
  }
  return results;
}

} // namespace nedo::gpu
