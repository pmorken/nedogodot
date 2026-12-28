#include "kernel_checks.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iterator>
#include <limits>
#include <memory>
#include <random>
#include <utility>

#include "cloth_buffers.h"
#include "cloth_energy.h"
#include "cloth_solver.h"
#include "collider_mesh.h"
#include "colliders.h"
#include "contact_buffers.h"
#include "contact_detection.h"
#include "dat.h"
#include "dat_bodies.h"
#include "dat_buffers.h"
#include "geometry.h"
#include "kernels.h"
#include "mesh_builders.h"
#include "network_buffers.h"
#include "network_reference.h"
#include "predict.h"
#include "tet_meshes.h"
#include "tet_model.h"

namespace nedo::gpu {

namespace {

// Float kernels doing a handful of operations per element differ from the CPU only by rounding
// (fused multiply-add, operation order): a few ulps of the output scale.
constexpr double kRoundingTolerance = 1e-6;
// Longer float computations (gradients) are compared against a double-precision CPU reference: the
// GPU may be off by at most this many times the error of the CPU float implementation on the same
// inputs, which scales the tolerance with the conditioning of each input.
constexpr double kFloatErrorFactor = 4.0;

double max_abs_component(const std::vector<Vec3> &a) {
  double worst = 0.0;
  for (const Vec3 &v : a) {
    worst = std::max({worst, static_cast<double>(std::fabs(v.x)), static_cast<double>(std::fabs(v.y)),
                      static_cast<double>(std::fabs(v.z))});
  }
  return worst;
}

double max_abs_difference(const std::vector<Vec3> &a, const std::vector<Vec3d> &b) {
  double worst = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const Vec3d d = Vec3d(a[i]) - b[i];
    worst = std::max({worst, std::fabs(d.x), std::fabs(d.y), std::fabs(d.z)});
  }
  return worst;
}

template <typename Fn> double timed(Device &device, CheckResult &result, Fn &&record) {
  godot::String error;
  const auto start = std::chrono::steady_clock::now();
  {
    Commands commands(device);
    if (!record(commands, error)) {
      result.error = error.utf8().get_data();
    }
  }
  device.wait();
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

double max_abs_difference(const std::vector<Vec3> &a, const std::vector<Vec3> &b) {
  double worst = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const Vec3 d = a[i] - b[i];
    worst = std::max({worst, static_cast<double>(std::fabs(d.x)), static_cast<double>(std::fabs(d.y)),
                      static_cast<double>(std::fabs(d.z))});
  }
  return worst;
}

std::vector<Vec3> random_vec3(std::mt19937 &rng, size_t n, float scale) {
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<Vec3> out(n);
  for (Vec3 &v : out) {
    v = Vec3{dist(rng), dist(rng), dist(rng)};
  }
  return out;
}

void finish(CheckResult &result) {
  result.tolerance = kRoundingTolerance * std::max(1.0, result.max_reference);
  result.passed = result.error.empty() && result.max_error <= result.tolerance;
}

CheckResult check_predict(Device &device, uint32_t n, Initialization init, std::mt19937 &rng) {
  static const char *const kNames[] = {"inertial", "adaptive", "gravity"};
  CheckResult result;
  result.kernel = "predict";
  result.variant = kNames[static_cast<int>(init)];

  PredictParams params;
  params.dt = 1.0F / 300.0F;
  params.velocity_scale = params.dt * 0.98F;
  params.gravity_step = 9.81F * params.dt * params.dt;
  params.initialization = init;
  const std::vector<Vec3> positions = random_vec3(rng, n, 1.0F);
  const std::vector<Vec3> velocity = random_vec3(rng, n, 2.0F);
  const std::vector<Vec3> previous_velocity = random_vec3(rng, n, 2.0F);
  std::vector<int32_t> pin_indices;
  std::vector<int32_t> pin_slot(n, -1);
  for (uint32_t i = 0; i < n; i += 7) { // every 7th vertex pinned
    pin_slot[i] = static_cast<int32_t>(pin_indices.size());
    pin_indices.push_back(static_cast<int32_t>(i));
  }
  const std::vector<Vec3> pin_targets = random_vec3(rng, pin_indices.size(), 1.0F);

  std::vector<Vec3> cpu_inertial;
  std::vector<Vec3> cpu_target;
  nedo::predict(params, positions, velocity, previous_velocity, pin_indices, &pin_targets, cpu_inertial, cpu_target);
  if (!has_separate_target(params)) {
    cpu_target = cpu_inertial;
  }

  const Buffer b_positions = Buffer::from_vec3(device, positions);
  const Buffer b_velocity = Buffer::from_vec3(device, velocity);
  const Buffer b_previous = Buffer::from_vec3(device, previous_velocity);
  const Buffer b_slot = Buffer::from_ints(device, pin_slot);
  const Buffer b_pins = Buffer::from_vec3(device, pin_targets);
  const Buffer b_inertial(device, n * static_cast<uint32_t>(sizeof(Vec3)));
  const Buffer b_target(device, n * static_cast<uint32_t>(sizeof(Vec3)));
  godot::String error;
  const auto start = std::chrono::steady_clock::now();
  {
    Commands commands(device);
    if (!gpu::predict(device, commands, params, n,
                      {&b_positions, &b_velocity, &b_previous, &b_slot, &b_pins, &b_inertial, &b_target}, error)) {
      result.error = error.utf8().get_data();
    }
  }
  device.wait();
  result.gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  if (result.error.empty()) {
    const std::vector<Vec3> gpu_inertial = b_inertial.download_vec3(n);
    const std::vector<Vec3> gpu_target = b_target.download_vec3(n);
    result.max_error =
        std::max(max_abs_difference(gpu_inertial, cpu_inertial), max_abs_difference(gpu_target, cpu_target));
    result.max_reference = 0.0;
    for (const Vec3 &v : cpu_inertial) {
      result.max_reference = std::max({result.max_reference, static_cast<double>(std::fabs(v.x)),
                                       static_cast<double>(std::fabs(v.y)), static_cast<double>(std::fabs(v.z))});
    }
  }
  finish(result);
  return result;
}

// Colliders of every shape with rotated, uniformly scaled poses that move over the step.
std::vector<Collider> test_colliders() {
  auto pose = [](float angle, float scale, const Vec3 &origin) {
    RigidTransform t;
    const float c = std::cos(angle) * scale;
    const float s = std::sin(angle) * scale;
    t.basis = {Vec3{c, s, 0}, Vec3{-s, c, 0}, Vec3{0, 0, scale}}; // rotation about z, uniform scale
    t.origin = origin;
    return t;
  };
  std::vector<Collider> out(4);
  out[0].shape = ColliderShape::Plane;
  out[0].plane_normal = {0.2F, 1.0F, -0.1F};
  out[0].plane_d = -0.4F;
  out[1].shape = ColliderShape::Sphere;
  out[1].radius = 0.3F;
  out[1].margin = 0.01F;
  out[2].shape = ColliderShape::Capsule;
  out[2].radius = 0.15F;
  out[2].half_height = 0.25F;
  out[3].shape = ColliderShape::Box;
  out[3].half_extents = {0.3F, 0.2F, 0.4F};
  out[3].margin = 0.005F;
  for (size_t i = 0; i < out.size(); ++i) {
    const auto k = static_cast<float>(i);
    out[i].previous = pose(0.3F * k, 1.0F + 0.1F * k, Vec3{0.1F * k, -0.05F * k, 0.2F});
    out[i].current = pose(0.3F * k + 0.02F, 1.0F + 0.1F * k, Vec3{0.1F * k + 0.01F, -0.05F * k, 0.21F});
  }
  return out;
}

CheckResult check_body_planes(Device &device, uint32_t n, std::mt19937 &rng) {
  CheckResult result;
  result.kernel = "body_planes";
  result.variant = "4 shapes";
  const std::vector<Collider> colliders = test_colliders();
  const auto shapes = static_cast<uint32_t>(colliders.size());
  const std::vector<Vec3> positions = random_vec3(rng, n, 1.0F);
  BodyPlanes cpu;
  build_body_planes(colliders, positions, cpu);

  const Buffer b_positions = Buffer::from_vec3(device, positions);
  const Buffer b_colliders = Buffer::from_floats(device, pack_colliders(colliders));
  const auto bytes = static_cast<uint32_t>(n * shapes * sizeof(Vec3));
  const Buffer b_points(device, bytes);
  const Buffer b_displacement(device, bytes);
  const Buffer b_normals(device, bytes);
  result.gpu_ms = timed(device, result, [&](Commands &commands, godot::String &error) {
    return body_planes(device, commands, n, b_positions, b_colliders, {shapes, &b_points, &b_displacement, &b_normals},
                       error);
  });
  BodyPlanesReference reference;
  build_body_planes_reference(colliders, positions, reference);
  if (result.error.empty()) {
    const size_t count = static_cast<size_t>(n) * shapes;
    result.max_error = std::max({max_abs_difference(b_points.download_vec3(count), reference.points),
                                 max_abs_difference(b_normals.download_vec3(count), reference.normals),
                                 max_abs_difference(b_displacement.download_vec3(count), reference.displacement)});
    result.max_reference = max_abs_component(cpu.points);
  }
  // Normals near box edges and sphere centres or capsule axes are ill-conditioned (normalising a
  // short vector), so the tolerance scales with the CPU float error on the same points.
  const double cpu_error =
      std::max({max_abs_difference(cpu.points, reference.points), max_abs_difference(cpu.normals, reference.normals),
                max_abs_difference(cpu.displacement, reference.displacement)});
  result.tolerance = std::max(kFloatErrorFactor * cpu_error, kRoundingTolerance * std::max(1.0, result.max_reference));
  result.passed = result.error.empty() && result.max_error <= result.tolerance;
  return result;
}

// Mesh colliders: a rotating, moving tet-ball surface (one part, culled) and a tilted grid (open,
// two triangles per cell), points around both; against the double-precision CPU reference.
CheckResult check_mesh_body_planes(Device &device, uint32_t n, std::mt19937 &rng) {
  CheckResult result;
  result.kernel = "body_planes";
  result.variant = "mesh colliders";
  TetMesh ball;
  ClothModel surface;
  ClothModel sheet;
  std::vector<ColliderMesh> parts(2);
  Status status = make_tet_ball(0.4F, 6, ball);
  if (status.ok()) {
    status = build_tet_model(ball.vertices, ball.tets, {}, TetMaterial{}, surface);
  }
  if (status.ok()) {
    status = ColliderMesh::build(surface.rest, surface.faces, parts[0]);
  }
  if (status.ok()) {
    status = make_grid_cloth(9, 1.5F, ClothMaterial{}, sheet);
  }
  if (status.ok()) {
    status = ColliderMesh::build(sheet.rest, sheet.faces, parts[1]);
  }
  if (!status.ok()) {
    result.error = status.message();
    return result;
  }
  std::vector<Collider> colliders(2);
  for (size_t c = 0; c < 2; ++c) {
    colliders[c].shape = ColliderShape::Mesh;
    colliders[c].mesh = std::make_shared<const ColliderMesh>(std::move(parts[c]));
  }
  const std::vector<Collider> poses = test_colliders(); // rotated, scaled, moving poses
  colliders[0].previous = poses[0].previous;
  colliders[0].current = poses[0].current;
  colliders[0].cull_distance = 0.3F;
  colliders[1].previous = poses[1].previous;
  colliders[1].current = poses[1].current;
  colliders[1].margin = 0.01F;
  // The sheet again, in DAT: vertices behind its faces are pushed out on their own side.
  colliders.push_back(colliders[1]);
  colliders[2].dat_body = 0;
  const auto shapes = static_cast<uint32_t>(colliders.size());
  const std::vector<Vec3> positions = random_vec3(rng, n, 1.0F);
  BodyPlanes cpu;
  build_body_planes(colliders, positions, cpu);

  const MeshPool pool = MeshPool::build(colliders);
  const Buffer b_mesh = Buffer::from_floats(device, pool.data);
  const Buffer b_positions = Buffer::from_vec3(device, positions);
  const Buffer b_colliders = Buffer::from_floats(device, pack_colliders(colliders, &pool));
  const auto bytes = static_cast<uint32_t>(n * shapes * sizeof(Vec3));
  const Buffer b_points(device, bytes);
  const Buffer b_displacement(device, bytes);
  const Buffer b_normals(device, bytes);
  result.gpu_ms = timed(device, result, [&](Commands &commands, godot::String &error) {
    return body_planes(device, commands, n, b_positions, b_colliders, {shapes, &b_points, &b_displacement, &b_normals},
                       error, &b_mesh);
  });
  BodyPlanesReference reference;
  build_body_planes_reference(colliders, positions, reference);
  if (result.error.empty()) {
    const size_t count = static_cast<size_t>(n) * shapes;
    result.max_error = std::max({max_abs_difference(b_points.download_vec3(count), reference.points),
                                 max_abs_difference(b_normals.download_vec3(count), reference.normals),
                                 max_abs_difference(b_displacement.download_vec3(count), reference.displacement)});
    result.max_reference = max_abs_component(cpu.points);
  }
  const double cpu_error =
      std::max({max_abs_difference(cpu.points, reference.points), max_abs_difference(cpu.normals, reference.normals),
                max_abs_difference(cpu.displacement, reference.displacement)});
  result.tolerance = std::max(kFloatErrorFactor * cpu_error, kRoundingTolerance * std::max(1.0, result.max_reference));
  result.passed = result.error.empty() && result.max_error <= result.tolerance;
  return result;
}

// Deforming mesh colliders: one tet-ball surface deformed two ways by two colliders (two pool
// entries) next to a rigid copy, then a second tick's motions refreshed in place (update_motions),
// as GpuClothSolver does; each against the double-precision CPU reference.
std::vector<Vec3> twisted(const std::vector<Vec3> &rest, float twist, const Vec3 &offset) {
  std::vector<Vec3> out;
  out.reserve(rest.size());
  for (const Vec3 &p : rest) {
    const float a = twist * p.y;
    out.push_back(Vec3{std::cos(a) * p.x - std::sin(a) * p.z, p.y * (1.0F + 0.3F * twist),
                       std::sin(a) * p.x + std::cos(a) * p.z} +
                  offset);
  }
  return out;
}

CheckResult check_deforming_body_planes(Device &device, uint32_t n, std::mt19937 &rng) {
  CheckResult result;
  result.kernel = "body_planes";
  result.variant = "deforming meshes";
  TetMesh ball;
  ClothModel surface;
  ColliderMesh built;
  Status status = make_tet_ball(0.4F, 6, ball);
  if (status.ok()) {
    status = build_tet_model(ball.vertices, ball.tets, {}, TetMaterial{}, surface);
  }
  if (status.ok()) {
    status = ColliderMesh::build(surface.rest, surface.faces, built);
  }
  const auto mesh = std::make_shared<const ColliderMesh>(std::move(built));
  // Two ticks of two motions: twisting one way and the other, and moving.
  std::array<std::shared_ptr<MeshMotion>, 4> motions;
  const std::array<float, 4> twist_from = {0.0F, 0.0F, 1.5F, -1.0F};
  const std::array<float, 4> twist_to = {1.5F, -1.0F, 2.5F, -0.5F};
  for (size_t i = 0; i < motions.size() && status.ok(); ++i) {
    motions[i] = std::make_shared<MeshMotion>();
    motions[i]->key = 1 + i % 2;
    const Vec3 drift{0.02F * static_cast<float>(i), 0.0F, -0.01F};
    status = MeshMotion::make(*mesh, twisted(mesh->vertices, twist_from[i], drift),
                              twisted(mesh->vertices, twist_to[i], drift + Vec3{0.03F, 0.01F, 0.0F}), *motions[i]);
  }
  if (!status.ok()) {
    result.error = status.message();
    return result;
  }
  std::vector<Collider> colliders(3);
  const std::vector<Collider> poses = test_colliders(); // rotated, scaled, moving poses
  for (size_t c = 0; c < colliders.size(); ++c) {
    colliders[c].shape = ColliderShape::Mesh;
    colliders[c].mesh = mesh;
    colliders[c].previous = poses[c].previous;
    colliders[c].current = poses[c].current;
  }
  colliders[0].motion = motions[0];
  colliders[0].motion_start = 0.2F;
  colliders[0].motion_end = 0.4F;
  colliders[0].margin = 0.01F;
  colliders[1].motion = motions[1];
  colliders[1].motion_start = 0.8F;
  colliders[1].motion_end = 1.0F;
  colliders[1].cull_distance = 0.3F;
  const auto shapes = static_cast<uint32_t>(colliders.size());
  const std::vector<Vec3> positions = random_vec3(rng, n, 1.0F);

  MeshPool pool = MeshPool::build(colliders);
  Buffer b_mesh = Buffer::from_floats(device, pool.data);
  const Buffer b_positions = Buffer::from_vec3(device, positions);
  const auto bytes = static_cast<uint32_t>(n * shapes * sizeof(Vec3));
  const Buffer b_points(device, bytes);
  const Buffer b_displacement(device, bytes);
  const Buffer b_normals(device, bytes);
  double worst = 0.0;
  double worst_cpu = 0.0;
  double reference_size = 0.0;
  for (int tick = 0; tick < 2 && result.error.empty(); ++tick) {
    if (tick == 1) {
      colliders[0].motion = motions[2];
      colliders[1].motion = motions[3];
      if (!pool.matches(colliders)) {
        result.error = "the second tick's motions should reuse the pool";
        break;
      }
      std::vector<std::pair<uint32_t, uint32_t>> ranges;
      pool.update_motions(colliders, ranges);
      for (const auto &[begin, end] : ranges) {
        constexpr uint32_t kVec4 = 4 * sizeof(float);
        b_mesh.upload(&pool.data[4 * static_cast<size_t>(begin)], (end - begin) * kVec4, begin * kVec4);
      }
    }
    const Buffer b_colliders = Buffer::from_floats(device, pack_colliders(colliders, &pool));
    const double ms = timed(device, result, [&](Commands &commands, godot::String &error) {
      return body_planes(device, commands, n, b_positions, b_colliders,
                         {shapes, &b_points, &b_displacement, &b_normals}, error, &b_mesh);
    });
    result.gpu_ms = std::max(result.gpu_ms, ms);
    BodyPlanes cpu;
    build_body_planes(colliders, positions, cpu);
    BodyPlanesReference reference;
    build_body_planes_reference(colliders, positions, reference);
    if (result.error.empty()) {
      const size_t count = static_cast<size_t>(n) * shapes;
      worst = std::max({worst, max_abs_difference(b_points.download_vec3(count), reference.points),
                        max_abs_difference(b_normals.download_vec3(count), reference.normals),
                        max_abs_difference(b_displacement.download_vec3(count), reference.displacement)});
      reference_size = std::max(reference_size, max_abs_component(cpu.points));
    }
    worst_cpu = std::max({worst_cpu, max_abs_difference(cpu.points, reference.points),
                          max_abs_difference(cpu.normals, reference.normals),
                          max_abs_difference(cpu.displacement, reference.displacement)});
  }
  result.max_error = worst;
  result.max_reference = reference_size;
  result.tolerance = std::max(kFloatErrorFactor * worst_cpu, kRoundingTolerance * std::max(1.0, result.max_reference));
  result.passed = result.error.empty() && result.max_error <= result.tolerance;
  return result;
}

// Random per-vertex contact planes with gaps across the barrier radius, so most vertices are in
// contact, and slips on both sides of the friction smoothing threshold.
BodyPlanes random_contacts(const std::vector<Vec3> &x, size_t shapes, const PhysicsParams &params, std::mt19937 &rng) {
  std::uniform_real_distribution<float> unit(-1.0F, 1.0F);
  std::uniform_real_distribution<float> gap(-params.body_contact_radius, 2.0F * params.body_contact_radius);
  BodyPlanes planes;
  planes.shapes = shapes;
  const size_t count = x.size() * shapes;
  planes.points.resize(count);
  planes.normals.resize(count);
  planes.displacement.resize(count);
  const float slip_scale = params.friction_eps * params.dt;
  for (size_t idx = 0; idx < count; ++idx) {
    const Vec3 normal = normalized(Vec3{unit(rng), unit(rng), unit(rng)} + Vec3{0, 2, 0});
    planes.normals[idx] = normal;
    planes.points[idx] = x[idx / shapes] - gap(rng) * normal;
    const float slip = (idx % 2 == 0) ? 0.3F * slip_scale : 30.0F * slip_scale;
    planes.displacement[idx] = slip * Vec3{unit(rng), unit(rng), unit(rng)};
  }
  return planes;
}

std::vector<Vec3d> widen(const std::vector<Vec3> &v) {
  std::vector<Vec3d> out(v.size());
  std::transform(v.begin(), v.end(), out.begin(), [](const Vec3 &p) { return Vec3d(p); });
  return out;
}

// With `contact_damping`, the collider contacts' dampers too (the step's start drifted from x): a
// ratio per vertex, up to twice `contact_damping`, a quarter of the vertices undamped.
CheckResult check_cloth_gradient(Device &device, uint32_t vertex_count, bool with_body, float friction,
                                 std::mt19937 &rng, float contact_damping = 0.0F) {
  CheckResult result;
  result.kernel = "cloth_gradient";
  result.variant = !with_body ? "elastic" : (friction > 0.0F ? "body+friction" : "body contact");
  if (contact_damping > 0.0F) {
    result.variant += ", damped";
  }
  const int side = std::max(2, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(vertex_count)))));
  ClothModel model;
  ClothMaterial material;
  material.friction = friction;
  const Status status = make_grid_cloth(side, 0.5F, material, model);
  if (!status.ok()) {
    result.error = status.message();
    return result;
  }
  const size_t n = model.vertex_count();
  // A crumpled state: stretched, compressed and bent elements.
  const float spacing = 0.5F / static_cast<float>(side - 1);
  std::uniform_real_distribution<float> jitter(-0.4F * spacing, 0.4F * spacing);
  std::uniform_real_distribution<float> drift(-1e-3F, 1e-3F);
  std::vector<Vec3> x = model.rest;
  for (Vec3 &p : x) {
    p += Vec3{jitter(rng), 3.0F * jitter(rng), jitter(rng)};
  }
  std::vector<Vec3> inertial = x;
  std::vector<Vec3> current = x;
  for (size_t v = 0; v < n; ++v) {
    inertial[v] += Vec3{drift(rng), drift(rng), drift(rng)};
    current[v] += Vec3{drift(rng), drift(rng), drift(rng)};
  }
  PhysicsParams params;
  params.external_acceleration = {0.5F, 0.0F, 2.0F};
  if (contact_damping > 0.0F) {
    std::uniform_real_distribution<float> ratio(0.0F, 2.0F * contact_damping);
    model.contact_damping.resize(n);
    for (size_t v = 0; v < n; ++v) {
      model.contact_damping[v] = v % 4 == 3 ? 0.0F : ratio(rng);
    }
  }
  const BodyPlanes planes = with_body ? random_contacts(x, 2, params, rng) : BodyPlanes{};
  const BodyPlanes *body = with_body ? &planes : nullptr;

  std::vector<Vec3> cpu;
  cloth_gradient(model, params, x, inertial, current, body, cpu);
  std::vector<Vec3d> reference;
  cloth_gradient(model, params, widen(x), widen(inertial), widen(current), body, reference);

  const ClothBuffers cloth = ClothBuffers::upload(device, model);
  const Buffer b_x = Buffer::from_vec3(device, x);
  const Buffer b_inertial = Buffer::from_vec3(device, inertial);
  const Buffer b_current = Buffer::from_vec3(device, current);
  const Buffer b_points = Buffer::from_vec3(device, planes.points);
  const Buffer b_displacement = Buffer::from_vec3(device, planes.displacement);
  const Buffer b_normals = Buffer::from_vec3(device, planes.normals);
  const Buffer b_gradient(device, static_cast<uint32_t>(n * sizeof(Vec3)));
  GradientInputs inputs{&b_x, &b_inertial, &b_current, {}};
  if (with_body) {
    inputs.body = {static_cast<uint32_t>(planes.shapes), &b_points, &b_displacement, &b_normals};
  }
  result.gpu_ms = timed(device, result, [&](Commands &commands, godot::String &error) {
    return cloth_gradient(device, commands, cloth, params, inputs, b_gradient, error);
  });
  if (result.error.empty()) {
    result.max_error = max_abs_difference(b_gradient.download_vec3(n), reference);
    for (const Vec3d &g : reference) {
      result.max_reference = std::max({result.max_reference, std::fabs(g.x), std::fabs(g.y), std::fabs(g.z)});
    }
  }
  const double cpu_error = max_abs_difference(cpu, reference);
  result.tolerance = std::max(kFloatErrorFactor * cpu_error, kRoundingTolerance * std::max(1.0, result.max_reference));
  result.passed = result.error.empty() && result.max_error <= result.tolerance;
  return result;
}

// Attachment springs on about one vertex in eight (some vertices held by two springs, which the
// GPU merges into one), with targets a few centimetres away and stiffness 10-1000 N/m.
CheckResult check_attachment_gradient(Device &device, uint32_t vertex_count, std::mt19937 &rng) {
  CheckResult result;
  result.kernel = "cloth_gradient";
  result.variant = "attachments";
  const int side = std::max(2, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(vertex_count)))));
  ClothModel model;
  const Status status = make_grid_cloth(side, 0.5F, ClothMaterial{}, model);
  if (!status.ok()) {
    result.error = status.message();
    return result;
  }
  const size_t n = model.vertex_count();
  std::uniform_real_distribution<float> offset(-0.03F, 0.03F);
  std::uniform_real_distribution<float> log_k(std::log(10.0F), std::log(1000.0F));
  std::uniform_int_distribution<size_t> pick(0, n - 1);
  const std::vector<Vec3> &x = model.rest;
  Attachments springs;
  for (size_t a = 0; a < std::max<size_t>(1, n / 8); ++a) {
    const auto v = static_cast<int32_t>(pick(rng));
    const int count = a % 5 == 0 ? 2 : 1;
    // Every third single spring capped at 1 cm (the offsets reach 5 cm).
    const float reach = count == 1 && a % 3 == 0 ? 0.01F : 0.0F;
    for (int c = 0; c < count; ++c) {
      springs.add(v, x[static_cast<size_t>(v)] + Vec3{offset(rng), offset(rng), offset(rng)}, std::exp(log_k(rng)),
                  reach);
    }
  }
  const PhysicsParams params;
  std::vector<int32_t> scratch(n, -1);
  std::vector<int32_t> vertices;
  std::vector<float> data;
  pack_attachments(springs, scratch, vertices, data);
  // The float baseline evaluates the merged springs the GPU gets (merging rounds the target).
  Attachments merged;
  for (size_t i = 0; i < vertices.size(); ++i) {
    merged.add(vertices[i], {data[8 * i], data[8 * i + 1], data[8 * i + 2]}, data[8 * i + 3], data[8 * i + 4]);
  }
  std::vector<Vec3> cpu;
  cloth_gradient(model, params, x, x, x, nullptr, cpu, nullptr, &merged);
  std::vector<Vec3d> reference;
  cloth_gradient(model, params, widen(x), widen(x), widen(x), nullptr, reference, nullptr, &springs);
  std::vector<int32_t> slots(n, -1);
  for (size_t i = 0; i < vertices.size(); ++i) {
    slots[static_cast<size_t>(vertices[i])] = static_cast<int32_t>(i);
  }
  const ClothBuffers cloth = ClothBuffers::upload(device, model);
  const Buffer b_x = Buffer::from_vec3(device, x);
  const Buffer b_slots = Buffer::from_ints(device, slots);
  const Buffer b_data = Buffer::from_floats(device, data);
  const Buffer b_gradient(device, static_cast<uint32_t>(n * sizeof(Vec3)));
  GradientInputs inputs{&b_x, &b_x, &b_x, {}};
  inputs.attach_slot = &b_slots;
  inputs.attach_data = &b_data;
  result.gpu_ms = timed(device, result, [&](Commands &commands, godot::String &error) {
    return cloth_gradient(device, commands, cloth, params, inputs, b_gradient, error);
  });
  if (result.error.empty()) {
    result.max_error = max_abs_difference(b_gradient.download_vec3(n), reference);
    for (const Vec3d &g : reference) {
      result.max_reference = std::max({result.max_reference, std::fabs(g.x), std::fabs(g.y), std::fabs(g.z)});
    }
  }
  const double cpu_error = max_abs_difference(cpu, reference);
  result.tolerance = std::max(kFloatErrorFactor * cpu_error, kRoundingTolerance * std::max(1.0, result.max_reference));
  result.passed = result.error.empty() && result.max_error <= result.tolerance;
  return result;
}

// Stitches between random vertices of a jittered sheet (about one per four vertices; ratios 0, 1
// and between, stiffness 10-1000 N/m, gaps up to 20 cm): the element slots and their gather.
CheckResult check_stitch_gradient(Device &device, uint32_t vertex_count, std::mt19937 &rng) {
  CheckResult result;
  result.kernel = "cloth_gradient";
  result.variant = "stitches";
  const int side = std::max(2, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(vertex_count)))));
  ClothModel model;
  Status status = make_grid_cloth(side, 0.5F, ClothMaterial{}, model);
  const size_t n = model.vertex_count();
  std::uniform_int_distribution<int32_t> pick(0, static_cast<int32_t>(n) - 1);
  std::uniform_real_distribution<float> unit(0.0F, 1.0F);
  std::uniform_real_distribution<float> log_k(std::log(10.0F), std::log(1000.0F));
  std::vector<std::array<int32_t, 3>> stitches;
  std::vector<float> ratios;
  while (stitches.size() < std::max<size_t>(1, n / 4)) {
    const std::array<int32_t, 3> s = {pick(rng), pick(rng), pick(rng)};
    if (s[0] == s[1] || s[0] == s[2] || s[1] == s[2]) {
      continue;
    }
    stitches.push_back(s);
    ratios.push_back(stitches.size() % 4 == 0 ? 0.0F : (stitches.size() % 4 == 1 ? 1.0F : unit(rng)));
  }
  for (size_t s = 0; s < stitches.size() && status.ok(); s += 8) {
    const size_t end = std::min(stitches.size(), s + 8);
    status = add_stitches(
        model, {stitches.begin() + static_cast<ptrdiff_t>(s), stitches.begin() + static_cast<ptrdiff_t>(end)},
        {ratios.begin() + static_cast<ptrdiff_t>(s), ratios.begin() + static_cast<ptrdiff_t>(end)},
        std::exp(log_k(rng)));
  }
  if (!status.ok()) {
    result.error = status.message();
    return result;
  }
  std::uniform_real_distribution<float> jitter(-0.02F, 0.02F);
  std::vector<Vec3> x = model.rest;
  for (Vec3 &p : x) {
    p += Vec3{jitter(rng), jitter(rng), jitter(rng)};
  }
  const PhysicsParams params;
  std::vector<Vec3> cpu;
  cloth_gradient(model, params, x, x, x, nullptr, cpu);
  std::vector<Vec3d> reference;
  cloth_gradient(model, params, widen(x), widen(x), widen(x), nullptr, reference);
  const ClothBuffers cloth = ClothBuffers::upload(device, model);
  const Buffer b_x = Buffer::from_vec3(device, x);
  const Buffer b_gradient(device, static_cast<uint32_t>(n * sizeof(Vec3)));
  const GradientInputs inputs{&b_x, &b_x, &b_x, {}};
  result.gpu_ms = timed(device, result, [&](Commands &commands, godot::String &error) {
    return cloth_gradient(device, commands, cloth, params, inputs, b_gradient, error);
  });
  if (result.error.empty()) {
    result.max_error = max_abs_difference(b_gradient.download_vec3(n), reference);
    for (const Vec3d &g : reference) {
      result.max_reference = std::max({result.max_reference, std::fabs(g.x), std::fabs(g.y), std::fabs(g.z)});
    }
  }
  const double cpu_error = max_abs_difference(cpu, reference);
  result.tolerance = std::max(kFloatErrorFactor * cpu_error, kRoundingTolerance * std::max(1.0, result.max_reference));
  result.passed = result.error.empty() && result.max_error <= result.tolerance;
  return result;
}

// Rays through two jittered sheets (and some past them) against nedo::ray_pick: the same hit,
// face and vertices; distances and positions to float rounding. The body is the second half of
// the positions buffer, as a body of a shared solver would be.
CheckResult check_ray_pick(Device &device, uint32_t vertex_count, std::mt19937 &rng) {
  CheckResult result;
  result.kernel = "ray_pick";
  const int side = std::max(3, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(vertex_count) / 2.0))));
  ClothModel body;
  const Status status = make_layered_cloth(side, 0.5F, 2, 0.02F, 0.004F, rng(), ClothMaterial{}, body);
  if (!status.ok()) {
    result.error = status.message();
    return result;
  }
  const size_t n = body.vertex_count();
  const auto offset = static_cast<uint32_t>(n); // an unrelated body first
  std::vector<Vec3> all(2 * n);
  for (size_t v = 0; v < n; ++v) {
    all[v] = body.rest[v] + Vec3{5.0F, 0.0F, 0.0F};
    all[n + v] = body.rest[v];
  }
  std::vector<int32_t> faces;
  for (const auto &f : body.faces) {
    for (const int32_t v : f) {
      faces.push_back(v + static_cast<int32_t>(offset));
    }
  }
  const float spacing = 0.5F / static_cast<float>(side - 1);
  const float radius = 1.5F * spacing;
  constexpr uint32_t kCapacity = 64;
  const Buffer b_positions = Buffer::from_vec3(device, all);
  const Buffer b_faces = Buffer::from_ints(device, faces);
  const Buffer b_result(device, pick_result_words(kCapacity) * static_cast<uint32_t>(sizeof(uint32_t)));
  std::uniform_real_distribution<float> across(-0.1F, 0.6F);
  std::uniform_real_distribution<float> tilt(-0.3F, 0.3F);
  int rays = 0;
  int hits = 0;
  for (int r = 0; r < 24 && result.error.empty(); ++r) {
    const Vec3 origin{across(rng), r % 2 == 0 ? 1.0F : -1.0F, across(rng)};
    const Vec3 direction = normalized(Vec3{tilt(rng), r % 2 == 0 ? -1.0F : 1.0F, tilt(rng)});
    const PickResult cpu = ray_pick(body.rest, body.faces, origin, direction, radius, kCapacity);
    result.gpu_ms += timed(device, result, [&](Commands &commands, godot::String &error) {
      return ray_pick(device, commands, b_positions, b_faces, static_cast<uint32_t>(body.faces.size()), offset,
                      static_cast<uint32_t>(n), origin, direction, radius, b_result, kCapacity, error);
    });
    std::vector<uint32_t> words(pick_result_words(kCapacity));
    b_result.download(words.data(), static_cast<uint32_t>(words.size() * sizeof(uint32_t)));
    const PickResult gpu = decode_pick(words.data(), words.size(), origin, direction);
    ++rays;
    hits += cpu.hit ? 1 : 0;
    if (gpu.hit != cpu.hit || gpu.face != cpu.face || gpu.vertices != cpu.vertices) {
      result.error = "ray " + std::to_string(r) + ": hit / face / vertices differ";
      break;
    }
    if (cpu.hit) {
      result.max_error = std::max(result.max_error, static_cast<double>(std::fabs(gpu.distance - cpu.distance)));
      for (size_t i = 0; i < cpu.positions.size(); ++i) {
        result.max_error = std::max(result.max_error, static_cast<double>(length(gpu.positions[i] - cpu.positions[i])));
      }
      result.max_reference = std::max(result.max_reference, static_cast<double>(cpu.distance));
    }
  }
  result.variant = std::to_string(rays) + " rays, " + std::to_string(hits) + " hits";
  result.tolerance = 1e-5;
  result.passed = result.error.empty() && hits > 0 && result.max_error <= result.tolerance;
  return result;
}

// Exactly collapsed triangles and zero-length hinges (a vertex moved onto its neighbour) take the
// C^1 extension and the degenerate-hinge branches. Their values are rounding-dominated (the
// extension slope is ~1e11), so only finiteness is required here; the CPU unit tests check the
// branches analytically.
CheckResult check_degenerate_gradient(Device &device, std::mt19937 &rng) {
  CheckResult result;
  result.kernel = "cloth_gradient";
  result.variant = "collapsed";
  ClothModel model;
  const Status status = make_grid_cloth(12, 0.3F, ClothMaterial{}, model);
  if (!status.ok()) {
    result.error = status.message();
    return result;
  }
  std::uniform_real_distribution<float> jitter(-0.005F, 0.005F);
  std::vector<Vec3> x = model.rest;
  for (Vec3 &p : x) {
    p.y += jitter(rng);
  }
  for (size_t v = 1; v < x.size(); v += 5) {
    x[v] = x[v - 1];
  }
  PhysicsParams params;
  const ClothBuffers cloth = ClothBuffers::upload(device, model);
  const Buffer b_x = Buffer::from_vec3(device, x);
  const Buffer b_gradient(device, static_cast<uint32_t>(x.size() * sizeof(Vec3)));
  const GradientInputs inputs{&b_x, &b_x, &b_x, {}};
  result.gpu_ms = timed(device, result, [&](Commands &commands, godot::String &error) {
    return cloth_gradient(device, commands, cloth, params, inputs, b_gradient, error);
  });
  if (result.error.empty()) {
    for (const Vec3 &g : b_gradient.download_vec3(x.size())) {
      if (!std::isfinite(g.x) || !std::isfinite(g.y) || !std::isfinite(g.z)) {
        result.max_error = std::numeric_limits<double>::infinity();
      }
    }
  }
  result.passed = result.error.empty() && result.max_error == 0.0;
  return result;
}

// LearnedOptimizer on the GPU vs the double-precision reference, with the tolerance at
// kFloatErrorFactor times the CPU float network's error on the same inputs. `warm` uses a random
// history (as mid-solve) instead of a fresh one. Also checks the history the GPU leaves behind.
CheckResult check_network(Device &device, const NetworkWeights &weights, uint32_t vertex_count, bool warm,
                          std::mt19937 &rng) {
  CheckResult result;
  result.kernel = "network";
  result.variant = warm ? "warm history, capped" : "fresh history";
  const int side = std::max(2, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(vertex_count)))));
  ClothModel model;
  const Status status = make_grid_cloth(side, 0.5F, ClothMaterial{}, model);
  if (!status.ok()) {
    result.error = status.message();
    return result;
  }
  const size_t n = model.vertex_count();
  const MeshGraph graph = MeshGraph::from_edges(model.edges, n);

  // Gradients spanning several orders of magnitude, a few pinned vertices.
  std::uniform_real_distribution<float> unit(-1.0F, 1.0F);
  std::uniform_real_distribution<float> exponent(-3.0F, 1.0F);
  auto random_field = [&](float scale) {
    std::vector<Vec3> out(n);
    for (Vec3 &v : out) {
      v = scale * std::pow(10.0F, exponent(rng)) * Vec3{unit(rng), unit(rng), unit(rng)};
    }
    return out;
  };
  const std::vector<Vec3> gradient = random_field(1.0F);
  std::vector<uint8_t> pinned(n, 0);
  for (size_t v = 0; v < n; v += 41) {
    pinned[v] = 1;
  }
  History history = History::zeros(n, weights.initial_scale);
  if (warm) {
    history.last_gradient = random_field(1.0F);
    history.last_update = random_field(1e-4F);
    history.log_scale = {std::log(3e-4F), std::log(1e-4F), std::log(5e-5F)};
  }

  LearnedOptimizer optimizer(weights);
  std::vector<Vec3> cpu_update;
  History cpu_next;
  optimizer.forward(gradient, history, pinned, graph, cpu_update, cpu_next);
  const NetworkReference reference = network_forward_reference(weights, gradient, history, pinned, graph);

  Network network;
  godot::String error;
  if (!Network::upload(device, weights, network, error)) {
    result.error = error.utf8().get_data();
    return result;
  }
  NetworkState state = NetworkState::create(device, network, static_cast<uint32_t>(n));
  state.set_history(history);
  // Warm: cap the stored log step at its middle axis, so one axis is capped and one is not
  // (Solver.max_log_scale). The update must still use the uncapped step.
  Vec3d want_log = reference.log_scale;
  Vec3 cpu_log = cpu_next.log_scale;
  if (warm) {
    std::array<double, 3> sorted{want_log.x, want_log.y, want_log.z};
    std::sort(sorted.begin(), sorted.end());
    state.max_log_scale = static_cast<float>(sorted[1]);
    const double cap = state.max_log_scale;
    want_log = {std::min(want_log.x, cap), std::min(want_log.y, cap), std::min(want_log.z, cap)};
    for (int k = 0; k < 3; ++k) {
      cpu_log[k] = std::min(cpu_log[k], state.max_log_scale);
    }
  }
  std::vector<int32_t> pinned_ints(pinned.begin(), pinned.end());
  const Buffer b_gradient = Buffer::from_vec3(device, gradient);
  const Buffer b_pinned = Buffer::from_ints(device, pinned_ints);
  const Buffer b_row_ptr = Buffer::from_ints(device, graph.row_ptr);
  const Buffer b_neighbors = Buffer::from_ints(device, graph.neighbors);
  const Buffer b_update(device, static_cast<uint32_t>(n * sizeof(Vec3)));
  result.gpu_ms = timed(device, result, [&](Commands &commands, godot::String &err) {
    return network_forward(device, commands, network, state, b_gradient, b_pinned, b_row_ptr, b_neighbors, b_update,
                           err);
  });
  if (!result.error.empty()) {
    return result;
  }
  const std::vector<Vec3> gpu_update = b_update.download_vec3(n);
  result.max_error = max_abs_difference(gpu_update, reference.update);
  for (const Vec3d &u : reference.update) {
    result.max_reference = std::max({result.max_reference, std::fabs(u.x), std::fabs(u.y), std::fabs(u.z)});
  }
  const double cpu_error = max_abs_difference(cpu_update, reference.update);
  result.tolerance = std::max(kFloatErrorFactor * cpu_error, kRoundingTolerance * result.max_reference);
  result.passed = result.max_error <= result.tolerance;

  // The history left on the GPU: the masked gradient exactly, the update as returned, and a
  // log step within the same float tolerance as the CPU's.
  const History gpu_next = state.history();
  const double log_error = max_abs_difference({gpu_next.log_scale}, {want_log});
  const double cpu_log_error = max_abs_difference({cpu_log}, {want_log});
  if (log_error > std::max(kFloatErrorFactor * cpu_log_error, 1e-6)) {
    result.passed = false;
    result.error = "log_scale error " + std::to_string(log_error);
  }
  if (gpu_next.last_gradient.size() != cpu_next.last_gradient.size() ||
      max_abs_difference(gpu_next.last_gradient, widen(cpu_next.last_gradient)) != 0.0 ||
      max_abs_difference(gpu_next.last_update, widen(gpu_update)) != 0.0) {
    result.passed = false;
    result.error = "history not updated as on the CPU";
  }
  return result;
}

// Distance of a pair in double precision (to tell borderline disagreements from real ones).
double pair_distance(const ClothModel &model, const std::vector<Vec3> &x, bool vt, int32_t a, int32_t b) {
  const auto at = [&](int32_t i) { return Vec3d(x[static_cast<size_t>(i)]); };
  if (vt) {
    const auto &f = model.faces[static_cast<size_t>(b)];
    const ClosestPoint<double> cp = triangle_closest_point(at(f[0]), at(f[1]), at(f[2]), at(a));
    return length(at(a) - cp.point);
  }
  const auto &e1 = model.edges[static_cast<size_t>(a)];
  const auto &e2 = model.edges[static_cast<size_t>(b)];
  return closest_point_edge_edge(at(e1[0]), at(e1[1]), at(e2[0]), at(e2[1]), 1e-10).dist;
}

// Pairs in one list but not the other, ignoring those within `slack` of the radius (float
// rounding decides those either way).
size_t unexplained_mismatches(const ClothModel &model, const std::vector<Vec3> &x, bool vt,
                              const std::vector<int32_t> &cpu_a, const std::vector<int32_t> &cpu_b,
                              const std::vector<int32_t> &gpu_a, const std::vector<int32_t> &gpu_b, double radius,
                              double slack) {
  std::vector<std::pair<int32_t, int32_t>> cpu;
  std::vector<std::pair<int32_t, int32_t>> gpu;
  for (size_t i = 0; i < cpu_a.size(); ++i) {
    cpu.emplace_back(cpu_a[i], cpu_b[i]);
  }
  for (size_t i = 0; i < gpu_a.size(); ++i) {
    gpu.emplace_back(gpu_a[i], gpu_b[i]);
  }
  std::sort(cpu.begin(), cpu.end());
  std::sort(gpu.begin(), gpu.end());
  std::vector<std::pair<int32_t, int32_t>> only;
  std::set_symmetric_difference(cpu.begin(), cpu.end(), gpu.begin(), gpu.end(), std::back_inserter(only));
  size_t unexplained = 0;
  for (const auto &[a, b] : only) {
    if (std::fabs(pair_distance(model, x, vt, a, b) - radius) > slack) {
      ++unexplained;
    }
  }
  return unexplained;
}

// GPU contact detection vs the CPU's on stacked, jittered layers (dense VT and EE contacts) with
// the 1-ring topology filter. Passes when both find the same pairs in the same order, apart from
// pairs whose distance is within rounding of the query radius. max_error counts the rest.
CheckResult check_detection(Device &device, uint32_t vertex_count, std::mt19937 &rng) {
  CheckResult result;
  result.kernel = "detect_contacts";
  result.variant = "3 layers";
  const int side = std::max(
      3, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(std::max<uint32_t>(vertex_count, 27)) / 3.0))));
  ClothModel model;
  // About 1.6 cm vertex spacing at every size, so pair density does not grow with the vertex count.
  const float size = 0.016F * static_cast<float>(side - 1);
  const Status status = make_layered_cloth(side, size, 3, 0.006F, 0.0025F, rng(), ClothMaterial{}, model);
  if (!status.ok()) {
    result.error = status.message();
    return result;
  }
  const ContactFilter filter = ContactFilter::build(model.faces, model.edges, model.vertex_count(), 1);
  DetectionInput in;
  in.positions = &model.rest;
  in.faces = &model.faces;
  in.edges = &model.edges;
  in.filter = &filter;
  in.radius = 0.02F;
  ContactPairs cpu;
  detect_contacts(in, cpu);

  const ClothBuffers cloth = ClothBuffers::upload(device, model);
  ContactBuffers contacts = ContactBuffers::create(device, model, &filter, in.radius, in.edge_epsilon, 64);
  const Buffer b_x = Buffer::from_vec3(device, model.rest);
  result.gpu_ms = timed(device, result, [&](Commands &commands, godot::String &error) {
    return gpu::detect_contacts(device, commands, cloth, contacts, b_x, error);
  });
  if (!result.error.empty()) {
    return result;
  }
  bool overflow = false;
  const ContactPairs gpu = contacts.download_pairs(&overflow);
  if (overflow) {
    result.error = "pair capacity overflow";
    return result;
  }
  const double slack = 1e-6;
  result.max_error = static_cast<double>(
      unexplained_mismatches(model, model.rest, true, cpu.vt_vertex, cpu.vt_face, gpu.vt_vertex, gpu.vt_face, in.radius,
                             slack) +
      unexplained_mismatches(model, model.rest, false, cpu.ee_a, cpu.ee_b, gpu.ee_a, gpu.ee_b, in.radius, slack));
  result.max_reference = static_cast<double>(cpu.vt_count() + cpu.ee_count());
  // Same order: where the lists have the same length, they must be identical element by element.
  if (cpu.vt_count() == gpu.vt_count() && cpu.ee_count() == gpu.ee_count() &&
      (cpu.vt_vertex != gpu.vt_vertex || cpu.vt_face != gpu.vt_face || cpu.ee_a != gpu.ee_a || cpu.ee_b != gpu.ee_b)) {
    result.error = "same pairs in a different order";
  }
  result.tolerance = 0.0;
  result.passed = result.error.empty() && result.max_error == 0.0 && result.max_reference > 0.0;
  return result;
}

// A UV sphere of `radial` x `radial / 2` cells (a dense collider mesh).
std::shared_ptr<DatMesh> uv_sphere(float radius, int radial) {
  auto m = std::make_shared<DatMesh>();
  const int rings = radial / 2;
  m->vertices.push_back({0, radius, 0});
  for (int j = 1; j < rings; ++j) {
    const float theta = 3.14159265F * static_cast<float>(j) / static_cast<float>(rings);
    for (int i = 0; i < radial; ++i) {
      const float phi = 6.2831853F * static_cast<float>(i) / static_cast<float>(radial);
      m->vertices.push_back({radius * std::sin(theta) * std::cos(phi), radius * std::cos(theta),
                             radius * std::sin(theta) * std::sin(phi)});
    }
  }
  m->vertices.push_back({0, -radius, 0});
  const auto ring = [&](int j, int i) { return 1 + (j - 1) * radial + (i % radial); };
  const auto bottom = static_cast<int32_t>(m->vertices.size() - 1);
  for (int i = 0; i < radial; ++i) {
    m->faces.push_back({0, ring(1, i + 1), ring(1, i)});
    m->faces.push_back({bottom, ring(rings - 1, i), ring(rings - 1, i + 1)});
    for (int j = 1; j + 1 < rings; ++j) {
      m->faces.push_back({ring(j, i), ring(j, i + 1), ring(j + 1, i)});
      m->faces.push_back({ring(j, i + 1), ring(j + 1, i + 1), ring(j + 1, i)});
    }
  }
  m->build_edges();
  return m;
}

// GPU contact detection over a contact mesh with collider triangles (DAT colliders) vs the CPU's:
// two cloth layers draped over a sphere of `radial` segments, with a large box (faces kept out of
// the grid) under them. A dense sphere's triangles are about the cloth's size; a coarse one's are
// larger than the cloth's but below the large limit, so they span several cells of the GPU grid
// (contact_grid.glsl). Same pass rule as check_detection.
CheckResult check_body_detection(Device &device, uint32_t vertex_count, std::mt19937 &rng, int radial) {
  CheckResult result;
  result.kernel = "detect_contacts";
  result.variant = std::string("2 layers, ") + (radial >= 32 ? "dense" : "coarse") + " sphere and large box in DAT";
  const int side = std::max(
      3, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(std::max<uint32_t>(vertex_count, 18)) / 2.0))));
  ClothModel model;
  const float size = 0.016F * static_cast<float>(side - 1);
  const Status status = make_layered_cloth(side, size, 2, 0.006F, 0.0025F, rng(), ClothMaterial{}, model);
  if (!status.ok()) {
    result.error = status.message();
    return result;
  }
  std::vector<DatBodyState> bodies(2);
  // At most 15 cm: on a large sheet a sphere of 64 x 32 cells has large faces (more than the 64
  // tested directly).
  const float radius = std::min(0.3F * size, 0.15F);
  bodies[0].mesh = uv_sphere(radius, radial);
  bodies[0].target.origin = {0.5F * size, -radius - 0.004F, 0.5F * size};
  bodies[1].mesh = std::make_shared<DatMesh>(DatMesh::box({size, 0.002F, size}));
  bodies[1].target.origin = {0.5F * size, -0.012F, 0.5F * size};
  bodies[1].first_vertex = bodies[0].mesh->vertices.size();
  const ContactMesh mesh = ContactMesh::build(model.rest, model.faces, model.edges, nullptr, bodies);
  ClothModel shape;
  shape.rest = model.rest;
  for (const DatBodyState &b : bodies) {
    for (const Vec3 &p : b.mesh->vertices) {
      shape.rest.push_back(b.target.apply(p));
    }
  }
  shape.faces = mesh.faces;
  shape.edges = mesh.edges;
  const ContactFilter filter = ContactFilter::build(model.faces, model.edges, model.vertex_count(), 1);
  DetectionInput in;
  in.positions = &shape.rest;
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
  ContactPairs cpu;
  detect_contacts(in, cpu);

  ClothBuffers cloth;
  cloth.vertex_count = static_cast<uint32_t>(shape.rest.size());
  cloth.face_count = static_cast<uint32_t>(mesh.faces.size());
  std::vector<int32_t> flat;
  for (const auto &f : mesh.faces) {
    flat.insert(flat.end(), f.begin(), f.end());
  }
  cloth.faces = Buffer::from_ints(device, flat);
  flat.clear();
  for (const auto &e : mesh.edges) {
    flat.insert(flat.end(), e.begin(), e.end());
  }
  cloth.edges = Buffer::from_ints(device, flat);
  ContactBuffers contacts =
      ContactBuffers::create(device, shape, &filter, in.radius, in.edge_epsilon, 64, nullptr, &mesh);
  const Buffer b_x = Buffer::from_vec3(device, shape.rest);
  result.gpu_ms = timed(device, result, [&](Commands &commands, godot::String &error) {
    return gpu::detect_contacts(device, commands, cloth, contacts, b_x, error);
  });
  if (!result.error.empty()) {
    return result;
  }
  bool overflow = false;
  const ContactPairs gpu = contacts.download_pairs(&overflow);
  if (overflow) {
    result.error = "pair capacity overflow";
    return result;
  }
  const double slack = 1e-6;
  result.max_error = static_cast<double>(
      unexplained_mismatches(shape, shape.rest, true, cpu.vt_vertex, cpu.vt_face, gpu.vt_vertex, gpu.vt_face, in.radius,
                             slack) +
      unexplained_mismatches(shape, shape.rest, false, cpu.ee_a, cpu.ee_b, gpu.ee_a, gpu.ee_b, in.radius, slack));
  result.max_reference = static_cast<double>(cpu.vt_count() + cpu.ee_count());
  // Collider faces in the grid larger than every cloth face: those that span cells.
  auto extent = [&](const std::array<int32_t, 3> &f) {
    Vec3 lo = shape.rest[static_cast<size_t>(f[0])];
    Vec3 hi = lo;
    for (const int32_t v : f) {
      lo = vmin(lo, shape.rest[static_cast<size_t>(v)]);
      hi = vmax(hi, shape.rest[static_cast<size_t>(v)]);
    }
    const Vec3 span = hi - lo;
    return std::max(span.x, std::max(span.y, span.z));
  };
  float cloth_extent = 0.0F;
  for (size_t f = 0; f < mesh.simulated_faces; ++f) {
    cloth_extent = std::max(cloth_extent, extent(mesh.faces[f]));
  }
  size_t spanning = 0;
  for (size_t f = mesh.simulated_faces; f < mesh.faces.size(); ++f) {
    const bool large =
        std::find(mesh.large_faces.begin(), mesh.large_faces.end(), static_cast<int32_t>(f)) != mesh.large_faces.end();
    spanning += !large && extent(mesh.faces[f]) > cloth_extent ? 1 : 0;
  }
  result.variant += ": " + std::to_string(mesh.large_faces.size()) + " large faces, " + std::to_string(spanning) +
                    " spanning, pairs cpu " + std::to_string(cpu.vt_count()) + " + " + std::to_string(cpu.ee_count()) +
                    " / gpu " + std::to_string(gpu.vt_count()) + " + " + std::to_string(gpu.ee_count());
  if (cpu.vt_count() == gpu.vt_count() && cpu.ee_count() == gpu.ee_count() &&
      (cpu.vt_vertex != gpu.vt_vertex || cpu.vt_face != gpu.vt_face || cpu.ee_a != gpu.ee_a || cpu.ee_b != gpu.ee_b)) {
    result.error = "same pairs in a different order";
  }
  result.tolerance = 0.0;
  result.passed = result.error.empty() && result.max_error == 0.0 && result.max_reference > 0.0;
  return result;
}

// Cloth self-contact gradient on the GPU vs the double-precision reference: three layers 2.5 mm
// apart (+-1 mm jitter), so many snapshot pairs are inside the 2 mm contact radius, with positions
// drifted from `current` so friction acts. The CPU's pairs are uploaded (this checks the forces and
// the incidence index, not detection).
CheckResult check_contact_gradient(Device &device, uint32_t vertex_count, std::mt19937 &rng) {
  CheckResult result;
  result.kernel = "cloth_gradient";
  result.variant = "self-contact";
  const int side = std::max(
      3, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(std::max<uint32_t>(vertex_count, 27)) / 3.0))));
  ClothModel model;
  const float size = 0.016F * static_cast<float>(side - 1);
  const Status status = make_layered_cloth(side, size, 3, 0.0025F, 0.001F, rng(), ClothMaterial{}, model);
  if (!status.ok()) {
    result.error = status.message();
    return result;
  }
  const size_t n = model.vertex_count();
  const ContactFilter filter = ContactFilter::build(model.faces, model.edges, n, 1);
  DetectionInput in;
  in.positions = &model.rest;
  in.faces = &model.faces;
  in.edges = &model.edges;
  in.filter = &filter;
  in.radius = 0.02F;
  ContactPairs pairs;
  detect_contacts(in, pairs);

  std::uniform_real_distribution<float> drift(-2e-4F, 2e-4F);
  const std::vector<Vec3> &x = model.rest;
  std::vector<Vec3> current = x;
  std::vector<Vec3> inertial = x;
  for (size_t v = 0; v < n; ++v) {
    current[v] += Vec3{drift(rng), drift(rng), drift(rng)};
    inertial[v] += Vec3{drift(rng), drift(rng), drift(rng)};
  }
  const PhysicsParams params;
  std::vector<Vec3> cpu;
  cloth_gradient(model, params, x, inertial, current, nullptr, cpu, &pairs);
  std::vector<Vec3d> reference;
  cloth_gradient(model, params, widen(x), widen(inertial), widen(current), nullptr, reference, &pairs);

  const ClothBuffers cloth = ClothBuffers::upload(device, model);
  ContactBuffers contacts = ContactBuffers::create(device, model, &filter, in.radius, in.edge_epsilon, 64);
  if (!contacts.upload_pairs(pairs, x)) {
    result.error = "pairs exceed the GPU capacity";
    return result;
  }
  const Buffer b_x = Buffer::from_vec3(device, x);
  const Buffer b_inertial = Buffer::from_vec3(device, inertial);
  const Buffer b_current = Buffer::from_vec3(device, current);
  const Buffer b_gradient(device, static_cast<uint32_t>(n * sizeof(Vec3)));
  GradientInputs inputs{&b_x, &b_inertial, &b_current, {}};
  inputs.contacts = &contacts;
  result.gpu_ms = timed(device, result, [&](Commands &commands, godot::String &error) {
    if (!build_contact_incidence(device, commands, cloth, contacts, error)) {
      return false;
    }
    commands.barrier();
    return cloth_gradient(device, commands, cloth, params, inputs, b_gradient, error);
  });
  if (!result.error.empty()) {
    return result;
  }
  result.max_error = max_abs_difference(b_gradient.download_vec3(n), reference);
  for (const Vec3d &g : reference) {
    result.max_reference = std::max({result.max_reference, std::fabs(g.x), std::fabs(g.y), std::fabs(g.z)});
  }
  const double cpu_error = max_abs_difference(cpu, reference);
  result.tolerance = std::max(kFloatErrorFactor * cpu_error, kRoundingTolerance * std::max(1.0, result.max_reference));
  result.passed = result.max_error <= result.tolerance;
  return result;
}

// Stacked layers (6 mm apart, +-2.5 mm jitter) for DAT checks, with the 1-ring filter and the
// snapshot pairs at the default query radius.
struct DatScene {
  ClothModel model;
  ContactFilter filter;
  DetectionInput input;
  ContactPairs pairs;
};

Status make_dat_scene(uint32_t vertex_count, std::mt19937 &rng, DatScene &scene) {
  const int side = std::max(
      3, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(std::max<uint32_t>(vertex_count, 27)) / 3.0))));
  const float size = 0.016F * static_cast<float>(side - 1);
  const Status status = make_layered_cloth(side, size, 3, 0.006F, 0.0025F, rng(), ClothMaterial{}, scene.model);
  if (!status.ok()) {
    return status;
  }
  scene.filter = ContactFilter::build(scene.model.faces, scene.model.edges, scene.model.vertex_count(), 1);
  scene.input.positions = &scene.model.rest;
  scene.input.faces = &scene.model.faces;
  scene.input.edges = &scene.model.edges;
  scene.input.filter = &scene.filter;
  scene.input.radius = DatParams{}.query_radius;
  detect_contacts(scene.input, scene.pairs);
  return {};
}

// Random steps of up to `reach` in any direction: many would cross a neighbouring layer.
std::vector<Vec3> random_proposal(const std::vector<Vec3> &x, float reach, std::mt19937 &rng) {
  std::uniform_real_distribution<float> unit(-1.0F, 1.0F);
  std::vector<Vec3> out = x;
  for (Vec3 &p : out) {
    p += reach * Vec3{unit(rng), unit(rng), unit(rng)};
  }
  return out;
}

// GPU DAT vs Dat::project on the same snapshot and proposal: positions within rounding (max_error,
// metres), the same refresh decision, and no intersections in the GPU result.
CheckResult check_dat(Device &device, uint32_t vertex_count, std::mt19937 &rng) {
  CheckResult result;
  result.kernel = "dat";
  result.variant = "vs cpu";
  DatScene scene;
  const Status status = make_dat_scene(vertex_count, rng, scene);
  if (!status.ok()) {
    result.error = status.message();
    return result;
  }
  const ClothModel &model = scene.model;
  const size_t n = model.vertex_count();
  const std::vector<Vec3> &current = model.rest;
  const std::vector<Vec3> proposed = random_proposal(current, 0.006F, rng);
  const DatParams params;
  Dat dat_cpu(params);
  ContactSnapshot snapshot{current, scene.pairs};
  std::vector<Vec3> cpu_out;
  const DatResult cpu_result = dat_cpu.project(model, snapshot, proposed, current, cpu_out);

  const ClothBuffers cloth = ClothBuffers::upload(device, model);
  ContactBuffers contacts = ContactBuffers::create(device, model, &scene.filter, params.query_radius, 1e-5F, 64);
  if (!contacts.upload_pairs(scene.pairs, current)) {
    result.error = "pairs exceed the GPU capacity";
    return result;
  }
  DatBuffers dat = DatBuffers::create(device, model);
  const Buffer b_current = Buffer::from_vec3(device, current);
  const Buffer b_proposed = Buffer::from_vec3(device, proposed);
  const Buffer b_out(device, static_cast<uint32_t>(n * sizeof(Vec3)));
  result.gpu_ms = timed(device, result, [&](Commands &commands, godot::String &error) {
    return dat_project(device, commands, cloth, contacts, dat, params, b_proposed, b_current, b_out, error);
  });
  if (!result.error.empty()) {
    return result;
  }
  const std::vector<Vec3> gpu_out = b_out.download_vec3(n);
  const DatResult gpu_result = dat.read_result();
  result.max_error = max_abs_difference(gpu_out, widen(cpu_out));
  result.max_reference = static_cast<double>(cpu_result.truncated_vertices);
  // Division planes sit within a few separation tolerances (4 ulps of the coordinate scale) of the
  // CPU's, and a vertex near its plane moves by about that much. Safety is checked separately below.
  float scale = 1.0F;
  for (const Vec3 &p : current) {
    scale = std::max(scale, max_abs(p));
  }
  result.tolerance = 20.0 * static_cast<double>(separation_eps(scale));
  const size_t intersections = count_intersections(gpu_out, model.faces, model.edges);
  if (intersections != 0) {
    result.error = std::to_string(intersections) + " intersections after GPU DAT";
  } else if (gpu_result.needs_refresh != cpu_result.needs_refresh) {
    result.error = "refresh decision differs from the CPU";
  } else if (cpu_result.truncated_vertices == 0) {
    result.error = "test proposal was not truncated (no coverage)";
  }
  result.passed = result.error.empty() && result.max_error <= result.tolerance;
  return result;
}

// The DAT invariant on the GPU: 20 rounds of random colliding steps, each projected by GPU DAT and
// re-detected on the GPU whenever DAT asks for a refresh. The cloth must stay intersection-free
// throughout (counted on the CPU after every round). max_error = intersections seen.
CheckResult check_dat_rounds(Device &device, uint32_t vertex_count, std::mt19937 &rng) {
  CheckResult result;
  result.kernel = "dat";
  result.variant = "20 random rounds";
  DatScene scene;
  const Status status = make_dat_scene(std::min<uint32_t>(vertex_count, 20000), rng, scene);
  if (!status.ok()) {
    result.error = status.message();
    return result;
  }
  const ClothModel &model = scene.model;
  const size_t n = model.vertex_count();
  const DatParams params;
  const ClothBuffers cloth = ClothBuffers::upload(device, model);
  ContactBuffers contacts = ContactBuffers::create(device, model, &scene.filter, params.query_radius, 1e-5F, 64);
  DatBuffers dat = DatBuffers::create(device, model);
  Buffer current = Buffer::from_vec3(device, model.rest);
  Buffer next(device, static_cast<uint32_t>(n * sizeof(Vec3)));
  Buffer proposed(device, static_cast<uint32_t>(n * sizeof(Vec3)));
  std::vector<Vec3> positions = model.rest;
  size_t refreshes = 0;
  bool refresh = true;
  const auto start = std::chrono::steady_clock::now();
  for (int round = 0; round < 20 && result.error.empty(); ++round) {
    const std::vector<Vec3> step = random_proposal(positions, 0.004F, rng);
    proposed.upload(step.data(), static_cast<uint32_t>(n * sizeof(Vec3)));
    godot::String error;
    bool ok = true;
    {
      Commands commands(device);
      if (refresh) {
        ok = detect_contacts(device, commands, cloth, contacts, current, error);
        commands.barrier();
        ++refreshes;
      }
      ok = ok && dat_project(device, commands, cloth, contacts, dat, params, proposed, current, next, error);
    }
    device.wait();
    if (!ok) {
      result.error = error.utf8().get_data();
      break;
    }
    bool overflow = false;
    (void)contacts.download_pairs(&overflow);
    if (overflow) {
      result.error = "pair capacity overflow";
      break;
    }
    refresh = dat.read_result().needs_refresh;
    positions = next.download_vec3(n);
    result.max_error += static_cast<double>(count_intersections(positions, model.faces, model.edges));
    std::swap(current, next);
  }
  result.gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  result.max_reference = static_cast<double>(refreshes);
  result.tolerance = 0.0;
  result.passed = result.error.empty() && result.max_error == 0.0;
  return result;
}

// A tet ball of about `vertex_count` vertices (at least 4 cells across).
Status make_check_ball(uint32_t vertex_count, ClothModel &model, float internal_damping = 0.0F) {
  const int resolution = std::clamp(static_cast<int>(std::cbrt(static_cast<double>(vertex_count))), 4, 24);
  TetMesh mesh;
  Status status = make_tet_ball(0.1F, resolution, mesh);
  if (status.ok()) {
    TetMaterial material;
    material.young_modulus = 2.0e5F;
    material.internal_damping = internal_damping;
    status = build_tet_model(mesh.vertices, mesh.tets, {}, material, model);
  }
  return status;
}

// Stable Neo-Hookean gradient (with inertia and body contact) of a tet ball squashed, sheared and
// jittered so some tets invert, on the GPU vs the double-precision reference. With
// `internal_damping`, the material dampers on its edges too (the step's start drifted from x).
CheckResult check_tet_gradient(Device &device, uint32_t vertex_count, std::mt19937 &rng,
                               float internal_damping = 0.0F) {
  CheckResult result;
  result.kernel = "cloth_gradient";
  result.variant = internal_damping > 0.0F ? "tets, damped" : "tets";
  ClothModel model;
  const Status status = make_check_ball(vertex_count, model, internal_damping);
  if (!status.ok()) {
    result.error = status.message();
    return result;
  }
  const size_t n = model.vertex_count();
  std::uniform_real_distribution<float> jitter(-0.006F, 0.006F);
  std::uniform_real_distribution<float> drift(-1e-3F, 1e-3F);
  std::vector<Vec3> x = model.rest;
  for (Vec3 &p : x) {
    p = Vec3{1.3F * p.x + 0.4F * p.y, 0.6F * p.y, p.z} + Vec3{jitter(rng), jitter(rng), jitter(rng)};
  }
  std::vector<Vec3> inertial = x;
  std::vector<Vec3> current = x;
  for (size_t v = 0; v < n; ++v) {
    inertial[v] += Vec3{drift(rng), drift(rng), drift(rng)};
    current[v] += Vec3{drift(rng), drift(rng), drift(rng)};
  }
  PhysicsParams params;
  const BodyPlanes planes = random_contacts(x, 1, params, rng);
  std::vector<Vec3> cpu;
  cloth_gradient(model, params, x, inertial, current, &planes, cpu);
  std::vector<Vec3d> reference;
  cloth_gradient(model, params, widen(x), widen(inertial), widen(current), &planes, reference);

  const ClothBuffers cloth = ClothBuffers::upload(device, model);
  const Buffer b_x = Buffer::from_vec3(device, x);
  const Buffer b_inertial = Buffer::from_vec3(device, inertial);
  const Buffer b_current = Buffer::from_vec3(device, current);
  const Buffer b_points = Buffer::from_vec3(device, planes.points);
  const Buffer b_displacement = Buffer::from_vec3(device, planes.displacement);
  const Buffer b_normals = Buffer::from_vec3(device, planes.normals);
  const Buffer b_gradient(device, static_cast<uint32_t>(n * sizeof(Vec3)));
  GradientInputs inputs{&b_x, &b_inertial, &b_current, {}};
  inputs.body = {1, &b_points, &b_displacement, &b_normals};
  result.gpu_ms = timed(device, result, [&](Commands &commands, godot::String &error) {
    return cloth_gradient(device, commands, cloth, params, inputs, b_gradient, error);
  });
  if (result.error.empty()) {
    result.max_error = max_abs_difference(b_gradient.download_vec3(n), reference);
    for (const Vec3d &g : reference) {
      result.max_reference = std::max({result.max_reference, std::fabs(g.x), std::fabs(g.y), std::fabs(g.z)});
    }
  }
  result.variant += ", " + std::to_string(n) + " vertices, " + std::to_string(model.tets.size()) + " tets";
  const double cpu_error = max_abs_difference(cpu, reference);
  result.tolerance = std::max(kFloatErrorFactor * cpu_error, kRoundingTolerance * std::max(1.0, result.max_reference));
  result.passed = result.error.empty() && result.max_error <= result.tolerance;
  return result;
}

// Soft-body contact detection: two jittered tet boxes 3 mm apart (1 cm cells, so the 2 cm query
// reaches interior vertices), surface-only queries and rest exclusions, GPU vs CPU. Passes when
// both find the same pairs in the same order (apart from pairs within rounding of the radius) and
// no interior vertex owns a pair.
CheckResult check_tet_detection(Device &device, uint32_t vertex_count, std::mt19937 &rng) {
  CheckResult result;
  result.kernel = "detect_contacts";
  result.variant = "tet surfaces";
  const int cells = std::clamp(static_cast<int>(std::cbrt(static_cast<double>(vertex_count) / 2.0)), 3, 16);
  TetMesh box;
  Status status = make_tet_box(cells, 2, cells, 0.01F, box);
  // Two boxes in one model: the second above the first, 3 mm gap.
  std::vector<Vec3> rest = box.vertices;
  std::vector<std::array<int32_t, 4>> tets = box.tets;
  const auto offset = static_cast<int32_t>(rest.size());
  for (const Vec3 &p : box.vertices) {
    rest.push_back(p + Vec3{0.003F, 0.023F, 0.002F});
  }
  for (auto t : box.tets) {
    for (int32_t &v : t) {
      v += offset;
    }
    tets.push_back(t);
  }
  ClothModel model;
  if (status.ok()) {
    status = build_tet_model(rest, tets, {}, TetMaterial{}, model);
  }
  if (!status.ok()) {
    result.error = status.message();
    return result;
  }
  SolverConfig config;
  config.filter_rings = 1;
  config.rest_exclusion_radius = 0.0025F;
  const PhysicsParams physics;
  const ContactFilter filter = build_contact_filter(model, config, physics);
  const std::vector<int32_t> queries = contact_query_vertices(model);
  std::uniform_real_distribution<float> jitter(-0.001F, 0.001F);
  std::vector<Vec3> x = model.rest;
  for (Vec3 &p : x) {
    p += Vec3{jitter(rng), jitter(rng), jitter(rng)};
  }
  DetectionInput in;
  in.positions = &x;
  in.faces = &model.faces;
  in.edges = &model.edges;
  in.filter = &filter;
  in.query_vertices = &queries;
  in.radius = 0.02F;
  ContactPairs cpu;
  detect_contacts(in, cpu);

  const ClothBuffers cloth = ClothBuffers::upload(device, model);
  ContactBuffers contacts = ContactBuffers::create(device, model, &filter, in.radius, in.edge_epsilon, 64, &queries);
  const Buffer b_x = Buffer::from_vec3(device, x);
  result.gpu_ms = timed(device, result, [&](Commands &commands, godot::String &error) {
    return gpu::detect_contacts(device, commands, cloth, contacts, b_x, error);
  });
  if (!result.error.empty()) {
    return result;
  }
  bool overflow = false;
  const ContactPairs gpu = contacts.download_pairs(&overflow);
  if (overflow) {
    result.error = "pair capacity overflow";
    return result;
  }
  const double slack = 1e-6;
  result.max_error = static_cast<double>(
      unexplained_mismatches(model, x, true, cpu.vt_vertex, cpu.vt_face, gpu.vt_vertex, gpu.vt_face, in.radius, slack) +
      unexplained_mismatches(model, x, false, cpu.ee_a, cpu.ee_b, gpu.ee_a, gpu.ee_b, in.radius, slack));
  for (const int32_t v : gpu.vt_vertex) {
    if (!std::binary_search(queries.begin(), queries.end(), v)) {
      result.max_error += 1.0;
    }
  }
  result.max_reference = static_cast<double>(cpu.vt_count() + cpu.ee_count());
  if (cpu.vt_count() == gpu.vt_count() && cpu.ee_count() == gpu.ee_count() &&
      (cpu.vt_vertex != gpu.vt_vertex || cpu.vt_face != gpu.vt_face || cpu.ee_a != gpu.ee_a || cpu.ee_b != gpu.ee_b)) {
    result.error = "same pairs in a different order";
  }
  result.variant += ", " + std::to_string(queries.size()) + " of " + std::to_string(model.vertex_count()) +
                    " vertices queried, " + std::to_string(cpu.vt_count()) + " VT / " + std::to_string(cpu.ee_count()) +
                    " EE pairs";
  result.tolerance = 0.0;
  result.passed = result.error.empty() && result.max_error == 0.0 && result.max_reference > 0.0;
  return result;
}

} // namespace

std::vector<CheckResult> run_kernel_checks(Device &device, uint32_t vertex_count, uint32_t seed,
                                           const NetworkWeights *weights) {
  std::mt19937 rng(seed);
  std::vector<CheckResult> results;
  for (const Initialization init : {Initialization::Inertial, Initialization::Adaptive, Initialization::Gravity}) {
    results.push_back(check_predict(device, vertex_count, init, rng));
  }
  results.push_back(check_body_planes(device, vertex_count, rng));
  results.push_back(check_cloth_gradient(device, vertex_count, false, 0.6F, rng));
  results.push_back(check_cloth_gradient(device, vertex_count, true, 0.0F, rng));
  results.push_back(check_cloth_gradient(device, vertex_count, true, 0.6F, rng));
  results.push_back(check_degenerate_gradient(device, rng));
  results.push_back(check_tet_gradient(device, vertex_count, rng));
  results.push_back(check_detection(device, vertex_count, rng));
  results.push_back(check_tet_detection(device, vertex_count, rng));
  results.push_back(check_contact_gradient(device, vertex_count, rng));
  results.push_back(check_dat(device, vertex_count, rng));
  results.push_back(check_dat_rounds(device, vertex_count, rng));
  if (weights != nullptr) {
    results.push_back(check_network(device, *weights, vertex_count, false, rng));
    results.push_back(check_network(device, *weights, vertex_count, true, rng));
  }
  // Its own random stream, so the checks above keep the inputs they were tuned on.
  std::mt19937 mesh_rng(seed ^ 0x6d657368U);
  results.push_back(check_mesh_body_planes(device, vertex_count, mesh_rng));
  std::mt19937 deform_rng(seed ^ 0x64656672U);
  results.push_back(check_deforming_body_planes(device, vertex_count, deform_rng));
  std::mt19937 attach_rng(seed ^ 0x61747463U);
  results.push_back(check_attachment_gradient(device, vertex_count, attach_rng));
  std::mt19937 stitch_rng(29);
  results.push_back(check_stitch_gradient(device, vertex_count, stitch_rng));
  results.push_back(check_ray_pick(device, vertex_count, attach_rng));
  std::mt19937 body_rng(seed ^ 0x626f6479U);
  results.push_back(check_body_detection(device, vertex_count, body_rng, 64));
  results.push_back(check_body_detection(device, vertex_count, body_rng, 16));
  std::mt19937 damping_rng(seed ^ 0x64616d70U);
  results.push_back(check_tet_gradient(device, vertex_count, damping_rng, 1.0F));
  std::mt19937 contact_damping_rng(seed ^ 0x63646d70U);
  results.push_back(check_cloth_gradient(device, vertex_count, true, 0.6F, contact_damping_rng, 3.0F));
  return results;
}

} // namespace nedo::gpu
