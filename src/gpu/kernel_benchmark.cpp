#include "kernel_benchmark.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>

#include "cloth_buffers.h"
#include "contact_buffers.h"
#include "dat_buffers.h"
#include "gpu_solver.h"
#include "kernels.h"
#include "mesh_builders.h"
#include "network_buffers.h"
#include "tet_meshes.h"
#include "tet_model.h"

namespace nedo::gpu {

namespace {

template <typename Record> double time_per_iteration(Device &device, int iterations, Record &&record) {
  godot::String error;
  {
    Commands warmup(device); // first use: pipeline creation, buffer uploads
    record(warmup);
  }
  device.wait();
  const auto start = std::chrono::steady_clock::now();
  {
    Commands commands(device);
    for (int i = 0; i < iterations; ++i) {
      record(commands);
      commands.barrier();
    }
  }
  device.wait();
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  return ms / static_cast<double>(iterations);
}

constexpr uint32_t kMaxContactVertices = 20000;

// Self-contact stages on two layers 6 mm apart with the same total vertex count as the grid: one
// detection (incl. incidence index), the gradient with self-contact, and one DAT projection.
void benchmark_contacts(Device &device, int grid_size, int iterations, BenchmarkResult &result) {
  const int side = std::max(3, static_cast<int>(std::lround(static_cast<double>(grid_size) / std::sqrt(2.0))));
  ClothModel model;
  const Status status =
      make_layered_cloth(side, 0.016F * static_cast<float>(side - 1), 2, 0.006F, 0.002F, 7, ClothMaterial{}, model);
  if (!status.ok()) {
    result.error = status.message();
    return;
  }
  const auto n = static_cast<uint32_t>(model.vertex_count());
  if (n > kMaxContactVertices) {
    return; // fully stacked cloth this large needs hundreds of MB of pair storage
  }
  const ContactFilter filter = ContactFilter::build(model.faces, model.edges, n, 1);
  const DatParams dat_params;
  const PhysicsParams params;
  const ClothBuffers cloth = ClothBuffers::upload(device, model);
  ContactBuffers contacts = ContactBuffers::create(device, model, &filter, dat_params.query_radius, 1e-5F);
  DatBuffers dat = DatBuffers::create(device, model);
  std::mt19937 rng(3);
  std::uniform_real_distribution<float> unit(-1.0F, 1.0F);
  std::vector<Vec3> proposal = model.rest;
  for (Vec3 &p : proposal) {
    p += 0.003F * Vec3{unit(rng), unit(rng), unit(rng)};
  }
  const Buffer b_x = Buffer::from_vec3(device, model.rest);
  const Buffer b_proposal = Buffer::from_vec3(device, proposal);
  const Buffer b_out(device, n * static_cast<uint32_t>(sizeof(Vec3)));
  const Buffer b_gradient(device, n * static_cast<uint32_t>(sizeof(Vec3)));
  GradientInputs inputs{&b_x, &b_x, &b_x, {}};
  inputs.contacts = &contacts;

  godot::String error;
  bool ok = true;
  result.contact_vertices = n;
  result.detect_ms = time_per_iteration(device, iterations, [&](Commands &commands) {
    ok = ok && detect_contacts(device, commands, cloth, contacts, b_x, error);
  });
  result.incidence_ms = time_per_iteration(device, iterations, [&](Commands &commands) {
    ok = ok && build_contact_incidence(device, commands, cloth, contacts, error);
  });
  bool overflow = false;
  const ContactPairs pairs = contacts.download_pairs(&overflow);
  result.contact_pairs = pairs.vt_count() + pairs.ee_count();
  result.contact_gradient_ms = time_per_iteration(device, iterations, [&](Commands &commands) {
    ok = ok && cloth_gradient(device, commands, cloth, params, inputs, b_gradient, error);
  });
  result.dat_ms = time_per_iteration(device, iterations, [&](Commands &commands) {
    ok = ok && dat_project(device, commands, cloth, contacts, dat, dat_params, b_proposal, b_x, b_out, error);
  });
  if (!ok || overflow) {
    result.error = overflow ? "contact pair capacity overflow" : error.utf8().get_data();
  }
}

} // namespace

BenchmarkResult benchmark(Device &device, const NetworkWeights &weights, int grid_size, int iterations) {
  BenchmarkResult result;
  ClothModel model;
  const Status status = make_grid_cloth(grid_size, 1.0F, ClothMaterial{}, model);
  if (!status.ok()) {
    result.error = status.message();
    return result;
  }
  const auto n = static_cast<uint32_t>(model.vertex_count());
  result.vertices = n;
  std::mt19937 rng(1);
  std::uniform_real_distribution<float> unit(-1.0F, 1.0F);
  std::vector<Vec3> x = model.rest;
  for (Vec3 &p : x) {
    p.y += 0.01F * unit(rng);
  }
  const MeshGraph graph = MeshGraph::from_edges(model.edges, n);

  godot::String error;
  Network network;
  if (!Network::upload(device, weights, network, error)) {
    result.error = error.utf8().get_data();
    return result;
  }
  NetworkState state = NetworkState::create(device, network, n);
  const ClothBuffers cloth = ClothBuffers::upload(device, model);
  const Buffer b_x = Buffer::from_vec3(device, x);
  const Buffer b_gradient(device, n * static_cast<uint32_t>(sizeof(Vec3)));
  const Buffer b_update(device, n * static_cast<uint32_t>(sizeof(Vec3)));
  const Buffer b_pinned = Buffer::from_ints(device, std::vector<int32_t>(n, 0));
  const Buffer b_row_ptr = Buffer::from_ints(device, graph.row_ptr);
  const Buffer b_neighbors = Buffer::from_ints(device, graph.neighbors);
  const GradientInputs inputs{&b_x, &b_x, &b_x, {}};
  const PhysicsParams params;

  bool ok = true;
  result.gradient_ms = time_per_iteration(device, iterations, [&](Commands &commands) {
    ok = ok && cloth_gradient(device, commands, cloth, params, inputs, b_gradient, error);
  });
  result.network_ms = time_per_iteration(device, iterations, [&](Commands &commands) {
    ok = ok && network_forward(device, commands, network, state, b_gradient, b_pinned, b_row_ptr, b_neighbors, b_update,
                               error);
  });
  const std::pair<const char *, NetworkStage> stages[] = {
      {"stats", NetworkStage::Stats}, {"encode", NetworkStage::Encode}, {"blocks", NetworkStage::Blocks},
      {"head", NetworkStage::Head},   {"scale", NetworkStage::Scale},   {"update", NetworkStage::Update}};
  for (const auto &[name, stage] : stages) {
    const double ms = time_per_iteration(device, iterations, [&](Commands &commands) {
      ok = ok && network_forward(device, commands, network, state, b_gradient, b_pinned, b_row_ptr, b_neighbors,
                                 b_update, error, static_cast<uint32_t>(stage));
    });
    result.network_stage_ms.emplace_back(name, ms);
  }
  if (ok) {
    benchmark_contacts(device, grid_size, iterations, result);
    return result;
  }
  result.error = error.utf8().get_data();
  return result;
}

SolverBenchmarkResult benchmark_solver(const std::shared_ptr<Device> &device, const NetworkWeights &weights,
                                       int grid_size, int iterations, int substeps, int frames, int settle_frames) {
  const int kWarmupFrames = std::max(settle_frames, 1);
  SolverBenchmarkResult result;
  const int side = std::max(3, static_cast<int>(std::lround(static_cast<double>(grid_size) / std::sqrt(2.0))));
  const float size = 0.016F * static_cast<float>(side - 1);
  ClothModel model;
  const Status status = make_layered_cloth(side, size, 2, 0.006F, 0.001F, 7, ClothMaterial{}, model);
  if (!status.ok()) {
    result.error = status.message();
    return result;
  }
  result.vertices = static_cast<uint32_t>(model.vertex_count());
  SolverConfig config;
  config.iterations = iterations;
  config.filter_rings = 1;
  godot::String error;
  const auto solver = GpuClothSolver::create(device, model, weights, PhysicsParams{}, config, error);
  if (!solver) {
    result.error = error.utf8().get_data();
    return result;
  }
  Collider sphere;
  sphere.radius = 0.3F * size;
  sphere.previous.origin = Vec3{0.0F, -sphere.radius - 0.004F, 0.0F};
  sphere.current = sphere.previous;
  // A floor under the sphere, so the cloth comes to rest instead of sliding off and falling forever.
  Collider floor;
  floor.shape = ColliderShape::Plane;
  floor.plane_normal = Vec3{0.0F, 1.0F, 0.0F};
  floor.plane_d = 0.0F;
  floor.previous.origin = Vec3{0.0F, -2.0F * sphere.radius - 0.004F, 0.0F};
  floor.current = floor.previous;
  const std::vector<Collider> colliders = {sphere, floor};
  StepControl control;
  control.colliders = &colliders;

  using Clock = std::chrono::steady_clock;
  double frame_seconds = 0.0;
  double record_seconds = 0.0;
  uint64_t dispatches = 0;
  uint32_t detections_before = 0;
  uint32_t detections_after = 0;
  for (int frame = 0; frame < kWarmupFrames + frames; ++frame) {
    const bool timed = frame >= kWarmupFrames;
    const uint64_t dispatches_before = device->dispatch_count();
    const auto start = Clock::now();
    for (int s = 0; s < substeps; ++s) {
      if (!solver->step(control, error)) {
        result.error = error.utf8().get_data();
        return result;
      }
      if (!timed) {
        device->wait();
        const GpuStepStats stats = solver->read_stats();
        detections_before = stats.total_detections;
        if (stats.overflow && !solver->grow_contacts(stats)) {
          result.error = "contact capacity limit reached";
          return result;
        }
      }
    }
    const auto recorded = Clock::now();
    device->wait();
    if (timed) {
      frame_seconds += std::chrono::duration<double>(Clock::now() - start).count();
      record_seconds += std::chrono::duration<double>(recorded - start).count();
      dispatches += device->dispatch_count() - dispatches_before;
      const GpuStepStats stats = solver->read_stats();
      detections_after = stats.total_detections;
      result.contact_pairs = stats.vt_pairs + static_cast<size_t>(stats.ee_pairs);
    }
  }
  solver->set_profiling(true);
  for (int s = 0; s < substeps; ++s) {
    if (!solver->step(control, error)) {
      result.error = error.utf8().get_data();
      return result;
    }
  }
  device->wait(); // a local device resolves the timestamps of the work it just waited for
  result.stage_ms = solver->read_stage_times();
  solver->set_profiling(false);
  result.frame_ms = 1000.0 * frame_seconds / frames;
  result.record_ms = 1000.0 * record_seconds / frames;
  result.dispatches = static_cast<double>(dispatches) / frames;
  result.detections = static_cast<double>(detections_after - detections_before) / frames;
  result.pairs_per_owner = solver->pairs_per_owner();
  return result;
}

SoftBenchmarkResult benchmark_soft_bodies(const std::shared_ptr<Device> &device, const NetworkWeights &weights,
                                          int bodies, int resolution, bool shared, int iterations, int substeps,
                                          int frames, int settle_frames) {
  SoftBenchmarkResult result;
  constexpr float kRadius = 0.15F;
  constexpr float kSpacing = 0.4F;
  TetMesh ball;
  Status status = make_tet_ball(kRadius, resolution, ball);
  TetMaterial material;
  material.young_modulus = 1.0e5F;
  material.poisson_ratio = 0.4F;
  material.density = 1000.0F;
  const int side = std::max(1, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(bodies)))));
  std::vector<ClothModel> models(static_cast<size_t>(bodies));
  for (int b = 0; b < bodies && status.ok(); ++b) {
    const Vec3 centre{kSpacing * static_cast<float>(b % side), 0.5F + kRadius, kSpacing * static_cast<float>(b / side)};
    std::vector<Vec3> rest = ball.vertices;
    for (Vec3 &p : rest) {
      p += centre;
    }
    status = build_tet_model(rest, ball.tets, {}, material, models[static_cast<size_t>(b)]);
  }
  std::vector<ClothModel> solver_models;
  if (status.ok() && shared) {
    std::vector<const ClothModel *> parts;
    for (const ClothModel &m : models) {
      parts.push_back(&m);
    }
    solver_models.emplace_back();
    status = merge_tet_models(parts, solver_models.back());
  } else if (status.ok()) {
    solver_models = models;
  }
  if (!status.ok()) {
    result.error = status.message();
    return result;
  }
  PhysicsParams physics;
  physics.body_contact_stiffness = 1.0e4F;
  SolverConfig config;
  config.iterations = iterations;
  config.dat.query_radius = 0.005F;
  config.rest_exclusion_radius = 0.0025F;
  godot::String error;
  std::vector<std::unique_ptr<GpuClothSolver>> solvers;
  for (const ClothModel &m : solver_models) {
    result.vertices += static_cast<uint32_t>(m.vertex_count());
    solvers.push_back(GpuClothSolver::create(device, m, weights, physics, config, error));
    if (!solvers.back()) {
      result.error = error.utf8().get_data();
      return result;
    }
  }
  result.solvers = static_cast<uint32_t>(solvers.size());
  Collider floor;
  floor.shape = ColliderShape::Plane;
  floor.plane_normal = Vec3{0.0F, 1.0F, 0.0F};
  floor.plane_d = 0.0F;
  const std::vector<Collider> colliders = {floor};
  StepControl control;
  control.colliders = &colliders;

  using Clock = std::chrono::steady_clock;
  double frame_seconds = 0.0;
  double record_seconds = 0.0;
  uint64_t dispatches = 0;
  auto total_detections = [&] {
    uint64_t sum = 0;
    for (const auto &solver : solvers) {
      sum += solver->read_stats().total_detections;
    }
    return sum;
  };
  uint64_t detections_before = 0;
  const int warmup = std::max(settle_frames, 1);
  for (int frame = 0; frame < warmup + frames; ++frame) {
    const bool timed = frame >= warmup;
    if (frame == warmup) {
      detections_before = total_detections();
    }
    const uint64_t dispatches_before = device->dispatch_count();
    const auto start = Clock::now();
    for (int s = 0; s < substeps; ++s) {
      for (const auto &solver : solvers) {
        if (!solver->step(control, error)) {
          result.error = error.utf8().get_data();
          return result;
        }
      }
    }
    const auto recorded = Clock::now();
    device->wait();
    if (timed) {
      frame_seconds += std::chrono::duration<double>(Clock::now() - start).count();
      record_seconds += std::chrono::duration<double>(recorded - start).count();
      dispatches += device->dispatch_count() - dispatches_before;
    } else {
      for (const auto &solver : solvers) {
        const GpuStepStats stats = solver->read_stats();
        if (stats.overflow && !solver->grow_contacts(stats)) {
          result.error = "contact capacity limit reached";
          return result;
        }
      }
    }
  }
  result.frame_ms = 1000.0 * frame_seconds / frames;
  result.record_ms = 1000.0 * record_seconds / frames;
  result.dispatches = static_cast<double>(dispatches) / frames;
  result.detections = static_cast<double>(total_detections() - detections_before) / frames;
  for (const auto &solver : solvers) {
    solver->set_profiling(true);
  }
  // One substep: 15 iterations of a whole frame exceed Godot's default 256 timestamps.
  for (const auto &solver : solvers) {
    if (!solver->step(control, error)) {
      result.error = error.utf8().get_data();
      return result;
    }
  }
  device->wait();
  for (const auto &solver : solvers) {
    for (const auto &[name, ms] : solver->read_stage_times()) {
      auto it = std::find_if(result.stage_ms.begin(), result.stage_ms.end(),
                             [&](const auto &entry) { return entry.first == name; });
      if (it == result.stage_ms.end()) {
        result.stage_ms.emplace_back(name, ms);
      } else {
        it->second += ms;
      }
    }
    solver->set_profiling(false);
  }
  return result;
}

} // namespace nedo::gpu
