#include "kernel_benchmark.h"

#include <chrono>
#include <cmath>
#include <random>

#include "cloth_buffers.h"
#include "kernels.h"
#include "mesh_builders.h"
#include "network_buffers.h"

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
  if (!ok) {
    result.error = error.utf8().get_data();
  }
  return result;
}

} // namespace nedo::gpu
