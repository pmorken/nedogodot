// The LearnedOptimizer on the GPU: packed weights (shared by every cloth on a device), per-cloth
// network state (history, activations), and the forward pass launcher.
#pragma once

#include <cstdint>
#include <limits>
#include <vector>

#include "gpu_device.h"
#include "network.h"

namespace nedo::gpu {

// Float offsets of each layer inside the packed weights buffer.
struct LinearOffsets {
  uint32_t weight = 0; // [in][out], as Linear::weight_t
  uint32_t bias = 0;
};
struct NormOffsets {
  uint32_t gamma = 0;
  uint32_t beta = 0;
};
struct BlockOffsets {
  NormOffsets norm1;
  LinearOffsets projection;
  NormOffsets norm2;
  LinearOffsets mlp0;
  LinearOffsets mlp1;
};

struct Network {
  // Widest supported hidden layer (NET_MAX_WIDTH in network_math.glsl; the MLP is 4x wider).
  static constexpr int kMaxWidth = 128;

  Buffer weights; // every layer, packed
  uint32_t width = 0;
  float initial_scale = 1e-4F;
  LinearOffsets encoder0;
  LinearOffsets encoder1;
  std::vector<BlockOffsets> blocks;
  NormOffsets output_norm;
  LinearOffsets direction0;
  LinearOffsets direction1;
  LinearOffsets scale0;
  LinearOffsets scale1;

  // Packs and uploads `weights`. Fails if the width exceeds kMaxWidth.
  static bool upload(Device &device, const NetworkWeights &weights, Network &out, godot::String &error);
};

// Per-cloth state: the optimizer history (last gradient / update, global log step) and scratch.
struct NetworkState {
  uint32_t vertex_count = 0;
  uint32_t width = 0;
  Buffer last_gradient; // vec3[N]
  Buffer last_update;   // vec3[N]
  Buffer scale_state;   // float[8]: log_scale.xyz, step.xyz
  Buffer stats;         // float[4]: rms, update_scale.xyz
  Buffer hidden;        // float[N * W]
  Buffer norm_a;        // float[N * W]
  Buffer norm_b;        // float[N * W]
  Buffer direction;     // vec3[N]
  // Cap on the stored log step size (max_log_scale in cloth_solver.h); +inf leaves it unbounded.
  float max_log_scale = std::numeric_limits<float>::infinity();

  // Fresh history (History::zeros): zero last gradient / update, log_scale = log(initial_scale).
  static NetworkState create(Device &device, const Network &network, uint32_t vertex_count);
  // Uploads a CPU history (for comparisons and CPU/GPU hand-over).
  void set_history(const History &history);
  // Reads the history back (stalls).
  [[nodiscard]] History history() const;
};

// Dispatch groups of network_forward, for timing stages separately.
enum class NetworkStage : uint32_t {
  Stats = 1U << 0U,  // gradient RMS and update scale (one workgroup)
  Encode = 1U << 1U, // features, encoder, first LN1
  Blocks = 1U << 2U, // graph blocks
  Head = 1U << 3U,   // output norm, direction head
  Scale = 1U << 4U,  // pooled scale controller (one workgroup)
  Update = 1U << 5U, // update and history
  All = 0x3FU,
};

// One optimizer step (LearnedOptimizer::forward): reads `gradient` (vec3[N]) and `pinned` (int[N]),
// the graph CSR (`row_ptr` int[N+1], `neighbors`), updates the history in `state` and writes
// `update` (vec3[N]). Records stats, encoder, blocks, head, scale controller and update dispatches
// with barriers between them; the caller adds a barrier before reading `update`.
bool network_forward(Device &device, Commands &commands, const Network &network, NetworkState &state,
                     const Buffer &gradient, const Buffer &pinned, const Buffer &row_ptr, const Buffer &neighbors,
                     const Buffer &update, godot::String &error,
                     uint32_t stages = static_cast<uint32_t>(NetworkStage::All));

} // namespace nedo::gpu
