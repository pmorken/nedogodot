#include "network_buffers.h"

#include <cmath>

namespace nedo::gpu {

namespace {

constexpr uint32_t kTile = 8; // NET_TILE in network_math.glsl: vertices per workgroup

class Packer {
public:
  LinearOffsets add(const Linear &layer) {
    LinearOffsets out;
    out.weight = append(layer.weight_t);
    out.bias = append(layer.bias);
    return out;
  }
  NormOffsets add(const LayerNorm &norm) {
    NormOffsets out;
    out.gamma = append(norm.gamma);
    out.beta = append(norm.beta);
    return out;
  }
  [[nodiscard]] const std::vector<float> &data() const { return data_; }

private:
  uint32_t append(const std::vector<float> &values) {
    const auto offset = static_cast<uint32_t>(data_.size());
    data_.insert(data_.end(), values.begin(), values.end());
    return offset;
  }
  std::vector<float> data_;
};

struct EncodePush {
  uint32_t vertex_count;
  uint32_t width;
  LinearOffsets encoder0;
  LinearOffsets encoder1;
  NormOffsets norm1;
  uint32_t has_blocks;
  uint32_t pad[3];
};
static_assert(sizeof(EncodePush) == 48, "must match network_encode.glsl");

struct BlockPush {
  uint32_t vertex_count;
  uint32_t width;
  LinearOffsets projection;
  NormOffsets norm2;
  LinearOffsets mlp0;
  LinearOffsets mlp1;
  NormOffsets next_norm1;
  uint32_t has_next;
  uint32_t pad[3];
};
static_assert(sizeof(BlockPush) == 64, "must match network_block.glsl");

struct HeadPush {
  uint32_t vertex_count;
  uint32_t width;
  NormOffsets norm;
  LinearOffsets direction0;
  LinearOffsets direction1;
};
static_assert(sizeof(HeadPush) == 32, "must match network_head.glsl");

struct ScalePush {
  uint32_t vertex_count;
  uint32_t width;
  LinearOffsets scale0;
  LinearOffsets scale1;
  float max_log_scale;
  uint32_t pad;
};
static_assert(sizeof(ScalePush) == 32, "must match network_scale.glsl");

struct CountPush {
  uint32_t count;
  uint32_t pad[3];
};

std::vector<float> initial_scale_state(float initial_scale) {
  const float log_scale = std::log(initial_scale);
  return {log_scale, log_scale, log_scale, initial_scale, initial_scale, initial_scale, 0.0F, 0.0F};
}

} // namespace

bool Network::upload(Device &device, const NetworkWeights &weights, Network &out, godot::String &error) {
  if (weights.width <= 0 || weights.width > kMaxWidth) {
    error = godot::String("Network width ") + godot::String::num_int64(weights.width) +
            " is not supported on the GPU (max " + godot::String::num_int64(kMaxWidth) + ").";
    return false;
  }
  Packer packer;
  out.encoder0 = packer.add(weights.encoder0);
  out.encoder1 = packer.add(weights.encoder1);
  out.blocks.clear();
  for (const GraphBlock &block : weights.blocks) {
    BlockOffsets b;
    b.norm1 = packer.add(block.norm1);
    b.projection = packer.add(block.projection);
    b.norm2 = packer.add(block.norm2);
    b.mlp0 = packer.add(block.mlp0);
    b.mlp1 = packer.add(block.mlp1);
    out.blocks.push_back(b);
  }
  out.output_norm = packer.add(weights.output_norm);
  out.direction0 = packer.add(weights.direction0);
  out.direction1 = packer.add(weights.direction1);
  out.scale0 = packer.add(weights.scale0);
  out.scale1 = packer.add(weights.scale1);
  out.weights = Buffer::from_floats(device, packer.data());
  out.width = static_cast<uint32_t>(weights.width);
  out.initial_scale = weights.initial_scale;
  return true;
}

NetworkState NetworkState::create(Device &device, const Network &network, uint32_t vertex_count) {
  NetworkState state;
  state.vertex_count = vertex_count;
  state.width = network.width;
  const auto vec3_bytes = static_cast<uint32_t>(vertex_count * sizeof(Vec3));
  const auto row_bytes = static_cast<uint32_t>(static_cast<size_t>(vertex_count) * network.width * sizeof(float));
  state.last_gradient = Buffer(device, vec3_bytes);
  state.last_update = Buffer(device, vec3_bytes);
  state.scale_state = Buffer::from_floats(device, initial_scale_state(network.initial_scale));
  state.stats = Buffer(device, 4 * sizeof(float));
  state.hidden = Buffer(device, row_bytes);
  state.norm_a = Buffer(device, row_bytes);
  state.norm_b = Buffer(device, row_bytes);
  state.direction = Buffer(device, vec3_bytes);
  return state;
}

void NetworkState::set_history(const History &history) {
  const auto bytes = static_cast<uint32_t>(vertex_count * sizeof(Vec3));
  last_gradient.upload(history.last_gradient.data(), bytes);
  last_update.upload(history.last_update.data(), bytes);
  const float log_scale[3] = {history.log_scale.x, history.log_scale.y, history.log_scale.z};
  scale_state.upload(log_scale, sizeof(log_scale));
}

History NetworkState::history() const {
  History out;
  out.last_gradient = last_gradient.download_vec3(vertex_count);
  out.last_update = last_update.download_vec3(vertex_count);
  float log_scale[3] = {};
  scale_state.download(log_scale, sizeof(log_scale));
  out.log_scale = {log_scale[0], log_scale[1], log_scale[2]};
  return out;
}

bool network_forward(Device &device, Commands &commands, const Network &network, NetworkState &state,
                     const Buffer &gradient, const Buffer &pinned, const Buffer &row_ptr, const Buffer &neighbors,
                     const Buffer &update, godot::String &error, uint32_t stages) {
  const Kernel *stats = device.kernel("network_stats", error);
  const Kernel *encode = stats != nullptr ? device.kernel("network_encode", error) : nullptr;
  const Kernel *block = encode != nullptr ? device.kernel("network_block", error) : nullptr;
  const Kernel *head = block != nullptr ? device.kernel("network_head", error) : nullptr;
  const Kernel *scale = head != nullptr ? device.kernel("network_scale", error) : nullptr;
  const Kernel *apply = scale != nullptr ? device.kernel("network_update", error) : nullptr;
  if (apply == nullptr) {
    return false;
  }
  const uint32_t n = state.vertex_count;
  if (n == 0) {
    return true;
  }
  const uint32_t w = network.width;
  const uint32_t tiles = (n + kTile - 1) / kTile;
  const bool has_blocks = !network.blocks.empty();

  // Benchmarks time stages in isolation (inputs are then whatever an earlier run left).
  auto enabled = [stages](NetworkStage stage) { return (stages & static_cast<uint32_t>(stage)) != 0; };

  const CountPush count_push{n, {0, 0, 0}};
  if (enabled(NetworkStage::Stats)) {
    commands.dispatch_groups(*stats, {&gradient, &pinned, &state.scale_state, &state.stats}, &count_push,
                             sizeof(count_push), 1);
    commands.barrier();
  }

  const EncodePush encode_push{n,
                               w,
                               network.encoder0,
                               network.encoder1,
                               has_blocks ? network.blocks[0].norm1 : NormOffsets{},
                               has_blocks ? 1U : 0U,
                               {0, 0, 0}};
  if (enabled(NetworkStage::Encode)) {
    commands.dispatch_groups(*encode,
                             {&network.weights, &gradient, &pinned, &state.last_gradient, &state.last_update,
                              &state.stats, &state.hidden, &state.norm_a},
                             &encode_push, sizeof(encode_push), tiles);
    commands.barrier();
  }

  const Buffer *norm_in = &state.norm_a;
  const Buffer *norm_out = &state.norm_b;
  for (size_t b = 0; b < network.blocks.size(); ++b) {
    const BlockOffsets &offsets = network.blocks[b];
    const bool has_next = b + 1 < network.blocks.size();
    const BlockPush block_push{n,
                               w,
                               offsets.projection,
                               offsets.norm2,
                               offsets.mlp0,
                               offsets.mlp1,
                               has_next ? network.blocks[b + 1].norm1 : NormOffsets{},
                               has_next ? 1U : 0U,
                               {0, 0, 0}};
    if (enabled(NetworkStage::Blocks)) {
      commands.dispatch_groups(*block, {&network.weights, &row_ptr, &neighbors, norm_in, &state.hidden, norm_out},
                               &block_push, sizeof(block_push), tiles);
      commands.barrier();
    }
    std::swap(norm_in, norm_out);
  }

  // The head writes per-tile pooling sums into whichever norm buffer is free (tiles * W <= N * W).
  const Buffer *normed = norm_out;
  const HeadPush head_push{n, w, network.output_norm, network.direction0, network.direction1};
  if (enabled(NetworkStage::Head)) {
    commands.dispatch_groups(*head, {&network.weights, &state.hidden, normed, &state.direction}, &head_push,
                             sizeof(head_push), tiles);
    commands.barrier();
  }

  const ScalePush scale_push{n, w, network.scale0, network.scale1, state.max_log_scale, 0};
  if (enabled(NetworkStage::Scale)) {
    commands.dispatch_groups(*scale, {&network.weights, normed, &state.scale_state}, &scale_push, sizeof(scale_push),
                             1);
    commands.barrier();
  }
  if (enabled(NetworkStage::Update)) {
    commands.dispatch(*apply, {&state.direction, &state.scale_state, &update, &state.last_update}, &count_push,
                      sizeof(count_push), n);
  }
  return true;
}

} // namespace nedo::gpu
