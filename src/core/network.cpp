#include "network.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <string>

namespace nedo {

namespace {

constexpr float kLayerNormEps = 1e-5F;
constexpr float kMinLogScale = -20.0F;
constexpr float kTiny = std::numeric_limits<float>::min();

float soft_clip(float v) { return 10.0F * std::tanh(v / 10.0F); }
float silu(float v) { return v / (1.0F + std::exp(-v)); }
float gelu(float v) { return 0.5F * v * (1.0F + std::erf(v * 0.70710678118654752F)); }

// y[o] = bias[o] + sum_i x[i] * W[o][i], with W stored transposed ([in][out]) so the inner loop
// runs over contiguous outputs and vectorizes without reassociating a reduction.
void linear_row(const Linear &layer, const float *x, float *y) {
  const auto n_out = static_cast<size_t>(layer.out);
  std::copy(layer.bias.begin(), layer.bias.end(), y);
  const float *w = layer.weight_t.data();
  for (int i = 0; i < layer.in; ++i) {
    const float xi = x[i];
    const float *row = w + static_cast<size_t>(i) * n_out;
    for (size_t o = 0; o < n_out; ++o) {
      y[o] += xi * row[o];
    }
  }
}

void layer_norm_row(const LayerNorm &norm, const float *x, int width, float *y) {
  float mean = 0.0F;
  for (int i = 0; i < width; ++i) {
    mean += x[i];
  }
  mean /= static_cast<float>(width);
  float var = 0.0F;
  for (int i = 0; i < width; ++i) {
    const float d = x[i] - mean;
    var += d * d;
  }
  var /= static_cast<float>(width);
  const float inv = 1.0F / std::sqrt(var + kLayerNormEps);
  for (int i = 0; i < width; ++i) {
    y[i] = (x[i] - mean) * inv * norm.gamma[static_cast<size_t>(i)] + norm.beta[static_cast<size_t>(i)];
  }
}

template <typename F> void apply_row(float *values, size_t count, F fn) {
  for (size_t i = 0; i < count; ++i) {
    values[i] = fn(values[i]);
  }
}

Status load_linear(const TensorArchive &archive, const std::string &prefix, int in, int out, Linear &layer) {
  const Tensor *w = archive.find(prefix + ".weight");
  const Tensor *b = archive.find(prefix + ".bias");
  if (w == nullptr || b == nullptr || w->dtype != DType::Float32 || b->dtype != DType::Float32) {
    return Status::error("weights: missing float tensor '" + prefix + "'");
  }
  if (w->shape.size() != 2 || w->shape[0] != static_cast<uint32_t>(out) || w->shape[1] != static_cast<uint32_t>(in) ||
      b->size() != static_cast<size_t>(out)) {
    return Status::error("weights: '" + prefix + "' has unexpected shape");
  }
  layer.in = in;
  layer.out = out;
  layer.weight_t.resize(w->f32.size());
  for (int o = 0; o < out; ++o) {
    for (int i = 0; i < in; ++i) {
      layer.weight_t[static_cast<size_t>(i) * static_cast<size_t>(out) + static_cast<size_t>(o)] =
          w->f32[static_cast<size_t>(o) * static_cast<size_t>(in) + static_cast<size_t>(i)];
    }
  }
  layer.bias = b->f32;
  return {};
}

// Returns the first failed status (all loads are attempted; they are cheap and independent).
Status first_error(std::initializer_list<Status> statuses) {
  for (const Status &s : statuses) {
    if (!s.ok()) {
      return s;
    }
  }
  return {};
}

Status load_norm(const TensorArchive &archive, const std::string &prefix, int width, LayerNorm &norm) {
  const Tensor *g = archive.find(prefix + ".weight");
  const Tensor *b = archive.find(prefix + ".bias");
  if (g == nullptr || b == nullptr || g->dtype != DType::Float32 || b->dtype != DType::Float32 ||
      g->size() != static_cast<size_t>(width) || b->size() != static_cast<size_t>(width)) {
    return Status::error("weights: missing or malformed layer norm '" + prefix + "'");
  }
  norm.gamma = g->f32;
  norm.beta = b->f32;
  return {};
}

} // namespace

MeshGraph MeshGraph::from_edges(const std::vector<std::array<int32_t, 2>> &edges, size_t vertex_count) {
  std::vector<std::vector<int32_t>> adjacency(vertex_count);
  for (const auto &e : edges) {
    adjacency[static_cast<size_t>(e[1])].push_back(e[0]);
    adjacency[static_cast<size_t>(e[0])].push_back(e[1]);
  }
  MeshGraph graph;
  graph.row_ptr.reserve(vertex_count + 1);
  graph.row_ptr.push_back(0);
  for (size_t v = 0; v < vertex_count; ++v) {
    adjacency[v].push_back(static_cast<int32_t>(v));
    graph.neighbors.insert(graph.neighbors.end(), adjacency[v].begin(), adjacency[v].end());
    graph.row_ptr.push_back(static_cast<int32_t>(graph.neighbors.size()));
  }
  return graph;
}

History History::zeros(size_t vertex_count, float initial_scale) {
  History h;
  h.last_gradient.assign(vertex_count, Vec3{});
  h.last_update.assign(vertex_count, Vec3{});
  h.log_scale = Vec3(std::log(initial_scale));
  return h;
}

Status NetworkWeights::load(const TensorArchive &archive) {
  const Tensor *width_t = archive.find("config.width");
  const Tensor *depth_t = archive.find("config.depth");
  const Tensor *scale_t = archive.find("config.initial_scale");
  if (width_t == nullptr || depth_t == nullptr || scale_t == nullptr || width_t->i32.size() != 1 ||
      depth_t->i32.size() != 1 || scale_t->f32.size() != 1) {
    return Status::error("weights: missing config.width/config.depth/config.initial_scale");
  }
  width = width_t->i32[0];
  const int depth = depth_t->i32[0];
  initial_scale = scale_t->f32[0];
  if (width <= 0 || width > 4096 || depth < 0 || depth > 64 || !(initial_scale > 0.0F)) {
    return Status::error("weights: config values out of range");
  }
  const int w = width;
  if (Status s = first_error({
          load_linear(archive, "input_encoder.0", LearnedOptimizer::kFeatures, w, encoder0),
          load_linear(archive, "input_encoder.2", w, w, encoder1),
          load_norm(archive, "output_norm", w, output_norm),
          load_linear(archive, "direction_head.0", w, w, direction0),
          load_linear(archive, "direction_head.2", w, 3, direction1),
          load_linear(archive, "scale_head.0", w, w, scale0),
          load_linear(archive, "scale_head.2", w, 3, scale1),
      });
      !s.ok()) {
    return s;
  }
  blocks.resize(static_cast<size_t>(depth));
  for (int b = 0; b < depth; ++b) {
    const std::string p = "blocks." + std::to_string(b);
    GraphBlock &block = blocks[static_cast<size_t>(b)];
    if (Status s = first_error({
            load_norm(archive, p + ".norm1", w, block.norm1),
            load_linear(archive, p + ".projection", w, w, block.projection),
            load_norm(archive, p + ".norm2", w, block.norm2),
            load_linear(archive, p + ".mlp.0", w, 4 * w, block.mlp0),
            load_linear(archive, p + ".mlp.2", 4 * w, w, block.mlp1),
        });
        !s.ok()) {
      return s;
    }
  }
  return {};
}

size_t NetworkWeights::parameter_count() const {
  auto lin = [](const Linear &l) { return l.weight_t.size() + l.bias.size(); };
  auto ln = [](const LayerNorm &n) { return n.gamma.size() + n.beta.size(); };
  size_t total =
      lin(encoder0) + lin(encoder1) + ln(output_norm) + lin(direction0) + lin(direction1) + lin(scale0) + lin(scale1);
  for (const GraphBlock &b : blocks) {
    total += ln(b.norm1) + lin(b.projection) + ln(b.norm2) + lin(b.mlp0) + lin(b.mlp1);
  }
  return total;
}

void LearnedOptimizer::node_features(const std::vector<Vec3> &gradient, const History &history,
                                     const std::vector<uint8_t> &pinned, std::vector<float> &features,
                                     std::vector<Vec3> &raw_gradient) {
  const size_t n = gradient.size();
  raw_gradient.resize(n);
  float peak = 0.0F;
  size_t free_count = 0;
  for (size_t v = 0; v < n; ++v) {
    const bool pin = pinned[v] != 0;
    raw_gradient[v] = pin ? Vec3{} : gradient[v];
    free_count += pin ? 0 : 1;
    for (int k = 0; k < 3; ++k) {
      peak = std::max(peak, std::fabs(raw_gradient[v][k]));
    }
  }
  // free_rms: peak * sqrt(mean((g / peak)^2)) over free entries, computed scale-safely.
  const float divisor = peak > 0.0F ? peak : 1.0F;
  float sum_sq = 0.0F;
  for (size_t v = 0; v < n; ++v) {
    for (int k = 0; k < 3; ++k) {
      const float s = raw_gradient[v][k] / divisor;
      sum_sq += s * s;
    }
  }
  const float count = static_cast<float>(std::max<size_t>(free_count * 3, 1));
  const float mean_sq = std::max(sum_sq / count, kTiny);
  const float rms = std::max(peak * std::sqrt(mean_sq), kTiny);

  Vec3 update_scale;
  for (int k = 0; k < 3; ++k) {
    update_scale[k] = std::max(std::exp(history.log_scale[k]), kTiny);
  }

  features.resize(n * kFeatures);
  for (size_t v = 0; v < n; ++v) {
    const bool pin = pinned[v] != 0;
    float *f = features.data() + v * kFeatures;
    for (int k = 0; k < 3; ++k) {
      f[k] = soft_clip(raw_gradient[v][k] / rms);
      f[3 + k] = soft_clip((pin ? 0.0F : history.last_gradient[v][k]) / rms);
      f[6 + k] = soft_clip((pin ? 0.0F : history.last_update[v][k]) / update_scale[k]);
    }
  }
}

void LearnedOptimizer::forward(const std::vector<Vec3> &gradient, const History &history,
                               const std::vector<uint8_t> &pinned, const MeshGraph &graph, std::vector<Vec3> &update,
                               History &next_history, const Parallel &parallel) {
  const size_t n = gradient.size();
  const int w = weights_.width;
  const auto uw = static_cast<size_t>(w);
  std::vector<Vec3> raw_gradient;
  node_features(gradient, history, pinned, features_, raw_gradient);

  hidden_.resize(n * uw);
  norm_a_.resize(n * uw);
  norm_b_.resize(n * uw);
  direction_.resize(n * 3);
  const bool has_blocks = !weights_.blocks.empty();

  // Stage 1 (per row): encoder Linear -> SiLU -> Linear, then LN1 of the first block.
  parallel.for_range(n, [&](size_t begin, size_t end) {
    std::vector<float> scratch(uw);
    for (size_t r = begin; r < end; ++r) {
      float *h = hidden_.data() + r * uw;
      linear_row(weights_.encoder0, features_.data() + r * kFeatures, scratch.data());
      apply_row(scratch.data(), uw, silu);
      linear_row(weights_.encoder1, scratch.data(), h);
      if (has_blocks) {
        layer_norm_row(weights_.blocks[0].norm1, h, w, norm_a_.data() + r * uw);
      }
    }
  });

  // Graph blocks: x += proj(mean_nbr(LN1(x))); x += MLP(LN2(x)). Neighbour means read norm_a_
  // (complete from the previous stage); the next block's LN1 is written to norm_b_.
  for (size_t b = 0; b < weights_.blocks.size(); ++b) {
    const GraphBlock &block = weights_.blocks[b];
    const GraphBlock *next = b + 1 < weights_.blocks.size() ? &weights_.blocks[b + 1] : nullptr;
    parallel.for_range(n, [&](size_t begin, size_t end) {
      std::vector<float> mean(uw);
      std::vector<float> tmp(uw);
      std::vector<float> wide(4 * uw);
      for (size_t r = begin; r < end; ++r) {
        std::fill(mean.begin(), mean.end(), 0.0F);
        const int32_t first = graph.row_ptr[r];
        const int32_t last = graph.row_ptr[r + 1];
        for (int32_t e = first; e < last; ++e) {
          const float *src = norm_a_.data() + static_cast<size_t>(graph.neighbors[static_cast<size_t>(e)]) * uw;
          for (size_t i = 0; i < uw; ++i) {
            mean[i] += src[i];
          }
        }
        const float inv = last > first ? 1.0F / static_cast<float>(last - first) : 0.0F;
        for (float &m : mean) {
          m *= inv;
        }
        float *h = hidden_.data() + r * uw;
        linear_row(block.projection, mean.data(), tmp.data());
        for (size_t i = 0; i < uw; ++i) {
          h[i] += tmp[i];
        }
        layer_norm_row(block.norm2, h, w, tmp.data());
        linear_row(block.mlp0, tmp.data(), wide.data());
        apply_row(wide.data(), wide.size(), gelu);
        linear_row(block.mlp1, wide.data(), tmp.data());
        for (size_t i = 0; i < uw; ++i) {
          h[i] += tmp[i];
        }
        if (next != nullptr) {
          layer_norm_row(next->norm1, h, w, norm_b_.data() + r * uw);
        }
      }
    });
    std::swap(norm_a_, norm_b_);
  }

  // Output norm -> direction head (per row). norm_b_ receives the normalized hidden state.
  parallel.for_range(n, [&](size_t begin, size_t end) {
    std::vector<float> tmp(uw);
    for (size_t r = begin; r < end; ++r) {
      float *normed = norm_b_.data() + r * uw;
      layer_norm_row(weights_.output_norm, hidden_.data() + r * uw, w, normed);
      linear_row(weights_.direction0, normed, tmp.data());
      apply_row(tmp.data(), uw, silu);
      linear_row(weights_.direction1, tmp.data(), direction_.data() + r * 3);
    }
  });

  // Scale controller on the vertex-mean of the normalized hidden state.
  std::vector<float> pooled(uw, 0.0F);
  for (size_t r = 0; r < n; ++r) {
    const float *normed = norm_b_.data() + r * uw;
    for (size_t i = 0; i < uw; ++i) {
      pooled[i] += normed[i];
    }
  }
  for (float &p : pooled) {
    p /= static_cast<float>(std::max<size_t>(n, 1));
  }
  std::vector<float> scale_hidden(uw);
  linear_row(weights_.scale0, pooled.data(), scale_hidden.data());
  apply_row(scale_hidden.data(), uw, silu);
  std::array<float, 3> controller{};
  linear_row(weights_.scale1, scale_hidden.data(), controller.data());

  Vec3 log_scale;
  Vec3 step;
  for (int k = 0; k < 3; ++k) {
    const float c = 2.0F * std::tanh(controller[static_cast<size_t>(k)] / 2.0F) - 1.0F;
    log_scale[k] = std::max(history.log_scale[k] + c, kMinLogScale);
    step[k] = std::exp(log_scale[k]);
  }

  update.resize(n);
  for (size_t v = 0; v < n; ++v) {
    for (int k = 0; k < 3; ++k) {
      update[v][k] = step[k] * std::tanh(direction_[v * 3 + static_cast<size_t>(k)]);
    }
  }
  next_history.last_gradient = std::move(raw_gradient);
  next_history.last_update = update;
  next_history.log_scale = log_scale;
}

} // namespace nedo
