#include "network_reference.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace nedo {

namespace {

constexpr double kLayerNormEps = 1e-5;
constexpr double kMinLogScale = -20.0;
constexpr double kTiny = std::numeric_limits<float>::min(); // the float path's clamp, kept as-is

double soft_clip(double v) { return 10.0 * std::tanh(v / 10.0); }
double silu(double v) { return v / (1.0 + std::exp(-v)); }
double gelu(double v) { return 0.5 * v * (1.0 + std::erf(v * 0.70710678118654752)); }

std::vector<double> linear(const Linear &layer, const std::vector<double> &x) {
  std::vector<double> y(layer.bias.begin(), layer.bias.end());
  const auto n_out = static_cast<size_t>(layer.out);
  for (size_t i = 0; i < static_cast<size_t>(layer.in); ++i) {
    for (size_t o = 0; o < n_out; ++o) {
      y[o] += x[i] * static_cast<double>(layer.weight_t[i * n_out + o]);
    }
  }
  return y;
}

std::vector<double> layer_norm(const LayerNorm &norm, const std::vector<double> &x) {
  const auto width = static_cast<double>(x.size());
  double mean = 0.0;
  for (const double v : x) {
    mean += v;
  }
  mean /= width;
  double var = 0.0;
  for (const double v : x) {
    var += (v - mean) * (v - mean);
  }
  var /= width;
  const double inv = 1.0 / std::sqrt(var + kLayerNormEps);
  std::vector<double> y(x.size());
  for (size_t i = 0; i < x.size(); ++i) {
    y[i] = (x[i] - mean) * inv * static_cast<double>(norm.gamma[i]) + static_cast<double>(norm.beta[i]);
  }
  return y;
}

template <typename F> std::vector<double> map(std::vector<double> v, F fn) {
  for (double &x : v) {
    x = fn(x);
  }
  return v;
}

} // namespace

NetworkReference network_forward_reference(const NetworkWeights &weights, const std::vector<Vec3> &gradient,
                                           const History &history, const std::vector<uint8_t> &pinned,
                                           const MeshGraph &graph) {
  const size_t n = gradient.size();
  const auto w = static_cast<size_t>(weights.width);

  // Features (as LearnedOptimizer::node_features).
  double peak = 0.0;
  size_t free_count = 0;
  std::vector<Vec3d> raw(n);
  for (size_t v = 0; v < n; ++v) {
    const bool pin = pinned[v] != 0;
    raw[v] = pin ? Vec3d{} : Vec3d(gradient[v]);
    free_count += pin ? 0 : 1;
    peak = std::max({peak, std::fabs(raw[v].x), std::fabs(raw[v].y), std::fabs(raw[v].z)});
  }
  const double divisor = peak > 0.0 ? peak : 1.0;
  double sum_sq = 0.0;
  for (const Vec3d &g : raw) {
    sum_sq += dot(g / divisor, g / divisor);
  }
  const double count = static_cast<double>(std::max<size_t>(free_count * 3, 1));
  const double rms = std::max(peak * std::sqrt(std::max(sum_sq / count, kTiny)), kTiny);
  std::array<double, 3> update_scale{};
  for (int k = 0; k < 3; ++k) {
    update_scale[static_cast<size_t>(k)] = std::max(std::exp(static_cast<double>(history.log_scale[k])), kTiny);
  }

  // Encoder and the first block's LN1.
  std::vector<std::vector<double>> hidden(n);
  std::vector<std::vector<double>> normed(n);
  for (size_t v = 0; v < n; ++v) {
    const bool pin = pinned[v] != 0;
    std::vector<double> f(LearnedOptimizer::kFeatures);
    for (int k = 0; k < 3; ++k) {
      const auto uk = static_cast<size_t>(k);
      f[uk] = soft_clip(raw[v][k] / rms);
      f[3 + uk] = soft_clip((pin ? 0.0 : static_cast<double>(history.last_gradient[v][k])) / rms);
      f[6 + uk] = soft_clip((pin ? 0.0 : static_cast<double>(history.last_update[v][k])) / update_scale[uk]);
    }
    hidden[v] = linear(weights.encoder1, map(linear(weights.encoder0, f), silu));
    if (!weights.blocks.empty()) {
      normed[v] = layer_norm(weights.blocks[0].norm1, hidden[v]);
    }
  }

  // Graph blocks.
  for (size_t b = 0; b < weights.blocks.size(); ++b) {
    const GraphBlock &block = weights.blocks[b];
    const GraphBlock *next = b + 1 < weights.blocks.size() ? &weights.blocks[b + 1] : nullptr;
    std::vector<std::vector<double>> next_normed(n);
    for (size_t v = 0; v < n; ++v) {
      std::vector<double> mean(w, 0.0);
      const int32_t first = graph.row_ptr[v];
      const int32_t last = graph.row_ptr[v + 1];
      for (int32_t e = first; e < last; ++e) {
        const std::vector<double> &src = normed[static_cast<size_t>(graph.neighbors[static_cast<size_t>(e)])];
        for (size_t i = 0; i < w; ++i) {
          mean[i] += src[i];
        }
      }
      const double inv = last > first ? 1.0 / static_cast<double>(last - first) : 0.0;
      for (double &m : mean) {
        m *= inv;
      }
      std::vector<double> &h = hidden[v];
      const std::vector<double> projected = linear(block.projection, mean);
      for (size_t i = 0; i < w; ++i) {
        h[i] += projected[i];
      }
      const std::vector<double> mlp = linear(block.mlp1, map(linear(block.mlp0, layer_norm(block.norm2, h)), gelu));
      for (size_t i = 0; i < w; ++i) {
        h[i] += mlp[i];
      }
      if (next != nullptr) {
        next_normed[v] = layer_norm(next->norm1, h);
      }
    }
    normed.swap(next_normed);
  }

  // Direction head and the pooled scale controller.
  std::vector<double> pooled(w, 0.0);
  std::vector<std::array<double, 3>> direction(n);
  for (size_t v = 0; v < n; ++v) {
    const std::vector<double> out = layer_norm(weights.output_norm, hidden[v]);
    for (size_t i = 0; i < w; ++i) {
      pooled[i] += out[i];
    }
    const std::vector<double> d = linear(weights.direction1, map(linear(weights.direction0, out), silu));
    direction[v] = {d[0], d[1], d[2]};
  }
  for (double &p : pooled) {
    p /= static_cast<double>(std::max<size_t>(n, 1));
  }
  const std::vector<double> controller = linear(weights.scale1, map(linear(weights.scale0, pooled), silu));

  NetworkReference out;
  Vec3d step;
  for (int k = 0; k < 3; ++k) {
    const double c = 2.0 * std::tanh(controller[static_cast<size_t>(k)] / 2.0) - 1.0;
    out.log_scale[k] = std::max(static_cast<double>(history.log_scale[k]) + c, kMinLogScale);
    step[k] = std::exp(out.log_scale[k]);
  }
  out.update.resize(n);
  for (size_t v = 0; v < n; ++v) {
    for (int k = 0; k < 3; ++k) {
      out.update[v][k] = step[k] * std::tanh(direction[v][static_cast<size_t>(k)]);
    }
  }
  return out;
}

} // namespace nedo
