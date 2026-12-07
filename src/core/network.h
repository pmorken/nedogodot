// CPU implementation of NeDO's LearnedOptimizer (upstream: nedo/nn/network.py).
//
// Per iteration it maps, for every vertex, the 9 features
//   [soft_clip(g / rms), soft_clip(g_prev / rms), soft_clip(u_prev / step_scale)]
// through an encoder MLP, `depth` mean-aggregation graph blocks and two heads:
//   - direction head (per vertex, tanh-bounded) and
//   - scale head (on the vertex-mean of hidden features) that adjusts a global per-axis log step.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "parallel.h"
#include "status.h"
#include "tensor_archive.h"
#include "vec3.h"

namespace nedo {

// Compressed-row adjacency: neighbors of vertex v are neighbors[row_ptr[v] .. row_ptr[v+1]).
// Must include the self-loop, matching upstream Solver (edges both ways + loops).
struct MeshGraph {
  std::vector<int32_t> neighbors;
  std::vector<int32_t> row_ptr;

  [[nodiscard]] size_t vertex_count() const { return row_ptr.empty() ? 0 : row_ptr.size() - 1; }
  // Builds from undirected edges (each listed once); adds both directions and self-loops.
  static MeshGraph from_edges(const std::vector<std::array<int32_t, 2>> &edges, size_t vertex_count);
};

struct History {
  std::vector<Vec3> last_gradient;
  std::vector<Vec3> last_update;
  Vec3 log_scale; // per-axis log step size (global)

  static History zeros(size_t vertex_count, float initial_scale);
};

struct Linear {
  int in = 0;
  int out = 0;
  std::vector<float> weight_t; // transposed: [in][out], row-major
  std::vector<float> bias;     // [out]
};

struct LayerNorm {
  std::vector<float> gamma;
  std::vector<float> beta;
};

struct GraphBlock {
  LayerNorm norm1;
  Linear projection;
  LayerNorm norm2;
  Linear mlp0;
  Linear mlp1;
};

struct NetworkWeights {
  int width = 0;
  float initial_scale = 1e-4F;
  Linear encoder0;
  Linear encoder1;
  std::vector<GraphBlock> blocks;
  LayerNorm output_norm;
  Linear direction0;
  Linear direction1;
  Linear scale0;
  Linear scale1;

  Status load(const TensorArchive &archive);
  [[nodiscard]] size_t parameter_count() const;
};

class LearnedOptimizer {
public:
  static constexpr int kFeatures = 9;

  explicit LearnedOptimizer(const NetworkWeights &weights) : weights_(weights) {}

  // Computes the 9 input features per vertex (row-major [V][9]) and the masked raw gradient.
  static void node_features(const std::vector<Vec3> &gradient, const History &history,
                            const std::vector<uint8_t> &pinned, std::vector<float> &features,
                            std::vector<Vec3> &raw_gradient);

  // One optimizer step: writes per-vertex update and the next history
  // (last_gradient = masked raw gradient, last_update = update, log_scale = adjusted).
  void forward(const std::vector<Vec3> &gradient, const History &history, const std::vector<uint8_t> &pinned,
               const MeshGraph &graph, std::vector<Vec3> &update, History &next_history,
               const Parallel &parallel = Parallel());

private:
  const NetworkWeights &weights_;
  // Scratch buffers reused across calls.
  std::vector<float> features_;
  std::vector<float> hidden_;
  std::vector<float> norm_a_;
  std::vector<float> norm_b_;
  std::vector<float> direction_;
};

} // namespace nedo
