// Double-precision, serial forward pass of the LearnedOptimizer: the reference the GPU network is
// checked against (float CPU and GPU results are both compared to it). Same maths and operation
// order as LearnedOptimizer::forward, with every intermediate in double.
#pragma once

#include <cstdint>
#include <vector>

#include "network.h"
#include "vec3.h"

namespace nedo {

struct NetworkReference {
  std::vector<Vec3d> update;
  Vec3d log_scale;
};

NetworkReference network_forward_reference(const NetworkWeights &weights, const std::vector<Vec3> &gradient,
                                           const History &history, const std::vector<uint8_t> &pinned,
                                           const MeshGraph &graph);

} // namespace nedo
