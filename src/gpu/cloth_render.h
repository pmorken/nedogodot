// Drawing a GPU-simulated cloth without reading it back: render_output writes, for every render
// vertex, the world position and normal of the simulated vertex it is welded to into two RGBA32F
// textures (render vertex r at texel (r % kWidth, r / kWidth)). A material's vertex shader reads
// them by VERTEX_ID (see nedo_cloth_3d's GPU shader). The kernel also records the cloth's world
// bounds for the culling box.
#pragma once

#include <cstdint>
#include <vector>

#include "cloth_buffers.h"
#include "gpu_device.h"

namespace nedo::gpu {

struct RenderTarget {
  static constexpr uint32_t kWidth = 1024;
  static constexpr uint32_t kBoundsWords = 6;

  uint32_t render_count = 0;
  Texture positions;    // xyz = world position
  Texture normals;      // xyz = unit world normal
  Buffer render_to_sim; // int[render_count]
  Buffer bounds;        // uint[6]: order-preserving keys (decode with decode_bounds)

  static RenderTarget create(Device &device, const std::vector<int32_t> &render_to_sim);
};

struct WorldBounds {
  Vec3 lo;
  Vec3 hi;
  bool valid = false; // false before the first render_output
};
WorldBounds decode_bounds(const uint32_t *words);

// Records render_output for positions `x` (vec3[N] of the simulated vertices).
bool render_output(Device &device, Commands &commands, const ClothBuffers &cloth, const Buffer &x, RenderTarget &target,
                   godot::String &error);

} // namespace nedo::gpu
