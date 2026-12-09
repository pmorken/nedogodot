// Drawing a GPU-simulated body without reading it back: render_output writes, for every render
// vertex, its world position and normal into two RGBA32F textures (render vertex r at texel
// (r % kWidth, r / kWidth)). A material's vertex shader reads them by VERTEX_ID (see the GPU shader
// in gpu_cloth_backend). The kernels also record the body's world bounds for the culling box.
//
// Two kinds of render vertex: welded to one simulated vertex (cloth, a soft body's surface; the
// normal is the area-weighted face normal there), or embedded in a tet (a soft body's embedded
// mesh, nedo::TetEmbedding; the normal is its rest normal turned by the local deformation
// gradient, as nedo::skin_points does).
#pragma once

#include <cstdint>
#include <vector>

#include "cloth_buffers.h"
#include "gpu_device.h"
#include "tet_embedding.h"

namespace nedo::gpu {

struct RenderTarget {
  static constexpr uint32_t kWidth = 1024;
  static constexpr uint32_t kBoundsWords = 6;

  uint32_t render_count = 0;
  bool flip_normals = false; // welded: faces wound counter-clockwise seen from outside
  bool skinned = false;      // embedded render vertices
  Texture positions;         // xyz = world position
  Texture normals;           // xyz = unit world normal
  Buffer render_to_sim;      // welded: int[render_count]
  Buffer bounds;             // uint[6]: order-preserving keys (decode with decode_bounds)

  // Embedded (skinned) render vertices.
  uint32_t vertex_count = 0; // simulated vertices
  Buffer corners;            // ivec4[render_count]: the tet corners of each render vertex
  Buffer weights;            // vec4[render_count]
  Buffer rest_normals;       // vec3[render_count], world rest frame
  Buffer tet_volume;         // float[T]
  Buffer vertex_tet_offsets; // int[N + 1]: incident tets of each simulated vertex, ascending
  Buffer vertex_tets;        // int[4T]
  Buffer vertex_deformation; // float[9N]: mean deformation gradient (columns) per simulated vertex

  // Render vertices welded to simulated vertices. `faces_clockwise`: the model's faces are wound
  // clockwise seen from the front (Godot's convention; cloth) rather than counter-clockwise seen
  // from outside (tet boundaries).
  static RenderTarget create(Device &device, const std::vector<int32_t> &render_to_sim, bool faces_clockwise = true);
  // Render vertices embedded in the tets of `model` (rest normals in the model's world rest frame;
  // missing normals point up).
  static RenderTarget create_skinned(Device &device, const ClothModel &model, const TetEmbedding &embedding,
                                     const std::vector<Vec3> &rest_normals);
};

struct WorldBounds {
  Vec3 lo;
  Vec3 hi;
  bool valid = false; // false before the first render_output
};
WorldBounds decode_bounds(const uint32_t *words);

// Records render_output (or, for a skinned target, tet_deformation and skin_output) for positions
// `x` (vec3[N] of the simulated vertices).
bool render_output(Device &device, Commands &commands, const ClothBuffers &cloth, const Buffer &x, RenderTarget &target,
                   godot::String &error);

} // namespace nedo::gpu
