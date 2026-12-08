// GPU copies of the static per-cloth data the kernels read: topology, rest shape, masses and the
// gradient gather index. Built once per cloth model; rebuilt when topology or material changes.
#pragma once

#include <vector>

#include "cloth_model.h"
#include "colliders.h"
#include "gpu_device.h"
#include "gradient_gather.h"

namespace nedo::gpu {

struct ClothBuffers {
  uint32_t vertex_count = 0;
  uint32_t face_count = 0;
  uint32_t hinge_count = 0;
  uint32_t face_slots = 0;    // first hinge slot
  float mu = 0.0F;            // material.tri_ke
  float bulk = 0.0F;          // tri_ka + tri_ke
  float slope = 0.0F;         // C^1 extension slope
  float friction = 0.0F;      // body friction coefficient
  float self_friction = 0.0F; // cloth-cloth friction coefficient

  Buffer faces;          // int[3F]
  Buffer edges;          // int[2E]
  Buffer dm_inverse;     // vec4[F]
  Buffer face_area;      // float[F]
  Buffer hinges;         // ivec4[H]
  Buffer bending_weight; // float[H]
  Buffer vertex_mass;    // float[N]
  Buffer gather_offsets; // int[N + 1]
  Buffer gather_slots;   // int[3F + 4H]
  Buffer element_slots;  // vec3[3F + 4H], scratch written by the stretching / bending kernels

  static ClothBuffers upload(Device &device, const ClothModel &model);
};

// Collider layout read by body_planes.glsl (NEDO_COLLIDER_VEC4S vec4 per collider).
constexpr size_t kColliderFloats = 44;
std::vector<float> pack_colliders(const std::vector<Collider> &colliders);

} // namespace nedo::gpu
