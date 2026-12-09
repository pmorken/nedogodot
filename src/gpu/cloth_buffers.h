// GPU copies of the static per-body data the kernels read: topology, rest shape, masses and the
// gradient gather index. Built once per model; rebuilt when topology or material changes. Volumetric
// models (soft bodies) add their tets; their faces are the boundary, with no stretching.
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
  uint32_t stretch_count = 0; // faces with stretching: face_count for cloth, 0 for volumetric models
  uint32_t face_slots = 0;    // first hinge slot
  uint32_t tet_count = 0;
  uint32_t tet_slots = 0; // first tet slot
  float tet_mu = 0.0F;    // Lame parameters (Stable Neo-Hookean)
  float tet_lambda = 0.0F;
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
  Buffer gather_slots;   // int[3F + 4H + 4T]
  Buffer element_slots;  // vec3[3F + 4H + 4T], scratch written by the stretching / bending / tet kernels
  Buffer tets;           // ivec4[T]
  Buffer tet_dm_inverse; // float[9T], row-major
  Buffer tet_weight;     // float[T]: rest volume times stiffness scale

  static ClothBuffers upload(Device &device, const ClothModel &model);
};

// Collider layout read by body_planes.glsl (NEDO_COLLIDER_VEC4S vec4 per collider).
constexpr size_t kColliderFloats = 44;
std::vector<float> pack_colliders(const std::vector<Collider> &colliders);

} // namespace nedo::gpu
