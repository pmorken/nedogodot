// GPU copies of the static per-body data the kernels read: topology, rest shape, masses and the
// gradient gather index. Built once per model; rebuilt when topology or material changes. Volumetric
// models (soft bodies) add their tets; their faces are the boundary, with no stretching.
#pragma once

#include <vector>

#include "cloth_energy.h"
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

// The triangle meshes of mesh colliders, packed for body_planes.glsl (collider_mesh.glsl): per mesh
// its BVH nodes (2 vec4: lo.xyz + index bits, hi.xyz + count bits), then its faces in leaf order
// (10 vec4: corners a, b, c, face normal, three edge normals, three vertex normals).
struct MeshPool {
  std::vector<float> data;                  // vec4s
  std::vector<const ColliderMesh *> meshes; // distinct, in order of first use
  std::vector<uint32_t> node_offsets;       // vec4 index of each mesh's first node
  std::vector<uint32_t> face_offsets;       // vec4 index of each mesh's first face

  static MeshPool build(const std::vector<Collider> &colliders);
  // Whether `colliders` use exactly the meshes packed here (the data can be reused).
  [[nodiscard]] bool matches(const std::vector<Collider> &colliders) const;
};

// Collider layout read by body_planes.glsl (NEDO_COLLIDER_VEC4S vec4 per collider). Mesh colliders
// need the pool their mesh is packed in.
constexpr size_t kColliderFloats = 44;
std::vector<float> pack_colliders(const std::vector<Collider> &colliders, const MeshPool *pool = nullptr);

// Attachment springs as cloth_gradient.glsl reads them: one entry per attached vertex (springs on
// the same vertex merged: k = sum k_a, target = sum k_a t_a / k, which gives the same gradient),
// `vertices` in first-seen order and `data` a vec4 (target, k) per vertex. `slot_scratch` has one
// entry per model vertex, all -1; it is left that way.
void pack_attachments(const Attachments &springs, std::vector<int32_t> &slot_scratch, std::vector<int32_t> &vertices,
                      std::vector<float> &data);

} // namespace nedo::gpu
