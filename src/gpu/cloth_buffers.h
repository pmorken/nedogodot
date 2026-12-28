// GPU copies of the static per-body data the kernels read: topology, rest shape, masses and the
// gradient gather index. Built once per model; rebuilt when topology or material changes. Volumetric
// models (soft bodies) add their tets; their faces are the boundary, with no stretching.
#pragma once

#include <cstdint>
#include <memory>
#include <utility>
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
  uint32_t stitch_count = 0;
  uint32_t stitch_slots = 0;        // first stitch slot
  bool has_dampers = false;         // material damping (DamperGather non-empty)
  bool has_contact_damping = false; // any vertex's ClothModel::contact_damping above 0
  float tet_mu = 0.0F;              // Lame parameters (Stable Neo-Hookean)
  float tet_lambda = 0.0F;
  float mu = 0.0F;            // material.tri_ke
  float bulk = 0.0F;          // tri_ka + tri_ke
  float slope = 0.0F;         // C^1 extension slope
  float friction = 0.0F;      // body friction coefficient
  float self_friction = 0.0F; // cloth-cloth friction coefficient

  Buffer faces;           // int[3F]
  Buffer edges;           // int[2E]
  Buffer dm_inverse;      // vec4[F]
  Buffer face_area;       // float[F]
  Buffer hinges;          // ivec4[H]
  Buffer bending_weight;  // float[H]
  Buffer vertex_mass;     // float[N]
  Buffer gather_offsets;  // int[N + 1]
  Buffer gather_slots;    // int[3F + 4H + 4T + 3S]
  Buffer element_slots;   // vec3[3F + 4H + 4T + 3S], scratch written by the element kernels
  Buffer tets;            // ivec4[T]
  Buffer tet_dm_inverse;  // float[9T], row-major
  Buffer tet_weight;      // float[T]: rest volume times stiffness scale
  Buffer stitches;        // ivec4[S]: i, j, k, 0
  Buffer stitch_data;     // vec2[S]: ratio, stiffness
  Buffer damper_offsets;  // int[N + 1] (DamperGather; empty when undamped)
  Buffer damper_entries;  // ivec2[2D]: neighbour, bits of the edge's coefficient
  Buffer contact_damping; // float[N] (ClothModel::contact_damping; empty when undamped)

  static ClothBuffers upload(Device &device, const ClothModel &model);
};

// The triangle meshes of mesh colliders, packed for body_planes.glsl (collider_mesh.glsl): per mesh
// its BVH nodes (2 vec4: lo.xyz + index bits, hi.xyz + count bits), then its faces in leaf order
// (10 vec4: corners a, b, c, face normal, three edge normals, three vertex normals).
//
// Deforming meshes (Collider::motion) come after the rigid ones, one entry per collider (two
// colliders may deform the same mesh differently), each:
//   header   2 vec4 of int bits: node base, face base, vertex base, vertex count;
//            edge-offset, edge-face, vertex-offset and vertex-corner bases (int indices, below)
//   nodes    2 vec4 per node as above, bounds from MeshMotion (refreshed every tick)
//   vertices `from` then `to`, 1 vec4 each (refreshed every tick)
//   faces    2 vec4 of int bits per face: its corners, its edges (ColliderMesh::face_edges)
//   topology ColliderMesh's edge and vertex lists as ints, 4 per vec4 (int index i is component
//            i % 4 of vec4 i / 4)
// Only the nodes and vertices change from tick to tick (update_motions).
struct MeshPool {
  std::vector<float> data;                  // vec4s
  std::vector<const ColliderMesh *> meshes; // distinct rigid meshes, in order of first use
  std::vector<uint32_t> node_offsets;       // vec4 index of each rigid mesh's first node
  std::vector<uint32_t> face_offsets;       // vec4 index of each rigid mesh's first face
  struct Moving {
    // Held, not only compared: a freed mesh or motion could otherwise come back at the same address
    // with other contents (a skinned collider renews its motion every tick, its mesh on a rebuild).
    std::shared_ptr<const ColliderMesh> mesh;
    std::shared_ptr<const MeshMotion> motion; // the one packed
    uint64_t key = 0;                         // MeshMotion::key
    uint32_t header = 0;                      // vec4 index of the entry's header
    uint32_t dynamic_begin = 0;               // vec4 range refreshed every tick: nodes and vertices
    uint32_t dynamic_end = 0;
  };
  std::vector<Moving> moving; // deforming mesh colliders, in order of first use

  static MeshPool build(const std::vector<Collider> &colliders);
  // Whether `colliders` use exactly the meshes packed here (the data can be reused), deforming
  // ones matched by key and mesh: their motion may differ (update_motions refreshes it).
  [[nodiscard]] bool matches(const std::vector<Collider> &colliders) const;
  // Repacks the nodes and vertices of every deforming entry whose motion changed, appending each
  // changed vec4 range [begin, end) to `ranges`. Requires matches(colliders).
  void update_motions(const std::vector<Collider> &colliders, std::vector<std::pair<uint32_t, uint32_t>> &ranges);
  // The header of `collider`'s deforming entry (vec4 index), or -1.
  [[nodiscard]] int64_t moving_header(const Collider &collider) const;
};

// Collider layout read by body_planes.glsl (NEDO_COLLIDER_VEC4S vec4 per collider). Mesh colliders
// need the pool their mesh is packed in.
constexpr size_t kColliderFloats = 48;
std::vector<float> pack_colliders(const std::vector<Collider> &colliders, const MeshPool *pool = nullptr);

// Attachment springs as cloth_gradient.glsl reads them: one entry per attached vertex (springs on
// the same vertex merged: k = sum k_a, target = sum k_a t_a / k, which gives the same gradient),
// `vertices` in first-seen order and `data` a vec4 (target, k) per vertex. `slot_scratch` has one
// entry per model vertex, all -1; it is left that way.
// (2 vec4 per attached vertex: target and stiffness, then the merged spring's reach and 3 zeros.)
void pack_attachments(const Attachments &springs, std::vector<int32_t> &slot_scratch, std::vector<int32_t> &vertices,
                      std::vector<float> &data);

} // namespace nedo::gpu
