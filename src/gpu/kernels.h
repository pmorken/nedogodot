// Typed launchers for the compute kernels in src/gpu/shaders. Each mirrors a CPU reference in
// src/core and takes the same parameters; push constant structs match the shaders' blocks.
#pragma once

#include <cstdint>

#include "cloth_buffers.h"
#include "cloth_energy.h"
#include "contact_buffers.h"
#include "gpu_device.h"
#include "predict.h"
#include "ray_pick.h"

namespace nedo::gpu {

struct PredictBuffers {
  const Buffer *positions = nullptr;         // vec3[n]
  const Buffer *velocity = nullptr;          // vec3[n]
  const Buffer *previous_velocity = nullptr; // vec3[n]
  const Buffer *pin_slot = nullptr;          // int[n]: index into pin_targets, or -1
  const Buffer *pin_targets = nullptr;       // vec3[pins]
  const Buffer *inertial = nullptr;          // out vec3[n]
  const Buffer *target = nullptr;            // out vec3[n] (== inertial unless has_separate_target)
};

// GPU nedo::predict. Returns false with `error` set if the kernel is unavailable.
bool predict(Device &device, Commands &commands, const PredictParams &params, uint32_t vertex_count,
             const PredictBuffers &buffers, godot::String &error);

// Per-(vertex, collider) contact planes, entry vertex * shapes + collider (nedo::BodyPlanes layout).
struct BodyPlaneBuffers {
  uint32_t shapes = 0;                  // colliders; 0 means no body contact
  const Buffer *points = nullptr;       // vec3[N * shapes]
  const Buffer *displacement = nullptr; // vec3[N * shapes]
  const Buffer *normals = nullptr;      // vec3[N * shapes]
};

// GPU nedo::build_body_planes. `colliders` holds pack_colliders() data for `planes.shapes` colliders;
// `mesh_data` the MeshPool data of their mesh colliders (null when there are none).
bool body_planes(Device &device, Commands &commands, uint32_t vertex_count, const Buffer &positions,
                 const Buffer &colliders, const BodyPlaneBuffers &planes, godot::String &error,
                 const Buffer *mesh_data = nullptr);

struct GradientInputs {
  const Buffer *x = nullptr;                // vec3[N], the point to evaluate at
  const Buffer *inertial = nullptr;         // vec3[N]
  const Buffer *current = nullptr;          // vec3[N], start-of-step positions (friction lag)
  BodyPlaneBuffers body;                    // shapes == 0: no body contact
  const ContactBuffers *contacts = nullptr; // cloth self-contact pairs (null: none)
  // The faces / edges the pairs index when they differ from the cloth's (collider triangles in DAT:
  // the contact mesh); null: the cloth's.
  const ClothBuffers *contact_mesh = nullptr;
  // Attachment springs (pack_attachments): null for none.
  const Buffer *attach_slot = nullptr; // int[N]: index into attach_data, or -1
  const Buffer *attach_data = nullptr; // 2 vec4 per attached vertex: target, stiffness; reach, 0, 0, 0
};

// GPU nedo::cloth_gradient: dispatches stretching, bending, tets and stitches into the element slots and (with
// contacts) the self-contact forces into the contact slots, a barrier, then the per-vertex sum into
// `gradient` (vec3[N]). The caller adds a barrier before reading `gradient` in a later dispatch.
bool cloth_gradient(Device &device, Commands &commands, const ClothBuffers &cloth, const PhysicsParams &params,
                    const GradientInputs &inputs, const Buffer &gradient, godot::String &error);

// GPU nedo::ray_pick over one body: `faces` (int[3 * face_count]) index `positions` directly;
// the body's vertices are [vertex_offset, vertex_offset + vertex_count). Writes `result`
// (pick_result_words(capacity) words); read it with decode_pick. Unlike the CPU, past `capacity`
// the vertices kept are arbitrary ones, not the nearest.
constexpr uint32_t kPickHeaderWords = 4;
constexpr uint32_t pick_result_words(uint32_t capacity) { return kPickHeaderWords + 4 * capacity; }
bool ray_pick(Device &device, Commands &commands, const Buffer &positions, const Buffer &faces, uint32_t face_count,
              uint32_t vertex_offset, uint32_t vertex_count, const Vec3 &origin, const Vec3 &direction, float radius,
              const Buffer &result, uint32_t capacity, godot::String &error);
// Decodes a ray_pick result (vertices sorted by index, relative to vertex_offset).
PickResult decode_pick(const uint32_t *words, size_t word_count, const Vec3 &origin, const Vec3 &direction);

} // namespace nedo::gpu
