// Typed launchers for the compute kernels in src/gpu/shaders. Each mirrors a CPU reference in
// src/core and takes the same parameters; push constant structs match the shaders' blocks.
#pragma once

#include <cstdint>

#include "gpu_device.h"
#include "predict.h"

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

} // namespace nedo::gpu
