#include "kernels.h"

namespace nedo::gpu {

namespace {

struct PredictPush {
  uint32_t vertex_count;
  float dt;
  float velocity_scale;
  float gravity_step;
  int32_t initialization;
  uint32_t pad[3];
};
static_assert(sizeof(PredictPush) % 16 == 0, "push constants must be padded to 16 bytes");

} // namespace

bool predict(Device &device, Commands &commands, const PredictParams &params, uint32_t vertex_count,
             const PredictBuffers &buffers, godot::String &error) {
  const Kernel *kernel = device.kernel("predict", error);
  if (kernel == nullptr) {
    return false;
  }
  const PredictPush push{
      vertex_count, params.dt, params.velocity_scale, params.gravity_step, static_cast<int32_t>(params.initialization),
      {0, 0, 0}};
  commands.dispatch(*kernel,
                    {buffers.positions, buffers.velocity, buffers.previous_velocity, buffers.pin_slot,
                     buffers.pin_targets, buffers.inertial, buffers.target},
                    &push, sizeof(push), vertex_count);
  return true;
}

} // namespace nedo::gpu
