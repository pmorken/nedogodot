#include "cloth_render.h"

#include <cstring>

namespace nedo::gpu {

namespace {

struct FillPush {
  uint32_t count;
  uint32_t value;
  uint32_t pad[2];
};

struct RenderPush {
  uint32_t render_count;
  uint32_t width;
  uint32_t face_slots;
  uint32_t pad;
};

float decode_key(uint32_t key) {
  const uint32_t bits = (key & 0x80000000U) != 0 ? key & 0x7FFFFFFFU : ~key;
  float value = 0.0F;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

} // namespace

RenderTarget RenderTarget::create(Device &device, const std::vector<int32_t> &render_to_sim) {
  RenderTarget t;
  t.render_count = static_cast<uint32_t>(render_to_sim.size());
  const uint32_t height = (t.render_count + kWidth - 1) / kWidth;
  t.positions = Texture(device, kWidth, height);
  t.normals = Texture(device, kWidth, height);
  t.render_to_sim = Buffer::from_ints(device, render_to_sim);
  const uint32_t unset[kBoundsWords] = {~0U, ~0U, ~0U, ~0U, ~0U, ~0U};
  t.bounds = Buffer(device, sizeof(unset), unset);
  return t;
}

WorldBounds decode_bounds(const uint32_t *words) {
  WorldBounds b;
  if (words[0] == ~0U) {
    return b;
  }
  b.lo = Vec3{decode_key(words[0]), decode_key(words[1]), decode_key(words[2])};
  b.hi = Vec3{decode_key(~words[3]), decode_key(~words[4]), decode_key(~words[5])};
  b.valid = true;
  return b;
}

bool render_output(Device &device, Commands &commands, const ClothBuffers &cloth, const Buffer &x, RenderTarget &target,
                   godot::String &error) {
  const Kernel *fill = device.kernel("fill_uint", error);
  const Kernel *kernel = fill != nullptr ? device.kernel("render_output", error) : nullptr;
  if (kernel == nullptr) {
    return false;
  }
  const FillPush reset{RenderTarget::kBoundsWords, ~0U, {0, 0}};
  commands.dispatch(*fill, {&target.bounds}, &reset, sizeof(reset), RenderTarget::kBoundsWords);
  commands.barrier();
  const RenderPush push{target.render_count, RenderTarget::kWidth, 3 * cloth.face_count, 0};
  commands.dispatch_images(
      *kernel, {&x, &target.render_to_sim, &cloth.gather_offsets, &cloth.gather_slots, &cloth.faces, &target.bounds},
      {&target.positions, &target.normals}, &push, sizeof(push), target.render_count);
  return true;
}

} // namespace nedo::gpu
