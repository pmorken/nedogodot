#include "cloth_render.h"

#include <algorithm>
#include <array>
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
  uint32_t flip;
};

struct CountPush {
  uint32_t count;
  uint32_t width;
  uint32_t pad[2];
};

template <typename T, size_t K> std::vector<T> flatten(const std::vector<std::array<T, K>> &rows) {
  std::vector<T> out;
  out.reserve(rows.size() * K);
  for (const auto &row : rows) {
    out.insert(out.end(), row.begin(), row.end());
  }
  return out;
}

void create_images(Device &device, RenderTarget &t) {
  const uint32_t height = std::max<uint32_t>((t.render_count + RenderTarget::kWidth - 1) / RenderTarget::kWidth, 1);
  t.positions = Texture(device, RenderTarget::kWidth, height);
  t.normals = Texture(device, RenderTarget::kWidth, height);
  const uint32_t unset[RenderTarget::kBoundsWords] = {~0U, ~0U, ~0U, ~0U, ~0U, ~0U};
  t.bounds = Buffer(device, sizeof(unset), unset);
}

float decode_key(uint32_t key) {
  const uint32_t bits = (key & 0x80000000U) != 0 ? key & 0x7FFFFFFFU : ~key;
  float value = 0.0F;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

} // namespace

RenderTarget RenderTarget::create(Device &device, const std::vector<int32_t> &render_to_sim, bool faces_clockwise) {
  RenderTarget t;
  t.render_count = static_cast<uint32_t>(render_to_sim.size());
  t.flip_normals = !faces_clockwise;
  create_images(device, t);
  t.render_to_sim = Buffer::from_ints(device, render_to_sim);
  return t;
}

RenderTarget RenderTarget::create_skinned(Device &device, const ClothModel &model, const TetEmbedding &embedding,
                                          const std::vector<Vec3> &rest_normals) {
  RenderTarget t;
  t.skinned = true;
  t.render_count = static_cast<uint32_t>(embedding.vertices.size());
  t.vertex_count = static_cast<uint32_t>(model.vertex_count());
  create_images(device, t);
  t.corners = Buffer::from_ints(device, flatten(embedding.vertices));
  t.weights = Buffer::from_floats(device, flatten(embedding.weights));
  std::vector<Vec3> normals = rest_normals;
  normals.resize(embedding.vertices.size(), Vec3{0, 1, 0});
  t.rest_normals = Buffer::from_vec3(device, normals);
  t.tet_volume = Buffer::from_floats(device, model.tet_volume);
  // Incident tets per vertex, ascending (counting sort over the tets in order).
  std::vector<int32_t> offsets(model.vertex_count() + 1, 0);
  for (const auto &tet : model.tets) {
    for (const int32_t v : tet) {
      ++offsets[static_cast<size_t>(v) + 1];
    }
  }
  for (size_t v = 0; v < model.vertex_count(); ++v) {
    offsets[v + 1] += offsets[v];
  }
  std::vector<int32_t> cursor(offsets.begin(), offsets.end() - 1);
  std::vector<int32_t> tets(4 * model.tets.size());
  for (size_t i = 0; i < model.tets.size(); ++i) {
    for (const int32_t v : model.tets[i]) {
      tets[static_cast<size_t>(cursor[static_cast<size_t>(v)]++)] = static_cast<int32_t>(i);
    }
  }
  t.vertex_tet_offsets = Buffer::from_ints(device, offsets);
  t.vertex_tets = Buffer::from_ints(device, tets);
  t.vertex_deformation = Buffer(device, static_cast<uint32_t>(9 * model.vertex_count() * sizeof(float)));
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
  const Kernel *kernel = nullptr;
  const Kernel *deformation = nullptr;
  if (fill != nullptr && target.skinned) {
    deformation = device.kernel("tet_deformation", error);
    kernel = deformation != nullptr ? device.kernel("skin_output", error) : nullptr;
  } else if (fill != nullptr) {
    kernel = device.kernel("render_output", error);
  }
  if (kernel == nullptr) {
    return false;
  }
  const FillPush reset{RenderTarget::kBoundsWords, ~0U, {0, 0}};
  commands.dispatch(*fill, {&target.bounds}, &reset, sizeof(reset), RenderTarget::kBoundsWords);
  if (target.skinned) {
    const CountPush deformation_push{target.vertex_count, 0, {0, 0}};
    commands.dispatch(*deformation,
                      {&x, &cloth.tets, &cloth.tet_dm_inverse, &target.tet_volume, &target.vertex_tet_offsets,
                       &target.vertex_tets, &target.vertex_deformation},
                      &deformation_push, sizeof(deformation_push), target.vertex_count);
    commands.barrier();
    const CountPush push{target.render_count, RenderTarget::kWidth, {0, 0}};
    commands.dispatch_images(
        *kernel,
        {&x, &target.corners, &target.weights, &target.rest_normals, &target.vertex_deformation, &target.bounds},
        {&target.positions, &target.normals}, &push, sizeof(push), target.render_count);
    return true;
  }
  commands.barrier();
  const RenderPush push{target.render_count, RenderTarget::kWidth, 3 * cloth.face_count, target.flip_normals ? 1U : 0U};
  commands.dispatch_images(
      *kernel, {&x, &target.render_to_sim, &cloth.gather_offsets, &cloth.gather_slots, &cloth.faces, &target.bounds},
      {&target.positions, &target.normals}, &push, sizeof(push), target.render_count);
  return true;
}

} // namespace nedo::gpu
