#include "dat_buffers.h"

namespace nedo::gpu {

namespace {

struct FillPush {
  uint32_t count;
  uint32_t value;
  uint32_t pad[2];
};

struct PreparePush {
  uint32_t vertex_count;
  uint32_t face_count;
  uint32_t edge_count;
  uint32_t pad;
};

struct ClipPush {
  uint32_t count;
  uint32_t kind;
  uint32_t capacity;
  float gamma;
};

struct ApplyPush {
  uint32_t vertex_count;
  float budget_radius;
  float refresh_radius;
  uint32_t refresh_count;
};

} // namespace

DatBuffers DatBuffers::create(Device &device, const ClothModel &model) {
  DatBuffers d;
  d.vertex_count = static_cast<uint32_t>(model.vertex_count());
  const auto vec3_bytes = [](size_t count) { return static_cast<uint32_t>(count * sizeof(Vec3)); };
  d.displacement = Buffer(device, vec3_bytes(model.vertex_count()));
  d.vertex_bounds = Buffer(device, vec3_bytes(2 * model.vertex_count()));
  d.face_bounds = Buffer(device, vec3_bytes(2 * model.faces.size()));
  d.edge_bounds = Buffer(device, vec3_bytes(2 * model.edges.size()));
  d.fractions = Buffer(device, static_cast<uint32_t>(model.vertex_count() * sizeof(uint32_t)));
  d.steps = Buffer(device, static_cast<uint32_t>(model.vertex_count() * sizeof(uint32_t)));
  d.result = Buffer(device, 4 * sizeof(uint32_t));
  return d;
}

DatResult DatBuffers::read_result() const {
  uint32_t values[4] = {};
  result.download(values, sizeof(values));
  DatResult out;
  out.needs_refresh = values[0] != 0;
  out.truncated_vertices = values[1];
  return out;
}

bool dat_project(Device &device, Commands &commands, const ClothBuffers &cloth, const ContactBuffers &contacts,
                 DatBuffers &dat, const DatParams &params, const Buffer &proposed, const Buffer &current,
                 const Buffer &out, godot::String &error, uint32_t refresh_count) {
  const Kernel *fill = device.kernel("fill_uint", error);
  const Kernel *prepare = fill != nullptr ? device.kernel("dat_prepare", error) : nullptr;
  const Kernel *clip = prepare != nullptr ? device.kernel("dat_clip", error) : nullptr;
  const Kernel *apply = clip != nullptr ? device.kernel("dat_apply", error) : nullptr;
  if (apply == nullptr) {
    return false;
  }
  const uint32_t n = dat.vertex_count;
  const FillPush zero{4, 0, {0, 0}};
  commands.dispatch(*fill, {&dat.result}, &zero, sizeof(zero), 4);
  const PreparePush prepare_push{n, cloth.face_count, contacts.edge_count, 0};
  commands.dispatch(*prepare,
                    {&proposed, &current, &cloth.faces, &cloth.edges, &dat.displacement, &dat.vertex_bounds,
                     &dat.face_bounds, &dat.edge_bounds, &dat.fractions},
                    &prepare_push, sizeof(prepare_push), n + cloth.face_count + contacts.edge_count);
  commands.barrier();

  const ClipPush vt{n, 0, contacts.vt_capacity, params.gamma};
  const ClipPush ee{contacts.edge_count, 1, contacts.ee_capacity, params.gamma};
  commands.dispatch(*clip,
                    {&current, &dat.displacement, &cloth.faces, &cloth.edges, &dat.vertex_bounds, &dat.face_bounds,
                     &contacts.vt_offsets, &contacts.vt_faces, &dat.fractions, &contacts.vt_owner},
                    &vt, sizeof(vt), contacts.vt_capacity); // one thread per pair of capacity
  commands.dispatch(*clip,
                    {&current, &dat.displacement, &cloth.faces, &cloth.edges, &dat.edge_bounds, &dat.edge_bounds,
                     &contacts.ee_offsets, &contacts.ee_others, &dat.fractions, &contacts.ee_owner},
                    &ee, sizeof(ee), contacts.ee_capacity);
  commands.barrier();

  const float radius = params.budget_radius();
  const ApplyPush apply_push{n, radius, radius * (1.0F - 1e-6F), refresh_count};
  commands.dispatch(*apply,
                    {&current, &dat.displacement, &dat.fractions, &contacts.reference, &out, &dat.result,
                     &contacts.status, &dat.steps},
                    &apply_push, sizeof(apply_push), n);
  return true;
}

} // namespace nedo::gpu
