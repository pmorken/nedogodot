#include "kernels.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <utility>
#include <vector>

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

struct CountPush {
  uint32_t count;
  uint32_t extra;
  uint32_t pad[2];
};

struct StretchingPush {
  uint32_t face_count;
  float mu;
  float bulk;
  float slope;
};

struct TetPush {
  uint32_t tet_count;
  uint32_t tet_slots;
  float mu;
  float lambda;
};
static_assert(sizeof(TetPush) == 16, "must match tet_elasticity.glsl");

struct GradientPush {
  uint32_t vertex_count;
  uint32_t body_shapes;
  float dt;
  float gravity;
  float external_x;
  float external_y;
  float external_z;
  float friction;
  float friction_epsilon;
  float body_radius;
  float body_stiffness;
  uint32_t has_contacts;
  uint32_t has_attachments;
  uint32_t has_dampers;
  uint32_t has_contact_damping;
  uint32_t pad;
};
static_assert(sizeof(GradientPush) % 16 == 0, "push constants must be padded to 16 bytes");

struct ContactTermsPush {
  uint32_t count;
  uint32_t kind;
  uint32_t pair_base;
  uint32_t capacity;
  float radius;
  float stiffness;
  float friction;
  float friction_epsilon;
  float edge_epsilon;
  uint32_t simulated_a;
  uint32_t simulated_b;
  uint32_t pad;
  float cross_radius;
  float cross_stiffness;
  float cross_friction;
  uint32_t pad1;
};
static_assert(sizeof(ContactTermsPush) == 64, "must match contact_terms.glsl");

const Buffer *or_placeholder(Device &device, const Buffer *buffer) {
  return buffer != nullptr ? buffer : &device.placeholder();
}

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

bool body_planes(Device &device, Commands &commands, uint32_t vertex_count, const Buffer &positions,
                 const Buffer &colliders, const BodyPlaneBuffers &planes, godot::String &error,
                 const Buffer *mesh_data) {
  const Kernel *kernel = device.kernel("body_planes", error);
  if (kernel == nullptr) {
    return false;
  }
  const CountPush push{vertex_count, planes.shapes, {0, 0}};
  const Buffer *meshes = mesh_data != nullptr && mesh_data->valid() ? mesh_data : &device.placeholder();
  commands.dispatch(*kernel, {&positions, &colliders, planes.points, planes.displacement, planes.normals, meshes},
                    &push, sizeof(push), vertex_count * planes.shapes);
  return true;
}

bool cloth_gradient(Device &device, Commands &commands, const ClothBuffers &cloth, const PhysicsParams &params,
                    const GradientInputs &inputs, const Buffer &gradient, godot::String &error) {
  const Kernel *stretching = device.kernel("stretching", error);
  const Kernel *bending = stretching != nullptr ? device.kernel("bending", error) : nullptr;
  const Kernel *gather = bending != nullptr ? device.kernel("cloth_gradient", error) : nullptr;
  const Kernel *terms = gather != nullptr ? device.kernel("contact_terms", error) : nullptr;
  const Kernel *contact_gather = terms != nullptr ? device.kernel("contact_gather", error) : nullptr;
  const Kernel *tet = contact_gather != nullptr ? device.kernel("tet_elasticity", error) : nullptr;
  const Kernel *stitch = tet != nullptr ? device.kernel("stitches", error) : nullptr;
  if (stitch == nullptr) {
    return false;
  }
  // With collider triangles in DAT the pairs also carry cross contact, whatever the cloth's stiffness.
  const bool cross = inputs.contacts != nullptr && inputs.contacts->simulated_vertices < inputs.contacts->vertex_count;
  const ContactBuffers *contacts = params.cloth_contact_stiffness != 0.0F || cross ? inputs.contacts : nullptr;
  if (contacts != nullptr) {
    const ClothBuffers &mesh = inputs.contact_mesh != nullptr ? *inputs.contact_mesh : cloth;
    const ContactTermsPush vt{contacts->vertex_count,
                              0,
                              0,
                              contacts->vt_capacity,
                              params.cloth_contact_radius,
                              params.cloth_contact_stiffness,
                              cloth.self_friction,
                              params.friction_eps * params.dt,
                              params.edge_epsilon,
                              contacts->simulated_vertices,
                              contacts->simulated_faces,
                              0,
                              params.body_contact_radius,
                              params.body_contact_stiffness,
                              cloth.friction,
                              0};
    ContactTermsPush ee = vt;
    ee.count = contacts->edge_count;
    ee.kind = 1;
    ee.pair_base = contacts->vt_capacity;
    ee.capacity = contacts->ee_capacity;
    ee.simulated_a = contacts->simulated_edges;
    // One thread per pair of capacity; those past the row total exit at once.
    commands.dispatch(*terms,
                      {inputs.x, inputs.current, &mesh.faces, &mesh.edges, &contacts->vt_offsets, &contacts->vt_faces,
                       &contacts->contact_slots, &contacts->vt_owner},
                      &vt, sizeof(vt), contacts->vt_capacity);
    commands.dispatch(*terms,
                      {inputs.x, inputs.current, &mesh.faces, &mesh.edges, &contacts->ee_offsets, &contacts->ee_others,
                       &contacts->contact_slots, &contacts->ee_owner},
                      &ee, sizeof(ee), contacts->ee_capacity);
  }
  const StretchingPush stretch_push{cloth.stretch_count, cloth.mu, cloth.bulk, cloth.slope};
  commands.dispatch(*stretching, {inputs.x, &cloth.faces, &cloth.dm_inverse, &cloth.face_area, &cloth.element_slots},
                    &stretch_push, sizeof(stretch_push), cloth.stretch_count);
  const CountPush bend_push{cloth.hinge_count, cloth.face_slots, {0, 0}};
  commands.dispatch(*bending, {inputs.x, &cloth.hinges, &cloth.bending_weight, &cloth.element_slots}, &bend_push,
                    sizeof(bend_push), cloth.hinge_count);
  const TetPush tet_push{cloth.tet_count, cloth.tet_slots, cloth.tet_mu, cloth.tet_lambda};
  commands.dispatch(*tet, {inputs.x, &cloth.tets, &cloth.tet_dm_inverse, &cloth.tet_weight, &cloth.element_slots},
                    &tet_push, sizeof(tet_push), cloth.tet_count);
  const CountPush stitch_push{cloth.stitch_count, cloth.stitch_slots, {0, 0}};
  commands.dispatch(*stitch, {inputs.x, &cloth.stitches, &cloth.stitch_data, &cloth.element_slots}, &stitch_push,
                    sizeof(stitch_push), cloth.stitch_count);
  commands.barrier();
  if (contacts != nullptr) {
    const CountPush gather_push{contacts->vertex_count, 0, {0, 0}};
    commands.dispatch_groups(
        *contact_gather,
        {&contacts->inc_offsets, &contacts->inc_slots, &contacts->contact_slots, &contacts->contact_sum}, &gather_push,
        sizeof(gather_push), contacts->vertex_count); // a workgroup per vertex
    commands.barrier();
  }
  const bool has_attachments = inputs.attach_slot != nullptr && inputs.attach_data != nullptr;
  const GradientPush push{cloth.vertex_count,
                          inputs.body.shapes,
                          params.dt,
                          params.gravity,
                          params.external_acceleration.x,
                          params.external_acceleration.y,
                          params.external_acceleration.z,
                          cloth.friction,
                          params.friction_eps * params.dt,
                          params.body_contact_radius,
                          params.body_contact_stiffness,
                          contacts != nullptr ? 1U : 0U,
                          has_attachments ? 1U : 0U,
                          cloth.has_dampers ? 1U : 0U,
                          cloth.has_contact_damping ? 1U : 0U,
                          0};
  commands.dispatch(*gather,
                    {inputs.x, inputs.inertial, inputs.current, &cloth.vertex_mass, &cloth.gather_offsets,
                     &cloth.gather_slots, &cloth.element_slots, or_placeholder(device, inputs.body.points),
                     or_placeholder(device, inputs.body.displacement), or_placeholder(device, inputs.body.normals),
                     &gradient, contacts != nullptr ? &contacts->contact_sum : &device.placeholder(),
                     has_attachments ? inputs.attach_slot : &device.placeholder(),
                     has_attachments ? inputs.attach_data : &device.placeholder(),
                     cloth.has_dampers ? &cloth.damper_offsets : &device.placeholder(),
                     cloth.has_dampers ? &cloth.damper_entries : &device.placeholder(),
                     cloth.has_contact_damping ? &cloth.contact_damping : &device.placeholder()},
                    &push, sizeof(push), cloth.vertex_count);
  return true;
}

namespace {

struct PickPush {
  uint32_t mode;
  uint32_t face_count;
  uint32_t vertex_offset;
  uint32_t vertex_count;
  float origin[3];
  float direction[3];
  float radius;
  uint32_t capacity;
};
static_assert(sizeof(PickPush) % 16 == 0, "push constants must be padded to 16 bytes");

} // namespace

bool ray_pick(Device &device, Commands &commands, const Buffer &positions, const Buffer &faces, uint32_t face_count,
              uint32_t vertex_offset, uint32_t vertex_count, const Vec3 &origin, const Vec3 &direction, float radius,
              const Buffer &result, uint32_t capacity, godot::String &error) {
  const Kernel *kernel = device.kernel("ray_pick", error);
  if (kernel == nullptr) {
    return false;
  }
  PickPush push{0,
                face_count,
                vertex_offset,
                vertex_count,
                {origin.x, origin.y, origin.z},
                {direction.x, direction.y, direction.z},
                radius,
                capacity};
  const std::array<uint32_t, 4> threads{1, face_count, face_count, vertex_count};
  for (uint32_t mode = 0; mode < 4; ++mode) {
    push.mode = mode;
    commands.dispatch(*kernel, {&positions, &faces, &result}, &push, sizeof(push), threads[mode]);
    commands.barrier();
  }
  return true;
}

PickResult decode_pick(const uint32_t *words, size_t word_count, const Vec3 &origin, const Vec3 &direction) {
  PickResult out;
  if (word_count < kPickHeaderWords || words[0] == 0x7f800000U) {
    return out;
  }
  out.hit = true;
  std::memcpy(&out.distance, &words[0], sizeof(float));
  out.face = static_cast<int32_t>(words[1]);
  out.point = origin + out.distance * direction;
  const size_t capacity = (word_count - kPickHeaderWords) / 4;
  const size_t count = std::min<size_t>({words[2], words[3], capacity});
  std::vector<std::pair<int32_t, Vec3>> entries;
  for (size_t k = 0; k < count; ++k) {
    const uint32_t *e = &words[kPickHeaderWords + 4 * k];
    Vec3 p;
    std::memcpy(&p.x, &e[1], sizeof(float));
    std::memcpy(&p.y, &e[2], sizeof(float));
    std::memcpy(&p.z, &e[3], sizeof(float));
    entries.emplace_back(static_cast<int32_t>(e[0]), p);
  }
  std::sort(entries.begin(), entries.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
  for (const auto &[v, p] : entries) {
    out.vertices.push_back(v);
    out.positions.push_back(p);
  }
  return out;
}

} // namespace nedo::gpu
