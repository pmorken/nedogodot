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
  uint32_t pad[3];
};
static_assert(sizeof(ContactTermsPush) == 48, "must match contact_terms.glsl");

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
                 const Buffer &colliders, const BodyPlaneBuffers &planes, godot::String &error) {
  const Kernel *kernel = device.kernel("body_planes", error);
  if (kernel == nullptr) {
    return false;
  }
  const CountPush push{vertex_count, planes.shapes, {0, 0}};
  commands.dispatch(*kernel, {&positions, &colliders, planes.points, planes.displacement, planes.normals}, &push,
                    sizeof(push), vertex_count * planes.shapes);
  return true;
}

bool cloth_gradient(Device &device, Commands &commands, const ClothBuffers &cloth, const PhysicsParams &params,
                    const GradientInputs &inputs, const Buffer &gradient, godot::String &error) {
  const Kernel *stretching = device.kernel("stretching", error);
  const Kernel *bending = stretching != nullptr ? device.kernel("bending", error) : nullptr;
  const Kernel *gather = bending != nullptr ? device.kernel("cloth_gradient", error) : nullptr;
  const Kernel *terms = gather != nullptr ? device.kernel("contact_terms", error) : nullptr;
  if (terms == nullptr) {
    return false;
  }
  const ContactBuffers *contacts = params.cloth_contact_stiffness != 0.0F ? inputs.contacts : nullptr;
  if (contacts != nullptr) {
    const ContactTermsPush vt{contacts->vertex_count,
                              0,
                              0,
                              contacts->vt_capacity,
                              params.cloth_contact_radius,
                              params.cloth_contact_stiffness,
                              cloth.self_friction,
                              params.friction_eps * params.dt,
                              params.edge_epsilon,
                              {0, 0, 0}};
    ContactTermsPush ee = vt;
    ee.count = contacts->edge_count;
    ee.kind = 1;
    ee.pair_base = contacts->vt_capacity;
    ee.capacity = contacts->ee_capacity;
    commands.dispatch(*terms,
                      {inputs.x, inputs.current, &cloth.faces, &cloth.edges, &contacts->vt_offsets, &contacts->vt_faces,
                       &contacts->contact_slots},
                      &vt, sizeof(vt), vt.count);
    commands.dispatch(*terms,
                      {inputs.x, inputs.current, &cloth.faces, &cloth.edges, &contacts->ee_offsets,
                       &contacts->ee_others, &contacts->contact_slots},
                      &ee, sizeof(ee), ee.count);
  }
  const StretchingPush stretch_push{cloth.face_count, cloth.mu, cloth.bulk, cloth.slope};
  commands.dispatch(*stretching, {inputs.x, &cloth.faces, &cloth.dm_inverse, &cloth.face_area, &cloth.element_slots},
                    &stretch_push, sizeof(stretch_push), cloth.face_count);
  const CountPush bend_push{cloth.hinge_count, cloth.face_slots, {0, 0}};
  commands.dispatch(*bending, {inputs.x, &cloth.hinges, &cloth.bending_weight, &cloth.element_slots}, &bend_push,
                    sizeof(bend_push), cloth.hinge_count);
  commands.barrier();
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
                          contacts != nullptr ? 1U : 0U};
  commands.dispatch(*gather,
                    {inputs.x, inputs.inertial, inputs.current, &cloth.vertex_mass, &cloth.gather_offsets,
                     &cloth.gather_slots, &cloth.element_slots, or_placeholder(device, inputs.body.points),
                     or_placeholder(device, inputs.body.displacement), or_placeholder(device, inputs.body.normals),
                     &gradient, contacts != nullptr ? &contacts->inc_offsets : &device.placeholder(),
                     contacts != nullptr ? &contacts->inc_slots : &device.placeholder(),
                     contacts != nullptr ? &contacts->contact_slots : &device.placeholder()},
                    &push, sizeof(push), cloth.vertex_count);
  return true;
}

} // namespace nedo::gpu
