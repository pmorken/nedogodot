#include "cloth_buffers.h"

#include <array>
#include <cstdint>

#include "cloth_elements.h"

namespace nedo::gpu {

namespace {

template <typename T, size_t K> std::vector<T> flatten(const std::vector<std::array<T, K>> &rows) {
  std::vector<T> out;
  out.reserve(rows.size() * K);
  for (const auto &row : rows) {
    out.insert(out.end(), row.begin(), row.end());
  }
  return out;
}

void put(std::vector<float> &out, size_t at, const Vec3 &v, float w = 0.0F) {
  out[at] = v.x;
  out[at + 1] = v.y;
  out[at + 2] = v.z;
  out[at + 3] = w;
}

void put_pose(std::vector<float> &out, size_t at, const RigidTransform &pose) {
  put(out, at, pose.basis[0]);
  put(out, at + 4, pose.basis[1]);
  put(out, at + 8, pose.basis[2]);
  put(out, at + 12, pose.origin);
}

} // namespace

ClothBuffers ClothBuffers::upload(Device &device, const ClothModel &model) {
  ClothBuffers out;
  const GradientGather gather = build_gradient_gather(model);
  out.vertex_count = static_cast<uint32_t>(model.vertex_count());
  out.face_count = static_cast<uint32_t>(model.faces.size());
  out.hinge_count = static_cast<uint32_t>(model.hinges.size());
  out.stretch_count = model.is_volumetric() ? 0 : out.face_count;
  out.face_slots = static_cast<uint32_t>(gather.face_slots);
  out.tet_count = static_cast<uint32_t>(model.tets.size());
  out.tet_slots = static_cast<uint32_t>(gather.tet_slots);
  out.tet_mu = model.tet_mu;
  out.tet_lambda = model.tet_lambda;
  double bulk = 0.0;
  double slope = 0.0;
  elements::stretching_coefficients(model.material, bulk, slope);
  out.mu = model.material.tri_ke;
  out.bulk = static_cast<float>(bulk);
  out.slope = static_cast<float>(slope);
  out.friction = model.material.friction;
  out.self_friction = model.material.self_friction();

  out.faces = Buffer::from_ints(device, flatten(model.faces));
  out.edges = Buffer::from_ints(device, flatten(model.edges));
  out.dm_inverse = Buffer::from_floats(device, flatten(model.dm_inverse));
  out.face_area = Buffer::from_floats(device, model.face_area);
  out.hinges = Buffer::from_ints(device, flatten(model.hinges));
  out.bending_weight = Buffer::from_floats(device, model.bending_weight);
  out.vertex_mass = Buffer::from_floats(device, model.vertex_mass);
  out.gather_offsets = Buffer::from_ints(device, gather.offsets);
  out.gather_slots = Buffer::from_ints(device, gather.slots);
  // Zero-initialised: a volumetric model's face slots are never written and add nothing.
  out.element_slots = Buffer(device, static_cast<uint32_t>(gather.slot_count * sizeof(Vec3)));
  out.tets = Buffer::from_ints(device, flatten(model.tets));
  out.tet_dm_inverse = Buffer::from_floats(device, flatten(model.tet_dm_inverse));
  out.tet_weight = Buffer::from_floats(device, model.tet_weight);
  return out;
}

std::vector<float> pack_colliders(const std::vector<Collider> &colliders) {
  std::vector<float> out(colliders.size() * kColliderFloats, 0.0F);
  for (size_t c = 0; c < colliders.size(); ++c) {
    const Collider &collider = colliders[c];
    const size_t at = c * kColliderFloats;
    out[at] = static_cast<float>(static_cast<int>(collider.shape));
    out[at + 1] = collider.radius;
    out[at + 2] = collider.half_height;
    out[at + 3] = collider.margin;
    put(out, at + 4, collider.half_extents, collider.plane_d);
    put(out, at + 8, collider.plane_normal);
    put_pose(out, at + 12, collider.current);
    put_pose(out, at + 28, collider.previous);
  }
  return out;
}

} // namespace nedo::gpu
