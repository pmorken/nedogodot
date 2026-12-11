#include "cloth_buffers.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>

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

float bits(uint32_t value) {
  float out = 0.0F;
  std::memcpy(&out, &value, sizeof(out));
  return out;
}

float bits(int32_t value) {
  float out = 0.0F;
  std::memcpy(&out, &value, sizeof(out));
  return out;
}

std::vector<const ColliderMesh *> distinct_meshes(const std::vector<Collider> &colliders) {
  std::vector<const ColliderMesh *> meshes;
  for (const Collider &c : colliders) {
    if (c.shape == ColliderShape::Mesh && c.mesh &&
        std::find(meshes.begin(), meshes.end(), c.mesh.get()) == meshes.end()) {
      meshes.push_back(c.mesh.get());
    }
  }
  return meshes;
}

} // namespace

MeshPool MeshPool::build(const std::vector<Collider> &colliders) {
  MeshPool pool;
  pool.meshes = distinct_meshes(colliders);
  for (const ColliderMesh *mesh : pool.meshes) {
    pool.node_offsets.push_back(static_cast<uint32_t>(pool.data.size() / 4));
    for (const ColliderMesh::Node &node : mesh->nodes) {
      const size_t at = pool.data.size();
      pool.data.resize(at + 8);
      put(pool.data, at, node.lo, bits(node.index));
      put(pool.data, at + 4, node.hi, bits(node.count));
    }
    pool.face_offsets.push_back(static_cast<uint32_t>(pool.data.size() / 4));
    for (size_t f = 0; f < mesh->faces.size(); ++f) {
      const size_t at = pool.data.size();
      pool.data.resize(at + 40);
      const auto &face = mesh->faces[f];
      for (size_t k = 0; k < 3; ++k) {
        put(pool.data, at + 4 * k, mesh->vertices[static_cast<size_t>(face[k])]);
        put(pool.data, at + 16 + 4 * k, mesh->edge_normals[f][k]);
        put(pool.data, at + 28 + 4 * k, mesh->vertex_normals[static_cast<size_t>(face[k])]);
      }
      put(pool.data, at + 12, mesh->face_normals[f]);
    }
  }
  return pool;
}

bool MeshPool::matches(const std::vector<Collider> &colliders) const { return distinct_meshes(colliders) == meshes; }

ClothBuffers ClothBuffers::upload(Device &device, const ClothModel &model) {
  ClothBuffers out;
  const GradientGather gather = build_gradient_gather(model);
  out.vertex_count = static_cast<uint32_t>(model.vertex_count());
  out.face_count = static_cast<uint32_t>(model.faces.size());
  out.hinge_count = static_cast<uint32_t>(model.hinges.size());
  // Faces of zero area (tet boundaries) are skipped by the kernel; a model without any skips it.
  const bool any_area = std::any_of(model.face_area.begin(), model.face_area.end(), [](float a) { return a != 0.0F; });
  out.stretch_count = any_area ? out.face_count : 0;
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

void pack_attachments(const Attachments &springs, std::vector<int32_t> &slot_scratch, std::vector<int32_t> &vertices,
                      std::vector<float> &data) {
  vertices.clear();
  std::vector<double> sums; // per vertex: k * target (3), k
  for (size_t a = 0; a < springs.size(); ++a) {
    const auto v = static_cast<size_t>(springs.vertices[a]);
    if (slot_scratch[v] < 0) {
      slot_scratch[v] = static_cast<int32_t>(vertices.size());
      vertices.push_back(springs.vertices[a]);
      sums.insert(sums.end(), 4, 0.0);
    }
    double *s = &sums[4 * static_cast<size_t>(slot_scratch[v])];
    const double k = springs.stiffness[a];
    s[0] += k * static_cast<double>(springs.targets[a].x);
    s[1] += k * static_cast<double>(springs.targets[a].y);
    s[2] += k * static_cast<double>(springs.targets[a].z);
    s[3] += k;
  }
  data.assign(4 * vertices.size(), 0.0F);
  for (size_t i = 0; i < vertices.size(); ++i) {
    const double *s = &sums[4 * i];
    const double k = s[3];
    for (size_t c = 0; c < 3; ++c) {
      data[4 * i + c] = static_cast<float>(k != 0.0 ? s[c] / k : 0.0);
    }
    data[4 * i + 3] = static_cast<float>(k);
    slot_scratch[static_cast<size_t>(vertices[i])] = -1;
  }
}

std::vector<float> pack_colliders(const std::vector<Collider> &colliders, const MeshPool *pool) {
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
    if (collider.shape == ColliderShape::Mesh) {
      uint32_t nodes = 0;
      uint32_t faces = 0;
      if (pool != nullptr && collider.mesh) {
        const auto it = std::find(pool->meshes.begin(), pool->meshes.end(), collider.mesh.get());
        if (it != pool->meshes.end()) {
          const auto m = static_cast<size_t>(it - pool->meshes.begin());
          nodes = pool->node_offsets[m];
          faces = pool->face_offsets[m];
        }
      }
      out[at + 1] = bits(nodes);
      out[at + 2] = bits(faces);
      const ColliderMesh *mesh = collider.mesh.get();
      put(out, at + 4, mesh != nullptr ? mesh->lo : Vec3{}, collider.cull_distance);
      put(out, at + 8, mesh != nullptr ? mesh->hi : Vec3{});
    }
  }
  return out;
}

} // namespace nedo::gpu
