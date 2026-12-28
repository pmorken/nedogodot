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
    if (c.shape == ColliderShape::Mesh && c.mesh && !c.motion &&
        std::find(meshes.begin(), meshes.end(), c.mesh.get()) == meshes.end()) {
      meshes.push_back(c.mesh.get());
    }
  }
  return meshes;
}

bool is_moving(const Collider &c) { return c.shape == ColliderShape::Mesh && c.mesh && c.motion; }

// Deforming entries: one per distinct (key, mesh); a key of 0 is matched by its motion instead.
bool same_entry(const MeshPool::Moving &m, const Collider &c) {
  return m.mesh == c.mesh && (c.motion->key != 0 ? m.key == c.motion->key : m.motion == c.motion);
}

std::vector<const Collider *> distinct_moving(const std::vector<Collider> &colliders) {
  std::vector<const Collider *> out;
  for (const Collider &c : colliders) {
    if (!is_moving(c)) {
      continue;
    }
    const bool seen = std::any_of(out.begin(), out.end(), [&](const Collider *o) {
      return o->mesh == c.mesh && (c.motion->key != 0 ? o->motion->key == c.motion->key : o->motion == c.motion);
    });
    if (!seen) {
      out.push_back(&c);
    }
  }
  return out;
}

void put_ints(std::vector<float> &out, size_t at, int32_t a, int32_t b, int32_t c, int32_t d) {
  out[at] = bits(a);
  out[at + 1] = bits(b);
  out[at + 2] = bits(c);
  out[at + 3] = bits(d);
}

// Writes the nodes and vertices of an entry (its dynamic range) from `motion`.
void pack_motion(std::vector<float> &data, const MeshPool::Moving &m, const MeshMotion &motion) {
  const ColliderMesh &mesh = *m.mesh;
  size_t at = 4 * static_cast<size_t>(m.dynamic_begin);
  for (size_t i = 0; i < mesh.nodes.size(); ++i) {
    put(data, at, motion.node_lo[i], bits(mesh.nodes[i].index));
    put(data, at + 4, motion.node_hi[i], bits(mesh.nodes[i].count));
    at += 8;
  }
  for (const Vec3 &p : motion.from) {
    put(data, at, p);
    at += 4;
  }
  for (const Vec3 &p : motion.to) {
    put(data, at, p);
    at += 4;
  }
}

// Appends a deforming entry for `c` to the pool.
void append_moving(MeshPool &pool, const Collider &c) {
  const ColliderMesh &mesh = *c.mesh;
  MeshPool::Moving m;
  m.mesh = c.mesh;
  m.motion = c.motion;
  m.key = c.motion->key;
  std::vector<float> &data = pool.data;
  const auto vec4s = [&] { return static_cast<uint32_t>(data.size() / 4); };
  m.header = vec4s();
  data.resize(data.size() + 8);
  m.dynamic_begin = vec4s();
  const uint32_t node_base = vec4s();
  const auto vertex_count = static_cast<uint32_t>(mesh.vertices.size());
  const uint32_t vertex_base = node_base + 2 * static_cast<uint32_t>(mesh.nodes.size());
  const uint32_t face_base = vertex_base + 2 * vertex_count;
  m.dynamic_end = face_base;
  data.resize(4 * static_cast<size_t>(face_base));
  for (size_t f = 0; f < mesh.faces.size(); ++f) {
    const size_t at = data.size();
    data.resize(at + 8);
    const auto &face = mesh.faces[f];
    const auto &edges = mesh.face_edges[f];
    put_ints(data, at, face[0], face[1], face[2], 0);
    put_ints(data, at + 4, edges[0], edges[1], edges[2], 0);
  }
  // Topology: four int lists, back to back (an int index is a float index into the data).
  std::array<int32_t, 4> bases{};
  const std::array<const std::vector<int32_t> *, 4> lists = {&mesh.edge_face_offsets, &mesh.edge_faces,
                                                             &mesh.vertex_corner_offsets, &mesh.vertex_corners};
  size_t ints = data.size();
  for (size_t l = 0; l < lists.size(); ++l) {
    bases[l] = static_cast<int32_t>(ints);
    data.resize(ints + lists[l]->size());
    for (const int32_t v : *lists[l]) {
      data[ints++] = bits(v);
    }
  }
  data.resize((data.size() + 3) / 4 * 4);
  put_ints(data, 4 * static_cast<size_t>(m.header), static_cast<int32_t>(node_base), static_cast<int32_t>(face_base),
           static_cast<int32_t>(vertex_base), static_cast<int32_t>(vertex_count));
  put_ints(data, 4 * static_cast<size_t>(m.header) + 4, bases[0], bases[1], bases[2], bases[3]);
  pack_motion(data, m, *c.motion);
  pool.moving.push_back(m);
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
  for (const Collider *c : distinct_moving(colliders)) {
    append_moving(pool, *c);
  }
  return pool;
}

bool MeshPool::matches(const std::vector<Collider> &colliders) const {
  if (distinct_meshes(colliders) != meshes) {
    return false;
  }
  const std::vector<const Collider *> now = distinct_moving(colliders);
  if (now.size() != moving.size()) {
    return false;
  }
  for (size_t i = 0; i < now.size(); ++i) {
    if (!same_entry(moving[i], *now[i])) {
      return false;
    }
  }
  return true;
}

void MeshPool::update_motions(const std::vector<Collider> &colliders,
                              std::vector<std::pair<uint32_t, uint32_t>> &ranges) {
  const std::vector<const Collider *> now = distinct_moving(colliders);
  for (size_t i = 0; i < now.size() && i < moving.size(); ++i) {
    Moving &m = moving[i];
    if (m.motion != now[i]->motion) {
      m.motion = now[i]->motion;
      pack_motion(data, m, *m.motion);
      ranges.emplace_back(m.dynamic_begin, m.dynamic_end);
    }
  }
}

int64_t MeshPool::moving_header(const Collider &collider) const {
  if (!is_moving(collider)) {
    return -1;
  }
  for (const Moving &m : moving) {
    if (same_entry(m, collider)) {
      return m.header;
    }
  }
  return -1;
}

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
  out.stitch_count = static_cast<uint32_t>(model.stitches.size());
  out.stitch_slots = static_cast<uint32_t>(gather.stitch_slots);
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
  std::vector<int32_t> stitches;
  std::vector<float> stitch_data;
  for (size_t s = 0; s < model.stitches.size(); ++s) {
    stitches.insert(stitches.end(), {model.stitches[s][0], model.stitches[s][1], model.stitches[s][2], 0});
    stitch_data.insert(stitch_data.end(), {model.stitch_ratio[s], model.stitch_stiffness[s]});
  }
  out.stitches = Buffer::from_ints(device, stitches);
  out.stitch_data = Buffer::from_floats(device, stitch_data);
  const DamperGather dampers = build_damper_gather(model);
  out.has_dampers = !dampers.empty();
  out.damper_offsets = Buffer::from_ints(device, dampers.offsets);
  out.damper_entries = Buffer::from_ints(device, dampers.entries);
  out.has_contact_damping =
      std::any_of(model.contact_damping.begin(), model.contact_damping.end(), [](float zeta) { return zeta > 0.0F; });
  if (out.has_contact_damping) {
    out.contact_damping = Buffer::from_floats(device, model.contact_damping);
  }
  return out;
}

void pack_attachments(const Attachments &springs, std::vector<int32_t> &slot_scratch, std::vector<int32_t> &vertices,
                      std::vector<float> &data) {
  vertices.clear();
  std::vector<double> sums; // per vertex: k * target (3), k, reach (-1: none yet; 0: unlimited)
  for (size_t a = 0; a < springs.size(); ++a) {
    const auto v = static_cast<size_t>(springs.vertices[a]);
    if (slot_scratch[v] < 0) {
      slot_scratch[v] = static_cast<int32_t>(vertices.size());
      vertices.push_back(springs.vertices[a]);
      sums.insert(sums.end(), {0.0, 0.0, 0.0, 0.0, -1.0});
    }
    double *s = &sums[5 * static_cast<size_t>(slot_scratch[v])];
    const double k = springs.stiffness[a];
    s[0] += k * static_cast<double>(springs.targets[a].x);
    s[1] += k * static_cast<double>(springs.targets[a].y);
    s[2] += k * static_cast<double>(springs.targets[a].z);
    s[3] += k;
    // The merged spring is capped only when every spring on the vertex is, at the smallest reach.
    const double r = a < springs.reach.size() ? springs.reach[a] : 0.0;
    s[4] = s[4] < 0.0 ? r : (s[4] == 0.0 || r == 0.0 ? 0.0 : std::min(s[4], r));
  }
  data.assign(8 * vertices.size(), 0.0F);
  for (size_t i = 0; i < vertices.size(); ++i) {
    const double *s = &sums[5 * i];
    const double k = s[3];
    for (size_t c = 0; c < 3; ++c) {
      data[8 * i + c] = static_cast<float>(k != 0.0 ? s[c] / k : 0.0);
    }
    data[8 * i + 3] = static_cast<float>(k);
    data[8 * i + 4] = static_cast<float>(std::max(s[4], 0.0));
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
      const MeshMotion *motion = collider.motion.get();
      Vec3 lo;
      Vec3 hi;
      if (motion != nullptr) {
        lo = motion->lo;
        hi = motion->hi;
      } else if (mesh != nullptr) {
        lo = mesh->lo;
        hi = mesh->hi;
      }
      put(out, at + 4, lo, collider.cull_distance);
      put(out, at + 8, hi, collider.dat_body >= 0 ? 1.0F : 0.0F); // [2].w: in DAT, push out only
      // [11]: deforming (1) or not, the header of its entry, the substep's start and end in the tick.
      const int64_t header = pool != nullptr ? pool->moving_header(collider) : -1;
      if (header >= 0) {
        out[at + 44] = 1.0F;
        out[at + 45] = bits(static_cast<uint32_t>(header));
        out[at + 46] = collider.motion_start;
        out[at + 47] = collider.motion_end;
      }
    }
  }
  return out;
}

} // namespace nedo::gpu
