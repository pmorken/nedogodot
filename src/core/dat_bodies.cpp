#include "dat_bodies.h"

#include "contact_detection.h"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace nedo {

namespace {

float box_extent(const Vec3 &a, const Vec3 &b) {
  const Vec3 d = vmax(a, b) - vmin(a, b);
  return std::max({d.x, d.y, d.z});
}

float face_extent(const std::vector<Vec3> &x, const std::array<int32_t, 3> &f) {
  const Vec3 &a = x[static_cast<size_t>(f[0])];
  const Vec3 &b = x[static_cast<size_t>(f[1])];
  const Vec3 &c = x[static_cast<size_t>(f[2])];
  const Vec3 d = vmax(a, vmax(b, c)) - vmin(a, vmin(b, c));
  return std::max({d.x, d.y, d.z});
}

} // namespace

void DatMesh::build_edges() {
  edges.clear();
  edges.reserve(faces.size() * 3);
  for (const auto &f : faces) {
    for (int k = 0; k < 3; ++k) {
      const int32_t a = f[static_cast<size_t>(k)];
      const int32_t b = f[static_cast<size_t>((k + 1) % 3)];
      edges.push_back({std::min(a, b), std::max(a, b)});
    }
  }
  std::sort(edges.begin(), edges.end());
  edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
}

DatMesh DatMesh::box(const Vec3 &h) {
  DatMesh m;
  for (int i = 0; i < 8; ++i) {
    m.vertices.emplace_back((i & 1) != 0 ? h.x : -h.x, (i & 2) != 0 ? h.y : -h.y, (i & 4) != 0 ? h.z : -h.z);
  }
  // Counter-clockwise seen from outside.
  m.faces = {{0, 2, 3}, {0, 3, 1}, {4, 5, 7}, {4, 7, 6}, {0, 1, 5}, {0, 5, 4},
             {2, 6, 7}, {2, 7, 3}, {0, 4, 6}, {0, 6, 2}, {1, 3, 7}, {1, 7, 5}};
  m.build_edges();
  return m;
}

DatMesh DatMesh::concatenate(const std::vector<const ColliderMesh *> &parts) {
  DatMesh m;
  for (const ColliderMesh *part : parts) {
    const auto offset = static_cast<int32_t>(m.vertices.size());
    m.vertices.insert(m.vertices.end(), part->vertices.begin(), part->vertices.end());
    for (const auto &f : part->faces) {
      m.faces.push_back({f[0] + offset, f[1] + offset, f[2] + offset});
    }
  }
  m.build_edges();
  return m;
}

Vec3 DatBody::start_vertex(size_t v) const {
  if (start_copy && v < start_copy->size()) {
    return (*start_copy)[v];
  }
  return start.apply(motion ? motion->at<float>(v, motion_start) : mesh->vertices[v]);
}

Vec3 DatBody::target_vertex(size_t v) const {
  return target.apply(motion ? motion->at<float>(v, motion_end) : mesh->vertices[v]);
}

RigidTransform DatBodyState::pose() const { return lerp_pose(start, target, reached); }

RigidTransform lerp_pose(const RigidTransform &a, const RigidTransform &b, float t) {
  if (t >= 1.0F) {
    return b;
  }
  if (t <= 0.0F) {
    return a;
  }
  RigidTransform out;
  for (size_t k = 0; k < 3; ++k) {
    out.basis[k] = a.basis[k] + (b.basis[k] - a.basis[k]) * t;
  }
  out.origin = a.origin + (b.origin - a.origin) * t;
  return out;
}

RigidTransform rigid_part(const RigidTransform &pose) {
  const float scale = (length(pose.basis[0]) + length(pose.basis[1]) + length(pose.basis[2])) / 3.0F;
  const Vec3 x = normalized(pose.basis[0]);
  const Vec3 y = normalized(pose.basis[1] - x * dot(x, pose.basis[1]));
  const Vec3 z = cross(x, y);
  RigidTransform out;
  out.basis = {x * scale, y * scale, z * scale};
  out.origin = pose.origin;
  return out;
}

std::vector<const DatBody *> admit_dat_bodies(const std::vector<DatBody> *bodies,
                                              const std::function<bool(const DatBody &)> &known,
                                              const std::function<const std::vector<Vec3> &()> &positions,
                                              const ClothModel &model, std::vector<int> &slots, size_t &waiting,
                                              bool check) {
  std::vector<const DatBody *> admitted;
  slots.assign(bodies != nullptr ? bodies->size() : 0, -1);
  if (bodies == nullptr) {
    return admitted;
  }
  std::vector<size_t> order;
  for (const bool deforming : {true, false}) {
    for (size_t b = 0; b < bodies->size(); ++b) {
      if ((*bodies)[b].deforming() == deforming) {
        order.push_back(b);
      }
    }
  }
  for (const size_t b : order) {
    const DatBody &in = (*bodies)[b];
    if (!known(in)) {
      std::vector<Vec3> world;
      world.reserve(in.mesh->vertices.size());
      for (size_t v = 0; v < in.mesh->vertices.size(); ++v) {
        world.push_back(in.start_vertex(v));
      }
      if (!check || count_crossings(positions(), model.faces, model.edges, world, in.mesh->faces, in.mesh->edges) > 0) {
        ++waiting;
        continue;
      }
    }
    slots[b] = static_cast<int>(admitted.size());
    admitted.push_back(&in);
  }
  return admitted;
}

void make_inert(Collider &collider) {
  collider.shape = ColliderShape::Plane;
  collider.plane_normal = {0, 1, 0};
  collider.plane_d = -1e8F;
  collider.margin = 0.0F;
  collider.dat_body = -1;
  collider.previous = RigidTransform{};
  collider.current = RigidTransform{};
}

float large_primitive_extent(const std::vector<Vec3> &rest, const std::vector<std::array<int32_t, 3>> &faces) {
  float largest = 0.0F;
  for (const auto &f : faces) {
    largest = std::max(largest, face_extent(rest, f));
  }
  return std::max(4.0F * largest, 0.08F);
}

ContactMesh ContactMesh::build(const std::vector<Vec3> &rest, const std::vector<std::array<int32_t, 3>> &faces,
                               const std::vector<std::array<int32_t, 2>> &edges,
                               const std::vector<int32_t> *simulated_queries, const std::vector<DatBodyState> &bodies) {
  ContactMesh m;
  m.simulated_vertices = rest.size();
  m.simulated_faces = faces.size();
  m.simulated_edges = edges.size();
  m.faces = faces;
  m.edges = edges;
  if (simulated_queries != nullptr) {
    m.query_vertices = *simulated_queries;
  } else {
    m.query_vertices.resize(rest.size());
    for (size_t v = 0; v < rest.size(); ++v) {
      m.query_vertices[v] = static_cast<int32_t>(v);
    }
  }
  const float large = large_primitive_extent(rest, faces);
  std::vector<std::pair<float, int32_t>> large_faces; // (extent, index)
  std::vector<std::pair<float, int32_t>> large_edges;
  size_t vertex = rest.size();
  for (size_t b = 0; b < bodies.size(); ++b) {
    const DatMesh &mesh = *bodies[b].mesh;
    const auto offset = static_cast<int32_t>(vertex);
    // Sizes at the body's scale (its target pose; scale does not change while it moves).
    const float scale = bodies[b].target.scale();
    for (const auto &f : mesh.faces) {
      const float extent = face_extent(mesh.vertices, f) * scale;
      if (extent > large) {
        large_faces.emplace_back(extent, static_cast<int32_t>(m.faces.size()));
      }
      m.faces.push_back({f[0] + offset, f[1] + offset, f[2] + offset});
    }
    for (const auto &e : mesh.edges) {
      const float extent =
          box_extent(mesh.vertices[static_cast<size_t>(e[0])], mesh.vertices[static_cast<size_t>(e[1])]) * scale;
      if (extent > large) {
        large_edges.emplace_back(extent, static_cast<int32_t>(m.edges.size()));
      }
      m.edges.push_back({e[0] + offset, e[1] + offset});
    }
    for (size_t v = 0; v < mesh.vertices.size(); ++v) {
      m.query_vertices.push_back(static_cast<int32_t>(vertex + v));
      m.body_of_vertex.push_back(static_cast<int32_t>(b));
    }
    vertex += mesh.vertices.size();
  }
  // Every simulated query tests the large ones directly: only the kMaxLargePrimitives largest, the
  // rest go into the grid (which then uses a larger cell).
  const auto keep_largest = [](std::vector<std::pair<float, int32_t>> &found, std::vector<int32_t> &out) {
    if (found.size() > kMaxLargePrimitives) {
      std::stable_sort(found.begin(), found.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
      found.resize(kMaxLargePrimitives);
    }
    for (const auto &item : found) {
      out.push_back(item.second);
    }
    std::sort(out.begin(), out.end());
  };
  keep_largest(large_faces, m.large_faces);
  keep_largest(large_edges, m.large_edges);
  m.vertex_count = vertex;
  return m;
}

} // namespace nedo
