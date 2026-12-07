#include "cloth_model.h"

#include <algorithm>
#include <map>
#include <string>
#include <utility>

namespace nedo {

namespace {

using EdgeKey = std::pair<int32_t, int32_t>;

EdgeKey make_key(int32_t a, int32_t b) { return a < b ? EdgeKey{a, b} : EdgeKey{b, a}; }

int32_t opposite_vertex(const std::array<int32_t, 3> &face, const EdgeKey &edge) {
  for (const int32_t v : face) {
    if (v != edge.first && v != edge.second) {
      return v;
    }
  }
  return -1;
}

} // namespace

Status build_cloth_model(const std::vector<Vec3> &rest, const std::vector<std::array<int32_t, 3>> &faces,
                         const std::vector<uint8_t> &pinned, const ClothMaterial &material, ClothModel &out) {
  const size_t vertex_count = rest.size();
  if (!pinned.empty() && pinned.size() != vertex_count) {
    return Status::error("cloth model: pinned mask size does not match vertex count");
  }
  for (const auto &f : faces) {
    for (const int32_t v : f) {
      if (v < 0 || static_cast<size_t>(v) >= vertex_count) {
        return Status::error("cloth model: face references vertex out of range");
      }
    }
    if (f[0] == f[1] || f[1] == f[2] || f[0] == f[2]) {
      return Status::error("cloth model: face has repeated vertex");
    }
  }

  ClothModel model;
  model.rest = rest;
  model.faces = faces;
  model.material = material;
  model.pinned = pinned.empty() ? std::vector<uint8_t>(vertex_count, 0) : pinned;

  // Rest shape matrices: project each triangle into its own 2D frame (double for accuracy).
  model.dm_inverse.reserve(faces.size());
  model.face_area.reserve(faces.size());
  std::vector<double> vertex_area(vertex_count, 0.0);
  for (size_t f = 0; f < faces.size(); ++f) {
    const Vec3d p0(rest[static_cast<size_t>(faces[f][0])]);
    const Vec3d first = Vec3d(rest[static_cast<size_t>(faces[f][1])]) - p0;
    const Vec3d second = Vec3d(rest[static_cast<size_t>(faces[f][2])]) - p0;
    const Vec3d n = cross(first, second);
    const double area = 0.5 * length(n);
    if (!(area > 1e-12)) {
      return Status::error("cloth model: rest triangle " + std::to_string(f) + " has (near) zero area");
    }
    const Vec3d basis0 = normalized(first);
    const Vec3d basis1 = normalized(cross(normalized(n), basis0));
    const double d00 = dot(basis0, first);
    const double d01 = dot(basis0, second);
    const double d10 = dot(basis1, first);
    const double d11 = dot(basis1, second);
    const double det = d00 * d11 - d01 * d10;
    model.dm_inverse.push_back({static_cast<float>(d11 / det), static_cast<float>(-d01 / det),
                                static_cast<float>(-d10 / det), static_cast<float>(d00 / det)});
    model.face_area.push_back(static_cast<float>(area));
    for (const int32_t v : faces[f]) {
      vertex_area[static_cast<size_t>(v)] += area / 3.0;
    }
  }

  model.vertex_mass.resize(vertex_count);
  for (size_t v = 0; v < vertex_count; ++v) {
    model.vertex_mass[v] = static_cast<float>(vertex_area[v] * static_cast<double>(material.density));
  }

  // Edge -> incident faces, keeping first-seen order for hinges (matches upstream dict order).
  std::map<EdgeKey, std::vector<int32_t>> adjacency;
  std::vector<EdgeKey> first_seen;
  for (size_t f = 0; f < faces.size(); ++f) {
    const auto &face = faces[f];
    for (int c = 0; c < 3; ++c) {
      const EdgeKey key = make_key(face[static_cast<size_t>(c)], face[static_cast<size_t>((c + 1) % 3)]);
      auto &incident = adjacency[key];
      if (incident.empty()) {
        first_seen.push_back(key);
      }
      incident.push_back(static_cast<int32_t>(f));
      if (incident.size() > 2) {
        return Status::error("cloth model: non-manifold edge (more than two triangles)");
      }
    }
  }

  model.edges.reserve(adjacency.size());
  model.rest_edge_length.reserve(adjacency.size());
  for (const auto &entry : adjacency) {
    model.edges.push_back({entry.first.first, entry.first.second});
    model.rest_edge_length.push_back(
        length(rest[static_cast<size_t>(entry.first.second)] - rest[static_cast<size_t>(entry.first.first)]));
  }

  for (const EdgeKey &key : first_seen) {
    const auto &incident = adjacency[key];
    if (incident.size() != 2) {
      continue;
    }
    const int32_t o0 = opposite_vertex(faces[static_cast<size_t>(incident[0])], key);
    const int32_t o1 = opposite_vertex(faces[static_cast<size_t>(incident[1])], key);
    model.hinges.push_back({o0, o1, key.first, key.second});
    const float hinge_length = length(rest[static_cast<size_t>(key.second)] - rest[static_cast<size_t>(key.first)]);
    model.bending_weight.push_back(material.edge_ke * hinge_length);
  }

  out = std::move(model);
  return {};
}

} // namespace nedo
