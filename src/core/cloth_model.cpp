#include "cloth_model.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <utility>

namespace nedo {

namespace {

using EdgeKey = std::pair<int32_t, int32_t>;

EdgeKey make_key(int32_t a, int32_t b) { return a < b ? EdgeKey{a, b} : EdgeKey{b, a}; }

// A pattern triangle's edges from corner 0 in a frame whose first axis is the first edge and whose
// second makes the second edge's coordinate positive (a mirrored triangle gets the same shape).
bool pattern_frame(const PatternTriangle &t, double &d00, double &d01, double &d10, double &d11, double &area) {
  const double e1x = static_cast<double>(t[2]) - t[0];
  const double e1y = static_cast<double>(t[3]) - t[1];
  const double e2x = static_cast<double>(t[4]) - t[0];
  const double e2y = static_cast<double>(t[5]) - t[1];
  const double twice = e1x * e2y - e1y * e2x;
  area = 0.5 * std::fabs(twice);
  const double len = std::sqrt(e1x * e1x + e1y * e1y);
  if (!(area > 1e-12) || !(len > 0.0)) {
    return false;
  }
  const double side = twice < 0.0 ? -1.0 : 1.0;
  const double b0x = e1x / len;
  const double b0y = e1y / len;
  d00 = len;
  d01 = b0x * e2x + b0y * e2y;
  d10 = 0.0;
  d11 = side * (b0x * e2y - b0y * e2x);
  return true;
}

// An edge's length in a pattern triangle of `face`.
double pattern_edge(const std::array<int32_t, 3> &face, const PatternTriangle &t, const EdgeKey &key) {
  size_t a = 0;
  size_t b = 0;
  for (size_t c = 0; c < 3; ++c) {
    a = face[c] == key.first ? c : a;
    b = face[c] == key.second ? c : b;
  }
  const double dx = static_cast<double>(t[2 * b]) - t[2 * a];
  const double dy = static_cast<double>(t[2 * b + 1]) - t[2 * a + 1];
  return std::sqrt(dx * dx + dy * dy);
}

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
                         const std::vector<uint8_t> &pinned, const ClothMaterial &material, ClothModel &out,
                         const std::vector<PatternTriangle> *pattern) {
  const size_t vertex_count = rest.size();
  if (!pinned.empty() && pinned.size() != vertex_count) {
    return Status::error("cloth model: pinned mask size does not match vertex count");
  }
  if (pattern != nullptr && pattern->size() != faces.size()) {
    return Status::error("cloth model: the pattern needs one triangle per face");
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
    // The triangle's edges from corner 0, in a 2D frame whose first axis is the first edge and
    // whose second makes the second edge's coordinate positive.
    double d00 = 0.0;
    double d01 = 0.0;
    double d10 = 0.0;
    double d11 = 0.0;
    double area = 0.0;
    if (pattern != nullptr) {
      if (!pattern_frame((*pattern)[f], d00, d01, d10, d11, area)) {
        return Status::error("cloth model: pattern triangle " + std::to_string(f) + " has (near) zero area");
      }
    } else {
      const Vec3d p0(rest[static_cast<size_t>(faces[f][0])]);
      const Vec3d first = Vec3d(rest[static_cast<size_t>(faces[f][1])]) - p0;
      const Vec3d second = Vec3d(rest[static_cast<size_t>(faces[f][2])]) - p0;
      const Vec3d n = cross(first, second);
      area = 0.5 * length(n);
      if (!(area > 1e-12)) {
        return Status::error("cloth model: rest triangle " + std::to_string(f) + " has (near) zero area");
      }
      const Vec3d basis0 = normalized(first);
      const Vec3d basis1 = normalized(cross(normalized(n), basis0));
      d00 = dot(basis0, first);
      d01 = dot(basis0, second);
      d10 = dot(basis1, first);
      d11 = dot(basis1, second);
    }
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

  // An edge's rest length: from `rest` (in float, as upstream), or the mean of its pattern
  // triangles'.
  std::map<EdgeKey, float> edge_length;
  for (const auto &entry : adjacency) {
    const EdgeKey &key = entry.first;
    if (pattern == nullptr) {
      edge_length[key] = length(rest[static_cast<size_t>(key.second)] - rest[static_cast<size_t>(key.first)]);
      continue;
    }
    double sum = 0.0;
    for (const int32_t f : entry.second) {
      sum += pattern_edge(faces[static_cast<size_t>(f)], (*pattern)[static_cast<size_t>(f)], key);
    }
    edge_length[key] = static_cast<float>(sum / static_cast<double>(entry.second.size()));
  }
  model.edges.reserve(adjacency.size());
  model.rest_edge_length.reserve(adjacency.size());
  for (const auto &entry : adjacency) {
    model.edges.push_back({entry.first.first, entry.first.second});
    model.rest_edge_length.push_back(edge_length[entry.first]);
  }

  for (const EdgeKey &key : first_seen) {
    const auto &incident = adjacency[key];
    if (incident.size() != 2) {
      continue;
    }
    const int32_t o0 = opposite_vertex(faces[static_cast<size_t>(incident[0])], key);
    const int32_t o1 = opposite_vertex(faces[static_cast<size_t>(incident[1])], key);
    model.hinges.push_back({o0, o1, key.first, key.second});
    model.bending_weight.push_back(material.edge_ke * edge_length[key]);
  }

  out = std::move(model);
  return {};
}

Status add_stitches(ClothModel &model, const std::vector<std::array<int32_t, 3>> &stitches,
                    const std::vector<float> &ratios, float stiffness) {
  if (ratios.size() != stitches.size()) {
    return Status::error("stitches: one ratio per stitch is needed");
  }
  if (!(stiffness >= 0.0F) || !std::isfinite(stiffness)) {
    return Status::error("stitches: the stiffness must be finite and not negative");
  }
  const size_t n = model.vertex_count();
  for (size_t s = 0; s < stitches.size(); ++s) {
    const auto &[i, j, k] = stitches[s];
    const float r = ratios[s];
    for (const int32_t v : stitches[s]) {
      if (v < 0 || static_cast<size_t>(v) >= n) {
        return Status::error("stitches: stitch " + std::to_string(s) + " references a vertex out of range");
      }
    }
    if (std::isnan(r) || r < 0.0F || r > 1.0F) {
      return Status::error("stitches: stitch " + std::to_string(s) + " has a ratio outside [0, 1]");
    }
    if ((i == j && r < 1.0F) || (i == k && r > 0.0F)) {
      return Status::error("stitches: stitch " + std::to_string(s) + " pulls a vertex onto itself");
    }
  }
  model.stitches.insert(model.stitches.end(), stitches.begin(), stitches.end());
  model.stitch_ratio.insert(model.stitch_ratio.end(), ratios.begin(), ratios.end());
  model.stitch_stiffness.insert(model.stitch_stiffness.end(), stitches.size(), stiffness);
  return {};
}

} // namespace nedo
