#include "collider_mesh.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <utility>

namespace nedo {

namespace {

// On-surface threshold for the normal (upstream contact_point: length > 1e-7).
constexpr double kOnSurface = 1e-7;

struct Builder {
  const std::vector<Vec3> &vertices;
  const std::vector<std::array<int32_t, 3>> &faces;
  std::vector<Vec3> centroids;
  std::vector<int32_t> order;
  std::vector<ColliderMesh::Node> nodes;

  void bounds(int32_t begin, int32_t end, Vec3 &lo, Vec3 &hi) const {
    lo = vertices[static_cast<size_t>(faces[static_cast<size_t>(order[static_cast<size_t>(begin)])][0])];
    hi = lo;
    for (int32_t i = begin; i < end; ++i) {
      for (const int32_t v : faces[static_cast<size_t>(order[static_cast<size_t>(i)])]) {
        lo = vmin(lo, vertices[static_cast<size_t>(v)]);
        hi = vmax(hi, vertices[static_cast<size_t>(v)]);
      }
    }
  }

  // Median splits on the longest axis of the centroids' bounds, depth first (a node's left child
  // follows it; its right child's index is filled in when that child is made).
  void build(int32_t count) {
    struct Task {
      int32_t begin;
      int32_t end;
      int32_t parent; // inner node whose right child this is, or -1
    };
    std::vector<Task> tasks = {{0, count, -1}};
    while (!tasks.empty()) {
      const Task task = tasks.back();
      tasks.pop_back();
      const auto index = static_cast<int32_t>(nodes.size());
      nodes.emplace_back();
      if (task.parent >= 0) {
        nodes[static_cast<size_t>(task.parent)].index = index;
      }
      ColliderMesh::Node &node = nodes.back();
      bounds(task.begin, task.end, node.lo, node.hi);
      if (task.end - task.begin <= ColliderMesh::kLeafFaces) {
        node.index = task.begin;
        node.count = task.end - task.begin;
        continue;
      }
      const int axis = split_axis(task.begin, task.end);
      const int32_t mid = task.begin + (task.end - task.begin) / 2;
      std::nth_element(order.begin() + task.begin, order.begin() + mid, order.begin() + task.end,
                       [&](int32_t a, int32_t b) {
                         const float ca = centroids[static_cast<size_t>(a)][axis];
                         const float cb = centroids[static_cast<size_t>(b)][axis];
                         return ca < cb || (ca == cb && a < b); // deterministic
                       });
      tasks.push_back({mid, task.end, index}); // right, made after the whole left subtree
      tasks.push_back({task.begin, mid, -1});  // left, made next
    }
  }

  [[nodiscard]] int split_axis(int32_t begin, int32_t end) const {
    Vec3 clo = centroids[static_cast<size_t>(order[static_cast<size_t>(begin)])];
    Vec3 chi = clo;
    for (int32_t i = begin; i < end; ++i) {
      clo = vmin(clo, centroids[static_cast<size_t>(order[static_cast<size_t>(i)])]);
      chi = vmax(chi, centroids[static_cast<size_t>(order[static_cast<size_t>(i)])]);
    }
    const Vec3 extent = chi - clo;
    if (extent.x >= extent.y && extent.x >= extent.z) {
      return 0;
    }
    return extent.y >= extent.z ? 1 : 2;
  }
};

template <typename T> T corner_angle(const Vec3T<T> &at, const Vec3T<T> &b, const Vec3T<T> &c) {
  const Vec3T<T> u = normalized(b - at);
  const Vec3T<T> w = normalized(c - at);
  return std::acos(std::clamp(dot(u, w), T(-1), T(1)));
}

// Closest point of triangle (a, b, c) to p and its barycentric weights (upstream
// triangle_closest_point: the interior projection, else the nearest point on an edge).
template <typename T>
void triangle_closest(const Vec3T<T> &a, const Vec3T<T> &b, const Vec3T<T> &c, const Vec3T<T> &p, Vec3T<T> &closest,
                      Vec3T<T> &bary) {
  const Vec3T<T> ab = b - a;
  const Vec3T<T> ac = c - a;
  const Vec3T<T> normal = cross(ab, ac);
  const T area_sq = length_sq(normal);
  if (area_sq > T(0)) {
    const T v = dot(cross(p - a, ac), normal) / area_sq;
    const T w = dot(cross(ab, p - a), normal) / area_sq;
    const T u = T(1) - v - w;
    if (std::min({u, v, w}) >= T(0)) {
      closest = a + v * ab + w * ac;
      bary = {u, v, w};
      return;
    }
  }
  const Vec3T<T> corners[3] = {a, b, c};
  closest = a;
  bary = {T(1), T(0), T(0)};
  T best = length_sq(p - a);
  for (int i = 0; i < 3; ++i) {
    const int j = (i + 1) % 3;
    const Vec3T<T> edge = corners[j] - corners[i];
    const T len_sq = length_sq(edge);
    if (len_sq > T(0)) {
      const T t = std::clamp(dot(p - corners[i], edge) / len_sq, T(0), T(1));
      const Vec3T<T> point = corners[i] + t * edge;
      const T distance = length_sq(p - point);
      if (distance < best) {
        best = distance;
        closest = point;
        bary = Vec3T<T>{};
        bary[i] = T(1) - t;
        bary[j] = t;
      }
    }
  }
}

template <typename T> T box_distance_sq(const Vec3 &box_lo, const Vec3 &box_hi, const Vec3T<T> &q) {
  T d = T(0);
  for (int k = 0; k < 3; ++k) {
    const T lo = T(box_lo[k]);
    const T hi = T(box_hi[k]);
    T e = T(0);
    if (q[k] < lo) {
      e = lo - q[k];
    } else if (q[k] > hi) {
      e = q[k] - hi;
    }
    d += e * e;
  }
  return d;
}

// Where the vertices are: the mesh's own (rigid), or a deforming mesh's at time t of its tick.
struct StaticVertices {
  const ColliderMesh &mesh;
  template <typename T> [[nodiscard]] Vec3T<T> at(int32_t v) const {
    return Vec3T<T>(mesh.vertices[static_cast<size_t>(v)]);
  }
  [[nodiscard]] const Vec3 &lo(size_t node) const { return mesh.nodes[node].lo; }
  [[nodiscard]] const Vec3 &hi(size_t node) const { return mesh.nodes[node].hi; }
};

struct MovingVertices {
  const ColliderMesh &mesh;
  const MeshMotion &motion;
  float t;
  template <typename T> [[nodiscard]] Vec3T<T> at(int32_t v) const { return motion.at<T>(static_cast<size_t>(v), t); }
  [[nodiscard]] const Vec3 &lo(size_t node) const { return motion.node_lo[node]; }
  [[nodiscard]] const Vec3 &hi(size_t node) const { return motion.node_hi[node]; }
};

// Tests face f; keeps it when strictly closer than `best`.
template <typename T, typename Vertices>
void test_face(const Vertices &vertices, int32_t f, const Vec3T<T> &q, T &best, int32_t &best_face,
               Vec3T<T> &best_point, Vec3T<T> &best_bary) {
  const auto &face = vertices.mesh.faces[static_cast<size_t>(f)];
  Vec3T<T> point;
  Vec3T<T> bary;
  triangle_closest(vertices.template at<T>(face[0]), vertices.template at<T>(face[1]), vertices.template at<T>(face[2]),
                   q, point, bary);
  const T d = length_sq(q - point);
  if (d < best) {
    best = d;
    best_face = f;
    best_point = point;
    best_bary = bary;
  }
}

// The unit normal of face f, as ColliderMesh::build computes it.
template <typename T, typename Vertices> Vec3T<T> face_normal(const Vertices &vertices, size_t f) {
  const auto &face = vertices.mesh.faces[f];
  const Vec3T<T> a = vertices.template at<T>(face[0]);
  const Vec3T<T> b = vertices.template at<T>(face[1]);
  const Vec3T<T> c = vertices.template at<T>(face[2]);
  return normalized(cross(b - a, c - a));
}

// Pseudo-normals of a face, an edge or a vertex: stored for a rigid mesh, computed from the
// topology for a deforming one (same sums, same order).
template <typename T> Vec3T<T> pseudo_face(const StaticVertices &s, size_t f) {
  return Vec3T<T>(s.mesh.face_normals[f]);
}
template <typename T> Vec3T<T> pseudo_edge(const StaticVertices &s, size_t f, size_t k) {
  return Vec3T<T>(s.mesh.edge_normals[f][k]);
}
template <typename T> Vec3T<T> pseudo_vertex(const StaticVertices &s, size_t f, size_t k) {
  return Vec3T<T>(s.mesh.vertex_normals[static_cast<size_t>(s.mesh.faces[f][k])]);
}

template <typename T> Vec3T<T> pseudo_face(const MovingVertices &m, size_t f) { return face_normal<T>(m, f); }
template <typename T> Vec3T<T> pseudo_edge(const MovingVertices &m, size_t f, size_t k) {
  const ColliderMesh &mesh = m.mesh;
  const auto e = static_cast<size_t>(mesh.face_edges[f][k]);
  Vec3T<T> sum;
  for (int32_t i = mesh.edge_face_offsets[e]; i < mesh.edge_face_offsets[e + 1]; ++i) {
    sum += face_normal<T>(m, static_cast<size_t>(mesh.edge_faces[static_cast<size_t>(i)]));
  }
  return normalized(sum);
}
template <typename T> Vec3T<T> pseudo_vertex(const MovingVertices &m, size_t f, size_t k) {
  const ColliderMesh &mesh = m.mesh;
  const auto v = static_cast<size_t>(mesh.faces[f][k]);
  Vec3T<T> sum;
  for (int32_t i = mesh.vertex_corner_offsets[v]; i < mesh.vertex_corner_offsets[v + 1]; ++i) {
    const auto corner = static_cast<size_t>(mesh.vertex_corners[static_cast<size_t>(i)]);
    const size_t g = corner / 3;
    const size_t c = corner % 3;
    const auto &face = mesh.faces[g];
    const Vec3T<T> at = m.template at<T>(face[c]);
    const Vec3T<T> next = m.template at<T>(face[(c + 1) % 3]);
    const Vec3T<T> after = m.template at<T>(face[(c + 2) % 3]);
    sum += face_normal<T>(m, g) * corner_angle(at, next, after);
  }
  return normalized(sum);
}

// The normal at the closest point (see the header).
template <typename T, typename Vertices>
MeshClosest<T> finish(const Vertices &vertices, const Vec3T<T> &q, int32_t f, const Vec3T<T> &point,
                      const Vec3T<T> &bary) {
  MeshClosest<T> out;
  out.face = f;
  out.point = point;
  out.bary = bary;
  if (f < 0) {
    out.normal = {T(0), T(1), T(0)};
    return out;
  }
  const auto fi = static_cast<size_t>(f);
  // Pseudo-normal of the closest feature: the face, an edge (two weights non-zero) or a vertex.
  Vec3T<T> pseudo;
  const int nonzero = (bary.x != T(0) ? 1 : 0) + (bary.y != T(0) ? 1 : 0) + (bary.z != T(0) ? 1 : 0);
  if (nonzero == 1) {
    size_t k = 2;
    if (bary.x != T(0)) {
      k = 0;
    } else if (bary.y != T(0)) {
      k = 1;
    }
    pseudo = pseudo_vertex<T>(vertices, fi, k);
  } else if (nonzero == 2) {
    size_t k = 2; // edge k: corner k to corner k + 1
    if (bary.z == T(0)) {
      k = 0;
    } else if (bary.x == T(0)) {
      k = 1;
    }
    pseudo = pseudo_edge<T>(vertices, fi, k);
  } else {
    pseudo = pseudo_face<T>(vertices, fi);
  }
  const Vec3T<T> relative = q - point;
  const T len = length(relative);
  if (len > T(kOnSurface)) {
    const T sign = dot(relative, pseudo) >= T(0) ? T(1) : T(-1);
    out.normal = relative * (sign / len);
  } else {
    out.normal = face_normal<T>(vertices, fi);
  }
  return out;
}

template <typename T, typename Vertices> MeshClosest<T> closest(const Vertices &vertices, const Vec3T<T> &q) {
  const ColliderMesh &mesh = vertices.mesh;
  T best = std::numeric_limits<T>::infinity();
  int32_t best_face = -1;
  Vec3T<T> best_point;
  Vec3T<T> best_bary;
  int32_t stack[ColliderMesh::kMaxDepth];
  int top = 0;
  stack[top++] = 0;
  while (top > 0) {
    const auto at = static_cast<size_t>(stack[--top]);
    if (box_distance_sq(vertices.lo(at), vertices.hi(at), q) >= best) {
      continue;
    }
    const ColliderMesh::Node &node = mesh.nodes[at];
    if (node.count > 0) {
      for (int32_t f = node.index; f < node.index + node.count; ++f) {
        test_face(vertices, f, q, best, best_face, best_point, best_bary);
      }
      continue;
    }
    // Visit the nearer child first (pushed last).
    const auto left = static_cast<int32_t>(at) + 1;
    const int32_t right = node.index;
    const T dl = box_distance_sq(vertices.lo(static_cast<size_t>(left)), vertices.hi(static_cast<size_t>(left)), q);
    const T dr = box_distance_sq(vertices.lo(static_cast<size_t>(right)), vertices.hi(static_cast<size_t>(right)), q);
    if (top + 2 > ColliderMesh::kMaxDepth) {
      break; // cannot happen for a median-split tree
    }
    if (dl <= dr) {
      stack[top++] = right;
      stack[top++] = left;
    } else {
      stack[top++] = left;
      stack[top++] = right;
    }
  }
  return finish(vertices, q, best_face, best_point, best_bary);
}

template <typename T, typename Vertices>
MeshClosest<T> closest_brute_force(const Vertices &vertices, const Vec3T<T> &q) {
  T best = std::numeric_limits<T>::infinity();
  int32_t best_face = -1;
  Vec3T<T> best_point;
  Vec3T<T> best_bary;
  for (size_t f = 0; f < vertices.mesh.faces.size(); ++f) {
    test_face(vertices, static_cast<int32_t>(f), q, best, best_face, best_point, best_bary);
  }
  return finish(vertices, q, best_face, best_point, best_bary);
}

} // namespace

Status ColliderMesh::build(const std::vector<Vec3> &vertices, const std::vector<std::array<int32_t, 3>> &faces,
                           ColliderMesh &out) {
  if (faces.empty()) {
    return Status::error("collider mesh: no faces");
  }
  for (const auto &face : faces) {
    for (const int32_t v : face) {
      if (v < 0 || static_cast<size_t>(v) >= vertices.size()) {
        return Status::error("collider mesh: face references a vertex out of range");
      }
    }
  }
  Builder builder{vertices, faces, {}, {}, {}};
  builder.centroids.reserve(faces.size());
  for (const auto &face : faces) {
    builder.centroids.push_back((vertices[static_cast<size_t>(face[0])] + vertices[static_cast<size_t>(face[1])] +
                                 vertices[static_cast<size_t>(face[2])]) /
                                3.0F);
  }
  builder.order.resize(faces.size());
  std::iota(builder.order.begin(), builder.order.end(), 0);
  builder.build(static_cast<int32_t>(faces.size()));

  ColliderMesh mesh;
  mesh.vertices = vertices;
  mesh.nodes = std::move(builder.nodes);
  mesh.lo = mesh.nodes[0].lo;
  mesh.hi = mesh.nodes[0].hi;
  mesh.faces.reserve(faces.size());
  for (const int32_t f : builder.order) {
    mesh.faces.push_back(faces[static_cast<size_t>(f)]);
  }

  // Pseudo-normals: unit face normals; each edge the sum of its faces' normals; each vertex the
  // sum of its faces' normals weighted by the corner angle.
  mesh.face_normals.resize(mesh.faces.size());
  mesh.vertex_normals.assign(vertices.size(), Vec3{});
  std::map<std::pair<int32_t, int32_t>, Vec3> edge_sums;
  bool any_area = false;
  for (size_t f = 0; f < mesh.faces.size(); ++f) {
    const auto &face = mesh.faces[f];
    const Vec3 &a = vertices[static_cast<size_t>(face[0])];
    const Vec3 &b = vertices[static_cast<size_t>(face[1])];
    const Vec3 &c = vertices[static_cast<size_t>(face[2])];
    const Vec3 n = normalized(cross(b - a, c - a));
    any_area = any_area || length_sq(n) > 0.0F;
    mesh.face_normals[f] = n;
    mesh.vertex_normals[static_cast<size_t>(face[0])] += n * corner_angle(a, b, c);
    mesh.vertex_normals[static_cast<size_t>(face[1])] += n * corner_angle(b, c, a);
    mesh.vertex_normals[static_cast<size_t>(face[2])] += n * corner_angle(c, a, b);
    for (int k = 0; k < 3; ++k) {
      const int32_t u = face[static_cast<size_t>(k)];
      const int32_t w = face[static_cast<size_t>((k + 1) % 3)];
      edge_sums[{std::min(u, w), std::max(u, w)}] += n;
    }
  }
  if (!any_area) {
    return Status::error("collider mesh: every face is degenerate");
  }
  mesh.edge_normals.resize(mesh.faces.size());
  for (size_t f = 0; f < mesh.faces.size(); ++f) {
    const auto &face = mesh.faces[f];
    for (int k = 0; k < 3; ++k) {
      const int32_t u = face[static_cast<size_t>(k)];
      const int32_t w = face[static_cast<size_t>((k + 1) % 3)];
      mesh.edge_normals[f][static_cast<size_t>(k)] = normalized(edge_sums[{std::min(u, w), std::max(u, w)}]);
    }
  }
  for (Vec3 &n : mesh.vertex_normals) {
    n = normalized(n);
  }

  // Topology for deforming meshes: edge ids in order of first use, then the faces of each edge and
  // the corners of each vertex in face order (one entry per occurrence, as the sums above).
  std::map<std::pair<int32_t, int32_t>, int32_t> edge_ids;
  mesh.face_edges.resize(mesh.faces.size());
  for (size_t f = 0; f < mesh.faces.size(); ++f) {
    const auto &face = mesh.faces[f];
    for (size_t k = 0; k < 3; ++k) {
      const int32_t u = face[k];
      const int32_t w = face[(k + 1) % 3];
      const auto inserted =
          edge_ids.emplace(std::make_pair(std::min(u, w), std::max(u, w)), static_cast<int32_t>(edge_ids.size()));
      mesh.face_edges[f][k] = inserted.first->second;
    }
  }
  mesh.edge_face_offsets.assign(edge_ids.size() + 1, 0);
  mesh.vertex_corner_offsets.assign(vertices.size() + 1, 0);
  for (size_t f = 0; f < mesh.faces.size(); ++f) {
    for (size_t k = 0; k < 3; ++k) {
      ++mesh.edge_face_offsets[static_cast<size_t>(mesh.face_edges[f][k]) + 1];
      ++mesh.vertex_corner_offsets[static_cast<size_t>(mesh.faces[f][k]) + 1];
    }
  }
  std::partial_sum(mesh.edge_face_offsets.begin(), mesh.edge_face_offsets.end(), mesh.edge_face_offsets.begin());
  std::partial_sum(mesh.vertex_corner_offsets.begin(), mesh.vertex_corner_offsets.end(),
                   mesh.vertex_corner_offsets.begin());
  mesh.edge_faces.resize(static_cast<size_t>(mesh.edge_face_offsets.back()));
  mesh.vertex_corners.resize(static_cast<size_t>(mesh.vertex_corner_offsets.back()));
  std::vector<int32_t> edge_fill(mesh.edge_face_offsets.begin(), mesh.edge_face_offsets.end() - 1);
  std::vector<int32_t> vertex_fill(mesh.vertex_corner_offsets.begin(), mesh.vertex_corner_offsets.end() - 1);
  for (size_t f = 0; f < mesh.faces.size(); ++f) {
    for (size_t k = 0; k < 3; ++k) {
      const auto e = static_cast<size_t>(mesh.face_edges[f][k]);
      mesh.edge_faces[static_cast<size_t>(edge_fill[e]++)] = static_cast<int32_t>(f);
      const auto v = static_cast<size_t>(mesh.faces[f][k]);
      mesh.vertex_corners[static_cast<size_t>(vertex_fill[v]++)] = static_cast<int32_t>(3 * f + k);
    }
  }
  out = std::move(mesh);
  return {};
}

Status collider_meshes_from_triangles(const std::vector<Vec3> &corners, std::vector<ColliderMesh> &parts) {
  parts.clear();
  if (corners.size() % 3 != 0) {
    return Status::error("collider mesh: the triangle list is not a multiple of three corners");
  }
  // Weld corners at the same position.
  auto key = [](const Vec3 &p) { return std::array<float, 3>{p.x, p.y, p.z}; };
  std::map<std::array<float, 3>, int32_t> index_of;
  std::vector<Vec3> vertices;
  std::vector<std::array<int32_t, 3>> faces;
  for (size_t t = 0; t + 2 < corners.size(); t += 3) {
    std::array<int32_t, 3> face{};
    for (size_t k = 0; k < 3; ++k) {
      const auto [it, inserted] = index_of.try_emplace(key(corners[t + k]), static_cast<int32_t>(vertices.size()));
      if (inserted) {
        vertices.push_back(corners[t + k]);
      }
      face[k] = it->second;
    }
    const Vec3 &a = vertices[static_cast<size_t>(face[0])];
    if (face[0] != face[1] && face[1] != face[2] && face[0] != face[2] &&
        length_sq(cross(vertices[static_cast<size_t>(face[1])] - a, vertices[static_cast<size_t>(face[2])] - a)) >
            0.0F) {
      faces.push_back(face);
    }
  }
  if (faces.empty()) {
    return Status::error("collider mesh: no non-degenerate triangles");
  }
  // Connected parts (union-find over shared vertices).
  std::vector<int32_t> parent(vertices.size());
  std::iota(parent.begin(), parent.end(), 0);
  auto find = [&](int32_t v) {
    while (parent[static_cast<size_t>(v)] != v) {
      parent[static_cast<size_t>(v)] = parent[static_cast<size_t>(parent[static_cast<size_t>(v)])];
      v = parent[static_cast<size_t>(v)];
    }
    return v;
  };
  for (const auto &face : faces) {
    parent[static_cast<size_t>(find(face[1]))] = find(face[0]);
    parent[static_cast<size_t>(find(face[2]))] = find(face[0]);
  }
  std::map<int32_t, size_t> part_of; // root -> part, in order of first face
  std::vector<std::vector<std::array<int32_t, 3>>> part_faces;
  for (const auto &face : faces) {
    const auto [it, inserted] = part_of.try_emplace(find(face[0]), part_faces.size());
    if (inserted) {
      part_faces.emplace_back();
    }
    part_faces[it->second].push_back(face);
  }
  for (const auto &group : part_faces) {
    // Compact the part's vertices.
    std::map<int32_t, int32_t> local;
    std::vector<Vec3> part_vertices;
    std::vector<std::array<int32_t, 3>> part;
    for (const auto &face : group) {
      std::array<int32_t, 3> mapped{};
      for (size_t k = 0; k < 3; ++k) {
        const auto [it, inserted] = local.try_emplace(face[k], static_cast<int32_t>(part_vertices.size()));
        if (inserted) {
          part_vertices.push_back(vertices[static_cast<size_t>(face[k])]);
        }
        mapped[k] = it->second;
      }
      part.push_back(mapped);
    }
    ColliderMesh mesh;
    const Status status = ColliderMesh::build(part_vertices, part, mesh);
    if (!status.ok()) {
      parts.clear();
      return status;
    }
    parts.push_back(std::move(mesh));
  }
  return {};
}

Status convex_hull(const std::vector<Vec3> &points, std::vector<Vec3> &vertices,
                   std::vector<std::array<int32_t, 3>> &faces) {
  vertices.clear();
  faces.clear();
  if (points.size() < 4) {
    return Status::error("convex hull: fewer than four points");
  }
  // Work in double around the centroid, with a tolerance relative to the extent.
  Vec3d centre;
  for (const Vec3 &p : points) {
    centre += Vec3d(p);
  }
  centre = centre / static_cast<double>(points.size());
  std::vector<Vec3d> p(points.size());
  double extent = 0.0;
  for (size_t i = 0; i < points.size(); ++i) {
    p[i] = Vec3d(points[i]) - centre;
    extent = std::max(extent, length(p[i]));
  }
  const double eps = 1e-7 * std::max(extent, 1e-12);
  // Initial tetrahedron: two far-apart points, the farthest from their line, the farthest from
  // their plane.
  size_t a = 0;
  for (size_t i = 1; i < p.size(); ++i) {
    if (length_sq(p[i]) > length_sq(p[a])) {
      a = i;
    }
  }
  size_t b = a;
  for (size_t i = 0; i < p.size(); ++i) {
    if (length_sq(p[i] - p[a]) > length_sq(p[b] - p[a])) {
      b = i;
    }
  }
  size_t c = a;
  double best = 0.0;
  for (size_t i = 0; i < p.size(); ++i) {
    const double d = length(cross(p[b] - p[a], p[i] - p[a]));
    if (d > best) {
      best = d;
      c = i;
    }
  }
  size_t d = a;
  best = 0.0;
  const Vec3d plane = cross(p[b] - p[a], p[c] - p[a]);
  for (size_t i = 0; i < p.size(); ++i) {
    const double h = std::fabs(dot(plane, p[i] - p[a]));
    if (h > best) {
      best = h;
      d = i;
    }
  }
  if (b == a || c == a || length(plane) <= eps * eps || best <= eps * length(plane)) {
    return Status::error("convex hull: the points are flat");
  }
  struct Face {
    std::array<size_t, 3> v;
    Vec3d n;
    double offset;
  };
  auto make = [&](size_t i, size_t j, size_t k) {
    Face f{{i, j, k}, normalized(cross(p[j] - p[i], p[k] - p[i])), 0.0};
    f.offset = dot(f.n, p[i]);
    return f;
  };
  const Vec3d inside = (p[a] + p[b] + p[c] + p[d]) / 4.0;
  std::vector<Face> hull;
  for (const auto &tri : {std::array<size_t, 3>{a, b, c}, {a, c, d}, {a, d, b}, {b, d, c}}) {
    Face f = make(tri[0], tri[1], tri[2]);
    if (dot(f.n, inside) - f.offset > 0.0) {
      f = make(tri[0], tri[2], tri[1]); // wind outwards
    }
    hull.push_back(f);
  }
  for (size_t i = 0; i < p.size(); ++i) {
    std::vector<bool> visible(hull.size(), false);
    bool any = false;
    for (size_t f = 0; f < hull.size(); ++f) {
      visible[f] = dot(hull[f].n, p[i]) - hull[f].offset > eps;
      any = any || visible[f];
    }
    if (!any) {
      continue;
    }
    // Horizon: directed edges of visible faces whose reverse belongs to no visible face.
    std::map<std::pair<size_t, size_t>, int> edges;
    for (size_t f = 0; f < hull.size(); ++f) {
      if (visible[f]) {
        for (int k = 0; k < 3; ++k) {
          ++edges[{hull[f].v[static_cast<size_t>(k)], hull[f].v[static_cast<size_t>((k + 1) % 3)]}];
        }
      }
    }
    std::vector<Face> next;
    for (size_t f = 0; f < hull.size(); ++f) {
      if (!visible[f]) {
        next.push_back(hull[f]);
      }
    }
    for (const auto &[edge, count] : edges) {
      if (edges.find({edge.second, edge.first}) == edges.end()) {
        next.push_back(make(edge.first, edge.second, i));
      }
    }
    hull = std::move(next);
  }
  std::map<size_t, int32_t> index_of;
  for (const Face &f : hull) {
    std::array<int32_t, 3> face{};
    for (size_t k = 0; k < 3; ++k) {
      const auto [it, inserted] = index_of.try_emplace(f.v[k], static_cast<int32_t>(vertices.size()));
      if (inserted) {
        vertices.push_back(points[f.v[k]]);
      }
      face[k] = it->second;
    }
    faces.push_back(face);
  }
  return {};
}

template <typename T> MeshClosest<T> closest_on_mesh(const ColliderMesh &mesh, const Vec3T<T> &q) {
  return closest(StaticVertices{mesh}, q);
}

template <typename T> MeshClosest<T> closest_on_mesh_brute_force(const ColliderMesh &mesh, const Vec3T<T> &q) {
  return closest_brute_force(StaticVertices{mesh}, q);
}

Status MeshMotion::make(const ColliderMesh &mesh, std::vector<Vec3> from, std::vector<Vec3> to, MeshMotion &out) {
  if (from.size() != mesh.vertices.size() || to.size() != mesh.vertices.size()) {
    return Status::error("mesh motion: expected one start and one end position per mesh vertex");
  }
  MeshMotion motion;
  motion.from = std::move(from);
  motion.to = std::move(to);
  motion.key = out.key;
  const size_t count = mesh.nodes.size();
  motion.node_lo.resize(count);
  motion.node_hi.resize(count);
  // Children follow their parent (depth-first order), so a reverse sweep sees them first.
  for (size_t i = count; i-- > 0;) {
    const ColliderMesh::Node &node = mesh.nodes[i];
    Vec3 lo{std::numeric_limits<float>::infinity()};
    Vec3 hi{-std::numeric_limits<float>::infinity()};
    if (node.count > 0) {
      for (int32_t f = node.index; f < node.index + node.count; ++f) {
        for (const int32_t v : mesh.faces[static_cast<size_t>(f)]) {
          const auto vi = static_cast<size_t>(v);
          lo = vmin(lo, vmin(motion.from[vi], motion.to[vi]));
          hi = vmax(hi, vmax(motion.from[vi], motion.to[vi]));
        }
      }
    } else {
      const size_t left = i + 1;
      const auto right = static_cast<size_t>(node.index);
      lo = vmin(motion.node_lo[left], motion.node_lo[right]);
      hi = vmax(motion.node_hi[left], motion.node_hi[right]);
    }
    motion.node_lo[i] = lo;
    motion.node_hi[i] = hi;
  }
  if (count > 0) {
    motion.lo = motion.node_lo[0];
    motion.hi = motion.node_hi[0];
  }
  out = std::move(motion);
  return {};
}

template <typename T>
MeshClosest<T> closest_on_moving_mesh(const ColliderMesh &mesh, const MeshMotion &motion, float t, const Vec3T<T> &q) {
  return closest(MovingVertices{mesh, motion, t}, q);
}

template <typename T>
MeshClosest<T> closest_on_moving_mesh_brute_force(const ColliderMesh &mesh, const MeshMotion &motion, float t,
                                                  const Vec3T<T> &q) {
  return closest_brute_force(MovingVertices{mesh, motion, t}, q);
}

template <typename T>
Vec3T<T> moving_mesh_point(const ColliderMesh &mesh, const MeshMotion &motion, int32_t face, const Vec3T<T> &bary,
                           float t) {
  if (face < 0) {
    return {};
  }
  const auto &corners = mesh.faces[static_cast<size_t>(face)];
  return motion.at<T>(static_cast<size_t>(corners[0]), t) * bary.x +
         motion.at<T>(static_cast<size_t>(corners[1]), t) * bary.y +
         motion.at<T>(static_cast<size_t>(corners[2]), t) * bary.z;
}

template MeshClosest<float> closest_on_mesh(const ColliderMesh &, const Vec3 &);
template MeshClosest<double> closest_on_mesh(const ColliderMesh &, const Vec3d &);
template MeshClosest<float> closest_on_mesh_brute_force(const ColliderMesh &, const Vec3 &);
template MeshClosest<double> closest_on_mesh_brute_force(const ColliderMesh &, const Vec3d &);
template MeshClosest<float> closest_on_moving_mesh(const ColliderMesh &, const MeshMotion &, float, const Vec3 &);
template MeshClosest<double> closest_on_moving_mesh(const ColliderMesh &, const MeshMotion &, float, const Vec3d &);
template MeshClosest<float> closest_on_moving_mesh_brute_force(const ColliderMesh &, const MeshMotion &, float,
                                                               const Vec3 &);
template MeshClosest<double> closest_on_moving_mesh_brute_force(const ColliderMesh &, const MeshMotion &, float,
                                                                const Vec3d &);
template Vec3 moving_mesh_point(const ColliderMesh &, const MeshMotion &, int32_t, const Vec3 &, float);
template Vec3d moving_mesh_point(const ColliderMesh &, const MeshMotion &, int32_t, const Vec3d &, float);

} // namespace nedo
