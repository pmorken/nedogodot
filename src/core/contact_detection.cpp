#include "contact_detection.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <numeric>
#include <unordered_map>
#include <utility>

#include "geometry.h"

namespace nedo {

namespace {

struct CellKey {
  int32_t x;
  int32_t y;
  int32_t z;
};

int64_t pack_key(int32_t x, int32_t y, int32_t z) {
  constexpr int64_t kOffset = int64_t{1} << 20;
  constexpr int64_t kMask = (int64_t{1} << 21) - 1;
  return ((int64_t{x} + kOffset) & kMask) | (((int64_t{y} + kOffset) & kMask) << 21) |
         (((int64_t{z} + kOffset) & kMask) << 42);
}

struct Aabb {
  Vec3 lo;
  Vec3 hi;
  [[nodiscard]] Vec3 center() const { return (lo + hi) * 0.5F; }
  [[nodiscard]] float extent() const { return std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z}); }
};

float aabb_gap_sq(const Aabb &a, const Aabb &b) {
  const Vec3 gap = vmax(vmax(a.lo - b.hi, b.lo - a.hi), Vec3{});
  return dot(gap, gap);
}

// Uniform grid bucketing primitives by AABB centre. A query at point p visits the 27 cells
// around p's cell; with cell >= radius + bound this finds every primitive whose AABB is within
// `radius` of p (per axis), matching upstream's construction.
class CenterGrid {
public:
  CenterGrid(const std::vector<Aabb> &boxes, float cell) : cell_(cell) {
    for (size_t i = 0; i < boxes.size(); ++i) {
      const CellKey k = cell_of(boxes[i].center());
      cells_[pack_key(k.x, k.y, k.z)].push_back(static_cast<int32_t>(i));
    }
  }

  [[nodiscard]] CellKey cell_of(const Vec3 &p) const {
    return {static_cast<int32_t>(std::floor(p.x / cell_)), static_cast<int32_t>(std::floor(p.y / cell_)),
            static_cast<int32_t>(std::floor(p.z / cell_))};
  }

  template <typename F> void for_each_near(const Vec3 &p, F &&fn) const {
    const CellKey k = cell_of(p);
    for (int32_t dz = -1; dz <= 1; ++dz) {
      for (int32_t dy = -1; dy <= 1; ++dy) {
        for (int32_t dx = -1; dx <= 1; ++dx) {
          const auto it = cells_.find(pack_key(k.x + dx, k.y + dy, k.z + dz));
          if (it == cells_.end()) {
            continue;
          }
          for (const int32_t id : it->second) {
            fn(id);
          }
        }
      }
    }
  }

private:
  float cell_;
  std::unordered_map<int64_t, std::vector<int32_t>> cells_;
};

Aabb face_box(const std::vector<Vec3> &x, const std::array<int32_t, 3> &f) {
  const Vec3 &a = x[static_cast<size_t>(f[0])];
  const Vec3 &b = x[static_cast<size_t>(f[1])];
  const Vec3 &c = x[static_cast<size_t>(f[2])];
  return {vmin(a, vmin(b, c)), vmax(a, vmax(b, c))};
}

Aabb edge_box(const std::vector<Vec3> &x, const std::array<int32_t, 2> &e) {
  const Vec3 &a = x[static_cast<size_t>(e[0])];
  const Vec3 &b = x[static_cast<size_t>(e[1])];
  return {vmin(a, b), vmax(a, b)};
}

bool face_has(const std::array<int32_t, 3> &f, int32_t v) { return f[0] == v || f[1] == v || f[2] == v; }

bool edges_share_vertex(const std::array<int32_t, 2> &a, const std::array<int32_t, 2> &b) {
  return a[0] == b[0] || a[0] == b[1] || a[1] == b[0] || a[1] == b[1];
}

bool vt_hit(const DetectionInput &in, int32_t v, int32_t f) {
  const auto &x = *in.positions;
  const auto &face = (*in.faces)[static_cast<size_t>(f)];
  const bool simulated_vertex = static_cast<size_t>(v) < in.simulated_vertices;
  const bool simulated_face = static_cast<size_t>(f) < in.simulated_faces;
  if ((!simulated_vertex && !simulated_face) || face_has(face, v)) {
    return false;
  }
  const Vec3 &p = x[static_cast<size_t>(v)];
  const ClosestPoint<float> cp = triangle_closest_point(
      x[static_cast<size_t>(face[0])], x[static_cast<size_t>(face[1])], x[static_cast<size_t>(face[2])], p);
  if (!(length(p - cp.point) < in.radius)) {
    return false;
  }
  return in.filter == nullptr || !simulated_vertex || !simulated_face || !in.filter->excludes_vt(v, f);
}

bool ee_hit(const DetectionInput &in, int32_t e1, int32_t e2) {
  const auto &x = *in.positions;
  const auto &a = (*in.edges)[static_cast<size_t>(e1)];
  const auto &b = (*in.edges)[static_cast<size_t>(e2)];
  const bool simulated1 = static_cast<size_t>(e1) < in.simulated_edges;
  const bool simulated2 = static_cast<size_t>(e2) < in.simulated_edges;
  if ((!simulated1 && !simulated2) || edges_share_vertex(a, b)) {
    return false;
  }
  const EdgeEdgeClosest<float> c =
      closest_point_edge_edge(x[static_cast<size_t>(a[0])], x[static_cast<size_t>(a[1])], x[static_cast<size_t>(b[0])],
                              x[static_cast<size_t>(b[1])], in.edge_epsilon);
  if (!(c.dist < in.radius)) {
    return false;
  }
  return in.filter == nullptr || !simulated1 || !simulated2 || !in.filter->excludes_ee(e1, e2);
}

void flatten(const std::vector<std::vector<int32_t>> &rows, std::vector<int32_t> &sources,
             std::vector<int32_t> &targets) {
  sources.clear();
  targets.clear();
  for (size_t r = 0; r < rows.size(); ++r) {
    for (const int32_t t : rows[r]) {
      sources.push_back(static_cast<int32_t>(r));
      targets.push_back(t);
    }
  }
}

bool contains_key(const std::vector<int64_t> &keys, int64_t key) {
  return std::binary_search(keys.begin(), keys.end(), key);
}

void sort_unique(std::vector<int64_t> &keys) {
  std::sort(keys.begin(), keys.end());
  keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
}

// Signed volume of tetrahedron (a, b, c, d), in double for robustness.
double orient(const Vec3d &a, const Vec3d &b, const Vec3d &c, const Vec3d &d) {
  return dot(cross(b - a, c - a), d - a);
}

// Strict crossing of segment pq through triangle abc: both endpoints clearly on opposite sides of
// the plane and the crossing clearly inside the triangle. Touching or grazing configurations
// within float precision of the inputs are not counted: on regular meshes (voxel staircases) such
// exact coincidences are common and their sign would only reflect rounding.
bool segment_hits_triangle(const Vec3 &p, const Vec3 &q, const Vec3 &a, const Vec3 &b, const Vec3 &c) {
  const Vec3d P(p);
  const Vec3d Q(q);
  const Vec3d A(a);
  const Vec3d B(b);
  const Vec3d C(c);
  // Orientation values are 6 x signed volumes, cubic in length: a float32 input error of e (relative)
  // on coordinates of size `extent` changes them by about e * extent * size^2.
  double extent = 0.0;
  double size = 0.0;
  for (const Vec3d *v : {&P, &Q, &A, &B, &C}) {
    extent = std::max({extent, std::fabs(v->x), std::fabs(v->y), std::fabs(v->z)});
  }
  for (const Vec3d &d : {Q - P, B - A, C - A, C - B}) {
    size = std::max(size, length(d));
  }
  const double eps = 1e-6 * extent * size * size;
  const double sp = orient(A, B, C, P);
  const double sq = orient(A, B, C, Q);
  const bool crosses_plane = (sp > eps && sq < -eps) || (sp < -eps && sq > eps);
  if (!crosses_plane) {
    return false;
  }
  const double s1 = orient(P, Q, A, B);
  const double s2 = orient(P, Q, B, C);
  const double s3 = orient(P, Q, C, A);
  return (s1 > eps && s2 > eps && s3 > eps) || (s1 < -eps && s2 < -eps && s3 < -eps);
}

} // namespace

void ContactPairs::clear() {
  vt_vertex.clear();
  vt_face.clear();
  ee_a.clear();
  ee_b.clear();
}

bool ContactFilter::excludes_vt(int32_t vertex, int32_t face) const {
  return contains_key(vt_keys, int64_t{vertex} * static_cast<int64_t>(face_count) + face);
}

bool ContactFilter::excludes_ee(int32_t e1, int32_t e2) const {
  const int64_t lo = std::min(e1, e2);
  const int64_t hi = std::max(e1, e2);
  return contains_key(ee_keys, lo * static_cast<int64_t>(edge_count) + hi);
}

ContactFilter::Rows ContactFilter::rows(size_t vertex_count) const {
  Rows out;
  out.vt_offsets.assign(vertex_count + 1, 0);
  out.ee_offsets.assign(edge_count + 1, 0);
  const auto faces = static_cast<int64_t>(face_count);
  const auto edges = static_cast<int64_t>(edge_count);
  // Keys are sorted, so grouping by the leading index yields ascending rows.
  for (const int64_t key : vt_keys) {
    ++out.vt_offsets[static_cast<size_t>(key / faces) + 1];
    out.vt_faces.push_back(static_cast<int32_t>(key % faces));
  }
  for (const int64_t key : ee_keys) {
    ++out.ee_offsets[static_cast<size_t>(key / edges) + 1];
    out.ee_others.push_back(static_cast<int32_t>(key % edges));
  }
  for (size_t v = 0; v < vertex_count; ++v) {
    out.vt_offsets[v + 1] += out.vt_offsets[v];
  }
  for (size_t e = 0; e < edge_count; ++e) {
    out.ee_offsets[e + 1] += out.ee_offsets[e];
  }
  return out;
}

void ContactFilter::exclude(const ContactPairs &pairs) {
  const auto nf = static_cast<int64_t>(face_count);
  const auto ne = static_cast<int64_t>(edge_count);
  for (size_t i = 0; i < pairs.vt_count(); ++i) {
    vt_keys.push_back(static_cast<int64_t>(pairs.vt_vertex[i]) * nf + pairs.vt_face[i]);
  }
  for (size_t i = 0; i < pairs.ee_count(); ++i) {
    const int64_t lo = std::min(pairs.ee_a[i], pairs.ee_b[i]);
    const int64_t hi = std::max(pairs.ee_a[i], pairs.ee_b[i]);
    ee_keys.push_back(lo * ne + hi);
  }
  sort_unique(vt_keys);
  sort_unique(ee_keys);
}

namespace {

int32_t find_root(std::vector<int32_t> &parent, int32_t v) {
  while (parent[static_cast<size_t>(v)] != v) {
    parent[static_cast<size_t>(v)] = parent[static_cast<size_t>(parent[static_cast<size_t>(v)])];
    v = parent[static_cast<size_t>(v)];
  }
  return v;
}

void sort_unique_ints(std::vector<int32_t> &values) {
  std::sort(values.begin(), values.end());
  values.erase(std::unique(values.begin(), values.end()), values.end());
}

// Upstream stitch_contact_filter_keys: the filter on groups of vertices (stitched end to end),
// with each edge's and face's vertex groups widened by the groups stitched inside its edges.
ContactFilter build_stitched(const std::vector<std::array<int32_t, 3>> &faces,
                             const std::vector<std::array<int32_t, 2>> &edges, size_t vertex_count, int rings,
                             const std::vector<std::array<int32_t, 3>> &stitches, const std::vector<float> &ratios) {
  std::vector<int32_t> parent(vertex_count);
  for (size_t v = 0; v < vertex_count; ++v) {
    parent[v] = static_cast<int32_t>(v);
  }
  for (size_t s = 0; s < stitches.size(); ++s) {
    if (ratios[s] == 0.0F || ratios[s] == 1.0F) {
      const int32_t partner = ratios[s] == 0.0F ? stitches[s][1] : stitches[s][2];
      const int32_t a = find_root(parent, stitches[s][0]);
      const int32_t b = find_root(parent, partner);
      parent[static_cast<size_t>(std::max(a, b))] = std::min(a, b);
    }
  }
  std::vector<int32_t> group(vertex_count);
  for (size_t v = 0; v < vertex_count; ++v) {
    group[v] = find_root(parent, static_cast<int32_t>(v));
  }
  // Groups stitched inside the segment between two groups, keyed by the (sorted) pair.
  std::map<std::pair<int32_t, int32_t>, std::vector<int32_t>> inserted;
  const auto pair_key = [](int32_t a, int32_t b) { return std::make_pair(std::min(a, b), std::max(a, b)); };
  for (size_t s = 0; s < stitches.size(); ++s) {
    if (ratios[s] > 0.0F && ratios[s] < 1.0F) {
      const auto &[i, j, k] = stitches[s];
      inserted[pair_key(group[static_cast<size_t>(j)], group[static_cast<size_t>(k)])].push_back(
          group[static_cast<size_t>(i)]);
    }
  }
  const auto widen = [&](std::vector<int32_t> &set, int32_t a, int32_t b) {
    const auto it = inserted.find(pair_key(a, b));
    if (it != inserted.end()) {
      set.insert(set.end(), it->second.begin(), it->second.end());
    }
  };
  std::vector<std::vector<int32_t>> edge_groups(edges.size());
  std::vector<std::vector<int32_t>> neighbours(vertex_count);
  std::vector<std::vector<int32_t>> group_edges(vertex_count);
  for (size_t e = 0; e < edges.size(); ++e) {
    const int32_t gj = group[static_cast<size_t>(edges[e][0])];
    const int32_t gk = group[static_cast<size_t>(edges[e][1])];
    std::vector<int32_t> &set = edge_groups[e];
    set = {gj, gk};
    widen(set, gj, gk);
    sort_unique_ints(set);
    for (const int32_t g : set) {
      group_edges[static_cast<size_t>(g)].push_back(static_cast<int32_t>(e));
      for (const int32_t other : set) {
        if (other != g) {
          neighbours[static_cast<size_t>(g)].push_back(other);
        }
      }
    }
  }
  std::vector<std::vector<int32_t>> group_faces(vertex_count);
  for (size_t f = 0; f < faces.size(); ++f) {
    std::vector<int32_t> set;
    for (const int32_t v : faces[f]) {
      set.push_back(group[static_cast<size_t>(v)]);
    }
    const std::array<int32_t, 3> g = {set[0], set[1], set[2]};
    widen(set, g[0], g[1]);
    widen(set, g[1], g[2]);
    widen(set, g[2], g[0]);
    sort_unique_ints(set);
    for (const int32_t member : set) {
      group_faces[static_cast<size_t>(member)].push_back(static_cast<int32_t>(f));
    }
  }
  // near[g]: groups within (rings - 1) hops of g, including g.
  std::vector<std::vector<int32_t>> near(vertex_count);
  std::vector<int32_t> mark(vertex_count, -1);
  for (size_t v = 0; v < vertex_count; ++v) {
    if (group[v] != static_cast<int32_t>(v)) {
      continue; // only group roots are used
    }
    std::vector<int32_t> &set = near[v];
    set.push_back(static_cast<int32_t>(v));
    mark[v] = static_cast<int32_t>(v);
    size_t frontier_begin = 0;
    for (int hop = 1; hop < rings; ++hop) {
      const size_t frontier_end = set.size();
      for (size_t i = frontier_begin; i < frontier_end; ++i) {
        for (const int32_t n : neighbours[static_cast<size_t>(set[i])]) {
          if (mark[static_cast<size_t>(n)] != static_cast<int32_t>(v)) {
            mark[static_cast<size_t>(n)] = static_cast<int32_t>(v);
            set.push_back(n);
          }
        }
      }
      frontier_begin = frontier_end;
    }
  }
  ContactFilter filter;
  filter.face_count = faces.size();
  filter.edge_count = edges.size();
  const auto face_count = static_cast<int64_t>(faces.size());
  const auto edge_count = static_cast<int64_t>(edges.size());
  for (size_t v = 0; v < vertex_count; ++v) {
    for (const int32_t u : near[static_cast<size_t>(group[v])]) {
      for (const int32_t f : group_faces[static_cast<size_t>(u)]) {
        filter.vt_keys.push_back(static_cast<int64_t>(v) * face_count + f);
      }
    }
  }
  for (size_t e = 0; e < edges.size(); ++e) {
    for (const int32_t g : edge_groups[e]) {
      for (const int32_t u : near[static_cast<size_t>(g)]) {
        for (const int32_t other : group_edges[static_cast<size_t>(u)]) {
          if (static_cast<size_t>(other) != e) {
            const int64_t lo = std::min<int64_t>(static_cast<int64_t>(e), other);
            const int64_t hi = std::max<int64_t>(static_cast<int64_t>(e), other);
            filter.ee_keys.push_back(lo * edge_count + hi);
          }
        }
      }
    }
  }
  sort_unique(filter.vt_keys);
  sort_unique(filter.ee_keys);
  return filter;
}

} // namespace

ContactFilter ContactFilter::build(const std::vector<std::array<int32_t, 3>> &faces,
                                   const std::vector<std::array<int32_t, 2>> &edges, size_t vertex_count, int rings,
                                   const std::vector<std::array<int32_t, 3>> *stitches,
                                   const std::vector<float> *ratios) {
  if (stitches != nullptr && ratios != nullptr && !stitches->empty() && ratios->size() == stitches->size()) {
    return build_stitched(faces, edges, vertex_count, rings, *stitches, *ratios);
  }
  ContactFilter filter;
  filter.face_count = faces.size();
  filter.edge_count = edges.size();
  std::vector<std::vector<int32_t>> vertex_faces(vertex_count);
  std::vector<std::vector<int32_t>> vertex_edges(vertex_count);
  std::vector<std::vector<int32_t>> neighbours(vertex_count);
  for (size_t f = 0; f < faces.size(); ++f) {
    for (const int32_t v : faces[f]) {
      vertex_faces[static_cast<size_t>(v)].push_back(static_cast<int32_t>(f));
    }
  }
  for (size_t e = 0; e < edges.size(); ++e) {
    const auto a = static_cast<size_t>(edges[e][0]);
    const auto b = static_cast<size_t>(edges[e][1]);
    vertex_edges[a].push_back(static_cast<int32_t>(e));
    vertex_edges[b].push_back(static_cast<int32_t>(e));
    neighbours[a].push_back(edges[e][1]);
    neighbours[b].push_back(edges[e][0]);
  }

  // near[v]: vertices within (rings - 1) hops of v, including v (upstream: eye @ adjacent^(rings-1)).
  std::vector<std::vector<int32_t>> near(vertex_count);
  std::vector<int32_t> mark(vertex_count, -1);
  for (size_t v = 0; v < vertex_count; ++v) {
    std::vector<int32_t> &set = near[v];
    set.push_back(static_cast<int32_t>(v));
    mark[v] = static_cast<int32_t>(v);
    size_t frontier_begin = 0;
    for (int hop = 1; hop < rings; ++hop) {
      const size_t frontier_end = set.size();
      for (size_t i = frontier_begin; i < frontier_end; ++i) {
        for (const int32_t n : neighbours[static_cast<size_t>(set[i])]) {
          if (mark[static_cast<size_t>(n)] != static_cast<int32_t>(v)) {
            mark[static_cast<size_t>(n)] = static_cast<int32_t>(v);
            set.push_back(n);
          }
        }
      }
      frontier_begin = frontier_end;
    }
  }

  const auto face_count = static_cast<int64_t>(faces.size());
  const auto edge_count = static_cast<int64_t>(edges.size());
  for (size_t v = 0; v < vertex_count; ++v) {
    for (const int32_t u : near[v]) {
      for (const int32_t f : vertex_faces[static_cast<size_t>(u)]) {
        filter.vt_keys.push_back(static_cast<int64_t>(v) * face_count + f);
      }
    }
  }
  for (size_t e = 0; e < edges.size(); ++e) {
    for (const int32_t end : edges[e]) {
      for (const int32_t u : near[static_cast<size_t>(end)]) {
        for (const int32_t other : vertex_edges[static_cast<size_t>(u)]) {
          if (static_cast<size_t>(other) != e) {
            const int64_t lo = std::min<int64_t>(static_cast<int64_t>(e), other);
            const int64_t hi = std::max<int64_t>(static_cast<int64_t>(e), other);
            filter.ee_keys.push_back(lo * edge_count + hi);
          }
        }
      }
    }
  }
  sort_unique(filter.vt_keys);
  sort_unique(filter.ee_keys);
  return filter;
}

void detect_contacts(const DetectionInput &input, ContactPairs &out, const Parallel &parallel) {
  const auto &x = *input.positions;
  const auto &faces = *input.faces;
  const auto &edges = *input.edges;
  const float pad_sq = (input.radius + 1e-6F) * (input.radius + 1e-6F);

  static const std::vector<int32_t> kNone;
  const std::vector<int32_t> &large_faces = input.large_faces != nullptr ? *input.large_faces : kNone;
  const std::vector<int32_t> &large_edges = input.large_edges != nullptr ? *input.large_edges : kNone;

  // Vertex-triangle. Large faces stay out of the grid (their size would set its cell).
  std::vector<Aabb> face_boxes(faces.size());
  std::vector<uint8_t> face_large(faces.size(), 0);
  for (const int32_t f : large_faces) {
    face_large[static_cast<size_t>(f)] = 1;
  }
  std::vector<Aabb> grid_face_boxes;
  std::vector<int32_t> grid_faces;
  float face_extent = 0.0F;
  for (size_t f = 0; f < faces.size(); ++f) {
    face_boxes[f] = face_box(x, faces[f]);
    if (face_large[f] == 0) {
      face_extent = std::max(face_extent, face_boxes[f].extent());
      grid_face_boxes.push_back(face_boxes[f]);
      grid_faces.push_back(static_cast<int32_t>(f));
    }
  }
  std::vector<std::vector<int32_t>> vt_rows(x.size());
  const size_t queries = input.query_vertices != nullptr ? input.query_vertices->size() : x.size();
  if (!faces.empty()) {
    const CenterGrid grid(grid_face_boxes, (input.radius + 0.5F * face_extent) * 1.001F + 1e-6F);
    parallel.for_range(queries, [&](size_t begin, size_t end) {
      for (size_t q = begin; q < end; ++q) {
        const size_t v = input.query_vertices != nullptr ? static_cast<size_t>((*input.query_vertices)[q]) : q;
        const Aabb point{x[v], x[v]};
        auto &row = vt_rows[v];
        const auto test = [&](int32_t f) {
          if (aabb_gap_sq(point, face_boxes[static_cast<size_t>(f)]) < pad_sq &&
              vt_hit(input, static_cast<int32_t>(v), f)) {
            row.push_back(f);
          }
        };
        grid.for_each_near(x[v], [&](int32_t slot) { test(grid_faces[static_cast<size_t>(slot)]); });
        if (v < input.simulated_vertices) {
          for (const int32_t f : large_faces) {
            test(f);
          }
        }
        std::sort(row.begin(), row.end());
      }
    });
  }

  // Edge-edge (undirected, e1 < e2).
  std::vector<Aabb> edge_boxes(edges.size());
  std::vector<uint8_t> edge_large(edges.size(), 0);
  for (const int32_t e : large_edges) {
    edge_large[static_cast<size_t>(e)] = 1;
  }
  std::vector<Aabb> grid_edge_boxes;
  std::vector<int32_t> grid_edges;
  float edge_extent = 0.0F;
  for (size_t e = 0; e < edges.size(); ++e) {
    edge_boxes[e] = edge_box(x, edges[e]);
    if (edge_large[e] == 0) {
      edge_extent = std::max(edge_extent, edge_boxes[e].extent());
      grid_edge_boxes.push_back(edge_boxes[e]);
      grid_edges.push_back(static_cast<int32_t>(e));
    }
  }
  std::vector<std::vector<int32_t>> ee_rows(edges.size());
  const size_t owner_edges = std::min(edges.size(), input.simulated_edges); // collider edges own no pairs
  if (!edges.empty()) {
    const CenterGrid grid(grid_edge_boxes, (input.radius + edge_extent) * 1.001F + 1e-6F);
    parallel.for_range(owner_edges, [&](size_t begin, size_t end) {
      for (size_t e = begin; e < end; ++e) {
        auto &row = ee_rows[e];
        const auto test = [&](int32_t other) {
          if (static_cast<size_t>(other) > e &&
              aabb_gap_sq(edge_boxes[e], edge_boxes[static_cast<size_t>(other)]) < pad_sq &&
              ee_hit(input, static_cast<int32_t>(e), other)) {
            row.push_back(other);
          }
        };
        grid.for_each_near(edge_boxes[e].center(), [&](int32_t slot) { test(grid_edges[static_cast<size_t>(slot)]); });
        for (const int32_t other : large_edges) {
          test(other);
        }
        std::sort(row.begin(), row.end());
      }
    });
  }

  flatten(vt_rows, out.vt_vertex, out.vt_face);
  flatten(ee_rows, out.ee_a, out.ee_b);
}

void detect_contacts_brute_force(const DetectionInput &input, ContactPairs &out) {
  out.clear();
  const auto faces = static_cast<int32_t>(input.faces->size());
  const auto edges = static_cast<int32_t>(input.edges->size());
  std::vector<int32_t> all;
  if (input.query_vertices == nullptr) {
    all.resize(input.positions->size());
    for (size_t v = 0; v < all.size(); ++v) {
      all[v] = static_cast<int32_t>(v);
    }
  }
  std::vector<int32_t> queries = input.query_vertices != nullptr ? *input.query_vertices : all;
  std::sort(queries.begin(), queries.end());
  for (const int32_t v : queries) {
    for (int32_t f = 0; f < faces; ++f) {
      if (vt_hit(input, v, f)) {
        out.vt_vertex.push_back(v);
        out.vt_face.push_back(f);
      }
    }
  }
  for (int32_t a = 0; a < edges; ++a) {
    for (int32_t b = a + 1; b < edges; ++b) {
      if (ee_hit(input, a, b)) {
        out.ee_a.push_back(a);
        out.ee_b.push_back(b);
      }
    }
  }
}

size_t count_intersections(const std::vector<Vec3> &positions, const std::vector<std::array<int32_t, 3>> &faces,
                           const std::vector<std::array<int32_t, 2>> &edges, const ContactFilter *filter) {
  if (faces.empty() || edges.empty()) {
    return 0;
  }
  // With a filter: each face's edges (indices into the sorted `edges`; -1 if missing).
  std::vector<std::array<int32_t, 3>> face_edges;
  if (filter != nullptr) {
    face_edges.resize(faces.size());
    for (size_t f = 0; f < faces.size(); ++f) {
      for (size_t c = 0; c < 3; ++c) {
        const int32_t a = faces[f][c];
        const int32_t b = faces[f][(c + 1) % 3];
        const std::array<int32_t, 2> key = {std::min(a, b), std::max(a, b)};
        const auto it = std::lower_bound(edges.begin(), edges.end(), key);
        face_edges[f][c] = it != edges.end() && *it == key ? static_cast<int32_t>(it - edges.begin()) : -1;
      }
    }
  }
  const auto excluded = [&](size_t e, size_t f) {
    return std::any_of(face_edges[f].begin(), face_edges[f].end(), [&](int32_t other) {
      return other >= 0 && filter->excludes_ee(static_cast<int32_t>(e), other);
    });
  };
  std::vector<Aabb> face_boxes(faces.size());
  float face_extent = 0.0F;
  for (size_t f = 0; f < faces.size(); ++f) {
    face_boxes[f] = face_box(positions, faces[f]);
    face_extent = std::max(face_extent, face_boxes[f].extent());
  }
  float edge_extent = 0.0F;
  for (const auto &e : edges) {
    edge_extent = std::max(edge_extent, edge_box(positions, e).extent());
  }
  const CenterGrid grid(face_boxes, 0.5F * (face_extent + edge_extent) * 1.001F + 1e-6F);
  size_t count = 0;
  for (size_t ei = 0; ei < edges.size(); ++ei) {
    const auto &e = edges[ei];
    const Aabb box = edge_box(positions, e);
    grid.for_each_near(box.center(), [&](int32_t f) {
      const auto &face = faces[static_cast<size_t>(f)];
      if (face_has(face, e[0]) || face_has(face, e[1]) || aabb_gap_sq(box, face_boxes[static_cast<size_t>(f)]) > 0.0F) {
        return;
      }
      if (filter != nullptr && excluded(ei, static_cast<size_t>(f))) {
        return;
      }
      if (segment_hits_triangle(positions[static_cast<size_t>(e[0])], positions[static_cast<size_t>(e[1])],
                                positions[static_cast<size_t>(face[0])], positions[static_cast<size_t>(face[1])],
                                positions[static_cast<size_t>(face[2])])) {
        ++count;
      }
    });
  }
  return count;
}

namespace {

// Uniform grid of boxes bucketed by every cell they overlap (cell = the largest box extent, so each
// box touches at most 8 cells); `for_each_overlapping` visits the boxes overlapping a query box,
// each once. A query much larger than the cells (a large collider face) is clamped to the cells the
// boxes occupy.
class OverlapGrid {
public:
  explicit OverlapGrid(const std::vector<Aabb> &boxes) : boxes_(boxes), seen_(boxes.size(), 0) {
    for (const Aabb &b : boxes) {
      cell_ = std::max(cell_, b.extent());
    }
    cell_ = std::max(cell_, 1e-4F);
    for (const Aabb &b : boxes) {
      const std::array<int64_t, 3> lo = cell_of(b.lo);
      const std::array<int64_t, 3> hi = cell_of(b.hi);
      for (size_t k = 0; k < 3; ++k) {
        range_lo_[k] = std::min(range_lo_[k], lo[k]);
        range_hi_[k] = std::max(range_hi_[k], hi[k]);
      }
    }
    for (size_t i = 0; i < boxes.size(); ++i) {
      for_cells(boxes[i], [&](int64_t key) { cells_[key].push_back(static_cast<int32_t>(i)); });
    }
  }

  template <typename F> void for_each_overlapping(const Aabb &query, F &&fn) {
    ++stamp_;
    for_cells(query, [&](int64_t key) {
      const auto it = cells_.find(key);
      if (it == cells_.end()) {
        return;
      }
      for (const int32_t i : it->second) {
        const auto index = static_cast<size_t>(i);
        if (seen_[index] != stamp_ && aabb_gap_sq(query, boxes_[index]) <= 0.0F) {
          seen_[index] = stamp_;
          fn(i);
        }
      }
    });
  }

private:
  [[nodiscard]] std::array<int64_t, 3> cell_of(const Vec3 &p) const {
    return {static_cast<int64_t>(std::floor(p.x / cell_)), static_cast<int64_t>(std::floor(p.y / cell_)),
            static_cast<int64_t>(std::floor(p.z / cell_))};
  }

  template <typename F> void for_cells(const Aabb &box, F &&fn) const {
    std::array<int64_t, 3> lo = cell_of(box.lo);
    std::array<int64_t, 3> hi = cell_of(box.hi);
    for (size_t k = 0; k < 3; ++k) {
      lo[k] = std::max(lo[k], range_lo_[k]);
      hi[k] = std::min(hi[k], range_hi_[k]);
    }
    for (int64_t z = lo[2]; z <= hi[2]; ++z) {
      for (int64_t y = lo[1]; y <= hi[1]; ++y) {
        for (int64_t x = lo[0]; x <= hi[0]; ++x) {
          fn(pack_key(static_cast<int32_t>(x), static_cast<int32_t>(y), static_cast<int32_t>(z)));
        }
      }
    }
  }

  const std::vector<Aabb> &boxes_;
  float cell_ = 0.0F;
  std::array<int64_t, 3> range_lo_ = {INT64_MAX, INT64_MAX, INT64_MAX};
  std::array<int64_t, 3> range_hi_ = {INT64_MIN, INT64_MIN, INT64_MIN};
  std::unordered_map<int64_t, std::vector<int32_t>> cells_;
  std::vector<uint32_t> seen_;
  uint32_t stamp_ = 0;
};

// Edges of `e` through faces of `f`.
size_t edges_through_faces(const std::vector<Vec3> &ex, const std::vector<std::array<int32_t, 2>> &edges,
                           const std::vector<Vec3> &fx, const std::vector<std::array<int32_t, 3>> &faces) {
  if (edges.empty() || faces.empty()) {
    return 0;
  }
  std::vector<Aabb> boxes(edges.size());
  for (size_t e = 0; e < edges.size(); ++e) {
    boxes[e] = edge_box(ex, edges[e]);
  }
  OverlapGrid grid(boxes);
  size_t count = 0;
  for (const auto &f : faces) {
    const Vec3 &a = fx[static_cast<size_t>(f[0])];
    const Vec3 &b = fx[static_cast<size_t>(f[1])];
    const Vec3 &c = fx[static_cast<size_t>(f[2])];
    grid.for_each_overlapping(face_box(fx, f), [&](int32_t e) {
      const auto &edge = edges[static_cast<size_t>(e)];
      if (segment_hits_triangle(ex[static_cast<size_t>(edge[0])], ex[static_cast<size_t>(edge[1])], a, b, c)) {
        ++count;
      }
    });
  }
  return count;
}

} // namespace

size_t count_crossings(const std::vector<Vec3> &a, const std::vector<std::array<int32_t, 3>> &a_faces,
                       const std::vector<std::array<int32_t, 2>> &a_edges, const std::vector<Vec3> &b,
                       const std::vector<std::array<int32_t, 3>> &b_faces,
                       const std::vector<std::array<int32_t, 2>> &b_edges) {
  return edges_through_faces(a, a_edges, b, b_faces) + edges_through_faces(b, b_edges, a, a_faces);
}

} // namespace nedo
