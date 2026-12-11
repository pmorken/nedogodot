// SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
// SPDX-License-Identifier: Apache-2.0
// Ported from NeDO (nedo/collision/dat.py, separators.py), itself adapted from Newton.
#include "dat.h"

#include <algorithm>
#include <cmath>

#include "geometry.h"

namespace nedo {

namespace separators {

namespace {

constexpr float kSmallLenEps = 1.0e-9F;
constexpr float kMarginScale = 1.0F / 0.94F; // slack for division_plane's 5% minimum ratio

struct Certified {
  bool valid = false;
  Vec3 n;
  Vec3 support;
  float gap = 0.0F;
};

// Is `raw_n` a separating axis with all `pos` vertices strictly on its positive side of all `neg`?
template <size_t P, size_t N>
Certified certify(const Vec3 &raw_n, const std::array<Vec3, P> &pos, size_t pos_n, const std::array<Vec3, N> &neg,
                  size_t neg_n) {
  const float len = length(raw_n);
  if (len <= kSmallLenEps) {
    return {false, Vec3{}, neg[0], 0.0F};
  }
  const Vec3 n = raw_n / len;
  const Vec3 origin = neg[0];
  float pos_min = dot(n, pos[0] - origin);
  for (size_t i = 1; i < pos_n; ++i) {
    pos_min = std::min(pos_min, dot(n, pos[i] - origin));
  }
  Vec3 neg_support = neg[0];
  float neg_max = 0.0F;
  for (size_t i = 1; i < neg_n; ++i) {
    const float proj = dot(n, neg[i] - origin);
    if (proj > neg_max) {
      neg_max = proj;
      neg_support = neg[i];
    }
  }
  const float gap = pos_min - neg_max;
  return {gap > 0.0F, n, neg_support, gap};
}

template <size_t P, size_t N>
Certified certify_unoriented(const Vec3 &axis, const std::array<Vec3, P> &pos, size_t pos_n,
                             const std::array<Vec3, N> &neg, size_t neg_n) {
  const Certified first = certify(axis, pos, pos_n, neg, neg_n);
  if (first.valid) {
    return first;
  }
  return certify(-axis, pos, pos_n, neg, neg_n);
}

Vec3 feature_cross(const Vec3 &u, const Vec3 &v) {
  const float u2 = length_sq(u);
  const float v2 = length_sq(v);
  if (u2 <= kSmallLenEps * kSmallLenEps || v2 <= kSmallLenEps * kSmallLenEps) {
    return {};
  }
  const Vec3 c = cross(u, v);
  const float c2 = length_sq(c);
  if (c2 <= 1.0e-8F * u2 * v2) {
    return {};
  }
  return c / std::sqrt(c2);
}

Vec3 closest_on_segment(const Vec3 &p, const Vec3 &a, const Vec3 &b) {
  const Vec3 d = b - a;
  const float d2 = length_sq(d);
  if (d2 <= kSmallLenEps * kSmallLenEps) {
    return a;
  }
  if (length_sq(p - a) <= length_sq(p - b)) {
    const float t = std::clamp(dot(p - a, d) / d2, 0.0F, 1.0F);
    return a + t * d;
  }
  const float t = std::clamp(dot(p - b, -d) / d2, 0.0F, 1.0F);
  return b - t * d;
}

Certified vt_separator(const Vec3 &v, const Vec3 &a, const Vec3 &b, const Vec3 &c, float eps) {
  const std::array<Vec3, 1> pv = {v};
  const std::array<Vec3, 3> tri = {a, b, c};
  const Vec3 closest = triangle_closest_point(a, b, c, v).point;
  Certified best = certify_unoriented(v - closest, pv, 1, tri, 3);
  if (best.valid && best.gap >= 2.0F * eps) {
    return best;
  }
  if (!best.valid) {
    best = {false, Vec3{}, a, 0.0F};
  }
  const Vec3 face_n = feature_cross(b - a, c - a);
  const std::array<Vec3, 4> axes = {face_n, cross(face_n, b - a), cross(face_n, c - a), cross(face_n, c - b)};
  for (const Vec3 &axis : axes) {
    const Certified candidate = certify_unoriented(axis, pv, 1, tri, 3);
    if (candidate.valid && candidate.gap > best.gap) {
      best = candidate;
    }
  }
  return best;
}

Certified ee_separator(const Vec3 &a0, const Vec3 &a1, const Vec3 &b0, const Vec3 &b1, float eps) {
  const std::array<Vec3, 2> ea = {a0, a1};
  const std::array<Vec3, 2> eb = {b0, b1};
  const Vec3 da = a1 - a0;
  const Vec3 db = b1 - b0;
  const EdgeEdgeClosest<float> st = closest_point_edge_edge(a0, a1, b0, b1, kSmallLenEps * kSmallLenEps);
  const Vec3 axis0 = a0 + st.s * da - b0 - st.t * db;

  Certified best = certify_unoriented(axis0, ea, 2, eb, 2);
  if (best.valid && best.gap >= 2.0F * eps) {
    return best;
  }
  if (!best.valid) {
    best.gap = 0.0F; // keep n / support as upstream does; only a positive gap can win below
  }
  const float da2 = length_sq(da);
  const float db2 = length_sq(db);
  const float tiny = kSmallLenEps * kSmallLenEps;
  const std::array<Vec3, 7> axes = {
      feature_cross(db, da),
      a0 - closest_on_segment(a0, b0, b1),
      a1 - closest_on_segment(a1, b0, b1),
      closest_on_segment(b0, a0, a1) - b0,
      closest_on_segment(b1, a0, a1) - b1,
      da2 > tiny ? axis0 - (dot(axis0, da) / da2) * da : Vec3{},
      db2 > tiny ? axis0 - (dot(axis0, db) / db2) * db : Vec3{},
  };
  for (const Vec3 &axis : axes) {
    const Certified candidate = certify_unoriented(axis, ea, 2, eb, 2);
    if (candidate.valid && candidate.gap > best.gap) {
      best = candidate;
    }
  }
  return best;
}

Vec3 division_point(const Vec3 &n, const Vec3 &neg_support, float gap, float pos_approach, float neg_approach,
                    float eps) {
  float ratio = 0.5F;
  if (gap >= 2.0F * eps) {
    const float total = pos_approach + neg_approach;
    if (total > 0.0F) {
      ratio = neg_approach / total;
    }
    const float lo = std::max(0.05F, eps / gap);
    ratio = std::clamp(ratio, lo, 1.0F - lo);
  }
  return neg_support + (ratio * gap) * n;
}

float pair_eps(const Vec3 &a, const Vec3 &b, const Vec3 &c, const Vec3 &d) {
  const float first = std::max(max_abs(a), max_abs(b));
  const float second = std::max(max_abs(c), max_abs(d));
  return separation_eps(std::max({1.0F, first, second}));
}

} // namespace

Plane vt_division_plane(const Vec3 &v, const Vec3 &dv, const Vec3 &t0, const Vec3 &dt0, const Vec3 &t1, const Vec3 &dt1,
                        const Vec3 &t2, const Vec3 &dt2) {
  const float eps = pair_eps(v, t0, t1, t2);
  const Certified sep = vt_separator(v, t0, t1, t2, eps);
  if (sep.gap <= 0.0F) {
    return {false, Vec3{}, v, eps};
  }
  const float v_approach = std::max(-dot(sep.n, dv), 0.0F);
  const float t_approach = std::max({dot(sep.n, dt0), dot(sep.n, dt1), dot(sep.n, dt2), 0.0F});
  return {true, sep.n, division_point(sep.n, sep.support, sep.gap, v_approach, t_approach, eps), eps};
}

Plane ee_division_plane(const Vec3 &a0, const Vec3 &da0, const Vec3 &a1, const Vec3 &da1, const Vec3 &b0,
                        const Vec3 &db0, const Vec3 &b1, const Vec3 &db1) {
  const float eps = pair_eps(a0, a1, b0, b1);
  const Certified sep = ee_separator(a0, a1, b0, b1, eps);
  if (sep.gap <= 0.0F) {
    return {false, Vec3{}, a0, eps};
  }
  const float a_approach = std::max({-dot(sep.n, da0), -dot(sep.n, da1), 0.0F});
  const float b_approach = std::max({dot(sep.n, db0), dot(sep.n, db1), 0.0F});
  return {true, sep.n, division_point(sep.n, sep.support, sep.gap, a_approach, b_approach, eps), eps};
}

float plane_truncation_t(const Vec3 &v, const Vec3 &dv, const Vec3 &n, const Vec3 &d, float gamma, float min_dist) {
  const float s0 = dot(n, v - d) - min_dist;
  const float s1 = s0 + dot(n, dv);
  if (s0 < 0.0F) {
    return s1 >= s0 ? 1.0F : 0.0F;
  }
  if (s1 >= 0.0F) {
    return 1.0F;
  }
  return std::clamp(s0 / (s0 - s1) * gamma, 0.0F, 1.0F);
}

} // namespace separators

namespace {

using Bounds = std::array<Vec3, 2>;

Bounds expand_box(const Vec3 &lo, const Vec3 &hi, float motion) {
  const float scale = std::max({1.0F, max_abs(lo), max_abs(hi)});
  const Vec3 span = hi - lo;
  const float extent = std::max({span.x, span.y, span.z});
  const float pad =
      (motion + 24.0F * separation_eps(scale) + 0.01F * extent) * separators::kMarginScale + 1.0e-5F * scale;
  return {lo - Vec3(pad), hi + Vec3(pad)};
}

bool separated(const Bounds &a, const Bounds &b) {
  return a[1].x < b[0].x || b[1].x < a[0].x || a[1].y < b[0].y || b[1].y < a[0].y || a[1].z < b[0].z || b[1].z < a[0].z;
}

bool all_static(const std::vector<Vec3> &d, int32_t a, int32_t b, int32_t c, int32_t e) {
  return length_sq(d[static_cast<size_t>(a)]) == 0.0F && length_sq(d[static_cast<size_t>(b)]) == 0.0F &&
         length_sq(d[static_cast<size_t>(c)]) == 0.0F && length_sq(d[static_cast<size_t>(e)]) == 0.0F;
}

} // namespace

DatResult Dat::project(const std::vector<std::array<int32_t, 3>> &faces,
                       const std::vector<std::array<int32_t, 2>> &edges, const ContactSnapshot &snapshot,
                       const std::vector<Vec3> &proposed, const std::vector<Vec3> &current, std::vector<Vec3> &out,
                       size_t refresh_vertices) {
  const size_t n = current.size();
  displacement_.resize(n);
  vertex_bounds_.resize(n);
  fractions_.assign(n, 1.0F);
  for (size_t i = 0; i < n; ++i) {
    displacement_[i] = proposed[i] - current[i];
    vertex_bounds_[i] = expand_box(current[i], current[i], length(displacement_[i]));
  }

  const ContactPairs &pairs = snapshot.pairs;
  const float gamma = params_.gamma;
  auto clip = [&](int32_t vertex, const Vec3 &normal, const separators::Plane &plane) {
    const auto v = static_cast<size_t>(vertex);
    const float t = separators::plane_truncation_t(current[v], displacement_[v], normal, plane.point, gamma, plane.eps);
    if (t < 1.0F) {
      fractions_[v] = std::min(fractions_[v], t);
    }
  };

  if (pairs.vt_count() > 0) {
    face_bounds_.resize(faces.size());
    for (size_t f = 0; f < faces.size(); ++f) {
      const auto &face = faces[f];
      const Vec3 &a = current[static_cast<size_t>(face[0])];
      const Vec3 &b = current[static_cast<size_t>(face[1])];
      const Vec3 &c = current[static_cast<size_t>(face[2])];
      const float motion = std::sqrt(std::max({length_sq(displacement_[static_cast<size_t>(face[0])]),
                                               length_sq(displacement_[static_cast<size_t>(face[1])]),
                                               length_sq(displacement_[static_cast<size_t>(face[2])])}));
      face_bounds_[f] = expand_box(vmin(a, vmin(b, c)), vmax(a, vmax(b, c)), motion);
    }
    for (size_t p = 0; p < pairs.vt_count(); ++p) {
      const int32_t v = pairs.vt_vertex[p];
      const auto f = static_cast<size_t>(pairs.vt_face[p]);
      if (separated(vertex_bounds_[static_cast<size_t>(v)], face_bounds_[f])) {
        continue;
      }
      const auto &face = faces[f];
      if (all_static(displacement_, v, face[0], face[1], face[2])) {
        continue;
      }
      const auto at = [&](int32_t i) { return current[static_cast<size_t>(i)]; };
      const auto dd = [&](int32_t i) { return displacement_[static_cast<size_t>(i)]; };
      const separators::Plane plane = separators::vt_division_plane(at(v), dd(v), at(face[0]), dd(face[0]), at(face[1]),
                                                                    dd(face[1]), at(face[2]), dd(face[2]));
      if (plane.valid) {
        clip(v, plane.normal, plane);
        clip(face[0], -plane.normal, plane);
        clip(face[1], -plane.normal, plane);
        clip(face[2], -plane.normal, plane);
      }
    }
  }

  if (pairs.ee_count() > 0) {
    edge_bounds_.resize(edges.size());
    for (size_t e = 0; e < edges.size(); ++e) {
      const auto &edge = edges[e];
      const Vec3 &a = current[static_cast<size_t>(edge[0])];
      const Vec3 &b = current[static_cast<size_t>(edge[1])];
      const float motion = std::sqrt(std::max(length_sq(displacement_[static_cast<size_t>(edge[0])]),
                                              length_sq(displacement_[static_cast<size_t>(edge[1])])));
      edge_bounds_[e] = expand_box(vmin(a, b), vmax(a, b), motion);
    }
    for (size_t p = 0; p < pairs.ee_count(); ++p) {
      const auto ea = static_cast<size_t>(pairs.ee_a[p]);
      const auto eb = static_cast<size_t>(pairs.ee_b[p]);
      if (separated(edge_bounds_[ea], edge_bounds_[eb])) {
        continue;
      }
      const auto &first = edges[ea];
      const auto &second = edges[eb];
      if (all_static(displacement_, first[0], first[1], second[0], second[1])) {
        continue;
      }
      const auto at = [&](int32_t i) { return current[static_cast<size_t>(i)]; };
      const auto dd = [&](int32_t i) { return displacement_[static_cast<size_t>(i)]; };
      const separators::Plane plane =
          separators::ee_division_plane(at(first[0]), dd(first[0]), at(first[1]), dd(first[1]), at(second[0]),
                                        dd(second[0]), at(second[1]), dd(second[1]));
      if (plane.valid) {
        clip(first[0], plane.normal, plane);
        clip(first[1], plane.normal, plane);
        clip(second[0], -plane.normal, plane);
        clip(second[1], -plane.normal, plane);
      }
    }
  }

  // Apply fractions, then the motion budget around the snapshot reference.
  DatResult result;
  const float radius = params_.budget_radius();
  const float refresh_radius = radius * (1.0F - 1e-6F);
  out.resize(n);
  steps_.resize(n);
  for (size_t i = 0; i < n; ++i) {
    const Vec3 &point = current[i];
    const Vec3 direction = displacement_[i] * fractions_[i];
    const Vec3 offset = point - snapshot.reference[i];
    const float a = dot(direction, direction);
    const float b = 2.0F * dot(offset, direction);
    const float c = dot(offset, offset) - radius * radius;
    float budget = 1.0F;
    if (length(offset + direction) > radius && a > 0.0F) {
      const float disc = std::sqrt(std::max(b * b - 4.0F * a * c, 0.0F));
      // Avoid cancellation for small outward steps.
      const float root =
          b >= 0.0F ? -2.0F * c / std::max(b + disc, 1.0e-30F) : (-b + disc) / std::max(2.0F * a, 1.0e-30F);
      budget = std::clamp(root, 0.0F, 1.0F);
    }
    out[i] = point + direction * budget;
    steps_[i] = fractions_[i] * budget;
    if (i < refresh_vertices && (budget < 1.0F || length(out[i] - snapshot.reference[i]) >= refresh_radius)) {
      result.needs_refresh = true;
    }
    if (fractions_[i] < 1.0F) {
      ++result.truncated_vertices;
    }
  }
  return result;
}

} // namespace nedo
