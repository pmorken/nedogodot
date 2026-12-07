// Geometric primitives shared by contact detection, contact energy and DAT
// (upstream: nedo/collision/body.py triangle_closest_point, collision/separators.py,
// warp's closest_point_edge_edge).
#pragma once

#include <algorithm>
#include <cmath>

#include "vec3.h"

namespace nedo {

template <typename T> struct ClosestPoint {
  Vec3T<T> point;
  Vec3T<T> bary; // weights of (a, b, c)
};

// Closest point on triangle (a, b, c) to p, with barycentric weights. Exact port of upstream:
// interior projection when inside, otherwise the best of the three edges.
template <typename T>
ClosestPoint<T> triangle_closest_point(const Vec3T<T> &a, const Vec3T<T> &b, const Vec3T<T> &c, const Vec3T<T> &p) {
  const Vec3T<T> ab = b - a;
  const Vec3T<T> ac = c - a;
  const Vec3T<T> normal = cross(ab, ac);
  const T area_sq = length_sq(normal);
  if (area_sq > T(0)) {
    const T v = dot(cross(p - a, ac), normal) / area_sq;
    const T w = dot(cross(ab, p - a), normal) / area_sq;
    const T u = T(1) - v - w;
    if (std::min(u, std::min(v, w)) >= T(0)) {
      return {a + v * ab + w * ac, {u, v, w}};
    }
  }
  const Vec3T<T> vertices[3] = {a, b, c};
  ClosestPoint<T> best{a, {T(1), T(0), T(0)}};
  T best_dist = length_sq(p - a);
  for (int i = 0; i < 3; ++i) {
    const int j = (i + 1) % 3;
    const Vec3T<T> edge = vertices[j] - vertices[i];
    const T len_sq = length_sq(edge);
    if (len_sq > T(0)) {
      const T t = std::clamp(dot(p - vertices[i], edge) / len_sq, T(0), T(1));
      const Vec3T<T> point = vertices[i] + t * edge;
      const T dist = length_sq(p - point);
      if (dist < best_dist) {
        best_dist = dist;
        best.point = point;
        best.bary = Vec3T<T>{};
        best.bary[i] = T(1) - t;
        best.bary[j] = t;
      }
    }
  }
  return best;
}

// a*b - c*d with one rounding error (Kahan's FMA trick), as in warp.
template <typename T> T diff_product(T a, T b, T c, T d) {
  const T cd = c * d;
  const T err = std::fma(-c, d, cd);
  const T dop = std::fma(a, b, -cd);
  return dop + err;
}

template <typename T> struct EdgeEdgeClosest {
  T s{0};    // parameter on edge 1 (p1 -> q1)
  T t{0};    // parameter on edge 2 (p2 -> q2)
  T dist{0}; // distance between the closest points
};

// Closest points between segments [p1, q1] and [p2, q2]; port of warp::closest_point_edge_edge.
// `epsilon` is compared against squared edge lengths to detect degenerate edges.
template <typename T>
EdgeEdgeClosest<T> closest_point_edge_edge(const Vec3T<T> &p1, const Vec3T<T> &q1, const Vec3T<T> &p2,
                                           const Vec3T<T> &q2, T epsilon) {
  const Vec3T<T> d1 = q1 - p1;
  const Vec3T<T> d2 = q2 - p2;
  const Vec3T<T> r = p1 - p2;
  const T a = dot(d1, d1);
  const T e = dot(d2, d2);
  const T f = dot(d2, r);
  T s = T(0);
  T t = T(0);
  const bool degen1 = a <= epsilon;
  const bool degen2 = e <= epsilon;
  if (degen1 && degen2) {
    // both points
  } else if (degen1) {
    t = std::clamp(f / e, T(0), T(1));
  } else if (degen2) {
    s = std::clamp(-dot(d1, r) / a, T(0), T(1));
  } else {
    const T c = dot(d1, r);
    const T b = dot(d1, d2);
    const T denom = diff_product(a, e, b, b);
    const T s_init = denom > T(0) ? std::clamp(diff_product(b, f, c, e) / denom, T(0), T(1)) : T(0);
    const T t_init = (b * s_init + f) / e;
    if (t_init < T(0)) {
      s = std::clamp(-c / a, T(0), T(1));
    } else if (t_init > T(1)) {
      s = std::clamp((b - c) / a, T(0), T(1));
      t = T(1);
    } else {
      s = s_init;
      t = t_init;
    }
  }
  return {s, t, length((p2 + t * d2) - (p1 + s * d1))};
}

// Separation tolerance at coordinate magnitude `scale` (upstream separators.separation_eps).
inline float separation_eps(float scale) {
  constexpr float kSeparationEps = 1.0e-6F;
  constexpr float kFp32Eps = 1.1920929e-7F;
  constexpr float kUlpFactor = 4.0F;
  return std::max(kSeparationEps, kUlpFactor * kFp32Eps * scale);
}

inline float max_abs(const Vec3 &v) { return std::max(std::fabs(v.x), std::max(std::fabs(v.y), std::fabs(v.z))); }

} // namespace nedo
