// Cloth self-contact terms for VT / EE pairs (upstream: nedo/energy/kernels.py
// _vt_cull_and_closest, _ee_cull_and_closest, _cloth_contact_terms, _resolve_cloth_pair).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "cloth_model.h"
#include "contact_detection.h"
#include "contact_potential.h"
#include "geometry.h"
#include "vec3.h"

namespace nedo::contact {

template <typename T> struct PairGeometry {
  bool hit = false;
  Vec3T<T> separation;          // sum_c weights[c] * x[ids[c]]
  std::array<int32_t, 4> ids{}; // VT: (v, a, b, c); EE: (a0, a1, b0, b1)
  std::array<T, 4> weights{};   // VT: (1, -u, -v, -w); EE: (1 - s, s, t - 1, -t)
};

template <typename T> T max_abs_t(const Vec3T<T> &v) {
  return std::max({std::fabs(v.x), std::fabs(v.y), std::fabs(v.z)});
}

template <typename T> T cutoff_for(T radius, T magnitude) {
  return radius + T(40) * T(separation_eps(static_cast<float>(magnitude)));
}

// Conservative AABB / plane culls, then the exact closest point.
template <typename T>
PairGeometry<T> resolve_vt(const std::vector<Vec3T<T>> &x, const ClothModel &model, int32_t vertex, int32_t face,
                           T radius) {
  PairGeometry<T> out;
  const auto &f = model.faces[static_cast<size_t>(face)];
  out.ids = {vertex, f[0], f[1], f[2]};
  const Vec3T<T> &point = x[static_cast<size_t>(vertex)];
  const Vec3T<T> &a = x[static_cast<size_t>(f[0])];
  const Vec3T<T> &b = x[static_cast<size_t>(f[1])];
  const Vec3T<T> &c = x[static_cast<size_t>(f[2])];
  const Vec3T<T> lower = vmin(a, vmin(b, c));
  const Vec3T<T> upper = vmax(a, vmax(b, c));
  const T magnitude = std::max({T(1), max_abs_t(point), max_abs_t(lower), max_abs_t(upper)});
  const T cutoff = cutoff_for(radius, magnitude);
  const Vec3T<T> gap = vmax(vmax(lower - point, point - upper), Vec3T<T>{});
  if (dot(gap, gap) > cutoff * cutoff) {
    return out;
  }
  const Vec3T<T> ab = b - a;
  const Vec3T<T> ac = c - a;
  const Vec3T<T> axis = cross(ab, ac);
  const T axis_sq = length_sq(axis);
  const T edge_sq = std::max({length_sq(ab), length_sq(ac), length_sq(c - b)});
  const T point_axis = dot(point - a, axis);
  const T b_axis = dot(ab, axis);
  const T c_axis = dot(ac, axis);
  const T lower_axis = std::min({T(0), b_axis, c_axis});
  const T upper_axis = std::max({T(0), b_axis, c_axis});
  const T separation_axis = std::max({T(0), lower_axis - point_axis, point_axis - upper_axis});
  if (axis_sq > T(1e-6) * edge_sq * edge_sq && separation_axis * separation_axis > cutoff * cutoff * axis_sq) {
    return out;
  }
  const ClosestPoint<T> cp = triangle_closest_point(a, b, c, point);
  out.hit = true;
  out.separation = point - cp.point;
  out.weights = {T(1), -cp.bary.x, -cp.bary.y, -cp.bary.z};
  return out;
}

template <typename T>
PairGeometry<T> resolve_ee(const std::vector<Vec3T<T>> &x, const ClothModel &model, int32_t e1, int32_t e2, T radius,
                           T edge_epsilon) {
  PairGeometry<T> out;
  const auto &first = model.edges[static_cast<size_t>(e1)];
  const auto &second = model.edges[static_cast<size_t>(e2)];
  out.ids = {first[0], first[1], second[0], second[1]};
  const Vec3T<T> &a = x[static_cast<size_t>(first[0])];
  const Vec3T<T> &b = x[static_cast<size_t>(first[1])];
  const Vec3T<T> &c = x[static_cast<size_t>(second[0])];
  const Vec3T<T> &d = x[static_cast<size_t>(second[1])];
  const Vec3T<T> lower1 = vmin(a, b);
  const Vec3T<T> upper1 = vmax(a, b);
  const Vec3T<T> lower2 = vmin(c, d);
  const Vec3T<T> upper2 = vmax(c, d);
  const T magnitude = std::max({T(1), max_abs_t(lower1), max_abs_t(upper1), max_abs_t(lower2), max_abs_t(upper2)});
  const T cutoff = cutoff_for(radius, magnitude);
  const Vec3T<T> gap = vmax(vmax(lower1 - upper2, lower2 - upper1), Vec3T<T>{});
  if (dot(gap, gap) > cutoff * cutoff) {
    return out;
  }
  const Vec3T<T> ab = b - a;
  const Vec3T<T> cd = d - c;
  const Vec3T<T> axis = cross(ab, cd);
  const T axis_sq = length_sq(axis);
  const T b_axis = dot(ab, axis);
  const T c_axis = dot(c - a, axis);
  const T d_axis = dot(d - a, axis);
  const T separation_axis = std::max(
      {T(0), std::min(T(0), b_axis) - std::max(c_axis, d_axis), std::min(c_axis, d_axis) - std::max(T(0), b_axis)});
  if (axis_sq > T(1e-8) * length_sq(ab) * length_sq(cd) &&
      separation_axis * separation_axis > cutoff * cutoff * axis_sq) {
    return out;
  }
  const EdgeEdgeClosest<T> st = closest_point_edge_edge(a, b, c, d, edge_epsilon);
  out.hit = true;
  out.separation = (a + st.s * ab) - (c + st.t * cd);
  out.weights = {T(1) - st.s, st.s, st.t - T(1), -st.t};
  return out;
}

template <typename T> struct Terms {
  bool active = false;
  T value{0};     // barrier energy; carries a non-finite distance through when inactive
  T work{0};      // friction work
  Vec3T<T> force; // -load * normal
  Vec3T<T> slip_gradient;
};

template <typename T>
Terms<T> contact_terms(const PairGeometry<T> &pair, const std::vector<Vec3T<T>> &x,
                       const std::vector<Vec3T<T>> &current, T radius, T stiffness, T friction, T epsilon) {
  Terms<T> out;
  const T distance = length(pair.separation);
  if (!std::isfinite(distance)) {
    out.value = distance;
    return out;
  }
  if (distance >= radius) {
    return out;
  }
  const ContactPotential<T> cp = contact_potential(distance, radius, stiffness);
  T load = cp.load;
  Vec3T<T> normal;
  if (distance > T(0)) {
    normal = pair.separation / distance;
  } else {
    load = T(0);
  }
  Vec3T<T> relative;
  for (size_t corner = 0; corner < 4; ++corner) {
    const auto id = static_cast<size_t>(pair.ids[corner]);
    relative += pair.weights[corner] * (x[id] - current[id]);
  }
  const FrictionWork<T> fw = friction_work(relative, normal, friction * load, epsilon);
  out.active = true;
  out.value = cp.value;
  out.work = fw.value;
  out.force = -load * normal;
  out.slip_gradient = fw.gradient;
  return out;
}

// Visits every VT pair then every EE pair that survives the culls.
template <typename T, typename F>
void for_each_pair(const ClothModel &model, const std::vector<Vec3T<T>> &x, const ContactPairs &pairs, T radius,
                   T edge_epsilon, F &&fn) {
  for (size_t p = 0; p < pairs.vt_count(); ++p) {
    const PairGeometry<T> g = resolve_vt(x, model, pairs.vt_vertex[p], pairs.vt_face[p], radius);
    if (g.hit) {
      fn(g);
    }
  }
  for (size_t p = 0; p < pairs.ee_count(); ++p) {
    const PairGeometry<T> g = resolve_ee(x, model, pairs.ee_a[p], pairs.ee_b[p], radius, edge_epsilon);
    if (g.hit) {
      fn(g);
    }
  }
}

} // namespace nedo::contact
