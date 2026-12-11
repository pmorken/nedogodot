#include "cross_contact.h"

#include <algorithm>
#include <cmath>

#include "contact_potential.h"
#include "geometry.h"

namespace nedo {

namespace {

template <typename T> struct CrossPair {
  bool active = false;
  std::array<int32_t, 4> ids{};
  std::array<T, 4> weights{};
  T value{0};     // barrier plus friction work
  Vec3T<T> force; // the gradient factor: corner c takes weights[c] * force
};

// Upstream _cross_contact_pair: pair p < VT count is VT, the rest EE.
template <typename T>
CrossPair<T> cross_pair(const CrossContactPairs &cross, size_t p, const std::vector<std::array<int32_t, 3>> &faces,
                        const std::vector<std::array<int32_t, 2>> &edges, const std::vector<Vec3T<T>> &x,
                        const std::vector<Vec3T<T>> &previous, const CrossContactParams &params) {
  CrossPair<T> out;
  const T radius = T(params.radius);
  const auto at = [&](int32_t i) -> const Vec3T<T> & { return x[static_cast<size_t>(i)]; };
  Vec3T<T> separation;
  const size_t vt = cross.pairs.vt_count();
  if (p < vt) {
    const auto &face = faces[static_cast<size_t>(cross.pairs.vt_face[p])];
    out.ids = {cross.pairs.vt_vertex[p], face[0], face[1], face[2]};
    const Vec3T<T> &point = at(out.ids[0]);
    const Vec3T<T> &a = at(out.ids[1]);
    const Vec3T<T> &b = at(out.ids[2]);
    const Vec3T<T> &c = at(out.ids[3]);
    const Vec3T<T> gap = vmax(vmax(vmin(a, vmin(b, c)) - point, point - vmax(a, vmax(b, c))), Vec3T<T>{});
    if (dot(gap, gap) >= radius * radius) {
      return out;
    }
    const ClosestPoint<T> cp = triangle_closest_point(a, b, c, point);
    separation = point - cp.point;
    out.weights = {T(1), -cp.bary.x, -cp.bary.y, -cp.bary.z};
  } else {
    const auto &first = edges[static_cast<size_t>(cross.pairs.ee_a[p - vt])];
    const auto &second = edges[static_cast<size_t>(cross.pairs.ee_b[p - vt])];
    out.ids = {first[0], first[1], second[0], second[1]};
    const Vec3T<T> &a = at(out.ids[0]);
    const Vec3T<T> &b = at(out.ids[1]);
    const Vec3T<T> &c = at(out.ids[2]);
    const Vec3T<T> &d = at(out.ids[3]);
    const Vec3T<T> gap = vmax(vmax(vmin(a, b) - vmax(c, d), vmin(c, d) - vmax(a, b)), Vec3T<T>{});
    if (dot(gap, gap) >= radius * radius) {
      return out;
    }
    const EdgeEdgeClosest<T> st = closest_point_edge_edge(a, b, c, d, T(params.edge_epsilon));
    out.weights = {T(1) - st.s, st.s, st.t - T(1), -st.t};
    separation = (a + st.s * (b - a)) - (c + st.t * (d - c));
  }
  const T distance = length(separation);
  if (distance <= T(1e-9) || distance >= radius) {
    return out;
  }
  const Vec3T<T> normal = separation / distance;
  const ContactPotential<T> cp = contact_potential(distance, radius, T(params.stiffness));
  Vec3T<T> slip;
  for (size_t corner = 0; corner < 4; ++corner) {
    const auto id = static_cast<size_t>(out.ids[corner]);
    slip += out.weights[corner] * (x[id] - previous[id]);
  }
  const FrictionWork<T> fw = friction_work(slip, normal, T(params.friction) * cp.load, T(params.friction_epsilon));
  out.active = true;
  out.value = cp.value + fw.value;
  out.force = fw.gradient - cp.load * normal;
  return out;
}

} // namespace

CrossContactPairs CrossContactPairs::select(const ContactPairs &snapshot, size_t simulated_vertices,
                                            size_t simulated_faces, size_t simulated_edges) {
  CrossContactPairs out;
  out.simulated_vertices = simulated_vertices;
  for (size_t p = 0; p < snapshot.vt_count(); ++p) {
    if (static_cast<size_t>(snapshot.vt_vertex[p]) >= simulated_vertices &&
        static_cast<size_t>(snapshot.vt_face[p]) < simulated_faces) {
      out.pairs.vt_vertex.push_back(snapshot.vt_vertex[p]);
      out.pairs.vt_face.push_back(snapshot.vt_face[p]);
    }
  }
  for (size_t p = 0; p < snapshot.ee_count(); ++p) {
    if (static_cast<size_t>(snapshot.ee_a[p]) < simulated_edges &&
        static_cast<size_t>(snapshot.ee_b[p]) >= simulated_edges) {
      out.pairs.ee_a.push_back(snapshot.ee_a[p]);
      out.pairs.ee_b.push_back(snapshot.ee_b[p]);
    }
  }
  return out;
}

template <typename T>
void cross_contact_gradient(const CrossContactPairs &cross, const std::vector<std::array<int32_t, 3>> &faces,
                            const std::vector<std::array<int32_t, 2>> &edges, const std::vector<Vec3T<T>> &x,
                            const std::vector<Vec3T<T>> &previous, const CrossContactParams &params,
                            std::vector<Vec3T<T>> &gradient) {
  const size_t count = cross.pairs.vt_count() + cross.pairs.ee_count();
  for (size_t p = 0; p < count; ++p) {
    const CrossPair<T> pair = cross_pair(cross, p, faces, edges, x, previous, params);
    if (!pair.active) {
      continue;
    }
    for (size_t corner = 0; corner < 4; ++corner) {
      const auto id = static_cast<size_t>(pair.ids[corner]);
      if (id < cross.simulated_vertices) {
        gradient[id] += pair.weights[corner] * pair.force;
      }
    }
  }
}

template <typename T>
double cross_contact_energy(const CrossContactPairs &cross, const std::vector<std::array<int32_t, 3>> &faces,
                            const std::vector<std::array<int32_t, 2>> &edges, const std::vector<Vec3T<T>> &x,
                            const std::vector<Vec3T<T>> &previous, const CrossContactParams &params) {
  double total = 0.0;
  const size_t count = cross.pairs.vt_count() + cross.pairs.ee_count();
  for (size_t p = 0; p < count; ++p) {
    const CrossPair<T> pair = cross_pair(cross, p, faces, edges, x, previous, params);
    if (pair.active) {
      total += static_cast<double>(pair.value);
    }
  }
  return total;
}

template void cross_contact_gradient<float>(const CrossContactPairs &, const std::vector<std::array<int32_t, 3>> &,
                                            const std::vector<std::array<int32_t, 2>> &, const std::vector<Vec3> &,
                                            const std::vector<Vec3> &, const CrossContactParams &, std::vector<Vec3> &);
template void cross_contact_gradient<double>(const CrossContactPairs &, const std::vector<std::array<int32_t, 3>> &,
                                             const std::vector<std::array<int32_t, 2>> &, const std::vector<Vec3d> &,
                                             const std::vector<Vec3d> &, const CrossContactParams &,
                                             std::vector<Vec3d> &);
template double cross_contact_energy<float>(const CrossContactPairs &, const std::vector<std::array<int32_t, 3>> &,
                                            const std::vector<std::array<int32_t, 2>> &, const std::vector<Vec3> &,
                                            const std::vector<Vec3> &, const CrossContactParams &);
template double cross_contact_energy<double>(const CrossContactPairs &, const std::vector<std::array<int32_t, 3>> &,
                                             const std::vector<std::array<int32_t, 2>> &, const std::vector<Vec3d> &,
                                             const std::vector<Vec3d> &, const CrossContactParams &);

} // namespace nedo
