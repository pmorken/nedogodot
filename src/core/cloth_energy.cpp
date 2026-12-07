#include "cloth_energy.h"

#include <algorithm>
#include <cmath>

#include "cloth_contact.h"
#include "contact_potential.h"

namespace nedo {

namespace {

// C^1 extension threshold for the squared area ratio (upstream: 1e-20, i.e. J = 1e-10).
constexpr double kDetFloor = 1e-20;

template <typename T> struct Stretching {
  T value{0};
  Vec3T<T> g1; // gradient w.r.t. edge vector a = x_j - x_i
  Vec3T<T> g2; // gradient w.r.t. edge vector b = x_k - x_i
};

// Stable shear + area energy on the 3x2 deformation gradient F = [a b] * Dm^-1.
template <typename T>
Stretching<T> stretching(const Vec3T<T> &a, const Vec3T<T> &b, const std::array<float, 4> &dm, T area, T mu, T bulk,
                         T slope, bool values, bool gradients) {
  const T dm00 = T(dm[0]);
  const T dm01 = T(dm[1]);
  const T dm10 = T(dm[2]);
  const T dm11 = T(dm[3]);
  const Vec3T<T> f0 = a * dm00 + b * dm10;
  const Vec3T<T> f1 = a * dm01 + b * dm11;
  const Vec3T<T> c = cross(f0, f1);
  const T det = dot(c, c);
  const T floor = T(kDetFloor);
  const T ratio = std::sqrt(std::max(det, floor));
  Stretching<T> out;
  if (values) {
    const T invariant = dot(f0, f0) + dot(f1, f1);
    T density = T(0.5) * mu * (invariant - T(2) * ratio) + T(0.5) * bulk * (ratio - T(1)) * (ratio - T(1));
    if (det < floor) {
      density += slope * (det - floor);
    }
    out.value = area * density;
  }
  if (gradients) {
    T derivative = (bulk * (ratio - T(1)) - mu) / (T(2) * ratio);
    if (det < floor) {
      derivative = slope;
    }
    const Vec3T<T> p0 = area * (mu * f0 + T(2) * derivative * cross(f1, c));
    const Vec3T<T> p1 = area * (mu * f1 + T(2) * derivative * cross(c, f0));
    out.g1 = p0 * dm00 + p1 * dm01;
    out.g2 = p0 * dm10 + p1 * dm11;
  }
  return out;
}

template <typename T> Vec3T<T> normal_derivative(const Vec3T<T> &n, T len, const Vec3T<T> &g) {
  return (g - n * dot(n, g)) / len;
}

template <typename T> struct Bending {
  T value{0};
  std::array<Vec3T<T>, 4> g;
};

// Dihedral-angle bending on hinge (x0, x1 opposite; x2-x3 shared edge).
template <typename T>
Bending<T> bending(const Vec3T<T> &x0, const Vec3T<T> &x1, const Vec3T<T> &x2, const Vec3T<T> &x3, T weight,
                   bool values, bool gradients) {
  const Vec3T<T> a = x2 - x0;
  const Vec3T<T> b = x3 - x0;
  const Vec3T<T> c = x3 - x1;
  const Vec3T<T> d = x2 - x1;
  const Vec3T<T> first = cross(a, b);
  const Vec3T<T> second = cross(c, d);
  const Vec3T<T> edge = x3 - x2;
  const T al = length(first);
  const T bl = length(second);
  const T el = length(edge);
  Bending<T> out;
  const T tiny = T(1e-6);
  if (!(al >= tiny && bl >= tiny && el >= tiny)) {
    return out;
  }
  const Vec3T<T> n1 = first / al;
  const Vec3T<T> n2 = second / bl;
  const Vec3T<T> tangent = edge / el;
  const Vec3T<T> nc = cross(n1, n2);
  const T cosine = dot(n1, n2);
  const T sine = dot(tangent, nc);
  const T angle = std::atan2(sine, cosine);
  if (values) {
    out.value = T(0.5) * weight * angle * angle;
  }
  if (gradients) {
    const T scale = weight * angle / (cosine * cosine + sine * sine);
    const T dc = -sine * scale;
    const T ds = cosine * scale;
    const Vec3T<T> g1 = normal_derivative(n1, al, dc * n2 + ds * cross(n2, tangent));
    const Vec3T<T> g2 = normal_derivative(n2, bl, dc * n1 + ds * cross(tangent, n1));
    const Vec3T<T> ge = normal_derivative(tangent, el, ds * nc);
    const Vec3T<T> ga = cross(b, g1);
    const Vec3T<T> gb = cross(g1, a);
    const Vec3T<T> gc = cross(d, g2);
    const Vec3T<T> gd = cross(g2, c);
    out.g = {-ga - gb, -gc - gd, ga + gd - ge, gb + gc + ge};
  }
  return out;
}

template <typename T> struct BodyTerms {
  T energy{0};
  T work{0};
  Vec3T<T> contact_gradient;
  Vec3T<T> slip_gradient;
};

template <typename T>
BodyTerms<T> body_contact_terms(size_t i, const Vec3T<T> &x_i, const Vec3T<T> &current_i, const BodyPlanes &body,
                                const PhysicsParams &params, T friction, T epsilon) {
  BodyTerms<T> out;
  for (size_t s = 0; s < body.shapes; ++s) {
    const size_t idx = i * body.shapes + s;
    const Vec3T<T> normal(body.normals[idx]);
    const T gap = dot(x_i - Vec3T<T>(body.points[idx]), normal);
    const ContactPotential<T> cp =
        contact_potential(gap, T(params.body_contact_radius), T(params.body_contact_stiffness));
    if (cp.load > T(0)) {
      out.energy += cp.value;
      out.contact_gradient -= cp.load * normal;
      const Vec3T<T> relative = x_i - current_i - Vec3T<T>(body.displacement[idx]);
      const FrictionWork<T> fw = friction_work(relative, normal, friction * cp.load, epsilon);
      out.work += fw.value;
      out.slip_gradient += fw.gradient;
    }
  }
  return out;
}

// Upstream _stretching_coefficients: bulk and the slope of the C^1 extension below det = 1e-20.
void stretching_coefficients(const ClothMaterial &m, double &bulk, double &slope) {
  bulk = static_cast<double>(m.tri_ka) + static_cast<double>(m.tri_ke);
  slope = (bulk * (1e-10 - 1.0) - static_cast<double>(m.tri_ke)) / 2e-10;
}

} // namespace

template <typename T>
void cloth_gradient(const ClothModel &model, const PhysicsParams &params, const std::vector<Vec3T<T>> &x,
                    const std::vector<Vec3T<T>> &inertial, const std::vector<Vec3T<T>> &current, const BodyPlanes *body,
                    std::vector<Vec3T<T>> &gradient, const ContactPairs *cloth_pairs) {
  const size_t n = x.size();
  const T dt = T(params.dt);
  const T epsilon = T(params.friction_eps) * dt;
  const T friction = T(model.material.friction);
  gradient.assign(n, Vec3T<T>{});

  for (size_t i = 0; i < n; ++i) {
    const T mass = T(model.vertex_mass[i]);
    Vec3T<T> g = mass * (x[i] - inertial[i]) / (dt * dt);
    g.y += T(params.gravity) * mass;
    g -= mass * Vec3T<T>(params.external_acceleration);
    if (body != nullptr && body->shapes > 0) {
      const BodyTerms<T> bt = body_contact_terms(i, x[i], current[i], *body, params, friction, epsilon);
      g += bt.contact_gradient + bt.slip_gradient;
    }
    gradient[i] = g;
  }

  double bulk = 0.0;
  double slope = 0.0;
  stretching_coefficients(model.material, bulk, slope);
  for (size_t f = 0; f < model.faces.size(); ++f) {
    const auto &face = model.faces[f];
    const auto i = static_cast<size_t>(face[0]);
    const auto j = static_cast<size_t>(face[1]);
    const auto k = static_cast<size_t>(face[2]);
    const Stretching<T> s = stretching(x[j] - x[i], x[k] - x[i], model.dm_inverse[f], T(model.face_area[f]),
                                       T(model.material.tri_ke), T(bulk), T(slope), false, true);
    gradient[i] -= s.g1 + s.g2;
    gradient[j] += s.g1;
    gradient[k] += s.g2;
  }

  for (size_t h = 0; h < model.hinges.size(); ++h) {
    const auto &hinge = model.hinges[h];
    const Bending<T> b =
        bending(x[static_cast<size_t>(hinge[0])], x[static_cast<size_t>(hinge[1])], x[static_cast<size_t>(hinge[2])],
                x[static_cast<size_t>(hinge[3])], T(model.bending_weight[h]), false, true);
    for (size_t c = 0; c < 4; ++c) {
      gradient[static_cast<size_t>(hinge[c])] += b.g[c];
    }
  }

  if (cloth_pairs != nullptr && params.cloth_contact_stiffness != 0.0F) {
    const T radius = T(params.cloth_contact_radius);
    const T stiffness = T(params.cloth_contact_stiffness);
    const T self_friction = T(model.material.self_friction());
    contact::for_each_pair(
        model, x, *cloth_pairs, radius, T(params.edge_epsilon), [&](const contact::PairGeometry<T> &g) {
          const contact::Terms<T> ct = contact::contact_terms(g, x, current, radius, stiffness, self_friction, epsilon);
          if (!ct.active) {
            return;
          }
          const Vec3T<T> force = ct.force + ct.slip_gradient;
          for (size_t corner = 0; corner < 4; ++corner) {
            gradient[static_cast<size_t>(g.ids[corner])] += g.weights[corner] * force;
          }
        });
  }
}

template <typename T>
EnergyTerms cloth_energy(const ClothModel &model, const PhysicsParams &params, const std::vector<Vec3T<T>> &x,
                         const std::vector<Vec3T<T>> &inertial, const std::vector<Vec3T<T>> &current,
                         const BodyPlanes *body, const ContactPairs *cloth_pairs) {
  EnergyTerms terms{};
  const T dt = T(params.dt);
  const T epsilon = T(params.friction_eps) * dt;
  const T friction = T(model.material.friction);
  for (size_t i = 0; i < x.size(); ++i) {
    const T mass = T(model.vertex_mass[i]);
    const Vec3T<T> d = x[i] - inertial[i];
    terms[kInertia] += static_cast<double>(mass * dot(d, d) / (T(2) * dt * dt));
    terms[kGravity] += static_cast<double>(T(params.gravity) * mass * x[i].y -
                                           mass * dot(Vec3T<T>(params.external_acceleration), x[i]));
    if (body != nullptr && body->shapes > 0) {
      const BodyTerms<T> bt = body_contact_terms(i, x[i], current[i], *body, params, friction, epsilon);
      terms[kBodyContact] += static_cast<double>(bt.energy);
      terms[kBodyFriction] += static_cast<double>(bt.work);
    }
  }
  double bulk = 0.0;
  double slope = 0.0;
  stretching_coefficients(model.material, bulk, slope);
  for (size_t f = 0; f < model.faces.size(); ++f) {
    const auto &face = model.faces[f];
    const auto i = static_cast<size_t>(face[0]);
    const Stretching<T> s =
        stretching(x[static_cast<size_t>(face[1])] - x[i], x[static_cast<size_t>(face[2])] - x[i], model.dm_inverse[f],
                   T(model.face_area[f]), T(model.material.tri_ke), T(bulk), T(slope), true, false);
    terms[kStretching] += static_cast<double>(s.value);
  }
  for (size_t h = 0; h < model.hinges.size(); ++h) {
    const auto &hinge = model.hinges[h];
    const Bending<T> b =
        bending(x[static_cast<size_t>(hinge[0])], x[static_cast<size_t>(hinge[1])], x[static_cast<size_t>(hinge[2])],
                x[static_cast<size_t>(hinge[3])], T(model.bending_weight[h]), true, false);
    terms[kBending] += static_cast<double>(b.value);
  }
  if (cloth_pairs != nullptr && params.cloth_contact_stiffness != 0.0F) {
    const T radius = T(params.cloth_contact_radius);
    const T stiffness = T(params.cloth_contact_stiffness);
    const T self_friction = T(model.material.self_friction());
    contact::for_each_pair(
        model, x, *cloth_pairs, radius, T(params.edge_epsilon), [&](const contact::PairGeometry<T> &g) {
          const contact::Terms<T> ct = contact::contact_terms(g, x, current, radius, stiffness, self_friction, epsilon);
          // Upstream accumulates a non-finite distance so NaNs surface in the energy.
          if (ct.active || !std::isfinite(ct.value)) {
            terms[kClothContact] += static_cast<double>(ct.value);
            terms[kClothFriction] += static_cast<double>(ct.work);
          }
        });
  }
  return terms;
}

double total(const EnergyTerms &terms) {
  double sum = 0.0;
  for (const double t : terms) {
    sum += t;
  }
  return sum;
}

template void cloth_gradient<float>(const ClothModel &, const PhysicsParams &, const std::vector<Vec3> &,
                                    const std::vector<Vec3> &, const std::vector<Vec3> &, const BodyPlanes *,
                                    std::vector<Vec3> &, const ContactPairs *);
template void cloth_gradient<double>(const ClothModel &, const PhysicsParams &, const std::vector<Vec3d> &,
                                     const std::vector<Vec3d> &, const std::vector<Vec3d> &, const BodyPlanes *,
                                     std::vector<Vec3d> &, const ContactPairs *);
template EnergyTerms cloth_energy<float>(const ClothModel &, const PhysicsParams &, const std::vector<Vec3> &,
                                         const std::vector<Vec3> &, const std::vector<Vec3> &, const BodyPlanes *,
                                         const ContactPairs *);
template EnergyTerms cloth_energy<double>(const ClothModel &, const PhysicsParams &, const std::vector<Vec3d> &,
                                          const std::vector<Vec3d> &, const std::vector<Vec3d> &, const BodyPlanes *,
                                          const ContactPairs *);

} // namespace nedo
