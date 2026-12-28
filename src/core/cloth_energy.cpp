#include "cloth_energy.h"

#include <algorithm>
#include <cmath>

#include "cloth_contact.h"
#include "cloth_elements.h"
#include "contact_potential.h"

namespace nedo {

using elements::Bending;
using elements::bending;
using elements::Stretching;
using elements::stretching;
using elements::stretching_coefficients;
using elements::tet_elasticity;
using elements::TetElasticity;

namespace {

template <typename T> struct BodyTerms {
  T energy{0};
  T work{0};
  T damping{0};
  Vec3T<T> contact_gradient;
  Vec3T<T> slip_gradient;
};

// Material damping: calls f(i, j, c, rate, u) for each damped graph edge (i, j), u its unit direction
// at the step's start, rate = (d_i - d_j) . u its stretch over the step (d = x - current). Edges of
// zero length at the step's start are skipped.
template <typename T, typename F>
void for_each_edge_damper(const ClothModel &model, const std::vector<Vec3T<T>> &x, const std::vector<Vec3T<T>> &current,
                          F &&f) {
  for (size_t e = 0; e < model.edge_damping.size(); ++e) {
    const T c = T(model.edge_damping[e]);
    if (c == T(0)) {
      continue;
    }
    const auto i = static_cast<size_t>(model.graph_edges[e][0]);
    const auto j = static_cast<size_t>(model.graph_edges[e][1]);
    const Vec3T<T> edge = current[i] - current[j];
    const T len = length(edge);
    if (!(len > T(0))) {
      continue;
    }
    const Vec3T<T> u = edge / len;
    f(i, j, c, dot((x[i] - current[i]) - (x[j] - current[j]), u), u);
  }
}

template <typename T>
BodyTerms<T> body_contact_terms(size_t i, const Vec3T<T> &x_i, const Vec3T<T> &current_i, const BodyPlanes &body,
                                const PhysicsParams &params, T friction, T epsilon, T mass, T zeta) {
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
      if (zeta > T(0)) {
        // Contact damping: the penalty's slope at the penetration, k' = 2 k p / radius, gives
        // c = 2 zeta sqrt(k' m), held fixed in the gradient (lagged, as friction's load).
        const T radius = T(params.body_contact_radius);
        const T slope = T(2) * T(params.body_contact_stiffness) * ((radius - gap) / radius);
        const T c = T(2) * zeta * std::sqrt(slope * mass);
        const T normal_motion = dot(relative, normal);
        out.damping += c * normal_motion * normal_motion / (T(2) * T(params.dt));
        out.contact_gradient += (c * normal_motion / T(params.dt)) * normal;
      }
    }
  }
  return out;
}

} // namespace

template <typename T>
void cloth_gradient(const ClothModel &model, const PhysicsParams &params, const std::vector<Vec3T<T>> &x,
                    const std::vector<Vec3T<T>> &inertial, const std::vector<Vec3T<T>> &current, const BodyPlanes *body,
                    std::vector<Vec3T<T>> &gradient, const ContactPairs *cloth_pairs, const Attachments *attachments) {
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
      const BodyTerms<T> bt = body_contact_terms(i, x[i], current[i], *body, params, friction, epsilon, mass,
                                                 T(model.contact_damping.empty() ? 0.0F : model.contact_damping[i]));
      g += bt.contact_gradient + bt.slip_gradient;
    }
    gradient[i] = g;
  }
  if (attachments != nullptr) {
    for (size_t a = 0; a < attachments->size(); ++a) {
      const auto v = static_cast<size_t>(attachments->vertices[a]);
      const Vec3T<T> d = x[v] - Vec3T<T>(attachments->targets[a]);
      const T r = T(attachments->reach[a]);
      const T stretch = length(d);
      gradient[v] += T(attachments->stiffness[a]) * (r > T(0) && stretch > r ? d * (r / stretch) : d);
    }
  }

  double bulk = 0.0;
  double slope = 0.0;
  stretching_coefficients(model.material, bulk, slope);
  // Tet boundary faces have zero area and no cloth elasticity (upstream
  // Energy.has_cloth_elasticity); a model may hold cloth and tets together (merge_models).
  for (size_t f = 0; f < model.faces.size(); ++f) {
    if (model.face_area[f] == 0.0F) {
      continue;
    }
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

  // Tet elasticity last, as upstream TetEnergy adds it to the base gradient.
  for (size_t t = 0; t < model.tets.size(); ++t) {
    const auto &tet = model.tets[t];
    const TetElasticity<T> e =
        tet_elasticity(x[static_cast<size_t>(tet[0])], x[static_cast<size_t>(tet[1])], x[static_cast<size_t>(tet[2])],
                       x[static_cast<size_t>(tet[3])], model.tet_dm_inverse[t], T(model.tet_weight[t]), T(model.tet_mu),
                       T(model.tet_lambda), false, true);
    for (size_t c = 0; c < 4; ++c) {
      gradient[static_cast<size_t>(tet[c])] += e.g[c];
    }
  }

  // Stitches after the base energy, as upstream StitchEnergy adds them.
  for (size_t s = 0; s < model.stitches.size(); ++s) {
    const auto &[i, j, k] = model.stitches[s];
    const T r = T(model.stitch_ratio[s]);
    const Vec3T<T> force =
        T(model.stitch_stiffness[s]) *
        elements::stitch_gap(x[static_cast<size_t>(i)], x[static_cast<size_t>(j)], x[static_cast<size_t>(k)], r);
    gradient[static_cast<size_t>(i)] += force;
    gradient[static_cast<size_t>(j)] += -(T(1) - r) * force;
    gradient[static_cast<size_t>(k)] += -r * force;
  }

  // Material damping last, as the GPU gathers its slots after the stitches'.
  for_each_edge_damper(model, x, current, [&](size_t i, size_t j, T c, T rate, const Vec3T<T> &u) {
    const Vec3T<T> force = (c * rate / dt) * u;
    gradient[i] += force;
    gradient[j] += -force;
  });
}

template <typename T>
EnergyTerms cloth_energy(const ClothModel &model, const PhysicsParams &params, const std::vector<Vec3T<T>> &x,
                         const std::vector<Vec3T<T>> &inertial, const std::vector<Vec3T<T>> &current,
                         const BodyPlanes *body, const ContactPairs *cloth_pairs, const Attachments *attachments) {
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
      const BodyTerms<T> bt = body_contact_terms(i, x[i], current[i], *body, params, friction, epsilon, mass,
                                                 T(model.contact_damping.empty() ? 0.0F : model.contact_damping[i]));
      terms[kBodyContact] += static_cast<double>(bt.energy);
      terms[kBodyFriction] += static_cast<double>(bt.work);
      terms[kContactDamping] += static_cast<double>(bt.damping);
    }
  }
  double bulk = 0.0;
  double slope = 0.0;
  stretching_coefficients(model.material, bulk, slope);
  for (size_t f = 0; f < model.faces.size(); ++f) {
    if (model.face_area[f] == 0.0F) {
      continue; // tet boundary faces
    }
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
  for (size_t t = 0; t < model.tets.size(); ++t) {
    const auto &tet = model.tets[t];
    const TetElasticity<T> e =
        tet_elasticity(x[static_cast<size_t>(tet[0])], x[static_cast<size_t>(tet[1])], x[static_cast<size_t>(tet[2])],
                       x[static_cast<size_t>(tet[3])], model.tet_dm_inverse[t], T(model.tet_weight[t]), T(model.tet_mu),
                       T(model.tet_lambda), true, false);
    terms[kTetElasticity] += static_cast<double>(e.value);
  }
  for_each_edge_damper(model, x, current, [&](size_t, size_t, T c, T rate, const Vec3T<T> &) {
    terms[kMaterialDamping] += static_cast<double>(c * rate * rate / (T(2) * T(params.dt)));
  });
  if (attachments != nullptr) {
    for (size_t a = 0; a < attachments->size(); ++a) {
      const Vec3T<T> d = x[static_cast<size_t>(attachments->vertices[a])] - Vec3T<T>(attachments->targets[a]);
      const T k = T(attachments->stiffness[a]);
      const T r = T(attachments->reach[a]);
      const T stretch = length(d);
      terms[kAttachment] +=
          static_cast<double>(r > T(0) && stretch > r ? k * r * (stretch - T(0.5) * r) : T(0.5) * k * dot(d, d));
    }
  }
  for (size_t s = 0; s < model.stitches.size(); ++s) {
    const auto &[i, j, k] = model.stitches[s];
    const Vec3T<T> gap = elements::stitch_gap(x[static_cast<size_t>(i)], x[static_cast<size_t>(j)],
                                              x[static_cast<size_t>(k)], T(model.stitch_ratio[s]));
    terms[kStitch] += static_cast<double>(T(0.5) * T(model.stitch_stiffness[s]) * dot(gap, gap));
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
                                    std::vector<Vec3> &, const ContactPairs *, const Attachments *);
template void cloth_gradient<double>(const ClothModel &, const PhysicsParams &, const std::vector<Vec3d> &,
                                     const std::vector<Vec3d> &, const std::vector<Vec3d> &, const BodyPlanes *,
                                     std::vector<Vec3d> &, const ContactPairs *, const Attachments *);
template EnergyTerms cloth_energy<float>(const ClothModel &, const PhysicsParams &, const std::vector<Vec3> &,
                                         const std::vector<Vec3> &, const std::vector<Vec3> &, const BodyPlanes *,
                                         const ContactPairs *, const Attachments *);
template EnergyTerms cloth_energy<double>(const ClothModel &, const PhysicsParams &, const std::vector<Vec3d> &,
                                          const std::vector<Vec3d> &, const std::vector<Vec3d> &, const BodyPlanes *,
                                          const ContactPairs *, const Attachments *);

} // namespace nedo
