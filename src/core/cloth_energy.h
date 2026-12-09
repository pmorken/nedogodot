// Incremental potential of implicit Euler for cloth, and its gradient
// (upstream: nedo/energy/kernels.py, nedo/energy/contact.py, nedo/energy/physical.py).
//
//   E(x) = sum_i m_i |x_i - x~_i|^2 / (2 dt^2)          inertia
//        + sum_f area_f * Psi(F_f)                       stretching (mu, bulk; C^1 extension near det=0)
//        + sum_h 0.5 * w_h * theta_h^2                    dihedral bending
//        + sum_i g * m_i * y_i                            gravity
//        + body contact barrier + lagged friction         against per-vertex contact planes
//        + cloth contact barrier + lagged friction        on VT / EE pairs of a contact snapshot
//        + sum_t w_t * Psi_snh(F_t)                       volumetric models: Stable Neo-Hookean
//                                                         (replaces stretching and bending)
#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "cloth_model.h"
#include "contact_detection.h"
#include "vec3.h"

namespace nedo {

struct PhysicsParams {
  float dt = 1.0F / 300.0F;
  float gravity = 9.81F;
  float body_contact_radius = 0.002F;
  float body_contact_stiffness = 1000.0F;
  float friction_eps = 0.01F; // friction smoothing epsilon is friction_eps * dt (a velocity * dt)
  float cloth_contact_radius = 0.002F;
  float cloth_contact_stiffness = 1000.0F;
  float edge_epsilon = 1e-5F; // squared-length threshold for degenerate edges in EE closest points
  Vec3 external_acceleration; // extra uniform acceleration (wind, gravity tweaks): energy -m a.x
                              // (accounted in the gravity term; not part of upstream NeDO)
};

// Per-vertex body contact planes: entries [v * shapes + s].
struct BodyPlanes {
  size_t shapes = 0;
  std::vector<Vec3> points;
  std::vector<Vec3> displacement;
  std::vector<Vec3> normals;
};

enum EnergyTerm : int {
  kInertia = 0,
  kStretching,
  kBending,
  kGravity,
  kBodyContact,
  kBodyFriction,
  kClothContact,
  kClothFriction,
  kTetElasticity, // not one of upstream's 8 cloth terms (TetEnergy adds it on top)
  kTermCount
};
using EnergyTerms = std::array<double, kTermCount>;

// Gradient of the incremental potential with respect to x (friction load is lagged, as upstream).
// `body` and `cloth_pairs` may be null. Outputs `gradient` (resized to vertex count).
template <typename T>
void cloth_gradient(const ClothModel &model, const PhysicsParams &params, const std::vector<Vec3T<T>> &x,
                    const std::vector<Vec3T<T>> &inertial, const std::vector<Vec3T<T>> &current, const BodyPlanes *body,
                    std::vector<Vec3T<T>> &gradient, const ContactPairs *cloth_pairs = nullptr);

template <typename T>
EnergyTerms cloth_energy(const ClothModel &model, const PhysicsParams &params, const std::vector<Vec3T<T>> &x,
                         const std::vector<Vec3T<T>> &inertial, const std::vector<Vec3T<T>> &current,
                         const BodyPlanes *body, const ContactPairs *cloth_pairs = nullptr);

double total(const EnergyTerms &terms);

} // namespace nedo
