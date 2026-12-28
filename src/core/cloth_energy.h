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
//        + sum_a 0.5 * k_a |x_(v_a) - target_a|^2         attachment springs (compliant pins,
//                                                         grabbing; not part of upstream NeDO)
//        + sum_s 0.5 * k_s |x_i - x_j - r_s (x_k - x_j)|^2  stitches (upstream StitchEnergy,
//                                                         ClothModel::stitches)
//        + sum_e c_e / (2 dt) ((d_i - d_j) . u_e)^2        material damping (not upstream): a
//                                                         dashpot along graph edge e = (i, j),
//                                                         d = x - current a vertex's motion over
//                                                         the step, u_e the edge's direction at
//                                                         the step's start, c_e =
//                                                         ClothModel::edge_damping[e]
//        + sum c_i / (2 dt) (r_i . n)^2                   contact damping (not upstream): a
//                                                         dashpot on each collider contact's
//                                                         normal motion over the step, r_i the
//                                                         vertex's motion relative to the
//                                                         collider's, c_i = 2 zeta sqrt(k' m_i),
//                                                         zeta = body_contact_damping and k' the
//                                                         penalty's slope at the penetration
//                                                         (2 k p / radius), lagged as friction's
//                                                         load is (the gradient holds c fixed)
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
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
  float body_contact_damping = 0.0F; // a damping ratio on collider contacts' normal motion (not upstream)
  float friction_eps = 0.01F;        // friction smoothing epsilon is friction_eps * dt (a velocity * dt)
  float cloth_contact_radius = 0.002F;
  float cloth_contact_stiffness = 1000.0F;
  float edge_epsilon = 1e-5F; // squared-length threshold for degenerate edges in EE closest points
  Vec3 external_acceleration; // extra uniform acceleration (wind, gravity tweaks): energy -m a.x
                              // (accounted in the gravity term; not part of upstream NeDO)
};

// Attachment springs: spring a pulls vertex vertices[a] towards targets[a] with stiffness[a] (N/m).
// A vertex may appear more than once (the springs add up). With reach[a] > 0 the spring is linear
// only up to that stretch and pulls with a constant force k * reach beyond it (energy
// k r (|d| - r / 2)), so a target that jumps far is approached over several steps instead of with
// a force the optimizer cannot follow.
struct Attachments {
  std::vector<int32_t> vertices;
  std::vector<Vec3> targets;
  std::vector<float> stiffness;
  std::vector<float> reach; // 0: unlimited

  [[nodiscard]] size_t size() const { return vertices.size(); }
  [[nodiscard]] bool empty() const { return vertices.empty(); }
  void clear() {
    vertices.clear();
    targets.clear();
    stiffness.clear();
    reach.clear();
  }
  void add(int32_t vertex, const Vec3 &target, float k, float max_stretch = 0.0F) {
    vertices.push_back(vertex);
    targets.push_back(target);
    stiffness.push_back(k);
    reach.push_back(max_stretch);
  }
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
  kTetElasticity,   // not one of upstream's 8 cloth terms (TetEnergy adds it on top)
  kAttachment,      // attachment springs (not upstream)
  kStitch,          // stitches (upstream StitchEnergy, on top of the base energy)
  kMaterialDamping, // dashpots on the graph edges (ClothModel::edge_damping; not upstream)
  kContactDamping,  // dashpots on collider contacts (PhysicsParams::body_contact_damping; not upstream)
  kTermCount
};
using EnergyTerms = std::array<double, kTermCount>;

// Gradient of the incremental potential with respect to x (friction load is lagged, as upstream).
// `body`, `cloth_pairs` and `attachments` may be null. Outputs `gradient` (resized to vertex count).
template <typename T>
void cloth_gradient(const ClothModel &model, const PhysicsParams &params, const std::vector<Vec3T<T>> &x,
                    const std::vector<Vec3T<T>> &inertial, const std::vector<Vec3T<T>> &current, const BodyPlanes *body,
                    std::vector<Vec3T<T>> &gradient, const ContactPairs *cloth_pairs = nullptr,
                    const Attachments *attachments = nullptr);

template <typename T>
EnergyTerms cloth_energy(const ClothModel &model, const PhysicsParams &params, const std::vector<Vec3T<T>> &x,
                         const std::vector<Vec3T<T>> &inertial, const std::vector<Vec3T<T>> &current,
                         const BodyPlanes *body, const ContactPairs *cloth_pairs = nullptr,
                         const Attachments *attachments = nullptr);

double total(const EnergyTerms &terms);

} // namespace nedo
