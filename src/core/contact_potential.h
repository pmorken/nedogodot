// Contact barrier and smoothed friction shared by body and cloth contact
// (upstream: nedo/energy/contact.py contact_potential / friction_work).
#pragma once

#include <algorithm>

#include "vec3.h"

namespace nedo {

template <typename T> struct ContactPotential {
  T value{0}; // k * p^3 / (3 r)
  T load{0};  // -dvalue/ddistance = k * p^2 / r  (normal force magnitude)
};

// Cubic penalty on penetration p = max(radius - distance, 0).
template <typename T> ContactPotential<T> contact_potential(T distance, T radius, T stiffness) {
  const T penetration = std::max(radius - distance, T(0));
  const T load = stiffness * (penetration / radius) * penetration;
  return {load * penetration / T(3), load};
}

template <typename T> struct FrictionWork {
  T value{0};
  Vec3T<T> gradient;
};

// Lagged, C^1-smoothed Coulomb friction on the tangential relative displacement.
template <typename T>
FrictionWork<T> friction_work(const Vec3T<T> &relative, const Vec3T<T> &normal, T load, T epsilon) {
  const Vec3T<T> tangent = relative - dot(relative, normal) * normal;
  const T distance = length(tangent);
  const T ratio = std::min(distance / epsilon, T(1));
  FrictionWork<T> out;
  out.value = load * (distance - epsilon / T(3));
  T derivative = load;
  if (distance < epsilon) {
    out.value = load * distance * ratio * (T(1) - ratio / T(3));
    derivative = load * ratio * (T(2) - ratio);
  }
  if (distance > T(0)) {
    out.gradient = derivative * (tangent / distance);
    out.gradient -= dot(out.gradient, normal) * normal;
  }
  return out;
}

} // namespace nedo
