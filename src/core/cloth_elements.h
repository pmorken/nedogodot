// Per-element elastic terms shared by the CPU energy (cloth_energy.cpp) and the GPU port
// (src/gpu/shaders/include/cloth_math.glsl): StVK-like stretching with a C^1 extension near
// degenerate triangles, and dihedral bending (measured from flat, as upstream).
#pragma once

#include <array>
#include <cmath>

#include "cloth_model.h"
#include "vec3.h"

namespace nedo::elements {

// C^1 extension threshold for the squared area ratio (upstream: 1e-20, i.e. J = 1e-10).
inline constexpr double kDetFloor = 1e-20;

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

// Upstream _stretching_coefficients: bulk and the slope of the C^1 extension below det = 1e-20.
inline void stretching_coefficients(const ClothMaterial &m, double &bulk, double &slope) {
  bulk = static_cast<double>(m.tri_ka) + static_cast<double>(m.tri_ke);
  slope = (bulk * (1e-10 - 1.0) - static_cast<double>(m.tri_ke)) / 2e-10;
}

} // namespace nedo::elements
