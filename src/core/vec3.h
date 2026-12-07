// Minimal 3-vector math for the NeDO core. Header-only, templated on the scalar type so the
// same kernels can run in float (production) and double (finite-difference tests).
#pragma once

#include <algorithm>
#include <cmath>

namespace nedo {

template <typename T> struct Vec3T {
  T x{0};
  T y{0};
  T z{0};

  constexpr Vec3T() = default;
  constexpr Vec3T(T x_, T y_, T z_) : x(x_), y(y_), z(z_) {}
  constexpr explicit Vec3T(T s) : x(s), y(s), z(s) {}

  template <typename U>
  constexpr explicit Vec3T(const Vec3T<U> &o)
      : x(static_cast<T>(o.x)), y(static_cast<T>(o.y)), z(static_cast<T>(o.z)) {}

  constexpr T operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
  constexpr T &operator[](int i) { return i == 0 ? x : (i == 1 ? y : z); }

  constexpr Vec3T operator-() const { return {-x, -y, -z}; }
  constexpr Vec3T &operator+=(const Vec3T &o) {
    x += o.x;
    y += o.y;
    z += o.z;
    return *this;
  }
  constexpr Vec3T &operator-=(const Vec3T &o) {
    x -= o.x;
    y -= o.y;
    z -= o.z;
    return *this;
  }
  constexpr Vec3T &operator*=(T s) {
    x *= s;
    y *= s;
    z *= s;
    return *this;
  }
};

template <typename T> constexpr Vec3T<T> operator+(Vec3T<T> a, const Vec3T<T> &b) { return a += b; }
template <typename T> constexpr Vec3T<T> operator-(Vec3T<T> a, const Vec3T<T> &b) { return a -= b; }
template <typename T> constexpr Vec3T<T> operator*(Vec3T<T> a, T s) { return a *= s; }
template <typename T> constexpr Vec3T<T> operator*(T s, Vec3T<T> a) { return a *= s; }
template <typename T> constexpr Vec3T<T> operator/(const Vec3T<T> &a, T s) { return {a.x / s, a.y / s, a.z / s}; }

template <typename T> constexpr T dot(const Vec3T<T> &a, const Vec3T<T> &b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
template <typename T> constexpr Vec3T<T> cross(const Vec3T<T> &a, const Vec3T<T> &b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
template <typename T> constexpr T length_sq(const Vec3T<T> &a) { return dot(a, a); }
template <typename T> T length(const Vec3T<T> &a) { return std::sqrt(dot(a, a)); }
template <typename T> Vec3T<T> normalized(const Vec3T<T> &a) {
  const T len = length(a);
  return len > T(0) ? a / len : Vec3T<T>{};
}
template <typename T> constexpr Vec3T<T> vmin(const Vec3T<T> &a, const Vec3T<T> &b) {
  return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
}
template <typename T> constexpr Vec3T<T> vmax(const Vec3T<T> &a, const Vec3T<T> &b) {
  return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
}

using Vec3 = Vec3T<float>;
using Vec3d = Vec3T<double>;

} // namespace nedo
