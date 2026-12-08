#include "colliders.h"

#include <algorithm>
#include <cmath>

namespace nedo {

namespace {

constexpr float kTiny = 1e-12F;

// Templated on the scalar so the float production path and the double reference (for GPU checks)
// share one implementation; the float instantiation keeps the original operation order.
template <typename T> struct LocalHit {
  Vec3T<T> point;  // closest surface point (local)
  Vec3T<T> normal; // outward unit normal (local)
};

template <typename T> Vec3T<T> normalized_or(const Vec3T<T> &v, const Vec3T<T> &fallback) {
  const T len = length(v);
  return len > T(kTiny) ? v / len : fallback;
}

template <typename T> Vec3T<T> apply(const RigidTransform &t, const Vec3T<T> &p) {
  return Vec3T<T>(t.basis[0]) * p.x + Vec3T<T>(t.basis[1]) * p.y + Vec3T<T>(t.basis[2]) * p.z + Vec3T<T>(t.origin);
}

template <typename T> Vec3T<T> apply_vector(const RigidTransform &t, const Vec3T<T> &v) {
  return Vec3T<T>(t.basis[0]) * v.x + Vec3T<T>(t.basis[1]) * v.y + Vec3T<T>(t.basis[2]) * v.z;
}

template <typename T> Vec3T<T> inverse_apply(const RigidTransform &t, const Vec3T<T> &p) {
  const Vec3T<T> d = p - Vec3T<T>(t.origin);
  const Vec3T<T> b0(t.basis[0]);
  const T s2 = std::max(length_sq(b0), T(kTiny));
  return Vec3T<T>{dot(b0, d), dot(Vec3T<T>(t.basis[1]), d), dot(Vec3T<T>(t.basis[2]), d)} / s2;
}

template <typename T> LocalHit<T> local_closest(const Collider &c, const Vec3T<T> &q) {
  const Vec3T<T> up{T(0), T(1), T(0)};
  switch (c.shape) {
  case ColliderShape::Plane: {
    const Vec3T<T> n = normalized_or(Vec3T<T>(c.plane_normal), up);
    return {q - (dot(n, q) - T(c.plane_d)) * n, n};
  }
  case ColliderShape::Sphere: {
    const Vec3T<T> n = normalized_or(q, up);
    return {n * T(c.radius), n};
  }
  case ColliderShape::Capsule: {
    const T h = T(c.half_height);
    const Vec3T<T> core{T(0), std::clamp(q.y, -h, h), T(0)};
    const Vec3T<T> n = normalized_or(q - core, Vec3T<T>{T(1), T(0), T(0)});
    return {core + n * T(c.radius), n};
  }
  case ColliderShape::Box: {
    const Vec3T<T> e(c.half_extents);
    const Vec3T<T> clamped{std::clamp(q.x, -e.x, e.x), std::clamp(q.y, -e.y, e.y), std::clamp(q.z, -e.z, e.z)};
    if (length_sq(q - clamped) > T(kTiny)) {
      return {clamped, normalized_or(q - clamped, up)}; // outside: nearest point on the box
    }
    // Inside: push out through the nearest face.
    int axis = 0;
    T best = e.x - std::fabs(q.x);
    for (int k = 1; k < 3; ++k) {
      const T depth = e[k] - std::fabs(q[k]);
      if (depth < best) {
        best = depth;
        axis = k;
      }
    }
    Vec3T<T> point = q;
    Vec3T<T> normal;
    const T side = q[axis] >= T(0) ? T(1) : T(-1);
    point[axis] = side * e[axis];
    normal[axis] = side;
    return {point, normal};
  }
  }
  return {q, up};
}

template <typename T>
void body_planes(const std::vector<Collider> &colliders, const std::vector<Vec3> &positions,
                 std::vector<Vec3T<T>> &points, std::vector<Vec3T<T>> &displacement, std::vector<Vec3T<T>> &normals) {
  const size_t shapes = colliders.size();
  const size_t n = positions.size();
  points.resize(n * shapes);
  displacement.resize(n * shapes);
  normals.resize(n * shapes);
  const Vec3T<T> up{T(0), T(1), T(0)};
  for (size_t s = 0; s < shapes; ++s) {
    const Collider &c = colliders[s];
    const T margin = T(c.margin);
    for (size_t v = 0; v < n; ++v) {
      const size_t idx = v * shapes + s;
      const LocalHit<T> local = local_closest(c, inverse_apply(c.current, Vec3T<T>(positions[v])));
      const Vec3T<T> normal = normalized_or(apply_vector(c.current, local.normal), up);
      const Vec3T<T> point = apply(c.current, local.point) + normal * margin;
      // Motion of the same material surface point from the previous pose to the current one.
      const Vec3T<T> before =
          apply(c.previous, local.point) + normalized_or(apply_vector(c.previous, local.normal), up) * margin;
      points[idx] = point;
      normals[idx] = normal;
      displacement[idx] = point - before;
    }
  }
}

} // namespace

Vec3 RigidTransform::inverse_apply(const Vec3 &p) const { return nedo::inverse_apply(*this, p); }

SurfaceHit closest_surface(const Collider &collider, const RigidTransform &pose, const Vec3 &x) {
  const LocalHit<float> local = local_closest(collider, pose.inverse_apply(x));
  SurfaceHit hit;
  hit.normal = normalized_or(pose.apply_vector(local.normal), Vec3{0, 1, 0});
  hit.point = pose.apply(local.point) + hit.normal * collider.margin;
  hit.signed_distance = dot(x - hit.point, hit.normal);
  return hit;
}

void build_body_planes(const std::vector<Collider> &colliders, const std::vector<Vec3> &positions, BodyPlanes &out) {
  out.shapes = colliders.size();
  body_planes<float>(colliders, positions, out.points, out.displacement, out.normals);
}

void build_body_planes_reference(const std::vector<Collider> &colliders, const std::vector<Vec3> &positions,
                                 BodyPlanesReference &out) {
  body_planes<double>(colliders, positions, out.points, out.displacement, out.normals);
}

} // namespace nedo
