#include "colliders.h"

#include <algorithm>
#include <cmath>

namespace nedo {

namespace {

constexpr float kTiny = 1e-12F;

struct LocalHit {
  Vec3 point;  // closest surface point (local)
  Vec3 normal; // outward unit normal (local)
};

Vec3 normalized_or(const Vec3 &v, const Vec3 &fallback) {
  const float len = length(v);
  return len > kTiny ? v / len : fallback;
}

LocalHit local_closest(const Collider &c, const Vec3 &q) {
  switch (c.shape) {
  case ColliderShape::Plane: {
    const Vec3 n = normalized_or(c.plane_normal, {0, 1, 0});
    return {q - (dot(n, q) - c.plane_d) * n, n};
  }
  case ColliderShape::Sphere: {
    const Vec3 n = normalized_or(q, {0, 1, 0});
    return {n * c.radius, n};
  }
  case ColliderShape::Capsule: {
    const Vec3 core{0, std::clamp(q.y, -c.half_height, c.half_height), 0};
    const Vec3 n = normalized_or(q - core, {1, 0, 0});
    return {core + n * c.radius, n};
  }
  case ColliderShape::Box: {
    const Vec3 &e = c.half_extents;
    const Vec3 clamped{std::clamp(q.x, -e.x, e.x), std::clamp(q.y, -e.y, e.y), std::clamp(q.z, -e.z, e.z)};
    if (length_sq(q - clamped) > kTiny) {
      return {clamped, normalized_or(q - clamped, {0, 1, 0})}; // outside: nearest point on the box
    }
    // Inside: push out through the nearest face.
    int axis = 0;
    float best = e.x - std::fabs(q.x);
    for (int k = 1; k < 3; ++k) {
      const float depth = e[k] - std::fabs(q[k]);
      if (depth < best) {
        best = depth;
        axis = k;
      }
    }
    Vec3 point = q;
    Vec3 normal;
    const float side = q[axis] >= 0.0F ? 1.0F : -1.0F;
    point[axis] = side * e[axis];
    normal[axis] = side;
    return {point, normal};
  }
  }
  return {q, {0, 1, 0}};
}

} // namespace

Vec3 RigidTransform::inverse_apply(const Vec3 &p) const {
  const Vec3 d = p - origin;
  const float s2 = std::max(length_sq(basis[0]), kTiny);
  return Vec3{dot(basis[0], d), dot(basis[1], d), dot(basis[2], d)} / s2;
}

SurfaceHit closest_surface(const Collider &collider, const RigidTransform &pose, const Vec3 &x) {
  const LocalHit local = local_closest(collider, pose.inverse_apply(x));
  SurfaceHit hit;
  hit.normal = normalized_or(pose.apply_vector(local.normal), {0, 1, 0});
  hit.point = pose.apply(local.point) + hit.normal * collider.margin;
  hit.signed_distance = dot(x - hit.point, hit.normal);
  return hit;
}

void build_body_planes(const std::vector<Collider> &colliders, const std::vector<Vec3> &positions, BodyPlanes &out) {
  const size_t shapes = colliders.size();
  const size_t n = positions.size();
  out.shapes = shapes;
  out.points.resize(n * shapes);
  out.displacement.resize(n * shapes);
  out.normals.resize(n * shapes);
  for (size_t s = 0; s < shapes; ++s) {
    const Collider &c = colliders[s];
    for (size_t v = 0; v < n; ++v) {
      const size_t idx = v * shapes + s;
      const LocalHit local = local_closest(c, c.current.inverse_apply(positions[v]));
      const Vec3 normal = normalized_or(c.current.apply_vector(local.normal), {0, 1, 0});
      const Vec3 point = c.current.apply(local.point) + normal * c.margin;
      // Motion of the same material surface point from the previous pose to the current one.
      const Vec3 before =
          c.previous.apply(local.point) + normalized_or(c.previous.apply_vector(local.normal), {0, 1, 0}) * c.margin;
      out.points[idx] = point;
      out.normals[idx] = normal;
      out.displacement[idx] = point - before;
    }
  }
}

} // namespace nedo
