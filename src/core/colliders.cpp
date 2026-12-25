#include "colliders.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace nedo {

namespace {

constexpr float kTiny = 1e-12F;

// Templated on the scalar so the float production path and the double reference (for GPU checks)
// share one implementation; the float instantiation keeps the original operation order.
template <typename T> struct LocalHit {
  Vec3T<T> point;  // closest surface point (local)
  Vec3T<T> normal; // outward unit normal (local)
  // Where that material point was at the step's start (local, before the previous pose): the
  // same point for a rigid shape, elsewhere on a deforming mesh.
  Vec3T<T> before;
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
    const Vec3T<T> p = q - (dot(n, q) - T(c.plane_d)) * n;
    return {p, n, p};
  }
  case ColliderShape::Sphere: {
    const Vec3T<T> n = normalized_or(q, up);
    return {n * T(c.radius), n, n * T(c.radius)};
  }
  case ColliderShape::Capsule: {
    const T h = T(c.half_height);
    const Vec3T<T> core{T(0), std::clamp(q.y, -h, h), T(0)};
    const Vec3T<T> n = normalized_or(q - core, Vec3T<T>{T(1), T(0), T(0)});
    return {core + n * T(c.radius), n, core + n * T(c.radius)};
  }
  case ColliderShape::Box: {
    const Vec3T<T> e(c.half_extents);
    const Vec3T<T> clamped{std::clamp(q.x, -e.x, e.x), std::clamp(q.y, -e.y, e.y), std::clamp(q.z, -e.z, e.z)};
    if (length_sq(q - clamped) > T(kTiny)) {
      return {clamped, normalized_or(q - clamped, up), clamped}; // outside: nearest point on the box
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
    return {point, normal, point};
  }
  case ColliderShape::Mesh: {
    if (!c.mesh) {
      break;
    }
    const MeshClosest<T> hit =
        c.motion ? closest_on_moving_mesh(*c.mesh, *c.motion, c.motion_end, q) : closest_on_mesh(*c.mesh, q);
    if (c.motion) {
      // The same material point at the step's start: the deforming surface's own motion.
      return {hit.point, hit.normal, moving_mesh_point(*c.mesh, *c.motion, hit.face, hit.bary, c.motion_start)};
    }
    return {hit.point, hit.normal, hit.point};
  }
  }
  return {q, up, q};
}

template <typename T> bool outside_box(const Vec3T<T> &q, const Vec3 &lo, const Vec3 &hi, T grow) {
  for (int k = 0; k < 3; ++k) {
    if (q[k] < T(lo[k]) - grow || q[k] > T(hi[k]) + grow) {
      return true;
    }
  }
  return false;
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
    const bool cull = c.shape == ColliderShape::Mesh && c.mesh && c.cull_distance > 0.0F;
    Vec3 cull_lo;
    Vec3 cull_hi;
    if (cull) { // the bounds of a deforming mesh hold it over the whole tick
      cull_lo = c.motion ? c.motion->lo : c.mesh->lo;
      cull_hi = c.motion ? c.motion->hi : c.mesh->hi;
    }
    const T cull_local = T(c.cull_distance) / std::max(T(c.current.scale()), T(kTiny));
    const bool outside = c.shape == ColliderShape::Mesh && c.dat_body >= 0;
    for (size_t v = 0; v < n; ++v) {
      const size_t idx = v * shapes + s;
      const Vec3T<T> q = inverse_apply(c.current, Vec3T<T>(positions[v]));
      if (cull && outside_box(q, cull_lo, cull_hi, cull_local)) {
        points[idx] = Vec3T<T>(positions[v]) - up * T(1e8);
        normals[idx] = up;
        displacement[idx] = Vec3T<T>{};
        continue;
      }
      LocalHit<T> local = local_closest(c, q);
      if (outside && dot(q - local.point, local.normal) < T(0)) {
        local.normal = -local.normal; // see Collider::dat_body
      }
      const Vec3T<T> normal = normalized_or(apply_vector(c.current, local.normal), up);
      const Vec3T<T> point = apply(c.current, local.point) + normal * margin;
      // Motion of the same material surface point from the previous pose to the current one.
      const Vec3T<T> before =
          apply(c.previous, local.before) + normalized_or(apply_vector(c.previous, local.normal), up) * margin;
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

bool collider_near(const Collider &collider, const Vec3 &lo, const Vec3 &hi, float margin) {
  Vec3 local_lo;
  Vec3 local_hi;
  switch (collider.shape) {
  case ColliderShape::Plane:
    return true;
  case ColliderShape::Sphere:
    local_lo = Vec3{-collider.radius};
    local_hi = Vec3{collider.radius};
    break;
  case ColliderShape::Capsule:
    local_lo = {-collider.radius, -collider.half_height - collider.radius, -collider.radius};
    local_hi = -local_lo;
    break;
  case ColliderShape::Box:
    local_lo = -collider.half_extents;
    local_hi = collider.half_extents;
    break;
  case ColliderShape::Mesh:
    if (!collider.mesh) {
      return false;
    }
    local_lo = collider.motion ? collider.motion->lo : collider.mesh->lo;
    local_hi = collider.motion ? collider.motion->hi : collider.mesh->hi;
    break;
  }
  // World box of the local box's corners, grown by the surface margin.
  Vec3 wlo{std::numeric_limits<float>::infinity()};
  Vec3 whi{-std::numeric_limits<float>::infinity()};
  for (int corner = 0; corner < 8; ++corner) {
    const Vec3 p{(corner & 1) != 0 ? local_hi.x : local_lo.x, (corner & 2) != 0 ? local_hi.y : local_lo.y,
                 (corner & 4) != 0 ? local_hi.z : local_lo.z};
    const Vec3 w = collider.current.apply(p);
    wlo = vmin(wlo, w);
    whi = vmax(whi, w);
  }
  const float grow = margin + std::max(collider.margin, 0.0F);
  for (int k = 0; k < 3; ++k) {
    if (wlo[k] - grow > hi[k] || whi[k] + grow < lo[k]) {
      return false;
    }
  }
  return true;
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
