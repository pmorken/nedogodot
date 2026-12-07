// Conversions between Godot math types and the core's types.
#pragma once

#include <godot_cpp/variant/transform3d.hpp>
#include <godot_cpp/variant/vector3.hpp>

#include "colliders.h"
#include "vec3.h"

namespace godot {

inline nedo::Vec3 to_nedo(const Vector3 &v) {
  return {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z)};
}

inline Vector3 to_godot(const nedo::Vec3 &v) { return {v.x, v.y, v.z}; }

inline nedo::RigidTransform to_nedo(const Transform3D &t) {
  nedo::RigidTransform r;
  r.basis = {to_nedo(t.basis.get_column(0)), to_nedo(t.basis.get_column(1)), to_nedo(t.basis.get_column(2))};
  r.origin = to_nedo(t.origin);
  return r;
}

} // namespace godot
