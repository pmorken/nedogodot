// Vertices attached to a point on a deforming surface (upstream: nedo/scene.py attachment_targets,
// the body attachments of its basketball, breakdancing and kick scenes): each attached vertex keeps
// a triangle of the surface, the barycentric weights of a point on it and an offset in the
// triangle's frame, so a waistband or a collar stays where it was put while the body moves.
//
// The triangle's frame has the columns (first edge, normal x first edge, normal), each unit, with
// the normal that of corners (a, b, c) wound counter-clockwise; the target is the barycentric
// point plus the offset in that frame. The simulation pulls each vertex towards its target with a
// spring (Attachments).
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "colliders.h"
#include "status.h"
#include "vec3.h"

namespace nedo {

struct SurfaceBinding {
  int32_t vertex = 0;                 // the attached (simulated) vertex
  std::array<int32_t, 3> corners{};   // the surface triangle's vertices
  Vec3 barycentric{1.0F, 0.0F, 0.0F}; // the point on it
  Vec3 offset;                        // from that point to the vertex, in the triangle's frame
};

// Where `binding`'s vertex belongs on `surface` (the surface's vertices now).
Vec3 surface_target(const std::vector<Vec3> &surface, const SurfaceBinding &binding);

// Binds each of `vertices` (at `positions`, one per vertex) to the nearest point of the surface
// (`surface` vertices, `faces` wound counter-clockwise seen from outside), keeping its offset from
// it. Fails when the surface has no usable triangle or a vertex is not finite.
Status bind_to_surface(const std::vector<int32_t> &vertices, const std::vector<Vec3> &positions,
                       const std::vector<Vec3> &surface, const std::vector<std::array<int32_t, 3>> &faces,
                       std::vector<SurfaceBinding> &out);

// The rotation and translation that best move points `from` onto `to` (least squares; Horn's
// quaternion method). With fewer than three points, or points on a line, only the translation of
// their centres is reliable and the rotation is the identity.
RigidTransform fit_rigid_motion(const std::vector<Vec3> &from, const std::vector<Vec3> &to);

} // namespace nedo
