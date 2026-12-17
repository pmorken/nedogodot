#include "surface_attachments.h"

#include <cmath>

#include "collider_mesh.h"

namespace nedo {

namespace {

// The triangle's frame (upstream attachment_targets): unit first edge, normal x first edge, normal.
std::array<Vec3, 3> triangle_frame(const Vec3 &a, const Vec3 &b, const Vec3 &c) {
  const Vec3 first = normalized(b - a);
  const Vec3 normal = normalized(cross(first, c - a));
  return {first, cross(normal, first), normal};
}

} // namespace

Vec3 surface_target(const std::vector<Vec3> &surface, const SurfaceBinding &binding) {
  const Vec3 &a = surface[static_cast<size_t>(binding.corners[0])];
  const Vec3 &b = surface[static_cast<size_t>(binding.corners[1])];
  const Vec3 &c = surface[static_cast<size_t>(binding.corners[2])];
  const std::array<Vec3, 3> frame = triangle_frame(a, b, c);
  const Vec3 point = a * binding.barycentric.x + b * binding.barycentric.y + c * binding.barycentric.z;
  return point + frame[0] * binding.offset.x + frame[1] * binding.offset.y + frame[2] * binding.offset.z;
}

Status bind_to_surface(const std::vector<int32_t> &vertices, const std::vector<Vec3> &positions,
                       const std::vector<Vec3> &surface, const std::vector<std::array<int32_t, 3>> &faces,
                       std::vector<SurfaceBinding> &out) {
  out.clear();
  if (vertices.size() != positions.size()) {
    return Status::error("bind_to_surface: expected one position per vertex");
  }
  ColliderMesh mesh;
  Status built = ColliderMesh::build(surface, faces, mesh);
  if (!built.ok()) {
    return built;
  }
  out.reserve(vertices.size());
  for (size_t i = 0; i < vertices.size(); ++i) {
    const Vec3 &x = positions[i];
    if (!std::isfinite(x.x) || !std::isfinite(x.y) || !std::isfinite(x.z)) {
      return Status::error("bind_to_surface: a vertex position is not finite");
    }
    const MeshClosest<float> hit = closest_on_mesh(mesh, x);
    // The mesh keeps the surface's vertices; its faces are reordered, not rewritten.
    const std::array<int32_t, 3> &corners = mesh.faces[static_cast<size_t>(hit.face)];
    SurfaceBinding binding;
    binding.vertex = vertices[i];
    binding.corners = corners;
    binding.barycentric = hit.bary;
    const std::array<Vec3, 3> frame =
        triangle_frame(surface[static_cast<size_t>(corners[0])], surface[static_cast<size_t>(corners[1])],
                       surface[static_cast<size_t>(corners[2])]);
    const Vec3 d = x - surface_target(surface, binding); // the offset is still zero here
    binding.offset = {dot(d, frame[0]), dot(d, frame[1]), dot(d, frame[2])};
    out.push_back(binding);
  }
  return {};
}

} // namespace nedo
