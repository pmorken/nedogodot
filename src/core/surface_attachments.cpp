#include "surface_attachments.h"

#include <algorithm>
#include <array>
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

RigidTransform fit_rigid_motion(const std::vector<Vec3> &from, const std::vector<Vec3> &to) {
  RigidTransform out;
  const size_t n = std::min(from.size(), to.size());
  if (n == 0) {
    return out;
  }
  Vec3d a_centre;
  Vec3d b_centre;
  for (size_t i = 0; i < n; ++i) {
    a_centre += Vec3d(from[i]);
    b_centre += Vec3d(to[i]);
  }
  a_centre = a_centre / static_cast<double>(n);
  b_centre = b_centre / static_cast<double>(n);
  // Cross-covariance S[r][c] = sum a_r b_c of the centred points.
  std::array<std::array<double, 3>, 3> s{};
  for (size_t i = 0; i < n; ++i) {
    const Vec3d a = Vec3d(from[i]) - a_centre;
    const Vec3d b = Vec3d(to[i]) - b_centre;
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        s[static_cast<size_t>(r)][static_cast<size_t>(c)] += a[r] * b[c];
      }
    }
  }
  // Horn's symmetric 4 x 4 matrix; its largest eigenvector is the rotation's quaternion (w, x, y, z).
  const double sxx = s[0][0];
  const double sxy = s[0][1];
  const double sxz = s[0][2];
  const double syx = s[1][0];
  const double syy = s[1][1];
  const double syz = s[1][2];
  const double szx = s[2][0];
  const double szy = s[2][1];
  const double szz = s[2][2];
  std::array<std::array<double, 4>, 4> m = {{
      {sxx + syy + szz, syz - szy, szx - sxz, sxy - syx},
      {syz - szy, sxx - syy - szz, sxy + syx, szx + sxz},
      {szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy},
      {sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz},
  }};
  double scale = 0.0;
  for (const auto &row : m) {
    for (const double v : row) {
      scale = std::max(scale, std::fabs(v));
    }
  }
  std::array<double, 4> q = {1.0, 0.0, 0.0, 0.0};
  if (n >= 3 && scale > 0.0) {
    // Cyclic Jacobi rotations diagonalise m; v collects the eigenvectors (columns).
    std::array<std::array<double, 4>, 4> v = {{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}}};
    for (int sweep = 0; sweep < 50; ++sweep) {
      double off = 0.0;
      for (size_t p = 0; p < 4; ++p) {
        for (size_t r = p + 1; r < 4; ++r) {
          off += m[p][r] * m[p][r];
        }
      }
      if (off <= 1e-24 * scale * scale) {
        break;
      }
      for (size_t p = 0; p < 4; ++p) {
        for (size_t r = p + 1; r < 4; ++r) {
          if (std::fabs(m[p][r]) <= 1e-30 * scale) {
            continue;
          }
          const double theta = (m[r][r] - m[p][p]) / (2.0 * m[p][r]);
          const double t = (theta >= 0.0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
          const double c = 1.0 / std::sqrt(t * t + 1.0);
          const double sn = t * c;
          for (size_t k = 0; k < 4; ++k) {
            const double mkp = m[k][p];
            const double mkr = m[k][r];
            m[k][p] = c * mkp - sn * mkr;
            m[k][r] = sn * mkp + c * mkr;
          }
          for (size_t k = 0; k < 4; ++k) {
            const double mpk = m[p][k];
            const double mrk = m[r][k];
            m[p][k] = c * mpk - sn * mrk;
            m[r][k] = sn * mpk + c * mrk;
          }
          for (size_t k = 0; k < 4; ++k) {
            const double vkp = v[k][p];
            const double vkr = v[k][r];
            v[k][p] = c * vkp - sn * vkr;
            v[k][r] = sn * vkp + c * vkr;
          }
        }
      }
    }
    size_t best = 0;
    for (size_t k = 1; k < 4; ++k) {
      if (m[k][k] > m[best][best]) {
        best = k;
      }
    }
    // A clear largest eigenvalue: points in general position (on a line, two tie).
    std::array<double, 4> sorted = {m[0][0], m[1][1], m[2][2], m[3][3]};
    std::sort(sorted.begin(), sorted.end());
    if (sorted[3] - sorted[2] > 1e-9 * scale) {
      q = {v[0][best], v[1][best], v[2][best], v[3][best]};
    }
  }
  const double w = q[0];
  const double x = q[1];
  const double y = q[2];
  const double z = q[3];
  const double len = std::sqrt(w * w + x * x + y * y + z * z);
  const double qw = w / len;
  const double qx = x / len;
  const double qy = y / len;
  const double qz = z / len;
  const Vec3d c0(1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy + qw * qz), 2 * (qx * qz - qw * qy));
  const Vec3d c1(2 * (qx * qy - qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz + qw * qx));
  const Vec3d c2(2 * (qx * qz + qw * qy), 2 * (qy * qz - qw * qx), 1 - 2 * (qx * qx + qy * qy));
  out.basis = {Vec3(c0), Vec3(c1), Vec3(c2)};
  const Vec3d moved = c0 * a_centre.x + c1 * a_centre.y + c2 * a_centre.z;
  out.origin = Vec3(b_centre - moved);
  return out;
}

} // namespace nedo
