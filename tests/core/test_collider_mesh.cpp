#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <random>

#include "collider_mesh.h"
#include "colliders.h"
#include "test_support.h"
#include "tet_meshes.h"

using namespace nedo;
using namespace nedo::test;

namespace {

RigidTransform pose_from(const std::vector<float> &v) {
  RigidTransform t;
  t.basis = {Vec3{v[0], v[1], v[2]}, Vec3{v[3], v[4], v[5]}, Vec3{v[6], v[7], v[8]}};
  t.origin = {v[9], v[10], v[11]};
  return t;
}

// The boundary of a generated tet ball: a closed, round triangle mesh, as a triangle soup.
std::vector<Vec3> ball_soup(float radius, int resolution) {
  TetMesh ball;
  REQUIRE(make_tet_ball(radius, resolution, ball).ok());
  // Boundary faces: tet faces used once, wound outwards (as build_tet_model).
  static constexpr std::array<std::array<size_t, 3>, 4> kLocal = {{{0, 2, 1}, {0, 3, 2}, {0, 1, 3}, {1, 2, 3}}};
  std::map<std::array<int32_t, 3>, int> counts;
  auto key = [](std::array<int32_t, 3> f) {
    std::sort(f.begin(), f.end());
    return f;
  };
  for (const auto &t : ball.tets) {
    for (const auto &l : kLocal) {
      ++counts[key({t[l[0]], t[l[1]], t[l[2]]})];
    }
  }
  std::vector<Vec3> soup;
  for (const auto &t : ball.tets) {
    for (const auto &l : kLocal) {
      const std::array<int32_t, 3> f = {t[l[0]], t[l[1]], t[l[2]]};
      if (counts[key(f)] == 1) {
        for (const int32_t v : f) {
          soup.push_back(ball.vertices[static_cast<size_t>(v)]);
        }
      }
    }
  }
  return soup;
}

// A flat n x n grid in the XZ plane at y = 0, faces wound counter-clockwise seen from above.
std::vector<Vec3> grid_soup(int n, float size) {
  std::vector<Vec3> soup;
  auto at = [&](int i, int j) {
    return Vec3{size * (static_cast<float>(i) / static_cast<float>(n) - 0.5F), 0.0F,
                size * (static_cast<float>(j) / static_cast<float>(n) - 0.5F)};
  };
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      for (const Vec3 &p : {at(i, j), at(i, j + 1), at(i + 1, j + 1), at(i, j), at(i + 1, j + 1), at(i + 1, j)}) {
        soup.push_back(p);
      }
    }
  }
  return soup;
}

} // namespace

TEST_CASE("mesh collider contact planes match upstream BodyContactQuery (golden)") {
  const TensorArchive fx = load_fixture("mesh_contact.nta");
  const std::vector<Vec3> vertices = vec3s(get(fx, "body.vertices"));
  const auto faces = int_rows<3>(get(fx, "body.faces"));
  std::vector<Vec3> soup;
  for (const auto &f : faces) {
    for (const int32_t v : f) {
      soup.push_back(vertices[static_cast<size_t>(v)]);
    }
  }
  std::vector<ColliderMesh> parts;
  REQUIRE(collider_meshes_from_triangles(soup, parts).ok());
  const auto expected_parts = static_cast<size_t>(get(fx, "parts").f32.at(0));
  REQUIRE(parts.size() == expected_parts); // the icosphere and the box

  std::vector<Collider> colliders;
  for (ColliderMesh &part : parts) {
    Collider c;
    c.shape = ColliderShape::Mesh;
    c.mesh = std::make_shared<const ColliderMesh>(std::move(part));
    c.previous = pose_from(get(fx, "pose.previous").f32);
    c.current = pose_from(get(fx, "pose.current").f32);
    colliders.push_back(c);
  }
  const std::vector<Vec3> candidates = vec3s(get(fx, "candidates"));
  BodyPlanes planes;
  build_body_planes(colliders, candidates, planes);
  const std::vector<Vec3> points = vec3s(get(fx, "expected.points"));
  const std::vector<Vec3> displacement = vec3s(get(fx, "expected.displacement"));
  const std::vector<Vec3> normals = vec3s(get(fx, "expected.normals"));
  REQUIRE(planes.points.size() == points.size());
  double worst_point = 0.0;
  double worst_displacement = 0.0;
  double worst_normal = 0.0;
  for (size_t i = 0; i < points.size(); ++i) {
    worst_point = std::max(worst_point, static_cast<double>(length(planes.points[i] - points[i])));
    worst_displacement =
        std::max(worst_displacement, static_cast<double>(length(planes.displacement[i] - displacement[i])));
    // A normal is the direction from the closest point, so its error grows as 1 / distance.
    const double distance = std::max(1e-3, static_cast<double>(length(candidates[i / parts.size()] - points[i])));
    worst_normal = std::max(worst_normal, static_cast<double>(length(planes.normals[i] - normals[i])) * distance);
  }
  CHECK(worst_point <= 2e-6);
  CHECK(worst_displacement <= 2e-6);
  CHECK(worst_normal <= 2e-7); // radians x metres
}

TEST_CASE("the mesh BVH finds the same closest point as testing every face") {
  std::vector<ColliderMesh> parts;
  REQUIRE(collider_meshes_from_triangles(ball_soup(0.3F, 8), parts).ok());
  REQUIRE(parts.size() == 1);
  const ColliderMesh &mesh = parts[0];
  std::mt19937 rng(3);
  std::uniform_real_distribution<float> coord(-0.6F, 0.6F);
  for (int i = 0; i < 2000; ++i) {
    const Vec3 q{coord(rng), coord(rng), coord(rng)};
    const MeshClosest<float> fast = closest_on_mesh(mesh, q);
    const MeshClosest<float> slow = closest_on_mesh_brute_force(mesh, q);
    REQUIRE(fast.face >= 0);
    CHECK(length(q - fast.point) == doctest::Approx(length(q - slow.point)).epsilon(1e-6));
  }
}

TEST_CASE("closed mesh normals point out of the mesh, inside and outside") {
  std::vector<ColliderMesh> parts;
  REQUIRE(collider_meshes_from_triangles(ball_soup(0.3F, 6), parts).ok());
  const ColliderMesh &mesh = parts[0];
  std::mt19937 rng(5);
  std::uniform_real_distribution<float> unit(-1.0F, 1.0F);
  for (int i = 0; i < 500; ++i) {
    const Vec3 direction = normalized(Vec3{unit(rng), unit(rng), unit(rng)});
    for (const float r : {0.05F, 0.2F, 0.28F, 0.32F, 0.5F}) {
      const Vec3 q = direction * r;
      const MeshClosest<float> hit = closest_on_mesh(mesh, q);
      // Roughly radial on a ball, whether q is inside or outside.
      CHECK(dot(hit.normal, direction) > 0.5F);
      // Inside the faceted ball the closest point lies further out, outside further in.
      const float side = dot(q - hit.point, hit.normal);
      CHECK((side >= 0.0F) == (length(q) >= length(hit.point)));
    }
  }
}

TEST_CASE("open meshes are solid behind their faces; parts and welding") {
  std::vector<ColliderMesh> parts;
  std::vector<Vec3> soup = grid_soup(6, 1.0F);
  REQUIRE(collider_meshes_from_triangles(soup, parts).ok());
  REQUIRE(parts.size() == 1);
  CHECK(parts[0].vertices.size() == 49); // corners welded
  const MeshClosest<float> above = closest_on_mesh(parts[0], Vec3{0.12F, 0.1F, -0.07F});
  const MeshClosest<float> below = closest_on_mesh(parts[0], Vec3{0.12F, -0.1F, -0.07F});
  CHECK(above.normal.y == doctest::Approx(1.0F));
  CHECK(below.normal.y == doctest::Approx(1.0F)); // behind the faces is inside: pushed out through them
  CHECK(above.point.y == doctest::Approx(0.0F));
  // On the surface: the face normal.
  CHECK(closest_on_mesh(parts[0], Vec3{0.12F, 0.0F, -0.07F}).normal.y == doctest::Approx(1.0F));

  // A second, separate grid is a second part; degenerate triangles are dropped.
  for (const Vec3 &p : grid_soup(2, 0.5F)) {
    soup.push_back(p + Vec3{0.0F, 1.0F, 0.0F});
  }
  soup.insert(soup.end(), {Vec3{5, 5, 5}, Vec3{5, 5, 5}, Vec3{6, 5, 5}});
  REQUIRE(collider_meshes_from_triangles(soup, parts).ok());
  CHECK(parts.size() == 2);
  CHECK(parts[1].faces.size() == 8);

  std::vector<ColliderMesh> none;
  CHECK_FALSE(collider_meshes_from_triangles({Vec3{}, Vec3{}}, none).ok());
  CHECK_FALSE(collider_meshes_from_triangles({Vec3{}, Vec3{}, Vec3{}}, none).ok());
}

TEST_CASE("a mesh in DAT pushes cloth out on its own side, never in") {
  // DAT keeps cloth outside the copy, so a vertex the inside test puts behind the faces (here an
  // open sheet's back; on a character, a fold of the skinned surface) is pushed away from it, not
  // through it with a force growing as the square of its distance.
  std::vector<ColliderMesh> parts;
  REQUIRE(collider_meshes_from_triangles(grid_soup(6, 1.0F), parts).ok());
  Collider sheet;
  sheet.shape = ColliderShape::Mesh;
  sheet.mesh = std::make_shared<const ColliderMesh>(parts[0]);
  const std::vector<Vec3> positions = {Vec3{0.12F, 0.1F, -0.07F}, Vec3{0.12F, -0.1F, -0.07F}};
  BodyPlanes free;
  build_body_planes({sheet}, positions, free);
  sheet.dat_body = 0;
  BodyPlanes in_dat;
  build_body_planes({sheet}, positions, in_dat);
  const auto side = [&](const BodyPlanes &planes, size_t v) {
    return dot(positions[v] - planes.points[v], planes.normals[v]);
  };
  CHECK(side(free, 0) == doctest::Approx(0.1F));
  CHECK(side(free, 1) == doctest::Approx(-0.1F)); // behind the faces: 10 cm deep
  CHECK(side(in_dat, 0) == doctest::Approx(0.1F));
  CHECK(side(in_dat, 1) == doctest::Approx(0.1F)); // 10 cm clear, on its own side
  CHECK(in_dat.normals[1].y == doctest::Approx(-1.0F));
  CHECK(length(in_dat.points[1] - free.points[1]) == 0.0F);
}

TEST_CASE("mesh colliders skip far vertices, and far colliders can be dropped") {
  std::vector<ColliderMesh> parts;
  REQUIRE(collider_meshes_from_triangles(ball_soup(0.3F, 6), parts).ok());
  Collider c;
  c.shape = ColliderShape::Mesh;
  c.mesh = std::make_shared<const ColliderMesh>(parts[0]);
  c.current.origin = {1.0F, 0.0F, 0.0F};
  c.previous = c.current;
  c.cull_distance = 0.1F;
  const std::vector<Vec3> positions = {Vec3{1.0F, 0.35F, 0.0F}, Vec3{1.0F, 0.45F, 0.0F}};
  BodyPlanes culled;
  build_body_planes({c}, positions, culled);
  c.cull_distance = 0.0F;
  BodyPlanes full;
  build_body_planes({c}, positions, full);
  // 5 cm above the ball (inside the cull distance): the same plane either way.
  CHECK(length(culled.points[0] - full.points[0]) == 0.0F);
  CHECK(length(culled.normals[0] - full.normals[0]) == 0.0F);
  // 15 cm above its bounds: a plane far below the vertex, no displacement.
  CHECK(culled.points[1].y < -1e7F);
  CHECK(culled.normals[1].y == 1.0F);
  CHECK(length(culled.displacement[1]) == 0.0F);
  CHECK(full.points[1].y == doctest::Approx(0.3F).epsilon(0.01));

  const Vec3 lo{-0.2F, -0.2F, -0.2F};
  const Vec3 hi{0.2F, 0.2F, 0.2F};
  CHECK_FALSE(collider_near(c, lo, hi, 0.4F)); // the ball spans x in [0.7, 1.3]
  CHECK(collider_near(c, lo, hi, 0.6F));
  Collider plane;
  plane.shape = ColliderShape::Plane;
  CHECK(collider_near(plane, Vec3{100.0F}, Vec3{101.0F}, 0.0F));
  Collider sphere;
  sphere.radius = 0.1F;
  sphere.current.origin = {0.0F, 0.35F, 0.0F};
  CHECK(collider_near(sphere, lo, hi, 0.06F));
  CHECK_FALSE(collider_near(sphere, lo, hi, 0.04F));
}

TEST_CASE("convex hulls of point clouds") {
  std::mt19937 rng(9);
  std::uniform_real_distribution<float> unit(-1.0F, 1.0F);
  std::vector<Vec3> points;
  for (int x = -1; x <= 1; x += 2) {
    for (int y = -1; y <= 1; y += 2) {
      for (int z = -1; z <= 1; z += 2) {
        points.push_back(
            Vec3{0.5F * static_cast<float>(x), 0.3F * static_cast<float>(y), 0.2F * static_cast<float>(z)});
      }
    }
  }
  for (int i = 0; i < 200; ++i) {
    points.push_back(Vec3{0.45F * unit(rng), 0.25F * unit(rng), 0.15F * unit(rng)}); // inside the box
  }
  std::vector<Vec3> vertices;
  std::vector<std::array<int32_t, 3>> faces;
  REQUIRE(convex_hull(points, vertices, faces).ok());
  CHECK(vertices.size() == 8);
  CHECK(faces.size() == 12);
  ColliderMesh mesh;
  REQUIRE(ColliderMesh::build(vertices, faces, mesh).ok());
  // Outward winding: the box's interior points are inside, points beyond its faces outside.
  // From the centre the nearest faces are at z = +-0.2; the normal points out through one of them.
  const MeshClosest<float> centre = closest_on_mesh(mesh, Vec3{0.0F, 0.0F, 0.0F});
  CHECK(std::fabs(centre.normal.z) == doctest::Approx(1.0F));
  CHECK(centre.normal.z * centre.point.z > 0.0F);
  const MeshClosest<float> out = closest_on_mesh(mesh, Vec3{0.8F, 0.0F, 0.0F});
  CHECK(out.normal.x == doctest::Approx(1.0F));
  CHECK(out.point.x == doctest::Approx(0.5F));

  // A random cloud: every point on or inside the hull.
  std::vector<Vec3> cloud;
  for (int i = 0; i < 300; ++i) {
    cloud.push_back(normalized(Vec3{unit(rng), unit(rng), unit(rng)}) * (0.5F + 0.5F * std::fabs(unit(rng))));
  }
  REQUIRE(convex_hull(cloud, vertices, faces).ok());
  REQUIRE(ColliderMesh::build(vertices, faces, mesh).ok());
  for (const Vec3 &q : cloud) {
    const MeshClosest<float> hit = closest_on_mesh(mesh, q);
    CHECK(dot(q - hit.point, hit.normal) <= 1e-5F);
  }
  CHECK_FALSE(convex_hull({Vec3{0, 0, 0}, Vec3{1, 0, 0}, Vec3{0, 1, 0}, Vec3{1, 1, 0}}, vertices, faces).ok());
}

namespace {

bool same(const Vec3 &a, const Vec3 &b) { return a.x == b.x && a.y == b.y && a.z == b.z; }

// A tet-ball surface as one ColliderMesh.
ColliderMesh deforming_ball() {
  std::vector<ColliderMesh> parts;
  REQUIRE(collider_meshes_from_triangles(ball_soup(0.3F, 6), parts).ok());
  REQUIRE(parts.size() == 1);
  return std::move(parts[0]);
}

// The ball's vertices twisted about Y by `twist` radians per metre of height (and stretched along
// Y with it), then moved by `offset`.
std::vector<Vec3> deformed(const std::vector<Vec3> &rest, float twist, const Vec3 &offset) {
  std::vector<Vec3> out;
  for (const Vec3 &p : rest) {
    const float a = twist * p.y;
    const Vec3 twisted{std::cos(a) * p.x - std::sin(a) * p.z, p.y * (1.0F + 0.5F * twist),
                       std::sin(a) * p.x + std::cos(a) * p.z};
    out.push_back(twisted + offset);
  }
  return out;
}

} // namespace

TEST_CASE("a deforming mesh that does not move answers as the rigid mesh, bit for bit") {
  const ColliderMesh mesh = deforming_ball();
  MeshMotion motion;
  REQUIRE(MeshMotion::make(mesh, mesh.vertices, mesh.vertices, motion).ok());
  CHECK(same(motion.lo, mesh.lo));
  CHECK(same(motion.hi, mesh.hi));
  std::mt19937 rng(11);
  std::uniform_real_distribution<float> coord(-0.5F, 0.5F);
  std::uniform_real_distribution<float> time(0.0F, 1.0F);
  for (int i = 0; i < 2000; ++i) {
    // Points far from the surface and near it, so faces, edges and vertices are all closest.
    const Vec3 q = Vec3{coord(rng), coord(rng), coord(rng)} * (i % 3 == 0 ? 1.0F : 0.62F);
    const MeshClosest<float> rigid = closest_on_mesh(mesh, q);
    const MeshClosest<float> moving = closest_on_moving_mesh(mesh, motion, time(rng), q);
    REQUIRE(rigid.face == moving.face);
    CHECK(same(rigid.point, moving.point));
    CHECK(same(rigid.normal, moving.normal));
  }
}

TEST_CASE("a deforming mesh answers as a mesh built where its vertices are") {
  const ColliderMesh mesh = deforming_ball();
  MeshMotion motion;
  REQUIRE(
      MeshMotion::make(mesh, deformed(mesh.vertices, 0.0F, {}), deformed(mesh.vertices, 2.5F, {0.05F, 0, 0}), motion)
          .ok());
  std::mt19937 rng(12);
  std::uniform_real_distribution<float> coord(-0.6F, 0.6F);
  for (const float t : {0.0F, 0.3F, 0.75F, 1.0F}) {
    std::vector<Vec3> now(mesh.vertices.size());
    for (size_t v = 0; v < now.size(); ++v) {
      now[v] = motion.at<float>(v, t);
      // The refitted bounds hold the vertices at every time of the tick.
      for (int k = 0; k < 3; ++k) {
        CHECK(now[v][k] >= motion.lo[k]);
        CHECK(now[v][k] <= motion.hi[k]);
      }
    }
    ColliderMesh rebuilt;
    REQUIRE(ColliderMesh::build(now, mesh.faces, rebuilt).ok());
    for (int i = 0; i < 500; ++i) {
      const Vec3 q{coord(rng), coord(rng), coord(rng)};
      const MeshClosest<float> fast = closest_on_moving_mesh(mesh, motion, t, q);
      const MeshClosest<float> slow = closest_on_moving_mesh_brute_force(mesh, motion, t, q);
      const MeshClosest<float> built = closest_on_mesh(rebuilt, q);
      REQUIRE(fast.face >= 0);
      CHECK(length(q - fast.point) == doctest::Approx(length(q - slow.point)).epsilon(1e-6));
      CHECK(length(q - fast.point) == doctest::Approx(length(q - built.point)).epsilon(1e-5));
      CHECK(length(fast.normal - built.normal) <= 1e-4F);
      CHECK(length(moving_mesh_point(mesh, motion, fast.face, fast.bary, t) - fast.point) <= 1e-6F);
    }
  }
}

TEST_CASE("a deforming mesh collider's planes carry the surface's own motion") {
  // A ball translating by d over the tick, as a deforming mesh, matches the same ball moved by its
  // pose, substep by substep.
  const auto mesh = std::make_shared<const ColliderMesh>(deforming_ball());
  const Vec3 d{0.06F, -0.02F, 0.03F};
  std::vector<Vec3> to = mesh->vertices;
  for (Vec3 &p : to) {
    p += d;
  }
  auto motion = std::make_shared<MeshMotion>();
  REQUIRE(MeshMotion::make(*mesh, mesh->vertices, to, *motion).ok());
  std::mt19937 rng(13);
  std::uniform_real_distribution<float> coord(-0.5F, 0.5F);
  std::vector<Vec3> positions;
  for (int i = 0; i < 300; ++i) {
    positions.push_back({coord(rng), coord(rng), coord(rng)});
  }
  for (const auto &[t0, t1] : {std::pair{0.0F, 0.2F}, std::pair{0.4F, 0.6F}, std::pair{0.8F, 1.0F}}) {
    Collider deforming;
    deforming.shape = ColliderShape::Mesh;
    deforming.mesh = mesh;
    deforming.motion = motion;
    deforming.motion_start = t0;
    deforming.motion_end = t1;
    deforming.margin = 0.01F;
    Collider rigid = deforming;
    rigid.motion = nullptr;
    rigid.previous.origin = d * t0;
    rigid.current.origin = d * t1;
    BodyPlanes a;
    BodyPlanes b;
    build_body_planes({deforming}, positions, a);
    build_body_planes({rigid}, positions, b);
    for (size_t i = 0; i < positions.size(); ++i) {
      // Projecting a far point onto a small face rounds in proportion to its distance.
      const float slack = 1e-5F * (1.0F + 10.0F * length(positions[i] - b.points[i]));
      CHECK(length(a.points[i] - b.points[i]) <= slack);
      CHECK(length(a.normals[i] - b.normals[i]) <= 1e-4F);
      CHECK(length(a.displacement[i] - b.displacement[i]) <= slack);
    }
  }
}

TEST_CASE("deforming mesh colliders: swept bounds for culling, and size checks") {
  const auto mesh = std::make_shared<const ColliderMesh>(deforming_ball());
  std::vector<Vec3> to = mesh->vertices;
  for (Vec3 &p : to) {
    p += Vec3{2.0F, 0, 0};
  }
  auto motion = std::make_shared<MeshMotion>();
  REQUIRE(MeshMotion::make(*mesh, mesh->vertices, to, *motion).ok());
  CHECK(motion->lo.x == doctest::Approx(mesh->lo.x));
  CHECK(motion->hi.x == doctest::Approx(mesh->hi.x + 2.0F));
  Collider c;
  c.shape = ColliderShape::Mesh;
  c.mesh = mesh;
  c.motion = motion;
  // Between the two ends: near, though neither the rest mesh nor the end is there.
  CHECK(collider_near(c, Vec3{1.0F, -0.1F, -0.1F}, Vec3{1.1F, 0.1F, 0.1F}, 0.0F));
  CHECK_FALSE(collider_near(c, Vec3{3.0F, -0.1F, -0.1F}, Vec3{3.1F, 0.1F, 0.1F}, 0.0F));

  MeshMotion bad;
  CHECK_FALSE(MeshMotion::make(*mesh, mesh->vertices, {Vec3{}}, bad).ok());
}
