#include "test_support.h"
#include "tet_io.h"
#include "tet_model.h"

using namespace nedo;

namespace {

// Two tets sharing the face (1, 2, 3), plus (TetGen) a negative-orientation corner order for the
// second one, so the importer has to flip it.
const char *kNode = R"(# a comment
5 3 0 0
1  0 0 0
2  1 0 0
3  0 1 0
4  0 0 1
5  1 1 1   # trailing comment
)";

const char *kEle = R"(2 4 0
1  1 3 2 4
2  3 2 4 5
)";

const char *kMsh2 = R"($MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
6
10 0 0 0
11 1 0 0
12 0 1 0
13 0 0 1
14 1 1 1
99 5 5 5
$EndNodes
$Elements
4
1 15 2 0 1 99
2 2 2 0 1 10 11 12
3 4 2 0 1 10 11 12 13
4 4 2 0 1 11 12 13 14
$EndElements
)";

const char *kMsh4 = R"($MeshFormat
4.1 0 8
$EndMeshFormat
$Nodes
2 5 1 5
0 1 0 1
1
0 0 0
3 1 0 4
2
3
4
5
1 0 0
0 1 0
0 0 1
1 1 1
$EndNodes
$Elements
2 3 1 3
2 1 2 1
1 1 2 3
3 1 4 2
2 1 2 3 4
3 2 3 4 5
$EndElements
)";

double volume6(const TetMesh &m, const std::array<int32_t, 4> &t) {
  const Vec3d a(m.vertices[static_cast<size_t>(t[0])]);
  return dot(Vec3d(m.vertices[static_cast<size_t>(t[1])]) - a,
             cross(Vec3d(m.vertices[static_cast<size_t>(t[2])]) - a, Vec3d(m.vertices[static_cast<size_t>(t[3])]) - a));
}

void check_two_tets(const TetMesh &mesh) {
  REQUIRE(mesh.vertices.size() == 5);
  REQUIRE(mesh.tets.size() == 2);
  for (const auto &t : mesh.tets) {
    CHECK(volume6(mesh, t) > 0.0);
  }
  CHECK(mesh.vertices[4].x == 1.0F);
  ClothModel model;
  const Status s = build_tet_model(mesh.vertices, mesh.tets, {}, TetMaterial{}, model);
  INFO(s.message());
  CHECK(s.ok());
  CHECK(model.faces.size() == 6); // two tets glued on one face
}

} // namespace

TEST_CASE("TetGen .node / .ele import (1-based, comments, orientation fixed)") {
  TetMesh mesh;
  TetImportReport report;
  const Status s = parse_tetgen(kNode, kEle, mesh, &report);
  INFO(s.message());
  REQUIRE(s.ok());
  check_two_tets(mesh);
  CHECK(report.flipped == 2); // both written with negative volume
  CHECK(report.dropped_vertices == 0);
}

TEST_CASE("TetGen import accepts 0-based numbering") {
  const std::string node = "4 3 0 0\n0 0 0 0\n1 1 0 0\n2 0 1 0\n3 0 0 1\n";
  const std::string ele = "1 4 0\n0 0 1 2 3\n";
  TetMesh mesh;
  REQUIRE(parse_tetgen(node, ele, mesh).ok());
  CHECK(mesh.tets.size() == 1);
  CHECK(volume6(mesh, mesh.tets[0]) == doctest::Approx(1.0));
}

TEST_CASE("Gmsh 2.2 import skips other elements and unreferenced nodes") {
  TetMesh mesh;
  TetImportReport report;
  const Status s = parse_gmsh(kMsh2, mesh, &report);
  INFO(s.message());
  REQUIRE(s.ok());
  check_two_tets(mesh);
  CHECK(report.dropped_vertices == 1); // node 99 belongs only to a point element
}

TEST_CASE("Gmsh 4.1 import reads node and element blocks") {
  TetMesh mesh;
  const Status s = parse_gmsh(kMsh4, mesh);
  INFO(s.message());
  REQUIRE(s.ok());
  check_two_tets(mesh);
}

TEST_CASE("tet importers reject malformed input") {
  TetMesh mesh;
  CHECK_FALSE(parse_tetgen("", kEle, mesh).ok());
  CHECK_FALSE(parse_tetgen(kNode, "", mesh).ok());
  CHECK_FALSE(parse_tetgen(kNode, "1 4 0\n1 1 2 3 9\n", mesh).ok()); // unknown vertex
  CHECK_FALSE(parse_tetgen(kNode, "1 4 0\n1 1 2 2 4\n", mesh).ok()); // repeated corner
  CHECK_FALSE(parse_tetgen("3 3 0 0\n1 0 0 0\n2 1 0 0\n3 0 1 0\n", "1 4 0\n1 1 2 3 3\n", mesh).ok());
  CHECK_FALSE(parse_gmsh("$MeshFormat\n4.1 1 8\n$EndMeshFormat\n", mesh).ok()); // binary
  CHECK_FALSE(parse_gmsh("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n", mesh).ok()); // no nodes
  CHECK_FALSE(parse_gmsh("not a mesh", mesh).ok());
  std::string unknown = kMsh2;
  unknown.replace(unknown.find("11 12 13 14"), 11, "11 12 13 77");
  CHECK_FALSE(parse_gmsh(unknown, mesh).ok());
  std::string flat = kMsh2;
  flat.replace(flat.find("14 1 1 1"), 8, "14 1 1 0"); // coplanar with nodes 11, 12... still not flat
  CHECK(parse_gmsh(flat, mesh).ok());
  std::string no_tets = kMsh2;
  no_tets.replace(no_tets.find("3 4 2 0 1"), 9, "3 2 2 0 1");
  no_tets.replace(no_tets.find("4 4 2 0 1"), 9, "4 2 2 0 1");
  CHECK_FALSE(parse_gmsh(no_tets, mesh).ok());
}
