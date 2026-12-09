#include "tet_io.h"

#include <cmath>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace nedo {

namespace {

// Lines without comments ('#' to the end of the line) and without blank lines.
std::vector<std::string> content_lines(const std::string &text) {
  std::vector<std::string> lines;
  std::istringstream in(text);
  std::string line;
  while (std::getline(in, line)) {
    const size_t hash = line.find('#');
    if (hash != std::string::npos) {
      line.resize(hash);
    }
    if (line.find_first_not_of(" \t\r") != std::string::npos) {
      lines.push_back(line);
    }
  }
  return lines;
}

template <typename... T> bool read_values(const std::string &line, T &...values) {
  std::istringstream in(line);
  return static_cast<bool>((in >> ... >> values));
}

std::string at_line(const char *what, size_t line) {
  return std::string(what) + " (line " + std::to_string(line + 1) + ")";
}

double volume6(const std::vector<Vec3> &v, const std::array<int32_t, 4> &t) {
  const Vec3d a(v[static_cast<size_t>(t[0])]);
  return dot(Vec3d(v[static_cast<size_t>(t[1])]) - a,
             cross(Vec3d(v[static_cast<size_t>(t[2])]) - a, Vec3d(v[static_cast<size_t>(t[3])]) - a));
}

} // namespace

Status finish_tet_mesh(TetMesh &mesh, TetImportReport *report) {
  TetImportReport local;
  TetImportReport &r = report != nullptr ? *report : local;
  r = TetImportReport{};
  if (mesh.tets.empty()) {
    return Status::error("tet mesh: no tetrahedra");
  }
  std::vector<int32_t> remap(mesh.vertices.size(), -1);
  for (const auto &t : mesh.tets) {
    for (const int32_t v : t) {
      if (v < 0 || static_cast<size_t>(v) >= mesh.vertices.size()) {
        return Status::error("tet mesh: a tetrahedron references a vertex that does not exist");
      }
      remap[static_cast<size_t>(v)] = 0;
    }
  }
  std::vector<Vec3> kept;
  for (size_t v = 0; v < remap.size(); ++v) {
    if (remap[v] == 0) {
      remap[v] = static_cast<int32_t>(kept.size());
      kept.push_back(mesh.vertices[v]);
    }
  }
  r.dropped_vertices = mesh.vertices.size() - kept.size();
  mesh.vertices = std::move(kept);
  double scale = 0.0;
  for (const Vec3 &p : mesh.vertices) {
    scale = std::max({scale, static_cast<double>(std::fabs(p.x)), static_cast<double>(std::fabs(p.y)),
                      static_cast<double>(std::fabs(p.z))});
  }
  for (size_t t = 0; t < mesh.tets.size(); ++t) {
    auto &tet = mesh.tets[t];
    for (int32_t &v : tet) {
      v = remap[static_cast<size_t>(v)];
    }
    const double v6 = volume6(mesh.vertices, tet);
    // Flat relative to the mesh size and float precision.
    if (!(std::fabs(v6) > 1e-18 * scale * scale * scale) || !std::isfinite(v6)) {
      return Status::error("tet mesh: tetrahedron " + std::to_string(t) + " is flat or has repeated corners");
    }
    if (v6 < 0.0) {
      std::swap(tet[1], tet[2]);
      ++r.flipped;
    }
  }
  return {};
}

Status parse_tetgen(const std::string &node_text, const std::string &ele_text, TetMesh &out, TetImportReport *report) {
  const std::vector<std::string> nodes = content_lines(node_text);
  const std::vector<std::string> eles = content_lines(ele_text);
  size_t count = 0;
  int dim = 0;
  if (nodes.empty() || !read_values(nodes[0], count, dim) || dim != 3 || count == 0 || nodes.size() < count + 1) {
    return Status::error("TetGen .node: expected '<points> 3 <attributes> <markers>' and that many points");
  }
  TetMesh mesh;
  mesh.vertices.reserve(count);
  long base = 0;
  for (size_t i = 0; i < count; ++i) {
    long index = 0;
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    if (!read_values(nodes[i + 1], index, x, y, z)) {
      return Status::error(at_line("TetGen .node: expected '<index> x y z'", i + 1));
    }
    if (i == 0) {
      base = index; // 0- or 1-based numbering
    } else if (index != base + static_cast<long>(i)) {
      return Status::error(at_line("TetGen .node: points must be numbered consecutively", i + 1));
    }
    mesh.vertices.emplace_back(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z));
  }
  size_t tets = 0;
  int per_tet = 0;
  if (eles.empty() || !read_values(eles[0], tets, per_tet) || (per_tet != 4 && per_tet != 10) ||
      eles.size() < tets + 1) {
    return Status::error("TetGen .ele: expected '<tetrahedra> <4 or 10> <attributes>' and that many tetrahedra");
  }
  mesh.tets.reserve(tets);
  for (size_t i = 0; i < tets; ++i) {
    long index = 0;
    std::array<long, 4> corner{};
    if (!read_values(eles[i + 1], index, corner[0], corner[1], corner[2], corner[3])) {
      return Status::error(at_line("TetGen .ele: expected '<index> n1 n2 n3 n4'", i + 1));
    }
    std::array<int32_t, 4> tet{};
    for (size_t c = 0; c < 4; ++c) {
      tet[c] = static_cast<int32_t>(corner[c] - base);
    }
    mesh.tets.push_back(tet);
  }
  const Status s = finish_tet_mesh(mesh, report);
  if (s.ok()) {
    out = std::move(mesh);
  }
  return s;
}

namespace {

// Gmsh reading state: the content lines, the mesh so far and the node tag -> vertex map.
struct GmshReader {
  std::vector<std::string> lines;
  bool v4 = false;
  TetMesh mesh;
  std::unordered_map<long, int32_t> tag_to_vertex;

  [[nodiscard]] size_t find(const char *section) const {
    for (size_t i = 0; i < lines.size(); ++i) {
      if (lines[i].rfind(section, 0) == 0) {
        return i;
      }
    }
    return lines.size();
  }

  void add_node(long tag, double x, double y, double z) {
    tag_to_vertex[tag] = static_cast<int32_t>(mesh.vertices.size());
    mesh.vertices.emplace_back(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z));
  }

  Status add_tet(const std::array<long, 4> &tags, size_t line) {
    std::array<int32_t, 4> tet{};
    for (size_t c = 0; c < 4; ++c) {
      const auto it = tag_to_vertex.find(tags[c]);
      if (it == tag_to_vertex.end()) {
        return Status::error(at_line("Gmsh .msh: a tetrahedron references an unknown node", line));
      }
      tet[c] = it->second;
    }
    mesh.tets.push_back(tet);
    return {};
  }

  // $Nodes, format 2: "<count>" then "<tag> x y z" lines.
  Status nodes_v2(size_t i) {
    size_t count = 0;
    if (i >= lines.size() || !read_values(lines[i], count)) {
      return Status::error("Gmsh .msh: bad $Nodes header");
    }
    for (size_t n = 0; n < count; ++n) {
      long tag = 0;
      double x = 0.0;
      double y = 0.0;
      double z = 0.0;
      if (i + 1 + n >= lines.size() || !read_values(lines[i + 1 + n], tag, x, y, z)) {
        return Status::error(at_line("Gmsh .msh: expected '<tag> x y z'", i + 1 + n));
      }
      add_node(tag, x, y, z);
    }
    return {};
  }

  // $Nodes, format 4: blocks of "<dim> <entity> <parametric> <count>", the tags, then the coordinates.
  Status nodes_v4(size_t i) {
    size_t blocks = 0;
    size_t count = 0;
    if (i >= lines.size() || !read_values(lines[i], blocks, count)) {
      return Status::error("Gmsh .msh: bad $Nodes header");
    }
    ++i;
    for (size_t b = 0; b < blocks; ++b) {
      int entity_dim = 0;
      int entity_tag = 0;
      int parametric = 0;
      size_t in_block = 0;
      if (i >= lines.size() || !read_values(lines[i], entity_dim, entity_tag, parametric, in_block)) {
        return Status::error(at_line("Gmsh .msh: bad node block header", i));
      }
      if (parametric != 0) {
        return Status::error("Gmsh .msh: parametric node coordinates are not supported");
      }
      ++i;
      std::vector<long> tags(in_block);
      for (size_t n = 0; n < in_block; ++n, ++i) {
        if (i >= lines.size() || !read_values(lines[i], tags[n])) {
          return Status::error(at_line("Gmsh .msh: expected a node tag", i));
        }
      }
      for (size_t n = 0; n < in_block; ++n, ++i) {
        double x = 0.0;
        double y = 0.0;
        double z = 0.0;
        if (i >= lines.size() || !read_values(lines[i], x, y, z)) {
          return Status::error(at_line("Gmsh .msh: expected 'x y z'", i));
        }
        add_node(tags[n], x, y, z);
      }
    }
    return {};
  }

  static constexpr int kTet4 = 4;
  static constexpr int kTet10 = 11;

  // $Elements, format 2: "<tag> <type> <tag count> <tags...> <nodes...>"; only tets are kept.
  Status elements_v2(size_t i) {
    size_t count = 0;
    if (i >= lines.size() || !read_values(lines[i], count)) {
      return Status::error("Gmsh .msh: bad $Elements header");
    }
    for (size_t e = 0; e < count; ++e) {
      const size_t line = i + 1 + e;
      if (line >= lines.size()) {
        return Status::error("Gmsh .msh: fewer elements than declared");
      }
      std::istringstream in(lines[line]);
      long tag = 0;
      int type = 0;
      int tag_count = 0;
      if (!(in >> tag >> type >> tag_count)) {
        return Status::error(at_line("Gmsh .msh: bad element", line));
      }
      if (type != kTet4 && type != kTet10) {
        continue;
      }
      long skip = 0;
      for (int t = 0; t < tag_count; ++t) {
        in >> skip;
      }
      std::array<long, 4> nodes{};
      if (!(in >> nodes[0] >> nodes[1] >> nodes[2] >> nodes[3])) {
        return Status::error(at_line("Gmsh .msh: bad tetrahedron", line));
      }
      const Status s = add_tet(nodes, line);
      if (!s.ok()) {
        return s;
      }
    }
    return {};
  }

  // $Elements, format 4: blocks of "<dim> <entity> <type> <count>", then "<tag> <nodes...>" lines.
  Status elements_v4(size_t i) {
    size_t blocks = 0;
    size_t count = 0;
    if (i >= lines.size() || !read_values(lines[i], blocks, count)) {
      return Status::error("Gmsh .msh: bad $Elements header");
    }
    ++i;
    for (size_t b = 0; b < blocks; ++b) {
      int entity_dim = 0;
      int entity_tag = 0;
      int type = 0;
      size_t in_block = 0;
      if (i >= lines.size() || !read_values(lines[i], entity_dim, entity_tag, type, in_block)) {
        return Status::error(at_line("Gmsh .msh: bad element block header", i));
      }
      ++i;
      for (size_t e = 0; e < in_block; ++e, ++i) {
        if (type != kTet4 && type != kTet10) {
          continue;
        }
        long tag = 0;
        std::array<long, 4> nodes{};
        if (i >= lines.size() || !read_values(lines[i], tag, nodes[0], nodes[1], nodes[2], nodes[3])) {
          return Status::error(at_line("Gmsh .msh: bad tetrahedron", i));
        }
        const Status s = add_tet(nodes, i);
        if (!s.ok()) {
          return s;
        }
      }
    }
    return {};
  }
};

} // namespace

Status parse_gmsh(const std::string &text, TetMesh &out, TetImportReport *report) {
  GmshReader reader;
  reader.lines = content_lines(text);
  const size_t format = reader.find("$MeshFormat");
  double version = 0.0;
  int file_type = -1;
  if (format + 1 >= reader.lines.size() || !read_values(reader.lines[format + 1], version, file_type)) {
    return Status::error("Gmsh .msh: missing $MeshFormat");
  }
  if (file_type != 0) {
    return Status::error("Gmsh .msh: binary files are not supported; save as ASCII");
  }
  reader.v4 = version >= 4.0;
  if (!reader.v4 && version < 2.0) {
    return Status::error("Gmsh .msh: format " + std::to_string(version) + " is not supported (2.x or 4.x)");
  }
  const size_t nodes = reader.find("$Nodes");
  if (nodes >= reader.lines.size()) {
    return Status::error("Gmsh .msh: missing $Nodes");
  }
  Status s = reader.v4 ? reader.nodes_v4(nodes + 1) : reader.nodes_v2(nodes + 1);
  if (!s.ok()) {
    return s;
  }
  const size_t elements = reader.find("$Elements");
  if (elements >= reader.lines.size()) {
    return Status::error("Gmsh .msh: missing $Elements");
  }
  s = reader.v4 ? reader.elements_v4(elements + 1) : reader.elements_v2(elements + 1);
  if (!s.ok()) {
    return s;
  }
  s = finish_tet_mesh(reader.mesh, report);
  if (s.ok()) {
    out = std::move(reader.mesh);
  }
  return s;
}

} // namespace nedo
