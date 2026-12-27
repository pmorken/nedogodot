// Material damping (Phase 11): dashpots along the tet edges (ClothModel::edge_damping).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <random>

#include "cloth_energy.h"
#include "cloth_solver.h"
#include "colliders.h"
#include "gradient_gather.h"
#include "test_support.h"
#include "tet_meshes.h"
#include "tet_model.h"
#include "thread_executor.h"

using namespace nedo;
using namespace nedo::test;

namespace {

std::vector<Vec3d> widen(const std::vector<Vec3> &v) {
  std::vector<Vec3d> out;
  out.reserve(v.size());
  for (const Vec3 &p : v) {
    out.emplace_back(p);
  }
  return out;
}

ClothModel damped_box(float zeta, const TetMesh &mesh) {
  TetMaterial material;
  material.internal_damping = zeta;
  ClothModel model;
  REQUIRE(build_tet_model(mesh.vertices, mesh.tets, {}, material, model).ok());
  return model;
}

TetMesh small_box() {
  TetMesh mesh;
  REQUIRE(make_tet_box(3, 2, 2, 0.05F, mesh).ok());
  return mesh;
}

// A state off rest (current) and a step's motion from it (x), both random.
void random_state(const std::vector<Vec3> &rest, std::vector<Vec3d> &current, std::vector<Vec3d> &x) {
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> jitter(-0.005, 0.005);
  std::uniform_real_distribution<double> motion(-0.002, 0.002);
  current.clear();
  x.clear();
  for (const Vec3 &p : rest) {
    const Vec3d c = Vec3d(p) + Vec3d(jitter(rng), jitter(rng), jitter(rng));
    current.push_back(c);
    x.push_back(c + Vec3d(motion(rng), motion(rng), motion(rng)));
  }
}

const NetworkWeights &weights() {
  static const NetworkWeights w = [] {
    TensorArchive archive;
    REQUIRE(archive.load_file(NEDO_WEIGHTS_PATH).ok());
    NetworkWeights loaded;
    REQUIRE(loaded.load(archive).ok());
    return loaded;
  }();
  return w;
}

// A soft ball (radius 0.15 m, the default material, NedoSoftBody3D's solver settings) dropped
// from `drop` m onto a floor at y = 0 at 300 Hz: the highest its centroid rises above its radius
// after it first comes down to the floor (negative: it never lifts off).
double rebound(float zeta, float drop) {
  const float radius = 0.15F;
  TetMesh mesh;
  REQUIRE(make_tet_ball(radius, 6, mesh).ok());
  for (Vec3 &p : mesh.vertices) {
    p.y += radius + drop;
  }
  TetMaterial material;
  material.internal_damping = zeta;
  ClothModel model;
  REQUIRE(build_tet_model(mesh.vertices, mesh.tets, {}, material, model).ok());
  PhysicsParams physics;
  physics.body_contact_stiffness = 1.0e4F;
  SolverConfig config;
  config.iterations = 15;
  config.self_collision = false;
  ClothSolver solver(model, weights(), physics, config);
  solver.set_parallel(thread_parallel(16));
  Collider floor;
  floor.shape = ColliderShape::Plane;
  const std::vector<Collider> colliders = {floor};
  StepControl control;
  control.colliders = &colliders;
  auto centroid_height = [&] {
    double sum = 0.0;
    for (const Vec3 &p : solver.positions()) {
      sum += static_cast<double>(p.y);
    }
    return sum / static_cast<double>(solver.positions().size());
  };
  bool landed = false;
  double previous = centroid_height();
  double highest = -1.0;
  for (int s = 0; s < 300; ++s) { // 1 s
    solver.step(control);
    const double h = centroid_height();
    if (!landed && h > previous && h < radius + 0.01) {
      landed = true; // the first time it turns back up, at the floor
    }
    if (landed) {
      highest = std::max(highest, h - radius);
    }
    previous = h;
  }
  REQUIRE(landed);
  return highest;
}

} // namespace

TEST_CASE("material damping coefficients follow the material, and there are none by default") {
  const TetMesh mesh = small_box();
  CHECK(damped_box(0.0F, mesh).edge_damping.empty());
  const ClothModel model = damped_box(0.5F, mesh);
  REQUIRE(model.edge_damping.size() == model.graph_edges.size());
  for (size_t e = 0; e < model.graph_edges.size(); e += 7) {
    const auto a = static_cast<size_t>(model.graph_edges[e][0]);
    const auto b = static_cast<size_t>(model.graph_edges[e][1]);
    const double k = (static_cast<double>(model.tet_lambda) + 2.0 * static_cast<double>(model.tet_mu)) *
                     length(Vec3d(model.rest[a]) - Vec3d(model.rest[b]));
    const double m = 0.5 * (static_cast<double>(model.vertex_mass[a]) + static_cast<double>(model.vertex_mass[b]));
    CHECK(model.edge_damping[e] == doctest::Approx(2.0 * 0.5 * std::sqrt(k * m)).epsilon(1e-5));
  }
  // Twice the ratio, twice the coefficients.
  const ClothModel twice = damped_box(1.0F, mesh);
  CHECK(twice.edge_damping[3] == doctest::Approx(2.0F * model.edge_damping[3]).epsilon(1e-6));

  for (const float bad : {-0.1F, std::nanf(""), INFINITY}) {
    TetMaterial material;
    material.internal_damping = bad;
    ClothModel out;
    CHECK_FALSE(build_tet_model(mesh.vertices, mesh.tets, {}, material, out).ok());
  }
}

TEST_CASE("material damping gradient matches central finite differences of the energy (double)") {
  const TetMesh mesh = small_box();
  const ClothModel model = damped_box(2.0F, mesh);
  PhysicsParams params;
  std::vector<Vec3d> current;
  std::vector<Vec3d> x;
  random_state(mesh.vertices, current, x);
  std::vector<Vec3d> gradient;
  cloth_gradient(model, params, x, current, current, nullptr, gradient);
  REQUIRE(cloth_energy(model, params, x, current, current, nullptr)[kMaterialDamping] > 0.0);
  double scale = 0.0;
  for (const Vec3d &g : gradient) {
    scale = std::max({scale, std::fabs(g.x), std::fabs(g.y), std::fabs(g.z)});
  }
  const double h = 1e-7;
  double worst = 0.0;
  for (size_t v = 0; v < x.size(); v += 2) {
    for (int k = 0; k < 3; ++k) {
      std::vector<Vec3d> plus = x;
      std::vector<Vec3d> minus = x;
      plus[v][k] += h;
      minus[v][k] -= h;
      const double fd = (total(cloth_energy(model, params, plus, current, current, nullptr)) -
                         total(cloth_energy(model, params, minus, current, current, nullptr))) /
                        (2.0 * h);
      worst = std::max(worst, std::fabs(fd - gradient[v][k]));
    }
  }
  CHECK(worst <= 1e-5 * scale);
}

TEST_CASE("without material damping the gradient and energy are bit for bit unchanged") {
  const TetMesh mesh = small_box();
  const ClothModel plain = damped_box(0.0F, mesh);
  ClothModel stripped = damped_box(1.0F, mesh);
  stripped.edge_damping.clear(); // the damping changes nothing else in the model
  PhysicsParams params;
  std::vector<Vec3d> current;
  std::vector<Vec3d> xd;
  random_state(mesh.vertices, current, xd);
  std::vector<Vec3> x;
  std::vector<Vec3> start;
  for (size_t i = 0; i < xd.size(); ++i) {
    x.emplace_back(static_cast<float>(xd[i].x), static_cast<float>(xd[i].y), static_cast<float>(xd[i].z));
    start.emplace_back(static_cast<float>(current[i].x), static_cast<float>(current[i].y),
                       static_cast<float>(current[i].z));
  }
  std::vector<Vec3> a;
  std::vector<Vec3> b;
  cloth_gradient(plain, params, x, start, start, nullptr, a);
  cloth_gradient(stripped, params, x, start, start, nullptr, b);
  REQUIRE(a.size() == b.size());
  for (size_t i = 0; i < a.size(); ++i) {
    CHECK(a[i].x == b[i].x);
    CHECK(a[i].y == b[i].y);
    CHECK(a[i].z == b[i].z);
  }
  CHECK(cloth_energy(plain, params, x, start, start, nullptr) ==
        cloth_energy(stripped, params, x, start, start, nullptr));
  CHECK(cloth_energy(plain, params, x, start, start, nullptr)[kMaterialDamping] == 0.0);
}

TEST_CASE("material damping exerts no force under a rigid translation, and resists deformation") {
  const TetMesh mesh = small_box();
  const ClothModel damped = damped_box(3.0F, mesh);
  const ClothModel plain = damped_box(0.0F, mesh);
  PhysicsParams params;
  std::vector<Vec3d> current;
  std::vector<Vec3d> deformed;
  random_state(mesh.vertices, current, deformed);
  std::vector<Vec3d> moved = current;
  for (Vec3d &p : moved) {
    p += Vec3d(0.003, -0.01, 0.002);
  }
  std::vector<Vec3d> with;
  std::vector<Vec3d> without;
  cloth_gradient(damped, params, moved, current, current, nullptr, with);
  cloth_gradient(plain, params, moved, current, current, nullptr, without);
  double worst = 0.0;
  for (size_t i = 0; i < with.size(); ++i) {
    worst = std::max(worst, length(with[i] - without[i]));
  }
  CHECK(worst <= 1e-9);
  CHECK(cloth_energy(damped, params, moved, current, current, nullptr)[kMaterialDamping] <= 1e-18);

  // Deforming: the damping force opposes the motion (its work over the step is positive).
  cloth_gradient(damped, params, deformed, current, current, nullptr, with);
  cloth_gradient(plain, params, deformed, current, current, nullptr, without);
  double work = 0.0;
  for (size_t i = 0; i < with.size(); ++i) {
    work += dot(with[i] - without[i], deformed[i] - current[i]);
  }
  CHECK(work > 0.0);
}

TEST_CASE("merged models keep each body's material damping") {
  const TetMesh mesh = small_box();
  const ClothModel damped = damped_box(1.0F, mesh);
  const ClothModel plain = damped_box(0.0F, mesh);
  CHECK(models_mergeable(damped, plain));
  ClothModel merged;
  REQUIRE(merge_models({&plain, &damped, &plain}, merged).ok());
  const size_t edges = damped.graph_edges.size();
  REQUIRE(merged.graph_edges.size() == 3 * edges);
  REQUIRE(merged.edge_damping.size() == 3 * edges);
  for (size_t e = 0; e < edges; ++e) {
    CHECK(merged.edge_damping[e] == 0.0F);
    CHECK(merged.edge_damping[edges + e] == damped.edge_damping[e]);
    CHECK(merged.edge_damping[2 * edges + e] == 0.0F);
  }
  ClothModel undamped;
  REQUIRE(merge_models({&plain, &plain}, undamped).ok());
  CHECK(undamped.edge_damping.empty());

  // The merged model's damping force on the damped body is the damped body's own.
  std::vector<Vec3d> current;
  std::vector<Vec3d> x;
  random_state(mesh.vertices, current, x);
  const size_t n = mesh.vertices.size();
  std::vector<Vec3d> merged_current;
  std::vector<Vec3d> merged_x;
  for (int part = 0; part < 3; ++part) {
    for (size_t i = 0; i < n; ++i) {
      const Vec3d shift(0.5 * part, 0.0, 0.0);
      merged_current.push_back(current[i] + shift);
      merged_x.push_back(x[i] + shift);
    }
  }
  PhysicsParams params;
  std::vector<Vec3d> own_with;
  std::vector<Vec3d> own_without;
  cloth_gradient(damped, params, x, current, current, nullptr, own_with);
  cloth_gradient(plain, params, x, current, current, nullptr, own_without);
  ClothModel merged_plain = merged;
  merged_plain.edge_damping.clear();
  std::vector<Vec3d> all_with;
  std::vector<Vec3d> all_without;
  cloth_gradient(merged, params, merged_x, merged_current, merged_current, nullptr, all_with);
  cloth_gradient(merged_plain, params, merged_x, merged_current, merged_current, nullptr, all_without);
  double worst = 0.0;
  double scale = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const Vec3d own = own_with[i] - own_without[i];
    scale = std::max(scale, length(own));
    worst = std::max(worst, length((all_with[n + i] - all_without[n + i]) - own));
    worst = std::max(worst, length(all_with[i] - all_without[i]));
    worst = std::max(worst, length(all_with[2 * n + i] - all_without[2 * n + i]));
  }
  CHECK(scale > 0.0);
  CHECK(worst <= 1e-9 * scale);
}

TEST_CASE("a soft ball's rebound falls with its material damping") {
  const double none = rebound(0.0F, 0.2F);
  const double some = rebound(0.3F, 0.2F);
  const double lots = rebound(3.0F, 0.2F);
  MESSAGE("rebound above the radius: " << none * 1000.0 << " mm undamped, " << some * 1000.0 << " mm at 0.3, "
                                       << lots * 1000.0 << " mm at 3");
  CHECK(none > 0.03);
  CHECK(some < 0.7 * none);
  CHECK(lots < 0.003);
}

TEST_CASE("damper gather lists each vertex's damped edges and reproduces the damping bit for bit") {
  const TetMesh mesh = small_box();
  ClothModel model = damped_box(2.0F, mesh);
  model.edge_damping[5] = 0.0F; // an undamped edge (as a cloth part's in a merge) is left out
  const DamperGather dampers = build_damper_gather(model);
  REQUIRE(dampers.offsets.size() == model.vertex_count() + 1);
  CHECK(dampers.entries.size() == 2 * 2 * (model.graph_edges.size() - 1));
  for (size_t v = 0; v < model.vertex_count(); ++v) {
    for (auto k = static_cast<size_t>(dampers.offsets[v]); k < static_cast<size_t>(dampers.offsets[v + 1]); ++k) {
      const int32_t w = dampers.entries[2 * k];
      if (k > static_cast<size_t>(dampers.offsets[v])) {
        CHECK(dampers.entries[2 * (k - 1)] < w);
      }
      const std::array<int32_t, 2> edge = {std::min(static_cast<int32_t>(v), w), std::max(static_cast<int32_t>(v), w)};
      const auto it = std::lower_bound(model.graph_edges.begin(), model.graph_edges.end(), edge);
      REQUIRE(it != model.graph_edges.end());
      REQUIRE(*it == edge);
      float c = 0.0F;
      std::memcpy(&c, &dampers.entries[2 * k + 1], sizeof(c));
      CHECK(c == model.edge_damping[static_cast<size_t>(it - model.graph_edges.begin())]);
    }
  }
  CHECK(build_damper_gather(damped_box(0.0F, mesh)).empty());

  std::vector<Vec3d> current_d;
  std::vector<Vec3d> x_d;
  random_state(mesh.vertices, current_d, x_d);
  std::vector<Vec3> x;
  std::vector<Vec3> current;
  for (size_t i = 0; i < x_d.size(); ++i) {
    x.emplace_back(static_cast<float>(x_d[i].x), static_cast<float>(x_d[i].y), static_cast<float>(x_d[i].z));
    current.emplace_back(static_cast<float>(current_d[i].x), static_cast<float>(current_d[i].y),
                         static_cast<float>(current_d[i].z));
  }
  PhysicsParams params;
  std::vector<Vec3> expected;
  cloth_gradient(model, params, x, x, current, nullptr, expected); // inertia vanishes at x == inertial
  std::vector<Vec3> gradient(x.size());
  for (size_t i = 0; i < x.size(); ++i) {
    const float mass = model.vertex_mass[i];
    gradient[i] = mass * (x[i] - x[i]) / (params.dt * params.dt);
    gradient[i].y += params.gravity * mass;
    gradient[i] -= mass * params.external_acceleration;
  }
  std::vector<Vec3> slots;
  element_gradients(model, x, slots);
  gather_gradients(build_gradient_gather(model), slots, gradient);
  gather_dampers(dampers, x, current, params.dt, gradient);
  for (size_t i = 0; i < x.size(); ++i) {
    CHECK(gradient[i].x == expected[i].x);
    CHECK(gradient[i].y == expected[i].y);
    CHECK(gradient[i].z == expected[i].z);
  }
}
