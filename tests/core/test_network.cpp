#include "network.h"
#include "network_reference.h"

#include "test_support.h"
#include "thread_executor.h"

using namespace nedo;
using namespace nedo::test;

namespace {

const NetworkWeights &default_weights() {
  static const NetworkWeights weights = [] {
    TensorArchive archive;
    REQUIRE(archive.load_file(NEDO_WEIGHTS_PATH).ok());
    NetworkWeights w;
    const Status s = w.load(archive);
    INFO(s.message());
    REQUIRE(s.ok());
    return w;
  }();
  return weights;
}

struct NetworkCase {
  MeshGraph graph;
  std::vector<uint8_t> pinned;
  std::vector<Vec3> gradient;
  History history;
};

NetworkCase load_case(const TensorArchive &fx) {
  NetworkCase c;
  c.graph.neighbors = get(fx, "neighbors").i32;
  c.graph.row_ptr = get(fx, "row_ptr").i32;
  c.pinned = mask(get(fx, "pinned"));
  c.gradient = vec3s(get(fx, "gradient"));
  c.history.last_gradient = vec3s(get(fx, "history.last_gradient"));
  c.history.last_update = vec3s(get(fx, "history.last_update"));
  const auto &ls = get(fx, "history.log_scale").f32;
  c.history.log_scale = {ls.at(0), ls.at(1), ls.at(2)};
  return c;
}

} // namespace

TEST_CASE("network weights load and match the published parameter count") {
  const NetworkWeights &w = default_weights();
  CHECK(w.width == 96);
  CHECK(w.blocks.size() == 1);
  CHECK(w.parameter_count() == 113574);
  CHECK(w.initial_scale == doctest::Approx(1e-4));
}

TEST_CASE("network weights reject an incomplete archive") {
  TensorArchive archive;
  REQUIRE(archive.load_file(std::string(NEDO_FIXTURE_DIR) + "/network_initial.nta").ok());
  NetworkWeights w;
  CHECK_FALSE(w.load(archive).ok());
}

TEST_CASE("MeshGraph::from_edges adds both directions and self loops") {
  const MeshGraph g = MeshGraph::from_edges({{{0, 1}}, {{1, 2}}}, 3);
  REQUIRE(g.vertex_count() == 3);
  CHECK(g.row_ptr == std::vector<int32_t>{0, 2, 5, 7});
  // vertex 1 sees 0, 2 and itself
  std::vector<int32_t> n1(g.neighbors.begin() + 2, g.neighbors.begin() + 5);
  std::sort(n1.begin(), n1.end());
  CHECK(n1 == std::vector<int32_t>{0, 1, 2});
}

TEST_CASE("network forward matches upstream PyTorch (golden)") {
  for (const char *name : {"network_initial.nta", "network_warm.nta"}) {
    const std::string case_name = name;
    CAPTURE(case_name);
    const TensorArchive fx = load_fixture(name);
    const NetworkCase c = load_case(fx);

    std::vector<float> features;
    std::vector<Vec3> raw;
    LearnedOptimizer::node_features(c.gradient, c.history, c.pinned, features, raw);
    CHECK(closeness(features, get(fx, "expected.features").f32, 1e-5, 1e-5) <= 1.0);
    CHECK(closeness(flatten(raw), get(fx, "expected.raw_gradient").f32, 1e-30, 1e-7) <= 1.0);

    LearnedOptimizer optimizer(default_weights());
    std::vector<Vec3> update;
    History next;
    optimizer.forward(c.gradient, c.history, c.pinned, c.graph, update, next);

    const auto &expected_update = get(fx, "expected.update").f32;
    // Updates are ~1e-4 in magnitude; compare relative to the largest expected update.
    double scale = 0.0;
    for (const float v : expected_update) {
      scale = std::max(scale, static_cast<double>(std::fabs(v)));
    }
    CHECK(closeness(flatten(update), expected_update, 1e-4 * scale, 1e-4) <= 1.0);
    const auto &ls = get(fx, "expected.log_scale").f32;
    for (int k = 0; k < 3; ++k) {
      CHECK(next.log_scale[k] == doctest::Approx(ls.at(static_cast<size_t>(k))).epsilon(1e-5));
    }
    CHECK(flatten(next.last_gradient) == flatten(raw));
    CHECK(flatten(next.last_update) == flatten(update));
  }
}

TEST_CASE("network is invariant to the overall gradient scale") {
  // Features divide by the gradient RMS, so scaling the gradient must not change the update.
  const TensorArchive fx = load_fixture("network_initial.nta");
  NetworkCase c = load_case(fx);
  LearnedOptimizer optimizer(default_weights());
  std::vector<Vec3> a;
  std::vector<Vec3> b;
  History ha;
  History hb;
  optimizer.forward(c.gradient, c.history, c.pinned, c.graph, a, ha);
  for (Vec3 &g : c.gradient) {
    g *= 1000.0F;
  }
  optimizer.forward(c.gradient, c.history, c.pinned, c.graph, b, hb);
  CHECK(closeness(flatten(b), flatten(a), 1e-9, 1e-4) <= 1.0);
}

TEST_CASE("network handles an all-zero gradient without NaNs") {
  const TensorArchive fx = load_fixture("network_initial.nta");
  NetworkCase c = load_case(fx);
  std::fill(c.gradient.begin(), c.gradient.end(), Vec3{});
  LearnedOptimizer optimizer(default_weights());
  std::vector<Vec3> update;
  History next;
  optimizer.forward(c.gradient, c.history, c.pinned, c.graph, update, next);
  for (const Vec3 &u : update) {
    CHECK(std::isfinite(u.x));
    CHECK(std::isfinite(u.y));
    CHECK(std::isfinite(u.z));
  }
}

TEST_CASE("network forward is identical when run in parallel") {
  const TensorArchive fx = load_fixture("network_warm.nta");
  const NetworkCase c = load_case(fx);
  LearnedOptimizer serial(default_weights());
  LearnedOptimizer threaded(default_weights());
  std::vector<Vec3> a;
  std::vector<Vec3> b;
  History ha;
  History hb;
  serial.forward(c.gradient, c.history, c.pinned, c.graph, a, ha);
  threaded.forward(c.gradient, c.history, c.pinned, c.graph, b, hb, thread_parallel(4));
  // Per-row work is independent and the pooled reduction stays serial, so results are bitwise equal.
  CHECK(flatten(a) == flatten(b));
  CHECK(ha.log_scale[0] == hb.log_scale[0]);
}

TEST_CASE("double-precision network reference agrees with the float forward pass") {
  for (const char *name : {"network_initial.nta", "network_warm.nta"}) {
    const std::string case_name = name;
    CAPTURE(case_name);
    const NetworkCase c = load_case(load_fixture(name));
    LearnedOptimizer optimizer(default_weights());
    std::vector<Vec3> update;
    History next;
    optimizer.forward(c.gradient, c.history, c.pinned, c.graph, update, next);
    const NetworkReference reference =
        network_forward_reference(default_weights(), c.gradient, c.history, c.pinned, c.graph);
    REQUIRE(reference.update.size() == update.size());
    double scale = 0.0;
    double worst = 0.0;
    for (size_t v = 0; v < update.size(); ++v) {
      for (int k = 0; k < 3; ++k) {
        scale = std::max(scale, std::fabs(reference.update[v][k]));
        worst = std::max(worst, std::fabs(static_cast<double>(update[v][k]) - reference.update[v][k]));
      }
    }
    INFO("max update error " << worst << " of " << scale);
    CHECK(worst <= 3e-5 * scale); // float rounding through ~6 layers: ~1e-5 of the largest update
    for (int k = 0; k < 3; ++k) {
      CHECK(next.log_scale[k] == doctest::Approx(reference.log_scale[k]).epsilon(1e-6));
    }
  }
}
