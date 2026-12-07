// Shared helpers for core tests: fixture loading and tensor conversions.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

#include "doctest.h"
#include "tensor_archive.h"
#include "vec3.h"

#ifndef NEDO_FIXTURE_DIR
#error "NEDO_FIXTURE_DIR must be defined by the build"
#endif
#ifndef NEDO_WEIGHTS_PATH
#error "NEDO_WEIGHTS_PATH must be defined by the build"
#endif

namespace nedo::test {

inline TensorArchive load_fixture(const std::string &name) {
  TensorArchive archive;
  const Status status = archive.load_file(std::string(NEDO_FIXTURE_DIR) + "/" + name);
  INFO("fixture: " << name << " error: " << status.message());
  REQUIRE(status.ok());
  return archive;
}

inline const Tensor &get(const TensorArchive &archive, const std::string &name) {
  const Tensor *t = archive.find(name);
  INFO("missing tensor: " << name);
  REQUIRE(t != nullptr);
  return *t;
}

inline std::vector<Vec3> vec3s(const Tensor &t) {
  REQUIRE(t.dtype == DType::Float32);
  REQUIRE(t.size() % 3 == 0);
  std::vector<Vec3> out(t.size() / 3);
  for (size_t i = 0; i < out.size(); ++i) {
    out[i] = {t.f32[3 * i], t.f32[3 * i + 1], t.f32[3 * i + 2]};
  }
  return out;
}

template <size_t N> std::vector<std::array<int32_t, N>> int_rows(const Tensor &t) {
  REQUIRE(t.dtype == DType::Int32);
  REQUIRE(t.size() % N == 0);
  std::vector<std::array<int32_t, N>> out(t.size() / N);
  for (size_t i = 0; i < out.size(); ++i) {
    for (size_t k = 0; k < N; ++k) {
      out[i][k] = t.i32[N * i + k];
    }
  }
  return out;
}

inline std::vector<uint8_t> mask(const Tensor &t) {
  REQUIRE(t.dtype == DType::Int32);
  std::vector<uint8_t> out(t.size());
  std::transform(t.i32.begin(), t.i32.end(), out.begin(), [](int32_t v) { return static_cast<uint8_t>(v != 0); });
  return out;
}

// Max |a-b| / (atol + rtol * |b|) over all elements; <= 1 means "close".
inline double closeness(const std::vector<float> &actual, const std::vector<float> &expected, double atol,
                        double rtol) {
  REQUIRE(actual.size() == expected.size());
  double worst = 0.0;
  size_t worst_index = 0;
  for (size_t i = 0; i < actual.size(); ++i) {
    const double a = actual[i];
    const double e = expected[i];
    double err = std::fabs(a - e) / (atol + rtol * std::fabs(e));
    err = std::isfinite(err) ? err : 1e30;
    if (err > worst) {
      worst = err;
      worst_index = i;
    }
  }
  if (worst > 1.0) {
    MESSAGE("worst element " << worst_index << ": actual " << actual[worst_index] << " expected "
                             << expected[worst_index]);
  }
  return worst;
}

inline std::vector<float> flatten(const std::vector<Vec3> &v) {
  std::vector<float> out;
  out.reserve(v.size() * 3);
  for (const Vec3 &p : v) {
    out.insert(out.end(), {p.x, p.y, p.z});
  }
  return out;
}

} // namespace nedo::test
