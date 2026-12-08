#include "gpu_math.h"

#include "test_support.h"

TEST_CASE("gpu_math::erf matches std::erf to float precision") {
  double worst = 0.0;
  for (int i = -60000; i <= 60000; ++i) {
    const float x = static_cast<float>(i) * 1e-4F;
    worst = std::max(worst, std::fabs(static_cast<double>(nedo::gpu_math::erf(x)) - std::erf(static_cast<double>(x))));
  }
  INFO("max abs error " << worst);
  CHECK(worst < 5e-7); // ~3 ulp near |erf| = 1, where 1 - erfc rounds
  CHECK(nedo::gpu_math::erf(0.0F) == doctest::Approx(0.0).epsilon(1e-6));
  CHECK(nedo::gpu_math::erf(-1.0F) == -nedo::gpu_math::erf(1.0F));
}

TEST_CASE("gpu_math::gelu matches the exact GELU") {
  double worst = 0.0;
  for (int i = -2000; i <= 2000; ++i) {
    const double v = static_cast<double>(i) * 5e-3;
    const double exact = 0.5 * v * (1.0 + std::erf(v / std::sqrt(2.0)));
    worst = std::max(worst, std::fabs(static_cast<double>(nedo::gpu_math::gelu(static_cast<float>(v))) - exact));
  }
  INFO("max abs error " << worst);
  CHECK(worst < 1e-6); // about one float ulp of the result at |v| = 10
}
