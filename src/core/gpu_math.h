// C++ mirrors of math functions the GLSL kernels implement themselves (GLSL has no erf), so they
// can be unit-tested against the standard library. Keep in sync with
// src/gpu/shaders/include/network_math.glsl.
#pragma once

#include <cmath>

namespace nedo::gpu_math {

// erf via the Chebyshev fit of erfc from Numerical Recipes (erfcc): fractional error of erfc below
// 1.2e-7 everywhere; in float the result is within ~4e-7 of erf (rounding of 1 - erfc near 1).
inline float erf(float x) {
  const float z = std::fabs(x);
  const float t = 1.0F / (1.0F + 0.5F * z);
  const float poly =
      -z * z - 1.26551223F +
      t * (1.00002368F +
           t * (0.37409196F +
                t * (0.09678418F +
                     t * (-0.18628806F +
                          t * (0.27886807F +
                               t * (-1.13520398F + t * (1.48851587F + t * (-0.82215223F + t * 0.17087277F))))))));
  const float erfc = t * std::exp(poly);
  return x >= 0.0F ? 1.0F - erfc : erfc - 1.0F;
}

inline float gelu(float v) { return 0.5F * v * (1.0F + erf(v * 0.70710678118654752F)); }

} // namespace nedo::gpu_math
