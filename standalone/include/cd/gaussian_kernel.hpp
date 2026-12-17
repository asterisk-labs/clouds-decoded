// Gaussian kernel of scipy.ndimage in NumPy's float64 operation order.
#pragma once

#include <cmath>
#include <vector>

#include "cd/numpy_sum.hpp"

namespace cd {

// Half of the normalized kernel of scipy.ndimage._gaussian_kernel1d(sigma, 0,
// radius): w[0] centre, w[k] at distance k.
inline std::vector<double> gaussian_half_kernel(double sigma, int radius) {
  // numpy: x = arange(-r, r + 1); phi = exp(-0.5 / sigma2 * x ** 2); phi / phi.sum()
  const double a = -0.5 / (sigma * sigma);
  std::vector<double> phi(2 * radius + 1);
  for (int i = 0; i <= 2 * radius; ++i) {
    const long long x = i - radius;
    phi[i] = std::exp(a * static_cast<double>(x * x));
  }
  const double sum = numpy_sum_eight_lanes(phi.data(), phi.size());
  std::vector<double> half(radius + 1);
  for (int k = 0; k <= radius; ++k) half[k] = phi[radius + k] / sum;
  return half;
}

}  // namespace cd
