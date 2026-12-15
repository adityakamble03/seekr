#include "seekr/dense/distance.hpp"

#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>

namespace seekr::dense {

float dot_scalar(const float* a, const float* b, std::size_t n) noexcept {
  float sum = 0.0f;
  for (std::size_t i = 0; i < n; ++i) sum += a[i] * b[i];
  return sum;
}

DotProduct best_dot_product() noexcept {
#ifdef SEEKR_AVX2
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return dot_avx2;
#endif
  return dot_scalar;
}

void normalize(std::span<float> vector) {
  // Summed in double: the squares of large floats would overflow a float.
  double squares = 0.0;
  for (const float x : vector) squares += static_cast<double>(x) * static_cast<double>(x);
  const double length = std::sqrt(squares);
  if (!(length > 0.0) || !std::isfinite(length)) {
    throw std::invalid_argument("a vector must be finite and not all zeros");
  }
  for (float& x : vector) x = static_cast<float>(static_cast<double>(x) / length);
}

}  // namespace seekr::dense
