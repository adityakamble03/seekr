// The only file compiled with -mavx2 -mfma (see CMakeLists.txt). It must not include headers with
// inline functions that other files use too: the linker keeps one copy of such a function, and if
// it kept this file's, AVX2 instructions would run on CPUs that don't have them.
#include <immintrin.h>

#include <cstddef>

namespace seekr::dense {

float dot_avx2(const float* a, const float* b, std::size_t n) noexcept {
  // Four sums of eight floats each. A fused multiply-add takes about four cycles to finish, but
  // the CPU can start two per cycle: with a single sum, each would have to wait for the last.
  __m256 sum0 = _mm256_setzero_ps();
  __m256 sum1 = _mm256_setzero_ps();
  __m256 sum2 = _mm256_setzero_ps();
  __m256 sum3 = _mm256_setzero_ps();
  std::size_t i = 0;
  for (; i + 32 <= n; i += 32) {  // loadu: the arrays don't have to be aligned
    sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), sum0);
    sum1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), sum1);
    sum2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), sum2);
    sum3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), sum3);
  }
  for (; i + 8 <= n; i += 8) {
    sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), sum0);
  }
  const __m256 sum = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));

  // Add up the eight floats of `sum`: 8 -> 4 -> 2 -> 1.
  const __m128 four = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
  const __m128 two = _mm_add_ps(four, _mm_movehl_ps(four, four));
  float result = _mm_cvtss_f32(_mm_add_ss(two, _mm_shuffle_ps(two, two, 1)));

  for (; i < n; ++i) result += a[i] * b[i];  // the last 0-7
  return result;
}

}  // namespace seekr::dense
