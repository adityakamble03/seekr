#pragma once

#include <cstddef>
#include <span>

namespace seekr::dense {

// The inner product of two arrays of n floats.
using DotProduct = float (*)(const float* a, const float* b, std::size_t n) noexcept;

// One multiplication and one addition at a time. The compiler can't vectorize the sum by itself:
// that would add the terms in another order, which changes the rounding of a float sum, and so
// isn't allowed without -ffast-math.
float dot_scalar(const float* a, const float* b, std::size_t n) noexcept;

#ifdef SEEKR_AVX2
// Eight floats per instruction, with AVX2 and FMA. Only call it on a CPU that has both (see
// best_dot_product). Its result differs from dot_scalar()'s in the last digits, because it adds
// in another order.
float dot_avx2(const float* a, const float* b, std::size_t n) noexcept;
#endif

// The fastest version this build and this CPU support. The check happens at run time, so a
// binary built with AVX2 still works on a CPU without it.
DotProduct best_dot_product() noexcept;

// Scales `vector` to length 1. The cosine similarity of two vectors is then their inner product,
// and ranking by it is the same as ranking by Euclidean distance: |a - b|^2 = 2 - 2 a.b. Throws
// std::invalid_argument if the vector is all zeros (it has no direction) or not finite.
void normalize(std::span<float> vector);

}  // namespace seekr::dense
