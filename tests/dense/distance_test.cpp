#include "seekr/dense/distance.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace seekr::dense {
namespace {

std::vector<float> random_floats(std::mt19937& rng, std::size_t n) {
  std::vector<float> values(n);
  std::normal_distribution<float> normal;
  for (float& x : values) x = normal(rng);
  return values;
}

TEST(Distance, EveryVersionGivesTheInnerProduct) {
  // Every length from 0 to 100, to cover each combination of the loops over 32, 8 and 1 floats,
  // and arrays that start at any offset, since callers promise no alignment.
  std::mt19937 rng(1);
  const std::vector<float> a = random_floats(rng, 110);
  const std::vector<float> b = random_floats(rng, 110);
  for (std::size_t n = 0; n <= 100; ++n) {
    for (std::size_t offset = 0; offset < 9; ++offset) {
      double expected = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        expected += static_cast<double>(a[offset + i]) * static_cast<double>(b[i]);
      }
      const double tolerance = 1e-5 * (1.0 + static_cast<double>(n));
      EXPECT_NEAR(static_cast<double>(dot_scalar(a.data() + offset, b.data(), n)), expected,
                  tolerance);
      // dot_avx2() on a machine that has it.
      EXPECT_NEAR(static_cast<double>(best_dot_product()(a.data() + offset, b.data(), n)), expected,
                  tolerance);
    }
  }
}

TEST(Normalize, GivesLengthOneAndKeepsTheDirection) {
  std::vector<float> v{3.0f, 0.0f, -4.0f};
  normalize(v);
  EXPECT_FLOAT_EQ(v[0], 0.6f);
  EXPECT_FLOAT_EQ(v[1], 0.0f);
  EXPECT_FLOAT_EQ(v[2], -0.8f);

  std::vector<float> huge{3e38f, 3e38f};  // its squares overflow a float
  normalize(huge);
  EXPECT_FLOAT_EQ(huge[0], std::sqrt(0.5f));
}

TEST(Normalize, RejectsVectorsWithoutADirection) {
  std::vector<float> zeros(3, 0.0f);
  EXPECT_THROW(normalize(zeros), std::invalid_argument);
  EXPECT_THROW(normalize(std::span<float>()), std::invalid_argument);
  std::vector<float> nan{1.0f, std::numeric_limits<float>::quiet_NaN()};
  EXPECT_THROW(normalize(nan), std::invalid_argument);
  std::vector<float> infinite{1.0f, std::numeric_limits<float>::infinity()};
  EXPECT_THROW(normalize(infinite), std::invalid_argument);
}

}  // namespace
}  // namespace seekr::dense
