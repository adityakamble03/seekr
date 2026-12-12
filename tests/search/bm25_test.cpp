#include "seekr/search/bm25.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace seekr::search {
namespace {

TEST(Bm25Idf, MatchesLucenesFormula) {
  // log(1 + (N - df + 0.5) / (df + 0.5)) with N = 4, df = 1: log(1 + 3.5 / 1.5) = log(10 / 3).
  EXPECT_NEAR(Bm25::idf(1, 4), 1.2039728, 1e-6);
  // N = 1000, df = 10: log(1 + 990.5 / 10.5) = log(95.333...).
  EXPECT_NEAR(Bm25::idf(10, 1000), 4.55738, 1e-5);
}

TEST(Bm25Idf, FallsAsATermGetsCommonerButStaysPositive) {
  EXPECT_GT(Bm25::idf(1, 100), Bm25::idf(10, 100));
  EXPECT_GT(Bm25::idf(10, 100), Bm25::idf(60, 100));
  EXPECT_GT(Bm25::idf(60, 100), Bm25::idf(100, 100));
  // A term in every document still has a small positive weight: log(1 + 0.5 / 100.5).
  EXPECT_GT(Bm25::idf(100, 100), 0.0f);
  EXPECT_NEAR(Bm25::idf(100, 100), 0.0049628, 1e-6);
}

TEST(Bm25TermScore, MatchesHandComputedValues) {
  const Bm25 bm25({.k1 = 1.2f, .b = 0.75f}, 10.0);
  // Average length: 2 * 2.2 / (2 + 1.2 * (0.25 + 0.75 * 1)) = 4.4 / 3.2.
  EXPECT_FLOAT_EQ(bm25.term_score(1.0f, 2, 10), 1.375f);
  // Twice the average: 4.4 / (2 + 1.2 * (0.25 + 0.75 * 2)) = 4.4 / 4.1.
  EXPECT_FLOAT_EQ(bm25.term_score(1.0f, 2, 20), 4.4f / 4.1f);
  // The weight (idf times query count) scales the score.
  EXPECT_FLOAT_EQ(bm25.term_score(3.0f, 2, 10), 3.0f * 1.375f);
}

TEST(Bm25TermScore, SaturatesInTermFrequency) {
  const Bm25 bm25({.k1 = 1.2f, .b = 0.75f}, 100.0);
  float previous = 0.0f;
  float previous_gain = std::numeric_limits<float>::infinity();
  for (std::uint32_t tf = 1; tf <= 50; ++tf) {
    const float score = bm25.term_score(1.0f, tf, 100);
    EXPECT_GT(score, previous) << tf;                  // every occurrence adds something
    EXPECT_LT(score - previous, previous_gain) << tf;  // but less than the one before
    EXPECT_LT(score, 2.2f) << tf;                      // and the total stays below k1 + 1
    previous_gain = score - previous;
    previous = score;
  }
}

TEST(Bm25TermScore, LongerDocumentsScoreLowerUnlessBIsZero) {
  const Bm25 normalized({.k1 = 1.2f, .b = 0.75f}, 100.0);
  EXPECT_GT(normalized.term_score(1.0f, 3, 50), normalized.term_score(1.0f, 3, 100));
  EXPECT_GT(normalized.term_score(1.0f, 3, 100), normalized.term_score(1.0f, 3, 400));

  const Bm25 unnormalized({.k1 = 1.2f, .b = 0.0f}, 100.0);
  EXPECT_EQ(unnormalized.term_score(1.0f, 3, 50), unnormalized.term_score(1.0f, 3, 400));
}

TEST(Bm25TermScore, K1OfZeroOnlyCountsPresence) {
  const Bm25 bm25({.k1 = 0.0f, .b = 0.75f}, 100.0);
  for (const std::uint32_t tf : {1u, 2u, 100u}) EXPECT_EQ(bm25.term_score(2.5f, tf, 300), 2.5f);
}

TEST(Bm25TermScore, WorksForAnIndexWithEmptyDocumentsOnly) {
  // The average length is 0; no term ever matches, but constructing the scorer must be safe.
  const Bm25 bm25({}, 0.0);
  EXPECT_TRUE(std::isfinite(bm25.term_score(1.0f, 1, 0)));
}

TEST(Bm25, RejectsInvalidParameters) {
  constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
  constexpr float kInf = std::numeric_limits<float>::infinity();
  EXPECT_THROW(Bm25({.k1 = -0.1f, .b = 0.5f}, 1.0), std::invalid_argument);
  EXPECT_THROW(Bm25({.k1 = kNaN, .b = 0.5f}, 1.0), std::invalid_argument);
  EXPECT_THROW(Bm25({.k1 = kInf, .b = 0.5f}, 1.0), std::invalid_argument);
  EXPECT_THROW(Bm25({.k1 = 1.0f, .b = -0.1f}, 1.0), std::invalid_argument);
  EXPECT_THROW(Bm25({.k1 = 1.0f, .b = 1.1f}, 1.0), std::invalid_argument);
  EXPECT_THROW(Bm25({.k1 = 1.0f, .b = kNaN}, 1.0), std::invalid_argument);
  EXPECT_NO_THROW(Bm25({.k1 = 0.0f, .b = 0.0f}, 1.0));
  EXPECT_NO_THROW(Bm25({.k1 = 3.0f, .b = 1.0f}, 1.0));
}

}  // namespace
}  // namespace seekr::search
