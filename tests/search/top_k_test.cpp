#include "seekr/search/top_k.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <random>
#include <vector>

namespace seekr::search {
namespace {

using Hits = std::vector<SearchHit>;

Hits top_k(std::size_t k, const Hits& hits) {
  TopK top(k);
  for (const SearchHit& hit : hits) top.push(hit);
  return top.take_sorted();
}

TEST(RanksBefore, PutsHigherScoresFirstThenLowerDocIds) {
  EXPECT_TRUE(ranks_before({7, 2.0f}, {1, 1.0f}));
  EXPECT_FALSE(ranks_before({1, 1.0f}, {7, 2.0f}));
  EXPECT_TRUE(ranks_before({1, 1.0f}, {7, 1.0f}));
  EXPECT_FALSE(ranks_before({7, 1.0f}, {1, 1.0f}));
  EXPECT_FALSE(ranks_before({3, 1.0f}, {3, 1.0f}));  // strict: nothing ranks before itself
}

TEST(TopK, KeepsTheKBestBestFirst) {
  const Hits hits{{0, 3}, {1, 1}, {2, 4}, {3, 1}, {4, 5}, {5, 9}, {6, 2}, {7, 6}};
  EXPECT_EQ(top_k(3, hits), (Hits{{5, 9}, {7, 6}, {4, 5}}));
}

TEST(TopK, BreaksTiesTowardsTheLowerDocId) {
  EXPECT_EQ(top_k(2, {{5, 1}, {2, 1}, {9, 1}}), (Hits{{2, 1}, {5, 1}}));
  EXPECT_EQ(top_k(2, {{9, 1}, {5, 1}, {2, 1}}), (Hits{{2, 1}, {5, 1}}));
}

TEST(TopK, ReturnsEverythingWhenThereAreFewerThanK) {
  EXPECT_EQ(top_k(10, {{1, 0.5f}, {2, 1.5f}}), (Hits{{2, 1.5f}, {1, 0.5f}}));
  EXPECT_EQ(top_k(10, {}), Hits{});
}

TEST(TopK, KeepsNothingWhenKIsZero) { EXPECT_EQ(top_k(0, {{1, 1.0f}, {2, 2.0f}}), Hits{}); }

TEST(TopK, ThresholdIsTheScoreANewHitMustBeat) {
  constexpr float kInfinity = std::numeric_limits<float>::infinity();
  TopK top(2);
  EXPECT_EQ(top.threshold(), -kInfinity);  // room left: anything gets in
  top.push({0, 3.0f});
  EXPECT_EQ(top.threshold(), -kInfinity);
  top.push({1, 1.0f});
  EXPECT_EQ(top.threshold(), 1.0f);  // full: the worst kept score
  top.push({2, 1.0f});               // a tie with a higher DocId stays out...
  EXPECT_EQ(top.threshold(), 1.0f);
  top.push({3, 2.0f});  // ...a higher score gets in
  EXPECT_EQ(top.threshold(), 2.0f);
  EXPECT_EQ(top.take_sorted(), (Hits{{0, 3.0f}, {3, 2.0f}}));
  EXPECT_EQ(TopK(0).threshold(), kInfinity);  // nothing can get in
}

TEST(TopK, TakeSortedEmptiesIt) {
  TopK top(5);
  top.push({1, 1.0f});
  EXPECT_EQ(top.take_sorted().size(), 1u);
  EXPECT_EQ(top.take_sorted(), Hits{});
}

TEST(TopK, AgreesWithSortingEverything) {
  std::mt19937 rng(2024);
  // Scores from a small set, so that many hits tie.
  std::uniform_int_distribution<int> score(0, 20);
  for (int round = 0; round < 500; ++round) {
    Hits hits(std::uniform_int_distribution<std::size_t>(0, 60)(rng));
    for (std::size_t i = 0; i < hits.size(); ++i) {
      hits[i] = {static_cast<index::DocId>(i), static_cast<float>(score(rng)) / 4.0f};
    }
    std::ranges::shuffle(hits, rng);
    const std::size_t k = std::uniform_int_distribution<std::size_t>(0, 70)(rng);

    Hits expected = hits;
    std::ranges::sort(expected, ranks_before);
    expected.resize(std::min(k, expected.size()));
    ASSERT_EQ(top_k(k, hits), expected) << "round " << round;
  }
}

}  // namespace
}  // namespace seekr::search
