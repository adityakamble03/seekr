#include "seekr/search/fusion.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>
#include <vector>

#include "seekr/search/top_k.hpp"

namespace seekr::search {
namespace {

using Hits = std::vector<SearchHit>;

std::vector<index::DocId> doc_ids(const Hits& hits) {
  std::vector<index::DocId> ids;
  for (const SearchHit& hit : hits) ids.push_back(hit.doc);
  return ids;
}
using Ids = std::vector<index::DocId>;

TEST(ReciprocalRankFusion, AddsReciprocalRanks) {
  const Hits lexical{{7, 9.0f}, {3, 8.0f}, {5, 1.0f}};
  const Hits semantic{{5, 0.9f}, {3, 0.8f}};
  const Hits hits = reciprocal_rank_fusion(lexical, semantic, 10, 60.0);
  // 5 is 3rd and 1st, 3 is 2nd twice, 7 is 1st once.
  EXPECT_EQ(doc_ids(hits), (Ids{5, 3, 7}));
  EXPECT_FLOAT_EQ(hits[0].score, 1.0f / 63 + 1.0f / 61);
  EXPECT_FLOAT_EQ(hits[1].score, 2.0f / 62);
  EXPECT_FLOAT_EQ(hits[2].score, 1.0f / 61);
}

TEST(ReciprocalRankFusion, TheConstantSetsHowMuchTopRanksDominate) {
  const Hits lexical{{1, 5.0f}, {2, 4.0f}, {3, 3.0f}};
  const Hits semantic{{4, 5.0f}, {5, 4.0f}, {3, 3.0f}};
  // Document 3 is third twice, document 1 is first once.
  EXPECT_EQ(reciprocal_rank_fusion(lexical, semantic, 1, 60.0)[0].doc, 3u);
  EXPECT_EQ(reciprocal_rank_fusion(lexical, semantic, 1, 0.0)[0].doc, 1u);
}

TEST(ReciprocalRankFusion, IgnoresScoresAndBreaksTiesByDocId) {
  const Hits lexical{{9, 1000.0f}};
  const Hits semantic{{4, 0.001f}};
  EXPECT_EQ(doc_ids(reciprocal_rank_fusion(lexical, semantic, 10)), (Ids{4, 9}));
  EXPECT_EQ(doc_ids(reciprocal_rank_fusion(lexical, semantic, 1)), Ids{4});
}

TEST(WeightedFusion, AddsScaledScores) {
  const Hits lexical{{1, 30.0f}, {2, 20.0f}, {3, 10.0f}};  // scaled: 1, 0.5, 0
  const Hits semantic{{2, 0.9f}, {4, 0.85f}, {1, 0.5f}};   // scaled: 1, 0.875, 0
  const Hits hits = weighted_fusion(lexical, semantic, 10, 0.25);
  EXPECT_EQ(doc_ids(hits), (Ids{1, 2, 4, 3}));
  EXPECT_FLOAT_EQ(hits[0].score, 0.75f);
  EXPECT_FLOAT_EQ(hits[1].score, 0.75f * 0.5f + 0.25f);
  EXPECT_NEAR(hits[2].score, 0.25f * 0.875f, 1e-6f);
  EXPECT_FLOAT_EQ(hits[3].score, 0.0f);
}

TEST(WeightedFusion, EqualScoresScaleToOne) {
  const Hits lexical{{1, 3.0f}, {2, 3.0f}};
  const Hits semantic{{5, 0.2f}};
  const Hits hits = weighted_fusion(lexical, semantic, 10, 0.4);
  EXPECT_EQ(doc_ids(hits), (Ids{1, 2, 5}));
  EXPECT_FLOAT_EQ(hits[0].score, 0.6f);
  EXPECT_FLOAT_EQ(hits[2].score, 0.4f);
}

TEST(Fusion, HandlesEmptyRankings) {
  const Hits one{{1, 3.0f}};
  EXPECT_TRUE(reciprocal_rank_fusion({}, {}, 10).empty());
  EXPECT_TRUE(weighted_fusion({}, {}, 10).empty());
  EXPECT_TRUE(reciprocal_rank_fusion(one, one, 0).empty());
  EXPECT_EQ(doc_ids(reciprocal_rank_fusion({}, one, 10)), Ids{1});
  EXPECT_EQ(doc_ids(weighted_fusion(one, {}, 10)), Ids{1});
}

TEST(Fusion, RejectsBadParameters) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(reciprocal_rank_fusion({}, {}, 10, -1.0), std::invalid_argument);
  EXPECT_THROW(reciprocal_rank_fusion({}, {}, 10, nan), std::invalid_argument);
  for (const double alpha : {-0.1, 1.1, nan}) {
    EXPECT_THROW(weighted_fusion({}, {}, 10, alpha), std::invalid_argument);
  }
}

}  // namespace
}  // namespace seekr::search
