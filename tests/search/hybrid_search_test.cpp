#include "seekr/search/hybrid_search.hpp"

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "seekr/dense/hnsw.hpp"
#include "seekr/index/inverted_index.hpp"
#include "seekr/index/segment.hpp"
#include "seekr/search/fusion.hpp"
#include "seekr/search/lexical_search.hpp"

namespace seekr::search {
namespace {

// Four documents. The words and the vectors disagree on purpose: the query "cat" with the vector
// (1, 0) finds documents 0 and 1 by words, and 2, then 1, by vector.
class HybridSearchTest : public testing::Test {
 protected:
  HybridSearchTest() {
    index::InvertedIndex documents;
    for (const char* text : {"cat cat", "cat dog", "fish", "bird"}) {
      documents.add_document({"id", "", text});
    }
    segments_.push_back(index::Segment::from_bytes(build_segment(documents)));
    vectors_.add(std::vector<float>{-1.0f, 0.1f, 0.9f, 0.3f, 1.0f, 0.0f, 0.0f, 1.0f});
  }

  HybridResult run(const HybridOptions& options) const {
    return hybrid_search(segments_, &vectors_, "cat", query_vector_, options);
  }

  std::vector<index::Segment> segments_;
  dense::HnswIndex vectors_{2};
  std::vector<float> query_vector_{1.0f, 0.0f};
};

TEST_F(HybridSearchTest, LexicalModeIsBm25Alone) {
  const HybridResult result = run({.mode = Mode::kLexical});
  EXPECT_EQ(result.hits, search(segments_, "cat"));
  EXPECT_EQ(result.hits.size(), 2u);
  EXPECT_GT(result.lexical_ms, 0.0);
  EXPECT_EQ(result.semantic_ms, 0.0);
  EXPECT_EQ(result.fusion_ms, 0.0);
  // It needs no vectors at all.
  EXPECT_EQ(hybrid_search(segments_, nullptr, "cat", {}, {.mode = Mode::kLexical}).hits,
            result.hits);
}

TEST_F(HybridSearchTest, SemanticModeIsTheVectorSearchAlone) {
  const HybridResult result = run({.k = 3, .mode = Mode::kSemantic});
  EXPECT_EQ(result.hits, vectors_.search(query_vector_, 3, 100));
  EXPECT_EQ(result.hits[0].doc, 2u);
  EXPECT_EQ(result.lexical_ms, 0.0);
  EXPECT_GT(result.semantic_ms, 0.0);
}

TEST_F(HybridSearchTest, HybridModeFusesBoth) {
  const std::vector<SearchHit> lexical = search(segments_, "cat", {.k = 100});
  const std::vector<SearchHit> semantic = vectors_.search(query_vector_, 100, 100);
  const HybridResult rrf = run({.k = 3});
  EXPECT_EQ(rrf.hits, reciprocal_rank_fusion(lexical, semantic, 3));
  EXPECT_EQ(rrf.hits[0].doc, 1u);  // second in both
  EXPECT_GT(rrf.lexical_ms, 0.0);
  EXPECT_GT(rrf.semantic_ms, 0.0);
  EXPECT_GT(rrf.fusion_ms, 0.0);
  EXPECT_EQ(run({.k = 3, .rank_constant = 1.0}).hits,
            reciprocal_rank_fusion(lexical, semantic, 3, 1.0));
  EXPECT_EQ(run({.k = 3, .fusion = Fusion::kWeighted, .alpha = 0.2}).hits,
            weighted_fusion(lexical, semantic, 3, 0.2));
}

TEST_F(HybridSearchTest, CandidatesLimitWhatEachSideContributes) {
  // With one candidate each: 0 by words, 2 by vector. Document 1, the best with more, is missed.
  const HybridResult result = run({.k = 1, .candidates = 1});
  EXPECT_EQ(result.hits.size(), 1u);
  EXPECT_EQ(result.hits[0].doc, 0u);
  // At least k are taken.
  EXPECT_EQ(run({.k = 4, .candidates = 1}).hits.size(), 4u);
}

TEST_F(HybridSearchTest, LexicalOptionsApplyInHybridModeToo) {
  const HybridOptions options{.k = 10, .candidates = 2, .lexical = {.match = Match::kAll}};
  // No document has both words, so only the vectors contribute.
  const HybridResult result =
      hybrid_search(segments_, &vectors_, "cat fish", query_vector_, options);
  EXPECT_EQ(result.hits, reciprocal_rank_fusion({}, vectors_.search(query_vector_, 10, 100), 10));
}

TEST_F(HybridSearchTest, ReportsErrorsOfEitherSide) {
  for (const Mode mode : {Mode::kSemantic, Mode::kHybrid}) {
    EXPECT_THROW(hybrid_search(segments_, nullptr, "cat", query_vector_, {.mode = mode}),
                 std::invalid_argument);
    EXPECT_THROW(hybrid_search(segments_, &vectors_, "cat", {}, {.mode = mode}),
                 std::invalid_argument);  // the query's vector is missing
  }
  EXPECT_THROW(run({.lexical = {.bm25 = {.b = 2.0f}}}), std::invalid_argument);  // BM25's thread
  EXPECT_THROW(run({.fusion = Fusion::kWeighted, .alpha = -1.0}), std::invalid_argument);
}

}  // namespace
}  // namespace seekr::search
