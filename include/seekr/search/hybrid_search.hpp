#pragma once

#include <cstddef>
#include <span>
#include <string_view>
#include <vector>

#include "seekr/dense/hnsw.hpp"
#include "seekr/index/segment.hpp"
#include "seekr/search/lexical_search.hpp"
#include "seekr/search/top_k.hpp"

namespace seekr::search {

// What to search by.
enum class Mode {
  kLexical,   // the query's words: BM25
  kSemantic,  // its meaning: the vectors nearest to the query's
  kHybrid,    // both, fused
};

// How the hybrid mode combines the two rankings (see fusion.hpp).
enum class Fusion { kReciprocalRank, kWeighted };

struct HybridOptions {
  std::size_t k = 10;  // number of hits to return
  Mode mode = Mode::kHybrid;
  // How many hits each side hands to the fusion (at least k are used). More let a document that
  // neither side ranks high still win by being in both; fewer are faster.
  std::size_t candidates = 100;
  // For BM25. Its own `k` is not used.
  SearchOptions lexical{};
  // Size of the HNSW search (see HnswIndex::search()).
  std::size_t ef = 100;
  Fusion fusion = Fusion::kReciprocalRank;
  double rank_constant = 60.0;  // for kReciprocalRank
  double alpha = 0.5;           // for kWeighted: the weight of the semantic side
};

struct HybridResult {
  std::vector<SearchHit> hits;  // best first
  // Wall-clock time of each stage, in milliseconds; 0 for a stage that didn't run. In hybrid mode
  // the first two run at the same time.
  double lexical_ms = 0.0;
  double semantic_ms = 0.0;
  double fusion_ms = 0.0;
};

// Searches by BM25, by vectors, or by both at once on two threads. Scores are BM25 scores, cosine
// similarities or fused scores, depending on the mode.
//
// `vectors` holds the documents' vectors, vector d for document d, and `query_vector` is the
// query's, from the same model. The lexical mode uses neither. Throws std::invalid_argument if
// the mode needs vectors and `vectors` is null or the query's vector doesn't fit, and whatever
// search() and the fusion functions throw.
HybridResult hybrid_search(std::span<const index::Segment> segments,
                           const dense::HnswIndex* vectors, std::string_view query,
                           std::span<const float> query_vector, const HybridOptions& options = {});

}  // namespace seekr::search
