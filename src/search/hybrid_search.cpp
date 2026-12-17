#include "seekr/search/hybrid_search.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <future>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "seekr/dense/hnsw.hpp"
#include "seekr/index/segment.hpp"
#include "seekr/search/fusion.hpp"
#include "seekr/search/lexical_search.hpp"
#include "seekr/search/top_k.hpp"

namespace seekr::search {
namespace {

// Runs `stage` and returns its result, storing how long it took.
template <typename Stage>
std::vector<SearchHit> timed(double& milliseconds, const Stage& stage) {
  const auto start = std::chrono::steady_clock::now();
  std::vector<SearchHit> hits = stage();
  milliseconds =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  return hits;
}

}  // namespace

HybridResult hybrid_search(std::span<const index::Segment> segments,
                           const dense::HnswIndex* vectors, std::string_view query,
                           std::span<const float> query_vector, const HybridOptions& options) {
  if (options.mode != Mode::kLexical && vectors == nullptr) {
    throw std::invalid_argument("semantic and hybrid search need an index with vectors");
  }
  HybridResult result;
  const auto lexical = [&](std::size_t k) {
    SearchOptions lexical_options = options.lexical;
    lexical_options.k = k;
    return timed(result.lexical_ms, [&] { return search(segments, query, lexical_options); });
  };
  const auto semantic = [&](std::size_t k) {
    return timed(result.semantic_ms, [&] { return vectors->search(query_vector, k, options.ef); });
  };

  if (options.mode == Mode::kLexical) {
    result.hits = lexical(options.k);
  } else if (options.mode == Mode::kSemantic) {
    result.hits = semantic(options.k);
  } else {
    const std::size_t candidates = std::max(options.candidates, options.k);
    // BM25 goes to a second thread, the vector search stays on this one. If either throws, the
    // future's destructor waits for the thread before `result` and the references go away.
    std::future<std::vector<SearchHit>> other = std::async(std::launch::async, lexical, candidates);
    const std::vector<SearchHit> semantic_hits = semantic(candidates);
    const std::vector<SearchHit> lexical_hits = other.get();
    result.hits = timed(result.fusion_ms, [&] {
      return options.fusion == Fusion::kReciprocalRank
                 ? reciprocal_rank_fusion(lexical_hits, semantic_hits, options.k,
                                          options.rank_constant)
                 : weighted_fusion(lexical_hits, semantic_hits, options.k, options.alpha);
    });
  }
  return result;
}

}  // namespace seekr::search
