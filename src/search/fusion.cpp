#include "seekr/search/fusion.hpp"

#include <cstddef>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "seekr/index/inverted_index.hpp"
#include "seekr/search/top_k.hpp"

namespace seekr::search {
namespace {

using FusedScores = std::unordered_map<index::DocId, double>;

std::vector<SearchHit> best(const FusedScores& scores, std::size_t k) {
  TopK top(k);
  for (const auto& [doc, score] : scores) top.push({doc, static_cast<float>(score)});
  return top.take_sorted();
}

void add_reciprocal_ranks(std::span<const SearchHit> hits, double rank_constant,
                          FusedScores& scores) {
  for (std::size_t i = 0; i < hits.size(); ++i) {
    scores[hits[i].doc] += 1.0 / (rank_constant + static_cast<double>(i + 1));
  }
}

void add_scaled(std::span<const SearchHit> hits, double weight, FusedScores& scores) {
  if (hits.empty()) return;
  const double lowest = hits.back().score;
  const double range = hits.front().score - lowest;
  for (const SearchHit& hit : hits) {
    const double scaled = range > 0.0 ? (hit.score - lowest) / range : 1.0;
    scores[hit.doc] += weight * scaled;
  }
}

}  // namespace

std::vector<SearchHit> reciprocal_rank_fusion(std::span<const SearchHit> lexical,
                                              std::span<const SearchHit> semantic, std::size_t k,
                                              double rank_constant) {
  // Written so that NaN is rejected too, here and below.
  if (!(rank_constant >= 0.0)) throw std::invalid_argument("rank constant must not be negative");
  FusedScores scores;
  add_reciprocal_ranks(lexical, rank_constant, scores);
  add_reciprocal_ranks(semantic, rank_constant, scores);
  return best(scores, k);
}

std::vector<SearchHit> weighted_fusion(std::span<const SearchHit> lexical,
                                       std::span<const SearchHit> semantic, std::size_t k,
                                       double alpha) {
  if (!(alpha >= 0.0 && alpha <= 1.0)) throw std::invalid_argument("alpha must be in [0, 1]");
  FusedScores scores;
  add_scaled(lexical, 1.0 - alpha, scores);
  add_scaled(semantic, alpha, scores);
  return best(scores, k);
}

}  // namespace seekr::search
