#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "seekr/search/top_k.hpp"

namespace seekr::search {

// Two ways to combine a lexical and a semantic ranking into one. BM25 scores and cosine
// similarities can't simply be added: they have different scales, and BM25's has no upper limit.
// Both functions take each ranking best first and return the k best documents of either, best
// first, equal scores to the lower DocId.

// Reciprocal Rank Fusion (Cormack et al., 2009): uses only the ranks. A document scores
// 1 / (rank_constant + rank) in each ranking it is in, with ranks from 1, and the two are added.
// The constant makes the top ranks less dominant: with the usual 60, being third in both rankings
// (2/63) beats being first in one (1/61). Throws std::invalid_argument if it is negative.
std::vector<SearchHit> reciprocal_rank_fusion(std::span<const SearchHit> lexical,
                                              std::span<const SearchHit> semantic, std::size_t k,
                                              double rank_constant = 60.0);

// The weighted sum (1 - alpha) * lexical + alpha * semantic of the scores, after scaling each
// ranking's scores to [0, 1] (its lowest becomes 0, its highest 1; if all are equal, 1). A
// document missing from a ranking gets 0 there. Throws std::invalid_argument if alpha isn't in
// [0, 1].
std::vector<SearchHit> weighted_fusion(std::span<const SearchHit> lexical,
                                       std::span<const SearchHit> semantic, std::size_t k,
                                       double alpha = 0.5);

}  // namespace seekr::search
