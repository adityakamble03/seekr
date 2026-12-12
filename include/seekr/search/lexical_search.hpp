#pragma once

#include <cstddef>
#include <string_view>
#include <vector>

#include "seekr/index/inverted_index.hpp"
#include "seekr/search/bm25.hpp"
#include "seekr/search/top_k.hpp"

namespace seekr::search {

// Which documents a query matches.
enum class Match {
  kAny,  // OR: documents with at least one query term
  kAll,  // AND: documents with every query term
};

struct SearchOptions {
  std::size_t k = 10;  // number of hits to return
  Match match = Match::kAny;
  // `{}` is needed for designated initializers such as {.k = 5}: Clang's
  // -Wmissing-field-initializers accepts an omitted field only if it has a default initializer.
  Bm25Params bm25{};
};

// The k best documents for `query` by BM25, best first, equal scores to the lower DocId.
//
// The query goes through the same text::analyze() as the documents. A term the query repeats
// counts once per repetition (as in Lucene, where "cat cat" is two clauses). A term no document
// contains matches nothing: kAny ignores it, kAll then returns no hits.
//
// Evaluation is document-at-a-time: one cursor per query term walks its posting list, and the
// cursors move forward together in DocId order, so each document is scored completely, once, in
// O(q) for q query terms. Memory is O(q + k), not O(documents). A document's score is summed
// over its terms in sorted term order, always, so it is reproducible to the last bit.
//
// Throws std::invalid_argument if options.bm25 is invalid (see Bm25).
std::vector<SearchHit> search(const index::InvertedIndex& index, std::string_view query,
                              const SearchOptions& options = {});

}  // namespace seekr::search
