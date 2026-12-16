#pragma once

#include <cstddef>
#include <span>
#include <string_view>
#include <vector>

#include "seekr/index/segment.hpp"
#include "seekr/search/bm25.hpp"
#include "seekr/search/top_k.hpp"

namespace seekr::search {

// Which documents a query matches.
enum class Match {
  kAny,  // OR: documents with at least one query term
  kAll,  // AND: documents with every query term
};

// How an OR query finds its top k. All three return exactly the same hits, scores included; the
// WANDs only skip documents that provably can't make the top k. WAND is the default because it
// was the fastest on the BEIR corpora measured; Block-Max WAND won only on a larger synthetic
// corpus at k = 10 (see docs/DESIGN.md).
enum class Algorithm {
  kExhaustive,    // score every document that has any query term
  kWand,          // WAND: skip documents using a score bound per term
  kBlockMaxWand,  // Block-Max WAND: also a bound per block of postings, to skip whole blocks
};

// The most distinct terms a query may have, after analysis: Lucene's default clause limit. The
// WANDs' proof that skipping is safe under float rounding holds up to about 7,600 terms (see
// docs/DESIGN.md), and no real query comes near either.
inline constexpr std::size_t kMaxQueryTerms = 1024;

struct SearchOptions {
  std::size_t k = 10;  // number of hits to return
  Match match = Match::kAny;
  Algorithm algorithm = Algorithm::kWand;  // for kAny; kAll always intersects
  // `{}` is needed for designated initializers such as {.k = 5}: Clang's
  // -Wmissing-field-initializers accepts an omitted field only if it has a default initializer.
  Bm25Params bm25{};
};

// The k best documents for `query` by BM25, best first, equal scores to the lower DocId. DocIds
// number the segments' documents consecutively (see index::find_document()).
//
// The query goes through the same text::analyze() as the documents. A term the query repeats
// counts once per repetition (as in Lucene, where "cat cat" is two clauses). A term no document
// contains matches nothing: kAny ignores it, kAll then returns no hits.
//
// BM25's statistics (number of documents, document frequencies, average length) are taken over
// all the segments together, so a document scores the same whichever segment holds it: how the
// index is split into segments never changes a result.
//
// Evaluation is document-at-a-time: in each segment, one cursor per query term walks its posting
// list, and the cursors move forward together in DocId order. A document is scored completely,
// once, by summing over its terms in sorted term order, so its score is reproducible to the last
// bit. Memory is O(q + k) for q query terms, not O(documents).
//
// Throws std::invalid_argument if options.bm25 is invalid (see Bm25) or the query has more than
// kMaxQueryTerms distinct terms, std::runtime_error if a posting list turns out to be corrupt.
std::vector<SearchHit> search(std::span<const index::Segment> segments, std::string_view query,
                              const SearchOptions& options = {});

}  // namespace seekr::search
