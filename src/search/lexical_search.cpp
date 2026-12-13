#include "seekr/search/lexical_search.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "seekr/index/inverted_index.hpp"
#include "seekr/index/postings.hpp"
#include "seekr/index/segment.hpp"
#include "seekr/search/bm25.hpp"
#include "seekr/search/top_k.hpp"
#include "seekr/text/analyzer.hpp"

namespace seekr::search {
namespace {

using index::DocId;
using index::kNoMoreDocs;
using index::PostingCursor;
using index::Segment;

// A query term while one segment is searched.
struct QueryTerm {
  QueryTerm(const index::EncodedPostings& postings, float term_weight)
      : cursor(postings), weight(term_weight) {}

  PostingCursor cursor;
  float weight;            // idf * number of times the term is in the query
  float max_score = 0.0f;  // WAND: no posting of the term scores more than this
  // Block-Max WAND: block_bounds[b] is the highest score of any posting in block b.
  std::vector<float> block_bounds;
};

// The BM25 score of `doc`: the sum over the terms whose cursor is on it, in the order of `terms`.
// That is sorted term order (as count_terms() returns them), so a document's score is always
// summed in the same order and comes out bit-for-bit the same (float addition is not
// associative), whichever algorithm found it.
float score(std::span<const QueryTerm> terms, DocId doc, std::uint32_t doc_length,
            const Bm25& bm25) {
  float total = 0.0f;
  for (const QueryTerm& term : terms) {
    if (term.cursor.doc() == doc) {
      total += bm25.term_score(term.weight, term.cursor.freq(), doc_length);
    }
  }
  return total;
}

// OR, exhaustively: every document on any list, in DocId order. Each step takes the smallest
// current document, scores it and moves past it. O(U * q) for U matching documents, q terms.
void search_exhaustive(std::span<QueryTerm> terms, const Segment& segment, DocId base,
                       const Bm25& bm25, TopK& top) {
  while (true) {
    DocId doc = kNoMoreDocs;
    for (const QueryTerm& term : terms) doc = std::min(doc, term.cursor.doc());
    if (doc == kNoMoreDocs) return;
    top.push({base + doc, score(terms, doc, segment.doc_length(doc), bm25)});
    for (QueryTerm& term : terms) {
      if (term.cursor.doc() == doc) term.cursor.next();
    }
  }
}

// AND: "leapfrog" intersection. The shortest list proposes a candidate; every other list
// advances to it. If one overshoots, its document becomes the new candidate. A candidate that
// every list lands on exactly is in all of them. advance() skips blocks it doesn't need to
// decode, so a short list intersected with a long one decodes few of the long one's blocks.
void search_all(std::span<QueryTerm> terms, const Segment& segment, DocId base, const Bm25& bm25,
                TopK& top) {
  // Visit the lists shortest first: the shortest one proposes the fewest candidates, and the
  // next shortest is the likeliest to reject them early.
  std::vector<PostingCursor*> by_size;
  for (QueryTerm& term : terms) by_size.push_back(&term.cursor);
  std::ranges::sort(by_size, {},
                    [](const PostingCursor* cursor) { return cursor->postings().doc_freq(); });

  PostingCursor& lead = *by_size.front();
  DocId candidate = lead.doc();
  while (candidate != kNoMoreDocs) {
    bool in_all = true;
    for (PostingCursor* cursor : std::span(by_size).subspan(1)) {
      cursor->advance(candidate);
      if (cursor->doc() != candidate) {
        candidate = cursor->doc();  // the next document this list could match
        in_all = false;
        break;
      }
    }
    if (in_all) {
      top.push({base + candidate, score(terms, candidate, segment.doc_length(candidate), bm25)});
      lead.next();
    } else {
      lead.advance(candidate);
    }
    candidate = lead.doc();
  }
}

// The highest score of any posting in `block` of the term's list: the highest over the block's
// impacts (see index::Impact).
float block_max_score(const QueryTerm& term, std::size_t block, const Bm25& bm25) {
  float best = 0.0f;
  term.cursor.postings().for_each_impact(block, [&](index::Impact impact) {
    best = std::max(best, bm25.term_score(term.weight, impact.freq, impact.length));
  });
  return best;
}

// Bounds are compared with the threshold after scaling them up by this factor, to make up for
// float rounding. Exactly, a document's score is at most the sum of its terms' bounds; in
// floats, every operation rounds (by a factor of at most 1 +- 2^-24), and score() and the bounds
// round differently, so a float score could come out a few units in the last place above a
// float sum of bounds. The factor covers term_score()'s handful of operations plus two sums of n
// terms in different orders (derivation in docs/DESIGN.md). It loosens the bounds by about
// 10^-6, which costs no measurable speed, and makes skipping safe: never a missed hit.
double rounding_margin(std::size_t num_terms) {
  return 1.0 + (2.0 * static_cast<double>(num_terms) + 32.0) * 0x1p-24;
}

// OR with WAND (Broder et al. 2003), or with Block-Max WAND (Ding & Suel 2011) if block_max.
//
// The cursors are kept sorted by their current document. Each step adds up their max_scores in
// that order until the sum could beat the top-k threshold: the cursor where that happens is the
// pivot.
// A document before the pivot's is only on the cursors before the pivot, whose bounds together
// can't make the top k, so the search jumps straight to the pivot's document. Block-Max WAND
// then checks the pivot document again with the much tighter bounds of the blocks it would be
// in, and if that fails, skips to the end of the nearest of those blocks.
void search_wand(std::span<QueryTerm> terms, const Segment& segment, DocId base, const Bm25& bm25,
                 bool block_max, TopK& top) {
  for (QueryTerm& term : terms) {
    // Every block's bound, and the term's: its best block's. O(blocks), small next to decoding
    // them (a block's impacts are a few bytes; its postings, a few hundred).
    const std::size_t num_blocks = term.cursor.postings().num_blocks();
    term.block_bounds.resize(num_blocks);
    for (std::size_t block = 0; block < num_blocks; ++block) {
      term.block_bounds[block] = block_max_score(term, block, bm25);
      term.max_score = std::max(term.max_score, term.block_bounds[block]);
    }
  }
  const double margin = rounding_margin(terms.size());
  // Could a document whose bounds add up to `bound` make the top k? Only by beating the
  // threshold: documents come in increasing DocId order, so a tie keeps the hit already there.
  const auto could_enter = [&](float bound) {
    return static_cast<double>(bound) * margin > static_cast<double>(top.threshold());
  };
  const auto doc_of = [](const QueryTerm* term) { return term->cursor.doc(); };

  // The terms in order of their current document. Cursors only move forward, so after one
  // moves, it is put back in place by moving it towards the end: O(q) at worst, usually O(1),
  // instead of sorting all q terms again at every step.
  std::vector<QueryTerm*> order;
  for (QueryTerm& term : terms) order.push_back(&term);
  std::ranges::sort(order, {}, doc_of);
  const auto restore_order = [&](std::size_t moved) {
    for (; moved + 1 < order.size() && doc_of(order[moved]) > doc_of(order[moved + 1]); ++moved) {
      std::swap(order[moved], order[moved + 1]);
    }
  };

  while (true) {
    std::size_t pivot = 0;
    float bound = 0.0f;
    for (; pivot < order.size() && doc_of(order[pivot]) != kNoMoreDocs; ++pivot) {
      bound += order[pivot]->max_score;
      if (could_enter(bound)) break;
    }
    // No pivot: no remaining document can make the top k.
    if (pivot == order.size() || doc_of(order[pivot]) == kNoMoreDocs) return;
    const DocId pivot_doc = doc_of(order[pivot]);
    // Cursors after the pivot on the same document count for it too.
    while (pivot + 1 < order.size() && doc_of(order[pivot + 1]) == pivot_doc) ++pivot;

    if (block_max) {
      // The bounds of the candidates' blocks that would hold pivot_doc. Blocks are looked up in
      // the table only; nothing is decoded. `next` becomes the first document that may be in
      // another block of some candidate, or on a cursor past the pivot.
      float block_sum = 0.0f;
      DocId next = pivot + 1 < order.size() ? doc_of(order[pivot + 1]) : kNoMoreDocs;
      for (std::size_t i = 0; i <= pivot; ++i) {
        const QueryTerm& term = *order[i];
        const index::EncodedPostings& postings = term.cursor.postings();
        // Usually the cursor's own block reaches pivot_doc; only search the table if not.
        std::size_t block = term.cursor.block();
        DocId last_doc = postings.block_info(block).last_doc;
        if (last_doc < pivot_doc) {
          block = postings.find_block(block + 1, pivot_doc);
          if (block == postings.num_blocks()) continue;  // no DocId >= pivot_doc left on it
          last_doc = postings.block_info(block).last_doc;
        }
        block_sum += term.block_bounds[block];
        next = std::min(next, last_doc + 1);
      }
      if (!could_enter(block_sum)) {
        // No document in [pivot_doc, next) can make it: each would be in those same blocks.
        // Move the candidate with the largest bound there; it is the one most worth skipping.
        std::size_t skipper = 0;
        for (std::size_t i = 1; i <= pivot; ++i) {
          if (order[i]->max_score > order[skipper]->max_score) skipper = i;
        }
        order[skipper]->cursor.advance(next);
        restore_order(skipper);
        continue;
      }
    }

    if (doc_of(order.front()) == pivot_doc) {
      // Every candidate is on pivot_doc: score it, and move them all past it (the last one
      // first, so that the ones after each are already back in order when it is put back).
      top.push({base + pivot_doc, score(terms, pivot_doc, segment.doc_length(pivot_doc), bm25)});
      for (std::size_t i = pivot + 1; i-- > 0;) {
        order[i]->cursor.next();
        restore_order(i);
      }
    } else {
      // Bring a candidate that is behind up to pivot_doc: the last one before it.
      std::size_t behind = pivot;
      while (doc_of(order[behind]) == pivot_doc) --behind;
      order[behind]->cursor.advance(pivot_doc);
      restore_order(behind);
    }
  }
}

}  // namespace

std::vector<SearchHit> search(std::span<const Segment> segments, std::string_view query,
                              const SearchOptions& options) {
  // Collection statistics over every segment (see the header).
  std::uint64_t num_docs = 0;
  std::uint64_t total_length = 0;
  for (const Segment& segment : segments) {
    num_docs += segment.num_docs();
    total_length += segment.total_length();
  }
  if (num_docs > index::kMaxDocs) throw std::invalid_argument("too many documents to search");
  const double average_length =
      num_docs == 0 ? 0.0 : static_cast<double>(total_length) / static_cast<double>(num_docs);
  const Bm25 bm25(options.bm25, average_length);  // validates the parameters
  std::vector<text::TermCount> query_terms = text::count_terms(query);
  if (query_terms.size() > kMaxQueryTerms) {
    throw std::invalid_argument("query has too many distinct terms");
  }
  if (options.k == 0) return {};

  struct Term {
    std::string text;
    float weight;
  };
  std::vector<Term> terms;
  for (text::TermCount& term : query_terms) {
    std::uint64_t doc_freq = 0;
    for (const Segment& segment : segments) {
      if (const auto postings = segment.find(term.term)) doc_freq += postings->doc_freq();
    }
    if (doc_freq == 0) {
      if (options.match == Match::kAll) return {};  // no document has this term, so none has all
      continue;
    }
    const float weight = static_cast<float>(term.count) * Bm25::idf(doc_freq, num_docs);
    terms.push_back({std::move(term.term), weight});
  }
  if (terms.empty()) return {};

  // One TopK across segments: the threshold reached in one segment lets the WANDs skip more in
  // the next. Segments are searched in order, so DocIds still arrive in increasing order.
  TopK top(options.k);
  DocId base = 0;  // the DocId of the segment's first document
  for (const Segment& segment : segments) {
    std::vector<QueryTerm> cursors;
    cursors.reserve(terms.size());  // the WANDs keep pointers to the elements
    for (const Term& term : terms) {
      if (const auto postings = segment.find(term.text))
        cursors.emplace_back(*postings, term.weight);
    }
    if (options.match == Match::kAll) {
      if (cursors.size() == terms.size()) search_all(cursors, segment, base, bm25, top);
    } else if (!cursors.empty()) {
      switch (options.algorithm) {
        case Algorithm::kExhaustive:
          search_exhaustive(cursors, segment, base, bm25, top);
          break;
        case Algorithm::kWand:
          search_wand(cursors, segment, base, bm25, /*block_max=*/false, top);
          break;
        case Algorithm::kBlockMaxWand:
          search_wand(cursors, segment, base, bm25, /*block_max=*/true, top);
          break;
      }
    }
    base += static_cast<DocId>(segment.num_docs());  // num_docs <= kMaxDocs: no overflow
  }
  return top.take_sorted();
}

}  // namespace seekr::search
