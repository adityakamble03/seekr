#include "seekr/search/lexical_search.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "seekr/index/inverted_index.hpp"
#include "seekr/search/bm25.hpp"
#include "seekr/search/top_k.hpp"
#include "seekr/text/analyzer.hpp"

namespace seekr::search {
namespace {

using index::DocId;
using index::InvertedIndex;
using index::kNoMoreDocs;
using index::PostingList;

// Walks one query term's posting list in increasing DocId order.
class PostingCursor {
 public:
  PostingCursor(const PostingList& list, float weight)
      : docs_(list.docs), freqs_(list.freqs), weight_(weight) {}

  // The current document, or kNoMoreDocs once the list is used up.
  DocId doc() const noexcept { return pos_ < docs_.size() ? docs_[pos_] : kNoMoreDocs; }
  std::uint32_t freq() const noexcept { return freqs_[pos_]; }  // needs doc() != kNoMoreDocs
  float weight() const noexcept { return weight_; }
  std::size_t size() const noexcept { return docs_.size(); }

  void next() noexcept { ++pos_; }

  // Moves to the first document >= target, or to the end. It gallops: it looks 1, 2, 4, 8, ...
  // postings ahead until it passes target, then binary-searches the last gap. Jumping over d
  // postings costs O(log d), so intersecting a short list with a long one costs about
  // O(short * log(long / short)) instead of O(long).
  void advance(DocId target) noexcept {
    if (doc() >= target) return;  // also true at the end
    std::size_t low = pos_;       // invariant: docs_[low] < target
    std::size_t step = 1;
    while (low + step < docs_.size() && docs_[low + step] < target) {
      low += step;
      step *= 2;
    }
    // The first document >= target is in (low, low + step], or there is none.
    const DocId* first = docs_.data() + low + 1;
    const DocId* last = docs_.data() + std::min(low + step + 1, docs_.size());
    pos_ = static_cast<std::size_t>(std::lower_bound(first, last, target) - docs_.data());
  }

 private:
  std::span<const DocId> docs_;
  std::span<const std::uint32_t> freqs_;
  float weight_;  // idf * number of times the term is in the query
  std::size_t pos_ = 0;
};

// The BM25 score of `doc`: the sum over the cursors on it, in cursor order. Cursors stay in
// sorted term order (the order count_terms() returns), so a document's score is always summed
// in the same order and comes out bit-for-bit the same (float addition is not associative).
float score(std::span<const PostingCursor> cursors, DocId doc, std::uint32_t doc_length,
            const Bm25& bm25) {
  float total = 0.0f;
  for (const PostingCursor& cursor : cursors) {
    if (cursor.doc() == doc) total += bm25.term_score(cursor.weight(), cursor.freq(), doc_length);
  }
  return total;
}

// OR: every document on any list, in DocId order. Each step takes the smallest current
// document, scores it and moves past it. O(U * q) for U matching documents and q terms.
void search_any(std::span<PostingCursor> cursors, const InvertedIndex& index, const Bm25& bm25,
                TopK& top) {
  while (true) {
    DocId doc = kNoMoreDocs;
    for (const PostingCursor& cursor : cursors) doc = std::min(doc, cursor.doc());
    if (doc == kNoMoreDocs) return;
    top.push({doc, score(cursors, doc, index.doc_length(doc), bm25)});
    for (PostingCursor& cursor : cursors) {
      if (cursor.doc() == doc) cursor.next();
    }
  }
}

// AND: "leapfrog" intersection. The shortest list proposes a candidate; every other list
// advances to it. If one overshoots, its document becomes the new candidate. A candidate that
// every list lands on exactly is in all of them.
void search_all(std::span<PostingCursor> cursors, const InvertedIndex& index, const Bm25& bm25,
                TopK& top) {
  // Visit the lists shortest first: the shortest one proposes the fewest candidates, and the
  // next shortest is the likeliest to reject them early.
  std::vector<PostingCursor*> by_size;
  for (PostingCursor& cursor : cursors) by_size.push_back(&cursor);
  std::ranges::sort(by_size, {}, &PostingCursor::size);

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
      top.push({candidate, score(cursors, candidate, index.doc_length(candidate), bm25)});
      lead.next();
    } else {
      lead.advance(candidate);
    }
    candidate = lead.doc();
  }
}

}  // namespace

std::vector<SearchHit> search(const InvertedIndex& index, std::string_view query,
                              const SearchOptions& options) {
  const Bm25 bm25(options.bm25, index.average_doc_length());  // validates the parameters
  if (options.k == 0) return {};

  std::vector<PostingCursor> cursors;
  for (const text::TermCount& term : text::count_terms(query)) {
    const PostingList* list = index.postings(term.term);
    if (list == nullptr) {
      if (options.match == Match::kAll) return {};  // no document has this term, so none has all
      continue;
    }
    const float weight =
        static_cast<float>(term.count) * Bm25::idf(list->docs.size(), index.num_docs());
    cursors.emplace_back(*list, weight);
  }
  if (cursors.empty()) return {};

  TopK top(options.k);
  if (options.match == Match::kAll) {
    search_all(cursors, index, bm25, top);
  } else {
    search_any(cursors, index, bm25, top);
  }
  return top.take_sorted();
}

}  // namespace seekr::search
