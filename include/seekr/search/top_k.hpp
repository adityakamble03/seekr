#pragma once

#include <algorithm>
#include <cstddef>
#include <format>
#include <limits>
#include <ostream>
#include <utility>
#include <vector>

#include "seekr/index/inverted_index.hpp"

namespace seekr::search {

struct SearchHit {
  index::DocId doc;
  float score;

  friend bool operator==(const SearchHit&, const SearchHit&) = default;
};

// Prints the shortest decimal that round-trips the float, so that two scores which differ at all
// also print differently (in test failures, for example).
inline std::ostream& operator<<(std::ostream& out, const SearchHit& hit) {
  return out << std::format("{{doc {}, score {}}}", hit.doc, hit.score);
}

// Does `a` rank above `b`? Higher score first; equal scores go to the lower DocId. The tie-break
// makes results deterministic, so two search algorithms can be checked for identical output.
constexpr bool ranks_before(const SearchHit& a, const SearchHit& b) noexcept {
  if (a.score != b.score) return a.score > b.score;
  return a.doc < b.doc;
}

// Keeps the k best hits pushed into it. It is a min-heap of at most k hits, with the worst of
// them at the root: a new hit is compared with the root only, and replaces it in O(log k). For n
// hits that is O(n log k) time and O(k) memory, against O(n log n) and O(n) for sorting them all.
class TopK {
 public:
  explicit TopK(std::size_t k) : k_(k) {}

  void push(const SearchHit& hit) {
    // With ranks_before as the heap's "less than", the heap's maximum, at the front, is the hit
    // that ranks below all the others: the worst one kept.
    if (heap_.size() < k_) {
      heap_.push_back(hit);
      std::ranges::push_heap(heap_, ranks_before);
    } else if (k_ > 0 && ranks_before(hit, heap_.front())) {
      std::ranges::pop_heap(heap_, ranks_before);  // moves the worst hit to the back
      heap_.back() = hit;
      std::ranges::push_heap(heap_, ranks_before);
    }
  }

  // The score a new hit must beat to be kept, given that its DocId is higher than every DocId
  // pushed so far (as in document-at-a-time search, which visits documents in DocId order): on a
  // tie, the lower DocId already kept wins. -infinity while fewer than k hits are kept, since
  // then any hit is kept; +infinity if k is 0.
  float threshold() const noexcept {
    if (k_ == 0) return std::numeric_limits<float>::infinity();
    if (heap_.size() < k_) return -std::numeric_limits<float>::infinity();
    return heap_.front().score;
  }

  // The kept hits, best first. Leaves this TopK empty.
  std::vector<SearchHit> take_sorted() {
    std::ranges::sort_heap(heap_, ranks_before);  // ascending in ranks_before order: best first
    return std::exchange(heap_, {});
  }

 private:
  std::size_t k_;
  std::vector<SearchHit> heap_;
};

}  // namespace seekr::search
