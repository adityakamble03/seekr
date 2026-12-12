#pragma once

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace seekr::search {

// k1 sets how quickly repeats of a term stop adding score (0: only presence counts). b sets how
// much a long document is penalized (0: not at all, 1: in full proportion to its length).
// The defaults are Anserini's, used for the published BM25 baselines on BEIR. (Lucene's own
// defaults are k1 = 1.2, b = 0.75.)
struct Bm25Params {
  float k1 = 0.9f;
  float b = 0.4f;
};

// Okapi BM25. A query's score for a document is the sum, over query terms in the document, of
//
//   weight * tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_length / average_doc_length))
//
// where weight = idf(term) * (number of times the term is in the query). Like Lucene, this uses
// exact document lengths at query time, but Lucene stores them rounded to one byte, so scores
// differ from Lucene's in the last digits.
class Bm25 {
 public:
  // Throws std::invalid_argument unless k1 >= 0 and 0 <= b <= 1 (both finite).
  Bm25(Bm25Params params, double average_doc_length)
      : k1_(params.k1),
        b_(params.b),
        // 0 for an empty index; no term occurs in one, so it is never used.
        inv_average_length_(average_doc_length > 0 ? static_cast<float>(1.0 / average_doc_length)
                                                   : 0.0f) {
    // Written so that NaN fails too: every comparison with NaN is false.
    if (!(std::isfinite(k1_) && k1_ >= 0.0f)) throw std::invalid_argument("BM25 k1 must be >= 0");
    if (!(b_ >= 0.0f && b_ <= 1.0f)) throw std::invalid_argument("BM25 b must be in [0, 1]");
  }

  // Inverse document frequency of a term found in `doc_freq` of `num_docs` documents (needs
  // doc_freq <= num_docs). Lucene's variant: log(1 + (N - df + 0.5) / (df + 0.5)). The textbook
  // Robertson-Sparck Jones idf, log((N - df + 0.5) / (df + 0.5)), turns negative for terms in
  // more than half the documents, so matching one more term could lower a document's score.
  // This one is always positive, and later query optimizations (WAND) rely on that.
  static float idf(std::uint64_t doc_freq, std::uint64_t num_docs) noexcept {
    const auto n = static_cast<double>(num_docs);
    const auto df = static_cast<double>(doc_freq);
    return static_cast<float>(std::log(1.0 + (n - df + 0.5) / (df + 0.5)));
  }

  // One term's contribution to a document's score. Grows with tf but never reaches
  // weight * (k1 + 1): the 10th occurrence of a word says much less than the 1st.
  float term_score(float weight, std::uint32_t tf, std::uint32_t doc_length) const noexcept {
    const auto freq = static_cast<float>(tf);
    const float length_norm =
        k1_ * (1.0f - b_ + b_ * static_cast<float>(doc_length) * inv_average_length_);
    return weight * freq * (k1_ + 1.0f) / (freq + length_norm);
  }

 private:
  float k1_;
  float b_;
  float inv_average_length_;
};

}  // namespace seekr::search
