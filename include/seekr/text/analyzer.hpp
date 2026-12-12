#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace seekr::text {

// Is `term` one of Lucene's 33 English stopwords ("a", "the", "of", ...)? Expects a lowercase term,
// as produced by tokenize().
bool is_stopword(std::string_view term) noexcept;

// The whole text-analysis pipeline: tokenize(), drop stopwords, then porter_stem() each term.
// Documents and queries must both go through this one function so that their terms match:
// "The connected TNF-α receptors" and "connection tnf alpha receptor" both give
// {"connect", "tnf", "alpha", "receptor"}.
std::vector<std::string> analyze(std::string_view text);

// One distinct term of a text and the number of times analyze() produced it.
struct TermCount {
  std::string term;
  std::size_t count;

  friend bool operator==(const TermCount&, const TermCount&) = default;
};

// analyze(text), with each distinct term listed once with its count, sorted by term. This is
// how the index records a document (term frequencies) and how a query weights a repeated word.
// Sorting costs O(n log n) for n terms and needs no hash table per document.
std::vector<TermCount> count_terms(std::string_view text);

}  // namespace seekr::text
