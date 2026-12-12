#include "seekr/text/analyzer.hpp"

#include <algorithm>
#include <array>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "seekr/text/porter_stemmer.hpp"
#include "seekr/text/tokenizer.hpp"

namespace seekr::text {
namespace {

// Lucene's default English stopword set (EnglishAnalyzer.ENGLISH_STOP_WORDS_SET). The list is
// short on purpose: BM25's IDF already gives very common words almost no weight, and longer
// lists delete real query terms (NLTK's list contains "d" and "t", as in "vitamin D" and
// "T cell"). Matching Lucene also makes our BM25 comparable with published baselines.
// Sorted, for binary search.
constexpr auto kStopwords = std::to_array<std::string_view>({
    "a",   "an",    "and",  "are",   "as",    "at",   "be",   "but", "by",  "for",  "if",
    "in",  "into",  "is",   "it",    "no",    "not",  "of",   "on",  "or",  "such", "that",
    "the", "their", "then", "there", "these", "they", "this", "to",  "was", "will", "with",
});
static_assert(std::ranges::is_sorted(kStopwords), "is_stopword() binary-searches kStopwords");

}  // namespace

bool is_stopword(std::string_view term) noexcept {
  return std::ranges::binary_search(kStopwords, term);
}

std::vector<std::string> analyze(std::string_view text) {
  std::vector<std::string> terms = tokenize(text);
  // Stopwords are removed before stemming, as Lucene does: the list holds surface forms like
  // "this", which the stemmer would turn into "thi".
  std::erase_if(terms, [](const std::string& term) { return is_stopword(term); });
  for (std::string& term : terms) term = porter_stem(std::move(term));
  return terms;
}

std::vector<TermCount> count_terms(std::string_view text) {
  std::vector<std::string> terms = analyze(text);
  std::ranges::sort(terms);
  // After sorting, equal terms sit next to each other: each run of them becomes one TermCount.
  std::vector<TermCount> counts;
  for (auto run = terms.begin(); run != terms.end();) {
    const auto run_end = std::upper_bound(run, terms.end(), *run);
    counts.push_back({std::move(*run), static_cast<std::size_t>(run_end - run)});
    run = run_end;
  }
  return counts;
}

}  // namespace seekr::text
