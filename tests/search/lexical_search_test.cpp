#include "seekr/search/lexical_search.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "seekr/index/inverted_index.hpp"
#include "seekr/search/bm25.hpp"
#include "seekr/search/top_k.hpp"
#include "seekr/text/analyzer.hpp"

namespace seekr::search {
namespace {

using index::DocId;
using index::InvertedIndex;
using Hits = std::vector<SearchHit>;

InvertedIndex make_index(const std::vector<std::string>& docs) {
  InvertedIndex index;
  for (const std::string& doc : docs) index.add_document("id", doc);
  return index;
}

std::vector<DocId> doc_ids(const Hits& hits) {
  std::vector<DocId> ids;
  for (const SearchHit& hit : hits) ids.push_back(hit.doc);
  return ids;
}

// After analysis: 0 = {cat x3}, 1 = {cat, dog}, 2 = {dog x2, fish}, 3 = {bird}. Average length
// 9 / 4 = 2.25. "cat" and "dog" are each in 2 of 4 documents: idf = log(1 + 2.5 / 2.5) = log 2.
class PetsSearch : public testing::Test {
 protected:
  const InvertedIndex index_ = make_index({"cat cat cat", "cat dog", "dog dog fish", "bird"});
};

TEST_F(PetsSearch, ScoresWithBm25) {
  // Defaults k1 = 0.9, b = 0.4.
  //   doc 0: log 2 * 3 * 1.9 / (3 + 0.9 * (0.6 + 0.4 * 3 / 2.25)) = log 2 * 5.7 / 4.02
  //   doc 1: log 2 * 1 * 1.9 / (1 + 0.9 * (0.6 + 0.4 * 2 / 2.25)) = log 2 * 1.9 / 1.86
  const Hits hits = search(index_, "cat");
  ASSERT_EQ(doc_ids(hits), (std::vector<DocId>{0, 1}));
  EXPECT_NEAR(hits[0].score, 0.69314718 * 5.7 / 4.02, 1e-5);
  EXPECT_NEAR(hits[1].score, 0.69314718 * 1.9 / 1.86, 1e-5);
}

TEST_F(PetsSearch, OrMatchesDocumentsWithAnyTerm) {
  // Doc 1 has both terms; doc 0 has "cat" three times; doc 2 "dog" twice.
  EXPECT_EQ(doc_ids(search(index_, "cat dog")), (std::vector<DocId>{1, 0, 2}));
}

TEST_F(PetsSearch, AndMatchesDocumentsWithEveryTerm) {
  const Hits hits = search(index_, "cat dog", {.match = Match::kAll});
  ASSERT_EQ(doc_ids(hits), std::vector<DocId>{1});
  // A document's score doesn't depend on the mode, only which documents match.
  EXPECT_EQ(hits[0], search(index_, "cat dog")[0]);
  EXPECT_EQ(search(index_, "cat fish", {.match = Match::kAll}), Hits{});
}

TEST_F(PetsSearch, ATermNoDocumentHasIsIgnoredByOrAndEmptiesAnd) {
  EXPECT_EQ(search(index_, "cat unicorn"), search(index_, "cat"));
  EXPECT_EQ(search(index_, "cat unicorn", {.match = Match::kAll}), Hits{});
  EXPECT_EQ(search(index_, "unicorn"), Hits{});
}

TEST_F(PetsSearch, AnalyzesTheQueryLikeTheDocuments) {
  EXPECT_EQ(search(index_, "The CATS!"), search(index_, "cat"));
}

TEST_F(PetsSearch, QueriesWithoutContentWordsMatchNothing) {
  EXPECT_EQ(search(index_, ""), Hits{});
  EXPECT_EQ(search(index_, "the and of"), Hits{});
  EXPECT_EQ(search(index_, "the and of", {.match = Match::kAll}), Hits{});
}

TEST_F(PetsSearch, ARepeatedQueryTermCountsEachTime) {
  const Hits once = search(index_, "cat");
  const Hits twice = search(index_, "cat cats");
  ASSERT_EQ(doc_ids(twice), doc_ids(once));
  for (std::size_t i = 0; i < once.size(); ++i) EXPECT_EQ(twice[i].score, 2 * once[i].score);
  // Repeating a term doesn't make AND need it twice.
  EXPECT_EQ(doc_ids(search(index_, "cat cat", {.match = Match::kAll})), (std::vector<DocId>{0, 1}));
}

TEST_F(PetsSearch, ReturnsAtMostKHits) {
  EXPECT_EQ(doc_ids(search(index_, "cat dog", {.k = 2})), (std::vector<DocId>{1, 0}));
  EXPECT_EQ(search(index_, "cat dog", {.k = 0}), Hits{});
  EXPECT_EQ(search(index_, "cat dog", {.k = 1000}).size(), 3u);
}

TEST_F(PetsSearch, UsesTheGivenBm25Parameters) {
  // With k1 = 0 only presence counts: both "cat" documents score idf = log 2, although one has
  // the term three times. (Up to rounding: idf * 3 / 3 needn't be exactly idf in floats.)
  const Hits hits = search(index_, "cat", {.bm25 = {.k1 = 0.0f, .b = 0.5f}});
  ASSERT_EQ(hits.size(), 2u);
  EXPECT_NEAR(hits[0].score, 0.69314718, 1e-6);
  EXPECT_NEAR(hits[1].score, 0.69314718, 1e-6);
  EXPECT_THROW(search(index_, "cat", {.bm25 = {.k1 = -1.0f}}), std::invalid_argument);
  EXPECT_THROW(search(InvertedIndex{}, "cat", {.bm25 = {.b = 2.0f}}), std::invalid_argument);
}

TEST(Search, EqualScoresRankByDocId) {
  const InvertedIndex index = make_index({"tie", "tie", "other", "tie", "tie"});
  EXPECT_EQ(doc_ids(search(index, "tie", {.k = 3})), (std::vector<DocId>{0, 1, 3}));
}

TEST(Search, AnEmptyIndexMatchesNothing) {
  EXPECT_EQ(search(InvertedIndex{}, "cat"), Hits{});
  EXPECT_EQ(search(InvertedIndex{}, "cat", {.match = Match::kAll}), Hits{});
}

TEST(Search, AndIntersectsListsOfVeryDifferentLengths) {
  // Document i holds "two" if 2 divides i, "three" if 3 does, and so on, plus "rare" in three
  // documents. Intersections then have known answers, and the long lists make advance() gallop.
  std::vector<std::string> docs;
  for (int i = 0; i < 3000; ++i) {
    std::string doc = "filler";
    if (i % 2 == 0) doc += " two";
    if (i % 3 == 0) doc += " three";
    if (i % 7 == 0) doc += " seven";
    if (i == 5 || i == 1556 || i == 2982) doc += " rare";
    docs.push_back(doc);
  }
  const InvertedIndex index = make_index(docs);
  const SearchOptions all{.k = 10'000, .match = Match::kAll};

  std::vector<DocId> multiples_of_42 = doc_ids(search(index, "two three seven", all));
  std::ranges::sort(multiples_of_42);
  ASSERT_EQ(multiples_of_42.size(), 72u);  // 0, 42, ..., 2982
  for (std::size_t i = 0; i < multiples_of_42.size(); ++i) {
    EXPECT_EQ(multiples_of_42[i], 42 * i);
  }

  std::vector<DocId> rare_and_even = doc_ids(search(index, "rare two", all));
  std::ranges::sort(rare_and_even);
  EXPECT_EQ(rare_and_even, (std::vector<DocId>{1556, 2982}));
  EXPECT_EQ(doc_ids(search(index, "rare two three seven", all)), std::vector<DocId>{2982});
}

// The reference for the randomized test below: scores every document straight from its analyzed
// text, without the inverted index, posting lists or top-k heap. It sums each document's score
// in the same (sorted term) order as search(), so the two must agree exactly, scores included.
class BruteForceSearch {
 public:
  explicit BruteForceSearch(const std::vector<std::string>& docs) {
    std::uint64_t total_length = 0;
    for (const std::string& text : docs) {
      Doc doc{text::count_terms(text), 0};
      for (const text::TermCount& term : doc.terms) {
        doc.length += static_cast<std::uint32_t>(term.count);
      }
      total_length += doc.length;
      docs_.push_back(std::move(doc));
    }
    // The same expression as InvertedIndex::average_doc_length(), so the same double.
    if (!docs.empty()) {
      average_length_ = static_cast<double>(total_length) / static_cast<double>(docs.size());
    }
  }

  Hits search(std::string_view query, const SearchOptions& options) const {
    const Bm25 bm25(options.bm25, average_length_);
    const std::vector<text::TermCount> query_terms = text::count_terms(query);
    std::vector<std::size_t> doc_freqs(query_terms.size(), 0);
    for (const Doc& doc : docs_) {
      for (std::size_t q = 0; q < query_terms.size(); ++q) {
        if (term_freq(doc, query_terms[q].term) > 0) ++doc_freqs[q];
      }
    }

    Hits hits;
    for (std::size_t d = 0; d < docs_.size(); ++d) {
      float score = 0.0f;
      std::size_t matched = 0;
      for (std::size_t q = 0; q < query_terms.size(); ++q) {
        const std::uint32_t tf = term_freq(docs_[d], query_terms[q].term);
        if (tf == 0) continue;
        const float weight =
            static_cast<float>(query_terms[q].count) * Bm25::idf(doc_freqs[q], docs_.size());
        score += bm25.term_score(weight, tf, docs_[d].length);
        ++matched;
      }
      if (matched == 0) continue;
      if (options.match == Match::kAll && matched < query_terms.size()) continue;
      hits.push_back({static_cast<DocId>(d), score});
    }
    std::ranges::sort(hits, ranks_before);
    if (hits.size() > options.k) hits.resize(options.k);
    return hits;
  }

 private:
  struct Doc {
    std::vector<text::TermCount> terms;
    std::uint32_t length;
  };

  static std::uint32_t term_freq(const Doc& doc, const std::string& term) {
    const auto it = std::ranges::find(doc.terms, term, &text::TermCount::term);
    return it == doc.terms.end() ? 0 : static_cast<std::uint32_t>(it->count);
  }

  std::vector<Doc> docs_;
  double average_length_ = 0.0;
};

TEST(Search, MatchesBruteForceOnRandomCorpora) {
  // Words drawn with Zipf-like frequencies, so that both common and rare terms occur; "the" is a
  // stopword and "unicorn" appears only in queries.
  constexpr std::array<const char*, 12> kWords{"apple", "banana", "cherry", "grape",
                                               "lemon", "mango",  "olive",  "peach",
                                               "plum",  "melon",  "kiwi",   "the"};
  std::vector<double> weights;
  for (std::size_t i = 0; i < kWords.size(); ++i)
    weights.push_back(1.0 / static_cast<double>(i + 1));
  std::discrete_distribution<std::size_t> pick_word(weights.begin(), weights.end());
  constexpr std::array<Bm25Params, 4> kParams{
      {{}, {.k1 = 1.2f, .b = 0.75f}, {.k1 = 0.0f, .b = 0.0f}, {.k1 = 2.0f, .b = 1.0f}}};
  constexpr std::array<std::size_t, 5> kKs{1, 2, 5, 10, 1000};

  std::mt19937 rng(7);
  const auto random_text = [&](std::size_t max_words) {
    std::string text;
    const auto num_words = std::uniform_int_distribution<std::size_t>(0, max_words)(rng);
    for (std::size_t i = 0; i < num_words; ++i) {
      text += kWords[pick_word(rng)];
      text += ' ';
    }
    return text;
  };

  for (int corpus = 0; corpus < 20; ++corpus) {
    std::vector<std::string> docs(std::uniform_int_distribution<std::size_t>(1, 150)(rng));
    for (std::string& doc : docs) doc = random_text(25);
    const InvertedIndex index = make_index(docs);
    const BruteForceSearch reference(docs);

    for (int round = 0; round < 50; ++round) {
      std::string query = random_text(5);
      if (std::uniform_int_distribution<int>(0, 9)(rng) == 0) query += " unicorn";
      const SearchOptions options{
          .k = kKs[std::uniform_int_distribution<std::size_t>(0, kKs.size() - 1)(rng)],
          .match = std::uniform_int_distribution<int>(0, 1)(rng) == 0 ? Match::kAny : Match::kAll,
          .bm25 = kParams[std::uniform_int_distribution<std::size_t>(0, kParams.size() - 1)(rng)],
      };
      ASSERT_EQ(search(index, query, options), reference.search(query, options))
          << "corpus " << corpus << ", query '" << query << "', k " << options.k << ", "
          << (options.match == Match::kAll ? "AND" : "OR");
    }
  }
}

}  // namespace
}  // namespace seekr::search
