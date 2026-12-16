#include "seekr/search/lexical_search.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <ostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "seekr/index/inverted_index.hpp"
#include "seekr/index/segment.hpp"
#include "seekr/search/bm25.hpp"
#include "seekr/search/top_k.hpp"
#include "seekr/text/analyzer.hpp"

namespace seekr::search {

std::string name_of(Algorithm algorithm) {
  switch (algorithm) {
    case Algorithm::kExhaustive:
      return "Exhaustive";
    case Algorithm::kWand:
      return "Wand";
    case Algorithm::kBlockMaxWand:
      return "BlockMaxWand";
  }
  return "?";
}

// GoogleTest finds this by argument-dependent lookup, so it must be in Algorithm's namespace,
// not in the unnamed one below. It prints test parameters by name instead of as raw bytes.
void PrintTo(Algorithm algorithm, std::ostream* out) { *out << name_of(algorithm); }

namespace {

using index::DocId;
using index::InvertedIndex;
using index::Segment;
using Hits = std::vector<SearchHit>;

constexpr std::array<Algorithm, 3> kAlgorithms{Algorithm::kExhaustive, Algorithm::kWand,
                                               Algorithm::kBlockMaxWand};

// Segments holding `docs` in order: the first sizes[0] documents, then the next sizes[1], ...;
// the last segment takes whatever is left.
std::vector<Segment> make_segments(const std::vector<std::string>& docs,
                                   const std::vector<std::size_t>& sizes = {}) {
  std::vector<Segment> segments;
  std::size_t first = 0;
  for (std::size_t s = 0; s <= sizes.size(); ++s) {
    const std::size_t last =
        s < sizes.size() ? std::min(first + sizes[s], docs.size()) : docs.size();
    InvertedIndex index;
    for (std::size_t doc = first; doc < last; ++doc) index.add_document({"id", "", docs[doc]});
    segments.push_back(Segment::from_bytes(build_segment(index)));
    first = last;
  }
  return segments;
}

std::vector<DocId> doc_ids(const Hits& hits) {
  std::vector<DocId> ids;
  for (const SearchHit& hit : hits) ids.push_back(hit.doc);
  return ids;
}

// After analysis: 0 = {cat x3}, 1 = {cat, dog}, 2 = {dog x2, fish}, 3 = {bird}. Average length
// 9 / 4 = 2.25. "cat" and "dog" are each in 2 of 4 documents: idf = log(1 + 2.5 / 2.5) = log 2.
// Every test runs with each algorithm (the test parameter).
class PetsSearch : public testing::TestWithParam<Algorithm> {
 protected:
  Hits run(std::string_view query, SearchOptions options = {}) const {
    options.algorithm = GetParam();
    return search(segments_, query, options);
  }

  const std::vector<Segment> segments_ =
      make_segments({"cat cat cat", "cat dog", "dog dog fish", "bird"});
};

// Names the instances PetsSearch.ScoresWithBm25/Wand and so on.
std::string test_name(const testing::TestParamInfo<Algorithm>& test) { return name_of(test.param); }

INSTANTIATE_TEST_SUITE_P(AllAlgorithms, PetsSearch, testing::ValuesIn(kAlgorithms), test_name);

TEST_P(PetsSearch, ScoresWithBm25) {
  // Defaults k1 = 0.9, b = 0.4.
  //   doc 0: log 2 * 3 * 1.9 / (3 + 0.9 * (0.6 + 0.4 * 3 / 2.25)) = log 2 * 5.7 / 4.02
  //   doc 1: log 2 * 1 * 1.9 / (1 + 0.9 * (0.6 + 0.4 * 2 / 2.25)) = log 2 * 1.9 / 1.86
  const Hits hits = run("cat");
  ASSERT_EQ(doc_ids(hits), (std::vector<DocId>{0, 1}));
  EXPECT_NEAR(hits[0].score, 0.69314718 * 5.7 / 4.02, 1e-5);
  EXPECT_NEAR(hits[1].score, 0.69314718 * 1.9 / 1.86, 1e-5);
}

TEST_P(PetsSearch, OrMatchesDocumentsWithAnyTerm) {
  // Doc 1 has both terms; doc 0 has "cat" three times; doc 2 "dog" twice.
  EXPECT_EQ(doc_ids(run("cat dog")), (std::vector<DocId>{1, 0, 2}));
}

TEST_P(PetsSearch, AndMatchesDocumentsWithEveryTerm) {
  const Hits hits = run("cat dog", {.match = Match::kAll});
  ASSERT_EQ(doc_ids(hits), std::vector<DocId>{1});
  // A document's score doesn't depend on the mode, only which documents match.
  EXPECT_EQ(hits[0], run("cat dog")[0]);
  EXPECT_EQ(run("cat fish", {.match = Match::kAll}), Hits{});
}

TEST_P(PetsSearch, ATermNoDocumentHasIsIgnoredByOrAndEmptiesAnd) {
  EXPECT_EQ(run("cat unicorn"), run("cat"));
  EXPECT_EQ(run("cat unicorn", {.match = Match::kAll}), Hits{});
  EXPECT_EQ(run("unicorn"), Hits{});
}

TEST_P(PetsSearch, AnalyzesTheQueryLikeTheDocuments) { EXPECT_EQ(run("The CATS!"), run("cat")); }

TEST_P(PetsSearch, QueriesWithoutContentWordsMatchNothing) {
  EXPECT_EQ(run(""), Hits{});
  EXPECT_EQ(run("the and of"), Hits{});
  EXPECT_EQ(run("the and of", {.match = Match::kAll}), Hits{});
}

TEST_P(PetsSearch, ARepeatedQueryTermCountsEachTime) {
  const Hits once = run("cat");
  const Hits twice = run("cat cats");
  ASSERT_EQ(doc_ids(twice), doc_ids(once));
  for (std::size_t i = 0; i < once.size(); ++i) EXPECT_EQ(twice[i].score, 2 * once[i].score);
  // Repeating a term doesn't make AND need it twice.
  EXPECT_EQ(doc_ids(run("cat cat", {.match = Match::kAll})), (std::vector<DocId>{0, 1}));
}

TEST_P(PetsSearch, ReturnsAtMostKHits) {
  EXPECT_EQ(doc_ids(run("cat dog", {.k = 2})), (std::vector<DocId>{1, 0}));
  EXPECT_EQ(doc_ids(run("cat dog", {.k = 1})), std::vector<DocId>{1});
  EXPECT_EQ(run("cat dog", {.k = 0}), Hits{});
  EXPECT_EQ(run("cat dog", {.k = 1000}).size(), 3u);
}

TEST_P(PetsSearch, UsesTheGivenBm25Parameters) {
  // With k1 = 0 only presence counts: both "cat" documents score idf = log 2, although one has
  // the term three times. (Up to rounding: idf * 3 / 3 needn't be exactly idf in floats.)
  const Hits hits = run("cat", {.bm25 = {.k1 = 0.0f, .b = 0.5f}});
  ASSERT_EQ(hits.size(), 2u);
  EXPECT_NEAR(hits[0].score, 0.69314718, 1e-6);
  EXPECT_NEAR(hits[1].score, 0.69314718, 1e-6);
  EXPECT_THROW(run("cat", {.bm25 = {.k1 = -1.0f}}), std::invalid_argument);
  EXPECT_THROW(search({}, "cat", {.bm25 = {.b = 2.0f}}), std::invalid_argument);
}

TEST_P(PetsSearch, GivesTheSameResultsHoweverTheIndexIsSplit) {
  // BM25's statistics are over all segments, so scores are identical to the last bit.
  for (const auto& sizes : std::vector<std::vector<std::size_t>>{{1, 1, 1}, {2}, {3}, {0, 4}}) {
    const std::vector<Segment> split =
        make_segments({"cat cat cat", "cat dog", "dog dog fish", "bird"}, sizes);
    for (const std::string_view query : {"cat", "cat dog", "dog fish bird", "fish"}) {
      for (const Match match : {Match::kAny, Match::kAll}) {
        const SearchOptions options{.match = match, .algorithm = GetParam()};
        EXPECT_EQ(search(split, query, options), search(segments_, query, options))
            << query << " with " << split.size() << " segments";
      }
    }
  }
}

TEST(Search, EqualScoresRankByDocId) {
  const std::vector<Segment> segments = make_segments({"tie", "tie", "other", "tie", "tie"});
  for (const Algorithm algorithm : kAlgorithms) {
    EXPECT_EQ(doc_ids(search(segments, "tie", {.k = 3, .algorithm = algorithm})),
              (std::vector<DocId>{0, 1, 3}))
        << name_of(algorithm);
  }
}

TEST(Search, AnEmptyIndexMatchesNothing) {
  const std::vector<Segment> empty = make_segments({});
  for (const Algorithm algorithm : kAlgorithms) {
    EXPECT_EQ(search({}, "cat", {.algorithm = algorithm}), Hits{});
    EXPECT_EQ(search(empty, "cat", {.algorithm = algorithm}), Hits{});
  }
  EXPECT_EQ(search(empty, "cat", {.match = Match::kAll}), Hits{});
}

TEST(Search, AHitThatBeatsTheThresholdByAHairIsKept) {
  // Document 1 is one word shorter than document 0, so it scores higher by about 0.02%, and it
  // is the term's best posting: its bound is its exact score. Bounds must be compared with the
  // threshold without losing that difference, or the WANDs would skip document 1.
  const std::string pad = [] {
    std::string words;
    for (int i = 0; i < 1000; ++i) words += " pad";
    return words;
  }();
  const std::vector<Segment> segments =
      make_segments({"x" + pad + " pad", "x" + pad, "other", "other"});
  for (const Algorithm algorithm : kAlgorithms) {
    EXPECT_EQ(doc_ids(search(segments, "x", {.k = 1, .algorithm = algorithm})),
              std::vector<DocId>{1})
        << name_of(algorithm);
  }
}

TEST(Search, BlockMaxWandResumesRightAfterASkippedBlock) {
  // "z" is only in document 0, a long one: it scores low, but sets the threshold for k = 1. "w"
  // is in documents 1-256, long ones that score lower still, except document 129, which is
  // short and has "w" 8 times: the best hit. Block 0 of "w" (documents 1-128) can't beat the
  // threshold, so Block-Max WAND skips it, and must resume exactly at document 129, the first
  // of block 1. Many documents without "w" or "z" give "w" a high enough idf.
  std::string pad;
  for (int i = 0; i < 100; ++i) pad += " pad";
  std::vector<std::string> docs{"z" + pad};
  for (int doc = 1; doc <= 256; ++doc) docs.push_back(doc == 129 ? "w w w w w w w w" : "w" + pad);
  docs.resize(docs.size() + 5000, "filler");
  const std::vector<Segment> segments = make_segments(docs);
  for (const Algorithm algorithm : kAlgorithms) {
    EXPECT_EQ(doc_ids(search(segments, "w z", {.k = 1, .algorithm = algorithm})),
              std::vector<DocId>{129})
        << name_of(algorithm);
  }
}

TEST(Search, RejectsQueriesWithTooManyDistinctTerms) {
  const std::vector<Segment> segments = make_segments({"w0 w1", "w2"});
  std::string query;
  for (std::size_t i = 0; i < kMaxQueryTerms; ++i) query += " w" + std::to_string(i);
  for (const Algorithm algorithm : kAlgorithms) {
    EXPECT_EQ(search(segments, query, {.algorithm = algorithm}).size(), 2u) << name_of(algorithm);
    // Repeating "w0" adds no distinct term; "extra" is one too many.
    EXPECT_THROW(search(segments, query + " w0 extra", {.algorithm = algorithm}),
                 std::invalid_argument)
        << name_of(algorithm);
  }
}

TEST(Search, AndIntersectsListsOfVeryDifferentLengths) {
  // Document i holds "two" if 2 divides i, "three" if 3 does, and so on, plus "rare" in three
  // documents. Intersections then have known answers, and the long lists make advance() skip
  // blocks.
  std::vector<std::string> docs;
  for (int i = 0; i < 3000; ++i) {
    std::string doc = "filler";
    if (i % 2 == 0) doc += " two";
    if (i % 3 == 0) doc += " three";
    if (i % 7 == 0) doc += " seven";
    if (i == 5 || i == 1556 || i == 2982) doc += " rare";
    docs.push_back(doc);
  }
  const std::vector<Segment> segments = make_segments(docs);
  const SearchOptions all{.k = 10'000, .match = Match::kAll};

  std::vector<DocId> multiples_of_42 = doc_ids(search(segments, "two three seven", all));
  std::ranges::sort(multiples_of_42);
  ASSERT_EQ(multiples_of_42.size(), 72u);  // 0, 42, ..., 2982
  for (std::size_t i = 0; i < multiples_of_42.size(); ++i) {
    EXPECT_EQ(multiples_of_42[i], 42 * i);
  }

  std::vector<DocId> rare_and_even = doc_ids(search(segments, "rare two", all));
  std::ranges::sort(rare_and_even);
  EXPECT_EQ(rare_and_even, (std::vector<DocId>{1556, 2982}));
  EXPECT_EQ(doc_ids(search(segments, "rare two three seven", all)), std::vector<DocId>{2982});
  // A segment without "rare" contributes nothing to an AND with it.
  EXPECT_EQ(doc_ids(search(make_segments(docs, {1000, 1000}), "rare two three seven", all)),
            std::vector<DocId>{2982});
}

// The reference for the randomized tests: scores every document straight from its analyzed
// text, without segments, posting lists or the top-k heap. It sums each document's score in the
// same (sorted term) order as search(), so the two must agree exactly, scores included.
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
    // The same expression as search()'s average, so the same double.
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

// Random segment sizes that split `num_docs` documents into 1-4 segments.
std::vector<std::size_t> random_split(std::mt19937& rng, std::size_t num_docs) {
  std::vector<std::size_t> sizes(std::uniform_int_distribution<std::size_t>(0, 3)(rng));
  for (std::size_t& size : sizes)
    size = std::uniform_int_distribution<std::size_t>(0, num_docs)(rng);
  return sizes;
}

constexpr std::array<Bm25Params, 4> kParams{
    {{}, {.k1 = 1.2f, .b = 0.75f}, {.k1 = 0.0f, .b = 0.0f}, {.k1 = 2.0f, .b = 1.0f}}};

TEST(Search, MatchesBruteForceOnRandomCorpora) {
  // Words drawn with Zipf-like frequencies, so that both common and rare terms occur; "the" is a
  // stopword and "unicorn" appears only in queries.
  constexpr std::array<const char*, 12> kWords{"apple", "banana", "cherry", "grape",
                                               "lemon", "mango",  "olive",  "peach",
                                               "plum",  "melon",  "kiwi",   "the"};
  std::vector<double> weights;
  for (std::size_t i = 0; i < kWords.size(); ++i) {
    weights.push_back(1.0 / static_cast<double>(i + 1));
  }
  std::discrete_distribution<std::size_t> pick_word(weights.begin(), weights.end());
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
    const std::vector<Segment> segments = make_segments(docs, random_split(rng, docs.size()));
    const BruteForceSearch reference(docs);

    for (int round = 0; round < 50; ++round) {
      std::string query = random_text(5);
      if (std::uniform_int_distribution<int>(0, 9)(rng) == 0) query += " unicorn";
      SearchOptions options{
          .k = kKs[std::uniform_int_distribution<std::size_t>(0, kKs.size() - 1)(rng)],
          .match = std::uniform_int_distribution<int>(0, 1)(rng) == 0 ? Match::kAny : Match::kAll,
          .bm25 = kParams[std::uniform_int_distribution<std::size_t>(0, kParams.size() - 1)(rng)],
      };
      const Hits expected = reference.search(query, options);
      for (const Algorithm algorithm : kAlgorithms) {
        options.algorithm = algorithm;
        ASSERT_EQ(search(segments, query, options), expected)
            << "corpus " << corpus << " in " << segments.size() << " segments, query '" << query
            << "', k " << options.k << ", " << (options.match == Match::kAll ? "AND" : "OR") << ", "
            << name_of(algorithm);
      }
    }
  }
}

TEST(Search, WandsMatchExhaustiveSearchOnLargerCorpora) {
  // Thousands of documents, so posting lists span many blocks and the WANDs skip a lot. Some
  // documents repeat a word hundreds of times, which makes block bounds very uneven; k1 = 0
  // makes many scores tie exactly. Exhaustive search is checked against brute force above.
  constexpr std::array<std::size_t, 4> kKs{1, 3, 10, 100};
  std::mt19937 rng(42);
  std::vector<double> weights;
  for (std::size_t i = 0; i < 400; ++i) weights.push_back(1.0 / static_cast<double>(i + 1));
  std::discrete_distribution<std::size_t> pick_word(weights.begin(), weights.end());
  const auto word = [&] { return "w" + std::to_string(pick_word(rng)) + " "; };

  for (int corpus = 0; corpus < 3; ++corpus) {
    std::vector<std::string> docs(4000);
    for (std::string& doc : docs) {
      for (auto n = std::uniform_int_distribution<int>(1, 40)(rng); n > 0; --n) doc += word();
      if (std::uniform_int_distribution<int>(0, 200)(rng) == 0) {
        const std::string repeated = word();
        for (int i = 0; i < 300; ++i) doc += repeated;
      }
    }
    const std::vector<Segment> segments = make_segments(docs, random_split(rng, docs.size()));

    for (int round = 0; round < 150; ++round) {
      std::string query;
      for (auto n = std::uniform_int_distribution<int>(1, 6)(rng); n > 0; --n) query += word();
      SearchOptions options{
          .k = kKs[std::uniform_int_distribution<std::size_t>(0, kKs.size() - 1)(rng)],
          .algorithm = Algorithm::kExhaustive,
          .bm25 = kParams[std::uniform_int_distribution<std::size_t>(0, kParams.size() - 1)(rng)],
      };
      const Hits expected = search(segments, query, options);
      for (const Algorithm algorithm : {Algorithm::kWand, Algorithm::kBlockMaxWand}) {
        options.algorithm = algorithm;
        ASSERT_EQ(search(segments, query, options), expected)
            << "corpus " << corpus << ", query '" << query << "', k " << options.k << ", "
            << name_of(algorithm);
      }
    }
  }
}

}  // namespace
}  // namespace seekr::search
