#include "seekr/index/inverted_index.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace seekr::index {
namespace {

using Docs = std::vector<DocId>;
using Freqs = std::vector<std::uint32_t>;

// Four documents. After analysis: 0 = {cat, dog, cat}, 1 = {dog, bird}, 2 = {},
// 3 = {bird, bird, bird}.
InvertedIndex make_pets_index() {
  InvertedIndex index;
  index.add_document("d0", "The cats and the dogs. A cat!");
  index.add_document("d1", "Dogs and birds");
  index.add_document("d2", "");
  index.add_document("d3", "Birds, birds, birds");
  return index;
}

TEST(InvertedIndex, StartsEmpty) {
  const InvertedIndex index;
  EXPECT_EQ(index.num_docs(), 0u);
  EXPECT_EQ(index.num_terms(), 0u);
  EXPECT_EQ(index.total_length(), 0u);
  EXPECT_EQ(index.average_doc_length(), 0.0);
  EXPECT_EQ(index.postings("cat"), nullptr);
}

TEST(InvertedIndex, NumbersDocumentsInTheOrderTheyAreAdded) {
  InvertedIndex index;
  EXPECT_EQ(index.add_document("first", "one"), 0u);
  EXPECT_EQ(index.add_document("second", "two"), 1u);
  EXPECT_EQ(index.num_docs(), 2u);
  EXPECT_EQ(index.external_id(0), "first");
  EXPECT_EQ(index.external_id(1), "second");
}

TEST(InvertedIndex, RecordsWhichDocumentsHoldEachTermAndHowOften) {
  const InvertedIndex index = make_pets_index();
  EXPECT_EQ(index.num_terms(), 3u);

  const PostingList* cat = index.postings("cat");
  ASSERT_NE(cat, nullptr);
  EXPECT_EQ(cat->docs, Docs{0});
  EXPECT_EQ(cat->freqs, Freqs{2});

  const PostingList* dog = index.postings("dog");
  ASSERT_NE(dog, nullptr);
  EXPECT_EQ(dog->docs, (Docs{0, 1}));
  EXPECT_EQ(dog->freqs, (Freqs{1, 1}));

  const PostingList* bird = index.postings("bird");
  ASSERT_NE(bird, nullptr);
  EXPECT_EQ(bird->docs, (Docs{1, 3}));
  EXPECT_EQ(bird->freqs, (Freqs{1, 3}));
}

TEST(InvertedIndex, StoresAnalyzedTermsOnly) {
  const InvertedIndex index = make_pets_index();
  EXPECT_EQ(index.postings("cats"), nullptr);  // lookups take analyzed terms
  EXPECT_EQ(index.postings("Cat"), nullptr);
  EXPECT_EQ(index.postings("the"), nullptr);  // stopwords are never indexed
  EXPECT_EQ(index.postings("and"), nullptr);
}

TEST(InvertedIndex, DocumentLengthCountsTermsAfterStopwordRemoval) {
  const InvertedIndex index = make_pets_index();
  EXPECT_EQ(index.doc_length(0), 3u);
  EXPECT_EQ(index.doc_length(1), 2u);
  EXPECT_EQ(index.doc_length(2), 0u);  // an empty document is still a document
  EXPECT_EQ(index.doc_length(3), 3u);
  EXPECT_EQ(index.total_length(), 8u);
  EXPECT_EQ(index.average_doc_length(), 2.0);
}

TEST(InvertedIndexFromParts, RebuildsTheSameIndex) {
  const InvertedIndex original = make_pets_index();
  const InvertedIndex rebuilt =
      InvertedIndex::from_parts({"d0", "d1", "d2", "d3"}, original.dictionary());
  EXPECT_EQ(rebuilt.num_docs(), 4u);
  EXPECT_EQ(rebuilt.dictionary(), original.dictionary());
  for (DocId doc = 0; doc < 4; ++doc) {
    EXPECT_EQ(rebuilt.external_id(doc), original.external_id(doc));
    EXPECT_EQ(rebuilt.doc_length(doc), original.doc_length(doc)) << doc;
  }
  EXPECT_EQ(rebuilt.total_length(), original.total_length());
}

TEST(InvertedIndexFromParts, AcceptsDocumentsWithoutTerms) {
  const InvertedIndex index = InvertedIndex::from_parts({"a", "b"}, {});
  EXPECT_EQ(index.num_docs(), 2u);
  EXPECT_EQ(index.doc_length(1), 0u);
}

TEST(InvertedIndexFromParts, RejectsInvalidPostingLists) {
  const std::vector<std::string> ids{"a", "b", "c"};
  const auto expect_rejected = [&ids](std::string term, PostingList list) {
    TermDictionary postings;
    postings.emplace(std::move(term), std::move(list));
    EXPECT_THROW(InvertedIndex::from_parts(ids, std::move(postings)), std::invalid_argument);
  };
  expect_rejected("cat", {});                // no postings
  expect_rejected("cat", {{0, 1}, {1}});     // more ids than frequencies
  expect_rejected("cat", {{3}, {1}});        // no document 3
  expect_rejected("cat", {{1, 0}, {1, 1}});  // out of order
  expect_rejected("cat", {{1, 1}, {1, 1}});  // repeated document
  expect_rejected("cat", {{0, 2}, {1, 0}});  // zero frequency
  expect_rejected("", {{0}, {1}});           // empty term

  TermDictionary valid;
  valid.emplace("cat", PostingList{{0, 2}, {1, 4}});
  EXPECT_NO_THROW(InvertedIndex::from_parts(ids, std::move(valid)));
}

TEST(InvertedIndexFromParts, RejectsDocumentsLongerThan32BitLengths) {
  // Each list alone is valid, but together they make document 0 longer than 2^32 - 1 terms.
  TermDictionary postings;
  postings.emplace("cat", PostingList{{0}, {3'000'000'000u}});
  postings.emplace("dog", PostingList{{0}, {3'000'000'000u}});
  EXPECT_THROW(InvertedIndex::from_parts({"a"}, std::move(postings)), std::invalid_argument);
}

}  // namespace
}  // namespace seekr::index
