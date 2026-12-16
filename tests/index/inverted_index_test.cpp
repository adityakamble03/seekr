#include "seekr/index/inverted_index.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

namespace seekr::index {
namespace {

using Docs = std::vector<DocId>;
using Freqs = std::vector<std::uint32_t>;

// Four documents. After analysis: 0 = {cat, dog, cat}, 1 = {dog, bird}, 2 = {},
// 3 = {bird, bird, bird}.
InvertedIndex make_pets_index() {
  InvertedIndex index;
  index.add_document({"d0", "", "The cats and the dogs. A cat!"});
  index.add_document({"d1", "", "Dogs and birds"});
  index.add_document({"d2", "", ""});
  index.add_document({"d3", "", "Birds, birds, birds"});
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
  EXPECT_EQ(index.add_document({"first", "", "one"}), 0u);
  EXPECT_EQ(index.add_document({"second", "a title", "two"}), 1u);
  EXPECT_EQ(index.num_docs(), 2u);
  EXPECT_EQ(index.document(0).id, "first");
  EXPECT_EQ(index.document(1).id, "second");
  EXPECT_EQ(index.document(1).title, "a title");
  EXPECT_EQ(index.document(1).text, "two");
  EXPECT_NE(index.postings("titl"), nullptr);  // the title is searchable too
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

}  // namespace
}  // namespace seekr::index
