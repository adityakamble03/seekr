#include "seekr/text/analyzer.hpp"

#include <gtest/gtest.h>

#include <string>
#include <vector>

namespace seekr::text {
namespace {

using Terms = std::vector<std::string>;

TEST(IsStopword, RecognisesAllOfLucenesEnglishStopwords) {
  for (const char* word :
       {"a",   "an",    "and",  "are",   "as",    "at",   "be",   "but", "by",  "for",  "if",
        "in",  "into",  "is",   "it",    "no",    "not",  "of",   "on",  "or",  "such", "that",
        "the", "their", "then", "there", "these", "they", "this", "to",  "was", "will", "with"}) {
    EXPECT_TRUE(is_stopword(word)) << word;
  }
}

TEST(IsStopword, RejectsOtherWords) {
  for (const char* word : {"", "vitamin", "were", "d", "t", "s", "these1", "th", "withs"}) {
    EXPECT_FALSE(is_stopword(word)) << word;
  }
  EXPECT_FALSE(is_stopword("The"));  // expects lowercase input, as tokenize() produces
}

TEST(Analyze, TokenizesRemovesStopwordsAndStems) {
  EXPECT_EQ(analyze("The Café's TNF-α levels were rising"),
            (Terms{"cafe", "tnf", "alpha", "level", "were", "rise"}));
}

TEST(Analyze, DocumentAndQueryWordingsMeetOnTheSameTerms) {
  const Terms expected{"connect", "tnf", "alpha", "receptor"};
  EXPECT_EQ(analyze("The connected TNF-α receptors"), expected);
  EXPECT_EQ(analyze("connection tnf alpha receptor"), expected);
  EXPECT_EQ(analyze("Connecting TNF-alpha RECEPTORS"), expected);
}

TEST(Analyze, RemovesStopwordsBeforeStemming) {
  // Stemmed first, "this" would become "thi" and slip past the stopword list.
  EXPECT_EQ(analyze("this"), Terms{});
}

TEST(Analyze, InputWithNoContentWordsGivesNoTerms) {
  EXPECT_EQ(analyze(""), Terms{});
  EXPECT_EQ(analyze("To be, or not to be: that is the..."), Terms{});
}

TEST(CountTerms, ListsEachAnalyzedTermOnceWithItsCountSortedByTerm) {
  EXPECT_EQ(count_terms("Dogs and cats, the cat and a bird. DOG!"),
            (std::vector<TermCount>{{"bird", 1}, {"cat", 2}, {"dog", 2}}));
}

TEST(CountTerms, InputWithNoContentWordsGivesNoCounts) {
  EXPECT_EQ(count_terms(""), std::vector<TermCount>{});
  EXPECT_EQ(count_terms("the and of"), std::vector<TermCount>{});
}

}  // namespace
}  // namespace seekr::text
