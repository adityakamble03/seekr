#include "seekr/corpus.hpp"

#include <gtest/gtest.h>

#include <stdexcept>

namespace seekr {
namespace {

TEST(ParseCorpusLine, ReadsABeirDocument) {
  const CorpusDocument document = parse_corpus_line(
      R"({"_id": "4983", "title": "Microstructural development", "text": "Alterations of the )"
      R"(architecture of cerebral white matter.", "metadata": {}})");
  EXPECT_EQ(document.id, "4983");
  EXPECT_EQ(document.title, "Microstructural development");
  EXPECT_EQ(document.text, "Alterations of the architecture of cerebral white matter.");
}

TEST(ParseCorpusLine, TitleMayBeEmptyNullOrMissing) {
  EXPECT_EQ(parse_corpus_line(R"({"_id": "a", "title": "", "text": "t"})").title, "");
  EXPECT_EQ(parse_corpus_line(R"({"_id": "a", "title": null, "text": "t"})").title, "");
  EXPECT_EQ(parse_corpus_line(R"({"_id": "a", "text": "t"})").title, "");
}

TEST(ParseCorpusLine, DecodesJsonEscapesToUtf8) {
  EXPECT_EQ(parse_corpus_line(R"({"_id": "a", "text": "caf\u00e9 \"quoted\"\nline"})").text,
            "caf\xC3\xA9 \"quoted\"\nline");
}

TEST(ParseCorpusLine, RejectsMalformedLines) {
  for (const char* line : {
           "",                                          // not JSON
           "{\"_id\": \"a\", \"text\": ",               // truncated
           R"(["a", "text"])",                          // not an object
           R"({"text": "t"})",                          // no id
           R"({"_id": 4983, "text": "t"})",             // id not a string
           R"({"_id": "", "text": "t"})",               // empty id
           R"({"_id": "a"})",                           // no text
           R"({"_id": "a", "text": ["t"]})",            // text not a string
           R"({"_id": "a", "title": 1, "text": "t"})",  // title not a string
           "{\"_id\": \"a\", \"text\": \"\xFF\"}",      // invalid UTF-8
       }) {
    EXPECT_THROW(parse_corpus_line(line), std::runtime_error) << line;
  }
}

TEST(SearchableText, JoinsTitleAndTextWithASpace) {
  EXPECT_EQ(searchable_text({"id", "Coffee", "Brewed daily."}), "Coffee Brewed daily.");
  EXPECT_EQ(searchable_text({"id", "", "Brewed daily."}), "Brewed daily.");
}

}  // namespace
}  // namespace seekr
