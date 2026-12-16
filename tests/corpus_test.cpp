#include "seekr/corpus.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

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

TEST(ForEachDocument, ReadsAFileAndReportsWhereAnErrorIs) {
  const std::filesystem::path path = std::filesystem::path(testing::TempDir()) / "corpus.jsonl";
  const auto write = [&](const std::string& contents) {
    std::ofstream(path, std::ios::binary) << contents;
  };
  std::vector<std::string> ids;
  const auto visit = [&](const CorpusDocument& document) {
    if (document.id == "refused") throw std::length_error("too long");
    ids.push_back(document.id);
  };
  const auto error = [&]() -> std::string {
    try {
      for_each_document(path, visit);
    } catch (const std::runtime_error& e) {
      return e.what();
    }
    return "";
  };

  // A blank line, Windows line endings, and no line break at the end.
  write("{\"_id\": \"a\", \"text\": \"\"}\r\n\n{\"_id\": \"b\", \"text\": \"\"}");
  EXPECT_EQ(error(), "");
  EXPECT_EQ(ids, (std::vector<std::string>{"a", "b"}));

  write("{\"_id\": \"a\", \"text\": \"\"}\n\n{\"_id\": \"b\"}\n");
  EXPECT_EQ(error(), path.string() + ":3: missing \"text\"");
  write("{\"_id\": \"refused\", \"text\": \"\"}\n");
  EXPECT_EQ(error(), path.string() + ":1: too long");
  std::filesystem::remove(path);
  EXPECT_EQ(error(), "cannot open " + path.string());
}

TEST(SearchableText, JoinsTitleAndTextWithASpace) {
  EXPECT_EQ(searchable_text({"id", "Coffee", "Brewed daily."}), "Coffee Brewed daily.");
  EXPECT_EQ(searchable_text({"id", "", "Brewed daily."}), "Brewed daily.");
}

}  // namespace
}  // namespace seekr
