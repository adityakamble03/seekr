#include "seekr/dense/bert_tokenizer.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "seekr/text/unicode.hpp"

namespace seekr::dense {
namespace {

// Ids are positions: [PAD] is 0, [UNK] 1, [CLS] 2, [SEP] 3, "un" 4, ...
const std::vector<std::string> kVocabulary = {
    "[PAD]", "[UNK]", "[CLS]", "[SEP]", "un", "##aff", "##able", "una", "##ffa",
    "##ble", "cafe",  "##s",   ",",     ".",  "tnf",   "-",      "α",   "東",
    "京",    "a",     "##a",   "'",     "t",  "don",   "hello"};

BertTokenizer tokenizer() {
  std::stringstream vocabulary;
  for (const std::string& token : kVocabulary) vocabulary << token << '\n';
  return BertTokenizer(vocabulary);
}

// The tokens of `text`, without [CLS] and [SEP], which are checked here.
std::vector<std::string> tokens(std::string_view text, std::size_t max_tokens = 256) {
  std::vector<std::string> result;
  for (const std::int64_t id : tokenizer().encode(text, max_tokens)) {
    result.push_back(kVocabulary.at(static_cast<std::size_t>(id)));
  }
  EXPECT_GE(result.size(), 2u);
  EXPECT_EQ(result.front(), "[CLS]");
  EXPECT_EQ(result.back(), "[SEP]");
  return {result.begin() + 1, result.end() - 1};
}

using Tokens = std::vector<std::string>;

TEST(BertTokenizer, TakesTheLongestPieceEachTime) {
  // "una" wins over "un", although "un ##aff ##able" would be possible as well.
  EXPECT_EQ(tokens("unaffable"), (Tokens{"una", "##ffa", "##ble"}));
  EXPECT_EQ(tokens("cafes"), (Tokens{"cafe", "##s"}));
}

TEST(BertTokenizer, AWordThatCannotBeSplitIsUnknownAsAWhole) {
  EXPECT_EQ(tokens("cafex cafe"), (Tokens{"[UNK]", "cafe"}));
  EXPECT_EQ(tokens("s"), (Tokens{"[UNK]"}));  // only "##s" is in the vocabulary
}

TEST(BertTokenizer, SplitsAtSpacesAndPunctuation) {
  EXPECT_EQ(tokens("  hello,hello.\tcafe\n"), (Tokens{"hello", ",", "hello", ".", "cafe"}));
  EXPECT_EQ(tokens("don't"), (Tokens{"don", "'", "t"}));
  EXPECT_EQ(tokens("TNF-α"), (Tokens{"tnf", "-", "α"}));
  EXPECT_EQ(tokens("TNF-Α"), (Tokens{"tnf", "-", "α"}));  // a capital alpha
  EXPECT_EQ(tokens(""), Tokens{});
  EXPECT_EQ(tokens(" \n"), Tokens{});
}

TEST(BertTokenizer, NormalizesText) {
  EXPECT_EQ(tokens("CAFÉ"), Tokens{"cafe"});
  EXPECT_EQ(tokens("cafe\u0301"), Tokens{"cafe"});                  // e + combining accent
  EXPECT_EQ(tokens("ca\u00ADfe\u200B"), Tokens{"cafe"});            // soft hyphen, zero-width space
  EXPECT_EQ(tokens("hello\u00A0cafe"), (Tokens{"hello", "cafe"}));  // no-break space
  EXPECT_EQ(tokens("東京"), (Tokens{"東", "京"}));                  // ideographs are words
  EXPECT_EQ(tokens("caf\xFF"
                   "e"),
            Tokens{"cafe"});  // invalid UTF-8
}

TEST(BertTokenizer, CutsLongTexts) {
  EXPECT_EQ(tokens("hello hello hello hello", 5), (Tokens{"hello", "hello", "hello"}));
  EXPECT_EQ(tokens("hello unaffable", 5), (Tokens{"hello", "una", "##ffa"}));  // inside a word
  EXPECT_EQ(tokens("hello", 2), Tokens{});
}

TEST(BertTokenizer, WordsOver100CharactersAreUnknown) {
  EXPECT_EQ(tokens(std::string(100, 'a')).size(), 100u);
  EXPECT_EQ(tokens(std::string(101, 'a')), Tokens{"[UNK]"});
}

TEST(BertTokenizer, NeedsTheSpecialTokens) {
  std::stringstream vocabulary("[UNK]\n[CLS]\nhello\n");
  EXPECT_THROW(BertTokenizer{vocabulary}, std::runtime_error);
  EXPECT_THROW(BertTokenizer::open("/no/such/file"), std::runtime_error);
}

// Compares every Unicode code point with the reference implementation, through a checksum that
// scripts/gen_bert_unicode.py computed the same way from its output.
TEST(BertTokenizer, HandlesEveryCodePointAsTheReferenceDoes) {
  std::uint64_t checksum = 0xCBF29CE484222325u;
  std::u32string normalized;
  std::string bytes;
  for (char32_t cp = 0; cp <= 0x10FFFF; ++cp) {
    if (cp >= 0xD800 && cp <= 0xDFFF) continue;
    normalized.clear();
    bytes.clear();
    append_bert_normalized(cp, normalized);
    for (const char32_t c : normalized) text::append_utf8(c, bytes);
    bytes.push_back(is_bert_punctuation(cp) ? 'P' : '-');
    for (const char byte : bytes) {
      checksum = (checksum ^ static_cast<unsigned char>(byte)) * 0x100000001B3u;
    }
  }
  EXPECT_EQ(checksum, 0x5434C81488C7F3F1u);
}

}  // namespace
}  // namespace seekr::dense
