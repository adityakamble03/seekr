#include "seekr/text/unicode.hpp"

#include <gtest/gtest.h>

#include <string>
#include <string_view>

namespace seekr::text {
namespace {

// Asserts that `bytes` starts with a valid encoding of `expected` that is `length` bytes long.
void expect_decodes(std::string_view bytes, char32_t expected, std::size_t length) {
  const Utf8Decode d = decode_utf8(bytes);
  EXPECT_EQ(d.code_point, expected) << "input length " << bytes.size();
  EXPECT_EQ(d.length, length);
}

void expect_malformed(std::string_view bytes) { expect_decodes(bytes, kReplacementChar, 1); }

TEST(DecodeUtf8, DecodesEachSequenceLength) {
  expect_decodes("A", U'A', 1);
  expect_decodes("\xC3\xA9", U'é', 2);
  expect_decodes("\xE2\x82\xAC", U'€', 3);
  expect_decodes("\xF0\x9F\x98\x80", U'\U0001F600', 4);  // 😀
}

TEST(DecodeUtf8, DecodesBoundaryCodePoints) {
  expect_decodes("\x7F", 0x7F, 1);                  // largest 1-byte
  expect_decodes("\xC2\x80", 0x80, 2);              // smallest 2-byte
  expect_decodes("\xDF\xBF", 0x7FF, 2);             // largest 2-byte
  expect_decodes("\xE0\xA0\x80", 0x800, 3);         // smallest 3-byte
  expect_decodes("\xEF\xBF\xBF", 0xFFFF, 3);        // largest 3-byte
  expect_decodes("\xF0\x90\x80\x80", 0x10000, 4);   // smallest 4-byte
  expect_decodes("\xF4\x8F\xBF\xBF", 0x10FFFF, 4);  // largest code point
}

TEST(DecodeUtf8, DecodesOnlyTheFirstCodePoint) { expect_decodes("\xC3\xA9xyz", U'é', 2); }

TEST(DecodeUtf8, RejectsStrayContinuationBytes) {
  expect_malformed("\x80");
  expect_malformed("\xBF");
}

TEST(DecodeUtf8, RejectsBytesThatNeverAppearInUtf8) {
  expect_malformed("\xF8\x88\x80\x80\x80");  // old 5-byte form
  expect_malformed("\xFF");
}

TEST(DecodeUtf8, RejectsTruncatedSequences) {
  expect_malformed("\xC3");
  expect_malformed("\xE2\x82");
  expect_malformed("\xF0\x9F\x98");
}

TEST(DecodeUtf8, RejectsMissingContinuationBytes) {
  expect_malformed(
      "\xC3"
      "A");  // split literal: "\xC3A" would be one hex escape
  expect_malformed(
      "\xE2\x82"
      "A");
}

TEST(DecodeUtf8, RejectsOverlongEncodings) {
  expect_malformed("\xC0\xAF");          // '/' in 2 bytes
  expect_malformed("\xC1\xBF");          // U+007F in 2 bytes
  expect_malformed("\xE0\x80\xAF");      // '/' in 3 bytes
  expect_malformed("\xF0\x80\x80\xAF");  // '/' in 4 bytes
}

TEST(DecodeUtf8, RejectsSurrogates) {
  expect_malformed("\xED\xA0\x80");  // U+D800
  expect_malformed("\xED\xBF\xBF");  // U+DFFF
}

TEST(DecodeUtf8, RejectsCodePointsAboveUnicodeRange) {
  expect_malformed("\xF4\x90\x80\x80");  // U+110000
  expect_malformed("\xF5\x80\x80\x80");
}

TEST(AppendUtf8, RoundTripsEveryCodePoint) {
  std::string bytes;
  for (char32_t cp = 0; cp <= 0x10FFFF; ++cp) {
    if (cp >= 0xD800 && cp <= 0xDFFF) continue;  // surrogates have no encoding
    bytes.clear();
    append_utf8(cp, bytes);
    const Utf8Decode decoded = decode_utf8(bytes);
    ASSERT_EQ(decoded.code_point, cp);
    ASSERT_EQ(decoded.length, bytes.size());
  }
}

TEST(FoldToAscii, FoldsLatinLettersWithDiacritics) {
  EXPECT_EQ(fold_to_ascii(U'é'), "e");
  EXPECT_EQ(fold_to_ascii(U'É'), "e");
  EXPECT_EQ(fold_to_ascii(U'ñ'), "n");
  EXPECT_EQ(fold_to_ascii(U'ç'), "c");
  EXPECT_EQ(fold_to_ascii(U'ø'), "o");
  EXPECT_EQ(fold_to_ascii(U'Ł'), "l");
  EXPECT_EQ(fold_to_ascii(U'ž'), "z");
  EXPECT_EQ(fold_to_ascii(U'ș'), "s");
}

TEST(FoldToAscii, FoldsToMultipleLetters) {
  EXPECT_EQ(fold_to_ascii(U'ß'), "ss");
  EXPECT_EQ(fold_to_ascii(U'Æ'), "ae");
  EXPECT_EQ(fold_to_ascii(U'œ'), "oe");
  EXPECT_EQ(fold_to_ascii(U'þ'), "th");
  EXPECT_EQ(fold_to_ascii(U'Ĳ'), "ij");
}

TEST(FoldToAscii, SpellsOutGreekLetters) {
  EXPECT_EQ(fold_to_ascii(U'α'), "alpha");
  EXPECT_EQ(fold_to_ascii(U'Α'), "alpha");
  EXPECT_EQ(fold_to_ascii(U'κ'), "kappa");
  EXPECT_EQ(fold_to_ascii(U'σ'), "sigma");
  EXPECT_EQ(fold_to_ascii(U'ς'), "sigma");  // final sigma
  EXPECT_EQ(fold_to_ascii(U'Ω'), "omega");
  EXPECT_EQ(fold_to_ascii(U'µ'), "mu");  // micro sign U+00B5, not Greek U+03BC
  EXPECT_EQ(fold_to_ascii(U'ϕ'), "phi");
}

TEST(FoldToAscii, FoldsSuperscriptAndSubscriptDigits) {
  EXPECT_EQ(fold_to_ascii(U'²'), "2");
  EXPECT_EQ(fold_to_ascii(U'⁹'), "9");
  EXPECT_EQ(fold_to_ascii(U'₀'), "0");
  EXPECT_EQ(fold_to_ascii(U'₂'), "2");
}

TEST(FoldToAscii, UnfoldsLigatures) {
  EXPECT_EQ(fold_to_ascii(U'ﬁ'), "fi");
  EXPECT_EQ(fold_to_ascii(U'ﬄ'), "ffl");
}

TEST(FoldToAscii, ReturnsEmptyWhenThereIsNoFolding) {
  EXPECT_EQ(fold_to_ascii(U'a'), "");  // ASCII needs no folding
  EXPECT_EQ(fold_to_ascii(U'×'), "");
  EXPECT_EQ(fold_to_ascii(U'÷'), "");
  EXPECT_EQ(fold_to_ascii(U'€'), "");
  EXPECT_EQ(fold_to_ascii(U'中'), "");
  EXPECT_EQ(fold_to_ascii(0x03A2), "");  // the unassigned gap in the Greek capitals
  EXPECT_EQ(fold_to_ascii(kReplacementChar), "");
}

// The tokenizer relies on this: folding can only ever produce term characters.
TEST(FoldToAscii, EveryFoldingOfEveryCodePointIsLowercaseAsciiAlnum) {
  for (char32_t cp = 0; cp <= 0x10FFFF; ++cp) {
    for (const char c : fold_to_ascii(cp)) {
      ASSERT_TRUE((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'))
          << "U+" << std::hex << static_cast<unsigned>(cp);
    }
  }
}

}  // namespace
}  // namespace seekr::text
