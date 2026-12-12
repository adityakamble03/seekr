#include "seekr/text/tokenizer.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace seekr::text {
namespace {

using Terms = std::vector<std::string>;

TEST(Tokenize, EmptyInputGivesNoTerms) { EXPECT_EQ(tokenize(""), Terms{}); }

TEST(Tokenize, OnlySeparatorsGivesNoTerms) {
  EXPECT_EQ(tokenize(" \t\n,.;:!?()[]-_/\"'"), Terms{});
}

TEST(Tokenize, LowercasesAndSplitsOnNonAlphanumerics) {
  EXPECT_EQ(tokenize("Hello, World! foo-bar_baz/QUX"),
            (Terms{"hello", "world", "foo", "bar", "baz", "qux"}));
}

TEST(Tokenize, KeepsDigitsInsideTerms) {
  EXPECT_EQ(tokenize("COVID-19 in the 2020s, IL6"),
            (Terms{"covid", "19", "in", "the", "2020s", "il6"}));
}

TEST(Tokenize, IgnoresLeadingAndTrailingSeparators) {
  EXPECT_EQ(tokenize("  --abc--  "), Terms{"abc"});
}

TEST(Tokenize, FoldsAccentedLettersInsideWords) {
  EXPECT_EQ(tokenize("Café Ångström naïve Straße"),
            (Terms{"cafe", "angstrom", "naive", "strasse"}));
}

TEST(Tokenize, SpellsOutGreekLetters) {
  EXPECT_EQ(tokenize("TNF-α and NF-κB"), (Terms{"tnf", "alpha", "and", "nf", "kappab"}));
}

TEST(Tokenize, FoldsSubscriptDigits) {
  EXPECT_EQ(tokenize("CO₂ and H₂O"), (Terms{"co2", "and", "h2o"}));
}

TEST(Tokenize, DropsApostrophesInsideWords) {
  EXPECT_EQ(tokenize("don't John's O'Neill"), (Terms{"dont", "johns", "oneill"}));
  EXPECT_EQ(tokenize("don’t l’été"), (Terms{"dont", "lete"}));  // ’ U+2019; folded é counts
}

TEST(Tokenize, ApostropheAtTheEdgeOfAWordSeparates) {
  EXPECT_EQ(tokenize("'quoted' the students' rock 'n' roll"),
            (Terms{"quoted", "the", "students", "rock", "n", "roll"}));
  EXPECT_EQ(tokenize("it''s"), (Terms{"it", "s"}));  // two apostrophes: not inside one word
}

TEST(Tokenize, CharactersWithoutAFoldingSeparate) {
  EXPECT_EQ(tokenize("price€5 中文 x×y"), (Terms{"price", "5", "x", "y"}));
}

TEST(Tokenize, MalformedUtf8Separates) {
  EXPECT_EQ(tokenize("ab\xFF"
                     "cd"),
            (Terms{"ab", "cd"}));
  EXPECT_EQ(tokenize("ab\xC3"), Terms{"ab"});  // truncated sequence at the end
  // An overlong encoding of 'a' must not turn into the letter 'a'.
  EXPECT_EQ(tokenize("x\xC1\xA1y"), (Terms{"x", "y"}));
}

TEST(Tokenize, DropsTermsLongerThanTheLimit) {
  const std::string longest(kMaxTokenLength, 'a');
  const std::string too_long(kMaxTokenLength + 1, 'b');
  EXPECT_EQ(tokenize(longest + " ok " + too_long + " end"), (Terms{longest, "ok", "end"}));
}

// Property test: whatever the input, every term is non-empty, at most kMaxTokenLength long, and
// made only of [a-z0-9]. Inputs mix random bytes with pieces that exercise each code path
// (folding, apostrophes, malformed sequences). Under ASan + UBSan this doubles as a small fuzzer.
TEST(Tokenize, AnyInputGivesOnlyWellFormedTerms) {
  constexpr std::array<std::string_view, 14> kPieces = {
      "a", "Z", "7", " ", "-", "'", "’", "é", "ß", "α", "₂", "\xC3", "\x80", "\xF4\x90\x80\x80",
  };
  std::mt19937 rng(12345);  // fixed seed, so any failure is reproducible
  std::uniform_int_distribution<std::size_t> num_parts(0, 200);
  std::uniform_int_distribution<std::size_t> piece_index(0, kPieces.size() - 1);
  std::uniform_int_distribution<int> random_byte(0, 255);
  std::bernoulli_distribution use_random_byte(0.5);

  for (int iteration = 0; iteration < 10'000; ++iteration) {
    std::string input;
    for (std::size_t part = num_parts(rng); part > 0; --part) {
      if (use_random_byte(rng)) {
        input.push_back(static_cast<char>(random_byte(rng)));
      } else {
        input.append(kPieces[piece_index(rng)]);
      }
    }
    for (const std::string& term : tokenize(input)) {
      ASSERT_FALSE(term.empty());
      ASSERT_LE(term.size(), kMaxTokenLength);
      for (const char c : term) {
        ASSERT_TRUE((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) << "term: " << term;
      }
    }
  }
}

}  // namespace
}  // namespace seekr::text
