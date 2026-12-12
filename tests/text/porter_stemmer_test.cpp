#include "seekr/text/porter_stemmer.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace seekr::text {
namespace {

using Cases = std::vector<std::pair<std::string, std::string>>;  // {word, expected stem}

void expect_stems(const Cases& cases) {
  for (const auto& [word, stem] : cases) EXPECT_EQ(porter_stem(word), stem) << "word: " << word;
}

// Every expected stem below is taken from the official vocabulary (tests/data/porter), so these
// tests are a readable, rule-by-rule subset of MatchesOfficialVocabulary.

TEST(PorterStem, LeavesWordsOfTwoLettersOrFewerUnchanged) {
  // Departure 1. The paper alone would strip the s of "as" and "is".
  expect_stems({{"", ""}, {"a", "a"}, {"as", "as"}, {"is", "is"}, {"by", "by"}});
}

TEST(PorterStem, Step1aRemovesPlurals) {
  expect_stems(
      {{"trespasses", "trespass"}, {"fantasies", "fantasi"}, {"ties", "ti"}, {"cats", "cat"}});
}

TEST(PorterStem, Step1bRemovesEdAndIng) {
  expect_stems({{"feed", "feed"},        // -eed needs m > 0
                {"agreed", "agre"},      // -eed -> -ee, then step 5a drops the e
                {"coated", "coat"},      // -ed
                {"troubled", "troubl"},  // -bl(ed) -> -ble, then step 5a drops the e
                {"mopping", "mop"},      // double consonant undoubled
                {"falling", "fall"},     // ... except l, s and z
                {"hissing", "hiss"},
                {"sing", "sing"}});  // no vowel before -ing: not a suffix
}

TEST(PorterStem, Step1cTurnsYIntoI) {
  expect_stems({{"happy", "happi"}, {"sky", "sky"}});  // sky: no vowel before the y
}

TEST(PorterStem, CountsYAfterAConsonantAsAVowel) {
  // -ing is only removed if the stem has a vowel. The y in "cry" follows a consonant, so it is a
  // vowel and "crying" loses its -ing. (Treating y as always a consonant broke these.)
  expect_stems({{"crying", "cry"}, {"flying", "fly"}, {"dying", "dy"}});
}

TEST(PorterStem, Step2MapsDoubleSuffixes) {
  expect_stems({{"traditional", "tradit"},
                {"navigation", "navig"},
                {"instigator", "instig"},
                {"sensuality", "sensual"},
                {"activity", "activ"},
                {"capability", "capabl"},
                // "ational" matches but m("r") = 0; the shorter "tional" is not tried.
                {"rational", "ration"}});
}

TEST(PorterStem, Step2DeparturesFromThePaper) {
  expect_stems({{"forcibly", "forcibl"},  // departure 2: -bli -> -ble
                {"apology", "apolog"}});  // departure 3: -logi -> -log
}

TEST(PorterStem, Step3HandlesIcAteFulNess) {
  expect_stems({{"delicate", "delic"},
                {"negative", "neg"},
                {"moralize", "moral"},
                {"simplicity", "simplic"},
                {"historical", "histor"},
                {"wonderful", "wonder"},
                {"blackness", "black"}});
}

TEST(PorterStem, Step4RemovesSuffixesFromLongStems) {
  expect_stems({{"amendment", "amend"},
                {"deliverance", "deliver"},
                {"conference", "confer"},
                {"catechism", "catech"},
                {"adoption", "adopt"},  // -ion after t
                {"dependent", "depend"},
                {"pension", "pension"}});  // m("pens") = 1: too short to strip
}

TEST(PorterStem, Step5TidiesFinalEAndDoubleL) {
  expect_stems({{"rate", "rate"},            // m = 1 and r-a-t is cvc: keep the e
                {"cease", "ceas"},           // m = 1, not cvc: drop the e
                {"controlling", "control"},  // -ll -> -l when m > 1
                {"roll", "roll"}});
}

TEST(PorterStem, TreatsDigitsAsConsonants) {
  expect_stems({{"1990s", "1990"}, {"covid19", "covid19"}});
}

TEST(PorterStem, HandlesLongRunsOfY) {
  // The reference implementation decides whether each 'y' is a vowel by recursion, one level per
  // y; ours loops. The stem: the final y follows a vowel-y, so step 1c makes it an i.
  const std::string ys(5'000, 'y');
  EXPECT_EQ(porter_stem(ys), std::string(4'999, 'y') + "i");
}

std::vector<std::string> read_lines(const std::string& path) {
  std::ifstream in(path);
  std::vector<std::string> lines;
  for (std::string line; std::getline(in, line);) {
    if (!line.empty() && line.back() == '\r') line.pop_back();  // tolerate CRLF checkouts
    lines.push_back(line);
  }
  return lines;
}

// voc.txt and output.txt are the official test files for the reference implementation:
// 23,531 words and their stems, line by line.
TEST(PorterStem, MatchesOfficialVocabulary) {
  const std::string dir = SEEKR_TEST_DATA_DIR "/porter/";
  const std::vector<std::string> words = read_lines(dir + "voc.txt");
  const std::vector<std::string> stems = read_lines(dir + "output.txt");
  ASSERT_EQ(words.size(), 23'531u) << "could not read " << dir << "voc.txt";
  ASSERT_EQ(stems.size(), words.size());

  std::size_t mismatches = 0;
  for (std::size_t i = 0; i < words.size(); ++i) {
    const std::string stem = porter_stem(words[i]);
    if (stem != stems[i] && ++mismatches <= 10) {  // report the first few, not thousands
      ADD_FAILURE() << words[i] << ": expected \"" << stems[i] << "\", got \"" << stem << '"';
    }
  }
  EXPECT_EQ(mismatches, 0u);
}

}  // namespace
}  // namespace seekr::text
