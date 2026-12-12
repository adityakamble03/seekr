// The Porter stemmer: M.F. Porter, "An algorithm for suffix stripping", Program 14(3), 1980.
// A readable port of Martin Porter's reference C implementation:
// https://tartarus.org/martin/PorterStemmer/
//
// Vocabulary used below:
//   - A consonant is a letter other than a, e, i, o, u, and other than a 'y' that follows a
//     consonant. So 'y' is a consonant in "yes" and "toy" but a vowel in "by" and "syzygy".
//   - Any word can be written [C](VC)^m[V], where C is a run of consonants, V a run of vowels and
//     [..] means optional. m is the word's "measure": tree and by have m = 0, trouble and oats
//     m = 1, troubles and private m = 2. Rules use m to avoid stripping suffixes from short
//     stems: "(m > 1) EMENT ->" turns "replacement" into "replac" but leaves "cement" alone.
//   - A rule "(condition) S1 -> S2" replaces suffix S1 with S2 if the stem before S1 meets the
//     condition. Within a step, only the longest S1 that matches is considered, even if its
//     condition then fails.
//
// The reference implementation departs from the paper in three ways, and the official test
// vocabulary expects all three:
//   1. Words of one or two letters are left unchanged.
//   2. Step 2 has the rule (m > 0) BLI -> BLE instead of (m > 0) ABLI -> ABLE.
//   3. Step 2 has the extra rule (m > 0) LOGI -> LOG.

#include "seekr/text/porter_stemmer.hpp"

#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>

namespace seekr::text {
namespace {

struct Rule {
  std::string_view suffix;
  std::string_view replacement;
};

// Step 2 maps double suffixes to single ones (-ization = -ize + -ation -> -ize), if m > 0.
// Where one suffix ends with another ("ational"/"tional", "ization"/"ation"), the longer one comes
// first, so the first match is the longest match.
constexpr auto kStep2Rules = std::to_array<Rule>({
    {"ational", "ate"}, {"tional", "tion"}, {"enci", "ence"}, {"anci", "ance"}, {"izer", "ize"},
    {"bli", "ble"},     {"alli", "al"},     {"entli", "ent"}, {"eli", "e"},     {"ousli", "ous"},
    {"ization", "ize"}, {"ation", "ate"},   {"ator", "ate"},  {"alism", "al"},  {"iveness", "ive"},
    {"fulness", "ful"}, {"ousness", "ous"}, {"aliti", "al"},  {"iviti", "ive"}, {"biliti", "ble"},
    {"logi", "log"},
});

// Step 3 deals with -ic-, -full, -ness and similar, if m > 0.
constexpr auto kStep3Rules = std::to_array<Rule>({
    {"icate", "ic"},
    {"ative", ""},
    {"alize", "al"},
    {"iciti", "ic"},
    {"ical", "ic"},
    {"ful", ""},
    {"ness", ""},
});

// Step 4 removes these suffixes if m > 1. "ion" is removed only after an s or t.
constexpr auto kStep4Suffixes = std::to_array<std::string_view>({
    "al",  "ance", "ence", "er",  "ic",  "able", "ible", "ant", "ement", "ment",
    "ent", "ion",  "ou",   "ism", "ate", "iti",  "ous",  "ive", "ize",
});

// Stems one word in place. Mirrors the reference implementation: ends() records where the stem
// before the matched suffix ends (stem_len_), and the replace/measure helpers use that position.
class Stemmer {
 public:
  explicit Stemmer(std::string& word) : w_(word) {}

  void run() {
    if (w_.size() <= 2) return;  // departure 1
    step1a();
    step1b();
    step1c();
    apply_first_matching_rule(kStep2Rules);
    apply_first_matching_rule(kStep3Rules);
    step4();
    step5a();
    step5b();
  }

 private:
  // Is w_[i] a consonant? 'y' flips meaning: it is a consonant at the start of the word or after
  // a vowel, and a vowel after a consonant. The reference implementation recurses here; a loop
  // gives the same answer without risking stack overflow on a long run of y's.
  bool is_consonant(std::size_t i) const {
    bool flipped = false;  // each 'y' inverts the answer for the letter before it
    while (w_[i] == 'y') {
      if (i == 0) return !flipped;  // a word-initial 'y' is a consonant
      flipped = !flipped;
      --i;
    }
    const char c = w_[i];
    const bool consonant = c != 'a' && c != 'e' && c != 'i' && c != 'o' && c != 'u';
    return consonant != flipped;  // != on bools is XOR
  }

  // m of the first `len` letters: the number of places where a consonant follows a vowel, which
  // is the number of VC pairs in [C](VC)^m[V].
  int measure(std::size_t len) const {
    int m = 0;
    for (std::size_t i = 1; i < len; ++i) {
      if (is_consonant(i) && !is_consonant(i - 1)) ++m;
    }
    return m;
  }

  // *v*: the first `len` letters contain a vowel.
  bool has_vowel(std::size_t len) const {
    for (std::size_t i = 0; i < len; ++i) {
      if (!is_consonant(i)) return true;
    }
    return false;
  }

  // *d: the first `len` letters end with a double consonant, e.g. -tt or -ss.
  bool ends_with_double_consonant(std::size_t len) const {
    return len >= 2 && w_[len - 1] == w_[len - 2] && is_consonant(len - 1);
  }

  // *o: the first `len` letters end consonant-vowel-consonant, where the last consonant is not
  // w, x or y. Used to put back an 'e' on short words: hop(e), cav(e), but not snow, box, tray.
  bool ends_with_cvc(std::size_t len) const {
    if (len < 3) return false;
    const char last = w_[len - 1];
    return is_consonant(len - 1) && !is_consonant(len - 2) && is_consonant(len - 3) &&
           last != 'w' && last != 'x' && last != 'y';
  }

  // If the word ends with `suffix`, remembers where the stem before it ends and returns true.
  bool ends(std::string_view suffix) {
    if (!w_.ends_with(suffix)) return false;
    stem_len_ = w_.size() - suffix.size();
    return true;
  }

  // Cuts the word down to its first `len` letters. This uses erase() rather than resize():
  // resize() can also grow a string, and at -O3 GCC 13 analyses that never-taken growth path
  // and reports a false -Wrestrict error inside libstdc++.
  void truncate(std::size_t len) { w_.erase(len); }

  // Replaces the suffix matched by the last successful ends() call.
  void replace_suffix(std::string_view replacement) {
    truncate(stem_len_);
    w_.append(replacement);
  }

  // Step 1a: plurals. caresses -> caress, ponies -> poni, caress -> caress, cats -> cat.
  void step1a() {
    if (w_.back() != 's') return;
    if (ends("sses")) {
      replace_suffix("ss");
    } else if (ends("ies")) {
      replace_suffix("i");
    } else if (w_[w_.size() - 2] != 's') {
      w_.pop_back();
    }
  }

  // Step 1b: -eed, -ed, -ing. agreed -> agree, feed -> feed, plastered -> plaster,
  // motoring -> motor, sing -> sing (no vowel before -ing).
  void step1b() {
    if (ends("eed")) {
      if (measure(stem_len_) > 0) w_.pop_back();
      return;
    }
    if (!((ends("ed") || ends("ing")) && has_vowel(stem_len_))) return;
    truncate(stem_len_);

    // Tidy up the stem that is left.
    if (ends("at")) {
      replace_suffix("ate");  // conflat(ed) -> conflate
    } else if (ends("bl")) {
      replace_suffix("ble");  // troubl(ed) -> trouble
    } else if (ends("iz")) {
      replace_suffix("ize");  // siz(ed) -> size
    } else if (ends_with_double_consonant(w_.size())) {
      const char last = w_.back();
      if (last != 'l' && last != 's' && last != 'z') w_.pop_back();  // hopp(ing) -> hop
    } else if (measure(w_.size()) == 1 && ends_with_cvc(w_.size())) {
      w_.push_back('e');  // fil(ing) -> file
    }
  }

  // Step 1c: a final y becomes i if the stem has a vowel. happy -> happi, sky -> sky.
  void step1c() {
    if (ends("y") && has_vowel(stem_len_)) w_.back() = 'i';
  }

  // Steps 2 and 3: the first rule whose suffix matches is applied if m > 0 (and no other
  // rule is tried, even if m is 0).
  void apply_first_matching_rule(std::span<const Rule> rules) {
    for (const Rule& rule : rules) {
      if (ends(rule.suffix)) {
        if (measure(stem_len_) > 0) replace_suffix(rule.replacement);
        return;
      }
    }
  }

  // Step 4: remove a suffix if m > 1. adoption -> adopt, dependent -> depend, but cement stays.
  void step4() {
    for (const std::string_view suffix : kStep4Suffixes) {
      if (!ends(suffix)) continue;
      const bool ion_without_s_or_t =
          suffix == "ion" &&
          (stem_len_ == 0 || (w_[stem_len_ - 1] != 's' && w_[stem_len_ - 1] != 't'));
      if (!ion_without_s_or_t && measure(stem_len_) > 1) truncate(stem_len_);
      return;
    }
  }

  // Step 5a: remove a final e if m > 1, or if m = 1 and the stem doesn't end cvc.
  // probate -> probat, rate -> rate, cease -> ceas.
  void step5a() {
    if (w_.back() != 'e') return;
    const std::size_t stem = w_.size() - 1;
    const int m = measure(stem);
    if (m > 1 || (m == 1 && !ends_with_cvc(stem))) w_.pop_back();
  }

  // Step 5b: -ll becomes -l if m > 1. controll -> control, roll -> roll.
  void step5b() {
    if (w_.back() == 'l' && ends_with_double_consonant(w_.size()) && measure(w_.size()) > 1) {
      w_.pop_back();
    }
  }

  std::string& w_;
  std::size_t stem_len_ = 0;  // length of the stem before the suffix matched by ends()
};

}  // namespace

std::string porter_stem(std::string word) {
  Stemmer(word).run();
  return word;
}

}  // namespace seekr::text
