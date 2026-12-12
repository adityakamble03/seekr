#include "seekr/text/tokenizer.hpp"

#include <string>
#include <string_view>
#include <vector>

#include "seekr/text/unicode.hpp"

namespace seekr::text {
namespace {

bool is_ascii_alnum(char32_t cp) {
  return (cp >= U'a' && cp <= U'z') || (cp >= U'A' && cp <= U'Z') || (cp >= U'0' && cp <= U'9');
}

// Lowercases by arithmetic instead of std::tolower, which depends on the global C locale and is
// undefined behaviour for negative char values (any byte >= 0x80 where char is signed).
char to_lower_ascii(char32_t cp) {
  if (cp >= U'A' && cp <= U'Z') cp += U'a' - U'A';
  return static_cast<char>(cp);
}

bool is_apostrophe(char32_t cp) {
  return cp == U'\'' || cp == U'\u2019';  // ' and ’ (the "smart quote" most editors produce)
}

// Does `text` begin with a character that would become part of a term?
bool starts_with_term_char(std::string_view text) {
  if (text.empty()) return false;
  const char32_t cp = decode_utf8(text).code_point;
  return is_ascii_alnum(cp) || !fold_to_ascii(cp).empty();
}

}  // namespace

std::vector<std::string> tokenize(std::string_view text) {
  std::vector<std::string> terms;
  std::string term;  // the term being built; reused so its buffer is allocated only once

  const auto end_term = [&] {
    if (!term.empty() && term.size() <= kMaxTokenLength) terms.push_back(term);
    term.clear();
  };

  std::size_t pos = 0;
  while (pos < text.size()) {
    const auto [cp, length] = decode_utf8(text.substr(pos));
    pos += length;

    if (is_ascii_alnum(cp)) {
      term.push_back(to_lower_ascii(cp));
    } else if (const std::string_view folded = fold_to_ascii(cp); !folded.empty()) {
      term.append(folded);
    } else if (is_apostrophe(cp) && !term.empty() && starts_with_term_char(text.substr(pos))) {
      // Drop an apostrophe inside a word ("don't", "John's") instead of splitting the word.
      // `term` is non-empty only if the previous character was a term character.
    } else {
      end_term();  // anything else separates terms
    }
  }
  end_term();
  return terms;
}

}  // namespace seekr::text
