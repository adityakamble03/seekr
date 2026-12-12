#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace seekr::text {

// Terms longer than this many characters are dropped. The longest English dictionary words have
// about 45 letters; longer runs of letters and digits are identifiers, gene sequences or base64
// blobs that nobody searches for, and they would only bloat the term dictionary.
inline constexpr std::size_t kMaxTokenLength = 64;

// Splits UTF-8 text into terms, each matching [a-z0-9]+:
//   - ASCII letters and digits are kept; letters are lowercased.
//   - Non-ASCII characters that fold_to_ascii() knows are replaced by their ASCII spelling:
//     "Café" -> "cafe", "TNF-α" -> "tnf" "alpha", "CO₂" -> "co2".
//   - Every other character separates terms: whitespace, punctuation, symbols, scripts with no
//     folding, and malformed UTF-8.
//   - Exception: an apostrophe (' or ’) between two term characters is dropped instead of
//     splitting the word, so "don't" -> "dont" and "John's" -> "johns".
//   - Terms longer than kMaxTokenLength are dropped.
std::vector<std::string> tokenize(std::string_view text);

}  // namespace seekr::text
