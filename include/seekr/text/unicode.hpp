#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace seekr::text {

// U+FFFD REPLACEMENT CHARACTER: what decode_utf8() returns for malformed input.
inline constexpr char32_t kReplacementChar = U'\uFFFD';

struct Utf8Decode {
  char32_t code_point;  // the decoded code point, or kReplacementChar if the input is malformed
  std::size_t length;   // how many bytes were consumed: 1 to 4
};

// Decodes the first UTF-8 encoded code point of `bytes`, which must not be empty.
//
// Malformed input decodes as {kReplacementChar, 1}: stray continuation bytes, truncated
// sequences, overlong encodings (e.g. "\xC0\xAF" for '/'), UTF-16 surrogates (U+D800-U+DFFF) and
// values above U+10FFFF. Consuming exactly one byte means a caller always makes progress and
// resynchronises at the next byte, whatever the input.
Utf8Decode decode_utf8(std::string_view bytes) noexcept;

// Appends the UTF-8 encoding of `cp`, which must be a valid code point (not a surrogate).
void append_utf8(char32_t cp, std::string& out);

// Returns the lowercase ASCII spelling of a non-ASCII code point, or "" if there is none:
//   - Latin letters with diacritics: 'é' -> "e", 'Ł' -> "l"; and multi-letter ones: 'ß' -> "ss",
//     'Æ' -> "ae", 'þ' -> "th".
//   - Greek letters, by name: 'α' -> "alpha", 'Κ' -> "kappa". Scientific text writes "TNF-α"
//     where queries say "TNF-alpha"; this makes them match.
//   - Superscript and subscript digits: '₂' -> "2", so "CO₂" can match "CO2".
//   - Latin ligatures, common in text extracted from PDFs: 'ﬁ' -> "fi".
// Every non-empty result matches [a-z0-9]+. ASCII input returns "" (it needs no folding).
std::string_view fold_to_ascii(char32_t cp) noexcept;

}  // namespace seekr::text
