#include "seekr/text/unicode.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <string>
#include <string_view>

namespace seekr::text {

Utf8Decode decode_utf8(std::string_view bytes) noexcept {
  assert(!bytes.empty());
  constexpr Utf8Decode kMalformed{kReplacementChar, 1};
  const auto byte_at = [bytes](std::size_t i) { return static_cast<unsigned char>(bytes[i]); };

  const unsigned char lead = byte_at(0);
  if (lead < 0x80) return {lead, 1};  // 0xxxxxxx: ASCII, one byte

  // The lead byte gives the sequence length and the top bits of the code point:
  //   110xxxxx -> 2 bytes, 1110xxxx -> 3 bytes, 11110xxx -> 4 bytes.
  // min_code_point is the smallest code point that needs that many bytes. A smaller one is an
  // "overlong" encoding: invalid, and a classic trick for smuggling '/' or '\0' past filters.
  std::size_t length = 0;
  char32_t code_point = 0;
  char32_t min_code_point = 0;
  if ((lead & 0xE0) == 0xC0) {
    length = 2;
    code_point = lead & 0x1Fu;
    min_code_point = 0x80;
  } else if ((lead & 0xF0) == 0xE0) {
    length = 3;
    code_point = lead & 0x0Fu;
    min_code_point = 0x800;
  } else if ((lead & 0xF8) == 0xF0) {
    length = 4;
    code_point = lead & 0x07u;
    min_code_point = 0x10000;
  } else {
    return kMalformed;  // 10xxxxxx is a continuation byte, and 0xF8-0xFF never appear in UTF-8
  }
  if (bytes.size() < length) return kMalformed;  // truncated sequence

  for (std::size_t i = 1; i < length; ++i) {
    const unsigned char b = byte_at(i);
    if ((b & 0xC0) != 0x80) return kMalformed;  // every byte after the lead must be 10xxxxxx
    code_point = (code_point << 6) | (b & 0x3Fu);
  }
  if (code_point < min_code_point) return kMalformed;                   // overlong
  if (code_point >= 0xD800 && code_point <= 0xDFFF) return kMalformed;  // UTF-16 surrogate
  if (code_point > 0x10FFFF) return kMalformed;                         // beyond Unicode
  return {code_point, length};
}

void append_utf8(char32_t cp, std::string& out) {
  // The low 6 bits, after dropping `shift` bits, in a continuation byte.
  const auto continuation = [cp](int shift) {
    return static_cast<char>(0x80u | ((cp >> shift) & 0x3Fu));
  };
  if (cp < 0x80) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(continuation(0));
  } else if (cp < 0x10000) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(continuation(6));
    out.push_back(continuation(0));
  } else {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out.push_back(continuation(12));
    out.push_back(continuation(6));
    out.push_back(continuation(0));
  }
}

namespace {

// Code points first..last (inclusive) all fold to `ascii`.
struct FoldRange {
  char32_t first;
  char32_t last;
  std::string_view ascii;
};

// Sorted by code point so fold_to_ascii() can binary-search it. Ranges let the upper/lower case
// pairs of Latin Extended-A share one line: Ā ā Ă ă Ą ą are U+0100-U+0105, all "a".
constexpr auto kFoldTable = std::to_array<FoldRange>({
    // Latin-1 Supplement. Symbols such as × (U+00D7) and ÷ (U+00F7) are not folded.
    {0x00B2, 0x00B2, "2"},   // ²
    {0x00B3, 0x00B3, "3"},   // ³
    {0x00B5, 0x00B5, "mu"},  // µ micro sign, the same letter as Greek μ
    {0x00B9, 0x00B9, "1"},   // ¹
    {0x00C0, 0x00C5, "a"},   // À Á Â Ã Ä Å
    {0x00C6, 0x00C6, "ae"},  // Æ
    {0x00C7, 0x00C7, "c"},   // Ç
    {0x00C8, 0x00CB, "e"},   // È É Ê Ë
    {0x00CC, 0x00CF, "i"},   // Ì Í Î Ï
    {0x00D0, 0x00D0, "d"},   // Ð
    {0x00D1, 0x00D1, "n"},   // Ñ
    {0x00D2, 0x00D6, "o"},   // Ò Ó Ô Õ Ö
    {0x00D8, 0x00D8, "o"},   // Ø
    {0x00D9, 0x00DC, "u"},   // Ù Ú Û Ü
    {0x00DD, 0x00DD, "y"},   // Ý
    {0x00DE, 0x00DE, "th"},  // Þ
    {0x00DF, 0x00DF, "ss"},  // ß
    {0x00E0, 0x00E5, "a"},   // à á â ã ä å
    {0x00E6, 0x00E6, "ae"},  // æ
    {0x00E7, 0x00E7, "c"},   // ç
    {0x00E8, 0x00EB, "e"},   // è é ê ë
    {0x00EC, 0x00EF, "i"},   // ì í î ï
    {0x00F0, 0x00F0, "d"},   // ð
    {0x00F1, 0x00F1, "n"},   // ñ
    {0x00F2, 0x00F6, "o"},   // ò ó ô õ ö
    {0x00F8, 0x00F8, "o"},   // ø
    {0x00F9, 0x00FC, "u"},   // ù ú û ü
    {0x00FD, 0x00FD, "y"},   // ý
    {0x00FE, 0x00FE, "th"},  // þ
    {0x00FF, 0x00FF, "y"},   // ÿ

    // Latin Extended-A.
    {0x0100, 0x0105, "a"},   // Ā ā Ă ă Ą ą
    {0x0106, 0x010D, "c"},   // Ć ć Ĉ ĉ Ċ ċ Č č
    {0x010E, 0x0111, "d"},   // Ď ď Đ đ
    {0x0112, 0x011B, "e"},   // Ē ē Ĕ ĕ Ė ė Ę ę Ě ě
    {0x011C, 0x0123, "g"},   // Ĝ ĝ Ğ ğ Ġ ġ Ģ ģ
    {0x0124, 0x0127, "h"},   // Ĥ ĥ Ħ ħ
    {0x0128, 0x0131, "i"},   // Ĩ ĩ Ī ī Ĭ ĭ Į į İ ı
    {0x0132, 0x0133, "ij"},  // Ĳ ĳ
    {0x0134, 0x0135, "j"},   // Ĵ ĵ
    {0x0136, 0x0138, "k"},   // Ķ ķ ĸ
    {0x0139, 0x0142, "l"},   // Ĺ ĺ Ļ ļ Ľ ľ Ŀ ŀ Ł ł
    {0x0143, 0x014B, "n"},   // Ń ń Ņ ņ Ň ň ŉ Ŋ ŋ
    {0x014C, 0x0151, "o"},   // Ō ō Ŏ ŏ Ő ő
    {0x0152, 0x0153, "oe"},  // Œ œ
    {0x0154, 0x0159, "r"},   // Ŕ ŕ Ŗ ŗ Ř ř
    {0x015A, 0x0161, "s"},   // Ś ś Ŝ ŝ Ş ş Š š
    {0x0162, 0x0167, "t"},   // Ţ ţ Ť ť Ŧ ŧ
    {0x0168, 0x0173, "u"},   // Ũ ũ Ū ū Ŭ ŭ Ů ů Ű ű Ų ų
    {0x0174, 0x0175, "w"},   // Ŵ ŵ
    {0x0176, 0x0178, "y"},   // Ŷ ŷ Ÿ
    {0x0179, 0x017E, "z"},   // Ź ź Ż ż Ž ž
    {0x017F, 0x017F, "s"},   // ſ long s

    // Latin Extended-B: Romanian letters with a comma below.
    {0x0218, 0x0219, "s"},  // Ș ș
    {0x021A, 0x021B, "t"},  // Ț ț

    // Greek capitals. U+03A2 is unassigned.
    {0x0391, 0x0391, "alpha"},
    {0x0392, 0x0392, "beta"},
    {0x0393, 0x0393, "gamma"},
    {0x0394, 0x0394, "delta"},
    {0x0395, 0x0395, "epsilon"},
    {0x0396, 0x0396, "zeta"},
    {0x0397, 0x0397, "eta"},
    {0x0398, 0x0398, "theta"},
    {0x0399, 0x0399, "iota"},
    {0x039A, 0x039A, "kappa"},
    {0x039B, 0x039B, "lambda"},
    {0x039C, 0x039C, "mu"},
    {0x039D, 0x039D, "nu"},
    {0x039E, 0x039E, "xi"},
    {0x039F, 0x039F, "omicron"},
    {0x03A0, 0x03A0, "pi"},
    {0x03A1, 0x03A1, "rho"},
    {0x03A3, 0x03A3, "sigma"},
    {0x03A4, 0x03A4, "tau"},
    {0x03A5, 0x03A5, "upsilon"},
    {0x03A6, 0x03A6, "phi"},
    {0x03A7, 0x03A7, "chi"},
    {0x03A8, 0x03A8, "psi"},
    {0x03A9, 0x03A9, "omega"},

    // Greek small letters. U+03C2 ς is the word-final form of σ.
    {0x03B1, 0x03B1, "alpha"},
    {0x03B2, 0x03B2, "beta"},
    {0x03B3, 0x03B3, "gamma"},
    {0x03B4, 0x03B4, "delta"},
    {0x03B5, 0x03B5, "epsilon"},
    {0x03B6, 0x03B6, "zeta"},
    {0x03B7, 0x03B7, "eta"},
    {0x03B8, 0x03B8, "theta"},
    {0x03B9, 0x03B9, "iota"},
    {0x03BA, 0x03BA, "kappa"},
    {0x03BB, 0x03BB, "lambda"},
    {0x03BC, 0x03BC, "mu"},
    {0x03BD, 0x03BD, "nu"},
    {0x03BE, 0x03BE, "xi"},
    {0x03BF, 0x03BF, "omicron"},
    {0x03C0, 0x03C0, "pi"},
    {0x03C1, 0x03C1, "rho"},
    {0x03C2, 0x03C3, "sigma"},
    {0x03C4, 0x03C4, "tau"},
    {0x03C5, 0x03C5, "upsilon"},
    {0x03C6, 0x03C6, "phi"},
    {0x03C7, 0x03C7, "chi"},
    {0x03C8, 0x03C8, "psi"},
    {0x03C9, 0x03C9, "omega"},

    // Greek letter variants used in mathematics.
    {0x03D1, 0x03D1, "theta"},    // ϑ
    {0x03D5, 0x03D5, "phi"},      // ϕ
    {0x03D6, 0x03D6, "pi"},       // ϖ
    {0x03F0, 0x03F0, "kappa"},    // ϰ
    {0x03F1, 0x03F1, "rho"},      // ϱ
    {0x03F5, 0x03F5, "epsilon"},  // ϵ

    // Superscript digits (¹ ² ³ are in Latin-1 above).
    {0x2070, 0x2070, "0"},  // ⁰
    {0x2074, 0x2074, "4"},  // ⁴
    {0x2075, 0x2075, "5"},  // ⁵
    {0x2076, 0x2076, "6"},  // ⁶
    {0x2077, 0x2077, "7"},  // ⁷
    {0x2078, 0x2078, "8"},  // ⁸
    {0x2079, 0x2079, "9"},  // ⁹

    // Subscript digits.
    {0x2080, 0x2080, "0"},  // ₀
    {0x2081, 0x2081, "1"},  // ₁
    {0x2082, 0x2082, "2"},  // ₂
    {0x2083, 0x2083, "3"},  // ₃
    {0x2084, 0x2084, "4"},  // ₄
    {0x2085, 0x2085, "5"},  // ₅
    {0x2086, 0x2086, "6"},  // ₆
    {0x2087, 0x2087, "7"},  // ₇
    {0x2088, 0x2088, "8"},  // ₈
    {0x2089, 0x2089, "9"},  // ₉

    // Latin ligatures.
    {0xFB00, 0xFB00, "ff"},   // ﬀ
    {0xFB01, 0xFB01, "fi"},   // ﬁ
    {0xFB02, 0xFB02, "fl"},   // ﬂ
    {0xFB03, 0xFB03, "ffi"},  // ﬃ
    {0xFB04, 0xFB04, "ffl"},  // ﬄ
    {0xFB05, 0xFB06, "st"},   // ﬅ ﬆ
});

// Checked at compile time, so an out-of-order line added later fails the build instead of
// silently breaking the binary search.
constexpr bool is_sorted_without_overlaps(const auto& table) {
  for (std::size_t i = 0; i < table.size(); ++i) {
    if (table[i].first > table[i].last) return false;
    if (i > 0 && table[i - 1].last >= table[i].first) return false;
  }
  return true;
}
static_assert(is_sorted_without_overlaps(kFoldTable),
              "kFoldTable must be sorted by code point, with no overlapping ranges");

}  // namespace

std::string_view fold_to_ascii(char32_t cp) noexcept {
  // Binary search for the first range that ends at or after cp; it holds cp if it starts at or
  // before it. O(log n) for the ~140 ranges.
  const auto it =
      std::lower_bound(kFoldTable.begin(), kFoldTable.end(), cp,
                       [](const FoldRange& range, char32_t c) { return range.last < c; });
  if (it != kFoldTable.end() && it->first <= cp) return it->ascii;
  return {};
}

}  // namespace seekr::text
