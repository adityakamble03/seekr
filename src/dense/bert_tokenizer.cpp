#include "seekr/dense/bert_tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <istream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "seekr/text/unicode.hpp"

namespace seekr::dense {
namespace {

struct CodePointRange {
  char32_t first;
  char32_t last;
};

struct Mapping {
  char32_t from;
  std::array<char32_t, 4> to;  // ends at the first 0
};

#include "bert_unicode.inc"  // kDropped, kPunctuation and kMapped, each sorted by code point

bool contains(std::span<const CodePointRange> ranges, char32_t cp) noexcept {
  const auto it = std::ranges::lower_bound(ranges, cp, {}, &CodePointRange::last);
  return it != ranges.end() && it->first <= cp;
}

// The blocks that BERT treats as Chinese characters: ideographs, not kana or Hangul.
bool is_cjk_ideograph(char32_t cp) noexcept {
  static constexpr auto kBlocks = std::to_array<CodePointRange>({
      {0x3400, 0x4DBF},
      {0x4E00, 0x9FFF},
      {0xF900, 0xFAFF},
      {0x20000, 0x2A6DF},
      {0x2A700, 0x2B73F},
      {0x2B740, 0x2B81F},
      {0x2B920, 0x2CEAF},
      {0x2F800, 0x2FA1F},
  });
  return contains(kBlocks, cp);
}

// A Hangul syllable block, such as 한, decomposes into its two or three letters by a formula that
// the Unicode standard gives (section 3.12), instead of by 11,172 table entries.
void append_hangul_letters(char32_t syllable, std::u32string& out) {
  constexpr char32_t kVowels = 21;
  constexpr char32_t kFinals = 28;  // including "none"
  const char32_t index = syllable - 0xAC00;
  out.push_back(0x1100 + index / (kVowels * kFinals));
  out.push_back(0x1161 + index / kFinals % kVowels);
  if (index % kFinals != 0) out.push_back(0x11A7 + index % kFinals);
}

}  // namespace

void append_bert_normalized(char32_t cp, std::u32string& out) {
  if (contains(kDropped, cp)) return;
  const bool is_ideograph = is_cjk_ideograph(cp);
  if (is_ideograph) out.push_back(U' ');
  if (cp >= 0xAC00 && cp <= 0xD7A3) {
    append_hangul_letters(cp, out);
  } else if (const auto it = std::ranges::lower_bound(kMapped, cp, {}, &Mapping::from);
             it != kMapped.end() && it->from == cp) {
    for (const char32_t mapped : it->to) {
      if (mapped == 0) break;
      out.push_back(mapped);
    }
  } else {
    out.push_back(cp);
  }
  if (is_ideograph) out.push_back(U' ');
}

bool is_bert_punctuation(char32_t cp) noexcept { return contains(kPunctuation, cp); }

BertTokenizer::BertTokenizer(std::istream& vocabulary) {
  std::string token;
  for (std::int64_t id = 0; std::getline(vocabulary, token); ++id) {
    if (token.ends_with('\r')) token.pop_back();
    ids_.emplace(token, id);
  }
  const auto special = [this](std::string_view name) {
    const auto it = ids_.find(name);
    if (it == ids_.end()) throw std::runtime_error("no " + std::string(name) + " in vocabulary");
    return it->second;
  };
  cls_ = special("[CLS]");
  sep_ = special("[SEP]");
  unknown_ = special("[UNK]");
}

BertTokenizer BertTokenizer::open(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path.string());
  try {
    return BertTokenizer(in);
  } catch (const std::runtime_error& error) {
    throw std::runtime_error(path.string() + ": " + error.what());
  }
}

std::vector<std::int64_t> BertTokenizer::encode(std::string_view text,
                                                std::size_t max_tokens) const {
  std::u32string normalized;
  while (!text.empty()) {
    const text::Utf8Decode decoded = text::decode_utf8(text);
    append_bert_normalized(decoded.code_point, normalized);  // drops malformed bytes (U+FFFD)
    text.remove_prefix(decoded.length);
  }

  std::vector<std::int64_t> ids{cls_};
  const std::size_t max_before_sep = max_tokens - 1;
  std::u32string_view rest = normalized;
  while (!rest.empty() && ids.size() < max_before_sep) {
    // The next word: a punctuation character, or everything up to a space or punctuation.
    std::size_t length = 0;
    while (length < rest.size() && rest[length] != U' ' && !is_bert_punctuation(rest[length])) {
      ++length;
    }
    if (length == 0 && rest[0] != U' ') length = 1;  // punctuation
    if (length > 0) append_word(rest.substr(0, length), ids);
    rest.remove_prefix(std::max<std::size_t>(length, 1));  // at least the space
  }
  if (ids.size() > max_before_sep) ids.resize(max_before_sep);
  ids.push_back(sep_);
  return ids;
}

// Appends the word's pieces: the longest prefix that is in the vocabulary, then the longest
// prefix of the rest, and so on. If it can't be split that way, the whole word is [UNK].
void BertTokenizer::append_word(std::u32string_view word, std::vector<std::int64_t>& ids) const {
  constexpr std::size_t kMaxWordLength = 100;  // as in BERT; longer ones are never words
  if (word.size() > kMaxWordLength) {
    ids.push_back(unknown_);
    return;
  }
  const std::size_t first_piece = ids.size();
  while (!word.empty()) {
    // All prefixes at once: the UTF-8 bytes of the rest of the word, and where each character ends.
    std::string piece = ids.size() == first_piece ? "" : "##";
    std::vector<std::size_t> ends;
    for (const char32_t cp : word) {
      text::append_utf8(cp, piece);
      ends.push_back(piece.size());
    }
    std::size_t length = word.size();
    for (; length > 0; --length) {
      const auto it = ids_.find(std::string_view(piece).substr(0, ends[length - 1]));
      if (it == ids_.end()) continue;
      ids.push_back(it->second);
      break;
    }
    if (length == 0) {
      ids.resize(first_piece);
      ids.push_back(unknown_);
      return;
    }
    word.remove_prefix(length);
  }
}

}  // namespace seekr::dense
