#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <istream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "seekr/index/inverted_index.hpp"

namespace seekr::dense {

// What BERT's uncased tokenizer does to one character before splitting words: lower case, without
// accents ("É" becomes "e"); white space becomes one space; control characters and combining
// accents become ""; a CJK ideograph gets a space on each side, since those languages don't
// separate words by spaces. Appends the result to `out`.
void append_bert_normalized(char32_t cp, std::u32string& out);

// Whether a (normalized) character is punctuation, which is always a token of its own.
bool is_bert_punctuation(char32_t cp) noexcept;

// Splits text into the tokens that BERT-like models take as input, with the WordPiece algorithm:
// the text is normalized and split into words, and each word into the longest pieces that are in
// the model's vocabulary. "unaffable" becomes "una", "##ffa", "##ble", where ## marks a piece
// that continues a word.
//
// It gives the same token ids as Hugging Face's implementation, except that a special token such
// as "[SEP]" written in the text is split like any other text, not turned into that token.
class BertTokenizer {
 public:
  // Reads a vocab.txt: one token per line; a token's id is its line number, from 0. Throws
  // std::runtime_error if [CLS], [SEP] or [UNK] is missing.
  explicit BertTokenizer(std::istream& vocabulary);
  static BertTokenizer open(const std::filesystem::path& path);  // errors name the file

  // The ids of [CLS], the text's tokens and [SEP]. If they are more than max_tokens, the end of
  // the text is cut off. Invalid UTF-8 bytes are ignored. Precondition: max_tokens >= 2.
  std::vector<std::int64_t> encode(std::string_view text, std::size_t max_tokens) const;

 private:
  void append_word(std::u32string_view word, std::vector<std::int64_t>& ids) const;

  std::unordered_map<std::string, std::int64_t, index::TermHash, std::equal_to<>> ids_;
  std::int64_t cls_ = 0;
  std::int64_t sep_ = 0;
  std::int64_t unknown_ = 0;
};

}  // namespace seekr::dense
