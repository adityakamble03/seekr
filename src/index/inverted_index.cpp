#include "seekr/index/inverted_index.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "seekr/corpus.hpp"
#include "seekr/text/analyzer.hpp"

namespace seekr::index {
namespace {

constexpr std::uint64_t kMaxDocLength = std::numeric_limits<std::uint32_t>::max();

}  // namespace

DocId InvertedIndex::add_document(CorpusDocument document) {
  if (num_docs() >= kMaxDocs) throw std::length_error("the index is full");
  std::vector<text::TermCount> counts = text::count_terms(searchable_text(document));

  std::uint64_t length = 0;
  for (const text::TermCount& count : counts) length += count.count;
  // Every count is at most `length`, so this check also makes the uint32_t casts below safe.
  if (length > kMaxDocLength) throw std::length_error("document has too many terms");

  // Documents arrive in DocId order, so appending keeps every posting list sorted.
  const auto doc = static_cast<DocId>(num_docs());
  for (text::TermCount& count : counts) {
    PostingList& list = postings_[std::move(count.term)];  // inserts an empty list if new
    list.docs.push_back(doc);
    list.freqs.push_back(static_cast<std::uint32_t>(count.count));
  }
  documents_.push_back(std::move(document));
  doc_lengths_.push_back(static_cast<std::uint32_t>(length));
  total_length_ += length;
  return doc;
}

const PostingList* InvertedIndex::postings(std::string_view term) const {
  const auto it = postings_.find(term);
  return it == postings_.end() ? nullptr : &it->second;
}

double InvertedIndex::average_doc_length() const noexcept {
  if (num_docs() == 0) return 0.0;
  return static_cast<double>(total_length_) / static_cast<double>(num_docs());
}

}  // namespace seekr::index
