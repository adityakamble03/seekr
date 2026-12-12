#include "seekr/index/inverted_index.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "seekr/text/analyzer.hpp"

namespace seekr::index {
namespace {

constexpr std::uint64_t kMaxDocLength = std::numeric_limits<std::uint32_t>::max();

[[noreturn]] void reject(const std::string& term, std::string_view problem) {
  throw std::invalid_argument("posting list of '" + term + "' " + std::string(problem));
}

}  // namespace

InvertedIndex InvertedIndex::from_parts(std::vector<std::string> external_ids,
                                        TermDictionary postings) {
  if (external_ids.size() > kMaxDocs) throw std::invalid_argument("too many documents");
  const std::size_t num_docs = external_ids.size();

  std::vector<std::uint64_t> lengths(num_docs, 0);
  for (const auto& [term, list] : postings) {
    if (term.empty()) throw std::invalid_argument("empty term");
    if (list.docs.empty()) reject(term, "is empty");
    if (list.docs.size() != list.freqs.size()) {
      reject(term, "has different numbers of ids and frequencies");
    }
    for (std::size_t i = 0; i < list.docs.size(); ++i) {
      const DocId doc = list.docs[i];
      if (doc >= num_docs) reject(term, "refers to a missing document");
      if (i > 0 && doc <= list.docs[i - 1]) reject(term, "is not in increasing DocId order");
      if (list.freqs[i] == 0) reject(term, "has a zero frequency");
      lengths[doc] += list.freqs[i];
    }
  }

  InvertedIndex index;
  index.doc_lengths_.reserve(num_docs);
  for (const std::uint64_t length : lengths) {
    if (length > kMaxDocLength) throw std::invalid_argument("a document has too many terms");
    index.doc_lengths_.push_back(static_cast<std::uint32_t>(length));
    index.total_length_ += length;
  }
  index.external_ids_ = std::move(external_ids);
  index.postings_ = std::move(postings);
  return index;
}

DocId InvertedIndex::add_document(std::string external_id, std::string_view text) {
  if (num_docs() >= kMaxDocs) throw std::length_error("the index is full");
  std::vector<text::TermCount> counts = text::count_terms(text);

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
  external_ids_.push_back(std::move(external_id));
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
