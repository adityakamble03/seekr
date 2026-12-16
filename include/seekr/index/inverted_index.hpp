#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "seekr/corpus.hpp"

namespace seekr::index {

// Documents are numbered 0, 1, 2, ... in the order they are added. 32 bits halve the size of
// posting lists compared with size_t. The largest value is never a document: query cursors use
// it to mean "past the last document".
using DocId = std::uint32_t;
inline constexpr DocId kNoMoreDocs = std::numeric_limits<DocId>::max();
inline constexpr std::size_t kMaxDocs = kNoMoreDocs;

// The documents that contain one term, in increasing DocId order, and how often the term occurs
// in each: freqs[i] is the term frequency in docs[i]. Ids and frequencies are separate arrays
// rather than one array of pairs, so a search for a DocId scans only ids, and the on-disk format
// can compress the two kinds of numbers differently.
struct PostingList {
  std::vector<DocId> docs;
  std::vector<std::uint32_t> freqs;

  friend bool operator==(const PostingList&, const PostingList&) = default;
};

// Hashes std::string and std::string_view alike, so the dictionary can be searched with a
// string_view without first copying it into a std::string ("heterogeneous lookup", C++20).
struct TermHash {
  using is_transparent = void;
  std::size_t operator()(std::string_view term) const noexcept {
    return std::hash<std::string_view>{}(term);
  }
};

// Term -> posting list. A hash map: indexing does one lookup per distinct term of each document,
// and a query one per query term, each O(1) on average.
using TermDictionary = std::unordered_map<std::string, PostingList, TermHash, std::equal_to<>>;

// An in-memory inverted index over analyzed text (see text::analyze), plus the documents
// themselves and their lengths. Lengths are kept for BM25's length normalization; storing them
// rather than BM25 weights keeps k1 and b query-time parameters, so they can be tuned without
// rebuilding the index.
//
// Documents are indexed here in batches, and each batch is then written out as an immutable
// segment (see build_segment() and Index::add()); searches run on segments.
class InvertedIndex {
 public:
  InvertedIndex() = default;

  // Analyzes the document's title and text (see searchable_text()) and adds it as the next
  // document. Returns its DocId. Throws std::length_error if the index already holds kMaxDocs
  // documents, or if the document has 2^32 or more terms. If memory runs out part-way through,
  // the index is left inconsistent (no rollback).
  DocId add_document(CorpusDocument document);

  // The posting list of an analyzed term ("cat", not "Cats"), or nullptr if no document
  // contains it. The pointer stays valid until the index is changed.
  const PostingList* postings(std::string_view term) const;

  std::size_t num_docs() const noexcept { return documents_.size(); }
  std::size_t num_terms() const noexcept { return postings_.size(); }

  // Precondition for both: doc < num_docs().
  const CorpusDocument& document(DocId doc) const { return documents_[doc]; }
  std::uint32_t doc_length(DocId doc) const { return doc_lengths_[doc]; }

  // Sum of all document lengths, and its mean (0 for an empty index).
  std::uint64_t total_length() const noexcept { return total_length_; }
  double average_doc_length() const noexcept;

  // Every term and its postings, in no particular order.
  const TermDictionary& dictionary() const noexcept { return postings_; }

 private:
  std::vector<CorpusDocument> documents_;   // indexed by DocId
  std::vector<std::uint32_t> doc_lengths_;  // indexed by DocId; number of analyzed terms
  std::uint64_t total_length_ = 0;
  TermDictionary postings_;
};

}  // namespace seekr::index
