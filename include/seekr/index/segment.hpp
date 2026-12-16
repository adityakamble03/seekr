#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "seekr/index/inverted_index.hpp"
#include "seekr/index/postings.hpp"

namespace seekr::index {

// An immutable part of an index, stored in one file: its documents (external id, title, text and
// length of each, by DocId) and, for each term, an encoded posting list. The byte layout is
// documented in docs/DESIGN.md. DocIds are local to the segment: 0, 1, 2, ...
//
// Opening a segment checks its whole structure (sizes, offsets, sorted terms, block tables) in
// O(documents + terms + blocks) without decoding any posting, and afterwards no accessor can read
// outside its bytes. A Segment is cheap to copy: copies share the same bytes, which stay alive
// (and, for a file, mapped) until the last copy is gone.
class Segment {
 public:
  // Maps the segment file at `path`. Throws std::runtime_error, naming the file, if it can't be
  // read or isn't a valid segment.
  static Segment open(const std::filesystem::path& path);

  // A segment over bytes in memory, such as build_segment() returns. Throws std::runtime_error
  // if they aren't a valid segment.
  static Segment from_bytes(std::string bytes);

  std::size_t num_docs() const noexcept { return num_docs_; }
  std::size_t num_terms() const noexcept { return num_terms_; }
  std::uint64_t total_length() const noexcept { return total_length_; }  // sum of doc lengths

  // Precondition: doc < num_docs().
  std::string_view external_id(DocId doc) const noexcept { return ids_[doc]; }
  std::string_view title(DocId doc) const noexcept { return titles_[doc]; }
  std::string_view text(DocId doc) const noexcept { return texts_[doc]; }
  std::uint32_t doc_length(DocId doc) const noexcept;

  // The i-th term, in increasing byte order, and its postings. Precondition: i < num_terms().
  std::string_view term_at(std::size_t i) const noexcept;
  EncodedPostings postings_at(std::size_t i) const noexcept;

  // The postings of `term`, or nullopt if no document here has it. A binary search: O(log terms).
  std::optional<EncodedPostings> find(std::string_view term) const;

  std::string_view bytes() const noexcept { return bytes_; }

 private:
  // One string per document: they are concatenated in `blob`, and string i is the bytes from
  // the i-th offset to the next. `offsets` holds one uint64 more than there are strings.
  struct StringTable {
    std::string_view offsets;
    std::string_view blob;
    std::string_view operator[](std::size_t i) const noexcept;
  };

  Segment(std::shared_ptr<const void> storage, std::string_view bytes);

  std::uint64_t term_offset(std::size_t i) const noexcept;
  std::uint64_t postings_offset(std::size_t i) const noexcept;
  std::uint32_t doc_freq(std::size_t i) const noexcept;

  // Owns the bytes: a MappedFile or a std::string. shared_ptr<const void> can hold either and
  // still destroy it correctly; Segment only needs `bytes_` to stay valid.
  std::shared_ptr<const void> storage_;
  std::string_view bytes_;

  std::size_t num_docs_ = 0;
  std::size_t num_terms_ = 0;
  std::uint64_t total_length_ = 0;
  // Views of the sections of bytes_ (see docs/DESIGN.md).
  std::string_view doc_lengths_;  // num_docs_ uint32
  StringTable ids_;
  StringTable titles_;
  StringTable texts_;
  std::string_view term_rows_;  // num_terms_ + 1 rows: term offset, postings offset, doc freq
  std::string_view terms_;
  std::string_view postings_;
};

// Builds a segment's bytes. Add every document first, in DocId order, then every term in
// strictly increasing byte order with its posting list, then call finish().
class SegmentWriter {
 public:
  // `length` is the number of terms. Throws std::invalid_argument after a term was added,
  // std::length_error if the segment holds kMaxDocs documents already.
  void add_document(std::string_view external_id, std::string_view title, std::string_view text,
                    std::uint32_t length);

  // Throws std::invalid_argument if `term` is empty or not after the previous term, or if the
  // posting list is invalid (see encode_postings()).
  void add_term(std::string_view term, std::span<const DocId> docs,
                std::span<const std::uint32_t> freqs);

  std::string finish() const;

 private:
  // Collects the strings of one StringTable.
  struct StringTableWriter {
    std::vector<std::uint64_t> ends;  // where each string ends in `blob`
    std::string blob;
    void add(std::string_view string);
    void write(std::string& out) const;
  };

  std::vector<std::uint32_t> lengths_;
  StringTableWriter ids_;
  StringTableWriter titles_;
  StringTableWriter texts_;
  std::string term_rows_;
  std::string terms_;
  std::string postings_;
  std::size_t num_terms_ = 0;
  std::size_t last_term_start_ = 0;  // where the last term added starts in terms_
};

// The segment holding everything in `index`. The same contents always give the same bytes.
std::string build_segment(const InvertedIndex& index);

// One segment holding the documents of `segments`, in order: document d of segments[i] gets
// DocId d + (documents in segments[0..i)). The result is byte for byte what build_segment()
// gives for all their documents indexed in that order. Block summaries are recomputed from the
// decoded postings, not copied. Throws std::runtime_error if a posting list is corrupt,
// std::length_error if there are more than kMaxDocs documents in total.
std::string merge_segments(std::span<const Segment> segments);

// Where document `doc` is when the segments' DocIds are numbered consecutively, as in
// merge_segments(): the segment, and the DocId inside it. Throws std::out_of_range if doc is not
// below their total number of documents.
struct SegmentDoc {
  const Segment& segment;
  DocId doc;
};
SegmentDoc find_document(std::span<const Segment> segments, DocId doc);

}  // namespace seekr::index
