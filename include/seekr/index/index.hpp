#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

#include "seekr/index/inverted_index.hpp"
#include "seekr/index/segment.hpp"

namespace seekr::index {

inline constexpr std::string_view kManifestFileName = "manifest.json";

struct IndexOptions {
  // How many segments of one size tier the merge policy merges at once (see segments_to_merge).
  // At least 2.
  std::size_t merge_factor = 10;
};

// The merge policy: how many of the newest segments to merge now (0: none), given each segment's
// number of documents, oldest first.
//
// With merge factor F, a segment of n documents is in tier floor(log_F n): for F = 10, 1-9
// documents is tier 0, 10-99 tier 1, and so on. When the newest F or more segments are all in
// the same tier, they are merged into one, which usually lands in the next tier up. Like
// carrying in a base-F counter, this keeps about (F - 1) segments per tier, so O(F log_F n)
// segments in all, and each document is rewritten O(log_F n) times. Only the newest segments
// are ever merged, so the merged segment takes their place at the end and every document keeps
// its position in the DocId order. Throws std::invalid_argument if merge_factor < 2.
std::size_t segments_to_merge(std::span<const std::size_t> doc_counts, std::size_t merge_factor);

// An index in a directory: immutable segment files, seg-000001.seg, seg-000002.seg, ..., and
// manifest.json, which lists the live ones in order. Writing a new manifest is the commit point:
// a segment file is written and flushed to disk first, and only then listed in a manifest that
// atomically replaces the old one. A crash at any moment leaves the last committed index intact.
// (docs/DESIGN.md has the details.) One process at a time may add documents.
class Index {
 public:
  // Creates an empty index in `dir`, and `dir` if it doesn't exist. Throws std::runtime_error if
  // `dir` already holds an index, std::invalid_argument if the options are invalid.
  static Index create(const std::filesystem::path& dir, IndexOptions options = {});

  // Opens the index in `dir`. Throws std::runtime_error if there is none or it is corrupt.
  static Index open(const std::filesystem::path& dir, IndexOptions options = {});

  // The segments, oldest first. Their DocIds number consecutively across them, in the order the
  // documents were added (see external_id() in segment.hpp).
  std::span<const Segment> segments() const noexcept { return segments_; }
  std::size_t num_docs() const noexcept;

  // Writes `documents` (a batch indexed in memory) as a new segment, then merges segments as the
  // merge policy says. Each new segment is committed before the next merge starts. If this
  // throws, the index is left as it was at the last commit, both on disk and in this object.
  void add(const InvertedIndex& documents);

 private:
  Index(std::filesystem::path dir, IndexOptions options);

  std::filesystem::path segment_path(std::uint64_t number) const;
  void replace_newest(std::size_t count, std::string_view segment_bytes);
  void remove_unused_files() const noexcept;

  std::filesystem::path dir_;
  IndexOptions options_;
  std::uint64_t next_number_ = 1;       // the file number of the next segment written
  std::vector<std::uint64_t> numbers_;  // segments_[i] is in file seg-<numbers_[i]>.seg
  std::vector<Segment> segments_;
};

}  // namespace seekr::index
