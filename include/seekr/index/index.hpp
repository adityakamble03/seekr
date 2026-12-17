#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "seekr/dense/hnsw.hpp"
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

// An index in a directory: immutable segment files such as seg-000001.seg, optionally a vector
// index (an HnswIndex) over all documents such as vec-000002.hnsw, and manifest.json, which lists
// the live files. Writing a new manifest is the commit point: the other files are written and
// flushed to disk first, and only then listed in a manifest that atomically replaces the old
// one. A crash at any moment leaves the last committed index intact. (docs/DESIGN.md has the
// details.) One process at a time may add documents.
class Index {
 public:
  // Creates an empty index in `dir`, and `dir` if it doesn't exist. Throws std::runtime_error if
  // `dir` already holds an index, std::invalid_argument if the options are invalid.
  static Index create(const std::filesystem::path& dir, IndexOptions options = {});

  // Opens the index in `dir`. Throws std::runtime_error if there is none or it is corrupt.
  static Index open(const std::filesystem::path& dir, IndexOptions options = {});

  // The segments, oldest first. Their DocIds number consecutively across them, in the order the
  // documents were added (see find_document() in segment.hpp).
  std::span<const Segment> segments() const noexcept { return segments_; }
  std::size_t num_docs() const noexcept;

  // Whether the documents have vectors, and their vector index: vector d belongs to document d.
  // It is read from its file here, not when the index is opened, since a lexical search doesn't
  // need it. Throws std::runtime_error if the file is corrupt or there are no vectors.
  bool has_vectors() const noexcept { return manifest_.vectors.has_value(); }
  dense::HnswIndex load_vectors() const;

  // Writes the documents of `segments` (built in memory) as one new segment, then merges segments
  // as the merge policy says. Each new segment is committed before the next merge starts.
  //
  // `vectors`, if not null, must hold the vectors of all documents, old and new. It replaces the
  // stored vector index in the same commit as the new documents, so the two always match. Either
  // all documents have vectors or none: once an index has vectors, adding documents needs them.
  // Throws std::invalid_argument otherwise, std::length_error if there are too many documents.
  //
  // If this throws, the index is left as it was at the last commit, on disk and in this object.
  void add(std::span<const Segment> segments, const dense::HnswIndex* vectors = nullptr);
  void add(const InvertedIndex& documents, const dense::HnswIndex* vectors = nullptr);

 private:
  // What manifest.json holds. A file's name contains its number, which is never reused, so a
  // file name always means the same contents.
  struct Manifest {
    std::uint64_t next_file = 1;          // the number of the next file written
    std::vector<std::uint64_t> segments;  // the live segments, in DocId order
    std::optional<std::uint64_t> vectors;
  };

  Index(std::filesystem::path dir, IndexOptions options);

  static void write_manifest(const std::filesystem::path& dir, const Manifest& manifest);
  static Manifest read_manifest(const std::filesystem::path& path);
  void commit(std::size_t replaced, std::string_view segment_bytes,
              const dense::HnswIndex* vectors);
  void remove_unused_files() const noexcept;

  std::filesystem::path dir_;
  IndexOptions options_;
  Manifest manifest_;              // as on disk
  std::vector<Segment> segments_;  // the files that manifest_.segments lists
};

}  // namespace seekr::index
