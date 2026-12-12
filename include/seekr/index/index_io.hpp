#pragma once

#include <filesystem>
#include <string>
#include <string_view>

#include "seekr/index/inverted_index.hpp"

namespace seekr::index {

// Seekr's first index format: one uncompressed file, read fully into memory. (Compressed,
// memory-mapped segments replace it later.) All integers are 32-bit little-endian:
//
//   "SEEKRIDX"  format version (1)
//   num_docs,  then for each DocId in order:  id length, id bytes
//   num_terms, then for each term in byte order:
//              term length, term bytes, df, df DocIds, df frequencies
//
// Terms are written sorted, so the same index always produces the same bytes.
inline constexpr std::string_view kIndexFileName = "index.bin";

std::string serialize(const InvertedIndex& index);

// Throws std::runtime_error if `bytes` is not a well-formed index, including when it is
// truncated or has trailing bytes. Every count is checked against the bytes remaining before
// anything is allocated for it, so a corrupt count cannot cause a huge allocation.
InvertedIndex deserialize(std::string_view bytes);

// Writes `dir`/index.bin, creating `dir` if needed. The data goes to a temporary file that is
// then renamed over index.bin; on POSIX the rename is atomic, so a crash mid-write never leaves
// a half-written index.bin behind. Throws std::runtime_error (or std::filesystem::filesystem_error,
// which derives from it) on I/O failure.
void write_index(const InvertedIndex& index, const std::filesystem::path& dir);

// Reads an index written by write_index(). Throws std::runtime_error if it is missing or corrupt.
InvertedIndex read_index(const std::filesystem::path& dir);

}  // namespace seekr::index
