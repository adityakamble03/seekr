#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>

#include "seekr/index/file_io.hpp"

namespace seekr::dense {

// A running hash of a list of document ids: 64-bit FNV-1a over each id followed by a newline.
// Vector files hold it, so that a file made from another corpus, or in another order, is noticed
// instead of giving every document the wrong vector.
class IdHash {
 public:
  void add(std::string_view id) noexcept;
  std::uint64_t value() const noexcept { return hash_; }

  friend bool operator==(const IdHash&, const IdHash&) = default;

 private:
  std::uint64_t hash_ = 0xCBF29CE484222325u;
};

// The vectors of a corpus's documents, or of a list of queries, in a ".f32" file, as
// scripts/embed.py and seekr-embed write it (embed.py describes the format). The file is mapped
// into memory.
class VectorFile {
 public:
  // Throws std::runtime_error, naming the file, if it can't be read or isn't a vector file.
  explicit VectorFile(const std::filesystem::path& path);

  std::size_t size() const noexcept { return size_; }  // number of vectors
  std::size_t dim() const noexcept { return dim_; }
  std::uint64_t id_hash() const noexcept { return id_hash_; }  // see IdHash

  // All vectors one after another, and the i-th. Precondition: i < size().
  std::span<const float> vectors() const noexcept;
  std::span<const float> operator[](std::size_t i) const noexcept {
    return vectors().subspan(i * dim_, dim_);
  }

 private:
  index::MappedFile file_;
  std::size_t size_ = 0;
  std::size_t dim_ = 0;
  std::uint64_t id_hash_ = 0;
};

// Writes such a file. Throws std::invalid_argument if vectors.size() is not a multiple of `dim`,
// std::system_error if the file can't be written.
void write_vector_file(const std::filesystem::path& path, std::span<const float> vectors,
                       std::size_t dim, const IdHash& ids);

}  // namespace seekr::dense
