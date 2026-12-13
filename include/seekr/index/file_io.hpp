#pragma once

#include <cstddef>
#include <filesystem>
#include <string_view>

namespace seekr::index {

// A whole file mapped read-only into memory with POSIX mmap. Nothing is read up front: the OS
// loads pages when they are first touched and may drop them again under memory pressure. So
// opening costs the same for any file size, a query reads only the parts of an index it touches,
// and processes that map the same file share one copy of it in the page cache.
class MappedFile {
 public:
  // Throws std::system_error (a std::runtime_error) naming the file if it can't be opened or
  // mapped, or std::runtime_error if it isn't a regular file.
  explicit MappedFile(const std::filesystem::path& path);
  ~MappedFile();

  // Neither copied nor moved: the mapping belongs to exactly one object, which unmaps it once.
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;

  // Valid for the lifetime of this object. Deleting or renaming the file meanwhile is fine: the
  // mapping keeps the old contents (but the file must not be changed in place).
  std::string_view bytes() const noexcept { return {static_cast<const char*>(address_), size_}; }

 private:
  void* address_ = nullptr;  // stays nullptr for an empty file: mmap can't map 0 bytes
  std::size_t size_ = 0;
};

// Replaces the file at `path` with `bytes` such that a crash or power cut at any moment leaves
// either the old file or the complete new one, never a partial file. It writes `path`.tmp,
// flushes it to disk (fsync), renames it over `path` (atomic on POSIX), then fsyncs the
// directory, so that the rename itself is on disk when this returns. Throws std::system_error.
void write_file_atomically(const std::filesystem::path& path, std::string_view bytes);

}  // namespace seekr::index
