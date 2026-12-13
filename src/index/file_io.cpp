#include "seekr/index/file_io.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace seekr::index {
namespace {

[[noreturn]] void throw_errno(const std::string& what) {
  throw std::system_error(errno, std::generic_category(), what);
}

// Owns a POSIX file descriptor and closes it when it goes out of scope, so no error path leaks
// one.
class FileDescriptor {
 public:
  explicit FileDescriptor(int fd) noexcept : fd_(fd) {}
  ~FileDescriptor() {
    if (fd_ >= 0) ::close(fd_);
  }
  FileDescriptor(const FileDescriptor&) = delete;
  FileDescriptor& operator=(const FileDescriptor&) = delete;

  int get() const noexcept { return fd_; }

  // Closes it now and returns close()'s result: for a file that was written, a failing close
  // can mean that the data didn't make it to disk.
  int close() noexcept {
    const int result = ::close(fd_);
    fd_ = -1;
    return result;
  }

 private:
  int fd_;
};

}  // namespace

MappedFile::MappedFile(const std::filesystem::path& path) {
  const FileDescriptor file(::open(path.c_str(), O_RDONLY | O_CLOEXEC));
  if (file.get() < 0) throw_errno("cannot open " + path.string());
  struct stat info {};
  if (::fstat(file.get(), &info) != 0) throw_errno("cannot stat " + path.string());
  if (!S_ISREG(info.st_mode)) throw std::runtime_error(path.string() + " is not a regular file");

  size_ = static_cast<std::size_t>(info.st_size);
  if (size_ == 0) return;
  // MAP_PRIVATE + PROT_READ: a read-only view; the mapping outlives the descriptor.
  void* const address = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, file.get(), 0);
  if (address == MAP_FAILED) throw_errno("cannot map " + path.string());
  address_ = address;
}

MappedFile::~MappedFile() {
  if (address_ != nullptr) ::munmap(address_, size_);
}

void write_file_atomically(const std::filesystem::path& path, std::string_view bytes) {
  std::filesystem::path temp_path = path;
  temp_path += ".tmp";
  {
    FileDescriptor file(::open(temp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644));
    if (file.get() < 0) throw_errno("cannot create " + temp_path.string());
    std::string_view rest = bytes;
    while (!rest.empty()) {  // write() may write less than asked for
      const ssize_t written = ::write(file.get(), rest.data(), rest.size());
      if (written < 0) {
        if (errno == EINTR) continue;  // interrupted by a signal before writing anything
        throw_errno("cannot write " + temp_path.string());
      }
      rest.remove_prefix(static_cast<std::size_t>(written));
    }
    if (::fsync(file.get()) != 0) throw_errno("cannot flush " + temp_path.string());
    if (file.close() != 0) throw_errno("cannot close " + temp_path.string());
  }
  std::filesystem::rename(temp_path, path);

  // The rename changed the directory; it is durable only once the directory is flushed too.
  const std::filesystem::path dir = path.has_parent_path() ? path.parent_path() : ".";
  const FileDescriptor directory(::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  if (directory.get() < 0 || ::fsync(directory.get()) != 0) {
    throw_errno("cannot flush directory " + dir.string());
  }
}

}  // namespace seekr::index
