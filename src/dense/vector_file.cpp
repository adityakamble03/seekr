#include "seekr/dense/vector_file.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

#include "seekr/index/encoding.hpp"
#include "seekr/index/file_io.hpp"

namespace seekr::dense {
namespace {

constexpr std::string_view kMagic = "SEEKRF32";
constexpr std::uint32_t kFormatVersion = 1;
// A multiple of 4, and a mapped file starts at a page boundary: the floats after the header are
// aligned, so they can be used where they are.
constexpr std::size_t kHeaderBytes = 32;

static_assert(std::endian::native == std::endian::little && sizeof(float) == 4,
              "vector files hold little-endian 32-bit floats");

}  // namespace

void IdHash::add(std::string_view id) noexcept {
  constexpr std::uint64_t kPrime = 0x100000001B3u;
  for (const char byte : id) hash_ = (hash_ ^ static_cast<unsigned char>(byte)) * kPrime;
  hash_ = (hash_ ^ '\n') * kPrime;
}

VectorFile::VectorFile(const std::filesystem::path& path) : file_(path) {
  index::SectionReader in(file_.bytes());
  try {
    if (in.remaining() < kMagic.size() || in.take(kMagic.size()) != kMagic) {
      throw std::runtime_error("not a vector file");
    }
    if (const std::uint32_t version = in.u32(); version != kFormatVersion) {
      throw std::runtime_error(
          std::format("vector file format version {}, expected {}", version, kFormatVersion));
    }
    dim_ = in.u32();
    size_ = in.u64();
    id_hash_ = in.u64();
    // Divided, not multiplied, so that a corrupt size can't overflow.
    const std::size_t row_bytes = dim_ * sizeof(float);
    if (dim_ == 0 || in.remaining() % row_bytes != 0 || in.remaining() / row_bytes != size_) {
      throw std::runtime_error("the file's size doesn't match its header");
    }
  } catch (const std::runtime_error& error) {
    throw std::runtime_error(path.string() + ": " + error.what());
  }
}

std::span<const float> VectorFile::vectors() const noexcept {
  const std::string_view bytes = file_.bytes().substr(kHeaderBytes);
  return {reinterpret_cast<const float*>(bytes.data()), size_ * dim_};
}

void write_vector_file(const std::filesystem::path& path, std::span<const float> vectors,
                       std::size_t dim, const IdHash& ids) {
  if (dim == 0 || vectors.size() % dim != 0) {
    throw std::invalid_argument(std::format("vectors must have {} dimensions", dim));
  }
  std::string out;
  out.reserve(kHeaderBytes + vectors.size_bytes());
  out.append(kMagic);
  index::put_u32(out, kFormatVersion);
  index::put_u32(out, static_cast<std::uint32_t>(dim));
  index::put_u64(out, vectors.size() / dim);
  index::put_u64(out, ids.value());
  out.append(reinterpret_cast<const char*>(vectors.data()), vectors.size_bytes());
  index::write_file_atomically(path, out);
}

}  // namespace seekr::dense
