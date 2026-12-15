#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace seekr::index {

// The integer encodings of Seekr's files: fixed-width little-endian integers, and varints.
//
// Integers are written and read one byte at a time, so a file means the same on any machine
// whatever its byte order. Reading this way also never loads a uint32_t from an address that may
// be misaligned (in a memory-mapped file, any address can be). The loads are spelled out as one
// expression, not a loop: GCC and Clang recognize the expression and emit a single load on x86,
// while GCC misses it in a loop, and the block table is read in the search's inner loop.

inline void put_u32(std::string& out, std::uint32_t value) {
  for (int shift = 0; shift < 32; shift += 8) {
    out.push_back(static_cast<char>((value >> shift) & 0xFFu));
  }
}

inline void put_u64(std::string& out, std::uint64_t value) {
  for (int shift = 0; shift < 64; shift += 8) {
    out.push_back(static_cast<char>((value >> shift) & 0xFFu));
  }
}

// Precondition for both: `bytes` points at 4 (or 8) readable bytes.
inline std::uint32_t load_u32(const char* bytes) noexcept {
  const auto byte = [bytes](int i) { return std::uint32_t{static_cast<unsigned char>(bytes[i])}; };
  return byte(0) | byte(1) << 8 | byte(2) << 16 | byte(3) << 24;
}

inline std::uint64_t load_u64(const char* bytes) noexcept {
  return std::uint64_t{load_u32(bytes)} | std::uint64_t{load_u32(bytes + 4)} << 32;
}

// A varint (LEB128) stores 7 bits per byte, lowest bits first; a byte's high bit says that
// another byte follows. Values below 128 take one byte, below 16384 two, and a uint32_t at most
// five. Posting lists hold mostly small numbers (gaps between DocIds, term frequencies), so this
// is far smaller than 4 bytes each.
inline void put_varint(std::string& out, std::uint32_t value) {
  while (value >= 0x80) {
    out.push_back(static_cast<char>((value & 0x7Fu) | 0x80u));
    value >>= 7;
  }
  out.push_back(static_cast<char>(value));
}

// Decodes the varint at `pos` and moves `pos` past it. Throws std::runtime_error if the varint
// runs past `end` or doesn't fit in 32 bits, so corrupt data can't cause an out-of-bounds read.
inline std::uint32_t read_varint(const char*& pos, const char* end) {
  std::uint32_t value = 0;
  for (int shift = 0;; shift += 7) {
    if (pos == end) throw std::runtime_error("truncated varint");
    const auto byte = static_cast<unsigned char>(*pos++);
    // The fifth byte holds bits 28-31 and must end the varint: a higher bit, or the
    // continuation bit, would not fit.
    if (shift == 28 && byte > 0x0F) throw std::runtime_error("varint does not fit in 32 bits");
    value |= static_cast<std::uint32_t>(byte & 0x7Fu) << shift;
    if ((byte & 0x80u) == 0) return value;
  }
}

// Reads a file's sections front to back. Everything throws std::runtime_error instead of reading
// past the end, so a corrupt count or offset is caught before it is used.
class SectionReader {
 public:
  explicit SectionReader(std::string_view bytes) : rest_(bytes) {}

  std::size_t remaining() const noexcept { return rest_.size(); }

  std::string_view take(std::uint64_t size) {
    if (size > rest_.size()) throw std::runtime_error("truncated file");
    const std::string_view section = rest_.substr(0, size);
    rest_.remove_prefix(size);
    return section;
  }

  std::uint32_t u32() { return load_u32(take(4).data()); }
  std::uint64_t u64() { return load_u64(take(8).data()); }

 private:
  std::string_view rest_;
};

}  // namespace seekr::index
