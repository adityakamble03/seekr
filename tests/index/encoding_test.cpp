#include "seekr/index/encoding.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace seekr::index {
namespace {

std::string varint(std::uint32_t value) {
  std::string out;
  put_varint(out, value);
  return out;
}

// Decodes one varint from exactly `bytes` (copied into a buffer of exactly that size, so the
// AddressSanitizer build catches any read past the end) and checks it used all of them.
std::uint32_t decode(const std::string& bytes) {
  const std::vector<char> buffer(bytes.begin(), bytes.end());
  const char* pos = buffer.data();
  const std::uint32_t value = read_varint(pos, buffer.data() + buffer.size());
  EXPECT_EQ(pos, buffer.data() + buffer.size()) << "the varint didn't end where expected";
  return value;
}

TEST(FixedWidth, WritesLittleEndian) {
  std::string out;
  put_u32(out, 0x04030201u);
  put_u64(out, 0x0C0B0A0908070605u);
  EXPECT_EQ(out, "\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0A\x0B\x0C");
  EXPECT_EQ(load_u32(out.data()), 0x04030201u);
  EXPECT_EQ(load_u64(out.data() + 4), 0x0C0B0A0908070605u);
}

TEST(FixedWidth, RoundTripsBytesWithTheHighBitSet) {
  // char is signed on x86: a byte >= 0x80 must not be sign-extended when it is read back.
  std::string out;
  put_u32(out, 0xFFFFFFFFu);
  put_u32(out, 0x80808080u);
  put_u64(out, std::numeric_limits<std::uint64_t>::max());
  EXPECT_EQ(load_u32(out.data()), 0xFFFFFFFFu);
  EXPECT_EQ(load_u32(out.data() + 4), 0x80808080u);
  EXPECT_EQ(load_u64(out.data() + 8), std::numeric_limits<std::uint64_t>::max());
}

TEST(Varint, StoresSevenBitsPerByteLowestFirst) {
  EXPECT_EQ(varint(0), std::string(1, '\0'));
  EXPECT_EQ(varint(1), "\x01");
  EXPECT_EQ(varint(127), "\x7F");
  EXPECT_EQ(varint(128), "\x80\x01");
  EXPECT_EQ(varint(300), "\xAC\x02");  // 300 = 0b10'0101100: 0101100 + continuation, then 10
  EXPECT_EQ(varint(std::numeric_limits<std::uint32_t>::max()), "\xFF\xFF\xFF\xFF\x0F");
}

TEST(Varint, TakesOneMoreByteAtEachPowerOf128) {
  for (std::uint32_t bytes = 1; bytes < 5; ++bytes) {
    const std::uint32_t limit = std::uint32_t{1} << (7 * bytes);  // 128, 16384, 2^21, 2^28
    EXPECT_EQ(varint(limit - 1).size(), bytes) << limit - 1;
    EXPECT_EQ(varint(limit).size(), bytes + 1) << limit;
  }
}

TEST(Varint, RoundTrips) {
  std::vector<std::uint32_t> values{
      0, 1, 127, 128, 16383, 16384, std::numeric_limits<std::uint32_t>::max()};
  std::mt19937 rng(1);
  for (int i = 0; i < 1000; ++i) {
    // Random values of every size: a random number of random low bits.
    const auto bits = std::uniform_int_distribution<int>(0, 32)(rng);
    const std::uint32_t value = bits == 0 ? 0 : static_cast<std::uint32_t>(rng()) >> (32 - bits);
    values.push_back(value);
  }
  for (const std::uint32_t value : values) EXPECT_EQ(decode(varint(value)), value);
}

TEST(Varint, ReadsOneAfterAnother) {
  const std::string bytes = varint(5) + varint(1'000'000) + varint(0);
  const char* pos = bytes.data();
  const char* end = bytes.data() + bytes.size();
  EXPECT_EQ(read_varint(pos, end), 5u);
  EXPECT_EQ(read_varint(pos, end), 1'000'000u);
  EXPECT_EQ(read_varint(pos, end), 0u);
  EXPECT_EQ(pos, end);
}

TEST(Varint, RejectsTruncatedVarints) {
  EXPECT_THROW(decode(""), std::runtime_error);
  EXPECT_THROW(decode("\x80"), std::runtime_error);  // a continuation bit, then nothing
  const std::string max = varint(std::numeric_limits<std::uint32_t>::max());
  for (std::size_t size = 0; size < max.size(); ++size) {
    EXPECT_THROW(decode(max.substr(0, size)), std::runtime_error) << size;
  }
}

TEST(Varint, RejectsVarintsThatOverflow32Bits) {
  EXPECT_THROW(decode("\xFF\xFF\xFF\xFF\x10"), std::runtime_error);      // bit 32
  EXPECT_THROW(decode("\xFF\xFF\xFF\xFF\x8F\x01"), std::runtime_error);  // a sixth byte
}

}  // namespace
}  // namespace seekr::index
