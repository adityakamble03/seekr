#include "seekr/index/index_io.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include "seekr/index/inverted_index.hpp"

namespace seekr::index {
namespace {

InvertedIndex make_index() {
  InvertedIndex index;
  index.add_document("doc-α", "The quick brown fox jumps over the lazy dog");
  index.add_document("", "");  // an empty id and an empty document are both allowed
  index.add_document("42", "Quick foxes, lazy dogs: the fox and the dog");
  return index;
}

void expect_same_index(const InvertedIndex& actual, const InvertedIndex& expected) {
  ASSERT_EQ(actual.num_docs(), expected.num_docs());
  for (DocId doc = 0; doc < expected.num_docs(); ++doc) {
    EXPECT_EQ(actual.external_id(doc), expected.external_id(doc));
    EXPECT_EQ(actual.doc_length(doc), expected.doc_length(doc));
  }
  EXPECT_EQ(actual.total_length(), expected.total_length());
  EXPECT_EQ(actual.dictionary(), expected.dictionary());
}

// A fresh, empty directory under GoogleTest's temporary directory.
std::filesystem::path make_temp_dir(const std::string& name) {
  const std::filesystem::path dir = std::filesystem::path(testing::TempDir()) / name;
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

TEST(Serialize, RoundTripsAnIndex) {
  const InvertedIndex index = make_index();
  expect_same_index(deserialize(serialize(index)), index);
}

TEST(Serialize, RoundTripsAnEmptyIndex) {
  const InvertedIndex empty;
  expect_same_index(deserialize(serialize(empty)), empty);
}

TEST(Serialize, StartsWithTheMagicNumberAndVersion) {
  EXPECT_EQ(serialize(InvertedIndex{}), std::string("SEEKRIDX\x01\0\0\0"
                                                    "\0\0\0\0"
                                                    "\0\0\0\0",
                                                    20));
}

TEST(Serialize, SameContentsGiveTheSameBytes) {
  // `copy` is reassembled from a sorted file, so its hash map was filled in a different order
  // than `index`'s; the bytes must not depend on that.
  const InvertedIndex index = make_index();
  const std::string bytes = serialize(index);
  const InvertedIndex copy = deserialize(bytes);
  EXPECT_EQ(serialize(copy), bytes);
}

TEST(Deserialize, RejectsOtherFiles) {
  EXPECT_THROW(deserialize(""), std::runtime_error);
  EXPECT_THROW(deserialize("SEEKR"), std::runtime_error);
  EXPECT_THROW(deserialize("{\"_id\": \"not an index\"}"), std::runtime_error);
}

TEST(Deserialize, RejectsOtherFormatVersions) {
  std::string bytes = serialize(make_index());
  bytes[8] = 2;  // the version's low byte
  EXPECT_THROW(deserialize(bytes), std::runtime_error);
}

TEST(Deserialize, RejectsEveryTruncation) {
  const std::string bytes = serialize(make_index());
  for (std::size_t size = 0; size < bytes.size(); ++size) {
    EXPECT_THROW(deserialize(bytes.substr(0, size)), std::runtime_error) << size;
  }
}

TEST(Deserialize, RejectsTrailingBytes) {
  EXPECT_THROW(deserialize(serialize(make_index()) + '\0'), std::runtime_error);
}

TEST(Deserialize, RejectsHugeCountsWithoutAllocatingForThem) {
  // Claims 2^32 - 1 documents in a 20-byte file. The count must be rejected up front: trusting
  // it would allocate ~128 GiB of std::string before the first id is read.
  const std::string bytes(
      "SEEKRIDX\x01\0\0\0"
      "\xFF\xFF\xFF\xFF"
      "\0\0\0\0",
      20);
  EXPECT_THROW(deserialize(bytes), std::runtime_error);
}

TEST(Deserialize, RejectsIndexesThatBreakInvariants) {
  // One document "a"; one term "x" whose posting list points at document 1, which doesn't exist.
  const std::string bytes(
      "SEEKRIDX\x01\0\0\0"
      "\x01\0\0\0"
      "\x01\0\0\0"
      "a"
      "\x01\0\0\0"
      "\x01\0\0\0"
      "x"
      "\x01\0\0\0"
      "\x01\0\0\0"
      "\x01\0\0\0",
      8 + 4 + 4 + 4 + 1 + 4 + 4 + 1 + 4 + 4 + 4);
  EXPECT_THROW(deserialize(bytes), std::runtime_error);
}

TEST(Deserialize, SurvivesAnySingleCorruptByte) {
  // Flipping any one byte must give either an index or std::runtime_error: never a crash, an
  // out-of-bounds read (the ASan build checks), or a different exception such as bad_alloc.
  const std::string bytes = serialize(make_index());
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    std::string corrupt = bytes;
    corrupt[i] = static_cast<char>(corrupt[i] ^ 0xFF);
    try {
      deserialize(corrupt);
    } catch (const std::runtime_error&) {
      // rejected: fine
    }
  }
}

TEST(IndexFiles, WriteThenReadGivesTheSameIndex) {
  const std::filesystem::path dir = make_temp_dir("seekr_index_io_roundtrip") / "nested";
  const InvertedIndex index = make_index();
  write_index(index, dir);  // creates the missing directory
  EXPECT_TRUE(std::filesystem::exists(dir / kIndexFileName));
  EXPECT_FALSE(std::filesystem::exists(dir / "index.bin.tmp"));
  expect_same_index(read_index(dir), index);

  // Writing again replaces the old index.
  const InvertedIndex empty;
  write_index(empty, dir);
  expect_same_index(read_index(dir), empty);
}

TEST(IndexFiles, ReadingAMissingIndexThrows) {
  const std::filesystem::path dir = make_temp_dir("seekr_index_io_missing");
  EXPECT_THROW(read_index(dir), std::runtime_error);
  EXPECT_THROW(read_index(dir / "no_such_dir"), std::runtime_error);
}

TEST(IndexFiles, ReadingACorruptIndexNamesTheFile) {
  const std::filesystem::path dir = make_temp_dir("seekr_index_io_corrupt");
  std::ofstream(dir / kIndexFileName) << "garbage";
  try {
    read_index(dir);
    FAIL() << "expected std::runtime_error";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string(error.what()).find(kIndexFileName), std::string::npos) << error.what();
  }
}

}  // namespace
}  // namespace seekr::index
