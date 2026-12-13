#include "seekr/index/file_io.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <system_error>

namespace seekr::index {
namespace {

std::filesystem::path make_temp_dir(const std::string& name) {
  const std::filesystem::path dir = std::filesystem::path(testing::TempDir()) / name;
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

std::string read_file(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

TEST(MappedFile, MapsTheWholeFile) {
  const std::filesystem::path path = make_temp_dir("seekr_mmap_whole") / "file";
  const std::string contents("binary\0data\xFF", 12);
  std::ofstream(path, std::ios::binary) << contents;
  const MappedFile file(path);
  EXPECT_EQ(file.bytes(), contents);
}

TEST(MappedFile, MapsAnEmptyFile) {
  const std::filesystem::path path = make_temp_dir("seekr_mmap_empty") / "file";
  std::ofstream{path};
  const MappedFile file(path);
  EXPECT_TRUE(file.bytes().empty());
}

TEST(MappedFile, ThrowsNamingTheFile) {
  const std::filesystem::path dir = make_temp_dir("seekr_mmap_missing");
  try {
    const MappedFile file(dir / "missing");
    FAIL() << "expected std::system_error";
  } catch (const std::system_error& error) {
    EXPECT_NE(std::string(error.what()).find("missing"), std::string::npos) << error.what();
  }
  EXPECT_THROW(MappedFile{dir}, std::runtime_error);  // a directory
}

TEST(MappedFile, KeepsItsContentsWhenTheFileIsReplaced) {
  // What lets the index delete or replace a segment file while a search still uses it.
  const std::filesystem::path path = make_temp_dir("seekr_mmap_replace") / "file";
  write_file_atomically(path, "old contents");
  const MappedFile file(path);
  write_file_atomically(path, "new");
  EXPECT_EQ(file.bytes(), "old contents");
  std::filesystem::remove(path);
  EXPECT_EQ(file.bytes(), "old contents");
}

TEST(WriteFileAtomically, CreatesAndReplacesFiles) {
  const std::filesystem::path dir = make_temp_dir("seekr_write_atomic");
  write_file_atomically(dir / "file", "first");
  EXPECT_EQ(read_file(dir / "file"), "first");
  write_file_atomically(dir / "file", std::string("second\0", 7));
  EXPECT_EQ(read_file(dir / "file"), std::string("second\0", 7));
  write_file_atomically(dir / "file", "");
  EXPECT_EQ(read_file(dir / "file"), "");
  EXPECT_FALSE(std::filesystem::exists(dir / "file.tmp"));
}

TEST(WriteFileAtomically, ThrowsIfTheDirectoryIsMissing) {
  const std::filesystem::path dir = make_temp_dir("seekr_write_missing");
  EXPECT_THROW(write_file_atomically(dir / "no" / "file", "x"), std::system_error);
}

}  // namespace
}  // namespace seekr::index
