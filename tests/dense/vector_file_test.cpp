#include "seekr/dense/vector_file.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "seekr/corpus.hpp"
#include "seekr/dense/distance.hpp"
#include "seekr/index/file_io.hpp"

namespace seekr::dense {
namespace {

// A fresh path in the temporary directory, removed at the end.
class VectorFileTest : public testing::Test {
 protected:
  ~VectorFileTest() override { std::filesystem::remove(path_); }

  std::filesystem::path path_ =
      std::filesystem::path(testing::TempDir()) /
      (std::string(testing::UnitTest::GetInstance()->current_test_info()->name()) + ".f32");
};

TEST_F(VectorFileTest, ReadsWhatWasWritten) {
  const std::vector<float> vectors{1.0f, 2.0f, 3.0f, -4.0f, 5.5f, 0.0f};
  IdHash ids;
  ids.add("a");
  ids.add("b");
  write_vector_file(path_, vectors, 3, ids);

  const VectorFile file(path_);
  EXPECT_EQ(file.size(), 2u);
  EXPECT_EQ(file.dim(), 3u);
  EXPECT_EQ(file.id_hash(), ids.value());
  EXPECT_EQ(std::vector(file.vectors().begin(), file.vectors().end()), vectors);
  EXPECT_EQ(file[1][0], -4.0f);
  EXPECT_EQ(file[1].size(), 3u);
}

TEST_F(VectorFileTest, HoldsNoVectorsAtAll) {
  write_vector_file(path_, {}, 384, IdHash());
  const VectorFile file(path_);
  EXPECT_EQ(file.size(), 0u);
  EXPECT_TRUE(file.vectors().empty());
}

TEST_F(VectorFileTest, RejectsVectorsThatDoNotFitTheDimension) {
  const std::vector<float> vectors(5, 1.0f);
  EXPECT_THROW(write_vector_file(path_, vectors, 3, IdHash()), std::invalid_argument);
  EXPECT_THROW(write_vector_file(path_, vectors, 0, IdHash()), std::invalid_argument);
}

TEST_F(VectorFileTest, RejectsDamagedFiles) {
  write_vector_file(path_, std::vector<float>(6, 1.0f), 3, IdHash());
  const std::string good(index::MappedFile(path_).bytes());
  const auto expect_rejected = [&](const std::string& bytes) {
    index::write_file_atomically(path_, bytes);
    EXPECT_THROW(VectorFile{path_}, std::runtime_error);
  };
  for (std::size_t size = 0; size < good.size(); ++size) expect_rejected(good.substr(0, size));
  expect_rejected(good + std::string(4, '\0'));
  // Every byte of the magic number, the version, the dimension and the size matters.
  for (std::size_t i = 0; i < 24; ++i) {
    std::string bad = good;
    bad[i] = static_cast<char>(bad[i] ^ 0x41);
    expect_rejected(bad);
  }
  // A size that overflows when multiplied by the bytes per row: (2^62 + 2) * 4 = 8 (mod 2^64).
  write_vector_file(path_, std::vector<float>(2, 1.0f), 1, IdHash());
  std::string huge(index::MappedFile(path_).bytes());
  huge[23] = 0x40;
  expect_rejected(huge);
  EXPECT_THROW(VectorFile{"/no/such/file"}, std::runtime_error);
}

TEST(IdHash, DependsOnTheIdsAndTheirOrder) {
  const auto hash = [](std::initializer_list<std::string_view> ids) {
    IdHash result;
    for (const std::string_view id : ids) result.add(id);
    return result.value();
  };
  EXPECT_EQ(hash({"1", "2"}), hash({"1", "2"}));
  EXPECT_NE(hash({"1", "2"}), hash({"2", "1"}));
  EXPECT_NE(hash({"1", "2"}), hash({"12"}));
  EXPECT_NE(hash({"1"}), hash({"1", ""}));
}

// The file that scripts/embed.py wrote for tests/data/embeddings/texts.jsonl.
TEST(VectorFile, ReadsFilesWrittenByThePythonScript) {
  const std::filesystem::path dir = std::filesystem::path(SEEKR_TEST_DATA_DIR) / "embeddings";
  IdHash ids;
  std::size_t count = 0;
  for_each_document(dir / "texts.jsonl", [&](const CorpusDocument& document) {
    ids.add(document.id);
    ++count;
  });
  const VectorFile file(dir / "reference.f32");
  EXPECT_EQ(file.size(), count);
  EXPECT_EQ(file.dim(), 384u);
  EXPECT_EQ(file.id_hash(), ids.value());
  for (std::size_t i = 0; i < file.size(); ++i) {
    EXPECT_NEAR(dot_scalar(file[i].data(), file[i].data(), file.dim()), 1.0f, 1e-5f);
  }
}

}  // namespace
}  // namespace seekr::dense
