#include "seekr/dense/embedder.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <future>
#include <stdexcept>
#include <string>
#include <vector>

#include "seekr/corpus.hpp"
#include "seekr/dense/distance.hpp"
#include "seekr/dense/vector_file.hpp"

namespace seekr::dense {
namespace {

#ifdef SEEKR_ONNX

// These need the 90 MB model: python3 scripts/get_data.py model.
class EmbedderTest : public testing::Test {
 protected:
  void SetUp() override {
    if (!std::filesystem::exists(model_dir_ / "model.onnx")) GTEST_SKIP() << "no model";
  }

  std::filesystem::path model_dir_ = SEEKR_TEST_MODEL_DIR;
};

// reference.f32 is what scripts/embed.py wrote for texts.jsonl: a title and a text, accents,
// several scripts, an empty text, and one that is longer than the model reads.
TEST_F(EmbedderTest, GivesTheSameVectorsAsThePythonScript) {
  const std::filesystem::path dir = std::filesystem::path(SEEKR_TEST_DATA_DIR) / "embeddings";
  const Embedder embedder(model_dir_);
  const VectorFile reference(dir / "reference.f32");
  ASSERT_EQ(embedder.dim(), reference.dim());
  std::size_t i = 0;
  for_each_document(dir / "texts.jsonl", [&](const CorpusDocument& document) {
    const std::vector<float> vector = embedder.embed(searchable_text(document));
    ASSERT_EQ(vector.size(), reference.dim());
    for (std::size_t d = 0; d < vector.size(); ++d) {
      ASSERT_NEAR(vector[d], reference[i][d], 1e-5f) << document.id << ", dimension " << d;
    }
    ++i;
  });
  EXPECT_EQ(i, reference.size());
}

TEST_F(EmbedderTest, SeveralThreadsCanEmbedAtOnce) {
  const Embedder embedder(model_dir_);
  const std::vector<float> expected = embedder.embed("one query");
  std::vector<std::future<std::vector<float>>> results;
  for (int i = 0; i < 8; ++i) {
    results.push_back(std::async(std::launch::async, [&] { return embedder.embed("one query"); }));
  }
  for (auto& result : results) EXPECT_EQ(result.get(), expected);
}

TEST(Embedder, RejectsADirectoryWithoutAModel) {
  EXPECT_THROW(Embedder("/no/such/directory"), std::runtime_error);
}

#else

TEST(Embedder, SaysThatTheBuildHasNoOnnxRuntime) {
  try {
    const Embedder embedder("data/model");
    FAIL() << "expected an exception";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string(error.what()).find("-DSEEKR_ONNX=ON"), std::string::npos);
  }
}

#endif

}  // namespace
}  // namespace seekr::dense
