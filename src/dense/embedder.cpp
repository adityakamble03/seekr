#include "seekr/dense/embedder.hpp"

#include <cstddef>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifdef SEEKR_ONNX

#include <onnxruntime_cxx_api.h>

#include <array>
#include <cstdint>
#include <span>

#include "seekr/dense/bert_tokenizer.hpp"
#include "seekr/dense/distance.hpp"

namespace seekr::dense {
namespace {

Ort::SessionOptions session_options() {
  Ort::SessionOptions options;
  // One thread per embed() call. Calls run in parallel instead: a server has several queries to
  // embed at once, and a query is too short to gain from more threads.
  options.SetIntraOpNumThreads(1);
  options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  return options;
}

}  // namespace

struct Embedder::Model {
  explicit Model(const std::filesystem::path& model_dir)
      : tokenizer(BertTokenizer::open(model_dir / "vocab.txt")),
        session(environment, (model_dir / "model.onnx").c_str(), session_options()) {
    // The output's shape is (batch, tokens, dimensions); only the last is fixed.
    const std::vector<std::int64_t> shape =
        session.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (shape.size() != 3 || shape[2] <= 0) {
      throw std::runtime_error((model_dir / "model.onnx").string() + ": unexpected output shape");
    }
    dim = static_cast<std::size_t>(shape[2]);
  }

  Ort::Env environment{ORT_LOGGING_LEVEL_WARNING, "seekr"};
  BertTokenizer tokenizer;
  // Run() isn't const, but is documented to be safe to call from several threads at once.
  mutable Ort::Session session;
  std::size_t dim = 0;
};

Embedder::Embedder(const std::filesystem::path& model_dir)
    : model_(std::make_unique<const Model>(model_dir)) {}

std::size_t Embedder::dim() const noexcept { return model_->dim; }

std::vector<float> Embedder::embed(std::string_view text) const {
  std::vector<std::int64_t> tokens = model_->tokenizer.encode(text, kMaxTokens);
  // The mask tells real tokens from padding, and the types tell two joined texts apart. Here
  // there is a single text and no padding.
  std::vector<std::int64_t> mask(tokens.size(), 1);
  std::vector<std::int64_t> types(tokens.size(), 0);

  const std::array<std::int64_t, 2> shape{1, static_cast<std::int64_t>(tokens.size())};
  const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  const auto tensor = [&](std::vector<std::int64_t>& values) {
    return Ort::Value::CreateTensor<std::int64_t>(memory, values.data(), values.size(),
                                                  shape.data(), shape.size());
  };
  const std::array<const char*, 3> input_names{"input_ids", "attention_mask", "token_type_ids"};
  const std::array<Ort::Value, 3> inputs{tensor(tokens), tensor(mask), tensor(types)};
  const char* const output_name = "last_hidden_state";
  const std::vector<Ort::Value> outputs = model_->session.Run(
      Ort::RunOptions{nullptr}, input_names.data(), inputs.data(), inputs.size(), &output_name, 1);

  // The network gives one vector per token. The model's authors trained it with their mean as
  // the text's vector. normalize() makes the division by the number of tokens unnecessary.
  const std::span<const float> token_vectors(outputs[0].GetTensorData<float>(),
                                             tokens.size() * dim());
  std::vector<float> result(dim(), 0.0f);
  for (std::size_t i = 0; i < token_vectors.size(); ++i) result[i % dim()] += token_vectors[i];
  normalize(result);
  return result;
}

}  // namespace seekr::dense

#else

namespace seekr::dense {

struct Embedder::Model {};

Embedder::Embedder(const std::filesystem::path&) {
  throw std::runtime_error(
      "this build can't run the embedding model; configure it with -DSEEKR_ONNX=ON");
}

// Never called: no Embedder can exist.
std::size_t Embedder::dim() const noexcept { return 0; }
std::vector<float> Embedder::embed(std::string_view) const { return {}; }

}  // namespace seekr::dense

#endif

namespace seekr::dense {

Embedder::~Embedder() = default;
Embedder::Embedder(Embedder&&) noexcept = default;
Embedder& Embedder::operator=(Embedder&&) noexcept = default;

}  // namespace seekr::dense
