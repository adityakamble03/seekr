#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <string_view>
#include <vector>

namespace seekr::dense {

// Turns text into vectors with the all-MiniLM-L6-v2 model, giving the same vectors as
// scripts/embed.py (up to float rounding), so that queries and new documents can be embedded
// without Python. ONNX Runtime does the neural network; tokenization and pooling are Seekr's.
//
// It needs a build with -DSEEKR_ONNX=ON. Without it, the constructor throws.
class Embedder {
 public:
  // How much of a text the model reads, in tokens, including [CLS] and [SEP].
  static constexpr std::size_t kMaxTokens = 256;

  // Loads model.onnx and vocab.txt from `model_dir` (see scripts/get_data.py). Throws
  // std::runtime_error if that fails.
  explicit Embedder(const std::filesystem::path& model_dir);
  ~Embedder();
  Embedder(Embedder&&) noexcept;
  Embedder& operator=(Embedder&&) noexcept;

  std::size_t dim() const noexcept;

  // The normalized vector of `text`. Any number of threads may call this at once.
  std::vector<float> embed(std::string_view text) const;

 private:
  struct Model;  // keeps ONNX Runtime's headers out of this one
  std::unique_ptr<const Model> model_;
};

}  // namespace seekr::dense
