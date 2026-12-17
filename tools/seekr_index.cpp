// seekr-index: builds an index from a corpus in BEIR's JSONL format.
//
//   seekr-index <corpus.jsonl> <out_dir> [--segment-docs N] [--embeddings FILE.f32] [--threads N]
//
// Creates an index in <out_dir> (which must not hold one already) and prints statistics to
// stderr. Documents are indexed in memory in batches of --segment-docs (default 100000); each
// batch becomes a segment, and segments are merged as the merge policy says. --embeddings adds the
// documents' vectors (from scripts/embed.py or seekr-embed), for semantic and hybrid search; their
// HNSW graph is built by --threads threads (default: all). Exit status: 0 on success, 1 on an
// error (unreadable corpus, malformed line), 2 on wrong usage.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <format>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "cli.hpp"
#include "seekr/corpus.hpp"
#include "seekr/dense/hnsw.hpp"
#include "seekr/dense/vector_file.hpp"
#include "seekr/index/index.hpp"
#include "seekr/index/inverted_index.hpp"
#include "seekr/index/segment.hpp"

namespace {

using seekr::tools::UsageError;

constexpr std::string_view kUsage =
    "usage: seekr-index <corpus.jsonl> <out_dir> [--segment-docs N] [--embeddings FILE.f32]\n"
    "                   [--threads N]\n";

struct Arguments {
  std::filesystem::path corpus_path;
  std::filesystem::path out_dir;
  std::size_t segment_docs = 100'000;
  std::filesystem::path embeddings;  // empty: none
  std::size_t threads = std::max(1u, std::thread::hardware_concurrency());
};

Arguments parse_arguments(std::span<char* const> args) {
  Arguments parsed;
  std::vector<std::string_view> positional;
  for (std::size_t i = 1; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--segment-docs" || arg == "--embeddings" || arg == "--threads") {
      if (i + 1 == args.size()) throw UsageError(std::format("{} needs a value", arg));
      const std::string_view value = args[++i];
      if (arg == "--embeddings") {
        parsed.embeddings = value;
        continue;
      }
      const auto number = seekr::tools::parse_number<std::size_t>(arg, value);
      if (number == 0) throw UsageError(std::format("{} must be at least 1", arg));
      (arg == "--threads" ? parsed.threads : parsed.segment_docs) = number;
    } else if (arg.starts_with("-") && arg != "-") {
      throw UsageError(std::format("unknown option {}", arg));
    } else {
      positional.push_back(arg);
    }
  }
  if (positional.size() != 2) throw UsageError("expected a corpus file and an output directory");
  parsed.corpus_path = positional[0];
  parsed.out_dir = positional[1];
  return parsed;
}

// Checks that the vectors in `file` were made from this corpus: one per document, in order.
void check_embeddings(const seekr::dense::VectorFile& file, const Arguments& arguments) {
  seekr::dense::IdHash ids;
  seekr::for_each_document(arguments.corpus_path,
                           [&](const seekr::CorpusDocument& document) { ids.add(document.id); });
  if (file.id_hash() != ids.value()) {
    throw std::runtime_error(std::format("{} was not made from {}", arguments.embeddings.string(),
                                         arguments.corpus_path.string()));
  }
}

int run(std::span<char* const> args) {
  const Arguments arguments = parse_arguments(args);
  std::optional<seekr::dense::VectorFile> embeddings;
  if (!arguments.embeddings.empty()) {
    embeddings.emplace(arguments.embeddings);
    check_embeddings(*embeddings, arguments);  // first, so that a wrong file leaves no index
  }
  const auto start = std::chrono::steady_clock::now();

  seekr::index::Index index = seekr::index::Index::create(arguments.out_dir);
  seekr::index::InvertedIndex batch;
  seekr::for_each_document(arguments.corpus_path, [&](seekr::CorpusDocument document) {
    batch.add_document(std::move(document));
    if (batch.num_docs() == arguments.segment_docs) {
      index.add(batch);
      batch = seekr::index::InvertedIndex();
    }
  });
  index.add(batch);
  const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;

  std::uint64_t num_postings = 0;
  std::uint64_t num_bytes = 0;
  for (const seekr::index::Segment& segment : index.segments()) {
    for (std::size_t i = 0; i < segment.num_terms(); ++i) {
      num_postings += segment.postings_at(i).doc_freq();
    }
    num_bytes += segment.bytes().size();
  }
  std::cerr << std::format(
      "indexed {} documents in {:.2f} s\n"
      "wrote {}: {} segments, {} postings, {:.1f} MiB\n",
      index.num_docs(), elapsed.count(), arguments.out_dir.string(), index.segments().size(),
      num_postings, static_cast<double>(num_bytes) / (1024.0 * 1024.0));

  if (embeddings) {
    const auto vectors_start = std::chrono::steady_clock::now();
    seekr::dense::HnswIndex vectors(embeddings->dim());
    vectors.add(embeddings->vectors(), arguments.threads);
    const std::chrono::duration<double> build = std::chrono::steady_clock::now() - vectors_start;
    index.add(seekr::index::InvertedIndex(), &vectors);
    std::cerr << std::format("built the HNSW graph of {} vectors in {:.2f} s with {} threads\n",
                             vectors.size(), build.count(), arguments.threads);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(std::span(argv, static_cast<std::size_t>(argc)));
  } catch (const UsageError& error) {
    std::cerr << "seekr-index: " << error.what() << '\n' << kUsage;
    return seekr::tools::kUsageExit;
  } catch (const std::exception& error) {
    std::cerr << "seekr-index: " << error.what() << '\n';
    return 1;
  }
}
