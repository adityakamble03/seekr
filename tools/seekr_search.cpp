// seekr-search: runs one query against an index built by seekr-index.
//
//   seekr-search <index_dir> <query> [options]
//
// The options are in kUsage below. The semantic and hybrid modes need the query as a vector:
// --model computes it (in a build with SEEKR_ONNX), --query-vector reads it from a .f32 file
// with one vector, as scripts/embed.py writes it.
//
// Prints one hit per line to stdout: rank, document id and score, separated by tabs. Timings go
// to stderr, so stdout can be piped into other tools. Exit status: 0 on success (even with no
// hits), 1 on an error (missing or corrupt index), 2 on wrong usage.

#include <chrono>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <format>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "cli.hpp"
#include "seekr/dense/embedder.hpp"
#include "seekr/dense/hnsw.hpp"
#include "seekr/dense/vector_file.hpp"
#include "seekr/index/index.hpp"
#include "seekr/index/segment.hpp"
#include "seekr/search/hybrid_search.hpp"
#include "seekr/search/lexical_search.hpp"

namespace {

using seekr::search::Algorithm;
using seekr::search::Fusion;
using seekr::search::Match;
using seekr::search::Mode;
using seekr::tools::parse_choice;
using seekr::tools::parse_number;
using seekr::tools::UsageError;

constexpr std::string_view kUsage =
    "usage: seekr-search <index_dir> <query> [options]\n"
    "  -k N                               number of hits (10)\n"
    "  --mode lexical|semantic|hybrid     BM25, vectors, or both (lexical)\n"
    "lexical:\n"
    "  --match or|and                     any or every query term (or)\n"
    "  --algorithm exhaustive|wand|bmw    how to find the top k (wand)\n"
    "  --k1 X, --b X                      BM25 parameters (0.9, 0.4)\n"
    "semantic and hybrid:\n"
    "  --model DIR | --query-vector FILE  how to get the query's vector (one is required)\n"
    "  --ef N                             size of the HNSW search (100)\n"
    "hybrid:\n"
    "  --fusion rrf|weighted              how to combine the two rankings (rrf)\n"
    "  --alpha X                          weight of the semantic side, for weighted (0.5)\n"
    "  --candidates N                     hits taken from each side (100)\n";

struct Arguments {
  std::filesystem::path index_dir;
  std::string query;
  std::filesystem::path model_dir;
  std::filesystem::path query_vector;
  seekr::search::HybridOptions options{.mode = Mode::kLexical};
};

Arguments parse_arguments(std::span<char* const> args) {
  Arguments parsed;
  seekr::search::HybridOptions& options = parsed.options;
  std::vector<std::string_view> positional;
  for (std::size_t i = 1; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (!arg.starts_with("-") || arg == "-") {
      positional.push_back(arg);
      continue;
    }
    // Every option takes a value.
    const auto value = [&] {
      if (i + 1 == args.size()) throw UsageError(std::format("{} needs a value", arg));
      return std::string_view(args[++i]);
    };
    if (arg == "-k") {
      options.k = parse_number<std::size_t>(arg, value());
    } else if (arg == "--mode") {
      options.mode = parse_choice<Mode>(
          arg, value(),
          {{"lexical", Mode::kLexical}, {"semantic", Mode::kSemantic}, {"hybrid", Mode::kHybrid}});
    } else if (arg == "--match") {
      options.lexical.match =
          parse_choice<Match>(arg, value(), {{"or", Match::kAny}, {"and", Match::kAll}});
    } else if (arg == "--algorithm") {
      options.lexical.algorithm = parse_choice<Algorithm>(arg, value(),
                                                          {{"exhaustive", Algorithm::kExhaustive},
                                                           {"wand", Algorithm::kWand},
                                                           {"bmw", Algorithm::kBlockMaxWand}});
    } else if (arg == "--k1") {
      options.lexical.bm25.k1 = parse_number<float>(arg, value());
    } else if (arg == "--b") {
      options.lexical.bm25.b = parse_number<float>(arg, value());
    } else if (arg == "--model") {
      parsed.model_dir = value();
    } else if (arg == "--query-vector") {
      parsed.query_vector = value();
    } else if (arg == "--ef") {
      options.ef = parse_number<std::size_t>(arg, value());
    } else if (arg == "--fusion") {
      options.fusion = parse_choice<Fusion>(
          arg, value(), {{"rrf", Fusion::kReciprocalRank}, {"weighted", Fusion::kWeighted}});
    } else if (arg == "--alpha") {
      options.alpha = parse_number<double>(arg, value());
    } else if (arg == "--candidates") {
      options.candidates = parse_number<std::size_t>(arg, value());
    } else {
      throw UsageError(std::format("unknown option {}", arg));
    }
  }
  if (positional.size() != 2) throw UsageError("expected an index directory and a query");
  if (options.mode != Mode::kLexical && parsed.model_dir.empty() == parsed.query_vector.empty()) {
    throw UsageError("this mode needs either --model or --query-vector");
  }
  parsed.index_dir = positional[0];
  parsed.query = positional[1];
  return parsed;
}

std::vector<float> get_query_vector(const Arguments& arguments) {
  if (!arguments.model_dir.empty()) {
    return seekr::dense::Embedder(arguments.model_dir).embed(arguments.query);
  }
  const seekr::dense::VectorFile file(arguments.query_vector);
  if (file.size() != 1) {
    throw std::runtime_error(std::format("{}: expected one vector, found {}",
                                         arguments.query_vector.string(), file.size()));
  }
  return {file[0].begin(), file[0].end()};
}

int run(std::span<char* const> args) {
  const Arguments arguments = parse_arguments(args);
  using Clock = std::chrono::steady_clock;
  using Milliseconds = std::chrono::duration<double, std::milli>;

  const auto open_start = Clock::now();
  const seekr::index::Index index = seekr::index::Index::open(arguments.index_dir);
  std::optional<seekr::dense::HnswIndex> vectors;
  std::vector<float> query_vector;
  if (arguments.options.mode != Mode::kLexical) {
    vectors = index.load_vectors();
    query_vector = get_query_vector(arguments);
  }
  const auto search_start = Clock::now();
  const seekr::search::HybridResult result =
      seekr::search::hybrid_search(index.segments(), vectors ? &*vectors : nullptr, arguments.query,
                                   query_vector, arguments.options);
  const auto search_end = Clock::now();

  for (std::size_t rank = 0; rank < result.hits.size(); ++rank) {
    const auto& hit = result.hits[rank];
    const auto [segment, doc] = seekr::index::find_document(index.segments(), hit.doc);
    std::cout << std::format("{}\t{}\t{:.4f}\n", rank + 1, segment.external_id(doc), hit.score);
  }
  std::cerr << std::format(
      "{} hits from {} documents in {} segments; opened in {:.1f} ms, searched in {:.3f} ms "
      "(lexical {:.3f}, semantic {:.3f}, fusion {:.3f})\n",
      result.hits.size(), index.num_docs(), index.segments().size(),
      Milliseconds(search_start - open_start).count(),
      Milliseconds(search_end - search_start).count(), result.lexical_ms, result.semantic_ms,
      result.fusion_ms);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(std::span(argv, static_cast<std::size_t>(argc)));
  } catch (const UsageError& error) {
    std::cerr << "seekr-search: " << error.what() << '\n' << kUsage;
    return seekr::tools::kUsageExit;
  } catch (const std::exception& error) {
    std::cerr << "seekr-search: " << error.what() << '\n';
    return 1;
  }
}
