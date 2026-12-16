// seekr-search: runs one BM25 query against an index built by seekr-index.
//
//   seekr-search <index_dir> <query> [-k N] [--mode or|and] [--algorithm exhaustive|wand|bmw]
//                [--k1 X] [--b X]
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
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "cli.hpp"
#include "seekr/index/index.hpp"
#include "seekr/index/segment.hpp"
#include "seekr/search/lexical_search.hpp"

namespace {

using seekr::search::Algorithm;
using seekr::search::Match;
using seekr::tools::parse_number;
using seekr::tools::UsageError;

constexpr std::string_view kUsage =
    "usage: seekr-search <index_dir> <query> [-k N] [--mode or|and]\n"
    "                    [--algorithm exhaustive|wand|bmw] [--k1 X] [--b X]\n";

struct Arguments {
  std::filesystem::path index_dir;
  std::string query;
  seekr::search::SearchOptions options;
};

Match parse_mode(std::string_view text) {
  if (text == "or") return Match::kAny;
  if (text == "and") return Match::kAll;
  throw UsageError(std::format("invalid value for --mode: '{}' (expected or, and)", text));
}

Algorithm parse_algorithm(std::string_view text) {
  if (text == "exhaustive") return Algorithm::kExhaustive;
  if (text == "wand") return Algorithm::kWand;
  if (text == "bmw") return Algorithm::kBlockMaxWand;
  throw UsageError(
      std::format("invalid value for --algorithm: '{}' (expected exhaustive, wand, bmw)", text));
}

Arguments parse_arguments(std::span<char* const> args) {
  Arguments parsed;
  std::vector<std::string_view> positional;
  for (std::size_t i = 1; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "-k" || arg == "--mode" || arg == "--algorithm" || arg == "--k1" || arg == "--b") {
      if (i + 1 == args.size()) throw UsageError(std::format("{} needs a value", arg));
      const std::string_view value = args[++i];
      if (arg == "-k") {
        parsed.options.k = parse_number<std::size_t>(arg, value);
      } else if (arg == "--mode") {
        parsed.options.match = parse_mode(value);
      } else if (arg == "--algorithm") {
        parsed.options.algorithm = parse_algorithm(value);
      } else if (arg == "--k1") {
        parsed.options.bm25.k1 = parse_number<float>(arg, value);
      } else {
        parsed.options.bm25.b = parse_number<float>(arg, value);
      }
    } else if (arg.starts_with("-") && arg != "-") {
      throw UsageError(std::format("unknown option {}", arg));
    } else {
      positional.push_back(arg);
    }
  }
  if (positional.size() != 2) throw UsageError("expected an index directory and a query");
  parsed.index_dir = positional[0];
  parsed.query = positional[1];
  return parsed;
}

int run(std::span<char* const> args) {
  const Arguments arguments = parse_arguments(args);
  using Clock = std::chrono::steady_clock;
  using Milliseconds = std::chrono::duration<double, std::milli>;

  const auto open_start = Clock::now();
  const seekr::index::Index index = seekr::index::Index::open(arguments.index_dir);
  const auto search_start = Clock::now();
  const std::vector<seekr::search::SearchHit> hits =
      seekr::search::search(index.segments(), arguments.query, arguments.options);
  const auto search_end = Clock::now();

  for (std::size_t rank = 0; rank < hits.size(); ++rank) {
    const auto [segment, doc] = seekr::index::find_document(index.segments(), hits[rank].doc);
    std::cout << std::format("{}\t{}\t{:.4f}\n", rank + 1, segment.external_id(doc),
                             hits[rank].score);
  }
  std::cerr << std::format(
      "{} hits from {} documents in {} segments; index opened in {:.1f} ms, searched in {:.3f} "
      "ms\n",
      hits.size(), index.num_docs(), index.segments().size(),
      Milliseconds(search_start - open_start).count(),
      Milliseconds(search_end - search_start).count());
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
