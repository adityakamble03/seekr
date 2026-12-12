// seekr-search: runs one BM25 query against an index built by seekr-index.
//
//   seekr-search <index_dir> <query> [-k N] [--mode or|and] [--k1 X] [--b X]
//
// Prints one hit per line to stdout: rank, document id and score, separated by tabs. Timings go
// to stderr, so stdout can be piped into other tools. Exit status: 0 on success (even with no
// hits), 1 on an error (missing or corrupt index), 2 on wrong usage.

#include <charconv>
#include <chrono>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <format>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "seekr/index/index_io.hpp"
#include "seekr/index/inverted_index.hpp"
#include "seekr/search/lexical_search.hpp"

namespace {

constexpr int kUsageError = 2;
constexpr std::string_view kUsage =
    "usage: seekr-search <index_dir> <query> [-k N] [--mode or|and] [--k1 X] [--b X]\n";

struct UsageError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct Arguments {
  std::filesystem::path index_dir;
  std::string query;
  seekr::search::SearchOptions options;
};

// The whole of `text` must be a number of type T: "10x", "" and (for unsigned T) "-1" fail.
template <typename T>
T parse_number(std::string_view option, std::string_view text) {
  T value{};
  const char* end = text.data() + text.size();
  const auto [parsed_to, error] = std::from_chars(text.data(), end, value);
  if (error != std::errc{} || parsed_to != end) {
    throw UsageError(std::format("invalid value for {}: '{}'", option, text));
  }
  return value;
}

seekr::search::Match parse_mode(std::string_view text) {
  if (text == "or") return seekr::search::Match::kAny;
  if (text == "and") return seekr::search::Match::kAll;
  throw UsageError(std::format("invalid value for --mode: '{}' (expected or, and)", text));
}

Arguments parse_arguments(std::span<char* const> args) {
  Arguments parsed;
  std::vector<std::string_view> positional;
  for (std::size_t i = 1; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "-k" || arg == "--mode" || arg == "--k1" || arg == "--b") {
      if (i + 1 == args.size()) throw UsageError(std::format("{} needs a value", arg));
      const std::string_view value = args[++i];
      if (arg == "-k") {
        parsed.options.k = parse_number<std::size_t>(arg, value);
      } else if (arg == "--mode") {
        parsed.options.match = parse_mode(value);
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

  const auto load_start = Clock::now();
  const seekr::index::InvertedIndex index = seekr::index::read_index(arguments.index_dir);
  const auto search_start = Clock::now();
  const std::vector<seekr::search::SearchHit> hits =
      seekr::search::search(index, arguments.query, arguments.options);
  const auto search_end = Clock::now();

  for (std::size_t rank = 0; rank < hits.size(); ++rank) {
    std::cout << std::format("{}\t{}\t{:.4f}\n", rank + 1, index.external_id(hits[rank].doc),
                             hits[rank].score);
  }
  std::cerr << std::format(
      "{} hits from {} documents; index loaded in {:.1f} ms, searched in {:.3f} ms\n", hits.size(),
      index.num_docs(), Milliseconds(search_start - load_start).count(),
      Milliseconds(search_end - search_start).count());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(std::span(argv, static_cast<std::size_t>(argc)));
  } catch (const UsageError& error) {
    std::cerr << "seekr-search: " << error.what() << '\n' << kUsage;
    return kUsageError;
  } catch (const std::exception& error) {
    std::cerr << "seekr-search: " << error.what() << '\n';
    return 1;
  }
}
