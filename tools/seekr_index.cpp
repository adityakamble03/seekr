// seekr-index: builds an index from a corpus in BEIR's JSONL format.
//
//   seekr-index <corpus.jsonl> <out_dir> [--segment-docs N]
//
// Creates an index in <out_dir> (which must not hold one already) and prints statistics to
// stderr. Documents are indexed in memory in batches of N (default 100000); each batch becomes a
// segment, and segments are merged as the merge policy says. Exit status: 0 on success, 1 on an
// error (unreadable corpus, malformed line), 2 on wrong usage.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "cli.hpp"
#include "seekr/corpus.hpp"
#include "seekr/index/index.hpp"
#include "seekr/index/inverted_index.hpp"
#include "seekr/index/segment.hpp"

namespace {

using seekr::tools::UsageError;

constexpr std::string_view kUsage =
    "usage: seekr-index <corpus.jsonl> <out_dir> [--segment-docs N]\n";

struct Arguments {
  std::filesystem::path corpus_path;
  std::filesystem::path out_dir;
  std::size_t segment_docs = 100'000;
};

Arguments parse_arguments(std::span<char* const> args) {
  Arguments parsed;
  std::vector<std::string_view> positional;
  for (std::size_t i = 1; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--segment-docs") {
      if (i + 1 == args.size()) throw UsageError(std::format("{} needs a value", arg));
      parsed.segment_docs = seekr::tools::parse_number<std::size_t>(arg, args[++i]);
      if (parsed.segment_docs == 0) throw UsageError("--segment-docs must be at least 1");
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

int run(std::span<char* const> args) {
  const Arguments arguments = parse_arguments(args);
  const auto start = std::chrono::steady_clock::now();

  std::ifstream corpus(arguments.corpus_path);
  if (!corpus) throw std::runtime_error("cannot open " + arguments.corpus_path.string());
  seekr::index::Index index = seekr::index::Index::create(arguments.out_dir);

  seekr::index::InvertedIndex batch;
  std::string line;
  for (std::size_t line_number = 1; std::getline(corpus, line); ++line_number) {
    if (line.ends_with('\r')) line.pop_back();  // a file with Windows line endings
    if (line.empty()) continue;
    try {
      seekr::CorpusDocument document = seekr::parse_corpus_line(line);
      batch.add_document(std::move(document.id), seekr::searchable_text(document));
    } catch (const std::exception& error) {
      throw std::runtime_error(
          std::format("{}:{}: {}", arguments.corpus_path.string(), line_number, error.what()));
    }
    if (batch.num_docs() == arguments.segment_docs) {
      index.add(batch);
      batch = seekr::index::InvertedIndex();
    }
  }
  if (corpus.bad()) throw std::runtime_error("error reading " + arguments.corpus_path.string());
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
