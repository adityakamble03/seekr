// seekr-index: builds an index from a corpus in BEIR's JSONL format.
//
//   seekr-index <corpus.jsonl> <out_dir>
//
// Writes <out_dir>/index.bin and prints statistics to stderr. Exit status: 0 on success, 1 on an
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
#include <utility>

#include "seekr/corpus.hpp"
#include "seekr/index/index_io.hpp"
#include "seekr/index/inverted_index.hpp"

namespace {

constexpr int kUsageError = 2;

seekr::index::InvertedIndex index_corpus(const std::filesystem::path& corpus_path) {
  std::ifstream corpus(corpus_path);
  if (!corpus) throw std::runtime_error("cannot open " + corpus_path.string());

  seekr::index::InvertedIndex index;
  std::string line;
  for (std::size_t line_number = 1; std::getline(corpus, line); ++line_number) {
    if (line.ends_with('\r')) line.pop_back();  // a file with Windows line endings
    if (line.empty()) continue;
    try {
      seekr::CorpusDocument document = seekr::parse_corpus_line(line);
      index.add_document(std::move(document.id), seekr::searchable_text(document));
    } catch (const std::exception& error) {
      throw std::runtime_error(
          std::format("{}:{}: {}", corpus_path.string(), line_number, error.what()));
    }
  }
  if (corpus.bad()) throw std::runtime_error("error reading " + corpus_path.string());
  return index;
}

int run(std::span<char* const> args) {
  if (args.size() != 3) {
    std::cerr << "usage: seekr-index <corpus.jsonl> <out_dir>\n";
    return kUsageError;
  }
  const std::filesystem::path corpus_path = args[1];
  const std::filesystem::path out_dir = args[2];

  const auto start = std::chrono::steady_clock::now();
  const seekr::index::InvertedIndex index = index_corpus(corpus_path);
  seekr::index::write_index(index, out_dir);
  const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;

  std::uint64_t num_postings = 0;
  for (const auto& [term, list] : index.dictionary()) num_postings += list.docs.size();
  const std::filesystem::path index_path = out_dir / seekr::index::kIndexFileName;
  const auto index_bytes = std::filesystem::file_size(index_path);
  std::cerr << std::format(
      "indexed {} documents in {:.2f} s: {} terms, {} postings, {:.1f} terms per document\n"
      "wrote {} ({:.1f} MiB)\n",
      index.num_docs(), elapsed.count(), index.num_terms(), num_postings,
      index.average_doc_length(), index_path.string(),
      static_cast<double>(index_bytes) / (1024.0 * 1024.0));
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(std::span(argv, static_cast<std::size_t>(argc)));
  } catch (const std::exception& error) {
    std::cerr << "seekr-index: " << error.what() << '\n';
    return 1;
  }
}
