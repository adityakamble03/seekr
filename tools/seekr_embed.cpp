// seekr-embed: embeds the documents or queries of a BEIR JSONL file without Python.
//
//   seekr-embed <input.jsonl> <output.f32> --model DIR [--threads N]
//
// Writes the same file as scripts/embed.py, which is the faster choice with a GPU. DIR holds the
// model (scripts/get_data.py model). Exit status: 0 on success, 1 on an error, 2 on wrong usage.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <format>
#include <future>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "cli.hpp"
#include "seekr/corpus.hpp"
#include "seekr/dense/embedder.hpp"
#include "seekr/dense/vector_file.hpp"

namespace {

using seekr::tools::UsageError;

constexpr std::string_view kUsage =
    "usage: seekr-embed <input.jsonl> <output.f32> --model DIR [--threads N]\n";

struct Arguments {
  std::filesystem::path input;
  std::filesystem::path output;
  std::filesystem::path model_dir;
  std::size_t threads = std::max(1u, std::thread::hardware_concurrency());
};

Arguments parse_arguments(std::span<char* const> args) {
  Arguments parsed;
  std::vector<std::string_view> positional;
  for (std::size_t i = 1; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--model" || arg == "--threads") {
      if (i + 1 == args.size()) throw UsageError(std::format("{} needs a value", arg));
      const std::string_view value = args[++i];
      if (arg == "--model") {
        parsed.model_dir = value;
      } else {
        parsed.threads = seekr::tools::parse_number<std::size_t>(arg, value);
        if (parsed.threads == 0) throw UsageError("--threads must be at least 1");
      }
    } else if (arg.starts_with("-") && arg != "-") {
      throw UsageError(std::format("unknown option {}", arg));
    } else {
      positional.push_back(arg);
    }
  }
  if (positional.size() != 2) throw UsageError("expected an input and an output file");
  if (parsed.model_dir.empty()) throw UsageError("--model is required");
  parsed.input = positional[0];
  parsed.output = positional[1];
  return parsed;
}

int run(std::span<char* const> args) {
  const Arguments arguments = parse_arguments(args);
  const seekr::dense::Embedder embedder(arguments.model_dir);

  std::vector<std::string> texts;
  seekr::dense::IdHash ids;
  seekr::for_each_document(arguments.input, [&](seekr::CorpusDocument document) {
    ids.add(document.id);
    texts.push_back(seekr::searchable_text(document));
  });

  const auto start = std::chrono::steady_clock::now();
  std::vector<float> vectors(texts.size() * embedder.dim());
  std::atomic<std::size_t> next = 0;
  const auto work = [&] {
    for (std::size_t i = next++; i < texts.size(); i = next++) {
      std::ranges::copy(embedder.embed(texts[i]),
                        std::span(vectors).subspan(i * embedder.dim()).begin());
    }
  };
  std::vector<std::future<void>> threads;
  for (std::size_t i = 0; i < arguments.threads; ++i) {
    threads.push_back(std::async(std::launch::async, work));
  }
  for (std::future<void>& thread : threads) thread.get();  // rethrows what the thread threw
  const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;

  seekr::dense::write_vector_file(arguments.output, vectors, embedder.dim(), ids);
  std::cerr << std::format("embedded {} texts in {:.1f} s ({:.0f}/s); wrote {}\n", texts.size(),
                           elapsed.count(), static_cast<double>(texts.size()) / elapsed.count(),
                           arguments.output.string());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(std::span(argv, static_cast<std::size_t>(argc)));
  } catch (const UsageError& error) {
    std::cerr << "seekr-embed: " << error.what() << '\n' << kUsage;
    return seekr::tools::kUsageExit;
  } catch (const std::exception& error) {
    std::cerr << "seekr-embed: " << error.what() << '\n';
    return 1;
  }
}
