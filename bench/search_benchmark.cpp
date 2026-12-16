// Benchmarks for query evaluation: exhaustive OR scoring against WAND and Block-Max WAND, which
// must return the same hits (checked before anything is timed), and posting-list decoding.
//
//   build/release/bench/seekr_bench [--benchmark_filter=<regex>]
//
// The corpus is synthetic, so that the benchmark needs no download and every run sees the same
// data: 200,000 documents of 20-180 words drawn from a 100,000-word vocabulary with Zipf
// frequencies (the r-th most common word has probability proportional to 1/r, as in natural
// text). Queries have 2-6 words drawn the same way, minus the 100 most common: real queries are
// mostly content words. Everything uses fixed seeds.

#include <benchmark/benchmark.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "seekr/index/inverted_index.hpp"
#include "seekr/index/postings.hpp"
#include "seekr/index/segment.hpp"
#include "seekr/search/lexical_search.hpp"

namespace {

using seekr::index::Segment;
using seekr::search::Algorithm;

constexpr std::size_t kNumDocs = 200'000;
constexpr std::size_t kVocabulary = 100'000;
constexpr std::size_t kNumQueries = 200;

struct Corpus {
  std::vector<Segment> segments;  // one segment
  std::vector<std::string> queries;
};

// Exits if the WANDs and exhaustive search disagree on any query: a benchmark of a wrong result
// would be meaningless.
void check_algorithms_agree(const Corpus& corpus) {
  for (const std::size_t k : {10u, 100u, 1000u}) {
    for (const std::string& query : corpus.queries) {
      const auto expected = seekr::search::search(corpus.segments, query,
                                                  {.k = k, .algorithm = Algorithm::kExhaustive});
      for (const Algorithm algorithm : {Algorithm::kWand, Algorithm::kBlockMaxWand}) {
        if (seekr::search::search(corpus.segments, query, {.k = k, .algorithm = algorithm}) !=
            expected) {
          std::cerr << "results differ for query '" << query << "', k " << k << '\n';
          std::exit(1);
        }
      }
    }
  }
}

const Corpus& corpus() {
  static const Corpus instance = [] {
    std::vector<double> weights(kVocabulary);
    for (std::size_t rank = 0; rank < kVocabulary; ++rank) {
      weights[rank] = 1.0 / static_cast<double>(rank + 1);
    }
    std::discrete_distribution<std::size_t> pick_word(weights.begin(), weights.end());
    std::mt19937 rng(2024);
    const auto word = [](std::size_t rank) { return "w" + std::to_string(rank); };

    seekr::index::InvertedIndex index;
    std::string text;
    for (std::size_t doc = 0; doc < kNumDocs; ++doc) {
      text.clear();
      for (auto n = std::uniform_int_distribution<int>(20, 180)(rng); n > 0; --n) {
        text += word(pick_word(rng));
        text += ' ';
      }
      index.add_document({std::to_string(doc), "", text});
    }

    Corpus built;
    built.segments.push_back(Segment::from_bytes(seekr::index::build_segment(index)));
    for (std::size_t q = 0; q < kNumQueries; ++q) {
      std::string query;
      for (auto n = std::uniform_int_distribution<int>(2, 6)(rng); n > 0; --n) {
        std::size_t rank = 0;
        while (rank < 100) rank = pick_word(rng);
        query += word(rank) + ' ';
      }
      built.queries.push_back(query);
    }
    check_algorithms_agree(built);
    return built;
  }();
  return instance;
}

// One iteration runs every query once. Reports queries per second and the mean latency.
void BM_Search(benchmark::State& state, Algorithm algorithm) {
  const Corpus& data = corpus();
  const seekr::search::SearchOptions options{.k = static_cast<std::size_t>(state.range(0)),
                                             .algorithm = algorithm};
  for (auto _ : state) {
    for (const std::string& query : data.queries) {
      benchmark::DoNotOptimize(seekr::search::search(data.segments, query, options));
    }
  }
  const double queries =
      static_cast<double>(state.iterations()) * static_cast<double>(data.queries.size());
  state.counters["qps"] = benchmark::Counter(queries, benchmark::Counter::kIsRate);
  state.counters["latency"] =
      benchmark::Counter(queries, benchmark::Counter::kIsRate | benchmark::Counter::kInvert);
}

BENCHMARK_CAPTURE(BM_Search, exhaustive, Algorithm::kExhaustive)
    ->Arg(10)
    ->Arg(100)
    ->Arg(1000)
    ->Unit(benchmark::kMillisecond);
BENCHMARK_CAPTURE(BM_Search, wand, Algorithm::kWand)
    ->Arg(10)
    ->Arg(100)
    ->Arg(1000)
    ->Unit(benchmark::kMillisecond);
BENCHMARK_CAPTURE(BM_Search, block_max_wand, Algorithm::kBlockMaxWand)
    ->Arg(10)
    ->Arg(100)
    ->Arg(1000)
    ->Unit(benchmark::kMillisecond);

// Decodes the 20 longest posting lists from start to end. Reports postings per second.
void BM_DecodePostings(benchmark::State& state) {
  const Segment& segment = corpus().segments.front();
  std::vector<seekr::index::EncodedPostings> lists;
  for (std::size_t i = 0; i < segment.num_terms(); ++i) lists.push_back(segment.postings_at(i));
  std::ranges::sort(lists, std::greater<>{}, &seekr::index::EncodedPostings::doc_freq);
  lists.erase(lists.begin() + std::min<std::ptrdiff_t>(20, std::ssize(lists)), lists.end());

  std::uint64_t postings = 0;
  for (auto _ : state) {
    for (const seekr::index::EncodedPostings& list : lists) {
      for (seekr::index::PostingCursor cursor(list); cursor.doc() != seekr::index::kNoMoreDocs;
           cursor.next()) {
        benchmark::DoNotOptimize(cursor.freq());
        ++postings;
      }
    }
  }
  state.counters["postings_per_second"] =
      benchmark::Counter(static_cast<double>(postings), benchmark::Counter::kIsRate);
}

BENCHMARK(BM_DecodePostings)->Unit(benchmark::kMillisecond);

}  // namespace

BENCHMARK_MAIN();
