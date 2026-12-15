// Benchmarks for dense search: the distance kernels, building an HNSW index, and searching it,
// with the recall each setting of ef reaches. The vectors are synthetic: clustered, with 384
// dimensions like all-MiniLM-L6-v2's embeddings.

#include <benchmark/benchmark.h>

#include <algorithm>
#include <cstddef>
#include <random>
#include <span>
#include <vector>

#include "seekr/dense/distance.hpp"
#include "seekr/dense/hnsw.hpp"
#include "seekr/search/top_k.hpp"

namespace {

using seekr::dense::HnswIndex;

constexpr std::size_t kDim = 384;
constexpr std::size_t kVectors = 20'000;
constexpr std::size_t kQueries = 200;

// Vectors around 200 random centres, with enough noise that clusters overlap. The same centres
// are used for every call, so that queries fall into the clusters of the indexed vectors.
std::vector<float> random_vectors(std::size_t count, unsigned seed) {
  std::mt19937 centre_rng(1);
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal;
  std::vector<float> centres(200 * kDim);
  for (float& x : centres) x = normal(centre_rng);
  std::vector<float> vectors;
  vectors.reserve(count * kDim);
  for (std::size_t i = 0; i < count; ++i) {
    const std::size_t centre = rng() % 200;
    for (std::size_t d = 0; d < kDim; ++d) {
      vectors.push_back(centres[centre * kDim + d] + normal(rng));
    }
  }
  return vectors;
}

const std::vector<float>& corpus() {
  static const std::vector<float> vectors = random_vectors(kVectors, 2);
  return vectors;
}

const std::vector<float>& queries() {
  static const std::vector<float> vectors = random_vectors(kQueries, 3);
  return vectors;
}

const HnswIndex& index() {
  static const HnswIndex built = [] {
    HnswIndex result(kDim);
    result.add(corpus(), 8);
    return result;
  }();
  return built;
}

std::span<const float> query(std::size_t i) {
  return std::span(queries()).subspan((i % kQueries) * kDim, kDim);
}

void BM_DotProduct(benchmark::State& state, seekr::dense::DotProduct dot) {
  for (auto _ : state) {
    benchmark::DoNotOptimize(dot(corpus().data(), queries().data(), kDim));
  }
}
BENCHMARK_CAPTURE(BM_DotProduct, scalar, seekr::dense::dot_scalar);
BENCHMARK_CAPTURE(BM_DotProduct, best, seekr::dense::best_dot_product());

void BM_HnswBuild(benchmark::State& state) {
  const auto threads = static_cast<std::size_t>(state.range(0));
  corpus();  // generated outside the timing
  for (auto _ : state) {
    HnswIndex built(kDim);
    built.add(corpus(), threads);
    benchmark::DoNotOptimize(built.size());
  }
  state.counters["vectors_per_second"] = benchmark::Counter(
      static_cast<double>(kVectors), benchmark::Counter::kIsIterationInvariantRate);
}
BENCHMARK(BM_HnswBuild)
    ->ArgName("threads")
    ->Arg(1)
    ->Arg(4)
    ->Arg(8)
    ->Arg(16)
    ->Unit(benchmark::kSecond)
    ->UseRealTime()
    ->Iterations(1);

void BM_HnswSearch(benchmark::State& state) {
  const auto ef = static_cast<std::size_t>(state.range(0));
  double found = 0.0;
  for (std::size_t q = 0; q < kQueries; ++q) {
    const auto hits = index().search(query(q), 10, ef);
    for (const auto& hit : index().exact_search(query(q), 10)) {
      found += static_cast<double>(std::ranges::count(hits, hit));
    }
  }
  std::size_t q = 0;
  for (auto _ : state) benchmark::DoNotOptimize(index().search(query(q++), 10, ef));
  state.counters["recall@10"] = found / static_cast<double>(10 * kQueries);
}
BENCHMARK(BM_HnswSearch)
    ->ArgName("ef")
    ->Arg(10)
    ->Arg(20)
    ->Arg(50)
    ->Arg(100)
    ->Arg(200)
    ->Arg(400)
    ->Unit(benchmark::kMicrosecond);

void BM_ExactSearch(benchmark::State& state) {
  std::size_t q = 0;
  for (auto _ : state) benchmark::DoNotOptimize(index().exact_search(query(q++), 10));
}
BENCHMARK(BM_ExactSearch)->Unit(benchmark::kMicrosecond);

}  // namespace

BENCHMARK_MAIN();
