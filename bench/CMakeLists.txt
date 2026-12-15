include(FetchContent)

# Google Benchmark, pinned to a release tarball + SHA-256 like the other dependencies. Its own
# tests, install rules and -Werror are switched off: only the library is needed.
FetchContent_Declare(benchmark
  URL https://github.com/google/benchmark/archive/refs/tags/v1.10.0.tar.gz
  URL_HASH SHA256=acc5c7c0fbed855c4aaa2d7c3c36fb82b0c15c28f4e151e3f679c2fc0aa404af
  SYSTEM)
set(BENCHMARK_ENABLE_TESTING OFF)
set(BENCHMARK_ENABLE_INSTALL OFF)
set(BENCHMARK_INSTALL_DOCS OFF)
set(BENCHMARK_ENABLE_WERROR OFF)
FetchContent_MakeAvailable(benchmark)

# Not run by ctest: timings only mean something in a Release build on a quiet machine.
add_executable(seekr_bench search_benchmark.cpp)
target_link_libraries(seekr_bench PRIVATE seekr seekr_warnings benchmark::benchmark)

add_executable(hnsw_bench hnsw_benchmark.cpp)
target_link_libraries(hnsw_bench PRIVATE seekr seekr_warnings benchmark::benchmark)
