include(FetchContent)
include(GoogleTest)

# Pinned to a release tarball plus its SHA-256: every build uses exactly the
# same GoogleTest, and a changed or corrupted download fails instead of
# compiling. SYSTEM marks its headers as system headers, so our strict warning
# flags don't report problems inside GoogleTest's own code.
FetchContent_Declare(googletest
  URL https://github.com/google/googletest/releases/download/v1.17.0/googletest-1.17.0.tar.gz
  URL_HASH SHA256=65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c
  SYSTEM)
set(BUILD_GMOCK OFF)    # GoogleTest only; GoogleMock isn't needed yet
set(INSTALL_GTEST OFF)  # never install GoogleTest alongside Seekr
FetchContent_MakeAvailable(googletest)

# One test binary for the whole project: each module adds its *_test.cpp here.
add_executable(seekr_tests
  corpus_test.cpp
  dense/bert_tokenizer_test.cpp
  dense/distance_test.cpp
  dense/embedder_test.cpp
  dense/hnsw_test.cpp
  dense/vector_file_test.cpp
  index/encoding_test.cpp
  index/file_io_test.cpp
  index/index_test.cpp
  index/inverted_index_test.cpp
  index/postings_test.cpp
  index/segment_test.cpp
  search/bm25_test.cpp
  search/fusion_test.cpp
  search/hybrid_search_test.cpp
  search/lexical_search_test.cpp
  search/top_k_test.cpp
  text/analyzer_test.cpp
  text/porter_stemmer_test.cpp
  text/tokenizer_test.cpp
  text/unicode_test.cpp
  version_test.cpp)
target_link_libraries(seekr_tests PRIVATE seekr seekr_warnings GTest::gtest_main)
target_compile_definitions(seekr_tests PRIVATE
  SEEKR_EXPECTED_VERSION="${PROJECT_VERSION}"
  # Absolute path to tests/data, so tests find their files whatever directory ctest runs in.
  SEEKR_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data"
  # Where scripts/get_data.py puts the embedding model. Tests that need it are skipped without it.
  SEEKR_TEST_MODEL_DIR="${PROJECT_SOURCE_DIR}/data/model"
  $<$<BOOL:${SEEKR_ONNX}>:SEEKR_ONNX>)

# After each build, runs the binary to list its TEST()s and registers each one
# with CTest, so `ctest` reports, times and filters individual test cases.
gtest_discover_tests(seekr_tests)

# End-to-end test of the command-line tools: index a small corpus, run queries
# and bad command lines, and check exit codes and output (see cli_test.cmake).
add_test(NAME cli
  COMMAND ${CMAKE_COMMAND}
    -DSEEKR_INDEX=$<TARGET_FILE:seekr-index>
    -DSEEKR_SEARCH=$<TARGET_FILE:seekr-search>
    -DSEEKR_EMBED=$<TARGET_FILE:seekr-embed>
    -DDATA_DIR=${CMAKE_CURRENT_SOURCE_DIR}/data
    -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/cli
    -P ${CMAKE_CURRENT_SOURCE_DIR}/cli_test.cmake)
