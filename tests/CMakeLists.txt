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
  text/analyzer_test.cpp
  text/porter_stemmer_test.cpp
  text/tokenizer_test.cpp
  text/unicode_test.cpp
  version_test.cpp)
target_link_libraries(seekr_tests PRIVATE seekr seekr_warnings GTest::gtest_main)
target_compile_definitions(seekr_tests PRIVATE
  SEEKR_EXPECTED_VERSION="${PROJECT_VERSION}"
  # Absolute path to tests/data, so tests find their files whatever directory ctest runs in.
  SEEKR_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")

# After each build, runs the binary to list its TEST()s and registers each one
# with CTest, so `ctest` reports, times and filters individual test cases.
gtest_discover_tests(seekr_tests)
