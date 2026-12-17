# Seekr: a hybrid (lexical + semantic) search engine, built from scratch.
cmake_minimum_required(VERSION 3.25)

project(seekr
  VERSION 0.1.0
  DESCRIPTION "Hybrid search engine: BM25 + HNSW, written from scratch"
  LANGUAGES CXX)

# --- Options -----------------------------------------------------------------
# PROJECT_IS_TOP_LEVEL: build tests by default only when Seekr is the main
# project, not when another project pulls it in with add_subdirectory().
option(SEEKR_BUILD_TESTS "Build the unit tests" ${PROJECT_IS_TOP_LEVEL})
option(SEEKR_BUILD_BENCHMARKS "Build the benchmarks (Google Benchmark)" ${PROJECT_IS_TOP_LEVEL})
# Off by default so that a newer compiler with new warnings doesn't break
# someone's build; CI turns it on so that no warning can be merged.
option(SEEKR_WERROR "Treat compiler warnings as errors" OFF)
set(SEEKR_SANITIZE "" CACHE STRING
  "Sanitizers to build with, as -fsanitize= takes them: address,undefined or thread")
# The processor is checked again at run time, so a build with this ON also works without AVX2.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  set(seekr_is_x86 ON)
else()
  set(seekr_is_x86 OFF)
endif()
option(SEEKR_AVX2 "Compile the AVX2 version of the vector distance" ${seekr_is_x86})
# Off by default: everything except embedding text in C++ works without it.
option(SEEKR_ONNX "Run the embedding model in C++ with ONNX Runtime (downloads it)" OFF)

# All flags below use GCC/Clang syntax. Seekr targets Linux only (it will use
# POSIX mmap), so MSVC is rejected up front instead of failing on odd flags.
if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  message(FATAL_ERROR "Seekr builds with GCC or Clang, not ${CMAKE_CXX_COMPILER_ID}")
endif()

# --- Language ----------------------------------------------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)    # fail instead of silently using an older standard
set(CMAKE_CXX_EXTENSIONS OFF)          # -std=c++20, not -std=gnu++20
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)  # compile_commands.json for clangd / clang-tidy

# --- Warnings ----------------------------------------------------------------
# An INTERFACE library is just a bag of usage requirements (here: flags). Only
# Seekr's own targets link it, so third-party code from FetchContent
# (GoogleTest now, cpp-httplib later) is not compiled with these flags, and
# -Werror can never fail the build because of someone else's code.
add_library(seekr_warnings INTERFACE)
target_compile_options(seekr_warnings INTERFACE
  -Wall -Wextra -Wpedantic
  -Wshadow           # a name that hides an outer one is almost always a bug
  -Wconversion       # implicit narrowing: size_t -> uint32_t doc ids, double -> float scores
  -Wsign-conversion  # implicit signed <-> unsigned (GCC leaves it out of -Wconversion in C++)
  $<$<BOOL:${SEEKR_WERROR}>:-Werror>)

# --- Sanitizers --------------------------------------------------------------
# Set for the whole directory tree (not on one target) so that every object
# file, GoogleTest included, is instrumented and every executable links the
# sanitizer runtimes. This must come before add_subdirectory(tests):
# add_compile_options() only affects targets created after it.
if(SEEKR_SANITIZE)
  add_compile_options(
    -fsanitize=${SEEKR_SANITIZE}
    -fno-sanitize-recover=all  # UBSan aborts on the first error instead of logging and going on
    -fno-omit-frame-pointer)   # keeps sanitizer stack traces complete
  add_link_options(-fsanitize=${SEEKR_SANITIZE})
endif()

# Debug builds also bounds-check the standard library: vector::operator[], span, front() and
# the like abort on a bad index instead of reading past the end. ASan only notices reads
# outside the allocation, not ones in a vector's unused capacity. (_GLIBCXX_ASSERTIONS doesn't
# change the ABI, unlike _GLIBCXX_DEBUG, so it mixes freely with code built without it.)
add_compile_definitions($<$<CONFIG:Debug>:_GLIBCXX_ASSERTIONS>)

# --- Dependencies ------------------------------------------------------------
include(FetchContent)
# nlohmann/json parses corpus files. Pinned to a release tarball + SHA-256, like GoogleTest
# (see tests/CMakeLists.txt).
FetchContent_Declare(nlohmann_json
  URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
  URL_HASH SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa
  SYSTEM)
# No implicit conversions out of a JSON value: reading a field takes an explicit
# get<std::string>(), so every assumption about a field's type is visible in the code.
set(JSON_ImplicitConversions OFF)
FetchContent_MakeAvailable(nlohmann_json)

# ONNX Runtime runs the embedding model. A build from source takes very long, so this takes the
# official prebuilt library, which comes without CMakeLists.txt.
if(SEEKR_ONNX)
  if(seekr_is_x86)
    set(onnx_arch x64)
    set(onnx_sha256 bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503)
  else()
    set(onnx_arch aarch64)
    set(onnx_sha256 81a46251dd90da4122f4b9ceb4433f836fbc79ee1eddffca7c09033af81a1939)
  endif()
  FetchContent_Declare(onnxruntime
    URL https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-linux-${onnx_arch}-1.32.0.tgz
    URL_HASH SHA256=${onnx_sha256})
  FetchContent_MakeAvailable(onnxruntime)
  add_library(onnxruntime SHARED IMPORTED)
  set_target_properties(onnxruntime PROPERTIES
    IMPORTED_LOCATION ${onnxruntime_SOURCE_DIR}/lib/libonnxruntime.so.1
    INTERFACE_INCLUDE_DIRECTORIES ${onnxruntime_SOURCE_DIR}/include)
endif()

find_package(Threads REQUIRED)  # std::async and std::mutex need pthreads on some systems

# --- Library -----------------------------------------------------------------
add_library(seekr STATIC
  src/corpus.cpp
  src/dense/bert_tokenizer.cpp
  src/dense/distance.cpp
  src/dense/embedder.cpp
  src/dense/hnsw.cpp
  src/dense/vector_file.cpp
  src/index/file_io.cpp
  src/index/index.cpp
  src/index/inverted_index.cpp
  src/index/postings.cpp
  src/index/segment.cpp
  src/search/fusion.cpp
  src/search/hybrid_search.cpp
  src/search/lexical_search.cpp
  src/text/analyzer.cpp
  src/text/porter_stemmer.cpp
  src/text/tokenizer.cpp
  src/text/unicode.cpp
  src/version.cpp)
target_include_directories(seekr PUBLIC ${PROJECT_SOURCE_DIR}/include)
# The version is written once, in project() above, and injected here.
target_compile_definitions(seekr PRIVATE SEEKR_VERSION="${PROJECT_VERSION}")
target_link_libraries(seekr
  PUBLIC Threads::Threads
  PRIVATE seekr_warnings nlohmann_json::nlohmann_json)
if(SEEKR_AVX2)
  target_sources(seekr PRIVATE src/dense/distance_avx2.cpp)
  # Only this file: the rest of the library must run on any x86-64 processor.
  set_source_files_properties(src/dense/distance_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
  target_compile_definitions(seekr PUBLIC SEEKR_AVX2)
endif()
if(SEEKR_ONNX)
  target_compile_definitions(seekr PRIVATE SEEKR_ONNX)
  target_link_libraries(seekr PRIVATE onnxruntime)
endif()
# Every search algorithm must give bit-identical scores (docs/DESIGN.md, section 6), so a score
# must be computed the same way wherever bm25.hpp's inline code ends up. Forbid fusing a * b + c
# into one FMA instruction, which a compiler may do at some call sites and not at others. PUBLIC,
# so that code including bm25.hpp (such as the tests' reference scorer) computes the same way.
target_compile_options(seekr PUBLIC -ffp-contract=off)

# --- Tools -------------------------------------------------------------------
add_subdirectory(tools)

# --- Tests and benchmarks ----------------------------------------------------
if(SEEKR_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
if(SEEKR_BUILD_BENCHMARKS)
  add_subdirectory(bench)
endif()
