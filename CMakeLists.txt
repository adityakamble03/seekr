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
# Off by default so that a newer compiler with new warnings doesn't break
# someone's build; CI turns it on so that no warning can be merged.
option(SEEKR_WERROR "Treat compiler warnings as errors" OFF)
option(SEEKR_SANITIZE "Instrument with AddressSanitizer + UndefinedBehaviorSanitizer" OFF)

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
    -fsanitize=address,undefined
    -fno-sanitize-recover=all  # UBSan aborts on the first error instead of logging and going on
    -fno-omit-frame-pointer)   # keeps sanitizer stack traces complete
  add_link_options(-fsanitize=address,undefined)
endif()

# --- Library -----------------------------------------------------------------
add_library(seekr STATIC
  src/text/analyzer.cpp
  src/text/porter_stemmer.cpp
  src/text/tokenizer.cpp
  src/text/unicode.cpp
  src/version.cpp)
target_include_directories(seekr PUBLIC ${PROJECT_SOURCE_DIR}/include)
# The version is written once, in project() above, and injected here.
target_compile_definitions(seekr PRIVATE SEEKR_VERSION="${PROJECT_VERSION}")
target_link_libraries(seekr PRIVATE seekr_warnings)

# --- Tests -------------------------------------------------------------------
if(SEEKR_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
