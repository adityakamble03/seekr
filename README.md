# Seekr

A hybrid search engine written from scratch in C++20.

Seekr answers queries three ways:

- **Lexical:** an inverted index scored with BM25.
- **Semantic:** a hand-written HNSW graph over dense sentence embeddings.
- **Hybrid:** both, combined with Reciprocal Rank Fusion or weighted score fusion.

The index structures, scoring, posting-list compression and HNSW are all
implemented in this repo. There is no Lucene, FAISS or hnswlib underneath.
Retrieval quality (nDCG@10, Recall@100 on BEIR datasets) and performance
(latency, QPS, index size) are measured and published with the steps to
reproduce them.

## Status

| Milestone | Scope | Status |
|---|---|---|
| M0 | CMake skeleton, CI (gcc, clang, ASan + UBSan, clang-format) | done |
| M1 | Text analysis: UTF-8 decoding, ASCII folding, tokenizer, stopwords, Porter stemmer | done |
| M2 | In-memory inverted index, BM25, AND/OR queries, CLI | planned |
| M3 | On-disk compressed segments, mmap, merging, WAND | planned |
| M4 | HNSW from scratch | planned |
| M5 | Dense embeddings | planned |
| M6 | Hybrid retrieval (RRF, weighted fusion) | planned |
| M7 | Evaluation (BEIR) and benchmarks | planned |
| M8 | HTTP server, Docker | planned |
| M9 | Docs and polish | planned |

## Building

Seekr targets Linux. On Windows, build inside WSL2. You need CMake 3.25 or
newer, Ninja, and GCC or Clang; CI tests GCC 13 and Clang 18. GoogleTest is
downloaded automatically.

```sh
cmake --preset debug           # presets: debug, release, asan (Debug + ASan + UBSan)
cmake --build --preset debug
ctest --preset debug
```

- **Warnings as errors**, as CI does: add `-DSEEKR_WERROR=ON` to the configure step.
- **Clang:** configure a fresh build directory with `CXX=clang++`, e.g.
  `CXX=clang++ cmake --preset debug -B build/debug-clang`.
- **Formatting:** `git ls-files '*.cpp' '*.hpp' | xargs clang-format -i`.
