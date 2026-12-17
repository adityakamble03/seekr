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
| M0 | CMake skeleton, CI (gcc, clang, ASan + UBSan, TSan, clang-format) | done |
| M1 | Text analysis: UTF-8 decoding, ASCII folding, tokenizer, stopwords, Porter stemmer | done |
| M2 | In-memory inverted index, BM25, AND/OR queries, CLI | done |
| M3 | On-disk compressed segments, mmap, merging, WAND and Block-Max WAND | done |
| M4 | HNSW from scratch: AVX2 kernels, concurrent build, serialization | done |
| M5 | Dense embeddings: sentence-transformers offline, or ONNX Runtime with a from-scratch tokenizer | done |
| M6 | Hybrid retrieval: BM25 and HNSW in parallel, RRF and weighted fusion | done |
| M7 | Evaluation (BEIR) and benchmarks | planned |
| M8 | HTTP server, Docker | planned |
| M9 | Docs and polish | planned |

## Building

Seekr targets Linux. On Windows, build inside WSL2. You need CMake 3.25 or
newer, Ninja, and GCC or Clang; CI tests GCC 13 and Clang 18. GoogleTest, Google
Benchmark and nlohmann/json are downloaded automatically.

```sh
cmake --preset debug           # presets: debug, release, asan (ASan + UBSan), tsan
cmake --build --preset debug
ctest --preset debug
```

- **Warnings as errors**, as CI does: add `-DSEEKR_WERROR=ON` to the configure step.
- **Clang:** configure a fresh build directory with `CXX=clang++`, e.g.
  `CXX=clang++ cmake --preset debug -B build/debug-clang`.
- **Formatting:** `git ls-files '*.cpp' '*.hpp' | xargs clang-format -i`.

## Usage

Index a corpus in [BEIR](https://github.com/beir-cellar/beir)'s JSONL format
(one `{"_id": ..., "title": ..., "text": ...}` object per line), then query it:

```sh
cmake --preset release && cmake --build --preset release
build/release/tools/seekr-index corpus.jsonl my-index
build/release/tools/seekr-search my-index "tnf alpha receptor signalling" -k 5
build/release/tools/seekr-search my-index "tnf receptor" --match and --k1 1.2 --b 0.75
```

`seekr-index` writes the index to a directory of immutable, compressed segment
files plus a `manifest.json` listing them. It indexes the corpus in batches of
`--segment-docs N` documents (default 100,000), writes each batch as a
segment, and merges small segments as it goes. `seekr-search` memory-maps the
segments. The file formats, commit protocol, merge policy and query
algorithms are described in [docs/DESIGN.md](docs/DESIGN.md).

`seekr-search` prints one hit per line: rank, document id and score, separated by tabs. Options:

| Option | Meaning | Default |
|---|---|---|
| `-k N` | number of hits | 10 |
| `--mode lexical\|semantic\|hybrid` | search by BM25, by vectors, or by both | `lexical` |
| `--match or\|and` | BM25: match documents with any / every query term | `or` |
| `--k1 X`, `--b X` | BM25: term-frequency saturation and length normalization | 0.9, 0.4 |
| `--algorithm exhaustive\|wand\|bmw` | how an `or` query finds its top k: score every match, WAND, or Block-Max WAND. All three return identical results | `wand` |
| `--model DIR` or `--query-vector FILE` | where the query's vector comes from; semantic and hybrid need one of them | |
| `--ef N` | size of the HNSW search: more finds more of the true neighbours, slower | 100 |
| `--fusion rrf\|weighted` | hybrid: Reciprocal Rank Fusion, or a weighted sum of scaled scores | `rrf` |
| `--alpha X` | `weighted`: weight of the semantic side, 0 to 1 | 0.5 |
| `--candidates N` | hybrid: how many hits each side hands to the fusion | 100 |

### Embeddings

Semantic search uses sentence embeddings from all-MiniLM-L6-v2. Compute them with Python (on a GPU
if there is one):

```sh
python3 -m venv .venv && .venv/bin/pip install -r scripts/requirements.txt
python3 scripts/get_data.py scifact   # BEIR datasets, into data/
.venv/bin/python scripts/embed.py data/scifact/corpus.jsonl data/scifact/corpus.f32
```

or without Python packages, in C++ with ONNX Runtime:

```sh
cmake --preset release -DSEEKR_ONNX=ON && cmake --build --preset release
python3 scripts/get_data.py model     # the model in ONNX format, into data/model/
build/release/tools/seekr-embed data/scifact/corpus.jsonl data/scifact/corpus.f32 --model data/model
```

Both give the [same vectors](docs/DESIGN.md#8-embeddings). Then index them with the documents, and
search by words and meaning at once (`--model` needs the ONNX build):

```sh
build/release/tools/seekr-index data/scifact/corpus.jsonl scifact-index --embeddings data/scifact/corpus.f32
build/release/tools/seekr-search scifact-index "does vitamin d prevent infections" --mode hybrid --model data/model
```

## Benchmarks

```sh
build/release/bench/seekr_bench   # lexical search
build/release/bench/hnsw_bench    # vector search
```

`seekr_bench` compares exhaustive scoring, WAND and Block-Max WAND on a synthetic
200,000-document corpus (and checks that they agree), and measures posting
list decoding. Measurements on BEIR corpora are in
[docs/DESIGN.md](docs/DESIGN.md#10-lexical-search-measurements): at k = 10, WAND is 1.6x
faster than exhaustive scoring on FiQA and 1.7x on TREC-COVID, with identical
results.

`hnsw_bench` measures the distance kernels, the HNSW build with 1 to 16 threads, and recall@10
against search time. [Results](docs/DESIGN.md#recall-and-speed): recall@10 of 0.998 in 166 us per
query, against 1.3 ms for an exact scan of 20,000 vectors.
