# Seekr design

How Seekr stores its index and evaluates queries, and why. This covers what exists so far
(milestones M0-M6); later milestones add sections.

Contents:

1. [Overview](#1-overview)
2. [Segment files](#2-segment-files)
3. [Posting lists](#3-posting-lists)
4. [The index directory and commits](#4-the-index-directory-and-commits)
5. [Merge policy](#5-merge-policy)
6. [Query evaluation](#6-query-evaluation)
7. [Vector index (HNSW)](#7-vector-index-hnsw)
8. [Embeddings](#8-embeddings)
9. [Hybrid search](#9-hybrid-search)
10. [Lexical search measurements](#10-lexical-search-measurements)
11. [Limitations](#11-limitations)

## 1. Overview

An index is a directory of immutable files plus a manifest that lists the live ones:

```
my-index/
  manifest.json     the live files; replacing it is the commit point
  seg-000011.seg    one segment: documents and their posting lists
  seg-000022.seg
  ...
  vec-000023.hnsw   optional: the vectors of all documents, with their HNSW graph
```

`seekr-index` reads a corpus in batches (`--segment-docs`, default 100,000 documents). Each
batch is indexed in memory (`InvertedIndex`), written as a new segment and committed. Then the
merge policy may merge the newest segments into one. A segment is never modified once written.
Adding documents creates segments, and merging replaces several segments with one. With
`--embeddings`, it then builds the vector index (section 7) and commits that too.

`seekr-search` maps every live segment into memory and searches them all. DocIds number the
documents of all segments consecutively, in the order they were added. Within a segment they
start at 0, and a segment's first DocId is the total number of documents in the segments before it.

Every integer in a file is little-endian, written and read one byte at a time (`encoding.hpp`).
This makes files independent of the machine's byte order, and reads never need an aligned address.

## 2. Segment files

A segment is one file of consecutive sections without padding. N is the number of documents, T the
number of terms:

| Section     | Bytes        | Contents                                                                 |
|-------------|--------------|--------------------------------------------------------------------------|
| magic       | 8            | `SEEKRSEG`                                                               |
| version     | 4            | format version, currently 2                                              |
| num_docs    | 4            | N                                                                        |
| num_terms   | 4            | T                                                                        |
| doc lengths | 4 N          | each document's length in terms (after stopword removal), by DocId       |
| ids         | 8 (N + 1) + blob | the external ids, as a string table (below)                          |
| titles      | 8 (N + 1) + blob | the titles, as a string table                                        |
| texts       | 8 (N + 1) + blob | the texts, as a string table                                         |
| term rows   | 20 (T + 1)   | per term: u64 term offset, u64 postings offset, u32 document frequency; then a closing row holding the two blobs' sizes |
| term blob   | term_off[T]  | the terms, concatenated, in strictly increasing byte order               |
| postings    | post_off[T]  | the posting lists (section 3), concatenated in term order                |

A string table is N + 1 offsets followed by the strings, concatenated: document d's string is bytes
[off[d], off[d+1]) of the blob. The file ends exactly where the postings do. An empty segment is 64
bytes.

- **The documents themselves are stored**, so that a search can show titles and texts without
  another database. Reading one takes two offsets and no copy. They are stored uncompressed, and
  merges copy them. A search that only needs ids never touches their pages.

- **Fixed-width rows plus blobs.** The i-th document's id, the i-th term and its posting list are
  each reached in O(1), with nothing to parse or build when the file is opened. `find(term)` is a
  binary search over the term rows: O(log T) string comparisons per query term.
- **Derived, not stored.** The total of the document lengths (for BM25's average) is summed when
  the segment opens. A value that isn't stored can't disagree with the data.
- **Offsets.** Section offsets are 64-bit, so a segment may exceed 4 GiB. Offsets inside one
  posting list are 32-bit, so a single list must stay under 4 GiB, which the encoder checks.

### Validation

A segment file is input, so nothing in it is trusted before it is checked. Opening a segment
checks the following in O(N + T + blocks), without decoding a single posting:

- the magic number and the version;
- that every section fits in the file and nothing follows the last one. Sizes are computed in 64
  bits from 32-bit counts, so a huge count can't overflow into a small size;
- that the string tables' offsets start at 0 and never decrease, and that term and postings offsets start at 0
  and strictly increase (terms and posting lists are never empty);
- that terms strictly increase, since `find()` relies on it;
- every posting list's block table (section 3).

After that, no accessor can read outside the file. The remaining checks run as each block is
decoded (section 3). Corruption raises `std::runtime_error`, and the CLIs report it with the
file's name. Tests flip every byte of a segment and of posting lists, one at a time. Each result
must either be rejected with `std::runtime_error` or read without error: never a crash, another
exception, or an out-of-bounds read (the ASan build checks). Other tests corrupt a block so that
exactly one decoding check can notice, and expect that check to catch it.

### Memory mapping

`Segment::open` maps the file read-only (`mmap`, `MAP_PRIVATE`) instead of reading it into memory.
Opening costs only the validation pass, not a copy of the file. The OS page cache holds one copy
however many processes have the file open, and pages no query touches are never read from disk.
A `Segment` keeps its mapping alive through a `shared_ptr`: copies are cheap and the file stays
mapped until the last copy is destroyed. The same class can instead own its bytes in a
`std::string`, for segments built in memory.

## 3. Posting lists

A term's posting list holds, for each document that contains the term, its DocId and the term's
frequency in it, in increasing DocId order. It is stored in blocks of 128 postings:

```
block table   12 bytes per block: u32 last DocId, u32 end of the block, u32 end of its impacts
impacts       per block: its impacts (below), as varint pairs (frequency, document length)
blocks        per block: up to 128 varint DocId gaps, then as many varint frequencies
```

"End" offsets count from the start of the blocks section (or the impacts section), so block b
occupies [end[b-1], end[b]).

- **Delta and varint coding.** DocIds increase, so the gaps between them are small. A varint
  (LEB128: 7 bits per byte, high bit set if more bytes follow) stores a gap below 128 in one byte.
  Frequencies are mostly 1 to 3. A block's first gap is taken from the previous block's last DocId,
  which is in the table, so every block decodes on its own.
- **Skipping.** `advance(target)` moves a cursor to the first DocId >= target. It finds the block
  that may hold the target using the table alone, by galloping (O(log d) table reads to skip d
  blocks), decodes that one block, and binary-searches inside it. A cursor never decodes a block it
  doesn't land in. This is what lets AND queries and WAND skip work.
- **Why 128 postings.** Lucene and PISA use the same size. It is big enough that the table costs a
  fraction of a byte per posting and decoding runs as a tight loop. It is small enough that landing
  in a block wastes little decoding and block bounds stay tight.
- **Impacts.** Block-Max WAND needs the highest score of any posting in a block. A block's
  *impacts* are the (frequency, document length) pairs of its postings that no other posting in
  the block beats on both counts, i.e. none has an equal or higher frequency in an equally long or
  shorter document. This set is the Pareto frontier. BM25 rises with the frequency and falls with
  the length for any k1 >= 0 and 0 <= b <= 1. So the block's best posting always has one of these
  pairs, and the best score over them is the block's exact maximum, for whatever BM25 parameters
  the query uses. Lucene stores the same pairs, under the same name. A stored float maximum would
  be smaller, but would fix k1 and b at indexing time. It would also fix the average document
  length, which changes every time a segment is added.

What decoding checks: no gap is 0 (except before a list's very first DocId, which may be 0); no
DocId passes the table's last DocId for the block, which also rules out overflow; the last DocId
decoded equals the table's; no frequency is 0; and the block uses exactly its bytes. The table
check at open time covers the rest: last DocIds strictly increase and are below N, and block and
impact ends strictly increase and stay within the list. Impacts are bounds-checked when read, but
not compared with the postings: that would cost a full decode at open. A wrong impact could change
which hits Block-Max WAND returns, but never read out of bounds.

## 4. The index directory and commits

```json
{"format_version": 2, "next_file": 59, "segments": [11, 22, 33, 44, 55, 56, 57], "vectors": 58}
```

`segments` lists the live segment files, oldest first, by number (strictly increasing). `vectors`
is the number of the vector file, or null. `next_file` is the number the next file will get. Numbers
are never reused, so a file name always refers to the same contents.

Every file is written by `write_file_atomically`: write `<name>.tmp`, `fsync` it,
`rename` it over `<name>`, and `fsync` the directory. On POSIX file systems `rename` is atomic, so
a reader sees either the old file or the new one, never part of one. After the two `fsync`s, the
new file survives a power cut.

`Index::add` takes a batch:

1. Write the batch as a new segment file, then map and validate it. If the index has vectors, the
   caller also passes a vector index that covers the new documents, which becomes a new vector file.
2. Write a manifest that lists the new files. Documents and vectors are thus committed together
   and always match. Replacing the manifest is the **commit point**.
3. Update the in-memory state, then delete every file the manifest no longer lists: segments that
   were merged away, and leftovers of an earlier crash (segments written but never committed,
   `.tmp` files).
4. Ask the merge policy whether to merge. If so, write the merged segment and commit it the same
   way, replacing the segments it merged. Repeat until the policy says no.

A crash at any moment leaves the last committed manifest, and every segment it lists, intact:
- a new segment isn't referenced until a manifest naming it is durable;
- an old segment is deleted only after a manifest that drops it is durable.

In memory, everything that can throw happens before the commit, so an exception leaves the `Index`
object matching the last commit as well.

**Concurrency.** One process at a time may add documents (this is not yet enforced with a lock
file). A reader that has already mapped its segments is unaffected by a commit: on Linux, a mapped
file's data lives until it is unmapped, even if the file is deleted. A reader that opens the index
while a commit deletes files may fail to find one, and has to retry.

## 5. Merge policy

Every segment costs each query a term lookup and a cursor per query term, so segments must not
pile up. `segments_to_merge` is a simple tiered policy with merge factor F (default 10):

- a segment of n documents is in tier floor(log_F n);
- when the newest F or more segments are all in the same tier, they are merged into one.

The policy works like carrying in a base-F counter. Indexing SciFact (5,183 documents) in batches
of 100 gives, after 52 batches, segments of 1,000, 1,000, 1,000, 1,000, 1,000, 100 and 83 documents
(the manifest above). There are about F - 1 segments per tier, so O(F log_F N) segments in all,
and each document is rewritten O(log_F N) times.

Only the newest segments are merged, and the merged segment takes their place at the end. Since
merged segments are adjacent, every document keeps its position in the DocId order: merging never
changes a document's global DocId or any search result. Tests split the same documents into
segments in many random ways and check that the results are identical.

`merge_segments` does a k-way merge over the segments' sorted term lists. For each term, it
concatenates the posting lists, adding each segment's DocId offset, and re-encodes them, which
recomputes the block tables and impacts. The cost is O(postings) of the merged segments only. The
merged bytes are identical to indexing the same documents in one batch, and tests check this.

Lucene's TieredMergePolicy also merges non-adjacent segments and reclaims deleted documents. Seekr
has no deletions yet, which keeps the policy this simple.

## 6. Query evaluation

**Statistics across segments.** BM25 needs the number of documents, each term's document
frequency and the average document length. These are summed over all segments before scoring,
as Lucene's IndexSearcher does. A document therefore scores the same whichever segment holds it,
and splitting or merging never changes a result. Segments are searched one after another into one
shared top-k heap, with global DocId = segment base + local DocId. Documents still arrive in
increasing DocId order, and the threshold reached in one segment carries over to the next.

**Document-at-a-time.** Each query term gets a cursor on its posting list in the segment, and the
cursors move forward together in DocId order. A document is scored once and completely, by summing
its terms' BM25 contributions in sorted term order. Hits are ranked by score, with ties going to
the lower DocId. Memory is O(q + k) for q query terms.

**Exhaustive OR.** Repeatedly take the smallest current DocId among the cursors, score that
document, and move the cursors that are on it. It scores every document that has any query term:
the baseline.

**AND, by leapfrogging.** The shortest list proposes a candidate, and the others `advance()` to it.
If a list overshoots, its DocId becomes the new candidate. A candidate that every list lands on is
in all of them. Since `advance()` skips blocks through the table, intersecting a short list with a
long one decodes few of the long one's blocks.

**WAND** (Broder et al., 2003). Each term gets an upper bound: the highest score of any of its
postings, the best over its blocks' impacts. The cursors are kept sorted by current DocId. Their
bounds are added up in that order until the sum could beat the current k-th best score (the
*threshold*). The cursor where that happens is the *pivot*. A document before the pivot's can only
be on the cursors before the pivot, and their bounds together can't beat the threshold, so the
search skips straight to the pivot's document: it advances one of the cursors behind it and looks
again. Once every cursor up to the pivot is on the pivot's document, that document is scored. Two
details matter:

- After a cursor moves, it is bubbled towards the end of the order. Usually this is a step or two,
  instead of a full re-sort on every move.
- A document enters the top k only if its score is strictly above the threshold. An equal score
  would lose the tie, because the documents already kept have lower DocIds.

**Block-Max WAND** (Ding and Suel, 2011). After finding the pivot, it looks up, for each cursor up
to the pivot, the block that would hold the pivot's document. This uses the table only and decodes
nothing. It then adds up those blocks' maxima. If even that sum can't beat the threshold, no
document can, up to the end of the nearest of those blocks (or the next cursor's document). So the
candidate with the largest bound skips there. Otherwise the search proceeds as WAND.

### Identical results, to the last bit

All three algorithms must return exactly the same hits and scores. Tests compare them bit for bit,
against each other and against a brute-force reference, on random corpora split into segments at
random. Hand-built cases cover the edges random data rarely hits:
- a hit that beats the threshold by only 0.02%;
- a hit on the first document after a block that Block-Max WAND skips.

The benchmarks abort on any difference. Two things make this hold.

**1. Every score is computed the same way.** Every algorithm scores a document by the same
function, summing in the same order. The library is built with `-ffp-contract=off`, so the compiler
can't fuse a multiply and an add into one instruction at some call sites and not at others.

**2. Skipping is safe under float rounding.** In exact arithmetic, a document's score is at most
the sum of its terms' bounds. But both are computed in float and rounded differently, so a
document's computed score can come out a few units in the last place above the computed sum of
bounds. A document skipped because its computed bound merely equals the threshold might then have
had a computed score above it. So a sum of bounds B is scaled up before the comparison. Documents
are skipped only if

    B * (1 + (2n + 32) * 2^-24) <= threshold        (n = number of query terms)

Proof sketch. Let u = 2^-24, the unit roundoff of float: every float operation returns its exact
result times (1 + d) with |d| <= u. `Bm25::term_score` performs 10 operations on non-negative
values:
- 3 for the numerator: k1 + 1, weight * tf, and their product;
- 6 for the denominator: 5 for the length normalization, plus tf + norm;
- 1 division.

So its computed result lies between s(1-u)^4/(1+u)^6 and s(1+u)^4/(1-u)^6, where s is the exact
value for the same float inputs. A block's impacts include a pair that beats or equals the
document's own, so its exact bound is >= s. Comparing the upper estimate of one computed value with
the lower estimate of the other gives

    computed term score <= computed bound * ((1+u)/(1-u))^10.

Then the sums. The score adds at most n positive terms, which is at most (1+u)^(n-1) above the
exact sum of the computed terms. The bounds add the bounds of a superset of the document's terms,
which is at least (1-u)^(n-1) below its exact sum. All values are positive, so in all:

    computed score <= B * ((1+u)/(1-u))^(n+9) <= B * (1 + (2n+18)u + 4(n+9)^2 u^2).

That is below B * (1 + (2n+32)u) whenever 4(n+9)^2 u <= 13, that is for n up to about 7,600. The
search rejects queries of more than 1,024 distinct terms (Lucene's default clause limit), which is
well within that. The product with the margin is computed in double, whose rounding (2^-53) fits in
the remaining slack, and compared with the threshold exactly. So if B * margin <= threshold, the
document's score is <= threshold too, and it could not have entered the top k. The margin loosens
the bounds by only about 3 * 10^-6 for an 8-term query. It is needed in practice, not just in
theory: with the margin removed, the randomized tests that compare WAND with exhaustive search fail.

## 7. Vector index (HNSW)

`HnswIndex` finds the vectors most similar to a query vector, for semantic search. Comparing the
query with every vector is exact but O(N * dim). HNSW (Malkov and Yashunin, 2016) gives up a
little accuracy for far fewer comparisons.

**The graph.** Every vector is a node, linked to some of the vectors near it. A search starts at
a fixed node and repeatedly moves to nodes closer to the query. So that it needn't cross the whole
graph in small steps, the nodes are also arranged in layers, like a skip list: all are on layer 0,
about 1 in M also on layer 1, 1 in M^2 on layer 2, and so on. The search finds the closest node on
each upper layer, which is sparse and quickly crossed, and goes down from there. On layer 0 it
keeps the `ef` best nodes found so far, and stops when the closest node it hasn't expanded yet is
worse than all of them.

**Choosing links.** A new node is linked to M nodes on each of its layers, picked from the
`ef_construction` closest by the paper's heuristic (Algorithm 4): a candidate is taken only if it
is closer to the new node than to every neighbour already taken. Linking to simply the M closest
fails on clustered data: they may all be in one cluster and link to each other, and no link leads
out. A test builds far-apart clusters and checks that every one can be reached. Links go both
ways. A node that ends up with too many (more than 2M on layer 0, M above) keeps the best, chosen by
the same heuristic.

**Similarity.** Vectors are normalized when added, so cosine similarity is the inner product, and
ranking by it is the same as ranking by Euclidean distance. The kernel has a scalar version and an
AVX2 + FMA version (CMake option `SEEKR_AVX2`, on by default on x86-64). The processor is checked
at run time, so one binary runs everywhere. The scalar version can't be vectorized by the compiler
on its own: that would reorder float additions, which changes the result. The two therefore differ
in the last bits, and a graph built with one is not byte-for-byte the graph built with the other.

**Memory layout.** Layer 0 is a single array with 2M + 1 slots per node (the number of links, then
the links), so reaching a node's links takes one multiplication and no pointer. Only 1 in M nodes
has links above it, and each of those has an array of its own. Vectors are in one array too.

**Prefetching.** The vectors a search visits are all over memory, so most comparisons wait for a
cache miss. When a node is expanded, the vectors of all its neighbours are requested first and
compared afterwards, so the waits overlap. On the 57,638 embeddings of FiQA this made searches
about 25% faster. Prefetching more than the start of each vector didn't help further.

**Layers without shared state.** A node's top layer is computed from a hash of (seed, node
number), not from the next output of a random generator. The layers are then the same whatever
the number of threads or their timing, and a single-threaded build always gives identical bytes.

### Concurrent inserts

`add(vectors, threads)` lets several threads insert at once, each taking the next vector. All
containers are resized before the threads start, so only links and the entry point are shared:

- each node's links are guarded by one of 1,024 mutexes, picked by the node's number;
- the entry point has a mutex of its own.

A thread holds at most one link mutex at a time, so there is no order to get wrong and no deadlock.
It copies a node's links under the lock and computes distances after releasing it. hnswlib instead
holds the new node's lock for the whole insertion. That is simpler to reason about, but needs
an argument for why two such locks never wait for each other.

Not holding it has one consequence. Once a new node is linked on an upper layer, other threads
can find it and link to it on the layers below, before it has chosen its own links there. So the
search for a node's neighbours may return the node itself, which is dropped, and a link may already
exist when it is added, so `add_links` merges and skips duplicates. A test with 12 threads racing
on 300 tiny graphs covers both. CI runs all tests under ThreadSanitizer.

The graph of a multi-threaded build depends on timing. Its recall is as good; only which few
neighbours are missed varies.

### File format

| Section | Bytes                | Contents                                                       |
|---------|----------------------|----------------------------------------------------------------|
| header  | 40                   | `SEEKRHNS`, u32 version (1), u32 dim, u32 M, u32 ef_construction, u64 seed, u32 count, u32 entry node |
| levels  | count                | each node's top layer, one byte                                |
| links   | varies               | per node, per layer from 0 up: u32 number of links, then the linked nodes as u32 |
| vectors | 4 * dim * count      | the normalized vectors, float32                                |

Loading checks everything a search relies on: the entry node is on the top layer, every link leads
to a node on the same layer, no node has too many links, and every vector has length 1. Tests
corrupt bytes at random and truncate the file at every length, as for segments. The file is read
into memory, not mapped. Links take a varying number of slots in the file and a fixed number in
memory, where the index can also grow.

### Recall and speed

`build/release/bench/hnsw_bench` on 20,000 synthetic clustered vectors of 384 dimensions (200
clusters, M = 16, ef_construction = 200), same machine as section 10, searches on one thread:

| ef           | recall@10 | Time per query |
|--------------|----------:|---------------:|
| 10           |     0.896 |          60 us |
| 20           |     0.975 |          95 us |
| 50           |     0.998 |         166 us |
| 100          |     0.999 |         283 us |
| exact search |     1.000 |       1,288 us |

| Build threads | Time (median of 3) | Speedup |
|---------------|-------------------:|--------:|
| 1             |             12.5 s |    1.0x |
| 4             |             2.92 s |    4.3x |
| 8             |             1.71 s |    7.3x |
| 16            |             1.21 s |   10.3x |

The processor has 8 cores with 2 threads each. The 4-thread build was slightly more than 4 times
as fast in every run. The larger total L2 cache of 4 cores is a likely reason, but this wasn't
confirmed. One dot product of 384 dimensions takes 419 ns with the scalar kernel and 34 ns with
AVX2, 12 times less.

## 8. Embeddings

Semantic search needs every document and query as a vector. Seekr uses
[all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2): 384 dimensions,
reads the first 256 tokens of a text, and is small enough to embed a query on a CPU in a few
milliseconds. Documents are embedded as "title text", the same string BM25 indexes.

There are two ways to run it, and they give the same vectors:

- **`scripts/embed.py`** (default) uses sentence-transformers, on a GPU if there is one. The model
  revision and every package are pinned.
- **`seekr-embed`** and the `Embedder` class run it in C++ with ONNX Runtime, for a server that
  embeds queries without Python. ONNX Runtime is a large dependency that only this needs, so it is
  behind the CMake option `SEEKR_ONNX`, off by default.

**Vector files.** Both write a `.f32` file: a 32-byte header, then float32 rows in the order of the
corpus's lines (`embed.py` documents the layout). The header holds a hash of the document ids in
order. Vectors carry no ids, so a file made from another version of the corpus would load fine and
silently give every document the wrong vector. Comparing hashes catches that.

**The tokenizer** is written from scratch (`BertTokenizer`): normalize the text, split it into
words, then split each word greedily into the longest pieces in the model's vocabulary
(WordPiece). What normalization does to each character (lower case, accents removed) comes from a
table that `scripts/gen_bert_unicode.py` generates by asking the reference implementation about every
Unicode code point. The table is therefore exact whichever Unicode version the reference uses.

**After the network**, the token vectors are averaged into one, as the model was trained, and
normalized.

How the two were compared:
- all 1,112,064 code points normalize as in the reference: a unit test compares checksums;
- token ids are equal on 60,000 random strings mixing scripts, accents, emoji, control characters
  and over-long words;
- on the 16,573 documents and queries of SciFact (all), NFCorpus (documents) and FiQA (queries), no
  component of any vector differs by more than 3 * 10^-7.

The one known difference is deliberate. If a text literally contains a special token such as
`[SEP]`, the reference turns it into that token, and Seekr splits it like other text.

## 9. Hybrid search

BM25 finds documents that share the query's words. Vectors find documents that mean the same, in
other words. Each misses documents the other finds, so the hybrid mode runs both and fuses their
rankings (`hybrid_search`):

1. BM25 takes its best 100 documents on a second thread, while HNSW takes its best 100 on the
   calling thread (`--candidates` changes the number). The two share only read-only data.
2. The two rankings are fused, and the best k documents are returned.

BM25 scores and cosine similarities can't simply be added: cosine is at most 1, and BM25 has no upper
limit and depends on the query. There are two ways around it (`fusion.hpp`):

- **Reciprocal Rank Fusion** (default) ignores scores. A document gets 1 / (60 + rank) from each
  ranking it is in. There is nothing to tune and no score scale to get wrong, but a document that
  wins by a wide margin counts no more than one that wins narrowly.
- **Weighted sum.** Each ranking's scores are scaled to [0, 1] (min-max), then summed with weight
  alpha for the semantic side. It keeps the margins, and alpha can shift the balance per corpus. But
  the scale depends on the lowest score among the candidates, so changing their number changes the
  fused scores. A document that only one side found gets 0 from the other.

**Where the threads come from.** Every hybrid query starts a thread with `std::async`, which costs
tens of microseconds. That is small next to the searches themselves, and needs no pool to size or
shut down.

### One vector index per index, not per segment

Posting lists are split into segments, but there is a single HNSW graph over all documents. The
alternative, which Lucene chose, is a graph per segment.

|                       | One graph (Seekr)                  | A graph per segment (Lucene)            |
|-----------------------|------------------------------------|-----------------------------------------|
| Search                | one graph, O(log N)                | every segment's graph, then merge       |
| Adding documents      | insert into the graph in memory    | build a small graph for the new segment |
| Writing a commit      | the whole vector file again        | only the new segment's graph            |
| Merging segments      | nothing to do: DocIds don't change | rebuild the merged graph, the main cost |

One graph makes searches fast and merges free. The price is that each commit rewrites the vector
file, 1.6 KB per document, however few documents are new. That suits an index which is searched far
more often than it is written to, and commits that batch many documents.

## 10. Lexical search measurements

Setup: AMD Ryzen 7 7840HS, WSL2 Ubuntu 24.04, GCC 13.3 Release (-O3). Single thread pinned to one
core, index files in the page cache. Times are the best of 5 runs, averaged over all of a corpus's
test queries. The corpora and queries are from BEIR. Results were identical across the three
algorithms in every run.

**Index size** (one batch per 100,000 documents):

| Corpus     | Documents | Segments | Postings | Index    | Corpus JSONL |
|------------|----------:|---------:|---------:|---------:|-------------:|
| SciFact    |     5,183 |        1 |    0.51M |  2.3 MiB |      7.7 MiB |
| FiQA       |    57,638 |        1 |    3.73M | 11.5 MiB |     45.7 MiB |
| TREC-COVID |   171,332 |        2 |    13.3M | 42.2 MiB |    211.1 MiB |

On FiQA and TREC-COVID a posting takes 2.2 bytes in the blocks, 0.26-0.28 in block tables and
0.12-0.14 in impacts (2.3 impacts per block). Two plain 32-bit integers would take 8 bytes.
Document lengths, ids and terms add 0.7 bytes per posting, for 3.2-3.3 in all.

**Mean latency per query, in ms:**

| Corpus (queries, terms/query) | k    | Exhaustive | WAND             | Block-Max WAND   |
|-------------------------------|-----:|-----------:|-----------------:|-----------------:|
| FiQA (648, 8.0)               | 10   | 1.94       | **1.23** (1.58x) | 1.40 (1.39x)     |
|                               | 100  | 1.94       | **1.84** (1.05x) | 2.02             |
|                               | 1000 | **2.53**   | 2.80             | 3.10             |
| TREC-COVID (50, 8.2)          | 10   | 5.68       | **3.40** (1.67x) | 3.80 (1.50x)     |
|                               | 100  | 5.85       | **4.11** (1.42x) | 5.28 (1.11x)     |
|                               | 1000 | **7.06**   | 7.22             | 7.32             |
| Synthetic (200, 2-6)          | 10   | 0.323      | 0.233 (1.39x)    | **0.207** (1.56x)|
|                               | 100  | 0.373      | **0.330** (1.13x)| 0.348 (1.07x)    |
|                               | 1000 | **0.731**  | 0.735            | 0.753            |

The synthetic corpus is `bench/search_benchmark.cpp`: 200,000 documents of 20-180 words drawn
from a Zipf distribution over 100,000 words. Run it with `build/release/bench/seekr_bench`.

**Work per FiQA query at k = 10** (counted with an instrumented build):

| Algorithm      | Documents scored | Blocks decoded |
|----------------|-----------------:|---------------:|
| Exhaustive     |           28,553 |            381 |
| WAND           |              791 |            372 |
| Block-Max WAND |              616 |            366 |

What the numbers say:

- WAND scores 36 times fewer documents than exhaustive search, but is only 1.6 times faster,
  because it still decodes nearly every block. The candidates it must check are the documents of
  the rarer query terms, spread over the whole DocId range. On collections this size, nearly every
  128-posting block of a long list contains one of them. What WAND saves here is scoring, not
  decoding.
- At k = 1000 the threshold stays low, so the bounds rarely rule a document out. Keeping cursors
  sorted and finding pivots then costs more than it saves.
- Block-Max WAND scores 22% fewer documents and takes 13% fewer steps than WAND, but the extra
  bound check at every step costs more than that on the BEIR queries. Rare terms have a single
  block, whose bound is the list's, and the check rules a range out at only 15% of steps. It wins
  on the synthetic corpus at k = 10. **WAND is the default** (`--algorithm` selects another).

Profiling with callgrind pointed at the changes below. The effect of the two marked (*) was
measured separately on FiQA at k = 10, by putting the old code back in an otherwise identical
Release build and alternating the binaries (medians of three rounds; single runs vary by about 5%).

- **Table reads (*).** The block table's 32-bit loads were written as a loop over bytes, which GCC
  doesn't turn into one load (Clang does). Written as a single expression, each is one `mov`. WAND
  got 9% faster and Block-Max WAND, which reads the table at every step, 7%.
- **Branch-free search (*).** Where a target lands inside a block is unpredictable, so the binary
  search there uses conditional moves instead of `std::lower_bound`'s branches. Both got about 5%
  faster.
- **Precomputed block bounds.** Every block's bound is computed once per query (they are all needed
  for the term bound anyway), not decoded again from the impacts on demand.
- **A fast path.** Before searching the table, Block-Max WAND first checks the cursor's own block,
  which usually already reaches the pivot.
- **Tried and reverted:** decoding a block's frequencies only when first needed, as Lucene does.
  Nearly every block decoded here has a scored document in it, so the instruction count didn't
  change.

SciFact retrieval quality is unchanged from the in-memory index of M2: nDCG@10 0.6769 and
Recall@100 0.9287 for all three algorithms, whether the index is one segment, 8, or 52 batches
merged down to 7.

## 11. Limitations

- **No deletions or updates.** Supporting them would take a per-segment bitmap of deleted
  documents, and merges that drop them.
- **One writer at a time.** This is not enforced by a lock file.
- **No checksums.** Corruption is caught structurally: every count, offset and gap is checked, so
  it can't cause an out-of-bounds read. A flipped bit that still decodes to valid values goes
  unnoticed, though. Lucene ends every file with a CRC32.
- **Small lists pay for a full block table entry.** Lists of one or two postings, most of the
  terms, still carry a 12-byte table entry. Lucene stores such lists inline in the term dictionary.
- **Byte-at-a-time varints.** Decoding is now most of WAND's time. A SIMD-friendly codec (PFor,
  StreamVByte) would decode several times faster, and is the next lever.
- **No MaxScore.** For long queries and large k, MaxScore (which Lucene now prefers for
  disjunctions) would likely beat both WANDs.
- **Every commit rewrites the vector file** (section 9).
- **The vector index has no deletions either**, and it must fit in memory: vectors are stored as
  full float32 values. Quantizing them (int8, or product quantization) would take 4 to 30 times
  less, for some recall.
