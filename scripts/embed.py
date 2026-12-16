#!/usr/bin/env python3
"""Embeds the documents or queries of a BEIR JSONL file with all-MiniLM-L6-v2.

  python3 scripts/embed.py data/scifact/corpus.jsonl data/scifact/corpus.f32
  python3 scripts/embed.py data/scifact/queries.jsonl data/scifact/queries.f32

A document's title and text are embedded together, as "title text": the same text that BM25
indexes. The model reads the first 256 tokens and ignores the rest.

The output is little-endian, and is read by include/seekr/dense/vector_file.hpp:

  bytes 0-7    "SEEKRF32"
  bytes 8-11   uint32  format version, 1
  bytes 12-15  uint32  dimensions per vector
  bytes 16-23  uint64  number of vectors
  bytes 24-31  uint64  hash of the ids, in order: 64-bit FNV-1a over each id and a newline
  bytes 32-    float32 the vectors, one after another, in the order of the input's lines

The hash lets the reader check that a vector file belongs to a corpus and is in the same order.
"""

import argparse
import json
import struct
import sys
import time
from pathlib import Path

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"  # pinned: a model can change on the hub


def read_texts(path: Path) -> tuple[list[str], list[str]]:
    """The ids and the texts of a JSONL file."""
    ids, texts = [], []
    with open(path, encoding="utf-8") as lines:
        for line in lines:
            if not line.strip():
                continue
            record = json.loads(line)
            title = record.get("title") or ""
            ids.append(record["_id"])
            texts.append(f"{title} {record['text']}" if title else record["text"])
    return ids, texts


def hash_ids(ids: list[str]) -> int:
    result = 0xCBF29CE484222325
    for id in ids:
        for byte in id.encode() + b"\n":
            result = ((result ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", type=Path, help="corpus.jsonl or queries.jsonl")
    parser.add_argument("output", type=Path, help="the .f32 file to write")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", help="cuda or cpu (default: cuda if there is one)")
    args = parser.parse_args()

    # Imported late: it takes seconds, and --help and a wrong path shouldn't have to wait for it.
    ids, texts = read_texts(args.input)
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL, revision=REVISION, device=args.device)
    start = time.perf_counter()
    vectors = model.encode(
        texts,
        batch_size=args.batch_size,
        normalize_embeddings=True,
        show_progress_bar=sys.stderr.isatty(),
    ).astype("<f4")
    elapsed = time.perf_counter() - start

    header = struct.pack("<8sIIQQ", b"SEEKRF32", 1, vectors.shape[1], len(ids), hash_ids(ids))
    partial = args.output.with_name(args.output.name + ".part")
    with open(partial, "wb") as out:
        out.write(header)
        vectors.tofile(out)
    partial.rename(args.output)  # only a complete file gets the final name
    print(
        f"embedded {len(ids)} texts in {elapsed:.1f} s ({len(ids) / elapsed:.0f}/s) "
        f"on {model.device}; wrote {args.output}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
