#!/usr/bin/env python3
"""Downloads BEIR datasets, and the embedding model for the C++ side, into data/.

  python3 scripts/get_data.py scifact fiqa   # data/scifact/..., data/fiqa/...
  python3 scripts/get_data.py model          # data/model/model.onnx and vocab.txt

Each download is checked against a pinned SHA-256, so every run uses the same bytes. Anything
already there is kept. Needs only the standard library.
"""

import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}.zip"
BEIR_SHA256 = {
    "scifact": "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165",
    "nfcorpus": "efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b",
    "fiqa": "32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02",
    "trec-covid": "120f42a7864d2214234537733c0d2c6684e42fdfafff2c5eacf98afca6656aa0",
}
# What Seekr uses of a dataset: the documents, the queries, and which documents are relevant to
# which of the test queries.
BEIR_FILES = ["corpus.jsonl", "queries.jsonl", "qrels/test.tsv"]

# The same model and revision as in embed.py, exported to ONNX by its authors.
MODEL_URL = (
    "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/"
    "1110a243fdf4706b3f48f1d95db1a4f5529b4d41/{}"
)
MODEL_FILES = {
    "onnx/model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}


def download(url: str, sha256: str, path: Path) -> None:
    """Downloads `url` to `path`, which appears only once it is complete and its hash is right."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    print(f"downloading {url}", file=sys.stderr)
    with urllib.request.urlopen(url, timeout=60) as response, open(partial, "wb") as out:
        shutil.copyfileobj(response, out)
    with open(partial, "rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != sha256:
        partial.unlink()
        raise SystemExit(f"{url}: SHA-256 is {actual}, expected {sha256}")
    partial.rename(path)


def get_dataset(name: str, data_dir: Path) -> None:
    out_dir = data_dir / name
    if all((out_dir / file).exists() for file in BEIR_FILES):
        return
    archive = data_dir / f"{name}.zip"
    download(BEIR_URL.format(name), BEIR_SHA256[name], archive)
    with zipfile.ZipFile(archive) as zip_file:
        for file in BEIR_FILES:
            target = out_dir / file
            target.parent.mkdir(parents=True, exist_ok=True)
            with zip_file.open(f"{name}/{file}") as source, open(target, "wb") as out:
                shutil.copyfileobj(source, out)
    archive.unlink()


def get_model(data_dir: Path) -> None:
    for file, sha256 in MODEL_FILES.items():
        path = data_dir / "model" / Path(file).name
        if not path.exists():
            download(MODEL_URL.format(file), sha256, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", nargs="+", choices=[*BEIR_SHA256, "model"])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    for name in args.what:
        if name == "model":
            get_model(args.data_dir)
        else:
            get_dataset(name, args.data_dir)


if __name__ == "__main__":
    main()
