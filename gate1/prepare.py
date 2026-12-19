"""Materialize only frozen public inputs in ignored scratch directories.

Run from gate1/ in a clean checkout. Existing inputs must match the pinned digests.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

from common import BABI_HASH, BOOK, BOOKS, CACHE, MINILM, RAYS, ZOOM, verify

BABI_URL = "https://s3.amazonaws.com/text-datasets/babi_tasks_1-20_v1-2.tar.gz"


def fetch(url, output, expected):
    if not output.is_file():
        output.parent.mkdir(exist_ok=True, parents=True)
        tmp = output.with_suffix(output.suffix + ".part")
        subprocess.run(
            [
                "curl",
                "--fail",
                "--location",
                "--retry",
                "3",
                "--silent",
                "--show-error",
                "--output",
                tmp,
                url,
            ],
            check=True,
        )
        verify(tmp, expected)
        tmp.replace(output)
    verify(output, expected)
    return output


def encoder():
    paths = json.loads((BOOK.parent / "data" / "sources.json").read_text())["encoder"]
    if not (MINILM / "model.safetensors").exists():
        subprocess.run(
            [sys.executable, "-m", "experiments.setup_encoder"], check=True, cwd=BOOK.parent
        )
    for name in ("model.safetensors", "tokenizer.json"):
        verify(MINILM / name)
    for name, checksum in paths["files"].items():
        verify(MINILM / name, checksum)


def calibration():
    for name in ("wild", "glass"):
        if not (BOOK / f"{name}-q.npy").exists():
            code = """
import sys
import numpy as np
import torch
from src.encoder import Encoder, batch_text, read
torch.set_num_threads(5)
enc=Encoder()
records=batch_text(read(sys.argv[1]), enc.tok)
_,h=enc.features([r["text"] for r in records],True)
np.save("tmp/"+sys.argv[1]+"-q.npy",h["q"])
"""
            subprocess.run([sys.executable, "-c", code, name], check=True, cwd=BOOK.parent)
        verify(BOOK / f"{name}-q.npy")


def load_novels():
    import pyarrow.parquet as pq

    sys.path.insert(0, str(ZOOM.resolve()))
    from experiments.volume_data import BASE, SERIES, path, read

    def key(s):
        return hashlib.sha256(s.encode()).hexdigest()

    manifest = json.loads((ZOOM / "experiments" / "hop_sources.json").read_text())
    rows = []
    for name, info in sorted(manifest.items()):
        if not name.endswith(".parquet"):
            continue
        file = fetch(info["url"], BASE.parent / name, info["sha256"])
        rows += pq.read_table(file, columns=["book", "question"]).to_pylist()
    names = sorted({d["book"] for d in rows}, key=key)
    BASE.mkdir(parents=True, exist_ok=True)
    for index in BOOKS:
        for item in SERIES[index]:
            output = path(item)
            exists = output.exists()
            fetch(item["url"], output, item["sha256"])
            if not exists:
                time.sleep(2.1)
        docs, offsets = read(index)
        questions = sorted([d["question"] for d in rows if d["book"] == names[index]], key=key)
        data = dict(docs=docs, questions=questions, offsets=offsets)
        buf = json.dumps(data, ensure_ascii=False).encode()
        destination = BASE / f"source-{index}.json"
        if not destination.exists():
            destination.write_bytes(buf)
        if destination.read_bytes() != buf:
            raise ValueError("Mismatching source document or request order")
        verify(destination)
    return BASE


def projections(base):
    verify(BOOK.parent / "src" / "encoder.py")
    RAYS.mkdir(exist_ok=True, parents=True)
    files = ("k.npy", "v.npy", "queries.npz")
    missing = [i for i in BOOKS if not all((RAYS / f"{i}-{f}").exists() for f in files)]
    if missing:
        subprocess.run(
            [
                sys.executable,
                "-B",
                ZOOM / "experiments" / "rays_encode.py",
                BOOK.parent,
                base,
                RAYS,
                *map(str, missing),
            ],
            check=True,
            env={**os.environ, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"},
        )
    for b in BOOKS:
        for f in files:
            verify(RAYS / f"{b}-{f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stories-only", action="store_true")
    args = p.parse_args()
    CACHE.mkdir(exist_ok=True)
    encoder()
    fetch(BABI_URL, CACHE / "babi.tar.gz", BABI_HASH)
    if not args.stories_only:
        calibration()
        projections(load_novels())
    print("All requested inputs verified.")
