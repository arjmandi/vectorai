"""Verify every issued token against the original tokenizer with no passage cache."""

import hashlib
import tempfile
from pathlib import Path
from time import perf_counter as clock

import numpy as np

from src.data import CACHE
from src.review_tokens import Tape

from .common import write
from .hop_data import titles
from .race_data import Volume, tokenizer


def compare(docs, q, ids, file):
    dense, thin = tokenizer(), tokenizer()
    t = clock()
    Tape.write(thin, docs, file)
    source = Tape.open(file)
    cost = clock() - t
    build = clock()
    pairs = source.ask(thin, q, ids)
    price = clock() - build
    times = []
    length = 0
    for start in range(0, len(ids), 8):
        end = min(start + 8, len(q))
        keys = [(i, j) for i in range(start, end) for j in range(ids.shape[1])]
        seq = [(q[i], docs[ids[i, j]]) for i, j in keys]
        t = clock()
        truth = dense.encode_batch(seq)
        before = clock()
        answer = [pairs.row(i, j) for i, j in keys]
        after = clock()
        for p, (x, y) in enumerate(zip(truth, answer, strict=True)):
            if not np.array_equal(x.ids, y):
                raise ValueError(f"Different at pair {keys[p]}")
            length += len(y)
        times.append([before - t, after - before])
    if length != pairs.prices.sum():
        raise ValueError("Invalid invoice")
    direct, read = np.sum(times, axis=0)
    return dict(
        pairs=ids.size,
        n=len(q),
        tokens=length,
        bytes=file.stat().st_size,
        direct=direct,
        build=cost,
        quote=price,
        access=read,
        extra=0,
    )


def run():
    assert (
        len(
            {
                hashlib.sha256((CACHE / folder / "tokenizer.json").read_bytes()).digest()
                for folder in ("ettin", "ettin400")
            }
        )
        == 1
    )
    lengths = [0, 1, 2, 189, 190, 191, 192, 380, 381, 382, 500, 1300]
    extra = ["[SEP] [CLS]", " tea — Tea! \n 魚 ", "É ﬀe 👋"]
    docs = [" xyz" * t for t in lengths] + [" the" * t for t in lengths] + extra
    q = [" the" * t for t in lengths] + [" xyz" * t for t in lengths] + extra
    with tempfile.TemporaryDirectory(dir=CACHE) as folder:
        path = Path(folder) / "test.npz"
        print(compare(docs, q, np.tile(np.arange(len(docs)), (len(q), 1)), path), flush=True)
        out = []
        for j in [16, *titles("test")]:
            v = Volume(j)
            result = compare(v.x["docs"], v.x["questions"], v.selected, path)
            print(j, result, flush=True)
            out.append(dict(book=j, **result))
        write("race_tokens", out)


if __name__ == "__main__":
    run()
