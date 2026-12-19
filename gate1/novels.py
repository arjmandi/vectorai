"""Create FP64 full-book attention targets from the frozen context projections."""

import argparse
import json
from time import perf_counter

import numpy as np
from common import (
    BOOK,
    BOOKS,
    CACHE,
    OUTPUT,
    RAYS,
    ZOOM,
    digest,
    save_array,
    save_json,
    verify,
)

SIZES = dict(zip(BOOKS, (676232, 570259, 477984, 571403), strict=True))
CALIBRATION = {"train": ("wild", 55543, 4096), "val": ("glass", 55544, 512)}


def calibration(split):
    name, seed, n = CALIBRATION[split]
    rows = np.load(verify(BOOK / f"{name}-q.npy"), mmap_mode="r")
    ids = np.random.default_rng(seed).permutation(len(rows))[:n]
    return rows[ids].reshape(n, 12, 32).astype(np.float64)


def evaluation():
    """Only the final evaluator needs these coordinates and grouping variables."""
    q, starts, strata = [], [0], []
    for book in BOOKS:
        with np.load(verify(RAYS / f"{book}-queries.npz")) as data:
            ptr = data["ptr"]
            assert ptr[0] == 0 and np.all(np.diff(ptr) > 0) and ptr[-1] == len(data["q"])
            q.append(data["q"].reshape(-1, 12, 32))
            starts.extend(starts[-1] + ptr[1:])
            strata.extend([book] * (len(ptr) - 1))
    assert len(strata) == 406 and starts[-1] == 10912
    return np.concatenate(q).astype(np.float64), np.asarray(starts), np.asarray(strata)


def original(book):
    k, v = (
        np.load(verify(RAYS / f"{book}-{t}.npy"), mmap_mode="r").reshape(-1, 12, 32)
        for t in ("k", "v")
    )
    assert k.shape == v.shape and k.dtype == v.dtype == np.float16
    return k, v


def book_size(book):
    path = verify(ZOOM / f"tmp/hop/volumes/source-{book}.json")
    size = sum(len(doc.encode()) for doc in json.loads(path.read_text())["docs"])
    assert size == SIZES[book]
    return size


def attend(q, k, v, block=64):
    """Single head, float64 softmax with all key positions in the denominator."""
    out = np.empty((len(q), v.shape[1]), dtype=np.float64)
    k, v = (np.ascontiguousarray(t, dtype=np.float64) for t in (k, v))
    for start in range(0, len(q), block):
        s = slice(start, start + block)
        logits = q[s] @ k.T
        logits /= np.sqrt(k.shape[1])
        logits -= logits.max(axis=1, keepdims=True)
        np.exp(logits, out=logits)
        out[s] = (logits @ v) / logits.sum(axis=1, keepdims=True)
        del logits
    return out


def target_path(book, split):
    return CACHE / f"novel-{book}-{split}.npy"


def targets(book, split):
    path = target_path(book, split)
    record = json.loads((OUTPUT / f"teacher-{book}-{split}.json").read_text())
    return np.load(verify(path, record["sha256"]), mmap_mode="r")


def write(book, splits):
    nbytes = book_size(book)
    k, v = original(book)
    todo = {}
    for split in splits:
        path = target_path(book, split)
        if path.exists() and (OUTPUT / f"teacher-{book}-{split}.json").exists():
            targets(book, split)
            continue
        todo[split] = calibration(split) if split in CALIBRATION else evaluation()[0]
    if not todo:
        return
    q = np.concatenate(list(todo.values()))
    y = np.empty_like(q)
    start = perf_counter()
    for head in range(12):
        y[:, head] = attend(np.ascontiguousarray(q[:, head]), k[:, head], v[:, head])
        print(book, list(todo), head + 1, round(perf_counter() - start, 2), flush=True)
    seconds = perf_counter() - start
    assert np.isfinite(y).all()
    offset = 0
    for split, coords in todo.items():
        path = target_path(book, split)
        save_array(path, y[offset : offset + len(coords)])
        offset += len(coords)
        save_json(
            OUTPUT / f"teacher-{book}-{split}.json",
            {
                "book": book,
                "utf8_bytes": nbytes,
                "fp16_kv_bytes": k.nbytes + v.nbytes,
                "positions": len(k),
                "split": split,
                "target_shape": list(coords.shape),
                "dtype": "float64",
                "sha256": digest(path),
                "joint_run_splits": list(todo),
                "joint_full_attention_seconds": seconds,
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--books", nargs="+", type=int, choices=BOOKS, default=BOOKS)
    p.add_argument("--test-only", action="store_true")
    args = p.parse_args()
    for b in args.books:
        write(b, ("test",) if args.test_only else ("train", "val"))
