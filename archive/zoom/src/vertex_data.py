"""Frozen source layouts and numeric projections for support-function experiments."""

import csv
import json

import numpy as np

from .data import CACHE, RESULTS, ROOT
from .edge_data import digest

INPUT = CACHE / "hop" / "volumes"
FOLDER = CACHE / "vertices"
MODEL = CACHE / "colbert"
SPLITS = {"train": tuple(range(16)), "val": tuple(range(16, 24)), "test": tuple(range(24, 44))}
TOTAL = {
    "train": (1643, 61713, 3695951),
    "val": (749, 32538, 2127122),
    "test": (1953, 92372, 5411306),
}
D = 96
N = 32


def titles(split):
    if split not in SPLITS:
        raise ValueError("Check title group")
    return SPLITS[split]


def ensure_sources():
    src = json.loads((ROOT / "sources.json").read_bytes())
    files = {k: v for k, v in src.items() if k.startswith("colbert/")}
    if len(files) < 7 or "colbert/model.safetensors" not in files:
        raise ValueError("Incomplete checkpoint inventory")
    for key, meta in files.items():
        path = CACHE / key
        if path.stat().st_size != meta["n"] or digest(path) != meta["sha256"]:
            raise ValueError(f"Wrong release file {key}")
    if {r.name for r in MODEL.iterdir() if r.is_file()} != {k.split("/")[1] for k in files}:
        raise ValueError("Different contents in checkpoint")
    return files["colbert/model.safetensors"]["sha256"]


def catalogue():
    with (RESULTS / "volume_colbert.csv").open() as f:
        rows = [{k: int(r[k]) for k in ("book", "docs", "n", "work")} for r in csv.DictReader(f)]
    if [r["book"] for r in rows] != list(range(44)):
        raise ValueError("Unexpected source list")
    for k, target in TOTAL.items():
        if tuple(sum(rows[b][h] for b in titles(k)) for h in ("n", "docs", "work")) != target:
            raise ValueError("Source counts changed")
    return rows


def earlier(b):
    return INPUT / f"colbert-{b}.npz"


def text(b):
    return INPUT / f"source-{b}.json"


def source(b):
    return FOLDER / f"d-{b}.npy"


def questions(b):
    return FOLDER / f"q-{b}.npy"


def signature(b, kind="docs"):
    if kind not in ("docs", "ask"):
        raise ValueError("Unknown observation")
    return FOLDER / f"{kind}-{b}.json"


def ptr(b):
    with np.load(earlier(b), allow_pickle=False) as f:
        lengths = f["doclength"]
    n = len(lengths)
    if n < 32 or n > 65535 or lengths.ndim != 1 or lengths.min() < 1 or lengths.max() > 300:
        raise ValueError("Invalid source layout")
    return np.r_[0, np.cumsum(lengths, dtype=np.int64)]


def score(query, docs, offsets, block=96):
    """Float32 MaxSim with explicit direction and document windows."""
    if query.ndim != 3 or query.shape[1:] != (N, D) or query.dtype != np.float32 or not len(query):
        raise ValueError("Invalid question dimensions")
    if (
        docs.ndim != 2
        or docs.shape[1] != D
        or offsets.ndim != 1
        or len(offsets) < 2
        or offsets[0] != 0
        or offsets[-1] != len(docs)
        or np.any(np.diff(offsets) <= 0)
        or block < 1
    ):
        raise ValueError("Invalid passage dimensions")
    q = query.reshape(-1, D)
    out = np.empty((len(query), len(offsets) - 1), np.float32)
    for first in range(0, len(offsets) - 1, 768):
        bound = min(first + 768, len(offsets) - 1)
        p = offsets[first : bound + 1]
        a = np.ascontiguousarray(docs[p[0] : p[-1]], np.float32)
        m = np.empty((len(q), bound - first), np.float32)
        for j in range(0, len(q), block):
            dot = q[j : j + block] @ a.T
            m[j : j + len(dot)] = np.maximum.reduceat(dot, p[:-1] - p[0], axis=1)
        out[:, first:bound] = m.reshape(len(query), N, -1).sum(axis=1)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite support")
    return out


def check(b, kind, strong=True):
    path = source(b) if kind == "docs" else questions(b)
    r = json.loads(signature(b, kind).read_bytes())
    if (
        r["book"] != b
        or r["kind"] != kind
        or r["source"] != digest(text(b))
        or r["record"] != digest(path)
        or strong
        and r["earlier"] != digest(earlier(b))
    ):
        raise ValueError("Frozen vectors changed")
    return r


def load(b, kind="docs", verify=True):
    if verify:
        check(b, kind)
    if kind == "docs":
        v = np.load(source(b), allow_pickle=False, mmap_mode="r")
        if v.shape != (int(ptr(b)[-1]), D) or v.dtype != np.float16:
            raise ValueError("Unexpected token layout")
    elif kind == "ask":
        v = np.load(questions(b), allow_pickle=False)
        if v.shape != (catalogue()[b]["n"], N, D) or v.dtype != np.float32:
            raise ValueError("Unexpected query layout")
    else:
        raise ValueError("Unknown channel")
    return v
