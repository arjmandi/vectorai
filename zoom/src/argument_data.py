"""Public numerical transfer panel. Keep evaluation IDs apart from embeddings."""

import csv

import numpy as np

from .data import CACHE, RESULTS
from .edge_data import digest

HOME = CACHE / "argument"
D, N, K = 128, 32, 5
N_QUERY, N_DOC = 1406, 8674
SIZES = {"query": N_QUERY, "document": N_DOC}
MODEL = HOME / "model"


def texts(kind):
    from pyarrow.parquet import read_table

    file = {"query": "queries", "document": "corpus"}[kind]
    path = HOME / "documents" / file / f"{file}-00000-of-00001.parquet"
    table = read_table(path)
    col = tuple(table.column_names)
    if col != ("_id", "title", "text") or table.num_rows != SIZES[kind]:
        raise ValueError("Check input order")
    ids = table["_id"].to_pylist()
    body = table["text"].to_pylist()
    if len(set(ids)) != len(ids) or not all(isinstance(s, str) and s for s in body):
        raise ValueError("Blank or duplicate input")
    if kind == "query":
        display = body
    else:
        display = [
            (t + " " + s).strip() for t, s in zip(table["title"].to_pylist(), body, strict=True)
        ]
    return ids, body, display


def save(name, table):
    dest = RESULTS / f"argument_{name}.csv"
    temp = dest.with_suffix(".stage")
    with temp.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    temp.replace(dest)


def read(name):
    with (RESULTS / f"argument_{name}.csv").open() as f:
        return list(csv.DictReader(f))


def vectors(kind):
    return HOME / (kind + ".npy")


def offsets(kind):
    return HOME / (kind + "_offsets.npy")


def load(kind):
    if kind not in SIZES:
        raise ValueError("Bad role")
    (r,) = [r for r in read("encoding") if r["side"] == kind]
    path = vectors(kind)
    if digest(path) != r["sha256"] or digest(offsets(kind)) != r["pointer"]:
        raise ValueError("Unsealed inputs")
    p = np.load(offsets(kind), allow_pickle=False)
    x = np.load(path, allow_pickle=False, mmap_mode="r")
    if (
        len(p) != SIZES[kind] + 1
        or p[0] != 0
        or np.min(np.diff(p)) < 3
        or p[-1] != len(x)
        or np.max(np.diff(p)) > 300
        or x.shape != (int(r["positions"]), D)
        or x.dtype != np.float32
    ):
        raise ValueError("Unexpected sizes")
    if kind == "query":
        if np.any(np.diff(p) != N):
            raise ValueError("Wrong question width")
        return x.reshape(-1, N, D)
    return x, p
