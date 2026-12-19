import csv
import json

import numpy as np

from src.field import ROOT

TMP = ROOT / "tmp"
DATA = ROOT / "data"
OUT = ROOT / "output"
RESULTS = ROOT / "results"
BOOKS = ["alice", "oz"]


def passages(b):
    return json.loads((TMP / f"{b}-passages.json").read_text())


def pooled(b):
    with np.load(TMP / f"{b}-pooled.npz") as f:
        return dict(f)


def token(b, k):
    return np.load(TMP / f"{b}-{k}.npy", mmap_mode="r")


def labels(b, name="questions"):
    with (DATA / f"{name}.tsv").open() as f:
        return [r for r in csv.DictReader(f, delimiter="\t") if r["book"] == b]


def write(name, rows):
    with (RESULTS / f"{name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read(name):
    with (RESULTS / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def dump(name, d):
    (RESULTS / f"{name}.json").write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n")


def supports(b):
    return [set(map(int, r["ids"].split(","))) for r in labels(b)]


def ranks(order, gold):
    return np.array(
        [
            next((i + 1 for i, n in enumerate(o) if n in g), np.inf)
            for o, g in zip(order, gold, strict=True)
        ]
    )


def metrics(order, gold):
    r = ranks(order, gold)
    return dict(
        n=len(r),
        hit1=int(sum(r == 1)),
        hit3=int(sum(r <= 3)),
        hit10=int(sum(r <= 10)),
        mrr=float(np.mean(1 / r)),
    )
