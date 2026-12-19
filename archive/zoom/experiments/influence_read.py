"""Fresh GPU judgments on 96 competing passages per question. No answer lookup."""

import csv
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
import numpy as np

from src.data import CACHE, RESULTS
from src.edge_data import digest
from src.review_tokens import Tape
from src.role_features import HOME
from src.role_grade import PRIMARY
from src.vertex_data import titles
from src.vertex_study import verify

from .common import write
from .race_data import HOME as RACE
from .race_data import encode, tokenizer
from .race_device import model, physical
from .role_panel import get
from .swift_score import SPEC, file
from .volume_data import full

MAX = 96
BATCH = 32
DEPTHS = (8, 24, 48, 64, 96)
MODEL = {
    RACE
    / "survival-2.safetensors": "15604783ca0c97978a00a2a7898d42d0d4da064540aee13dc36d711ee85970d8",
    CACHE
    / "ettin/tokenizer.json": "28c5e078e4c52aa37cf0e6de1a212878f3dbd58dd1c70466298efe0b6b86db35",
    CACHE
    / "ettin/model.safetensors": "1fb540f3ad6cd4d4e4c5cfe3be48586f1fd50ae80578f2d430d1b74f5d52d95e",
}


def weights():
    if SPEC != "survival-2" or any(digest(k) != v for k, v in MODEL.items()):
        raise ValueError("Check review weights")
    if mx.default_device() != mx.gpu:
        raise ValueError("Use physical GPU")
    return model(SPEC)


def selection(raw):
    if raw.ndim != 2 or raw.shape[1] != 512 or not np.isfinite(raw).all():
        raise ValueError("Check evidence ranker")
    return np.argsort(-raw, axis=1, kind="stable")[:, :MAX].astype("i")


def path(b):
    return HOME / f"influence-{b}.npz"


def obtain(split, data):
    if split not in ("val", "test"):
        raise ValueError("Invalid group")
    verify(f"INFLUENCE-{split.upper()}.sha256", (f"results/influence_{split}_read.csv",))
    with (RESULTS / f"influence_{split}_read.csv").open() as f:
        ledger = list(csv.DictReader(f))
    if [int(v["book"]) for v in ledger] != list(titles(split)):
        raise ValueError("Wrong shelf")
    out = []
    for r in ledger:
        b = int(r["book"])
        want = data["title"] == b
        target = path(b)
        if digest(target) != r["sha256"]:
            raise ValueError("Unsealed reviews")
        with np.load(target, allow_pickle=False) as t:
            selected = selection(data[PRIMARY][want])
            np.testing.assert_array_equal(t["k"], selected)
            np.testing.assert_array_equal(
                t["ids"], np.take_along_axis(data["ids"][want], selected, axis=1)
            )
            if t["price"].min() < 3 or t["price"].max() > 384 or not np.isfinite(t["z"]).all():
                raise ValueError("Invalid observations")
            out.append({k: t[k] for k in ("k", "z", "price")})
    return {k: np.vstack([v[k] for v in out]) for k in out[0]}


def paid(review, depth):
    if depth not in DEPTHS:
        raise ValueError("Unpriced width")
    # Own the shortened arrays. A downstream observer gets no view of the tail.
    return {k: np.array(v[:, :depth], copy=True, order="C") for k, v in review.items()}


def collision(b, ids, z, price):
    with np.load(file(b), allow_pickle=False) as t:
        docs = np.take_along_axis(t["ids"], t["pairs_sel"], axis=1)
        old = t["pairs_z"]
        count = t["pairs_t"]
    if len(ids) > len(docs):
        raise ValueError("Wrong question set")
    hits = []
    for i, row in enumerate(ids):
        _, ix, iy = np.intersect1d(row, docs[i], assume_unique=True, return_indices=True)
        np.testing.assert_array_equal(price[i, ix], count[i, iy])
        hits.extend(np.abs(z[i, ix] - old[i, iy]))
    if len(hits) < len(ids) or not np.isfinite(hits).all() or max(hits) > 0.25:
        raise ArithmeticError("Inconsistent scale")
    return dict(compared=len(hits), maximum=max(hits), mean=np.mean(hits))


def capture(b, data, reader, smoke):
    start = time.perf_counter()
    x = full(b)
    want = data["title"] == b
    n = min(3, int(want.sum())) if smoke else int(want.sum())
    selected = selection(data[PRIMARY][want][:n])
    docs = np.take_along_axis(data["ids"][want][:n], selected, axis=1)
    q = x["questions"][:n]
    with TemporaryDirectory(dir=HOME) as temp:
        file = Path(temp) / "tape.npz"
        Tape.write(reader.t, x["docs"], file)
        tape = Tape.open(file)
    ready = time.perf_counter()
    z = []
    prices = []
    total = 0
    probes = 0
    reference = tokenizer()
    for a in range(0, n, BATCH):
        addresses = docs[a : a + BATCH]
        pairs = tape.ask(reader.t, q[a : a + BATCH], addresses)
        where = np.unravel_index(np.linspace(0, addresses.size - 1, 15, dtype=int), addresses.shape)
        loc = list(zip(*where, strict=True))
        check = encode(reference, [(q[a + i], x["docs"][addresses[i, j]]) for i, j in loc])
        for (i, j), values in zip(loc, check, strict=True):
            np.testing.assert_array_equal(values, pairs.row(i, j))
            probes += 1
        scores, padded = physical(reader, pairs, np.ones_like(addresses, bool), BATCH)
        z.append(scores)
        prices.append(pairs.prices)
        total += padded
    z = np.vstack(z)
    price = np.vstack(prices)
    if z.shape != (n, MAX) or price.shape != z.shape or price.sum() > total:
        raise ValueError("Missing review")
    wall = time.perf_counter()
    match = collision(b, docs, z, price)
    if not smoke:
        dst = path(b)
        tmp = dst.with_suffix(".stage.npz")
        np.savez(tmp, k=selected, ids=docs, z=z, price=price)
        tmp.replace(dst)
        h = digest(dst)
    else:
        h = ""
    return dict(
        book=b,
        n=n,
        calls=z.size,
        tokens=int(price.sum()),
        padded=total,
        setup=ready - start,
        run=wall - ready,
        probes=probes,
        **match,
        sha256=h,
    )


def main(split):
    if split not in ("smoke", "val", "test"):
        raise ValueError("Choose group")
    for item in ("INFLUENCE", "INFLUENCE-READ", "ROLES-CHOICES"):
        verify(item + ".sha256")
    smoke = split == "smoke"
    if split == "test":
        verify("INFLUENCE-VAL.sha256")
    data = get("val" if smoke else split)
    reader = weights()
    ledger = []
    for b in (16,) if smoke else titles(split):
        r = capture(b, data, reader, smoke)
        print(split, b, r["calls"], round(r["run"], 3), r["compared"], r["maximum"], flush=True)
        ledger.append(r)
    if not smoke:
        write(f"influence_{split}_read", ledger)


if __name__ == "__main__":
    main(sys.argv[1])
