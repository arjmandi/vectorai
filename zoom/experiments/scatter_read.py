"""The remaining 416 responses per request, independent of evidence outcomes."""

import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.edge_data import digest
from src.review_tokens import Tape
from src.role_features import HOME, M
from src.role_grade import PRIMARY
from src.vertex_data import titles
from src.vertex_study import verify

from .common import write
from .influence_read import BATCH, MAX, obtain, weights
from .race_data import encode, tokenizer
from .race_device import physical
from .role_panel import get
from .volume_data import full


def path(b):
    if b not in (*titles("val"), *titles("test")):
        raise ValueError("Check book identity")
    return HOME / f"scatter-{b}.npz"


def identity(name, b, table):
    (selected,) = (r for r in table if int(r["book"]) == b)
    dest = path(b)
    if name not in ("val", "test") or b not in titles(name) or digest(dest) != selected["sha256"]:
        raise ValueError("Unknown observation")
    return dest


def score(b, net, data, ref, smoke=False):
    begin = time.perf_counter()
    x = full(b)
    use = data["title"] == b
    n = min(2, int(use.sum())) if smoke else int(use.sum())
    q = x["questions"][:n]
    s = data[PRIMARY][use][:n]
    rank = np.argsort(-s, axis=1, kind="stable").astype("i")
    np.testing.assert_array_equal(rank[:, :MAX], ref["k"][use][:n])
    docs = np.take_along_axis(data["ids"][use][:n], rank, axis=1)
    if np.any(np.diff(np.sort(docs), axis=1) == 0):
        raise ValueError("Repeated request-address pair")
    z, price = ref["z"][use][:n], ref["price"][use][:n]
    value = np.full_like(s, np.nan, dtype="f")
    tokens = np.zeros_like(rank)
    value[:, :MAX] = z
    tokens[:, :MAX] = price
    with TemporaryDirectory(dir=HOME) as temp:
        file = Path(temp) / "tape.npz"
        Tape.write(net.t, x["docs"], file)
        t = Tape.open(file)
    ready = time.perf_counter()
    pad = 0
    repeated = 0
    delta = []
    pairs = 0
    test = tokenizer()
    for start in range(0, n, BATCH):
        span = slice(start, start + BATCH)
        addresses = docs[span, MAX:]
        tape = t.ask(net.t, q[span], addresses)
        checks = np.unravel_index(
            np.linspace(0, addresses.size - 1, 24, dtype=int), addresses.shape
        )
        loc = list(zip(*checks, strict=True))
        ids = encode(test, [(q[start + i], x["docs"][addresses[i, j]]) for i, j in loc])
        for (i, j), raw in zip(loc, ids, strict=True):
            np.testing.assert_array_equal(raw, tape.row(i, j))
            pairs += 1
        new, padded = physical(net, tape, np.ones_like(addresses, bool), BATCH)
        value[span, MAX:] = new
        tokens[span, MAX:] = tape.prices
        pad += padded
        old = t.ask(net.t, q[start : start + 1], docs[start : start + 1, :16])
        probe, padded = physical(net, old, np.ones((1, 16), bool), BATCH)
        repeated += padded
        np.testing.assert_array_equal(old.prices[0], price[start, :16])
        delta.extend(np.abs(probe[0] - z[start, :16]))
    stop = time.perf_counter()
    if (
        value.shape != (n, M)
        or tokens.min() < 3
        or tokens.max() > 384
        or not np.isfinite(value).all()
        or max(delta) > 0.25
        or int(tokens[:, MAX:].sum()) > pad
    ):
        raise ArithmeticError("Unexpected pair count, prices or predictions")
    h = ""
    if not smoke:
        dst = path(b)
        temporary = dst.with_suffix(".stage.npz")
        inverse = np.argsort(rank, axis=1)
        scores = np.take_along_axis(value, inverse, axis=1)
        sizes = np.take_along_axis(tokens, inverse, axis=1)
        np.savez(temporary, z=scores, price=sizes)
        temporary.replace(dst)
        with np.load(dst, allow_pickle=False) as t:
            np.testing.assert_array_equal(np.take_along_axis(t["z"], rank, axis=1), value)
            np.testing.assert_array_equal(np.take_along_axis(t["price"], rank, axis=1), tokens)
        h = digest(dst)
    return dict(
        book=b,
        n=n,
        new=n * (M - MAX),
        all=n * M,
        tokens=int(tokens[:, MAX:].sum()),
        padded=pad,
        all_tokens=int(tokens.sum()),
        probes=pairs,
        repeated=len(delta),
        extra_padded=repeated,
        maximum=max(delta),
        mean=np.mean(delta),
        setup=ready - begin,
        elapsed=stop - ready,
        sha256=h,
    )


def main(split):
    if split not in ("smoke", "val", "test"):
        raise ValueError("Choose group")
    for item in ("SCATTER", "SCATTER-READ", "INFLUENCE-READ", "INFLUENCE-RESULTS"):
        verify(item + ".sha256")
    if split == "test":
        verify("SCATTER-VAL.sha256")
    smoke = split == "smoke"
    k = "val" if smoke else split
    data = get(k)
    ref = obtain(k, data)
    net = weights()
    ledger = []
    for b in (16,) if smoke else titles(split):
        r = score(b, net, data, ref, smoke)
        ledger.append(r)
        print(k, b, r["new"], r["tokens"], round(r["elapsed"], 2), r["maximum"], flush=True)
        if not smoke:
            write("scatter_" + k + "_read", ledger)


if __name__ == "__main__":
    main(sys.argv[1])
