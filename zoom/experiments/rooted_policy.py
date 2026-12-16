"""Produce, validate and hash every blind list and every possible feedback list."""

import sys
import time

import numpy as np

from src.rooted_features import SIZE
from src.rooted_law import CUTS, TAIL, mix, posterior, rank
from src.rooted_value import bounds

from .common import write
from .rooted_data import checks, store
from .rooted_select import params, reopen

AUTOMATIC = (
    "start",
    "local",
    "pairs",
    "blind",
    "fraction",
    "mean",
    "mode",
    "first",
    "none",
    "every",
    "original",
)
BIDS = ("upper", "lower", "entropy", "gap")
SHARES = (10, 25, 50, 100)


def leads(order):
    head = np.broadcast_to(np.arange(3), (*order.shape[:-1], 3))
    return np.concatenate([head, 3 + order], axis=-1).astype("i")


def validate(t, n):
    if (
        t["mass"].shape != (n, 8)
        or np.any(t["mass"] <= 0)
        or not np.allclose(t["mass"].sum(1), 1.0, rtol=0.0, atol=1e-10)
        or any(not np.isfinite(v).all() for v in t.values())
    ):
        raise ValueError("Check state forecasts")
    for name in (*AUTOMATIC, "given"):
        a = t[name]
        shape = (n, 8, CUTS[-1]) if name == "given" else (n, CUTS[-1])
        if (
            a.shape != shape
            or a.dtype.kind not in "ui"
            or np.any((a < 0) | (a >= SIZE))
            or np.any(np.diff(np.sort(a, axis=-1), axis=-1) == 0)
            or (name != "original" and np.any(a[..., :3] != np.arange(3)))
        ):
            raise ValueError("Repeated or missing address")
    for name in BIDS:
        for j in CUTS[1:]:
            a = t[f"{name}_{j}"]
            if a.shape != (n,):
                raise ValueError("Missing request bids")
    return t


def plan(x, d, p):
    t = time.perf_counter()
    s = x.scores
    n = len(s)
    r = p["mask"][1]
    beta, temp = p["conditioned"]
    v = mix(s, d["conditioned"], beta)
    law = posterior(s, d["pi"], v, r, temp)
    value = time.perf_counter()
    other, given = law.propose(v, TAIL)
    out = {"mass": law.mass, "given": leads(given)}
    if not np.array_equal(given, law.given[:, :, :TAIL]):
        raise ArithmeticError("Tail exponentiation changed conditional order")
    for key, order in other.items():
        out[key] = leads(order)
    end = time.perf_counter()
    out["start"] = np.tile(np.arange(CUTS[-1], dtype="i"), (n, 1))
    for k in ("local", "pairs"):
        out[k] = leads(rank(mix(s, d[k], p[k][0]), TAIL))
    out["original"] = np.lexsort((x.ids, -x.original), axis=1)[:, : CUTS[-1]].astype("i")
    check = time.perf_counter()
    for j in CUTS[1:]:
        reach = bounds(law, other["blind"][:, : j - 3])
        reach.update(entropy=-(law.mass * np.log(law.mass)).sum(1), gap=s[:, j] - s[:, j - 1])
        for k, v in reach.items():
            out[f"{k}_{j}"] = v
    times = dict(
        posterior=value - t,
        joint=end - value,
        comparisons=check - end,
        limits=time.perf_counter() - check,
    )
    return validate(out, n), times


def fraction(t, book, share, field, depth):
    """Select the specified percentage per edition rounded up, with deterministic ties."""
    if field not in (*BIDS, "random") or depth not in CUTS[1:] or share not in SHARES:
        raise ValueError("Invalid bid comparison")
    result = np.zeros(len(book))
    bids = t[f"{field}_{depth}"] if field != "random" else None
    for b in np.unique(book):
        idx = np.flatnonzero(book == b)
        count = (share * len(idx) + 99) // 100
        if field == "random":
            result[idx] = count / len(idx)
        else:
            order = np.argsort(-bids[idx], kind="stable")
            result[idx[order[:count]]] = 1
    return result


def main(split):
    checks("POLICY")
    if split == "test":
        checks("GRADE")
    pick = params()
    rows = []
    for x, d in reopen(split):
        out, times = plan(x, d, pick)
        h = store(f"list-{x.book}", out)
        rows.append(dict(book=x.book, n=len(x.qs), **times, sha256=h))
        print("orders", x.book, len(x.qs), round(sum(times.values()), 3), flush=True)
    write(f"rooted_{split}_lists", rows)


if __name__ == "__main__":
    main(sys.argv[1])
