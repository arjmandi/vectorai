"""Sealed application data for the exact union. No grade values or question IDs stored."""

from itertools import islice

import numpy as np

from .data import CACHE
from .guten import check
from .kapok import BOUND, MAX, SIZES, SOURCES, Bank, K
from .sumac_data import table
from .tulip import digest
from .velocity_store import check_seals

HOME = CACHE / "kapok"
BLOCK = 256


def chunks(values):
    seq = iter(values)
    while True:
        r = list(islice(seq, BLOCK))
        if not r:
            break
        yield r


def path(part, j):
    check(part in SIZES and 0 <= j * BLOCK < SIZES[part])
    return HOME / (f"bank-{part}-{j:04d}.npz")


def combine(data):
    ptr = np.cumsum([0, *[len(b.counts) for b in data]], dtype="i")
    out = {k: np.concatenate([b.arrays()[k] for b in data], axis=0) for k in data[0].arrays()}
    return dict(ptr=ptr, **out)


def validate(d):
    ptr = d["ptr"]
    n = len(d["counts"])
    check(
        ptr[0] == 0 and ptr[-1] == n and (np.diff(ptr) >= 0).all() and (np.diff(ptr) <= BOUND).all()
    )
    check(d["words"].shape == d["orig"].shape == (n, K, 2))
    check(d["vote"].shape == (n, 2, len(SOURCES)))
    check(d["support"].shape == d["cost"].shape == (n,))
    check((d["counts"] > 0).all() and (d["counts"] <= K).all())
    check((d["support"] > 0).all() and (d["support"].astype(int) < 1 << MAX).all())
    ok = np.arange(K)[None, :] < d["counts"][:, None]
    for k in ("words", "orig"):
        a, b = d[k].transpose(2, 0, 1)
        check((a[ok] < b[ok]).all() and (a[ok] >= 0).all() and (d[k][~ok] == -1).all())
        check(((b[:, :-1] <= a[:, 1:]) | ~ok[:, 1:]).all())
    check((d["cost"] >= d["counts"]).all())


def split(d):
    validate(d)
    for lft, rgt in zip(d["ptr"][:-1], d["ptr"][1:], strict=True):
        yield Bank(**{k: v[lft:rgt] for k, v in d.items() if k != "ptr"})


def files(part):
    check(part in SIZES)
    check_seals(
        "KAPOK-BANK-PLAN", "KAPOK-CORE", "KAPOK-CAPTURE-CODE", "KAPOK-" + part.upper() + "-BANK"
    )
    n = 0
    for j, r in enumerate(table("kapok_" + part + "_bank")):
        check(j == int(r["block"]) and n == int(r["offset"]))
        f = path(part, j)
        check(digest(f) == r["sha"] and f.stat().st_size == int(r["bytes"]))
        n += int(r["pages"])
        yield r, f
    check(n == SIZES[part])


def stream(part):
    for receipt, f in files(part):
        with np.load(f) as z:
            check(
                len(z["counts"]) == int(receipt["distinct"])
                and len(z["ptr"]) == 1 + int(receipt["pages"])
            )
            yield from split(dict(z))
