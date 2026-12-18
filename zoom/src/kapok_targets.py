"""Join the one training vote to each complete location. Never used at inference."""

import hashlib

import numpy as np

from .chervil import stream
from .guten import check
from .kapok_bank import stream as banks
from .kapok_inputs import stamp
from .lupine_fit import annotations
from .sumac_data import table


def match(b, truth):
    out = np.zeros(len(b.counts), bool)
    for u in truth.text:
        k = len(u)
        if k <= b.orig.shape[1]:
            out |= (b.counts == k) & (b.orig[:, :k] == u).all((1, 2))
    return out


def labels(batch):
    m = hashlib.sha256()
    y = np.zeros(len(batch.x), "i1")
    n = 0
    for p, b, (s, j, ident, t) in zip(stream("fit"), banks("fit"), annotations(), strict=True):
        check((p.shard, p.j, p.s["id"]) == (s, j, ident) and len(t.text) <= 1)
        stamp(m, p)
        a, z = batch.ptr[n : n + 2]
        check(np.array_equal(b.support, batch.support[a:z]))
        check(np.array_equal(batch.column("price")[a:z], b.cost))
        check(np.array_equal(batch.column("earliest")[a:z], b.words[:, 0, 0]))
        y[a:z] = match(b, t)
        n += 1
    check(n == 2615 == len(batch.ptr) - 1 and len(y) == 437313 and int(y.sum()) == 580)
    check(m.hexdigest() == table("kapok_fit_bank")[-1]["inputs"])
    exact = table("kapok_fit_ceilings")
    good = next(r for r in exact if r["rule"] == "union" and r["subset"] == "all")
    for w in (48, 112, 224):
        check(int(good["screen" + str(w)]) == np.sum((y > 0) & (batch.column("price") <= w)))
    return y
