"""Cheapest possible simultaneous guard for the same independent score intervals."""

import json
import sys

import numpy as np

from src.obligations import deadlines, feasible, ranks
from src.read import LENGTH
from src.suggestions import complete

from .common import Trial, write
from .protect_views import FILE, K
from .suggestions import BASE


def reference(prior, truth, price, width, rules):
    n, m = prior.shape
    assert 0 < m <= 12
    win = np.argmax(truth, axis=1)
    masks = np.arange(1, 1 << m)
    inside = (masks[:, None] & (1 << np.arange(m))) != 0
    size = inside.sum(1)
    records = {tag: [] for tag in rules}
    # Enumerate any subset that actually reads the correct first span.
    for lo in range(0, n, 96):
        hi = min(n, lo + 96)
        batch, z = np.where(inside[:, win[lo:hi]].T)
        ids = lo + batch
        inspected = inside[z]
        upper = np.where(inspected, truth[ids], prior[ids])
        info = ranks(upper - width * (~inspected), upper)
        lead = info.worst[np.arange(len(ids)), win[ids]] == 1
        cost = (inspected * price[ids]).sum(1)
        for tag, cfg in rules.items():
            du = deadlines(info, np.arange(m) >= cfg["late"], K, cfg["threshold"])
            valid = lead & feasible(du)
            row = np.full((hi - lo, 2), np.inf)
            np.minimum.at(row[:, 0], batch[valid], size[z][valid])
            np.minimum.at(row[:, 1], batch[valid], cost[valid])
            assert np.isfinite(row).all()
            records[tag].append(row)
    return {k: np.vstack(a) for k, a in records.items()}


def evaluate(split):
    t = Trial(split)
    b = t.p.astype("d")
    w, n, y = complete(b, t.o, BASE)
    settings = json.loads(FILE.read_bytes())
    rules = {
        k: settings[k] for k in ("guard3_primary", "guard3_flexible", "guard8_overall", "exact")
    }
    cost = t.o[:, :, LENGTH].astype(int)
    res = reference(b, b + y, cost, BASE["limit"], rules)
    rows = []
    for tag, a in res.items():
        for name, ids in (
            ("all", t.i),
            ("late", t.i[t.hit[:, 3:].sum(1) > 0]),
            ("miss", t.i[t.hit[t.i, w] == 0]),
        ):
            r = dict(
                policy=tag,
                subset=name,
                n=len(ids),
                min_reads=a[ids, 0].mean(),
                min_tokens=a[ids, 1].mean(),
                max_gain=cost[ids].sum() / a[ids, 1].sum(),
                all_eight=(a[ids, 0] == 8).mean(),
            )
            rows.append(r)
            if name == "all":
                print(split, r, flush=True)
    write(f"protected_views_{split}_minimum", rows)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        evaluate(job)
