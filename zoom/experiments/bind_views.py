"""Freeze the three nested and unrestricted displays from public numeric hypotheses."""

import sys
import time
from collections import Counter

import numpy as np

from src.bind import check
from src.bind_views import BUDGETS, FEES, POLICIES, evaluate
from src.data import OUT, RESULTS
from src.velocity_store import check_seals

from .common import write
from .reader_replay import records as saved

FILE = OUT / "bind-views.npz"
SHAPE = (60, 30, len(FEES), len(POLICIES), len(BUDGETS))


def inputs():
    check_seals("BIND-CORE", "BIND-DISPLAY", "BIND-INPUTS", "BIND-VIEWS-CODE")
    with np.load(OUT / "bind-inputs.npz") as f:
        v, idx, books = (f[k] for k in ("phrases", "index", "books"))
    check(books.shape == (60, 2) and idx.shape == (1801,) and v.shape == (idx[-1], 3))
    check((np.diff(idx) > 0).all() and idx[0] == 0 and v[:, 2].min() > 0)
    return books, idx, v


def save(name, rows, expected=False):
    key = "bind_" + name
    if expected:
        check(saved(key) == [{k: str(v) for k, v in row.items()} for row in rows])
    else:
        check(not (RESULTS / (key + ".csv")).exists())
        write(key, rows)


def records():
    check_seals("BIND-VIEWS")
    with np.load(FILE) as f:
        data = dict(f)
    check(data["gain"].shape == data["pieces"].shape == SHAPE)
    check(int(data["pieces"].sum()) == len(data["coords"]))
    check(tuple(data["policies"].tolist()) == POLICIES)
    check(tuple(data["fees"].tolist()) == FEES)
    check(tuple(data["budgets"].tolist()) == BUDGETS)
    return data


def prepare(verify=False):
    books, idx, v = inputs()
    timing = []
    ledger = []
    seen = []
    pieces = []
    scores = []
    bounds = []
    t = time.perf_counter()
    for i, (ident, n) in enumerate(books.tolist()):
        for h in FEES:
            stats = Counter()
            elapsed = Counter()
            ordered = []
            values = []
            for j in range(30):
                k = 30 * i + j
                terms = v[idx[k] : idx[k + 1]].astype("i8")
                screens, totals, ceiling, counts, stages = evaluate(
                    n, terms[:, :2], terms[:, 2], h, inspect=j == 0
                )
                for name, c in counts.items():
                    if name in ("tallest", "upper"):
                        stats[name] = max(stats[name], c)
                    else:
                        stats[name] += c
                elapsed.update(stages)
                ordered.append(screens)
                values.append((totals, ceiling))
            seen.extend([piece for views in ordered for screen in views for piece in screen])
            pieces.extend([len(screen) for views in ordered for screen in views])
            scores.append(np.stack([g for g, _ in values]))
            bounds.append(np.stack([x for _, x in values]))
            common = dict(book=ident, fee=h)
            timing.append({**common, **elapsed})
            ledger.append({**common, **stats})
        print(i + 1, ident, len(seen), round(time.perf_counter() - t, 2), flush=True)

    # Restore the same axes in every file, (book, question, fee, reader, width).
    def swap(x, extra):
        return np.asarray(x).reshape(60, len(FEES), 30, *extra).swapaxes(1, 2).copy()

    counts = swap(np.array(pieces, dtype="<u2"), SHAPE[3:])
    idx = np.r_[0, np.cumsum(pieces)]
    order = swap(np.arange(len(pieces)), SHAPE[3:]).ravel()
    positions = np.array(seen, dtype="<i4").reshape(-1, 2)
    result = dict(
        pieces=counts,
        coords=np.concatenate([positions[idx[j] : idx[j + 1]] for j in order]),
        gain=swap(scores, SHAPE[3:]),
        ceiling=swap(bounds, SHAPE[-1:]),
        books=books,
        policies=np.array(POLICIES),
        fees=np.array(FEES),
        budgets=np.array(BUDGETS),
    )
    if verify:
        old = records()
        check(set(old) == set(result) and all(np.array_equal(old[k], v) for k, v in result.items()))
    else:
        with FILE.open("xb") as f:
            np.savez_compressed(f, **result)
        save("clock", timing)
    save("checks", ledger, verify)
    print("verified", len(positions), sum(pieces), flush=True)


if __name__ == "__main__":
    check(sys.argv[1:] in (["export"], ["verify"]))
    prepare(sys.argv[1] == "verify")
