"""Unseal only when both passes on both fitted editions are complete."""

import math
import sys

import numpy as np

from src.scope_pair import (
    HOME,
    OUT,
    PASSAGES,
    QUESTIONS,
    ROLES,
    TIMES,
    check,
    emit,
    lock,
    paths,
    read,
    save,
    sha,
    stamp,
)
from src.scope_pair_compact import METHODS, READERS
from src.scope_pair_grade import (
    DECISIONS,
    by_passage,
    choices,
    details,
    enrich,
    group_ids,
    intervals,
    validate,
)

LOCKS = (
    "SCOPE-PAIR-PLAN",
    "SCOPE-PAIR-INPUT",
    "SCOPE-PAIR-TEXTS",
    "SCOPE-PAIR-ENCODED",
    "SCOPE-PAIR-FIT-CODE",
    "SCOPE-PAIR-WRITTEN",
    "SCOPE-PAIR-READ-PLAN",
    "SCOPE-PAIR-READ-CODE",
    "SCOPE-PAIR-OBSERVED",
    "SCOPE-PAIR-GRADE-PLAN",
    "SCOPE-PAIR-GRADE-CODE",
)
FILE = OUT / "scope_pair_passages.npz"


def signed():
    from .scope_pair_read import accept, code

    tag = code()
    ledger = read("observations")
    check(len(ledger) == 12)
    total = first = second = None
    for h in range(12):
        data, record = accept(h, tag)
        check({k: str(v) for k, v in record["meta"].items()} == ledger[h])
        a = data["forecasts"]
        b = a + data["differences"]
        check(np.array_equal(b - a, data["differences"]))
        if h == 0:
            total = data["stats"].copy()
            first = a.copy()
            second = b.copy()
        else:
            total += data["stats"]
            first += a
            second += b
    sides = HOME / "similarity.npz"
    (meta,) = read("similarity")
    check(sha(sides) == meta["sha"])
    with np.load(sides, allow_pickle=False) as z:
        check(stamp(dict(z)) == meta["digest"])

        def attach(x, name):
            return np.concatenate([x / 12.0, np.repeat(z[name][:, None], len(TIMES), axis=1)])

        one, two = attach(first, "first"), attach(second, "second")
    check(np.max(abs(one - two)) < 1.0e-8 and total.shape[0] == len(READERS))
    check(one.shape == (len(METHODS), len(TIMES), 2, QUESTIONS, 4))
    return total, one, two


def targets():
    from src.lilac_grade import normalized

    from .lilac_inputs import dataset

    raw = dataset("test")
    _, path = paths()
    check(sha(path) == read("inputs")[0]["private"])
    with np.load(path, allow_pickle=False) as z:
        ids = z["pairs"]
        owner = z["owner"]
    check(ids.shape == (QUESTIONS, 2) and len(np.unique(ids)) == 2 * QUESTIONS)
    check(int(owner.max()) < PASSAGES and np.unique(owner).size == 664)
    canon = np.array([normalized(x["label"]) for x in raw])[ids]
    values = np.full_like(ids, -1)
    for i, k in enumerate(ROLES[1:]):
        values[canon == k] = i
    g = group_ids(values, canon[:, 0] != canon[:, 1])
    check(np.bincount(g, minlength=4).tolist() == [938, 157, 12, 461])
    return owner, values, g


def audit(x, y, g, stats):
    """Independent question-by-question assignments and three-way choices."""
    check(np.isfinite(x).all())
    for i, m in enumerate(METHODS):
        for j, t in enumerate(TIMES):
            a = x[i, j, :, :, 1:]
            r = stats[i, j]
            h = {k: int(r[u].sum()) for u, k in enumerate(DECISIONS)}
            exact = correct = changed = ties = wins = 0
            for z, (first, second) in enumerate(y):
                p, q = [max(range(3), key=v.__getitem__) for v in a[:, z]]
                exact += int(p == first and q == second)
                correct += int(p == first) + int(q == second)
                changed += int(p != q)
                if g[z] < 2:
                    diff = math.fsum(
                        [a[0, z, first], a[1, z, second], -a[0, z, second], -a[1, z, first]]
                    )
                    wins += int(diff > 0)
                    ties += int(diff == 0)
            check(
                (exact, correct, changed, wins, ties)
                == tuple(h[k] for k in ("both", "right", "changed", "wins", "ties")),
                m,
                t,
            )


def measure(mode):
    raw, x, again = signed()
    owner, y, g = targets()
    answers, events = choices(x, again, y, g)
    if mode == "verify":
        audit(x, y, g, answers)
    sums = enrich(raw)
    panel = by_passage(owner, g, dict(counts=answers, sums=sums))
    panel["events"] = events
    validate(panel)
    save(FILE, panel, mode)
    emit(
        "replica",
        [
            dict(
                method=k,
                strength=t,
                first=stamp(dict(values=x[i, j])),
                second=stamp(dict(values=again[i, j])),
                maximum=float(np.max(abs(x[i, j] - again[i, j]))),
            )
            for i, k in enumerate(METHODS)
            for j, t in enumerate(TIMES)
        ],
        mode,
    )
    print(mode, sha(FILE), len(owner), len(panel["passage"]), flush=True)


def report(mode):
    lock("SCOPE-PAIR-PANELS")
    if mode != "export":
        lock("SCOPE-PAIR-RESULTS")
    with np.load(FILE, allow_pickle=False) as z:
        panel = dict(z)
    tables = details(panel)
    check([k["n"] for k in tables["groups"]] == [1568, 1107, 938, 157, 12, 461])
    tables.update(intervals(panel))
    for k, data in tables.items():
        emit(k, data, mode)
        print(mode, k, len(data), flush=True)


def run(stage, mode):
    lock(*LOCKS)
    check(stage in ("measure", "report") and mode in ("export", "verify", "replay"))
    if stage == "measure":
        check(mode != "replay")
        return measure(mode)
    report(mode)


if __name__ == "__main__":
    run(*sys.argv[1:])
