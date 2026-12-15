"""Independent counts for source-addressed answers and paired changes of micro F1."""

from difflib import SequenceMatcher
from functools import lru_cache

import numpy as np

from .enumeration_addresses import overlaps

NAMES = (
    "hits",
    "returned",
    "target",
    "p_support",
    "r_support",
    "sets",
    "n_output",
    "n_gold",
    "omitted",
    "added",
    "blank",
    "spurious",
    "empty_gold",
    "empty_answer",
    "empty_name",
    "shared",
    "duplicates",
)
REF = ("em_precision", "em_recall", "em_f1", "overlap_precision", "overlap_recall", "overlap_f1")


@lru_cache(maxsize=131072)
def shared(a, b):
    # The reference uses the longest contiguous string match with the
    # standard SequenceMatcher defaults, not token overlap or an assignment.
    return SequenceMatcher(None, a, b).find_longest_match(0, len(a), 0, len(b)).size


def partial(gold, found):
    if not found or found == {""}:
        return (1, 1) if not gold else (0, 0)
    if not gold:
        return 0, 0
    p = sum(max(shared(a, b) for a in gold) / len(b) for b in found if b)
    r = sum(max(shared(a, b) for b in found) / len(a) for a in gold if a)
    return p, r


def measure(x, gold, reply):
    addresses = x.names(reply)
    found = frozenset(addresses)
    return (
        len(gold & found) + int(not gold and not found),
        max(1, len(found)),
        max(1, len(gold)),
        *partial(gold, found),
        int(gold == found),
        len(found),
        len(gold),
        len(gold - found),
        len(found - gold),
        int(bool(gold) and not found),
        int(not gold and bool(found)),
        int(not gold),
        int(not found),
        int("" in found),
        int(overlaps(addresses.values())),
        len(reply) - len(found),
    )


def stats(values):
    totals = np.sum(values, axis=0)
    n = len(values)
    h, k, t, p, r, correct = totals[:6]
    if n == 0 or min(k, t) < n:
        raise ValueError("No requests or malformed denominators")
    pr = float(p / k)
    rc = float(r / t)
    return dict(
        n=n,
        **dict(
            zip(
                REF,
                (h / k, h / t, 2 * h / (k + t), pr, rc, 2 * pr * rc / (pr + rc) if pr + rc else 0),
                strict=True,
            )
        ),
        whole=correct / n,
        **{
            k: int(v)
            for k, v in zip(NAMES, totals, strict=True)
            if k not in ("p_support", "r_support")
        },
    )


def transitions(x, earlier, later):
    a = x.names(earlier)
    b = x.names(later)
    both = a.keys() & b.keys()
    gone = len(a.keys() - b.keys())
    moved = sum(a[k] != b[k] for k in both)
    new = len(b.keys() - a.keys())
    return dict(
        dropped=gone,
        moved=moved,
        new=new,
        contracts=int(bool(gone)),
        unstable=int(bool(gone or moved)),
        expands=int(bool(new)),
    )


def paired(a, b, groups, reps=10000, seed=58137, family=10):
    if (
        len(groups) != len(a)
        or a.shape != b.shape
        or not len(a)
        or reps <= 0
        or family < 1
        or not np.array_equal(a[:, 2], b[:, 2])
    ):
        raise ValueError("Incompatible reply comparison")
    inv = np.unique(groups, return_inverse=True)[1]
    m = int(inv.max()) + 1
    # Retain exactly one aggregate for each source within each model.
    counts = np.zeros((m, 4), dtype=np.int64)
    for k, values in enumerate((a, b)):
        np.add.at(counts[:, 2 * k], inv, values[:, 0].astype(np.int64))
        np.add.at(counts[:, 2 * k + 1], inv, (values[:, 1] + values[:, 2]).astype(np.int64))

    def difference(c):
        return 2 * (c[..., 0] / c[..., 1] - c[..., 2] / c[..., 3])

    rng = np.random.default_rng(seed)
    diffs = np.empty(reps)
    block = min(256, max(1, 500000 // m))
    for j in range(0, reps, block):
        size = min(block, reps - j)
        index = rng.integers(m, size=(size, m))
        total = np.column_stack([counts[:, k][index].sum(axis=1) for k in range(4)])
        diffs[j : j + size] = difference(total)
    lo, hi, low, high = np.quantile(diffs, [0.025, 0.975, 0.025 / family, 1 - 0.025 / family])
    return dict(
        n=len(groups),
        passages=m,
        reps=reps,
        family=family,
        difference=difference(counts.sum(axis=0)),
        low95=lo,
        high95=hi,
        low=low,
        high=high,
    )
