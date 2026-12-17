"""Compact exact totals for fixed choices, query groups and resampled queue accounting."""

import numpy as np

from .beacon import require
from .beacon_stats import DRAWS, SEED
from .conduit_bench import ALL
from .conduit_policy import FREE, MAIN
from .squadshifts_rules import INDEX, QUOTED, RETURNED
from .yardstick import BASE, split


def weights(sizes, reps=DRAWS, seed=SEED):
    """Match the earlier RNG including stratum order without holding all source IDs at once."""
    require(len(sizes) > 0 and min(sizes) > 0 and reps >= 1, "Empty population")
    rng = np.random.default_rng(seed)
    answer = np.ones((reps + 1, sum(sizes)), np.uint8)
    col = 0
    for m in sizes:
        for i in range(1, reps + 1, 128):
            h = min(128, reps + 1 - i)
            index = rng.integers(0, m, (h, m))
            y = np.bincount((index + m * np.arange(h)[:, None]).ravel(), minlength=h * m).reshape(
                h, m
            )
            require(y.max() < 256 and (y.sum(1) == m).all(), "Multiplicity out of range")
            answer[i : i + h, col : col + m] = y
        col += m
    return answer


def encode(data):
    require(
        data.ndim == 2
        and data.dtype == np.float64
        and np.isfinite(data).all()
        and data.min() >= 0
        and 1 <= data.shape[1] <= 65535,
        "Expected groups by option",
    )
    ptr = [0]
    values = []
    slots = np.empty(data.shape, np.uint16)
    for k, row in enumerate(data):
        v, j = np.unique(row, return_inverse=True)
        slots[k] = j
        ptr.append(ptr[-1] + len(v))
        values.append(v)
    return dict(ptr=np.array(ptr, np.int64), values=np.concatenate(values), slots=slots)


def decode(ptr, values, slots, cols=None):
    require(
        slots.ndim == 2
        and min(slots.shape) > 0
        and slots.dtype == np.uint16
        and ptr.ndim == values.ndim == 1
        and ptr.dtype == np.int64
        and values.dtype == np.float64
        and len(ptr) == 1 + len(slots)
        and ptr[0] == 0
        and ptr[-1] == len(values)
        and np.all(np.diff(ptr) > 0)
        and np.all(slots.max(1) < np.diff(ptr))
        and np.isfinite(values).all()
        and values.min() >= 0,
        "Broken grade dictionary",
    )
    use = slots if cols is None else slots[:, cols]
    block = np.empty(use.shape, np.float64)
    for start in range(0, len(slots), 96):
        rows = slice(start, start + 96)
        block[rows] = values[ptr[:-1][rows, None] + use[rows]]
    return block


def codes_to_grades(book, alternates, codes):
    """All fixed responders except the six named proposals decode in the original codebook."""
    n = book.n
    require(
        n <= 10570
        and codes.shape == (n, len(ALL))
        and codes.dtype == np.uint8
        and codes.max() < 16
        and all(RETURNED[k] in alternates for k in QUOTED)
        and np.array_equal(codes[:, INDEX], 2 * book.winner + 1),
        "Invalid controls",
    )
    _, idx = np.unique(book.article, return_inverse=True)
    order = np.argsort(idx, kind="stable")
    starts = np.r_[0, np.cumsum(np.bincount(idx))[:-1]]
    counts = np.add.reduceat(book.flags[order].astype(np.int64), starts, axis=0)
    scores = np.empty((len(starts), len(ALL)), float)
    table = np.zeros((len(ALL), 7), np.int64)
    i = np.arange(n)
    restricted = {ALL.index(k): alternates[RETURNED[k]].quality for k in QUOTED}
    for lo in range(0, len(ALL), 64):
        end = min(lo + 64, len(ALL))
        block = codes[:, lo:end]
        f = book.quality[i[:, None], block]
        for c, values in restricted.items():
            if lo <= c < end:
                f[:, c - lo] = values[i, block[:, c - lo]]
        f_exact = split(f)
        table[lo:end, :2] = f_exact.sum(axis=0)
        table[lo:end, 2] = book.truth[i[:, None], block].sum(axis=0)
        table[lo:end, 3:5] = f_exact[book.flags[:, 2]].sum(axis=0)
        table[lo:end, 5:7] = f_exact[book.flags[:, 3]].sum(axis=0)
        scores[:, lo:end] = np.add.reduceat(f[order], starts, axis=0)
    storage = dict(counts=counts, table=table, **encode(scores))
    require(np.array_equal(scores, validate(storage)), "Lossy fixed grades")
    return storage


def validate(storage):
    require(set(storage) == {"counts", "table", "ptr", "values", "slots"}, "Extra fields")
    c, a = storage["counts"], storage["table"]
    require(
        c.ndim == 2
        and c.shape[1] == 4
        and len(c) > 0
        and c.dtype == np.int64
        and np.array_equal(c[:, 0], c[:, 1])
        and (c[:, 0] > 0).all()
        and (c >= 0).all()
        and (c[:, 2:] <= c[:, :1]).all()
        and c[:, 0].sum() <= 10570,
        "Broken counts",
    )
    totals = c.sum(0)
    require(
        a.dtype == np.int64
        and a.shape == (len(ALL), 7)
        and a.min() >= 0
        and (a[:, 2] <= totals[0]).all(),
        "Broken menu",
    )
    for pos, col in ((0, 0), (2, 3), (3, 5)):
        max_total = totals[pos] * BASE
        hi, lo = a[:, col], a[:, col + 1]
        require(
            (hi <= max_total).all()
            and (lo <= max_total).all()
            and (hi + lo // BASE <= max_total).all()
            and ((hi + lo // BASE < max_total) | (lo % BASE == 0)).all(),
            "Invalid word totals",
        )
    scores = decode(storage["ptr"], storage["values"], storage["slots"])
    word = np.ldexp(a[:, 0].astype(float) + np.ldexp(a[:, 1].astype(float), -48), -48)
    require(
        scores.shape == (len(c), len(ALL))
        and np.all(scores <= c[:, :1] + 1e-10)
        and np.allclose(scores.sum(0), word, atol=2e-8, rtol=0),
        "Inconsistent word sums",
    )
    return scores


def diagnostic(book, alternates, items, view):
    i = np.arange(book.n)
    q = book.quality
    truth = book.truth
    source = truth[:, ::2]
    available = source.any(1)
    j = source.argmax(1)
    reference = 2 * book.winner + 1
    paid = q[i, 2 * j + 1] * available
    chosen = items[MAIN].code
    result = alternates[RETURNED[MAIN]].quality[i, chosen]
    hit = truth[i, chosen]
    opening = alternates[RETURNED[FREE]].quality[i, 2 * view.j]
    all_phrases = q.max(1)
    for k in QUOTED:
        addr = view.lead if RETURNED[k].endswith("_locator") else view.j
        all_phrases = np.maximum(all_phrases, alternates[RETURNED[k]].quality[i, 2 * addr])
    require(
        (all_phrases >= result).all() and (all_phrases >= q[i, reference]).all(), "Invalid ceiling"
    )
    for label, mask in (
        ("all", book.flags[:, 0]),
        ("present", available),
        ("absent", ~available),
        ("low_retrieval", book.flags[:, 2]),
        ("low_locator", book.flags[:, 3]),
        ("correct", hit),
        ("wrong", ~hit),
        ("zero", items[MAIN].act.mask == 0),
    ):
        yield dict(
            group=label,
            n=int(mask.sum()),
            hit=int(hit[mask].sum()),
            present=int(available[mask].sum()),
            opening=opening[mask].sum(),
            answer=result[mask].sum(),
            exhaustive=q[i, reference][mask].sum(),
            at_source=paid[mask].sum(),
            strongest_paid=q[mask, 1::2].max(1).sum(),
            strongest_available=all_phrases[mask].sum(),
        )
