"""Vary only the interpretation of a hit on 42 frozen GutenQA rankings."""

import math
import re
from collections import Counter

import numpy as np

from .guten_audit import ensure

CUTS = (1, 2, 3, 5, 10, 20)
RULES = ("lcs_f", "lcs_r", "one_f", "two_f")
CONTRACTS = ("literal", "origin", *RULES, *("fill_" + s for s in RULES))
MINE = "original__all"
DEMO = "gaussian36__all"

# Public numbers transcribed in hundredths of a percentage point. They are NOT local runs.
# Liu 2026, Table 1, GutenQA. Each entry gives R3,D3,R5,D5.
TOPO = dict(
    recursive=(823, 738, 862, 784),
    semantic=(1449, 1243, 1656, 1329),
    proposition=(4723, 4227, 5322, 4573),
    lumber=(6258, 5656, 6693, 5835),
    moc=(6385, 5740, 6845, 5880),
    topo=(6459, 5695, 7029, 5903),
)
# Liu et al. arXiv:2501.09940 Table 1. Recall & discount lists at ranks 1,2,5,10,20.
LGMGC = dict(
    recursive=((4722, 6222, 7467, 8155, 8845), (4722, 5668, 6232, 6454, 6628)),
    mg=((6033, 7533, 8600, 9189, 9533), (6033, 6980, 7466, 7658, 7747)),
    semantic=((4133, 5289, 6533, 7255, 8100), (4133, 4834, 5423, 5658, 5868)),
    lg=((5255, 6500, 8011, 8589, 9067), (5255, 6040, 6729, 6914, 7038)),
    paragraph=((5000, 6200, 6867, 7200, 7733), (5000, 5757, 6062, 6173, 6312)),
    lumber=((5567, 6867, 8167, 8833, 9433), (5567, 6387, 6991, 7212, 7459)),
    lgmgc=((6300, 7800, 8678, 9256, 9489), (6300, 7246, 7643, 7837, 7896)),
)


def count_possible(value, n):
    """Does the rounded hundredth-percent value admit any integer hit count? Allow both endpoints."""
    ensure(0 <= value <= 10000 and n > 0)
    k = (n * value + 5000) // 10000
    return abs(k * 20000 - 2 * value * n) <= n


def compatible(a, b, ra, rb, da, db):
    """One-sided rejection test for a first-hit discount. Counters are in 0.01 points."""
    ensure(0 < a < b and all(0 <= v <= 10000 for v in (ra, rb, da, db)))
    bound_low = max(0, rb - ra - 1) / (100 * math.log2(b + 1))
    bound_high = (rb - ra + 1) / (100 * math.log2(a + 2))
    inc_low, inc_high = (db - da - 1) / 100, (db - da + 1) / 100
    possible = max(bound_low, inc_low) <= min(bound_high, inc_high) + 1e-12
    return dict(
        a=a,
        b=b,
        recall_gain=(rb - ra) / 100,
        discount_gain=(db - da) / 100,
        allowed_low=bound_low,
        allowed_high=bound_high,
        rounded_low=inc_low,
        rounded_high=inc_high,
        overlap=int(possible),
    )


def table_checks():
    result = []
    for key, (r3, d3, r5, d5) in TOPO.items():
        result.append(
            dict(
                report="Topo",
                row=key,
                **compatible(3, 5, r3, r5, d3, d5),
                first_3000=int(count_possible(r3, 3000)),
                second_3000=int(count_possible(r5, 3000)),
            )
        )
    cuts = (1, 2, 5, 10, 20)
    for k, (r, d) in LGMGC.items():
        ensure(r[0] == d[0] and len(r) == len(d) == len(cuts))
        for i in range(len(cuts) - 1):
            result.append(
                dict(
                    report="LGMGC",
                    row=k,
                    **compatible(cuts[i], cuts[i + 1], r[i], r[i + 1], d[i], d[i + 1]),
                    first_3000="",
                    second_3000="",
                )
            )
    return result


def tokenize(x):
    return re.findall(r"[a-z0-9]+", x.lower())


def candidates(passages, evidence):
    """Get exact integer numerators and denominators before choosing a nearest id."""
    from rapidfuzz.distance import LCSseq

    vocab = {}

    def encode(raw):
        # Use a one-character alphabet per word. Exclude UTF-16 surrogate code points.
        ids = [vocab.setdefault(k, len(vocab) + 1) for k in tokenize(raw)]
        return "".join(chr(x if x < 0xD800 else x + 2048) for x in ids)

    texts = [encode(t) for t in passages]
    refs = [encode(r) for r in evidence]
    ensure(all(refs) and all(texts))
    counts = np.asarray(list(map(len, texts)), dtype=np.int64)
    n = np.asarray(list(map(len, refs)), dtype=np.int64)[:, None]

    def overlap(order):
        def counter(t):
            return Counter(t) if order == 1 else Counter(zip(t, t[1:], strict=False))

        index = {}
        for j, t in enumerate(texts):
            for token, num in counter(t).items():
                index.setdefault(token, []).append((j, num))
        posts = {k: np.asarray(pairs, dtype=np.int64).T for k, pairs in index.items()}
        arr = np.zeros((len(refs), len(texts)), dtype=np.int64)
        for i, t in enumerate(refs):
            for token, num in counter(t).items():
                if token in posts:
                    ix, freq = posts[token]
                    arr[i, ix] += np.minimum(num, freq)
        return arr

    lcs = np.array([[LCSseq.similarity(ref, t) for t in texts] for ref in refs], dtype=np.int64)
    ones, twos = overlap(1), overlap(2)
    ensure((lcs <= ones).all() and (ones <= np.minimum(n, counts)).all())
    ensure((twos <= np.minimum(n, counts) - 1).all())
    return (
        np.stack([2 * lcs, lcs, 2 * ones, 2 * twos]),
        np.stack(
            [counts + n, np.broadcast_to(n, lcs.shape), counts + n, np.maximum(1, counts + n - 2)]
        ),
    )


def maximize(num, den):
    """All maximizing ids via exact integer comparisons, no floating-point tolerance."""
    ensure(num.shape == den.shape and num.ndim == 3 and num.shape[0] == len(RULES))
    ensure(
        num.dtype == den.dtype == np.int64
        and np.min(den) > 0
        and (num >= 0).all()
        and (num <= den).all()
    )
    ensure(int(den.max()) ** 2 < 2**63)
    pick = np.zeros(num.shape[:2], dtype=int)
    left = num[..., 0].copy()
    right = den[..., 0].copy()
    for i in range(1, num.shape[-1]):
        win = num[..., i] * right > den[..., i] * left
        pick[win] = i
        left[win] = num[..., i][win]
        right[win] = den[..., i][win]
    winners = num * right[..., None] == den * left[..., None]
    ensure(np.array_equal(winners.argmax(axis=-1), pick))
    return winners


def inspect(passages, evidence, origin, num, den, winners, scorer):
    """Cross-check selected scores and controlled extra locations with Google's unstemmed scorer."""
    seen = 0
    for i, t in enumerate(evidence):
        selected = set(winners[:, i].argmax(axis=-1).tolist())
        if i == 0:
            selected.update((0, len(passages) - 1, int(origin[0])))
        for j in sorted(selected):
            row = scorer.score(t, passages[j])
            actual = np.asarray(
                [
                    row["rougeL"].fmeasure,
                    row["rougeL"].recall,
                    row["rouge1"].fmeasure,
                    row["rouge2"].fmeasure,
                ]
            )
            ensure(np.max(abs(actual - num[:, i, j] / den[:, i, j])) < 1.0e-12)
            seen += 1
    return seen


def ranks(hit, ids):
    """First matching rank for any target. Zero if out of the list."""
    ensure(hit.ndim == 2 and hit.dtype == bool and hit.shape[0] == ids.shape[0])
    q = np.arange(len(hit))[:, None, None]
    found = hit[q, ids]
    return np.where(found.any(-1), found.argmax(-1) + 1, 0).astype(np.uint8)


def choices(hit, ids):
    """Select the smallest maximizing id. Bound hits over any single choice tied for first."""
    ensure(hit.any(axis=1).all())
    first = hit.argmax(-1)
    reference = np.arange(hit.shape[1])[None, :] == first[:, None]
    main = ranks(reference, ids)
    best = ranks(hit, ids)
    all_ok = hit[np.arange(len(hit))[:, None, None], ids]
    count = hit.sum(axis=1)[:, None]
    last = ids.shape[-1] - all_ok[..., ::-1].argmax(-1)
    worst = np.where(all_ok.sum(axis=-1) == count, last, 0).astype(np.uint8)
    return main, best, worst


def get_ranks(ids, strict, origin, winners):
    n, m, d = ids.shape
    ensure(
        d <= 255 and ids.dtype.kind in "iu" and np.min(ids) >= 0 and np.max(ids) < strict.shape[-1]
    )
    ensure((np.diff(np.sort(ids, axis=-1), axis=-1) > 0).all())
    ensure(strict.shape[0] == len(origin) == n and winners.shape == (len(RULES), *strict.shape))
    ensure(min(origin) >= 0 and max(origin) < strict.shape[-1])
    exact = ranks(strict, ids)
    source = ranks(np.arange(strict.shape[1])[None, :] == origin[:, None], ids)
    nearest = np.stack([np.stack(choices(x, ids)) for x in winners])
    absent_only = np.where(strict.any(1)[None, None, :, None], exact, nearest)
    result = np.concatenate(
        [np.stack([exact, source])[:, None].repeat(3, axis=1), nearest, absent_only]
    )
    ensure(result.shape == (len(CONTRACTS), 3, n, m))
    order = np.where(result == 0, d + 1, result)
    ensure((order[:, 1] <= order[:, 0]).all() and (order[:, 0] <= order[:, 2]).all())
    return result


def label_stats(strict, origin, num, winners):
    chosen = winners.argmax(-1)
    covered = strict.any(axis=1)
    exists = strict[np.arange(len(origin)), chosen]
    counts = winners.sum(axis=-1)
    return dict(
        present=covered,
        winner_exact=exists,
        winner_origin=chosen == origin,
        any_origin=winners[:, np.arange(len(origin)), origin],
        tied=(counts > 1),
        all_disjoint=~(strict & winners).any(-1),
        best_zero=(num.max(-1) == 0),
    )


def discounted(rank, cut):
    hit = (rank > 0) & (rank <= cut)
    return hit, hit / np.log2(1 + np.maximum(1, rank.astype(float)))
