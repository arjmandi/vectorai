"""Separate lexical credit already available before opening the source."""

from collections import Counter

import numpy as np

from .guten import check

METRICS = (
    "f1",
    "question",
    "source",
    "other",
    "residual",
    "novel",
    "grounded",
    "new_match",
    "seen_match",
    "new_source",
    "residual_exact",
    "novel_exact",
    "exact",
    "empty_residual_gold",
    "empty_novel_gold",
    "length",
    "reference",
    "novel_length",
    "novel_reference",
    "new_count",
    "seen_count",
)
SCALES = (48, 112, 224)
CHANGE = (
    "f1_drop",
    "residual_drop",
    "novel_drop",
    "new_loss",
    "novel_decline_twice",
    "f1_gain_novel_drop",
)
DETAIL = (
    "control_blank",
    "control_copy",
    "prefix_blank",
    "prefix_former",
    "prefix_poppy",
    "prefix_cress",
)
RATES = METRICS[:15]
DRAWS = 10000
SEED = 820142


def f1(shared, total):
    return 2 * shared / total if shared else 0.0


def grade(q, v, r, source):
    """Inputs are already normalized. Source is a multiset of words in the displayed pieces."""
    a, b, c = Counter(q), Counter(v), Counter(r)
    total = len(v) + len(r)
    matched = b & c
    copied = (matched & a).total()
    added = matched - a
    located = (added & source).total()
    new = added.total()
    p = b - a
    t = c - a
    u = Counter({x: y for x, y in b.items() if x not in a})
    w = Counter({x: y for x, y in c.items() if x not in a})
    strict = (u & w).total()
    ground = (u & w & source).total()
    check(new == (p & t).total() and copied + new == matched.total() and ground <= strict <= new)
    return (
        f1(copied + new, total),
        f1(copied, total),
        f1(located, total),
        f1(new - located, total),
        f1(new, p.total() + t.total()),
        f1(strict, u.total() + w.total()),
        f1(ground, u.total() + w.total()),
        int(new > 0),
        int(strict > 0),
        int(ground > 0),
        int(bool(t) and t == p),
        int(bool(w) and w == u),
        int(bool(r) and tuple(v) == tuple(r)),
        int(not t),
        int(not w),
        len(v),
        len(r),
        u.total(),
        w.total(),
        strict,
        ground,
    )


def changes(x):
    check(x.ndim == 3 and x.shape[1:] == (3, len(METRICS)))
    delta = np.diff(x, axis=1)
    f, r, u, m = (delta[..., METRICS.index(k)] for k in ("f1", "residual", "novel", "seen_match"))
    return np.column_stack(
        [
            (f < -1.0e-10).any(1),
            (r < -1.0e-10).any(1),
            (u < -1.0e-10).any(1),
            (m < 0).any(1),
            (u < -1.0e-10).all(1),
            ((u < -1.0e-10) & (f > 1.0e-10)).any(1),
        ]
    )


def verify(totals, names, updates):
    check(len(names) == len(set(names)) and totals.shape[-3:] == (len(names), 3, len(METRICS)))
    check(updates.shape == totals.shape[:-2] + (len(CHANGE),))
    check(np.isfinite(totals).all() and (totals >= 0).all() and (updates >= 0).all())
    check(np.allclose(totals[..., 0], totals[..., 1:4].sum(-1), atol=1.0e-10, rtol=0.0))
    check(np.all(totals[..., 9] <= totals[..., 8]) and np.all(totals[..., 8] <= totals[..., 7]))
    check(
        np.all(totals[..., 6] <= totals[..., 5] + 1.0e-10)
        and np.all(totals[..., 20] <= totals[..., 19])
    )
    for k in ("reference", "empty_residual_gold", "empty_novel_gold", "novel_reference"):
        v = totals[..., METRICS.index(k)]
        check(np.all(v == v[..., :1, :1]))
    blank = totals[..., names.index(DETAIL[0]), :, :]
    echo = totals[..., names.index(DETAIL[1]), :, :]
    check(not echo[..., 2:12].any() and not blank[..., 2].any() and not blank[..., 6].any())
    check(np.all(echo == echo[..., :1, :]) and np.all(blank == blank[..., :1, :]))
