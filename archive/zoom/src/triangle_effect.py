"""Paired counterfactuals for a pinned implementation. Public summaries contain no text."""

import hashlib
import json
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np


def fingerprint(value):
    src = json.dumps(value, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(src).hexdigest()


@dataclass(frozen=True)
class Triple:
    affected: bool
    rerun: bool
    text: tuple[str, str, str]
    tokens: tuple[int, int, int]

    @property
    def changes(self):
        a, b, c = self.text
        return (a != b, b != c, a != c)


def compare(c, pair):
    """Keep archived text off the affected path, even if an earlier step was checked."""
    events = c.events
    steps = []
    if pair is not None:
        steps = pair["steps"]
        last = max((i for i, v in enumerate(events) if v.affected), default=-1)
        if (
            pair["name"] != c.name
            or pair["data"] != fingerprint(asdict(c))
            or len(steps) != last + 1
            or pair["checksum"] != fingerprint(steps)
            or not steps
        ):
            raise ValueError("Check replay identity or length")
    for j, (a, event) in enumerate(zip(c.answers, events, strict=True)):
        if j < len(steps):
            b, d = (steps[j][k] for k in ("legacy", "revised"))
            if any(
                not 0 < u["generated"] <= c.limits[j]
                or u["exposure"] != event.local
                or u["inputs"] < event.prompt
                or not u["seconds"] > 0
                or not isinstance(u["text"], str)
                for u in (b, d)
            ):
                raise ValueError("Replay record failed shape checks")
            if not event.affected and any(
                a[k] != b[k] or b[k] != d[k] for k in ("text", "generated")
            ):
                raise ValueError("Unexposed control changed. Investigate before scoring.")
        else:
            b = d = a
        yield Triple(
            event.affected,
            j < len(steps),
            tuple(u["text"].strip() for u in (a, b, d)),
            tuple(u["generated"] for u in (a, b, d)),
        )


@lru_cache(maxsize=12)
def samples(n, seed=267079, reps=20000):
    if n < 2:
        raise ValueError("At least two independent clusters required")
    if n > 256:
        raise ValueError("Unexpected group size")
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=reps)


def paired(groups, diffs, *, population=None, seed=267079, reps=20000):
    """A common resample for every measure. Preserve equal weight per observation."""
    a = np.asarray(diffs, dtype=float)
    if a.ndim != 2 or len(groups) != len(a) or not np.isfinite(a).all() or not len(a):
        raise ValueError("Check the differences")
    ids = np.asarray(groups)
    labels = np.unique(ids if population is None else population)
    k = len(labels)
    which = np.searchsorted(labels, ids)
    if (which >= k).any() or (labels[which] != ids).any():
        raise ValueError("An observation has no matching title")
    if k == 1:
        return [("",) * 4 for _ in range(a.shape[1])]
    den = np.ones_like(a)
    block = np.eye(k)[which].T
    draws = samples(k, seed, reps)
    counts = draws @ (block @ den)
    x = draws @ (block @ a)
    good = (counts > 0).all(1)
    if not good.any():
        raise ArithmeticError("No bootstrap resamples")
    return np.quantile(x[good] / counts[good], [0.025, 0.975, 0.025 / 3, 1 - 0.025 / 3], axis=0).T


def totals(cases):
    if not cases:
        raise ValueError("Empty group")
    return dict(
        n=len(cases),
        affected=sum(t.affected for t in cases),
        checked=sum(t.rerun for t in cases),
        archive_changes=sum(t.changes[0] for t in cases),
        mask_changes=sum(t.changes[1] for t in cases),
        net_changes=sum(t.changes[2] for t in cases),
    )


def effects(group, cases, clusters, measures):
    """Compare whole methods, keeping one row per original source unit."""
    n = len(cases)
    if n != len(set(k for k, _ in cases)) or n != len(clusters):
        raise ValueError("Duplicate or unmatched unit")
    rows = np.asarray(measures, float)
    if rows.ndim != 3 or rows.shape[1:] != (n, 3) or not np.isfinite(rows).all():
        raise ValueError("Need three values per unit")
    stats = totals([t for _, t in cases])
    diffs = rows[:, :, 2] - rows[:, :, 1]
    cis = paired(clusters, diffs.T)
    for values, delta, bounds in zip(rows, diffs, cis, strict=True):
        a, b, c = values.mean(0)
        yield dict(
            **group,
            clusters=len(set(clusters)),
            **stats,
            archive=a,
            control=b,
            revised=c,
            drift=b - a,
            peak_drift=np.abs(values[:, 1] - values[:, 0]).max(),
            change=c - b,
            net=c - a,
            lo=bounds[0],
            hi=bounds[1],
            higher=int((delta > 1e-8).sum()),
            lower=int((delta < -1e-8).sum()),
        )
