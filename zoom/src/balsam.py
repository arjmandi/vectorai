"""Training changes versus observation history in an immutable sequence of three views."""

from dataclasses import replace

import numpy as np

from .guten import check
from .hibiscus_fit import matrices, menu
from .lavender import compress, histories
from .lilac import structure
from .myrtle import labels

LEVELS = (48, 112, 224)
MODES = ("observed", "omit", "recent", "refit")
SCENARIOS = ("history", "current", "leader112", "leader224")
RETRO = ("previous_10_shuffle_single_2", "previous_10_ordinary_row_2")


def families():
    items = menu()
    v = [i for i, q in enumerate(items) if q.form == "previous"]
    t = [items.index(replace(items[i], form="current")) for i in v]
    direct = [i for i, j in enumerate(v) if items[j].accepts("direct")]
    check(len(t) == len(v) == 87 and len(direct) == 36)
    return v, t, direct


def select(raw, votes):
    v, t, direct = families()
    specs = menu()
    expected = labels(raw)
    hits = votes[:, 1:] == expected[:, None, None]
    groups = structure(raw)
    passed = sum(hits[list(g.values())].all(0).astype("i") for g in groups.values())
    individual = hits.sum((0, 1))
    rival = passed[:, [q.accepts("direct") for q in specs]].max(1)

    def score(i):
        return int((passed[:, i] - rival).min()), int(passed[:, i].sum()), int(individual[i]), -i

    chosen = [max(direct, key=lambda i: score(ix[i])) for ix in (v, t)]
    chosen.extend([next(i for i in direct if specs[v[i]].tag == r) for r in RETRO])
    rows = []
    for name, i in zip(SCENARIOS, chosen, strict=True):
        j = t[i] if name == "current" else v[i]
        rows.append(
            dict(
                target=name,
                index=i,
                history=specs[v[i]].tag,
                current=specs[t[i]].tag,
                selected=specs[j].tag,
                posthoc=int(name.startswith("leader")),
                minimum=score(j)[0],
                total=score(j)[1],
                individual=score(j)[2],
            )
        )
    return rows


def alternate(small, words, recent):
    """The same last scores, with actual earlier observations selectively erased."""
    n, w, d, c = small.shape
    check(words.shape == (n, w) and w == 4 and (words[:, 0] == 0).all())
    q = small[:, 0]
    h = histories(small, words)
    actual, base, first, previous = np.split(h, 4, axis=2)
    counts = np.cumsum(np.diff(words, axis=1, prepend=0) > 0, axis=1)
    before = np.where((counts >= 2)[:, :, None, None], previous, base) if recent else base
    start = np.where((counts >= 2)[:, :, None, None], previous, actual) if recent else actual
    y = np.concatenate([actual, base, start, before], axis=2)
    # Independent prefix reconstruction, including an empty or unchanged observation.
    ref = np.zeros_like(y)
    for k in range(w):
        last = np.full(n, -1)
        if recent:
            for j in range(1, k):
                hit = (words[:, j] > 0) & (words[:, j] < words[:, k])
                last[hit] = j
        old = np.maximum(last, 0).astype(int)
        h2 = np.stack([q, small[np.arange(n), old], small[:, k]], axis=1)
        steps = np.column_stack([words[:, 0], words[np.arange(n), old], words[:, k]])
        ref[:, k] = histories(h2, steps)[:, -1]
    check(np.array_equal(ref, y))
    check(np.array_equal(h[counts <= (2 if recent else 1)], y[counts <= (2 if recent else 1)]))
    x = np.concatenate([words[:, :, None] / 224.0, y.reshape(n, w, -1)], axis=2)
    return x - x[:, :1]


def interventions(raw):
    a, b = matrices(raw, "previous")
    small = compress(raw)
    versions = [a, alternate(small, raw["words"], False), alternate(small, raw["words"], True)]
    check(all(np.array_equal(v[:, :2], a[:, :2]) for v in versions))
    check(np.array_equal(versions[2][:, :3], a[:, :3]))
    return np.concatenate(versions), np.concatenate([b] * 3)


def count_views(words):
    count = np.cumsum(np.diff(words, axis=1, prepend=0) > 0, axis=1)
    return [
        dict(
            width=k,
            requests=len(words),
            earlier=int((count[:, t] > 1).sum()),
            earlier_steps=int((count[:, t] - 1).clip(0).sum()),
            two_earlier=int((count[:, t] >= 3).sum()),
            nonempty=int((count[:, t] > 0).sum()),
        )
        for t, k in enumerate(LEVELS, 1)
    ]
