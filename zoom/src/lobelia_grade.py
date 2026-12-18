"""Independent request decisions, exact exchange directions and collision lower bounds."""

from collections import defaultdict

import numpy as np

from .clover import SIZES, Policy
from .clover_compare import weights
from .clover_grade import METRICS
from .edelweiss import integer
from .guten import check
from .hibiscus_grade import evaluate
from .lilac import structure
from .lilac_grade import DRAWS, normalized
from .myrtle import labels
from .myrtle_grade import joined

TYPES = ("required", "required_unknown", "required_binary", "unsupported")
RESULTS = ("complete", "direction", "changed")
LIMITS = (
    "classes",
    "duplicates",
    "conflicts",
    "lost",
    "affected",
    "outside",
    "both",
    "group_limit",
)


def policies(arms):
    return [Policy("lobelia", m, "english", "read", m, 1) for m in arms]


def conflicts(keys, y, groups, vote=None):
    """Minimum class loss among deterministic decoders. Independent of predictions."""
    buckets = defaultdict(list)
    for i, k in enumerate(keys):
        buckets[k].append(i)
    missed = repeat = clash = 0
    for v in buckets.values():
        hits = np.bincount(y[v] + 1, minlength=4)[1:]
        missed += len(v) - hits.max()
        repeat += int(len(v) > 1)
        clash += int((hits > 0).sum() > 1)
        if vote is not None:
            check((vote[v] == vote[v[0]]).all())
    affected = outside = both = 0
    for g in groups.values():
        wanted = defaultdict(set)
        for i in g.values():
            if y[i] >= 0:
                wanted[keys[i]].add(y[i])
        mixed = any(len(v) > 1 for v in wanted.values())
        unsupported = any(y[i] < 0 for i in g.values())
        affected += int(mixed)
        outside += int(unsupported)
        both += int(mixed and unsupported)
    limit = len(groups) - affected - outside + both
    return [len(buckets), repeat, clash, missed, affected, outside, both, limit]


def collisions(raw, p, vote):
    y = labels(raw)
    g = structure(raw)
    history = [() for _ in raw]
    values = []
    classes = {}
    code = []
    for a, b in zip(p.ptr, p.ptr[1:], strict=False):
        code.append(classes.setdefault(p.ids[a:b].tobytes(), len(classes)))
    source = np.asarray(code)[p.lookup]
    for j in range(len(SIZES)):
        keys = source[:, j].tolist()
        history = [(*k, x) for k, x in zip(history, keys, strict=True)]
        values.append([conflicts(v, y, g, vote[:, j]) for v in (keys, history)])
    return np.array(values, "i")


def pairs(raw, z):
    y = labels(raw)
    q = structure(raw)
    ids = {p: j for j, p in enumerate(dict.fromkeys(t[0] for t in q))}
    denom = np.zeros((len(ids), len(TYPES)), "i")
    count = np.zeros((len(ids), 4, z.shape[2], len(TYPES), len(RESULTS)), "i")
    answers = z.argmax(-1)
    for (p, _), g in q.items():
        if 0 not in g or 2 not in g:
            continue
        i, j = g[0], g[2]
        if normalized(raw[i]["label"]) == normalized(raw[j]["label"]):
            continue
        a, b = y[i], y[j]
        active = min(a, b) >= 0
        k = 3 if not active else 1 if max(a, b) == 2 else 2
        value = np.zeros((*answers.shape[1:], 3), "i")
        value[:, :, 0] = (answers[i] == a) & (answers[j] == b)
        value[:, :, 2] = answers[i] != answers[j]
        if active:
            check(a != b)
            x, _ = integer(z[[i, j]].reshape(-1, 3))
            s = len(x) // 2
            sign = [int(r[a] + t[b] > r[b] + t[a]) for r, t in zip(x[:s], x[s:], strict=True)]
            value[:, :, 1] = np.asarray(sign).reshape(answers.shape[1:])
            check((value[:, :, 0] <= value[:, :, 1]).all())
        check((value[:, :, 0] <= value[:, :, 2]).all())
        index = ids[p]
        for c in (0, k):
            denom[index, c] += 1
            count[index, :, :, c] += value
    return dict(pairs=count.astype("u2"), pop=denom.astype("u2"))


def check_counts(d, extra):
    pairs = extra["pairs"]
    pop = extra["pop"]
    check(int(d["open"]) == 89 and np.array_equal(d["count"].sum(0)[[0, 2, 3]], [7240, 2057, 1402]))
    check(pop.shape == (700, 4) and np.array_equal(pop.sum(0), [1107, 157, 938, 12]))
    check(
        pairs.shape == (700, 4, 5, 4, 3)
        and np.array_equal(pairs[:, :, :, 0], pairs[:, :, :, 1:].sum(3))
    )
    check((pairs <= pop[:, None, None, :, None]).all() and (pairs[:, :, :, 3, :2] == 0).all())
    check((pairs[..., 0] <= pairs[..., 1]).all() and (pairs[..., 0] <= pairs[..., 2]).all())
    totals = d["values"].sum(0).astype("i")
    check(np.array_equal(pairs.sum(0)[:, :, 0, 2], d["moves"][:, :, 10] - d["moves"][:, :, 11]))
    rows = []
    for j, w in enumerate(SIZES):
        for i, signal in enumerate(("current", "history")):
            v = dict(zip(LIMITS, extra["limits"][j, i], strict=True))
            check(int(totals[j, :, 0].max()) <= 7240 - v["lost"])
            check(int(totals[j, :, 2].max()) <= v["group_limit"])
            rows.append(dict(width=w, access=signal, n=7240, groups=2057, **v))
    return rows


def summary(arms, extra):
    x = extra["pairs"].sum(0)
    n = extra["pop"].sum(0)
    return [
        dict(
            arm=m,
            width=w,
            subset=t,
            n=int(n[k]),
            **dict(zip(RESULTS, map(int, x[j, i, k]), strict=True)),
        )
        for i, m in enumerate(arms)
        for j, w in enumerate(SIZES)
        for k, t in enumerate(TYPES)
    ]


def tests(arms, size):
    loc = arms.index("localized")
    new = [i for i in range(len(arms)) if i != loc]
    past = list(range(len(arms), size))
    return [
        ("primary", loc, "all", new + past, False),
        ("primary", loc, "fixed", new + past, True),
        ("primary", loc, "earlier", past, False),
        ("primary", loc, "equipped", new, False),
        *[("primary", loc, arms[i], [i], False) for i in new],
        *[(arms[i], i, "earlier", past, False) for i in new],
        ("exchange", arms.index("exchange"), "grouped", [arms.index("grouped")], False),
    ]


def comparison(arms, reports, extra, canonical=None, draws=DRAWS):
    names, base = joined(reports)
    check(len(names) == len(arms) + 2259)
    target = tests(arms, len(names))
    w = weights(len(base), draws)
    result = []
    if canonical:
        reports = [*reports, canonical]
        extended, check_base = joined(reports)
        check(np.array_equal(base, check_base) and extended[: len(names)] == names)
        names = extended
        loc = arms.index("localized")
        target.append(
            ("primary", loc, "extended", [i for i in range(len(names)) if i != loc], False)
        )
    for j, k in enumerate(METRICS):
        x = np.concatenate([d["values"][..., j] for _, d in reports], axis=2)
        if k == "available":
            check(
                np.array_equal(x.sum(0)[1:, len(arms) : len(arms) + 2259].max(1), [564, 615, 614])
            )
        result.extend(evaluate(names, x, base[:, j], w, target, k, False, 200))
    subset = [p for p in target if max(p[3]) < len(arms)]
    for k, t in enumerate(TYPES[:3]):
        n = extra["pop"][:, k]
        for i, f in enumerate(RESULTS):
            x = extra["pairs"][:, :, :, k, i]
            result.extend(evaluate(names[: len(arms)], x, n, w, subset, t + "_" + f, False, 200))
    return result
