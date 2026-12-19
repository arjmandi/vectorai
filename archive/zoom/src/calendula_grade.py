"""Evaluation of delivered answers, before any oracle interpretation."""

import numpy as np

from .calendula import ADJUST, GOAL
from .clover import SIZES, Policy
from .clover_compare import weights
from .clover_grade import METRICS
from .guten import check
from .hibiscus_grade import evaluate
from .lilac import structure
from .lilac_grade import DRAWS, normalized
from .myrtle import labels
from .myrtle_grade import joined

COUNTS = (
    "unknown",
    "unknown_right",
    "gained",
    "lost",
    "unknown_gain",
    "polar_loss",
    "scope_change",
    "unknown_scope",
    "binary_scope",
    "outside_scope",
    "group_gained",
    "group_lost",
    "group_unknown",
)
TIMES = ("required", "required_unknown", "required_binary")
BASE = 72 * len(ADJUST)


def policies(names):
    return [
        Policy(
            "calendula",
            s + "_" + k,
            s.split("_")[0],
            "read",
            k,
            12 if s.startswith("previous_") else 6,
        )
        for s in names
        for k in ADJUST
    ]


def targets(names, picks, old):
    key = ADJUST.index("worst")
    primary, direct = [int(r["index"]) * len(ADJUST) + key for r in picks]
    t = names.index(old) * len(ADJUST)
    return dict(
        primary=primary, current=direct, **{"old_" + k: t + i for i, k in enumerate(ADJUST)}
    )


def counts(raw, prediction):
    n = len(raw)
    vote = prediction.reshape(n, 4, -1)
    y = labels(raw)
    good = vote == y[:, None, None]
    baseline = np.repeat(good[:, :, :: len(ADJUST)], len(ADJUST), axis=-1)
    gained = good & ~baseline
    lost = ~good & baseline
    unknown = vote == 2
    answers = np.stack(
        [
            unknown.sum(0),
            (unknown & good).sum(0),
            gained.sum(0),
            lost.sum(0),
            (gained & unknown).sum(0),
            (lost & unknown).sum(0),
        ],
        axis=-1,
    )
    groups = structure(raw)
    ids = {p: j for j, p in enumerate(dict.fromkeys(t[0] for t in groups))}
    denom = np.zeros((len(ids), 3), "i")
    scope = np.zeros((len(ids), 4, vote.shape[-1], 3), "i")
    different = np.zeros((*vote.shape[1:], 3), "i")
    for (p, _), g in groups.items():
        ix = list(g.values())
        whole = good[ix].all(0)
        old = baseline[ix].all(0)
        different[:, :, 0] += whole & ~old
        different[:, :, 1] += ~whole & old
        if 2 in y[ix]:
            different[:, :, 2] += whole
        if 0 not in g or 2 not in g:
            continue
        i, j = g[0], g[2]
        if normalized(raw[i]["label"]) == normalized(raw[j]["label"]):
            continue
        a = ids[p]
        pair = good[i] & good[j]
        denom[a, 0] += 1
        scope[a, :, :, 0] += pair
        if min(y[i], y[j]) >= 0:
            s = 1 if max(y[i], y[j]) == 2 else 2
            denom[a, s] += 1
            scope[a, :, :, s] += pair
        else:
            check(not pair.any())
    check((scope[..., 0] == scope[..., 1] + scope[..., 2]).all())
    total = np.concatenate(
        [answers, scope.sum(0), np.zeros((*answers.shape[:2], 1), "i"), different], axis=-1
    )
    check(total.shape == (4, BASE, len(COUNTS)))
    return dict(
        detail=total,
        scope=scope.astype("u2"),
        denom=denom.astype("u2"),
        unknown_count=np.array((y == 2).sum()),
    )


def options(meta, items):
    size = len(items)
    check(size == BASE + 1091)
    root = meta["primary"]
    direct = meta["current"]
    past = list(range(BASE, size))
    new = [i for i in range(BASE) if i != root]
    all_other = new + past
    check(root % len(ADJUST) == ADJUST.index("worst") and direct != root)
    out = [
        ("primary", root, "all", all_other, False),
        ("primary", root, "fixed", all_other, True),
        ("primary", root, "earlier", past, False),
        ("primary", root, "new", new, False),
        ("primary", root, "matched", [root - root % len(ADJUST)], False),
        ("primary", root, "current", [direct], False),
        ("primary", root, "old", [meta["old_zero"]], False),
    ]
    for tag, i in meta.items():
        if tag == "primary":
            continue
        out.append((tag, i, "earlier", past, False))
        if tag.startswith("old_") and tag != "old_zero":
            out.append((tag, i, "unchanged", [meta["old_zero"]], False))
    return out


def validate(d, extras):
    v = d["values"].sum(0).astype("i")
    a = extras["detail"]
    b = extras["scope"]
    check(b.shape == (700, 4, BASE, 3) and np.array_equal(extras["denom"].sum(0), [1107, 157, 938]))
    check(np.array_equal(a[:, :, 0], d["moves"][:, :, 2]))
    check((a[:, :, 1] <= a[:, :, 0]).all() and (a[:, :, 1] <= extras["unknown_count"]).all())
    check(np.array_equal(b.sum(0), a[:, :, 6:9]) and (a[:, :, 9] == 0).all())
    check((b <= extras["denom"][:, None, None, :]).all())
    for i, j in ((0, 2), (2, 10)):
        old = np.repeat(v[:, :: len(ADJUST), i], len(ADJUST), axis=1)
        check(np.array_equal(v[:, :, i] - old, a[:, :, j] - a[:, :, j + 1]))


def comparison(reports, extra, meta, draws=DRAWS):
    names, base = joined(reports)
    tests = options(meta, names)
    w = weights(len(base), draws)
    result = []
    for j, k in enumerate(METRICS):
        x = np.concatenate([d["values"][..., j] for _, d in reports], axis=2)
        if k == "available":
            check(np.array_equal(x.sum(0)[1:, BASE:].max(1), GOAL))
        result.extend(evaluate(names, x, base[:, j], w, tests, k, False, 224))
    restricted = [q for q in tests if q[2] in ("matched", "current", "unchanged", "old", "new")]
    for j, k in enumerate(TIMES):
        result.extend(
            evaluate(
                names[:BASE],
                extra["scope"][..., j],
                extra["denom"][:, j],
                w,
                restricted,
                k,
                False,
                224,
            )
        )
    return result


def detail(items, d):
    out = []
    n = int(d["unknown_count"])
    for j, spec in enumerate(items):
        for h, k in enumerate(SIZES):
            counts = dict(zip(COUNTS, map(int, d["detail"][h, j]), strict=True))
            m = counts["unknown"]
            r = counts["unknown_right"]
            out.append(
                dict(
                    method=spec.name,
                    width=k,
                    total_unknown=n,
                    **counts,
                    unknown_precision=100 * r / m if m else "undefined",
                    unknown_recall=100 * r / n,
                )
            )
    return out
