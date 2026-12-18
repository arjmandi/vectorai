"""Answer-key upper bounds. No part of this module is used at inference."""

import numpy as np

from .caraway_labels import visible_gold
from .caraway_stats import DRAWS, SEED, aggregate, ci, cluster_boot, group_ids, ordered
from .ginkgo import LIMITS, possible
from .guten import WIDTHS, check
from .jute_grade import gold
from .kapok_grade import matches
from .mulberry import Page
from .nutmeg import BASE, RULES
from .tarragon_stats import PANELS

TASKS = ("text", "long", "both", "crop", "supported", "union")


def options(p, b, truth):
    texts, longs, pairs = visible_gold(truth, p.ids)
    a, z = p.info["data"][:, :2].T
    crop = tuple(v for v in texts.values() if v and ((a <= v[0][0]) & (z >= v[-1][1])).any())
    supported = gold(Page.from_reader(p), p.bits, truth.text)
    entries = matches(b, supported)
    select = tuple(b.unit(i) for i in np.flatnonzero(entries))
    return (
        tuple(texts.values()),
        tuple(longs.values()),
        tuple(x + y for x, y in pairs),
        crop,
        tuple(supported),
        select,
    )


def bounds(guards, objectives):
    out = np.asarray([[possible(v, g) for v in objectives] for g in guards])
    check(out.shape == (len(RULES), len(TASKS), 3))
    check((out[BASE] <= out).all() and (out[:, :, :-1] <= out[:, :, 1:]).all())
    for lo, hi in ((2, 0), (2, 1), (3, 0), (4, 3), (5, 4)):
        check((out[:, lo] <= out[:, hi]).all())
    for lo, hi in ((2, 3), (4, 0), (4, 3), (5, 4), (6, 2), (6, 5)):
        check((out[lo] <= out[hi]).all())
    return out


def verify(y, old):
    for i, guard in enumerate(("cue", "wide")):
        for j, k in enumerate(TASKS[:3]):
            check(np.array_equal(y[i, j], old[LIMITS.index(k + "_" + guard)]))
    check(np.array_equal(y[BASE, 3], old[LIMITS.index("crop_16")]))


def pack(part, past, items):
    mask = past["flags"]
    check(len(mask) == len(items))
    d = dict(rules=np.array(RULES), tasks=np.array(TASKS))
    joined = np.column_stack([past["head"], items.reshape(len(items), -1)])
    for k, j in zip(PANELS[part], (np.ones(len(mask), bool), mask, ~mask), strict=False):
        g = group_ids(past["groups"][j])
        v = aggregate(g, joined[j])
        check((v <= v[:, 0, None]).all() and (v >= 0).all() and v.max() < 32768)
        d[k] = ordered(v.astype("i2"))
    return d


def analyze(d, k, draws=DRAWS):
    check(tuple(d["rules"]) == RULES and tuple(d["tasks"]) == TASKS)
    v = d[k]
    n = v[:, 0].astype(int)
    q = v[:, 4:].reshape(len(n), len(RULES), len(TASKS), 3)
    check((q >= 0).all() and (q <= n[:, None, None, None]).all() and (q[:, BASE, None] <= q).all())
    actual = q.sum(0)
    differences = q - q[:, BASE, None]
    samples = 100 * cluster_boot(differences, n, draws=draws)
    tables = []
    results = []
    for i, rule in enumerate(RULES):
        for j, w in enumerate(WIDTHS):
            tables.append(
                dict(
                    part=k,
                    titles=len(n),
                    n=int(n.sum()),
                    guard=rule,
                    width=w,
                    text_gold=int(v[:, 3].sum()),
                    long_gold=int(v[:, 1].sum()),
                    **dict(zip(TASKS, map(int, actual[i, :, j]), strict=True)),
                )
            )
        if i == BASE:
            continue
        for h, key in enumerate(TASKS):
            value = actual[i, h] - actual[BASE, h]
            sim = samples[:, i, h]
            for j, label in enumerate((*map(str, WIDTHS), "mean")):
                gain = float(value[j] if j < 3 else value.mean())
                delta = sim[:, j] if j < 3 else sim.mean(1)
                results.append(
                    dict(
                        part=k,
                        titles=len(n),
                        n=int(n.sum()),
                        guard=rule,
                        measure=key,
                        width=label,
                        against=RULES[BASE],
                        additional=gain,
                        points=100 * gain / int(n.sum()),
                        **ci(delta, 3),
                        seed=SEED,
                        draws=draws,
                    )
                )
    return tables, results
