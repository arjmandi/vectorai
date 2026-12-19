"""Whole-title comparisons. The historical leaders in the decomposition are fixed diagnostics."""

import numpy as np

from .caraway_stats import DRAWS, SEED, aggregate, ci, cluster_boot, group_ids, ordered
from .ginkgo import FROZEN, LIMITS, OBSERVED, PROBES, effects, fixed
from .guten import WIDTHS, check
from .saffron_stats import rows
from .tarragon_stats import PANELS

DIFF = ("boundary", "nested", "both", "interaction")
ARMS = ((2, 0), (1, 0), (3, 2), (3, 1), (3, 0), (4, 0))
PAIRS = ("boundary_free", "nested_cue", "nested_wide", "boundary_keep", "both", "address")
PIVOTS = (
    "text_cue",
    "text_wide",
    "text_sentence",
    "parent_1",
    "parent_4",
    "parent_8",
    "parent_16",
    "crop_1",
    "crop_4",
    "crop_8",
    "crop_16",
    "pointer_address",
    "pointer_four",
    "pointer_six",
)
EXTRA = ("blocked", "outside", "lost", "won", "shared", "free_lost")
SIZE = 4 + 3 * (len(EXTRA) + 2 * len(ARMS))


def sufficient(d, x):
    base = fixed(d["names"], d["hits"]).astype(bool)
    oracle = x["costs"][:, LIMITS.index("text_wide")].astype(bool)
    cue = x["costs"][:, LIMITS.index("text_cue")].astype(bool)
    check((base[:, :2] <= cue[:, None]).all() and (base[:, 2:] <= oracle[:, None]).all())
    old = base[:, 0]
    primary = base[:, 4]
    split = [
        old & ~oracle,
        oracle & ~old,
        old & oracle & ~primary,
        primary & ~old,
        old & primary,
        old & oracle & ~base[:, 2],
    ]
    for i, j in ARMS:
        split.extend([base[:, i] & ~base[:, j], base[:, j] & ~base[:, i]])
    return base, np.stack(split, axis=1)


def pack(part, d, x):
    check(all(np.array_equal(d[k], x[k]) for k in ("head", "groups", "flags")))
    base, extra = sufficient(d, x)
    v = np.concatenate([d["hits"], x["costs"], base], axis=1)
    names = np.r_[d["names"], np.array(["probe_" + p for p in PROBES])]
    check(len(set(names)) == len(names))
    out = dict(names=names, direct=d["direct"], matched=d["matched"])
    flags = x["flags"]
    raw = np.column_stack(
        [x["head"], extra.reshape(len(base), -1), v.reshape(len(base), -1)]
    ).astype("i1")
    for k, j in zip(PANELS[part], (np.ones(len(flags), bool), flags, ~flags), strict=False):
        a = aggregate(group_ids(x["groups"][j]), raw[j])
        check((a >= 0).all() and (a <= a[:, 0, None]).all() and a.max() < 32768)
        out[k] = ordered(a.astype("i2"))
    return out


def describe(f, k, draws=DRAWS):
    body = f[k]
    n = body[:, 0].astype(int)
    head = body[:, :4].sum(0)
    counters = body[:, 4:SIZE].sum(0).reshape(-1, 3)
    v = body[:, SIZE:].reshape(len(n), -1, 3)
    scores = v.sum(0)
    check(len(v[0]) == len(f["names"]) and len(counters) == len(EXTRA) + 2 * len(PAIRS))
    cut = len(f["direct"])
    width = len(OBSERVED)
    totals = scores[-width:]
    delta = effects(v[:, -width:])
    check(np.array_equal(delta.sum(0), effects(totals)))
    samples = cluster_boot(delta, n, draws=draws) * 100
    effects_out, counts, changes = [], [], []
    for w, b in enumerate(WIDTHS):
        ident = dict(part=k, width=b, n=int(n.sum()), titles=len(n), reader=FROZEN[w])
        summary = {k: int(counters[i, w]) for i, k in enumerate(EXTRA)}
        check(summary["blocked"] + summary["lost"] + summary["shared"] == totals[0, w])
        check(summary["won"] + summary["shared"] == totals[-1, w])
        check(summary["won"] <= summary["outside"])
        needed = summary["blocked"] + 1
        counts.append(
            dict(
                **ident,
                text=int(head[3]),
                **{p: int(scores[cut + i, w]) for i, p in enumerate(PROBES)},
                **summary,
                needed=needed,
                available_pct=100 * needed / max(1, summary["outside"]),
            )
        )
        for j, (a, b0) in enumerate(ARMS):
            wins, loss = map(int, counters[len(EXTRA) + 2 * j : len(EXTRA) + 2 * j + 2, w])
            check(wins - loss == totals[a, w] - totals[b0, w])
            changes.append(
                dict(
                    **ident,
                    contrast=PAIRS[j],
                    mine=OBSERVED[a],
                    against=OBSERVED[b0],
                    successes=int(totals[a, w]),
                    control=int(totals[b0, w]),
                    won=wins,
                    lost=loss,
                    net=wins - loss,
                )
            )
    for j, key in enumerate(DIFF):
        for i, width in enumerate((*map(str, WIDTHS), "mean")):
            stat = effects(totals)[j]
            value = stat[i] if i < 3 else stat.mean()
            freq = samples[:, j, i] if i < 3 else samples[:, j].mean(1)
            effects_out.append(
                dict(
                    part=k,
                    width=width,
                    n=int(n.sum()),
                    titles=len(n),
                    effect=key,
                    per_screen=float(value),
                    points=100 * value / n.sum(),
                    **ci(freq, 3),
                    seed=SEED,
                    draws=draws,
                )
            )
    return counts, changes, effects_out


def compare(f, k, draws=DRAWS):
    names = f["names"]
    n = f[k][:, 0].astype(int)
    scores = f[k][:, SIZE:].reshape(len(n), len(names), 3)
    direct = f["direct"]
    target = {key: len(direct) + PROBES.index(key) for key in (*PIVOTS, *OBSERVED)}
    groups = dict(direct=np.flatnonzero(direct), matched=np.flatnonzero(direct & f["matched"]))
    check((len(groups["direct"]), len(groups["matched"])) == (1306, 856))
    result = rows(k, n, names, draws, scores, target, groups, "text")
    return result
