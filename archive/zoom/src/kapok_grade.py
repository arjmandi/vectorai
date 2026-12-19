"""Reference-only limits for a fixed union of physical proposal locations."""

from collections import Counter

import numpy as np

from .caraway_stats import DRAWS, SEED, aggregate, ci, cluster_boot, group_ids, ordered
from .guten import WIDTHS, check
from .jute_grade import flags
from .kapok import ARMS, SOURCES
from .lupine_grade import HEAD

EXPOSURE = ("earlier", "cumin_train_prompt", "cumin_held_prompt", "excluded_from_almond")
BASE = HEAD + EXPOSURE
NAMES = (
    *SOURCES,
    *(m + "_both" for m in SOURCES[len(ARMS) :]),
    "roles",
    "four",
    "pooled",
    "four_both",
    "pooled_both",
    "leading",
    "leading_unpooled",
    "union_unpooled",
    "union",
    "one_head",
    "several_heads",
    "several_leaders",
    "both_roles",
    "both_families",
    "one_window",
    "repeated_window",
    "other_witness",
    "repeated_wording",
    "unique_wording",
)
CEILINGS = (*NAMES, "supported")
TASKS = ("literal", *("screen" + str(w) for w in WIDTHS))
SAMPLES = ("all", "required_lists")
DELTA = (
    ("roles", "structured"),
    ("roles", "direct"),
    ("pooled", "four"),
    ("four_both", "four"),
    ("pooled_both", "pooled"),
    ("pooled_both", "four_both"),
    ("leading", "roles"),
    ("leading", "pooled"),
    ("union", "roles"),
    ("union", "pooled_both"),
    ("union", "leading"),
    ("union", "union_unpooled"),
    ("union", "several_heads"),
    ("union", "repeated_window"),
    ("union", "unique_wording"),
    ("supported", "union"),
)


def wording(b, words):
    seq = [
        tuple(tuple(words[i:j]) for i, j in v[:n]) for v, n in zip(b.words, b.counts, strict=True)
    ]
    count = Counter(seq)
    return np.array([count[x] for x in seq], "i")


def masks(b, freq):
    """Average is never counted as an independently nominating reader."""
    v = b.vote
    n = len(v)
    check(v.shape == (n, 2, len(SOURCES)) and freq.shape == (n,) and (freq > 0).all())
    lead = v[:, 0] > 0
    both = (v > 0).any(1)
    r = len(ARMS)
    roles = lead[:, :r].any(1)
    four = lead[:, r:-1].any(1)
    pooled = lead[:, r:].any(1)
    four_both = both[:, r:-1].any(1)
    pooled_both = both[:, r:].any(1)
    heads = both[:, :-1].sum(1)
    voters = np.bitwise_or.reduce(v, axis=(1, 2))
    windows = np.bitwise_count(voters)
    check((windows >= 1).all() and (voters & ~b.support == 0).all())
    data = np.column_stack(
        [
            lead,
            both[:, r:],
            roles,
            four,
            pooled,
            four_both,
            pooled_both,
            roles | pooled,
            roles | four,
            roles | four_both,
            both.any(1),
            heads == 1,
            heads >= 2,
            lead[:, :-1].sum(1) >= 2,
            lead[:, :r].all(1),
            roles & four_both,
            windows == 1,
            windows >= 2,
            np.bitwise_count(b.support) >= 2,
            freq >= 2,
            freq == 1,
        ]
    )
    check(data.shape == (n, len(NAMES)) and data[:, NAMES.index("union")].all())
    return data


def matches(b, goals):
    """Full ordered physical tuples, excluding winners that only match a substring."""
    out = np.zeros(len(b.words), bool)
    for u, cost in goals.items():
        k = len(u)
        j = np.flatnonzero((b.counts == k) & (b.words[:, 0, 0] == u[0][0]))
        i = j[(b.words[j, :k] == u).all((1, 2))]
        check(len(i) <= 1 and (b.cost[i] == cost).all())
        out[i] = True
    return out


def bounds(b, words, goals):
    freq = wording(b, words)
    sets = masks(b, freq)
    right = matches(b, goals)
    out = np.zeros((len(CEILINGS), len(TASKS)), bool)
    for c in goals.values():
        out[-1] |= flags(c)
    for i in np.flatnonzero(right):
        out[:-1] |= sets[i, :, None] & flags(b.cost[i])
    check(np.all(out[:-1] <= out[NAMES.index("union")]) and np.all(out[:-1] <= out[-1]))
    check(np.all(out[:, 1:] <= out[:, :1]) and (out[:, 1:-1] <= out[:, 2:]).all())
    supply = np.stack([sets.sum(0), sets[right].sum(0), sets.any(0)])
    return out, supply


def package(rows, panels):
    titles, seen, base, y, sizes = zip(*rows, strict=True)
    b = np.asarray(base, "i")
    y = np.stack(y)
    z = np.stack([y, y & b[:, 4, None, None].astype(bool)], axis=1)
    v = np.column_stack([b, z.reshape(len(b), -1)])
    total = np.stack(sizes)
    flags = np.asarray(seen, bool)
    d = dict(names=np.asarray(CEILINGS), base=np.asarray(BASE), tasks=np.asarray(TASKS))
    check((v >= 0).all() and (v <= 1).all() and np.array_equal(b[:, len(HEAD)], flags))
    for k, j in zip(panels, (np.ones(len(rows), bool), flags, ~flags), strict=False):
        g = group_ids(np.asarray(titles)[j])
        u = ordered(aggregate(g, v[j]))
        check(u.max() < 32768 and np.array_equal(u.sum(0), v[j].sum(0)))
        d[k] = u.astype("i2")
        d[k + "_supply"] = total[j].sum(0)
    if len(panels) > 1:
        a, c, e = panels
        check(np.array_equal(d[a].sum(0), d[c].sum(0) + d[e].sum(0)))
        check(np.array_equal(d[a + "_supply"], d[c + "_supply"] + d[e + "_supply"]))
    return d


def unpack(v):
    data = v[:, len(BASE) :].reshape(len(v), len(SAMPLES), len(CEILINGS), len(TASKS))
    check((data[:, 1] <= data[:, 0]).all() and (data[:, 1] <= v[:, 4, None, None]).all())
    check((data[:, 0] <= v[:, 3, None, None]).all())
    return data


def report(part, v, supply, draws=DRAWS):
    data = unpack(v)
    counts = data.sum(0)
    head = dict(zip(BASE, map(int, v[:, : len(BASE)].sum(0)), strict=True))
    stats = []
    candidates = []
    n = head["n"]
    for i, name in enumerate(CEILINGS):
        for j, sample in enumerate(SAMPLES):
            stats.append(
                dict(
                    part=part,
                    groups=len(v),
                    **head,
                    subset=sample,
                    rule=name,
                    **dict(zip(TASKS, map(int, counts[j, i]), strict=True)),
                )
            )
        if name != "supported":
            proposals, hits, pages = map(int, supply[:, i])
            check(proposals >= max(hits, pages) and min(hits, pages) >= counts[0, i, 0])
            candidates.append(
                dict(
                    part=part,
                    rule=name,
                    n=n,
                    pages=pages,
                    proposals=proposals,
                    hits=hits,
                    correct_pages=int(counts[0, i, 0]),
                    precision=100 * hits / max(1, proposals),
                )
            )
    a, h = np.asarray([(CEILINGS.index(x), CEILINGS.index(y)) for x, y in DELTA]).T
    diff = data[:, :, a] - data[:, :, h]
    check((diff >= 0).all())
    sim = 100 * cluster_boot(diff, v[:, 0], draws=draws)
    result = []
    for j, sample in enumerate(SAMPLES):
        for i, (high, low) in enumerate(DELTA):
            available = diff[:, j, i].sum(0)
            for s, k in enumerate((*TASKS, "mean_screen")):
                if k == "mean_screen":
                    z = sim[:, j, i, 1:].mean(1)
                    d = available[1:].mean()
                else:
                    z = sim[:, j, i, s]
                    d = float(available[s])
                result.append(
                    dict(
                        part=part,
                        subset=sample,
                        high=high,
                        low=low,
                        task=k,
                        n=n,
                        extra=d,
                        points=100 * d / n,
                        groups=len(v),
                        seed=SEED,
                        draws=draws,
                        **ci(z, 5),
                    )
                )
    return stats, candidates, result
