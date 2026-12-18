"""Separate identical observations, visible differences and the capacity to expose a difference."""

from collections import Counter, defaultdict

import numpy as np

from .bluebell import LEVELS, paths
from .guten import check
from .lilac import structure
from .lilac_grade import DRAWS, METRICS, SEED, normalized
from .myrtle import labels
from .thistle import Page, ceiling, identical, minimum, observed, witness

EDITS = METRICS[4:]
OBSERVERS = ("joint", "direct")
OUTCOMES = ("n", "changed", "correct", "changed_wrong", "unchanged_wrong")
COUNTS = (
    "n",
    "contrast",
    "possible",
    "shown",
    "all_possible",
    "all_shown",
    "invisible",
    "same_now",
    "same_history",
    "joint",
    "direct",
)
MODES = ("current", "history")


def compatible(raw, pages, prediction, groups, part):
    truth = labels(raw)
    logits = prediction is not None
    earlier = {}
    last = -1
    out = []
    for mode in MODES:
        ids = [
            [
                (r["sentence2"], p.screens[: j + 1] if mode == "history" else p.screens[j])
                for j in range(len(LEVELS))
            ]
            for p, r in zip(pages, raw, strict=True)
        ]
        for w in range(5):
            indexes = (w,) if w < 4 else (1, 2, 3)
            keys = [tuple(row[k] for k in indexes) for row in ids]
            row = ceiling(groups, keys, truth)
            n = sum(len(g) for g in groups)
            check(n == len(raw))
            check(
                row["possible"] + row["outside"] + row["inside_conflict"] + row["external_loss"]
                == len(groups)
            )
            if mode == "history":
                check(row["possible"] >= earlier[w])
                if w in (1, 2, 3):
                    check(row["possible"] >= last)
                if w == 4:
                    check(row["possible"] == earlier["first"])
                if w == 1:
                    earlier["first"] = row["possible"]
                last = row["possible"]
            else:
                earlier[w] = row["possible"]
            counts = Counter((k, key) for keyset in keys for k, key in enumerate(keyset))
            memo = dict(
                part=part,
                observer=mode,
                screen=LEVELS[w] if w < 4 else "through",
                requests=n,
                distinct=len(counts),
                shared=sum(v >= 2 for v in counts.values()),
                **row,
            )
            for s, name in enumerate(OBSERVERS):
                if not logits:
                    memo[name + "_inconsistent"] = -1
                    continue
                votes = defaultdict(set)
                for i, keyset in enumerate(keys):
                    for k, key in enumerate(keyset):
                        votes[k, key].add(int(prediction[i, indexes[k], s]))
                check(len(votes) == len(counts))
                memo[name + "_inconsistent"] = sum(len(x) > 1 for x in votes.values())
            out.append(memo)
    return out


def evaluate(raw, sources, part, prediction=None, displays=None):
    truth = labels(raw)
    y = [normalized(r["label"]) for r in raw]
    check(len(raw) == len(sources))
    if displays is None:
        displays = [paths(r) for r in sources]
    pages = [Page.make(r, v) for r, v in zip(sources, displays, strict=True)]
    groups = structure(raw)
    ids = list(dict.fromkeys(pid for pid, q in groups))
    owners = {key: i for i, key in enumerate(ids)}
    ordered = [tuple(row[k] for k in sorted(row)) for row in groups.values()]
    bounds = compatible(raw, pages, prediction, ordered, part)
    nu = len(OBSERVERS)
    counts = np.zeros((len(ids), 4, len(COUNTS)), dtype="i")
    events = np.zeros((len(ids), 4, 3, 2, 4, nu, len(OUTCOMES)), dtype="i")
    hist = Counter()
    for ((pid, _q), slot), members in zip(groups.items(), ordered, strict=True):
        p = owners[pid]
        idx = [pages[i] for i in members]
        edits = sorted(slot)
        pairs, choices = witness(idx)
        target = sum(1 << j for j, (a, b) in enumerate(pairs) if y[members[a]] != y[members[b]])
        all_pairs = (1 << len(pairs)) - 1
        cost, _ = minimum(choices, target)
        full, _ = minimum(choices, all_pairs)
        for label, amount in (("changing", cost), ("all", full)):
            hist[label, amount if amount is not None else -1] += 1
        shown = observed(idx, choices)
        check((cost is not None) == (shown[-1] & target == target))
        check((full is not None) == (shown[-1] == all_pairs))
        for w, size in enumerate(LEVELS):
            seen = shown[w]
            possible, broad = cost is not None and cost <= size, full is not None and full <= size
            now = seen & target == target
            every = seen == all_pairs
            check((not now or possible) and (not every or broad))
            eq = echo = False
            for j, (a, b) in enumerate(pairs):
                same = identical(idx[a], idx[b], w, False)
                same_history = identical(idx[a], idx[b], w, True)
                different = int(bool(target & (1 << j)))
                eq |= same and bool(different)
                echo |= same_history and bool(different)
                if edits[a] != 0:
                    continue
                label = edits[b] - 1
                visible = bool(seen & (1 << j))
                status = 2 * int(visible) + int(not same)
                # Both means distinct displayed strings with at least one witness.
                cell = events[p, w, label, different, status]
                i, h = members[a], members[b]
                cell[:, 0] += 1
                if prediction is not None:
                    v, r = prediction[i, w], prediction[h, w]
                    switched = v != r
                    right = (v == truth[i]) & (r == truth[h])
                    check(not (right & (switched != different)).any())
                    cell[:, 1:] += np.stack(
                        [switched, right, switched & ~right, ~switched & ~right], axis=1
                    )
            correct = (
                [False] * nu
                if prediction is None
                else (prediction[list(members), w] == truth[list(members), None]).all(0)
            )
            counts[p, w] += np.asarray(
                [1, bool(target), possible, now, broad, every, cost is None, eq, echo, *correct],
                dtype="i",
            )
    check(np.all(np.diff(counts[:, :, [2, 3, 4, 5]], axis=1) >= 0))
    check(np.array_equal(events[..., 0, 0], events[..., 1, 0]))
    check(np.all(np.diff(events[:, :, :, :, 2:, :, 0].sum(4), axis=1) >= 0))
    for label in ("changing", "all"):
        check(sum(v for (k, c), v in hist.items() if k == label) == len(groups))
    bins = [dict(part=part, task=k, limit=c, groups=n) for (k, c), n in sorted(hist.items())]
    return bounds, bins, dict(counts=counts, events=events)


def triplet(w, total, score):
    denom = w @ total.astype("f")
    numerator = w @ score.astype("f")
    use = denom > 0
    check(use[0] and np.isfinite(numerator).all())
    a = numerator[use].astype("d") * 100 / denom[use]
    low, h = np.quantile(a[1:], [0.025, 0.975]) if len(a) > 1 else (np.nan, np.nan)
    return [
        int(sum(total)),
        int(sum(score)),
        round(float(a[0]), 6),
        round(float(low), 6),
        round(float(h), 6),
        len(a) - 1,
    ]


def report(counts, events, part, draws=DRAWS):
    n = len(counts)
    check(counts.shape == (n, 4, len(COUNTS)) and events.shape == (n, 4, 3, 2, 4, 2, len(OUTCOMES)))
    labels = ("n", "hits", "rate", "lower", "upper", "draws")
    rng = np.random.default_rng(SEED)
    pick = rng.multinomial(n, np.full(n, 1 / n), draws + 1).astype("f")
    pick[0] = 1
    summary = []
    pairs = []
    for w, width in enumerate(LEVELS):
        g = dict(zip(COUNTS, counts[:, w].T, strict=True))
        contrasts = {
            "possible_minus_shown": g["possible"] - g["shown"],
            "all_possible_minus_shown": g["all_possible"] - g["all_shown"],
            "history_release": g["same_now"] - g["same_history"],
        }
        if part == "test":
            contrasts["joint_minus_direct"] = g["joint"] - g["direct"]
        else:
            g.pop("joint")
            g.pop("direct")
        for key, x in {**g, **contrasts}.items():
            summary.append(
                dict(
                    part=part,
                    width=width,
                    outcome=key,
                    **dict(zip(labels, triplet(pick, g["n"], x), strict=True)),
                )
            )
        for j, edit in enumerate(EDITS):
            for d in range(2):
                block = events[:, w, j, d]
                for space, use in (
                    ("all", [0, 1, 2, 3]),
                    ("same", [0, 2]),
                    ("visible", [2, 3]),
                    ("unshown", [0, 1]),
                    ("different_no_witness", [1]),
                    ("same_witness", [2]),
                ):
                    tallies = block[:, use].sum(1)
                    if not tallies[:, :, 0].any():
                        continue
                    base = dict(part=part, width=width, edit=edit, different=d, exposure=space)
                    v = block[:, :, :, 0].sum(1)[:, 0]
                    pairs.append(
                        dict(
                            **base,
                            reader="none",
                            outcome="share",
                            **dict(zip(labels, triplet(pick, v, tallies[:, 0, 0]), strict=True)),
                        )
                    )
                    if part != "test":
                        continue
                    for observer, k in enumerate(OBSERVERS):
                        u = tallies[:, observer, :]
                        check((u[:, 0] == u[:, 2:].sum(1)).all())
                        for tag, x in (
                            ("correct", u[:, 2]),
                            ("changed", u[:, 1]),
                            ("failed", u[:, 0] - u[:, 1] if d else u[:, 1]),
                        ):
                            pairs.append(
                                dict(
                                    **base,
                                    reader=k,
                                    outcome=tag,
                                    **dict(zip(labels, triplet(pick, u[:, 0], x), strict=True)),
                                )
                            )
                    if space in ("all", "visible", "unshown"):
                        u = tallies[:, :, 2]
                        pairs.append(
                            dict(
                                **base,
                                reader="joint_minus_direct",
                                outcome="correct",
                                **dict(
                                    zip(
                                        labels,
                                        triplet(pick, tallies[:, 0, 0], u[:, 0] - u[:, 1]),
                                        strict=True,
                                    )
                                ),
                            )
                        )
    return summary, pairs
