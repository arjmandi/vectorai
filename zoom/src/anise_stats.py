"""Human scores with forward, independent, backward and joint decisions on the same pages."""

import numpy as np

from .anise import FROZEN, OPTIONS, POLICY, SLOTS
from .caraway_stats import DRAWS, SEED, aggregate, ci, cluster_boot, group_ids, ordered
from .fennel import NAMES, POLICIES
from .guten import WIDTHS, check

ALL = POLICY + tuple("base_" + k for k in NAMES)
TOP = {"three": 3, "grow": 6, "six": 6}


def pack(data, old, which):
    result = dict(options=np.array(ALL))
    keys = (which,) if which == "val" else ("eval", "familiar", "other")
    all_titles = {k: [] for k in keys}
    counts = {k: [] for k in keys}
    for j, (label, seen, item, prior) in enumerate(data):
        if j == 0:
            names = list(item)
            result["fields"] = np.array(names)
        x = np.stack([item[k] for k in names])
        pair = np.concatenate([x[names.index("text")], prior["text"]], axis=0)
        check(((pair == 0) | (pair == 1)).all())
        small = np.r_[1, pair.ravel()].astype("i1")
        for part in (which,) if which == "val" else ("eval", "familiar" if seen else "other"):
            all_titles[part].append(label)
            counts[part].append(small)
            if part + "_summary" not in result:
                result[part + "_summary"] = np.zeros_like(x, "d")
            result[part + "_summary"] += x
    for part in keys:
        ref = dict(zip(old["columns"].tolist(), old[part + "_sum"], strict=True))
        slots = group_ids(all_titles[part])
        y = ordered(aggregate(slots, np.stack(counts[part])))
        check(y.max() < 32768 and y.min() >= 0 and len(y) == len(old[part + "_counts"]))
        check(np.array_equal(y[:, 1 + len(OPTIONS) * 3 :].sum(0).reshape(-1, 3), ref["text"]))
        result[part + "_titles"] = y.astype("i2")
    return result


def view(d, part):
    check(tuple(d["options"]) == ALL)
    g = dict(zip(d["fields"].tolist(), d[part + "_summary"], strict=True))
    v = d[part + "_titles"]
    n = v[:, 0]
    hits = v[:, 1:].reshape(-1, len(ALL), 3)
    check(
        (hits >= 0).all()
        and (n > 0).all()
        and (hits <= n[:, None, None]).all()
        and (g["n"] == n.sum()).all()
        and np.array_equal(hits[:, : len(OPTIONS)].sum(0), g["text"])
    )
    return g, n, hits


def selected(d):
    g, _, _ = view(d, "val")
    return {
        k: max(
            (
                j
                for j, (c, planner) in enumerate(OPTIONS)
                if c.limits == k and planner == "joint" and c.candidate
            ),
            key=lambda j: g["text"][j].sum(),
        )
        for k in SLOTS
    }


def describe(d, part, chosen):
    g, n, _ = view(d, part)
    total = int(n.sum())
    rows = []
    for i, (c, planner) in enumerate(OPTIONS):
        for j, w in enumerate(WIDTHS):

            def get(k, i=i, j=j):
                return g[k][i, j]

            v = {
                k: int(get(k))
                for k in (
                    "text_gold",
                    "long_gold",
                    "short_gold",
                    "text",
                    "long",
                    "both",
                    "given",
                    "correct",
                    "literal",
                    "exact",
                    "verdict",
                    "right",
                    "alarm",
                    "pair",
                    "offered",
                    "located",
                    "blank",
                    "cue_break",
                    "wide_break",
                    "loss",
                )
            }
            numer = {
                k: get(k) / total for k in ("words", "runs", "gaps", "new_gaps", "singles", "small")
            }
            rows.append(
                dict(
                    part=part,
                    policy=POLICY[i],
                    schedule=c.limits,
                    planner=planner,
                    slots=SLOTS[c.limits][j],
                    control=int(c.control),
                    chosen=int(i in chosen.values()),
                    width=w,
                    n=total,
                    titles=len(n),
                    **v,
                    **numer,
                    coverage=100 * get("text") / total,
                    eligible=100 * get("text") / max(1, get("text_gold")),
                    fraction=100 * get("fraction") / total,
                    context=100 * get("context") / total,
                    f1=200 * get("correct") / max(1, get("given") + get("short_gold")),
                    support_f1=200 * get("located") / max(1, get("offered") + get("long_gold")),
                )
            )
    return rows


def menus(h):
    case = OPTIONS[h][0]
    base = len(OPTIONS)
    old = [base + i for i, v in enumerate(POLICIES) if v.control]
    first = [i for i, (c, p) in enumerate(OPTIONS) if c.control and c.limits == case.limits]
    all_direct = [i for i, (c, p) in enumerate(OPTIONS) if c.control]
    matched = old + first
    return {
        "original": old,
        "direct": matched,
        "matched": [
            i for i in first if OPTIONS[i][0].policy.guard == "wide" and OPTIONS[i][1] != "free"
        ]
        + [i for i in old if POLICIES[i - base].nested and POLICIES[i - base].guard == "wide"],
        "flex_direct": old + all_direct,
        "all": [i for i, (c, v) in enumerate(OPTIONS) if i != h and c.limits == case.limits]
        + list(range(base, len(ALL))),
        "no_limit": [i for i in range(len(ALL)) if i != h],
        "forward": [h - 3],
        "independent": [h - 2],
        "backward": [h - 1],
        "primary": [FROZEN - 3],
    }


def pairs(d, part, chosen, draws=DRAWS):
    _, n, hits = view(d, part)
    point = 100 * hits.sum(0) / n.sum()
    trials = 100 * cluster_boot(hits, n, draws=draws)
    output = []
    best = {}
    # Reuse the same resampled totals for all selections and matching menus.
    for design, h in {**chosen, "fixed": FROZEN}.items():
        check(OPTIONS[h][1] == "joint")
        for group, options in menus(h).items():
            key = tuple(options)
            if key not in best:
                values = trials[:, options, :]
                best[key] = (values.max(1), values.mean(2).max(1))
                del values
            frontier, constant = best[key]
            leader = point[options].argmax(0)
            mean_leader = int(point[options].mean(1).argmax())
            for j, label in enumerate((*map(str, WIDTHS), "mean", "fixed")):
                if j < 3:
                    rival = options[leader[j]]
                    mine, ref, winner = point[h, j], point[rival, j], ALL[rival]
                    diff = trials[:, h, j] - frontier[:, j]
                elif label == "mean":
                    mine, ref, winner = point[h].mean(), point[options].max(0).mean(), "per_width"
                    diff = (trials[:, h] - frontier).mean(1)
                else:
                    rival = options[mean_leader]
                    mine, ref, winner = point[h].mean(), point[rival].mean(), ALL[rival]
                    diff = trials[:, h].mean(1) - constant
                output.append(
                    dict(
                        part=part,
                        design=design,
                        name=POLICY[h],
                        width=label,
                        against=group,
                        leader=winner,
                        controls=len(options),
                        n=int(n.sum()),
                        titles=len(n),
                        mine=mine,
                        rival=ref,
                        delta=mine - ref,
                        **ci(diff, 3),
                        seed=SEED,
                        draws=draws,
                    )
                )
    return output
