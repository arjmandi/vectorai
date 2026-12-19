"""Anonymous whole-title statistics and max-rival paired tests."""

import numpy as np

from .caraway_stats import DRAWS, SEED, aggregate, ci, cluster_boot, group_ids, ordered
from .fennel import NAMES, POLICIES
from .guten import WIDTHS, check


def pack(cols, sums, order, outputs):
    table = dict(columns=cols, policies=np.array(NAMES))
    titles = np.array([v[0] for v in order])
    seen = np.array([v[1] for v in order], bool)
    for part, values in sums.items():
        keep = (
            seen if part == "familiar" else ~seen if part == "other" else np.ones(len(seen), bool)
        )
        counts = ordered(aggregate(group_ids(titles[keep]), outputs[keep]))
        check(counts.min() >= 0 and counts.max() < 32768)
        table[part + "_counts"] = counts.astype("i2")
        table[part + "_sum"] = values
    return table


def read(d, part):
    check(tuple(d["policies"]) == NAMES)
    items = dict(zip(d["columns"].tolist(), d[part + "_sum"], strict=True))
    x = d[part + "_counts"]
    check((x[:, 0] >= 1).all() and (x >= 0).all() and (x[:, 1:] <= x[:, 0, None]).all())
    total = x.sum(0)
    for name, row in zip(
        ("text", "given", "correct"), total[4:].reshape(3, len(NAMES), 3), strict=True
    ):
        check(np.array_equal(items[name], row))
    return x, items


def choose(d):
    _, g = read(d, "val")
    return max((i for i, p in enumerate(POLICIES) if p.candidate), key=lambda i: g["text"][i].sum())


def describe(part, d, primary):
    x, g = read(d, part)
    n, text, long, positive = map(int, x[:, :4].sum(0))
    total = []
    for j, p in enumerate(POLICIES):
        for u, w in enumerate(WIDTHS):

            def get(k, j=j, u=u):
                return int(g[k][j, u])

            tp, issued, alarm = map(get, ("correct", "given", "alarm"))
            refused = n - positive - alarm
            missed = positive - issued + alarm
            wrong = issued - alarm - tp
            check(min(missed, wrong, refused) >= 0 and missed + wrong + tp + refused + alarm == n)
            rows = {
                key: get(key)
                for key in (
                    "text",
                    "long",
                    "both",
                    "literal",
                    "exact",
                    "verdict",
                    "right",
                    "given",
                    "correct",
                    "alarm",
                    "available",
                    "offered",
                    "located",
                    "s_alarm",
                    "pair",
                    "blank",
                    "loss",
                    "cue_break",
                    "wide_break",
                )
            }
            total.append(
                dict(
                    part=part,
                    name=p.name,
                    width=w,
                    primary=int(j == primary),
                    control=int(p.control),
                    candidate=int(p.candidate),
                    nested=int(p.nested),
                    guard=p.guard,
                    slots=p.slots,
                    n=n,
                    clusters=len(x),
                    text_gold=text,
                    long_gold=long,
                    short_gold=positive,
                    **rows,
                    missed=missed,
                    wrong=wrong,
                    refused=refused,
                    words=g["words"][j, u] / n,
                    runs=g["runs"][j, u] / n,
                    coverage=100 * get("text") / n,
                    eligible=100 * get("text") / max(text, 1),
                    long_rate=100 * get("long") / n,
                    long_eligible=100 * get("long") / max(long, 1),
                    fraction=100 * g["fraction"][j, u] / n,
                    context=100 * g["context"][j, u] / n,
                    text_accuracy=100 * get("exact") / n,
                    exact_eligible=100 * get("exact") / max(1, text),
                    exact_on_screen=100 * get("exact") / max(1, get("text")),
                    f1=200 * tp / max(1, issued + positive),
                    accuracy=100 * (refused + tp) / n,
                    source_f1=200 * get("located") / max(1, get("offered") + long),
                )
            )
    return total


def menus(h):
    p = POLICIES[h]
    return {
        "direct": [i for i, t in enumerate(POLICIES) if t.control],
        "wide": [i for i, t in enumerate(POLICIES) if t.control and t.guard == "wide"],
        "nested": [
            i for i, t in enumerate(POLICIES) if t.control and t.nested and t.guard == "wide"
        ],
        "anchor": [i for i, t in enumerate(POLICIES) if t.task in ("answer", "source")],
        "all": [i for i, t in enumerate(POLICIES) if i != h],
        "twin": [
            i
            for i, t in enumerate(POLICIES)
            if t.law == p.law and t.task == p.task and not t.nested
        ],
    }


def comparisons(point, boot, part, metric, primary, n, titles, draws=DRAWS):
    """Distinguish a rival chosen once from the envelope that changes at each level."""
    output = []
    h = primary
    for name, rival in menus(h).items():
        lead = np.argmax(point[rival], axis=0)
        fixed = int(np.argmax(point[rival].mean(1)))
        best = point[rival].max(0)
        matrix = boot[:, rival, :]
        envelope = matrix.max(1)
        focus = boot[:, h]
        for j, level in enumerate((*map(str, WIDTHS), "mean", "fixed")):
            if j < 3:
                delta = focus[:, j] - envelope[:, j]
                mine, theirs = point[h, j], best[j]
                title = NAMES[rival[lead[j]]]
            elif level == "fixed":
                delta = focus.mean(1) - matrix.mean(2).max(1)
                mine, theirs = point[h].mean(), point[rival[fixed]].mean()
                title = NAMES[rival[fixed]]
            else:
                delta = focus.mean(1) - envelope.mean(1)
                mine, theirs = point[h].mean(), best.mean()
                title = "per_width"
            output.append(
                dict(
                    part=part,
                    metric=metric,
                    primary=NAMES[h],
                    against=name,
                    width=level,
                    n=n,
                    clusters=titles,
                    controls=len(rival),
                    leader=title,
                    mine=mine,
                    rival=theirs,
                    delta=mine - theirs,
                    **ci(delta, 3),
                    draws=draws,
                    seed=SEED,
                )
            )
    return output


def rates(x):
    text, issued, good = np.moveaxis(x[..., 4:].reshape(*x.shape[:-1], 3, len(NAMES), 3), -3, 0)
    return 100 * text / x[..., 0, None, None], 200 * good / np.maximum(
        1e-12, issued + x[..., 3, None, None]
    )


def pairs(d, part, h, draws=DRAWS):
    x, _ = read(d, part)
    point = rates(x.sum(0))
    observed = rates(cluster_boot(x, x[:, 0], draws=draws))
    out = []
    for metric, rate, boot in zip(("text", "f1"), point, observed, strict=True):
        out.extend(comparisons(rate, boot, part, metric, h, int(x[:, 0].sum()), len(x), draws))
    return out
