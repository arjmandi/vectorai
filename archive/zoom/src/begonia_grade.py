"""Retain every observation, including wrong original offers and all unscorable labels."""

import numpy as np

from .begonia_offer import DIRECT, MODES, SOURCES, policies, requests
from .calendula import ADJUST
from .calendula_grade import COUNTS, TIMES
from .clover import SIZES, Policy
from .clover_compare import weights
from .clover_grade import METRICS
from .guten import check
from .hibiscus_grade import evaluate
from .lilac import structure
from .lilac_grade import DRAWS, normalized
from .myrtle import labels
from .myrtle_grade import joined


def identities():
    q = requests()
    names = [a.source if a.source != "own" else a.fit.tag for a in q]
    tags = list(dict.fromkeys(names))
    chosen = np.array([names.index(t) for t in tags])
    lookup = np.array([tags.index(t) for t in names])
    check(len(chosen) == 16)
    return tags, chosen, np.r_[np.repeat(lookup, len(MODES)), np.arange(len(tags))]


def methods():
    tags, ix, _ = identities()
    q = requests()
    extra = []
    for tag, i in zip(tags, ix, strict=True):
        price = sum(q[i].price()) if q[i].source == "own" else 6 if q[i].source == "current" else 12
        extra.append(Policy("begonia", "polar_" + tag, "binary", q[i].source, "base", price))
    return policies() + extra


def arrange(a, refs, names):
    tags, ix, lookup = identities()
    vote = np.concatenate([a["votes"], a["binary"][:, :, ix]], axis=2)
    original = a["original"][:, :, ix]
    binary = a["binary"][:, :, ix]
    for j, key in enumerate(tags):
        if key in SOURCES:
            base = refs[:, :, names.index(SOURCES[key]), ADJUST.index("zero")]
        else:
            base = a["votes"][:, :, ix[j] * len(MODES) + MODES.index("zero")]
        check(np.array_equal(original[:, :, j], base))
    prior = original[:, :, lookup]
    before = binary[:, :, lookup]
    check(np.array_equal(prior[:, :, : len(policies()) : 4], a["original"]))
    check(np.array_equal(before[:, :, : len(policies()) : 4], a["binary"]))
    check(((vote == 2) | (vote == before)).all() and ((prior == 2) | (prior == before)).all())
    return vote, prior, before


def counts(raw, vote, original, polar):
    y = labels(raw)[:, None, None]
    correct = vote == y
    baseline = original == y
    initial = polar == y
    gained = correct & ~baseline
    lost = ~correct & baseline
    unknown = vote == 2
    answers = np.stack(
        [
            unknown.sum(0),
            (unknown & correct).sum(0),
            gained.sum(0),
            lost.sum(0),
            (gained & unknown).sum(0),
            (lost & unknown).sum(0),
        ],
        axis=-1,
    )
    knocked = (initial & ~correct).sum(0)
    check(np.array_equal(correct.sum(0) - initial.sum(0), answers[..., 1] - knocked))
    groups = structure(raw)
    ids = {p: j for j, p in enumerate(dict.fromkeys(t[0] for t in groups))}
    denom = np.zeros((len(ids), 3), "i")
    scope = np.zeros((len(ids), 4, vote.shape[-1], 3), "i")
    different = np.zeros((*vote.shape[1:], 3), "i")
    for (p, _), g in groups.items():
        ix = list(g.values())
        whole = correct[ix].all(0)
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
        pair = correct[i] & correct[j]
        a = ids[p]
        denom[a, 0] += 1
        scope[a, :, :, 0] += pair
        if min(y[i, 0, 0], y[j, 0, 0]) >= 0:
            s = 1 if max(y[i, 0, 0], y[j, 0, 0]) == 2 else 2
            denom[a, s] += 1
            scope[a, :, :, s] += pair
        else:
            check(not pair.any())
    check((scope[..., 0] == scope[..., 1] + scope[..., 2]).all())
    total = np.concatenate(
        [answers, scope.sum(0), np.zeros((*answers.shape[:2], 1), "i"), different], axis=-1
    )
    check(total.shape == (4, vote.shape[-1], len(COUNTS)))
    return dict(
        detail=total,
        scope=scope.astype("u2"),
        denom=denom.astype("u2"),
        unknown_count=np.array((y == 2).sum()),
        knocked=knocked.astype("u2"),
    )


def originals(entries):
    tags, ix, lookup = identities()
    prior = []
    for j, k in enumerate(tags):
        name = (
            "calendula_" + SOURCES[k] + "_zero"
            if k in SOURCES
            else entries[int(ix[j]) * len(MODES)]
        )
        prior.append(entries.index(name))
    return np.array(prior)[lookup]


def validate(d, extra, reports):
    names, _ = joined(reports)
    refs = originals(names)
    a = extra["detail"]
    b = extra["scope"]
    check(
        b.shape == (700, 4, len(methods()), 3)
        and np.array_equal(extra["denom"].sum(0), [1107, 157, 938])
    )
    check(int(extra["unknown_count"]) == 431 and int(d["open"]) == 89)
    check(np.array_equal(d["count"].sum(0)[[0, 2, 3]], [7240, 2057, 1402]))
    check(np.array_equal(a[:, :, 0], d["moves"][:, :, 2]) and (a[:, :, 1] <= a[:, :, 0]).all())
    check((a[:, :, 1] <= extra["unknown_count"]).all() and (a[:, :, 9] == 0).all())
    check(np.array_equal(b.sum(0), a[:, :, 6:9]) and (b <= extra["denom"][:, None, None, :]).all())
    sums = np.concatenate([s["values"].sum(0).astype("i") for _, s in reports], axis=1)
    v = d["values"].sum(0).astype("i")
    for i, j in ((0, 2), (2, 10)):
        check(np.array_equal(v[:, :, i] - sums[:, refs, i], a[:, :, j] - a[:, :, j + 1]))
    lookup = identities()[-1]
    check(
        np.array_equal(
            v[:, :, 0] - v[:, len(policies()) + lookup, 0], a[:, :, 1] - extra["knocked"]
        )
    )
    check(np.array_equal(sums[1:, len(methods()) :, 2].max(1), [564, 611, 611]))


def pools(names, picks):
    meta = {r["target"]: int(r["index"]) for r in picks}
    q = meta["primary"]
    methods_ = methods()
    n = len(methods_)
    check(len(names) == n + 1523 and methods_[q].name == picks[0]["name"])
    past = list(range(n, len(names)))
    direct = [i for i, t in enumerate(methods_) if t.kind in (*DIRECT, "base")]
    extra = [i for i, t in enumerate(methods_) if t.kind == "shuffle"]
    original = int(originals(names)[q])
    polar = len(policies()) + identities()[-1][q]
    all_other = sorted(set(range(len(names))) - {q})
    check(q not in past + direct + extra and q not in [original, polar])
    out = [
        ("primary", q, "direct", past + direct, False),
        ("primary", q, "all", all_other, False),
        ("primary", q, "fixed", all_other, True),
        ("primary", q, "earlier", past, False),
        ("primary", q, "original", [original], False),
        ("primary", q, "polar", [polar], False),
        ("primary", q, "new_direct", direct, False),
        ("primary", q, "shuffled", extra, False),
    ]
    for tag, i in meta.items():
        if tag == "primary":
            continue
        out.append(("primary", q, "selected_direct" if tag == "direct" else tag, [i], False))
        if tag in ("quarter", "direct", "current_only", "own", "free", "direct_all"):
            out.append((tag, i, "original", [int(originals(names)[i])], False))
    return out


def comparison(reports, extra, previous, picks, draws=DRAWS):
    names, base = joined(reports)
    tests = pools(names, picks)
    w = weights(len(base), draws)
    result = []
    for k in ("available", "quartets", "accuracy", "scope"):
        j = METRICS.index(k)
        x = np.concatenate([d["values"][..., j] for _, d in reports], axis=2)
        result.extend(evaluate(names, x, base[:, j], w, tests, k, False, 200))
    scope = np.concatenate([extra["scope"], previous["scope"]], axis=2)
    check(np.array_equal(extra["denom"], previous["denom"]))
    sub = [t for t in tests if max(t[3]) < scope.shape[2]]
    for j, k in enumerate(TIMES):
        result.extend(
            evaluate(
                names[: scope.shape[2]], scope[..., j], extra["denom"][:, j], w, sub, k, False, 200
            )
        )
    return result


def pricing(entries):
    mapping = requests()
    anchors = identities()[1]
    size = len(policies())
    out = []
    for j, t in enumerate(entries):
        for h, width in enumerate(SIZES):
            if t.kind == "base" and t.signal != "own":
                price = 1 if h == 0 else 2 if t.signal == "current" else h + 1
                cost = price, 2 * price, 0
            else:
                q = j // 4 if t.kind != "base" else anchors[j - size]
                prices = mapping[q].price()
                cost = tuple(min(b, u * (h + 1)) for b, u in zip(prices, (1, 2, 7), strict=True))
            check(width != 224 or sum(cost) == t.paid)
            out.append(
                dict(
                    name=t.name,
                    width=width,
                    qwen=cost[0],
                    adapters=cost[1],
                    prompts=cost[2],
                    reads=sum(cost),
                )
            )
    return out
