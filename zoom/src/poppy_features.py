"""Reference-free evidence and answer responses on the same recorded menus."""

import re
from collections import Counter

import numpy as np

from experiments.common import tokens

from .azalea_scope import marker
from .guten import WIDTHS, check
from .poppy_field import (
    agreement,
    bins,
    coordinates,
    derivative,
    dice,
    equilibrium,
    expect,
    intervention,
    normalize,
    transition,
)

BLOCKS = ("local", "vote", "bin", "slope", "tilt", "step", "walk")
MASS = ("display", "policy", "answer")
AGREEMENT = ("f1", "same")
TIMES = ((-4, "near"), (4, "far"), (16, "remote"))
USE = ("f1_display", "same_display", "f1_policy", "same_policy", "f1_answer", "same_answer")
QTYPE = ("what", "why", "where", "when", "which", "who", "how", "whom", "whose")
CUES = re.compile(
    r"\b(?:never|no|cannot|neither|except|unless|however|instead|without|nothing|hardly|barely|seldom|rarely|only|not)\b|n['’]t\b",
    re.I,
)


def ratio(x, d):
    return float(x) / max(float(d), 1.0)


def base_row(q, qset, empty, h, answer, source, coords, io):
    a = tokens(answer)
    words = " ".join(source)
    raw = words.split()
    x = tokens(words)
    s = set(x)
    y = set(a)
    bag = Counter(a)
    s_bag = Counter(x)
    gaps = [j - i for (_, i), (j, _) in zip(coords, coords[1:], strict=False)]
    n = len(a)
    common = sum((bag & s_bag).values())
    q_common = sum(w in qset for w in a)
    v = tuple(a)
    old = tuple(empty)
    sizes = [len(piece.split()) for piece in source]
    z = dict(
        width=WIDTHS[h],
        length=len(raw),
        fraction=len(raw) / WIDTHS[h],
        pieces=len(source),
        gaps=len(gaps),
        smallest=min(sizes, default=0),
        longest=max(sizes, default=0),
        gap_sum=np.log1p(sum(gaps)),
        max_gap=np.log1p(max(gaps, default=0)),
        input=io[0],
        output=io[1],
        capped=int(io[1] >= 48),
        blank=int(not n),
        answer=n,
        unique_answer=len(y),
        chars=len(answer),
        longest_word=max(map(len, a), default=0),
        characters_per_word=ratio(sum(map(len, a)), n),
        repeat=n - len(y),
        repeat_rate=ratio(n - len(y), n),
        source_types=len(s),
        numeral=any(w.isdigit() for w in a),
        starts_cap=bool(answer.strip()[:1].isupper()),
        question=len(q),
        question_types=len(qset),
        question_recall=ratio(len(s & qset), len(qset)),
        question_density=ratio(sum(t in qset for t in x), len(x)),
        answer_covered=ratio(len(y & s), len(y)),
        grounded=ratio(common, n),
        support_density=ratio(sum(t in y for t in x), len(x)),
        support_f1=ratio(2 * common, n + len(x)),
        answer_in_question=ratio(q_common, n),
        question_in_answer=ratio(len(qset & y), len(qset)),
        new_answer=len(y - qset),
        new_covered=ratio(len((y - qset) & s), len(y - qset)),
        outside=sum(t not in qset and t not in s for t in a),
        outside_rate=ratio(len(y - qset - s), len(y)),
        exact_piece=bool(n and any(answer.strip().lower() in t.lower() for t in source)),
        common_empty=sum((bag & Counter(old)).values()),
        empty_match=int(bool(n) and v == old),
        empty_f1=ratio(2 * sum((bag & Counter(old)).values()), n + len(old)),
        empty_length=len(old),
        polarity=any(marker(t) for t in answer.split()),
        cues=len(CUES.findall(words)),
        cue_match=bool(CUES.search(answer)) == bool(CUES.search(words)),
        q_polarity=any(marker(t) for t in q),
        first_word=int(bool(n and q and a[0] == q[0])),
        ending=sum(p.rstrip().endswith((".", "?", "!")) for p in source),
        repeated_source=ratio(len(x) - len(s), len(x)),
        unseen_source=len(y - s),
    )
    for k in QTYPE:
        z["asks_" + k] = k in qset
    return z, Counter(s)


def column(items):
    names = tuple(items[0])
    check(all(tuple(r) == names for r in items))
    return {k: np.asarray([row[k] for row in items], dtype="d") for k in names}


def base(case, h, names, empty):
    q = tokens(case.question)
    nodes = case.graph.levels[h]
    qset = set(q)
    rows = []
    source = []
    for args in zip(case.reply[h], case.source[h], nodes, case.sizes[h], strict=True):
        row, counts = base_row(q, qset, empty, h, *args)
        rows.append(row)
        source.append(counts)
    features = column(rows)
    idx = case.graph.index[:, h]
    check(idx.shape == (len(names),))
    counts = np.bincount(idx, minlength=len(nodes)).astype("d")
    features["policies"] = counts
    for i, k in enumerate(names):
        features["proposed_" + k] = idx[i] == np.arange(len(nodes))
    for prefix in (
        "azalea.direct",
        "azalea.joint",
        "magnolia.direct",
        "magnolia.tangent",
        "magnolia.integral",
        "magnolia.raw",
    ):
        pick = np.array([k.startswith(prefix) for k in names])
        features["sources_" + prefix] = np.bincount(idx[pick], minlength=len(nodes))
    for key in ("coupled", "forward", "backward", "middle", "independent"):
        pick = np.array([k.endswith("__" + key) for k in names])
        features["paths_" + key] = np.bincount(idx[pick], minlength=len(nodes))
    check((counts >= 1).all())
    return features, counts, coordinates(nodes), dice(source)


def same_level(x, y, counts, address, words, mult):
    vote = {}
    slope = {}
    tilt = {}
    thresholds = {}
    check(x.shape == y.shape == address.shape == words.shape)
    equal = np.ones_like(counts)
    for tag, m in zip(MASS, (equal, counts, 1 / mult), strict=True):
        p = normalize(m)
        for key, z in zip(AGREEMENT, (x, y), strict=True):
            tagname = key + "_" + tag
            avg = expect(p, z)
            vote[tagname] = avg
            vote[tagname + "_variance"] = expect(p, (z - avg[:, None]) ** 2)
            v = np.maximum(0, avg - p * np.diag(z))
            vote[tagname + "_others"] = v / np.maximum(1.0 - p, 1e-12)
        for search, s in (("address", address), ("words", words)):
            stem = search + "_" + tag
            avg = expect(p, s)
            loc = s - avg[:, None]
            vote[stem] = avg
            vote[stem + "_variance"] = expect(p, loc**2)
            vote[stem + "_diff"] = expect(p, abs(address - words))
            vote[stem + "_error"] = expect(p, abs(s - x))
            if tag == "answer":
                continue
            for key, z in zip(AGREEMENT, (x, y), strict=True):
                name = stem + "_" + key
                fit = derivative(p, s, z)
                slope[name + "_first"] = fit.slope
                slope[name + "_second"] = fit.curvature
                slope[name + "_input"] = expect(p, s * z)
                slope[name + "_abs"] = expect(p, abs(loc * (z - fit.mean[:, None])))
                for i, b in enumerate((0.25, 0.5, 0.75)):
                    for k, u in zip(("mass", "near", "far", "diff"), bins(p, s, z, b), strict=True):
                        thresholds[name + "_" + k + "_" + str(i)] = u
            for t, label in TIMES:
                r = intervention(m, s, t)
                key = stem + "_" + label
                tilt[key + "_size"] = 1.0 / np.sum(r * r, axis=1)
                tilt[key + "_entropy"] = -np.sum(r * np.log(r), axis=1)
                tilt[key + "_drift"] = abs(r - p).sum(1)
                tilt[key + "_concentration"] = expect(r, s)
                for k, v in zip(AGREEMENT, (x, y), strict=True):
                    a = expect(r, v)
                    tilt[key + "_" + k] = a
                    tilt[key + "_" + k + "_delta"] = a - expect(p, v)
                    tilt[key + "_" + k + "_variance"] = expect(r, (v - a[:, None]) ** 2)
    return dict(vote=vote, bin=thresholds, slope=slope, tilt=tilt)


def between(g, answers, blocks, loc):
    # Iterate the direct graph once in both directions. No future response is given
    # to the answer generator, but planning can use every paid response.
    p = transition(g.edges)
    n = len(p)
    check(sum(g.widths) == n)
    kernel, same, _ = agreement([a for group in answers for a in group])
    depths = np.repeat(np.arange(3), g.widths)
    step = {}
    for direction, allowed in (
        ("earlier", depths[:, None] > depths[None, :]),
        ("later", depths[:, None] < depths[None, :]),
    ):
        cross = p * allowed
        q = cross / np.maximum(1.0e-12, cross.sum(1, keepdims=True))
        degree = (cross > 0).sum(1)
        step[direction + "_count"] = degree
        for key, y in (("f1", kernel), ("match", same)):
            avg = expect(q, y)
            label = direction + "_" + key
            step[label] = avg
            step[label + "_variance"] = expect(q, (y - avg[:, None]) ** 2)
            step[label + "_best"] = np.where(cross > 0, y, 0).max(1)
            step[label + "_worst"] = np.where(degree > 0, np.where(cross > 0, y, 1).min(1), 0)
    signal = {k: blocks["vote"][k] for k in USE}
    signal.update(
        {
            k: loc[k]
            for k in (
                "fraction",
                "answer",
                "repeat_rate",
                "answer_covered",
                "new_covered",
                "empty_f1",
                "outside_rate",
                "polarity",
            )
        }
    )
    signal.update({k: step[k] for k in ("earlier_f1", "later_f1", "earlier_match", "later_match")})
    b = np.column_stack(list(signal.values()))
    first = p @ b
    walk = {}
    for i, name in enumerate(signal):
        step[name + "_next"] = first[:, i]
        step[name + "_change"] = first[:, i] - b[:, i]
    for t in (1, 4):
        x = equilibrium(p, b, t)
        for i, k in enumerate(signal):
            label = k + "_" + str(t)
            walk[label + "_value"] = x[:, i]
            walk[label + "_shift"] = x[:, i] - b[:, i]
            walk[label + "_error"] = x[:, i] - first[:, i]
    return dict(step=step, walk=walk)


def features(case, names, blank):
    answers = case.answers()
    stack = []
    for h in range(3):
        loc, count, a, q = base(case, h, names, tokens(blank))
        f, b, m = agreement(answers[h])
        fields = same_level(f, b, count, a, q, m)
        stack.append(dict(local=loc, **fields))
    joined = {}
    for k in stack[0]:
        keys = tuple(stack[0][k])
        check(all(tuple(d[k]) == keys for d in stack))
        joined[k] = {s: np.concatenate([row[k][s] for row in stack]) for s in keys}
    joined.update(between(case.graph, answers, joined, joined["local"]))
    check(tuple(joined) == BLOCKS)
    names = tuple(k + "__" + s for k in joined for s in joined[k])
    values = np.column_stack([v for d in joined.values() for v in d.values()]).astype("f")
    check(values.shape == (sum(case.graph.widths), len(names)))
    check(len(set(names)) == len(names) and np.isfinite(values).all())
    return names, values
