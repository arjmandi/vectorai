"""Exact consistency of independently predicted answers. Passage clusters stay intact."""

import re
import string
from collections import defaultdict

import numpy as np

from .lilac import ANSWERS, check, structure

SEED = 905741
DRAWS = 10000
METHODS = ("forced", "polar_difference", "joint", "ternary", "greedy")
BASE = ("forced", "ternary", "greedy")
METRICS = ("accuracy", "normalized", "available", "quartets", "paraphrase", "scope", "affirmative")
DROP = str.maketrans("", "", string.punctuation)
ART = re.compile(r"\b(a|an|the)\b")


def normalized(s):
    return " ".join(s.casefold().replace("’", "'").replace("‘", "'").split())


def loose(s):
    return " ".join(ART.sub(" ", normalized(s).translate(DROP)).split())


def predictions(part, scores, generated, requests):
    check(len(requests) == len(generated) == len(scores))
    check(scores.shape[1:] == (3, 2) and np.isfinite(scores).all())
    check(not any(r.eligible() for r in requests))
    p = [ANSWERS[0] if hit else ANSWERS[1] for hit in scores[:, 0, 0] > scores[:, 1, 0]]
    q = [ANSWERS[i] for i in np.argmax(scores[:, :, 0], axis=1)]
    out = dict(forced=p, polar_difference=p.copy(), joint=p.copy(), ternary=q, greedy=generated)
    check(tuple(out) == METHODS)
    return out


def evaluate(raw, part, output):
    groups = structure(raw)
    n = len(raw)
    truth = [normalized(r["label"]) for r in raw]
    passage = defaultdict(list)
    for (pid, _), g in groups.items():
        passage[pid].append(g)
    rows = []
    for name, pred in output.items():
        check(len(pred) == n)
        guess = list(map(normalized, pred))
        hits = np.array([bool(v) and v == t for v, t in zip(guess, truth, strict=True)])
        relaxed = np.array(
            [bool(loose(v)) and loose(v) == loose(t) for v, t in zip(guess, truth, strict=True)]
        )
        for k, bundles in enumerate(passage.values()):
            ids = [j for b in bundles for j in b.values()]
            complete = [b for b in bundles if len(b) == 4]
            row = dict(
                part=part,
                cluster=k,
                method=name,
                n=len(ids),
                groups=len(bundles),
                complete=len(complete),
                accuracy=int(hits[ids].sum()),
                normalized=int(relaxed[ids].sum()),
                available=sum(int(hits[list(b.values())].all()) for b in bundles),
                quartets=sum(int(hits[list(b.values())].all()) for b in complete),
                uncovered=sum(truth[i] not in ANSWERS for i in ids),
                other=sum(guess[i] not in ANSWERS for i in ids),
                yes=sum(guess[i] == ANSWERS[0] for i in ids),
                no=sum(guess[i] == ANSWERS[1] for i in ids),
                unknown=sum(guess[i] == ANSWERS[2] for i in ids),
                blank=sum(not guess[i] for i in ids),
            )
            for edit, tag in enumerate(METRICS[4:], 1):
                pairs = [(g[0], g[edit]) for g in bundles if 0 in g and edit in g]
                row[tag + "_n"] = len(pairs)
                row[tag] = sum(int(hits[i] and hits[j]) for i, j in pairs)
                row[tag + "_changes"] = sum(truth[i] != truth[j] for i, j in pairs)
                row[tag + "_stable"] = sum(
                    guess[i] == guess[j] and truth[i] != truth[j] for i, j in pairs
                )
                row[tag + "_flips"] = sum(
                    guess[i] != guess[j] and truth[i] == truth[j] for i, j in pairs
                )
            rows.append(row)
    return rows


def divisor(k):
    return dict(accuracy="n", normalized="n", available="groups", quartets="complete").get(
        k, k + "_n"
    )


def sample(rows, part, draws=DRAWS):
    ids = sorted({int(r["cluster"]) for r in rows})
    check(ids == list(range(len(ids))) and all(t["part"] == part for t in rows))
    methods = list(dict.fromkeys(r["method"] for r in rows))
    data = {(r["method"], int(r["cluster"])): r for r in rows}
    check(len(data) == len(rows) == len(methods) * len(ids))
    columns = [k for k in rows[0] if k not in ("part", "cluster", "method")]
    totals = []
    for method in methods:
        v = {k: sum(int(data[method, j][k]) for j in ids) for k in columns}
        totals.append(
            dict(
                part=part,
                method=method,
                clusters=len(ids),
                **v,
                **{k + "_pct": 100 * v[k] / v[divisor(k)] for k in METRICS},
            )
        )
        check(v["n"] == v["yes"] + v["no"] + v["unknown"] + v["other"])
    rng = np.random.default_rng(SEED)
    values = np.array([[[int(data[m, j][k]) for k in METRICS] for m in methods] for j in ids])
    count = np.array([[int(data[methods[0], j][divisor(k)]) for k in METRICS] for j in ids])
    check(np.all((values >= 0) & (values <= count[:, None, :])))
    check(
        all(
            int(data[m, j][divisor(k)]) == count[j, column]
            for m in methods
            for j in ids
            for column, k in enumerate(METRICS)
        )
    )
    result = np.empty((draws + 1, len(methods), len(METRICS)))
    for i in range(0, draws + 1, 500):
        w = rng.multinomial(
            len(ids), np.full(len(ids), 1 / len(ids)), min(draws + 1 - i, 500)
        ).astype("d")
        if i == 0:
            w[0] = 1
        den = w @ count
        check(np.all(den > 0))
        result[i : i + len(w)] = (
            (w @ values.reshape(len(ids), -1)).reshape(len(w), len(methods), -1) * 100
        ) / den[:, None, :]
    check(np.allclose(result[0], np.array([[v[k + "_pct"] for k in METRICS] for v in totals])))
    return totals, result


def compare(totals, values, trials):
    methods = [t["method"] for t in totals]
    out = []
    for name, tag, other in trials:
        check(name not in other and len(set(other)) == len(other))
        j = methods.index(name)
        ix = [methods.index(k) for k in other]
        leader = values[:, ix].max(1)
        delta = values[:, j] - leader
        quant = np.quantile(
            delta[1:], (0.025, 0.975, 0.025 / len(METRICS), 1 - 0.025 / len(METRICS)), axis=0
        )
        for h, k in enumerate(METRICS):
            out.append(
                dict(
                    part=totals[j]["part"],
                    subject=name,
                    against=tag,
                    metric=k,
                    n=totals[j][divisor(k)],
                    top=other[values[0, ix, h].argmax()],
                    mine=values[0, j, h],
                    rival=leader[0, h],
                    delta=delta[0, h],
                    lo=quant[0, h],
                    hi=quant[1, h],
                    sim_lo=quant[2, h],
                    sim_hi=quant[3, h],
                    positive=int((delta[1:, h] > 0).sum()),
                    draws=len(values) - 1,
                    seed=SEED,
                )
            )
    return out


def report(rows, part):
    totals, values = sample(rows, part)
    check(tuple(r["method"] for r in totals) == METHODS)
    for i in (1, 2):
        check(np.array_equal(values[:, 0], values[:, i]))
    trials = []
    for name in METHODS:
        if name != "forced":
            trials.append((name, "forced", ["forced"]))
        trials.append((name, "direct", [v for v in BASE if v != name]))
    return totals, compare(totals, values, trials)
