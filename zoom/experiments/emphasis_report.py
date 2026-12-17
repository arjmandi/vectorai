"""Recheck quotas at every scale and compute comparisons from the public chapter scores."""

import csv
import gzip
import sys
from itertools import product

import numpy as np

from src.beacon_stats import draws
from src.emphasis import METHODS, PLANS, PRIMARY
from src.portrait import CAPS, ensure
from src.velocity_store import check_seals

from .common import write
from .emphasis_judge import PATH
from .emphasis_write import CONTRACT, MATCHED
from .reader_replay import compare, records

ALL = (*METHODS, "source")
MEASURES = (
    "top",
    "reciprocal",
    "cosine",
    "margin",
    "lexical",
    "rr",
    "rougeL",
    "floor",
    "words",
    "runs",
)
OUTCOMES = ("top", "rougeL", "lexical")
MASS = (
    "tokens",
    "prior",
    "common",
    "required",
    "prior_words",
    "common_words",
    "required_words",
    "blocked",
    "steps",
)
NAMES = ("books", "audit", "retention", "summary", "effects", "changes", "goals")
CONTRASTS = [
    *((PRIMARY, t, "", "") for t in ALL if t != PRIMARY),
    ("repeat", "specialist", "", ""),
    ("repeat", "distance_repeat", "", ""),
    ("repeat", "shuffled_repeat", "", ""),
    ("repeat", "average_repeat", "", ""),
    ("repeat", "unlimited", "", ""),
    ("repeat", "portrait", "", ""),
    ("distance_repeat", "distance", "", ""),
    ("average_repeat", "average", "", ""),
    ("shuffled_repeat", "shuffled", "", ""),
    ("repeat", "portrait", "distance_repeat", "distance"),
    ("repeat", "portrait", "average_repeat", "average"),
    ("repeat", "portrait", "shuffled_repeat", "shuffled"),
    ("joint", "joint_sum", "", ""),
    ("joint", "specialist", "", ""),
    ("growing", "specialist", "", ""),
    ("quarter", "specialist", "", ""),
    ("three_quarters", "specialist", "", ""),
    ("half_sum", "specialist", "", ""),
    ("half_initial", "specialist", "", ""),
    ("half_specialist", "specialist", "", ""),
]


def key(r):
    return r["split"], r["book"], int(r["branch"]), r["method"], int(r["slot"])


def read_book(split, bid, n, scores, contract):
    x = np.empty((n, len(ALL), len(CAPS), len(MEASURES)))
    z = np.empty((n, len(METHODS), len(CAPS), len(MASS)), int)
    refs = np.zeros(n, int)
    for k, s, j in product(range(len(ALL)), range(len(CAPS)), range(n)):
        r = next(scores)
        ensure(key(r) == (split, bid, j + 1, ALL[k], s) and int(r["n"]) == n)
        count = int(r["references"])
        ensure(count >= 1 and refs[j] in (0, count))
        refs[j] = count
        x[j, k, s] = [float(r[p]) for p in MEASURES]
    ensure(np.isfinite(x).all())
    for metric in ("top", "reciprocal", "lexical", "rr", "rougeL", "floor"):
        y = x[..., MEASURES.index(metric)]
        ensure((y >= 0).all() and (y <= 1 + 1e-12).all())
    ensure((x[..., 7] <= x[..., 6] + 1e-12).all())
    for j, k, s in product(range(n), range(len(METHODS)), range(len(CAPS))):
        r = next(contract)
        name = METHODS[k]
        ensure(key(r) == (split, bid, j + 1, name, s))
        w, segments = int(r["words"]), int(r["runs"])
        ensure(tuple(x[j, k, s, -2:]) == (w, segments) and 0 <= segments <= w <= CAPS[s])
        z[j, k, s] = [int(r[p]) for p in MASS]
        token, prior, common, required, old, shared, needed, blocked, steps = z[j, k, s]
        ensure(x[j, ALL.index("specialist"), s, -2] == old and prior >= common >= required >= 0)
        ensure(0 <= needed <= shared <= min(old, w) and token >= common and 0 <= blocked <= steps)
        ensure(required * 4 >= prior * PLANS[name].fourths[s])
    who = METHODS.index("specialist")
    ensure((z[:, :, :, 1] == z[:, who : who + 1, :, 0]).all())
    ensure((z[:, who, :, 1] == z[:, who, :, 2]).all())
    ensure((z[:, who, :, 4] == z[:, who, :, 5]).all())
    ensure(
        (np.diff(z[:, :, :, :7], axis=2) >= 0).all()
        and (np.diff(x[:, :, :, -2], axis=2) >= 0).all()
    )
    return x, z, int(refs.sum())


def ingest():
    data = {"val": {}, "test": {}}
    with gzip.open(PATH, "rt") as fs, gzip.open(CONTRACT, "rt") as fc:
        scores, contract = csv.DictReader(fs), csv.DictReader(fc)
        for meta in records("emphasis_cost"):
            split, bid, n = meta["split"], meta["book"], int(meta["chapters"])
            ensure(bid not in data[split] and n > 1)
            data[split][bid] = read_book(split, bid, n, scores, contract)
        ensure(next(scores, None) is None and next(contract, None) is None)
    return data


def check_past(rows):
    previous = {
        (r["split"], r["book"], r["method"], int(r["slot"])): r for r in records("portrait_books")
    }
    audit = []
    for name in (*MATCHED, "specialist", "source"):
        compare_to = "prior_arranged_special" if name == "specialist" else name
        pairs = []
        for r in rows:
            if r["method"] != name or (name == "specialist" and r["split"] == "val"):
                continue
            old = previous[r["split"], r["book"], compare_to, r["slot"]]
            ensure(int(old["n"]) == r["n"] and int(old["references"]) == r["references"])
            pairs.append((r, old))
        for metric in ("top", "reciprocal", "cosine", "margin", "rougeL", "words", "runs"):
            residual = np.array([abs(a[metric] - float(b[metric])) for a, b in pairs])
            if metric in ("words", "runs", "rougeL"):
                ensure(residual.max() < 1e-12)
            audit.append(
                dict(
                    method=name,
                    metric=metric,
                    count=len(pairs),
                    maxdiff=residual.max(),
                    changed=int((residual > 1e-12).sum()),
                )
            )
    return audit


def ratios(part, whole):
    y = np.ones_like(part, dtype=float)
    np.divide(part, whole, out=y, where=whole > 0)
    return y


def comparison(estimate, first, second, before, after):
    x = estimate[:, ALL.index(first)] - estimate[:, ALL.index(second)]
    ensure(bool(before) == bool(after))
    if before:
        x = x - estimate[:, ALL.index(before)] + estimate[:, ALL.index(after)]
    return x


def goals(base, effects):
    reference = "specialist"
    wanted = {"top": 0.04, "rougeL": -0.005}
    out = dict(**base)
    point = True
    interval = True
    for m, cut in wanted.items():
        rows = [
            r
            for r in effects
            if r["first"] == PRIMARY
            and r["second"] == reference
            and r["metric"] == m
            and r["slot"] == base["slot"]
            and not r["before"]
        ]
        ensure(len(rows) == 1)
        row = rows[0]
        out.update(
            {
                m + "_target": cut,
                m + "_margin": row["delta"] - cut,
                m + "_lower_margin": row["low"] - cut,
            }
        )
        point = point and row["delta"] >= cut
        interval = interval and row["low"] >= cut
    return dict(**out, point=int(point), lower=int(interval))


def summarize(split, data, n=10000):
    per, retention, summary, effects, changes, tests = [], [], [], [], [], []
    base = dict(
        split=split,
        books=len(data),
        chapters=sum(len(q[0]) for q in data.values()),
        references=sum(q[2] for q in data.values()),
    )
    x = np.concatenate([t[0] for t in data.values()])
    z = np.concatenate([t[1] for t in data.values()])
    a = np.stack([t[0].mean(0) for t in data.values()])
    draws0 = draws([len(data)], n=n, seed=421673) / len(data)
    for h, (bid, (u, _, refs)) in enumerate(data.items()):
        for k, t in enumerate(ALL):
            for s in range(len(CAPS)):
                per.append(
                    dict(
                        split=split,
                        book=bid,
                        method=t,
                        slot=s,
                        n=len(u),
                        references=refs,
                        **dict(zip(MEASURES, a[h, k, s], strict=True)),
                    )
                )
    for k, t in enumerate(METHODS):
        for s in range(len(CAPS)):
            v = z[:, k, s]
            tokens = v[:, 1]
            rel = ratios(v[:, 2], tokens)
            numer = v[:, 2].sum()
            retention.append(
                dict(
                    **base,
                    method=t,
                    slot=s,
                    **dict(zip(MASS, v.sum(0), strict=True)),
                    fraction=numer / max(1, tokens.sum()),
                    smallest=rel.min(),
                    mean=rel.mean(),
                    affected=np.count_nonzero(v[:, 7]),
                    blank=np.count_nonzero(x[:, k, s, -2] == 0),
                )
            )
    for k, t in enumerate(ALL):
        for m in OUTCOMES:
            j = MEASURES.index(m)
            for s, e in ((0, 1), (1, 2), (0, 2)):
                diff = x[:, k, e, j] - x[:, k, s, j]
                delta = draws0 @ (a[:, k, e, j] - a[:, k, s, j])
                lo, hi = np.quantile(delta[1:], [0.025, 0.975])
                changes.append(
                    dict(
                        **base,
                        method=t,
                        metric=m,
                        early=s,
                        late=e,
                        rising=int((diff > 0).sum()),
                        flat=int((diff == 0).sum()),
                        falling=int((diff < 0).sum()),
                        delta=delta[0],
                        low=lo,
                        high=hi,
                    )
                )
    for s in (-1, 0, 1, 2):
        tags = dict(**base, slot=s)
        y = a.mean(2) if s < 0 else a[:, :, s, :]
        for k, t in enumerate(ALL):
            summary.append(
                dict(**tags, method=t, **dict(zip(MEASURES, y[:, k].mean(0), strict=True)))
            )
        for m in OUTCOMES:
            estimate = draws0 @ y[:, :, MEASURES.index(m)]
            for first, second, before, after in CONTRASTS:
                d = comparison(estimate, first, second, before, after)
                lo, hi = np.quantile(d[1:], [0.025, 0.975])
                effects.append(
                    dict(
                        **tags,
                        metric=m,
                        first=first,
                        second=second,
                        before=before,
                        after=after,
                        delta=d[0],
                        low=lo,
                        high=hi,
                    )
                )
        tests.append(goals(tags, effects))
    return per, retention, summary, effects, changes, tests


def main(verify):
    check_seals(
        "EMPHASIS-PLAN",
        "EMPHASIS-CODE",
        "EMPHASIS-MASKS",
        "EMPHASIS-JUDGE",
        "EMPHASIS-GRADES",
        "EMPHASIS-ANALYSIS",
        "PORTRAIT-REPORT",
    )
    output = [[] for _ in range(len(NAMES) - 1)]
    for label, study in ingest().items():
        for dest, part in zip(output, summarize(label, study), strict=True):
            dest.extend(part)
    output.insert(1, check_past(output[0]))
    for tag, rows in zip(NAMES, output, strict=True):
        name = "emphasis_" + tag
        if verify:
            compare(records(name), rows)
        else:
            write(name, rows)
        print(name, len(rows), flush=True)


if __name__ == "__main__":
    ensure(sys.argv[1:] in ([], ["verify"]))
    main(len(sys.argv) > 1)
