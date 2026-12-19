"""Reproduce the chapter comparisons, including a reselected earlier winner on every draw."""

import csv
import gzip
import sys
from collections import defaultdict

import numpy as np

from src.beacon_stats import draws
from src.portrait import CAPS, METHODS, PRIMARY, ensure
from src.velocity_store import check_seals

from .common import write
from .portrait_judge import PATH
from .portrait_write import SPLITS
from .reader_replay import compare, records

METRICS = ("top", "reciprocal", "cosine", "margin", "rougeL", "words", "runs", "lost")
GRADES = METRICS[:5]
NAMES = ("audit", "books", "summary", "effects", "changes")
OLD = "prior_"


def identity(r):
    return r["book"], int(r["branch"]), int(r["slot"])


def previous(study):
    values = defaultdict(dict)
    for r in records("story_test_views") + records("story_test_extra_views"):
        if r["axis"] == "chapter":
            values[r["method"]][identity(r)] = r
    checks = []
    for r in records("story_test_matching"):
        if r["axis"] != "chapter":
            continue
        name = r["method"]
        key = identity(r)
        if name == "source":
            now = study["source"][key]
            checks.append(
                dict(
                    book=key[0],
                    slot=key[2],
                    branch=key[1],
                    **{m: abs(float(r[m]) - float(now[m])) for m in METRICS[:4]},
                )
            )
        else:
            orig = values[name][key]
            where = study[OLD + name]
            ensure(key not in where and orig["branch"] == r["branch"])
            where[key] = {**orig, **r}
    ensure(len(checks) == len(study["source"]))
    return [
        dict(
            metric=m,
            n=len(checks),
            maximum=max(x[m] for x in checks),
            changed=sum(v[m] > 0 for v in checks),
            mean=np.mean([v[m] for v in checks]),
        )
        for m in METRICS[:4]
    ]


def ingest():
    data = {s: defaultdict(dict) for s in SPLITS}
    with gzip.open(PATH, "rt") as f:
        for r in csv.DictReader(f):
            where = data[r["split"]][r["method"]]
            key = identity(r)
            ensure(key not in where)
            where[key] = r
    for study in data.values():
        ensure(tuple(study) == (*METHODS, "source"))
    audit = previous(data["test"])
    return data, audit


def panel(study):
    names = tuple(study)
    ids = sorted((book, c) for book, c, s in study[PRIMARY] if s == 0)
    books = sorted({b for b, _ in ids})
    groups = {b: [i for i, (tag, _) in enumerate(ids) if tag == b] for b in books}
    ensure(
        all(
            len(ix) >= 2 and [ids[i][1] for i in ix] == list(range(1, len(ix) + 1))
            for ix in groups.values()
        )
    )
    refs = np.array([int(study[PRIMARY][(b, c, 0)]["references"]) for b, c in ids])
    ensure(refs.min() >= 1)
    v = np.empty((len(names), len(ids), len(CAPS), len(METRICS)))
    for k, name in enumerate(names):
        rows = study[name]
        ensure(len(rows) == len(ids) * len(CAPS))
        for i, (b, c) in enumerate(ids):
            for slot, cap in enumerate(CAPS):
                x = rows[b, c, slot]
                ensure(int(x["references"]) == refs[i] and int(x["n"]) == len(groups[b]))
                v[k, i, slot] = [float(x[m]) for m in METRICS]
                if name != "source":
                    ensure(0 <= v[k, i, slot, 5] <= cap)
                if name in METHODS and name != "restart":
                    ensure(v[k, i, slot, -1] == 0)
    ensure(
        np.isfinite(v).all()
        and (v[:, :, :, [0, 1, 4, 5, 6, 7]] >= 0.0).all()
        and (v[:, :, :, [0, 1, 4]] <= 1 + 1e-12).all()
    )
    array = np.stack([v[:, ix].mean(1) for ix in groups.values()], 1)
    return names, groups, v, array, refs


def report(label, study, n=10000):
    names, groups, v, a, refs = panel(study)
    # name, book, [equally weighted scale mean, three scales], metric
    x = np.concatenate([a.mean(2, keepdims=True), a], axis=2)
    draws0 = draws([len(groups)], n=n, seed=421673) / len(groups)
    primary = names.index(PRIMARY)
    other = np.array([t.startswith(OLD) for t in names])
    books, summary, effects, changes = [], [], [], []
    for k, method in enumerate(names):
        for j, (b, ix) in enumerate(groups.items()):
            for s in (0, 1, 2):
                books.append(
                    dict(
                        split=label,
                        book=b,
                        method=method,
                        slot=s,
                        n=len(ix),
                        references=int(refs[ix].sum()),
                        **dict(zip(METRICS, a[k, j, s], strict=True)),
                    )
                )
        for i, j in ((0, 1), (1, 2), (0, 2)):
            d = v[k, :, j, 0] - v[k, :, i, 0]
            changes.append(
                dict(
                    split=label,
                    method=method,
                    early=i,
                    late=j,
                    n=len(d),
                    rising=int((d > 0).sum()),
                    flat=int((d == 0).sum()),
                    falling=int((d < 0).sum()),
                    macro=np.mean(a[k, :, j, 0] - a[k, :, i, 0]),
                )
            )
    for s in range(4):
        base = dict(
            split=label,
            slot=s - 1,
            books=len(groups),
            chapters=len(refs),
            references=int(refs.sum()),
        )
        vals = x[:, :, s].mean(1)
        for k, method in enumerate(names):
            summary.append(dict(**base, method=method, **dict(zip(METRICS, vals[k], strict=True))))
        for m, metric in enumerate(GRADES):
            mean = draws0 @ x[:, :, s, m].T
            ensure(np.max(abs(mean[0] - vals[:, m])) < 1e-11)
            for k, tag in enumerate((*names, "prior_best")):
                if tag == PRIMARY:
                    continue
                if k < len(names):
                    v0 = mean[:, k]
                    name = tag
                elif other.any():
                    v0 = mean[:, other].max(1)
                    name = names[np.argmax(np.where(other, mean[0], -np.inf))]
                else:
                    continue
                delta = mean[:, primary] - v0
                low, high = np.quantile(delta[1:], [0.025, 0.975])
                effects.append(
                    dict(
                        **base,
                        metric=metric,
                        control=tag,
                        chosen=name,
                        primary=mean[0, primary],
                        baseline=v0[0],
                        delta=delta[0],
                        low=low,
                        high=high,
                    )
                )
    return books, summary, effects, changes


def main(verify):
    check_seals(
        "PORTRAIT-GRADES",
        "PORTRAIT-ANALYSIS",
        "PORTRAIT-GRADE",
        "PORTRAIT-POSITIONS",
        "PORTRAIT-PLAN",
    )
    data, audit = ingest()
    out = [audit, [], [], [], []]
    for label, study in data.items():
        for result, rows in zip(out[1:], report(label, study), strict=True):
            result.extend(rows)
    for stem, rows in zip(NAMES, out, strict=True):
        name = "portrait_" + stem
        if verify:
            compare(records(name), rows)
        else:
            write(name, rows)
        print(name, len(rows), flush=True)


if __name__ == "__main__":
    ensure(sys.argv[1:] in ([], ["verify"]))
    main(len(sys.argv) > 1)
