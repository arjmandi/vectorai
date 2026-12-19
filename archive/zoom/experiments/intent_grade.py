"""Grade only after immutable predictions. Keep the diagnostic tenth separate."""

import csv
import hashlib

import numpy as np
import orjson
import pandas as pd

from src.alter import records
from src.data import RESULTS
from src.two_scoring import components

from .alter_grade import audit
from .alter_run import stream as baseline
from .common import write
from .fact_report import exposed
from .follow_grade import groups, test, visible
from .follow_run import stream as earlier
from .intent_probe import mask, sample
from .intent_run import stream
from .two_stats import draw

SEED = 710624
PRIMARY = (
    ("adver.flow.fresh", "adver.flow.initial", "remainder"),
    ("adver.flow.reuse", "adver.flow.fresh", "remainder"),
    ("adver.flow.reuse", "adver.local.reuse", "remainder"),
    ("clean.flow.fresh", "clean.flow.old", "all"),
)


def split(rows):
    if len(rows) < 4:
        raise ValueError("Missing pilot")
    diag = np.asarray([sample(t["question"]) for t in rows], bool)
    first = np.arange(len(diag)) < 4
    rest = ~(first | diag)
    known = {mask(row) for f, row in zip(~rest, rows, strict=True) if f}
    unseen = np.asarray([mask(row) not in known for row in rows]) & rest
    return dict(first=first, diagnostic=diag, remainder=rest, unseen_mask=unseen)


def reads(panel, arm):
    with (RESULTS / f"intent_{panel}_{arm}_run.csv").open() as f:
        meta = next(csv.DictReader(f))
    out = list(stream(panel, arm))
    h = hashlib.sha256()
    for row in out:
        h.update(orjson.dumps(row) + b"\n")
    if len(out) != int(meta["n"]) or h.hexdigest() != meta["sha256"]:
        raise ArithmeticError("Predictions changed")
    return out


def menus(rows, original, label, arm, raw, replies):
    pairs = list(earlier(label, arm))
    n = len(rows)
    new = [t[0] for t in replies]
    saved = [t[1] for t in replies]
    flags = [t[2] for t in replies]
    first = [t[0] for t in pairs]
    out = dict(old=raw, initial=first, fresh=new)
    if label == "adver":
        copy = list(baseline("clean", arm))
        out["earlier_reuse"] = [t[3] for t in pairs]
        out["copy"] = copy
        out["repeat"] = [
            copy[i] if visible(rows[i]) == visible(original[i]) else new[i] for i in range(n)
        ]
        out["single"] = [
            saved[i] if flags[i]["leaf"] and flags[i]["seen"] else new[i] for i in range(n)
        ]
        out["reuse"] = saved
    for v in ("indirect", "uncertain"):
        out[v] = [raw[i] if flags[i][v] else new[i] for i in range(n)]
        if label == "adver":
            out[v + "_reuse"] = [
                raw[i] if flags[i][v] and not flags[i]["seen"] else saved[i] for i in range(n)
            ]
    return out, flags


def scores(rows, original, label, arm, seen, partitions):
    raw = list(baseline(label, arm))
    menu, flags = menus(rows, original, label, arm, raw, reads(label, arm))
    subsets = groups(rows, original, flags, seen)
    for k in ("uncertain", "indirect"):
        subsets[k] = np.asarray([f[k] for f in flags])
    for k in ("general", "alias", "title", "known"):
        subsets[k] = np.asarray([f["path"] == k for f in flags])
    if label == "adver":
        subsets.update(partitions)
        for k in ("no_writer_source", "one_per_string", "alias", "leaf", "compare", "seen", "miss"):
            if k in subsets:
                subsets["remainder_" + k] = subsets["remainder"] & subsets[k]
        for op in sorted({f["operation"] for f in flags}):
            subsets["op_" + op] = np.asarray([f["operation"] == op for f in flags])
    direct = menu["fresh"]
    totals = []
    audit_rows = []
    arrays = {}
    detail = {}
    prefix = f"{label}.{arm}."
    for method, v in menu.items():
        a = test(rows, raw, v)
        arrays[prefix + method] = a
        if method in ("fresh", "reuse"):
            cross = audit(rows, v)
            for j, k in enumerate(("em", "f1")):
                measured = 100 * a[:, j].mean()
                if abs(measured - cross[k]) > 0.0050000001:
                    raise ArithmeticError("Official scorer mismatch")
                audit_rows.append(
                    dict(
                        panel=label,
                        reader=arm,
                        method=method,
                        metric=k,
                        n=len(rows),
                        measured=measured,
                        official=cross[k],
                    )
                )
    for method, v in menu.items():
        a = arrays[prefix + method]
        changed = np.array([x[0] != y[0] for x, y in zip(direct, v, strict=True)])
        moved = np.array([x[1] != y[1] for x, y in zip(direct, v, strict=True)])
        exact = arrays[prefix + "fresh"][:, 0]
        used = np.array([x["seen"] for x in flags])
        for k, members in subsets.items():
            n = int(members.sum())
            if not n:
                continue
            em, f1, unchanged, empty = a[members].mean(0)
            totals.append(
                dict(
                    panel=label,
                    reader=arm,
                    method=method,
                    group=k,
                    n=n,
                    em=em,
                    f1=f1,
                    blank=int(round(n * empty)),
                    wins_vs_fresh=int(((a[:, 0] > exact) & members).sum()),
                    losses_vs_fresh=int(((a[:, 0] < exact) & members).sum()),
                    answer_delta=int(changed[members].sum()),
                    quotes_delta=int(moved[members].sum()),
                )
            )
            if k not in detail:
                detail[k] = dict(
                    panel=label,
                    reader=arm,
                    group=k,
                    n=n,
                    eligible=int(used[members].sum()),
                    distinct=len({rows[i]["question"] for i in np.flatnonzero(members)}),
                )
    return arrays, totals, audit_rows, list(detail.values())


def differences(data, labels, partitions, count=5000):
    out = []
    for a, b, name in PRIMARY:
        idx = partitions[name] if name != "all" else np.ones(len(labels), bool)
        ids = np.unique(np.asarray(labels)[idx], return_inverse=True)[1]
        x, y = data[a][idx, :2], data[b][idx, :2]
        delta = x - y
        sums = np.column_stack([np.bincount(ids)] + [np.bincount(ids, weights=v) for v in delta.T])
        draws = np.vstack(list(draw(sums, SEED, n=count)))
        for j, k in enumerate(("em", "f1")):
            z = 0.025 / len(PRIMARY)
            lo, hi, c, d = np.quantile(draws[:, j], [0.025, 0.975, z, 1 - z])
            out.append(
                dict(
                    method=a,
                    against=b,
                    group=name,
                    metric=k,
                    n=len(x),
                    primary=int(j == 0),
                    score=x[:, j].mean(),
                    reference=y[:, j].mean(),
                    delta=delta[:, j].mean(),
                    higher=int(np.sum(delta[:, j] > 0)),
                    lower=int(np.sum(delta[:, j] < 0)),
                    low=lo,
                    high=hi,
                    adjusted_low=c,
                    adjusted_high=d,
                    groups=len(sums),
                    largest=int(sums[:, 0].max()),
                    draws=count,
                    seed=SEED,
                )
            )
    return out


def main():
    clean = records("clean")
    edited = records("adver")
    if [r["_id"] for r in clean] != [r["_id"] for r in edited]:
        raise ArithmeticError("Lost a pair")
    partitions = split(edited)
    seen = exposed()
    arrays = {}
    totals = []
    verify = []
    reports = []
    for name, rows in [("clean", clean), ("adver", edited)]:
        for arm in ("flow", "local"):
            a, t, v, d = scores(rows, clean, name, arm, seen, partitions)
            arrays.update(a)
            totals.extend(t)
            verify.extend(v)
            reports.extend(d)
            print(name, arm, "audited", flush=True)
    stats = differences(arrays, components([x["supporting_facts"] for x in clean]), partitions)
    write("intent_effects", stats)
    write("intent_grade", totals)
    write("intent_verified", verify)
    write("intent_report", reports)
    np.savez_compressed(RESULTS / "intent_scores.npz", **arrays, **partitions)
    print(pd.DataFrame(stats).round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
