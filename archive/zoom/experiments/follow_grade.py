"""Grade the typed path and the stored replies separately on identical stress-test inputs."""

import csv
import hashlib
import io

import numpy as np
import orjson
import pandas as pd
import zstandard as zstd

from src.alter import DIR, records
from src.data import RESULTS
from src.fact_metrics import answer, grade
from src.follow import views
from src.two_roles import source_key
from src.two_scoring import components
from src.twowiki import separated

from .alter_grade import audit
from .alter_run import stream as baseline
from .common import write
from .fact_report import exposed
from .follow_run import stream
from .two_stats import draw

SEED = 554928
PRIMARY = (
    ("adver.flow.new", "adver.flow.old"),
    ("adver.flow.new", "adver.local.new"),
    ("clean.flow.new", "clean.flow.old"),
    ("adver.flow.reuse", "adver.flow.new"),
    ("adver.flow.reuse", "adver.flow.copy"),
)


def predictions(name, arm):
    rows = list(stream(name, arm))
    current = None
    for which in ("run", "initial"):
        with (RESULTS / f"follow_{name}_{arm}_{which}.csv").open() as f:
            expected = next(csv.DictReader(f))["sha256"]
        if which == "run":
            other = rows
        else:
            p = DIR / "original" / f"follow-{name}-{arm}.jsonl.zst"
            if not p.exists():
                if expected == current:
                    return rows, 0
                raise OSError("Original compiler produced different answers")
            with io.BufferedReader(zstd.open(p, "rb")) as z:
                other = [orjson.loads(line) for line in z]
        h = hashlib.sha256()
        for v in other:
            h.update(orjson.dumps(v) + b"\n")
        if expected != h.hexdigest():
            raise OSError("Responses changed")
        if which == "run":
            current = h.hexdigest()
    changes = sum(a != b for a, b in zip(rows, other, strict=True))
    return rows, changes


def test(rows, raw, answers):
    scores = np.asarray(
        [grade(answer(x[0]), answer(r["answer"]))[:2] for r, x in zip(rows, answers, strict=True)]
    )
    same = np.array([v[0] == x[0] for v, x in zip(raw, answers, strict=True)])
    blank = np.array([not x[0] for x in answers])
    return np.column_stack((scores, same, blank))


def visible(row):
    q, _ = separated(row)
    return hashlib.sha256(orjson.dumps((q.question, q.titles, q.sentences))).digest()


def groups(rows, origin, flags, seen):
    kinds = np.asarray([x["type"] for x in origin])
    hidden = []
    missing = []
    multiple = []
    for row, status in zip(rows, flags, strict=True):
        q, ref = separated(row)
        table = views(q)
        titles = set(status["roots"])
        hidden.append(
            bool(titles) and all(t in table and source_key(t, table[t]) not in seen for t in titles)
        )
        refs = {t for t, _ in ref}
        missing.append(all(t not in table or source_key(t, table[t]) not in seen for t in refs))
        multiple.append(len(row["evidences"]) > len(refs))
    out = {"all": np.ones(len(rows), bool), **{t: kinds == t for t in np.unique(kinds)}}
    out.update({k: np.asarray([x[k] for x in flags], bool) for k in ("seen", "leaf", "compare")})
    out["miss"] = ~out["seen"]
    out["novel"] = np.asarray(hidden)
    out["novel_leaf"] = out["leaf"] & out["novel"]
    out["no_writer_source"] = np.asarray(missing)
    out["several"] = np.asarray(multiple)
    out["unseen_form"] = np.asarray([x["path"] == "fallback" for x in flags])
    out["new_operation"] = np.asarray([x["path"] == "opposite" for x in flags])
    out["question_changed"] = np.asarray(
        [a["question"] != b["question"] for a, b in zip(rows, origin, strict=True)]
    )
    out["question_repeated"] = ~out["question_changed"]
    out["one_per_string"] = np.zeros(len(rows), bool)
    unique = {}
    for i, r in enumerate(rows):
        if out["question_changed"][i]:
            unique.setdefault(" ".join(r["question"].lower().split()), i)
    out["one_per_string"][list(unique.values())] = True
    return {k: x for k, x in out.items() if x.any()}


def totals(data, arm, name, origin, seen):
    raw = list(baseline(name, arm))
    menu, changes = predictions(name, arm)
    flags = [t[4] for t in menu]
    grading = groups(data, origin, flags, seen)
    stats = []
    checks = []
    arrays = {}
    answers = dict(old=raw, new=[a[0] for a in menu])
    if name == "adver":
        answers.update(
            copy=list(baseline("clean", arm)), only=[t[2] for t in menu], reuse=[t[3] for t in menu]
        )
        answers["leaf_cache"] = [t[2] if t[4]["seen"] and t[4]["leaf"] else t[0] for t in menu]
    for reason in ("raw", "title", "preferred", "matched"):
        answers[reason] = [(a[1][reason], *a[0][1:]) if a[1] else a[0] for a in menu]
    for method, items in answers.items():
        score = test(data, raw, items)
        arrays[".".join((name, arm, method))] = score
        if method == "new" or method == "reuse":
            verified = audit(data, items)
            for j, k in enumerate(("em", "f1")):
                measured = 100 * score[:, j].mean()
                if abs(measured - verified[k]) > 0.0050000001:
                    raise ArithmeticError("Wrong official metric")
                checks.append(
                    dict(
                        panel=name,
                        reader=arm,
                        method=method,
                        metric=k,
                        n=len(items),
                        measured=measured,
                        official=verified[k],
                    )
                )
        for style, idx in grading.items():
            n = int(idx.sum())
            em, f1, same, blank = score[idx].mean(0)
            ref = arrays[".".join((name, arm, "old"))][idx, 0]
            direct = answers["new"]
            stats.append(
                dict(
                    panel=name,
                    reader=arm,
                    method=method,
                    group=style,
                    n=n,
                    em=em,
                    f1=f1,
                    response_change=1 - same,
                    blank=int(np.rint(n * blank)),
                    wins=int(np.sum(score[idx, 0] > ref)),
                    losses=int(np.sum(score[idx, 0] < ref)),
                    different_new=sum(direct[i][0] != items[i][0] for i in np.flatnonzero(idx)),
                    address_change=sum(direct[i][1] != items[i][1] for i in np.flatnonzero(idx)),
                )
            )
    detail = dict(
        panel=name,
        reader=arm,
        compiler_differences=changes,
        n=len(data),
        simple=sum(a["leaf"] for a in flags),
        reuse=sum(a["seen"] for a in flags),
        old_source=len({visible(t) for t in origin}),
        unique=len({visible(t) for t in data}),
        distinct=len({t["question"] for t in data}),
        never_asked=len({visible(t) for t in data} - {visible(t) for t in origin}),
        new_leaf=sum(a["seen"] and a["leaf"] for a in flags),
        new_compare=sum(a["seen"] and a["compare"] for a in flags),
    )
    print(detail, flush=True)
    return stats, checks, arrays, detail


def paired(arrays, labels):
    weights = np.unique(labels, return_inverse=True)[1]
    result = []
    diffs = []
    for a, b in PRIMARY:
        for j, k in enumerate(("em", "f1")):
            x, y = arrays[a][:, j], arrays[b][:, j]
            result.append(
                dict(
                    method=a,
                    reference=b,
                    primary=int(k == "em"),
                    metric=k,
                    n=len(x),
                    score=x.mean(),
                    base=y.mean(),
                    difference=(x - y).mean(),
                    groups=weights.max() + 1,
                    higher=int(np.sum(x > y)),
                    lower=int(np.sum(x < y)),
                    draws=5000,
                    seed=SEED,
                )
            )
            diffs.append(np.bincount(weights, weights=x - y))
    totals = np.column_stack([np.bincount(weights), *diffs])
    delta = np.vstack(list(draw(totals, SEED)))
    for row, x in zip(result, delta.T, strict=True):
        a, b, c, d = np.quantile(x, [0.025, 0.975, 0.005, 0.995])
        row.update(low=a, high=b, adjusted_low=c, adjusted_high=d, largest=int(totals[:, 0].max()))
    return result


def main():
    seen = exposed()
    orig = records("clean")
    tables = []
    reports = []
    audits = []
    arrays = {}
    for name in ("clean", "adver"):
        rows = orig if name == "clean" else records(name)
        for arm in ("flow", "local"):
            stats, verified, m, info = totals(rows, arm, name, orig, seen)
            tables.extend(stats)
            audits.extend(verified)
            reports.append(info)
            arrays.update(m)
    cmp = paired(arrays, components([x["supporting_facts"] for x in orig]))
    write("follow_grade", tables)
    write("follow_verified", audits)
    write("follow_report", reports)
    write("follow_effects", cmp)
    np.savez_compressed(RESULTS / "follow_scores.npz", **arrays)
    print(pd.DataFrame(cmp).round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
