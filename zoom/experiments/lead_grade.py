"""Measure current answers separately from inference of the earlier boundary."""

import csv
import hashlib
import sys

import numpy as np
import orjson
import pandas as pd

from src.alter import CHANGES, FAMILIES, family, records
from src.data import RESULTS
from src.fact_history import Registry
from src.fact_metrics import answer, grade
from src.follow import views
from src.redline import Map
from src.two_scoring import components
from src.twowiki import separated

from .alter_grade import audit
from .alter_run import stream as baseline
from .common import write
from .fact_history import REGISTRY
from .lead_run import READERS, panels, stream
from .two_stats import draw

SEED = 711198
MEASURES = ("em", "f1", "stable", "old_exact", "won", "lost", "changed", "restored")


def identity(a, b):
    if len(a) != len(b) or any(
        row["_id"] != current["_id"]
        or row["question"] != current["question"]
        or row["answer"] != current["answer"]
        for row, current in zip(a, b, strict=True)
    ):
        raise ValueError("Check original question and answer")


def actual(original, current):
    m = Map.from_versions(original, current)
    if not m.covered():
        raise ValueError("An article is not a suffix")
    shifts = [m.shifts[t] for t in current]
    return np.asarray(shifts)


def movements(old_keys, rows, labels, pred):
    cuts = []
    result = {}
    for visible, raw in zip(old_keys, rows, strict=True):
        current = views(separated(raw)[0])
        cuts.append(actual(visible, current))
    truth = np.concatenate(cuts)
    for k in labels:
        policy = [np.asarray(z[k][0]) for z in pred]
        if [len(v) for v in policy] != [len(v) for v in cuts]:
            raise ValueError("Different title sets")
        x = np.concatenate(policy)
        result[k] = dict(
            articles=len(x),
            moved=int(np.count_nonzero(truth)),
            skipped=int(np.count_nonzero(x)),
            right_cut=int(((x == truth) & (truth != 0)).sum()),
            untouched=int(((x == 0) & (truth == 0)).sum()),
            short=int((x < truth).sum()),
            long=int((x > truth).sum()),
            false_cut=int(((x != 0) & (truth == 0)).sum()),
            mislocated=int((x != truth).sum()),
            lines=int(x.sum()),
            true_lines=int(truth.sum()),
        )
    return cuts, result


def read(name):
    with (RESULTS / f"lead_{name}_run.csv").open() as f:
        check = next(csv.DictReader(f))
    result = list(stream(name))
    h = hashlib.sha256()
    for payload in result:
        if set(payload) != set(READERS):
            raise ValueError("Missing intervention")
        h.update(orjson.dumps(payload) + b"\n")
    if len(result) != int(check["n"]) or h.hexdigest() != check["sha256"]:
        raise ArithmeticError("Prediction changed")
    return result


def fields(observed, old, pred, shifts, scores):
    eq = np.array([a == b for a, b in zip(observed, old, strict=True)])
    old_exact = np.asarray(scores[:, 0])
    f = [np.sum(v) for v in pred]
    restored = np.array([np.array_equal(a, b) for a, b in zip(pred, shifts, strict=True)])
    return dict(stable=eq, old_exact=old_exact, changed=np.array(f) > 0, restored=restored)


def unseen(orig):
    names = set(Registry.load(REGISTRY).answers)
    return np.array([not any(t in names for t, _ in x["supporting_facts"]) for x in orig])


def sets(held):
    return {"all": np.ones(len(held), bool), "unseen": held, "observed": ~held}


def evaluate(panel, orig, old_keys, held):
    data = records(panel)
    identity(orig, data)
    pred = read(panel)
    shifts, move = movements(old_keys, data, READERS, pred)
    truth = [answer(x["answer"]) for x in data]
    original = {r: [answer(z[0]) for z in baseline("clean", r)] for r in ("flow", "local")}
    clean = {
        mode: [answer(z[mode][1][0]) for z in (pred if panel == "clean" else stream("clean"))]
        for mode in READERS
    }
    scores = {}
    groups = []
    check = []
    for mode, reader in READERS.items():
        cuts = [x[mode][0] for x in pred]
        output = [x[mode][1] for x in pred]
        observed = [answer(v[0]) for v in output]
        base = np.array([grade(q, y) for q, y in zip(original[reader], truth, strict=True)])
        live = np.array([grade(q, y) for q, y in zip(observed, truth, strict=True)])
        official = audit(data, output)
        proposed = live.mean(axis=0) * 100
        delta = max(
            abs(official[k] - v)
            for k, v in zip(("em", "f1", "prec", "recall"), proposed, strict=True)
        )
        if delta > 0.0050000001:
            raise ArithmeticError("Official scoring disagreement")
        check.append(dict(panel=panel, mode=mode, difference=delta, **official))
        detail = fields(observed, clean[mode], cuts, shifts, base)
        exact = live[:, 0]
        scores[mode] = dict(
            em=exact, f1=live[:, 1], **detail, won=(exact > base[:, 0]), lost=(exact < base[:, 0])
        )
        if set(scores[mode]) != set(MEASURES):
            raise ArithmeticError("Incomplete scores")
        for group, mask in sets(held).items():
            groups.append(
                dict(
                    panel=panel,
                    mode=mode,
                    group=group,
                    n=int(mask.sum()),
                    **{k: float(scores[mode][k][mask].mean()) for k in MEASURES},
                )
            )
    prefix = f"lead_{panel}_"
    write(prefix + "grade", groups)
    write(prefix + "verified", check)
    write(prefix + "shifts", [dict(panel=panel, mode=k, **v) for k, v in move.items()])
    np.savez_compressed(
        RESULTS / (prefix + "scores.npz"),
        **{k + "_" + m: z for k, g in scores.items() for m, z in g.items()},
    )
    print(panel, "answers and shifts verified", len(data), flush=True)


def compare(original, changed, clean, held, clusters):
    cols = []
    rows = []
    for phase, control, mask in (
        ("changed", "flow", None),
        ("clean", "flow", None),
        ("changed", "signature", None),
        ("changed", "content", None),
        ("changed", "local", None),
        ("changed", "flow", held),
        ("changed", "literal", None),
        ("clean", "local", None),
        ("changed", "clean_combined", None),
        ("changed", "flow", ~held),
    ):
        vals = clean if phase == "clean" else changed
        a = vals["combined"]
        b = (
            original[phase]
            if control == "flow"
            else clean["combined"]
            if control == "clean_combined"
            else vals[control]
        )
        label = "all" if mask is None else "unseen" if mask is held else "observed"
        use = np.ones(len(a), bool) if mask is None else mask
        x = (a - b)[use]
        group = np.unique(np.asarray(clusters)[use], return_inverse=True)[1]
        m = np.column_stack([np.bincount(group), np.bincount(group, weights=x)])
        samples = np.vstack(list(draw(m, SEED)))[:, 0]
        lo, hi, c, d = np.quantile(samples, [0.025, 0.975, 0.025 / 6, 1 - 0.025 / 6])
        primary = len(rows) < 6
        rows.append(
            dict(
                phase=phase,
                control=control,
                group=label,
                n=len(x),
                primary=int(primary),
                mean=a[use].mean(),
                reference=b[use].mean(),
                delta=x.mean(),
                lo=lo,
                hi=hi,
                lower=c,
                upper=d,
                draws=len(samples),
                seed=SEED,
                clusters=len(m),
                largest=int(m[:, 0].max()),
            )
        )
        cols.append(samples)
    return rows


def combine(orig, held):
    names = ("clean", *CHANGES)
    for key in ("run", "grade", "verified", "shifts"):
        df = pd.concat(
            [pd.read_csv(RESULTS / f"lead_{k}_{key}.csv") for k in names], ignore_index=True
        )
        df["family"] = df.panel.map(family)
        df.to_csv(RESULTS / f"lead_{key}.csv", index=False)
    grades = pd.read_csv(RESULTS / "lead_grade.csv")
    totals = []
    for (mode, group), f in grades.groupby(["mode", "group"]):
        clean = f[f.family == "clean"].iloc[0]
        for kind in ("clean", *FAMILIES, "changed"):
            sub = f[f.family == kind] if kind != "changed" else f[f.family != "clean"]
            totals.append(
                dict(
                    kind=kind,
                    mode=mode,
                    group=group,
                    n=int(clean.n),
                    versions=len(sub),
                    **{k: sub[k].mean() for k in MEASURES},
                    em_drop=1 - sub.em.mean() / clean.em,
                    f1_drop=1 - sub.f1.mean() / clean.f1,
                )
            )
    write("lead_means", totals)
    base = {}
    panel = {}
    for phase, parts in (("clean", ["clean"]), ("changed", CHANGES)):
        base[phase] = np.zeros(len(orig))
        panel[phase] = {mode: np.zeros(len(orig)) for mode in READERS}
        for name in parts:
            with np.load(RESULTS / f"alter_{name}_scores.npz") as f:
                base[phase] += f["flow_em"] / len(parts)
            with np.load(RESULTS / f"lead_{name}_scores.npz") as f:
                for mode in READERS:
                    panel[phase][mode] += f[mode + "_em"] / len(parts)
    group = components([x["supporting_facts"] for x in orig])
    output = compare(base, panel["changed"], panel["clean"], held, group)
    write("lead_effects", output)
    for r in output[:6]:
        print(
            r["phase"],
            r["control"],
            r["group"],
            *(round(r[k] * 100, 3) for k in ("mean", "delta", "lower", "upper")),
            flush=True,
        )


def main(tasks):
    orig = records("clean")
    held = unseen(orig)
    if tasks == ["combine"]:
        combine(orig, held)
        return
    old_keys = [views(separated(x)[0]) for x in orig]
    for task in tasks:
        for name in panels(task):
            evaluate(name, orig, old_keys, held)


if __name__ == "__main__":
    main(sys.argv[1:])
