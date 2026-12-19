"""Hindsight class offsets. Only anonymized inequalities and aggregates are published."""

import csv
import json
import sys
from dataclasses import asdict

import numpy as np

from src.data import RESULTS
from src.lantana_limit import (
    check,
    classify,
    covers,
    integers,
    interval,
    solve,
    witness,
)
from src.lilac import structure
from src.lilac_grade import normalized
from src.myrtle import labels
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

NAMES = ("many_energy", "direct", "many_history", "many_substitute", "one_energy")
LEVELS = {"48": (1,), "112": (2,), "224": (3,), "all": (1, 2, 3)}
TASKS = {"groups": 2057, "quartets": 1402, "reversals": 1107}
PIN = ("LANTANA-LIMIT-PLAN", "LANTANA-LIMIT-CODE", "LANTANA-GRADED", "LANTANA-CHOSEN")
PATH = RESULTS / "lantana_limit_inequalities.npz"


def sets(raw):
    groups = structure(raw)
    ids = {p: j for j, p in enumerate(dict.fromkeys(k[0] for k in groups))}
    check(len(ids) == 700)
    out = {k: [] for k in TASKS}
    for (p, _), g in groups.items():
        out["groups"].append((ids[p], list(g.values())))
        if len(g) == 4:
            out["quartets"].append((ids[p], list(g.values())))
        if 0 in g and 2 in g and normalized(raw[g[0]]["label"]) != normalized(raw[g[2]]["label"]):
            out["reversals"].append((ids[p], [g[0], g[2]]))
    for k, n in TASKS.items():
        check(len(out[k]) == n)
    return out


def key(arm, width, test):
    return arm + "_" + width + "_" + test


def cases(z, y, items):
    units, cap, scaled = integers(z)
    old = classify(scaled, 0, 0)
    check(np.array_equal(old, z.argmax(1)))
    boxes = [interval(scaled, y, idx, cap) for pid, idx in items]
    sol = solve(boxes, cap)
    shifted = classify(scaled, sol.u, sol.v)
    indices = [i for pid, q in items for i in q]
    check(len(indices) == len(set(indices)))
    # Rational, with no multiplication by the optimizer's scale in the logits.
    verify = witness(z, y, indices, units, sol.u, sol.v)
    check(all(shifted[i] == j for i, t, j in verify))
    counts = np.zeros((700, 4), "i")
    for (pid, ids), box in zip(items, boxes, strict=True):
        before = old[ids] == y[ids]
        after = (shifted[ids] == y[ids]).all()
        unknown = (before | (y[ids] == 2)).all()
        check(before.all() == covers(box, 0, 0) and after == covers(box, sol.u, sol.v))
        counts[pid] += [1, before.all(), after, unknown]
    check(counts[:, 2].sum() == sol.optimum and counts[:, 1].sum() == sol.base)
    base, change = old[indices], shifted[indices]
    truth = y[indices]
    other = {}
    for i, k in enumerate(("yes", "no", "unknown")):
        m = truth == i
        other[k + "_n"] = int(m.sum())
        other[k + "_before"] = int((m & (base == i)).sum())
        other[k + "_after"] = int((m & (change == i)).sum())
        other[k + "_wins"] = int((m & (base != i) & (change == i)).sum())
        other[k + "_losses"] = int((m & (base == i) & (change != i)).sum())
    other["unsupported"] = int((truth < 0).sum())
    # Remove all question ordering, identities and raw scores from the search input.
    payload = json.dumps(
        dict(units=units, cap=cap, boxes=sorted(boxes)), separators=(",", ":")
    ).encode()
    return np.frombuffer(payload, "B"), counts, other


def make():
    from src.lantana_options import chosen

    from .lantana_fit import opened
    from .lilac_inputs import dataset

    test = dataset("test")
    collection = sets(test)
    p = opened("test")
    selected = chosen(table("lantana_choice"))
    cols = list(p["focus"])
    truth = labels(test)
    check(len(truth) == 7240 and (truth < 0).sum() == 89 and (truth == 2).sum() == 431)
    store = {}
    names = []
    for arm in NAMES:
        j = cols.index(selected[arm])
        for width, wi in LEVELS.items():
            n = len(wi)
            x = p["scores"][:, wi, j].reshape(-1, 3)
            y = np.repeat(truth, n)
            check(x.shape == (n * len(test), 3))
            for task, panel in collection.items():
                req = [(pid, [n * i + b for i in idx for b in range(n)]) for pid, idx in panel]
                blob, counts, other = cases(x, y, req)
                k = key(arm, width, task)
                store[k] = blob
                store[k + "_groups"] = counts.astype("u2")
                if not names:
                    names = list(other)
                check(names == list(other))
                store[k + "_answers"] = np.array(list(other.values()), "i")
        print("checked", arm, flush=True)
    store["columns"] = np.array(names)
    return store


def source_check():
    names = {q["group"]: q["name"] for q in table("lantana_choice")}
    summary = {(t["name"], t["width"]): t for t in table("lantana_summary")}
    scope = {
        (t["arm"], t["width"]): t for t in table("lantana_changes") if t["subset"] == "required"
    }

    def compare(arm, width, task, r):
        name = names[arm]
        if task == "reversals":
            if width != "all":
                q = scope[name, width]
                check(r.local == int(q["direction"]) and r.base == int(q["complete"]))
        else:
            field = "available" if task == "groups" else "quartets"
            tag = width if width != "all" else "224"
            col = field if width != "all" else field + "_through"
            check(r.base == int(summary[name, tag][col]), arm, width, task)
        return name

    return compare


def report(d):
    compare = source_check()
    rows = []
    grouped = []
    for arm in NAMES:
        for width in LEVELS:
            for task, n in TASKS.items():
                k = key(arm, width, task)
                pkg = json.loads(d[k].tobytes())
                boxes = pkg["boxes"]
                units, cap = pkg["units"], pkg["cap"]
                check(len(boxes) == n and units > 0 and units % 3 == 0)
                sol = solve(boxes, cap)
                name = compare(arm, width, task, sol)
                counts = d[k + "_groups"].astype("i")
                totals = counts.sum(0)
                check(
                    counts.shape == (700, 4) and totals[:3].tolist() == [n, sol.base, sol.optimum]
                )
                check(np.all(counts[:, 0, None] >= counts[:, 1:]))
                check(np.all(counts[:, 3] >= counts[:, 1]))
                answers = dict(zip(d["columns"], d[k + "_answers"], strict=True))
                for c in ("yes", "no", "unknown"):
                    check(
                        answers[c + "_wins"] - answers[c + "_losses"]
                        == answers[c + "_after"] - answers[c + "_before"]
                    )
                rows.append(
                    dict(
                        arm=arm,
                        name=name,
                        width=width,
                        target=task,
                        n=n,
                        **asdict(sol),
                        units=units,
                        perfect_unknown=totals[3],
                        delta=sol.optimum - sol.base,
                        no_offset_can_fix=n - sol.local,
                        conflicting_thresholds=sol.local - sol.optimum,
                        **answers,
                    )
                )
                grouped.append(counts[:, :3])
    # Resample all passages paired with the same offsets in every draw.
    rng = np.random.default_rng(905741)
    blocks = np.stack(grouped, axis=1).reshape(700, -1).astype("d")
    values = []
    for _ in range(50):
        take = rng.multinomial(700, np.full(700, 1.0 / 700), size=200)
        a = (take @ blocks).reshape(len(take), len(rows), 3)
        check(np.all(a[:, :, 0] > 0))
        values.append(100 * (a[:, :, 2] - a[:, :, 1]) / a[:, :, 0])
    lo, hi = np.percentile(np.concatenate(values), [2.5, 97.5], axis=0)
    for i, r in enumerate(rows):
        r.update(conditional_low=lo[i], conditional_high=hi[i])
    return rows


def run(act):
    check(act in ("export", "verify", "replay"))
    check_seals(*PIN)
    if act != "export":
        check_seals("LANTANA-LIMIT-RESULTS")
    if act == "export":
        pending = make()
        save(PATH, pending)
    elif act == "verify":
        pending = make()
    with np.load(PATH, allow_pickle=False) as f:
        d = dict(f)
    if act != "replay":
        check(set(d) == set(pending) and all(np.array_equal(d[k], pending[k]) for k in d))
    result = report(d)
    f = RESULTS / "lantana_limit.csv"
    if act == "export":
        with f.open("x") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(result[0]))
            writer.writeheader()
            writer.writerows(result)
    old = table("lantana_limit")
    for p, q in zip(result, old, strict=True):
        check(list(p) == list(q))
        for k, v in p.items():
            if k.startswith("conditional"):
                check(abs(float(q[k]) - v) < 1e-8)
            else:
                check(str(v) == q[k], k)
    print(act, len(result), int(sum(x["tested"] for x in result)))


if __name__ == "__main__":
    run(*sys.argv[1:])
