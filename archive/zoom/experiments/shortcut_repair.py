"""Hindsight minimum and candidate reruns on check. No SQuAD evaluation labels."""

import json
from dataclasses import asdict

import numpy as np

from src.data import OUT
from src.focus_path import Focus
from src.focus_run import layouts
from src.repair_cost import estimate, minimum, options

from .common import write
from .shortcut_choose import SELECT
from .shortcut_plan import DIR
from .shortcut_train import Grade

POLICY = OUT / "shortcut-repairs.json"


def padding(batch):
    lens = []
    padded = []
    for _, _, _, work, log in batch:
        a = np.array([len(row[0]) for row in work])
        b = np.zeros_like(a)
        for ix, t in layouts(work, log, Focus(), 32):
            b[ix] = t.ids.shape[1]
        assert (b >= a).all()
        lens.extend(a)
        padded.extend(b)
    return np.asarray(lens), np.asarray(padded)


def hindsight(g, student, lens, padded, depth, key):
    s = g.s
    tie = np.argsort(s.x.order, axis=1)
    ptr = np.r_[0, np.cumsum(np.bincount(s.i, minlength=len(s.x.order)))]
    assert np.all(s.i[:-1] <= s.i[1:])
    answers = np.stack([student, s.full], 1)
    yes = np.all(answers[:, :, :3] == g.output[s.i, None, :3], axis=2)
    point = answers[:, :, 6]
    price = np.column_stack([np.zeros_like(lens), lens])
    chosen = np.zeros(len(lens), bool)
    total = 0
    for j in np.flatnonzero(s.asked):
        sl = slice(ptr[j], ptr[j + 1])
        y, z = minimum(point[sl], yes[sl], price[sl], tie[j, s.j[sl]])
        total += y
        chosen[sl] = z
    v = s.summary(np.where(chosen[:, None], s.full, student), g.output)
    assert total == lens[chosen].sum() and v["changed"] == 0
    lost = ~yes[:, 0]
    own = np.any(student[:, :3] != s.full[:, :3], 1)
    return dict(
        model=key,
        depth=depth,
        n=len(lens),
        tokens=lens.sum(),
        calls=int(chosen.sum()),
        full_tokens=total,
        padded_full=int(padded[chosen].sum()),
        all=int(padded.sum()),
        raw=depth / 12 + total / lens.sum(),
        fraction=total / lens.sum(),
        different_pairs=own.sum(),
        different_tokens=lens[own].sum(),
        mismatched_to_winner=lost.sum(),
        **{k: v[k] for k in ("changed", "f1", "hit")},
    )


def choose(rows, teacher):
    def rank(r):
        return r["f1"] + 0.25 * r["hit"]

    result = {}
    for tag, q, h in (("primary", 0.0035, 0.0025), ("strict", 0.0, 0.0), ("one", 0.01, 0.01)):
        ok = [r for r in rows if r["f1"] >= teacher["f1"] - q and r["hit"] >= teacher["hit"] - h]
        result[tag] = min(ok, key=lambda r: (r["work"], -rank(r)))
    for cap in (0.80, 0.90, 1.0):
        ok = [r for r in rows if r["work"] <= cap + 1e-14]
        result[f"budget{round(cap * 100)}"] = max(ok, key=lambda r: (rank(r), -r["work"]))
    return result


def run():
    plans = json.loads(SELECT.read_bytes())
    g = Grade()
    lens, padded = padding(g.s.x.batches)
    teacher = g.s.summary(g.s.full, g.output)
    assert len(lens) == 3561
    oracle = []
    rows = []
    for spec in plans["rows"]:
        key, depth = spec["name"], spec["size"]
        v = np.load(DIR / f"{key}_{spec['epoch']}.npy")
        student = g.s.materialize(v)
        oracle.append(hindsight(g, student, lens, padded, depth, key))
        for rule in options():
            act, bill = estimate(v, depth, lens, padded, rule)
            summary = g.s.summary(np.where(act[:, None], g.s.full, student), g.output)
            if rule.kind == "never":
                assert abs(summary["f1"] - spec["f1"]) < 1e-9
            rows.append(dict(model=key, depth=depth, **asdict(rule), **bill, **summary))
    plan = choose(rows, teacher)
    write("shortcut_hindsight", oracle)
    write("shortcut_repair", rows)
    write("shortcut_pick", [dict(tag=k, **v) for k, v in plan.items()])
    POLICY.write_text(
        json.dumps(
            {k: {a: v[a] for a in ("model", "kind", "threshold", "gap")} for k, v in plan.items()},
            indent=2,
        )
        + "\n"
    )
    for tag, r in plan.items():
        print(
            tag,
            r["model"],
            r["kind"],
            round(r["work"], 4),
            round(r["f1"], 5),
            round(r["hit"], 5),
            flush=True,
        )


if __name__ == "__main__":
    run()
