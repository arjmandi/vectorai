"""Calibrate only on training embeddings. Compare readers with exactly the same payload."""

import json
import resource

import numpy as np
from factor_lab import ROOT, clock, heads, isolated
from memory_fit import fields, fit_model, targets
from owner_code import METHODS, encode, ownership, read, simplify, solve

from budget import cap_for
from common import digest, save_csv, save_json
from evaluate import SCORES, group_semantic, predict
from grade import SEED, get, weights
from interpreter import decode
from machine import words
from modulation_score import control_methods
from stories import group_ids, parse, questions, text


def train(task, h):
    y = targets(task, "train")
    f = fields(y, h)
    simplified = simplify(f)
    cells = np.unique(simplified, axis=0)
    coef = fit_model(simplified, cells)
    facts, inv = np.unique(f, axis=0, return_inverse=True)
    centers = np.array([y[inv == i].mean(0) for i in range(len(facts))])
    coarse = np.unique(simplified[simplified[:, 0] < 2], axis=0)
    extra = np.array([y[(simplified == row).all(1)].mean(0) for row in coarse])
    return dict(
        cells=cells.astype("i1"),
        coef=coef,
        task=task,
        people=np.unique(f[:, 1]),
        facts=np.vstack((facts, coarse)).astype("i1"),
        centers=np.vstack((centers, extra)).astype("<f2"),
    )


def run():
    head, w = heads()
    allrows = []
    comp = []
    raw = {}
    for task in (2, 5, 9):
        start = clock()
        model = train(task, head)
        file = ROOT / "tmp" / f"owner{task}.npz"
        np.savez(file, **model)
        train_s = clock() - start
        y = targets(task, "test")
        cap = cap_for(task, 2)
        original = text(task, "test")
        truth = list(map(parse, original))
        qs = questions(task, "test")
        groups = group_ids(task, "test")
        tables = {}
        info = raw[task] = {}
        previous = None
        with isolated("owner_code", file) as reader:
            for m in METHODS if task != 9 else ["scan"]:
                begin = clock()
                wire, meta = encode(fields(y, head), model, m, cap)
                write_s = clock() - begin
                if previous is not None:
                    assert wire[32:] == previous[32:]
                previous = wire
                dest = ROOT / "tmp" / f"{task}-{m}.owner"
                dest.write_bytes(wire)
                result = reader.request(dest.read_bytes())
                facts = decode(result["z"], head)
                out = predict(facts, qs)
                stats = group_semantic(result["z"], y, groups, facts, truth, qs, out)
                tables[m] = stats
                sites, _ = read(wire, model)
                u, dist = ownership(sites, m, diagnostic=True)
                hidden = np.flatnonzero(dist)
                ok = np.array([a == b for a, b in zip(facts, truth, strict=True)])
                err = np.flatnonzero(~ok)
                metrics = dict(
                    task=task,
                    method=m,
                    cap=cap,
                    **meta,
                    n=len(y),
                    hidden=len(hidden),
                    restored=int(ok[hidden].sum()),
                    max_depth=int(dist.max()),
                    facts=int(ok.sum()),
                    strict=int(stats["verified"].sum()),
                    answers=int(stats["correct"].sum()),
                    rrse=100 * np.linalg.norm(y - result["z"]) / np.linalg.norm(y),
                    denials=int(stats["negative"].sum()),
                    negative_correct=int(stats["negative_correct"].sum()),
                    clauses=int((words.codes(original, w) == result["slots"]).all(1).sum()),
                    reader_bytes=file.stat().st_size,
                    train_s=train_s,
                    write_s=write_s,
                    read_s=float(result["read_s"]),
                    solve_s=float(result["solve_s"]),
                    peak=int(result["reader_peak"]),
                    writer_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    packet_sha=digest(dest),
                    prior_sha=digest(file),
                    failure="" if not len(err) else original[err[0]] + " -> " + str(facts[err[0]]),
                )
                print(
                    task,
                    m,
                    metrics["strict"],
                    metrics["answers"],
                    metrics["restored"],
                    metrics["hidden"],
                    metrics["rrse"],
                    metrics["omitted"],
                    flush=True,
                )
                allrows.append(metrics)
                info[m] = dict(
                    by_depth=[
                        [i, int((dist == i).sum()), int(ok[dist == i].sum())]
                        for i in range(1, int(dist.max()) + 1)
                    ]
                )
                if m == "ode":
                    accurate = ownership(sites, m, reference=True)
                    info[m].update(
                        max_abs=float(np.max(np.abs(accurate - u))),
                        argmax_changes=int((u.argmax(1) != accurate.argmax(1)).sum()),
                        min_winner=float(u.max(axis=1).min()),
                        reference_equal=bool(np.array_equal(result["z"], solve(wire, model, True))),
                    )
                    info["example"] = [original[i] for i in np.flatnonzero(dist == dist.max())[:1]]
        controls = [*control_methods(task), "particle_direct"]
        for c in controls:
            tables[c] = get(SCORES / f"task-{task}-{cap}-{c}.npz")
        with open(ROOT / f"context-{task}.json") as f:
            neural = json.load(f)["groups"]
        for key, row in neural.items():
            if key.split("_")[-1] in ("point", "one", "tied", "stack", "identity"):
                name = "nn_" + key
                tables[name] = {k: np.array(v) for k, v in row.items()}
                controls.append(name)
        info["new"] = {
            m: {k: arr.tolist() for k, arr in t.items()} for m, t in tables.items() if m in METHODS
        }
        weights0 = weights(np.zeros(200), SEED + task)
        for metric in ("verified", "error"):
            vals = {
                m: (
                    np.sqrt(weights0 @ x["error"] / (weights0 @ x["energy"]))
                    if metric == "error"
                    else (weights0 @ x["verified"]) / (weights0 @ x["questions"])
                )
                for m, x in tables.items()
            }
            sign = 1 if metric == "verified" else -1
            cases = [("scan", "previous", controls)]
            if task != 9:
                cases += [
                    ("ode", "all", [*controls, "scan", "one", "off"]),
                    ("ode", "matched", ["scan"]),
                    ("ode", "one", ["one"]),
                    ("ode", "off", ["off"]),
                ]
            for candidate, group, options in cases:
                scores = np.stack([vals[m] for m in options])
                idx = (sign * scores).argmax(0)
                best = scores[idx, np.arange(len(idx))]
                gain = 100 * sign * (vals[candidate] - best)
                lo, hi, adjlo, adjhi = np.quantile(
                    gain[1:], [0.025, 0.975, 0.025 / len(cases) / 6, 1 - 0.025 / len(cases) / 6]
                )
                comp.append(
                    dict(
                        task=task,
                        cap=cap,
                        metric=metric,
                        candidate=candidate,
                        group=group,
                        rival=options[idx[0]],
                        score=vals[candidate][0] * 100,
                        best=best[0] * 100,
                        gain=gain[0],
                        lo=lo,
                        hi=hi,
                        adjlo=adjlo,
                        adjhi=adjhi,
                    )
                )
    save_json(ROOT / "owner.json", raw)
    save_csv(ROOT / "owner.csv", allrows)
    save_csv(ROOT / "owner-comparisons.csv", comp)


if __name__ == "__main__":
    run()
