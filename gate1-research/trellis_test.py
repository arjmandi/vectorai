"""Paired against the prefix rule, on previously scored streams."""

import numpy as np
from factor_lab import ROOT, clock, heads, isolated
from memory_fit import fields, targets
from owner import train
from owner_code import encode as original
from owner_code import solve as prefix
from trellis import encode

from budget import cap_for
from common import digest, save_csv
from evaluate import group_semantic, predict
from grade import SEED, weights
from interpreter import decode
from machine import words
from stories import group_ids, parse, questions, text


def run():
    rows = []
    head, w = heads()
    for task in (9, 2, 5):
        cap = cap_for(task, 2)
        y = targets(task, "test")
        f = fields(y, head)
        qs = questions(task, "test")
        lines = text(task, "test")
        truth = list(map(parse, lines))
        groups = group_ids(task, "test")
        model = train(task, head)
        source = ROOT / "tmp" / f"owner{task}.npz"
        with np.load(source) as file:
            assert all(np.array_equal(file[k], v) for k, v in model.items())

        def grade(z, truth=truth, qs=qs, groups=groups, y=y):
            facts = decode(z, head)
            return group_semantic(z, y, groups, facts, truth, qs, predict(facts, qs))

        previous = prefix(original(f, model, "scan", cap)[0], model)
        old = grade(previous)
        W = weights(np.zeros(200), SEED + task)
        with isolated("trellis", source) as client:
            for profile in (0, 1):
                for method in ["scan"] if task == 9 else ["scan", "ode"]:
                    start = clock()
                    wire, meta = encode(y, fields(y, head), model, method, cap, profile)
                    sec = clock() - start
                    path = ROOT / "tmp" / f"{task}-{method}-{profile}.trellis"
                    path.write_bytes(wire)
                    assert len(wire) == cap
                    r = client.request(path.read_bytes())
                    z = r["z"]
                    if method == "scan":
                        direct = z
                        body = wire[32:]
                    else:
                        assert wire[32:] == body and np.array_equal(direct, z)
                    stats = grade(z)
                    row = dict(
                        task=task,
                        method=method,
                        objective=("meaning", "state")[profile],
                        cap=cap,
                        **meta,
                        strict=stats["verified"].sum(),
                        previous=old["verified"].sum(),
                        answers=stats["correct"].sum(),
                        facts=stats["fact_match"].sum(),
                        n=len(y),
                        clauses=int((r["slots"] == words.codes(lines, w)).all(1).sum()),
                        negative_correct=stats["negative_correct"].sum(),
                        negative=stats["negative"].sum(),
                        lost_denial=sum(
                            a.verb == "deny" and a != b
                            for a, b in zip(truth, decode(z, head), strict=True)
                        ),
                        fit_s=sec,
                        read_s=float(r["read_s"]),
                        reader_peak=int(r["reader_peak"]),
                        sha256=digest(path),
                    )
                    for metric in ["strict", "rrse"]:
                        if metric == "strict":
                            d = (
                                100
                                * (W @ (stats["verified"] - old["verified"]))
                                / (W @ stats["questions"])
                            )
                        else:
                            a, b = [
                                100 * np.sqrt((W @ t["error"]) / (W @ t["energy"]))
                                for t in (old, stats)
                            ]
                            row["rrse"] = b[0]
                            row["prior_rrse"] = a[0]
                            d = a - b
                        row[metric + "_gain"] = d[0]
                        (
                            row[metric + "_lo"],
                            row[metric + "_hi"],
                            row[metric + "_adj_lo"],
                            row[metric + "_adj_hi"],
                        ) = np.quantile(d[1:], [0.025, 0.975, 0.025 / 12, 1 - 0.025 / 12])
                    rows.append(row)
                    print(
                        task,
                        method,
                        profile,
                        row["strict"],
                        row["facts"],
                        round(row["rrse"], 3),
                        flush=True,
                    )
    save_csv(ROOT / "trellis.csv", rows)


if __name__ == "__main__":
    run()
