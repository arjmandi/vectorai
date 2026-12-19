"""Reopen all blind reads, use the common evaluator and compare on passage clusters."""

import argparse
import hashlib

import numpy as np

from src.clover_grade import METRICS, TALLY, aggregate, summaries, verify
from src.data import RESULTS
from src.guten import check
from src.lilac import ANSWERS
from src.lilac_grade import evaluate
from src.myrtle_data import HOME
from src.myrtle_grade import METHODS, READERS, comparisons, transitions
from src.sumac_data import table
from src.tulip import digest, save
from src.velocity_store import check_seals

from .clover_grade import get
from .common import write


def votes():
    outcomes = []
    for mode in READERS:
        k = mode.upper()
        check_seals("MYRTLE-" + k + "-VIEWS")
        (r,) = table("myrtle_" + mode + "_views")
        f = HOME / (mode + "_test.npz")
        check(digest(f) == r["sha"])
        with np.load(f) as z:
            score = z["logits"]
        check(np.isfinite(score).all() and score.shape == (7240, 4, 3))
        check(hashlib.sha256(score.tobytes()).hexdigest() == r["raw"])
        outcomes.append(score.argmax(2))
    return np.stack(outcomes, axis=-1).astype("i")


def validate(raw, y, report):
    summary = summaries(METHODS, report, "test")
    for h in range(4):
        v = {k: [ANSWERS[i] for i in y[:, h, j]] for j, k in enumerate(READERS)}
        independent = evaluate(raw, "test", v)
        for j, k in enumerate(READERS):
            b = summary[j * 4 + h]
            z = [r for r in independent if r["method"] == k]
            for t in (*METRICS, *TALLY[:3], *TALLY[7:], "uncovered"):
                check(sum(r[t] for r in z) == b[t], t)


def output(name, rows, action):
    if action == "export":
        write("myrtle_" + name, rows)
    for a, b in zip(rows, table("myrtle_" + name), strict=True):
        check(set(a) == set(b))
        for k, v in a.items():
            check(
                str(v) == b[k]
                or (
                    isinstance(v, (float, np.floating))
                    and np.isclose(v, float(b[k]), rtol=1e-11, atol=1e-10)
                ),
                k,
            )


def run(action):
    check_seals(
        "MYRTLE-CHECK-PLAN",
        "MYRTLE-READ-CODE",
        "MYRTLE-GRADE-CODE",
        "CLOVER-GRADE-CODE",
        "CLOVER-GRADE-CORE",
        "CLOVER-CORE",
        "LILAC-GRADE-CODE",
    )
    if action != "export":
        check_seals("MYRTLE-GRADED")
    references = []
    for model in ("bluebell", "daisy"):
        check_seals(
            "CLOVER-" + model.upper() + "-COMPARISONS", "CLOVER-" + model.upper() + "-TEST-VOTES"
        )
        references.append(get(model, "test", "replay"))
    path = RESULTS / "myrtle_passages.npz"
    if action != "replay":
        from .lilac_inputs import dataset

        check_seals("LILAC-INPUTS", "LILAC-INPUT-CODE")
        y = votes()
        data = dataset("test")
        d = aggregate(data, y)
        validate(data, y, d)
        output("changes", transitions(data, y), action)
        check(action == "export" or path.exists())
        save(path, d)
    with np.load(path) as f:
        d = dict(f)
    verify(d)
    check(list(d["count"].sum(axis=0)[:4]) == [7240, 7240, 2057, 1402])
    check(len(d["count"]) == 700 and int(d["open"]) == 89)
    check(sum(len(ps) for ps, _ in references) == 458)
    output("summary", summaries(METHODS, d, "test"), action)
    rows = comparisons([(METHODS, d), *references])
    output("paired", rows, action)
    print("verified", action, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("export", "verify", "replay"))
    run(p.parse_args().action)
