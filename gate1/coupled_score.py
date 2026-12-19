"""Score the two exploratory graph variants with the original grouping and caps."""

import argparse
import json

import numpy as np
from accuracy import compare
from budget import cap_for
from common import BOOKS, OUTPUT, TASKS, save_csv, save_json, verify
from coupled import TAG, solve, unwrap
from evaluate import (
    NOVEL_RIVALS,
    SCORES,
    SEMANTIC_RIVALS,
    group_semantic,
    grouped_ssq,
    packed,
    paired_ssq,
    predict,
)
from fit import log_path, record_path
from grade import SEED, compare_methods, get, ratio, semantic_row, weights
from hidden import READER, trajectory_path
from interpreter import decode
from novels import evaluation, targets
from separate import run
from stories import group_ids, parse, questions, text


def graph_wire(name, cap, method):
    item = json.loads(log_path(name, cap, method).read_text())
    wire = verify(record_path(name, cap, method), item["sha256"]).read_bytes()
    assert len(wire) == cap and unwrap(wire)[0] == method
    return wire


def graph_attention(mode):
    cap = 32768
    q, starts, _ = evaluation()
    residual, reference, inputs = [], [], []
    for b in BOOKS:
        panel = f"novel-{b}"
        wire = graph_wire(panel, cap, mode)
        z, pred, declared = run(wire, "coupled.py", q=q)
        assert not pred
        ref = np.concatenate(
            [solve(wire, q[j : j + 384], reference=True) for j in range(0, len(q), 384)]
        )
        info = compare(z, ref)
        info.update({"panel": panel, "method": mode, "rows": len(z), "changes": 0})
        save_json(SCORES / f"check-{panel}-{mode}.json", info)
        residual.append(z - targets(b, "test"))
        reference.append(ref - targets(b, "test"))
        inputs.append(declared)
        print("restored", mode, b, flush=True)
    for method, items in ((mode, residual), (f"{mode}_ref", reference)):
        packed(
            SCORES / f"novel-{cap}-{method}.npz",
            error=np.stack([grouped_ssq(r, starts) for r in items]),
            differences=paired_ssq(items, starts),
            inputs=json.dumps(inputs),
        )


def graph_semantic(task, mode):
    cap = cap_for(task, 2)
    name = f"task-{task}-test"
    wire = graph_wire(name, cap, mode)
    decoder = np.load(READER)
    qs = questions(task, "test")
    truth = list(map(parse, text(task, "test")))
    target = np.load(trajectory_path(task, "test"))
    ids = group_ids(task, "test")
    z, answers, inputs = run(
        wire, "coupled.py", decoder=decoder, requests=[(q.question, q.prefix) for q in qs]
    )
    ref = solve(wire, reference=True)[0]
    info = compare(z, ref)
    ref_answers = predict(decode(ref, decoder), qs)
    info.update(
        {
            "panel": name,
            "method": mode,
            "rows": len(z),
            "changes": sum(a.answer != b.answer for a, b in zip(answers, ref_answers, strict=True)),
        }
    )
    save_json(SCORES / f"check-{name}-{mode}.json", info)
    for method, states, pred in ((mode, z, answers), (f"{mode}_ref", ref, ref_answers)):
        facts = decode(states, decoder)
        assert pred == predict(facts, qs)
        arr = group_semantic(states, target, ids, facts, truth, qs, pred)
        packed(SCORES / f"task-{task}-{cap}-{method}.npz", **arr, inputs=json.dumps(inputs))
    print("restored", mode, task, flush=True)


def report():
    models = ["flow", "global", "independent", "global_ref", "independent_ref"]
    y = get(SCORES / "novel-32768-target.npz")
    w = weights(y["strata"], SEED)
    denominator = w @ y["energy"].sum(axis=0)
    natural, meaning, compare_rows = [], [], []
    audit, records = [], []

    def contrasts(panel, cap, metric, series, rivals, higher):
        for m in ("flow", "independent", "global"):
            controls = [("static", rivals)]
            if m != "independent":
                controls.append(("independent", ["independent"]))
            if m == "global":
                controls.append(("local", ["flow"]))
            for label, names in controls:
                compare_rows.append(
                    compare_methods(
                        panel,
                        cap,
                        metric + "_" + label,
                        series,
                        names,
                        False,
                        higher=higher,
                        candidate=m,
                    )
                )

    scores = {}
    for m in [*models, *NOVEL_RIVALS]:
        res = get(SCORES / f"novel-32768-{m}.npz")
        scores[m] = ratio(w @ res["error"].sum(axis=0), denominator)
        natural.append(
            {
                "method": m,
                "rrse_pct": scores[m][0] * 100,
                "difference_pct": ratio(res["differences"].sum(), y["differences"].sum()) * 100,
            }
        )
    contrasts("novels", 32768, "rrse", scores, NOVEL_RIVALS, False)
    for t in TASKS:
        cap = cap_for(t, 2)
        w = weights(np.zeros(200), SEED + t)
        err, acc, verified = {}, {}, {}
        for m in [*models, *SEMANTIC_RIVALS]:
            res = get(SCORES / f"task-{t}-{cap}-{m}.npz")
            err[m] = ratio(w @ res["error"], w @ res["energy"])
            acc[m] = (w @ res["correct"]) / (w @ res["questions"])
            verified[m] = (w @ res["verified"]) / (w @ res["questions"])
            meaning.append(semantic_row(t, cap, m, res))
        for metric, series, higher in (
            ("rrse", err, False),
            ("answer", acc, True),
            ("verified", verified, True),
        ):
            contrasts(f"task-{t}", cap, metric, series, SEMANTIC_RIVALS, higher)
    panels = [(f"novel-{b}", 32768) for b in BOOKS] + [
        (f"task-{t}-test", cap_for(t, 2)) for t in TASKS
    ]
    for name, cap in panels:
        for mode in TAG:
            audit.append(json.loads((SCORES / f"check-{name}-{mode}.json").read_text()))
            item = json.loads(log_path(name, cap, mode).read_text())
            records.append(
                {
                    **{
                        k: item[k]
                        for k in ("panel", "cap", "method", "used", "sha256", "writer_rrse")
                    },
                    "bits": item["schema"]["bits"],
                    "width": item["schema"]["m"],
                }
            )
    for key, rows in (
        ("attention", natural),
        ("semantics", meaning),
        ("comparisons", compare_rows),
        ("audit", audit),
        ("records", records),
    ):
        save_csv(OUTPUT / f"coupling-{key}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--modes", nargs="*", choices=tuple(TAG), default=tuple(TAG))
    p.add_argument("--skip-attention", action="store_true")
    p.add_argument("--tasks", type=int, choices=TASKS, nargs="*", default=TASKS)
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    for mode in a.modes:
        if not a.skip_attention:
            graph_attention(mode)
        for t in a.tasks:
            graph_semantic(t, mode)
    if a.report:
        report()
