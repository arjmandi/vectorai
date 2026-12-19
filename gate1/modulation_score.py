"""Independent restoration and original-question tests for binary modulation."""

import argparse
import json

import numpy as np
import separate
from accuracy import compare
from budget import cap_for
from common import OUTPUT, TASKS, save_csv, save_json, verify
from evaluate import SCORES, SEMANTIC_RIVALS, group_semantic, packed, predict
from fit import log_path, record_path
from grade import SEED, compare_methods, get, ratio, semantic_row, weights
from hidden import READER, trajectory_path
from interpreter import decode
from modulated import KINDS, LOSSES, read, solve
from modulation_fit import method_name, model, models
from stories import group_ids, parse, questions, text

separate.RUNNER = "import encodings.cp437\n" + separate.RUNNER


def checked(panel, cap, method):
    item = json.loads(log_path(panel, cap, method).read_text())
    wire = verify(record_path(panel, cap, method), item["sha256"]).read_bytes()
    if len(wire) != cap or item["cap"] != cap or item["method"] != method or item["panel"] != panel:
        raise ValueError("Record metadata mismatch")
    return wire, item


def restored(panel, cap, decoder, qs, kind, obj, *, intervene):
    method = method_name(kind, obj)
    wire, _ = checked(panel, cap, method)
    n, k, lname, c = read(wire)
    if (k, lname) != (kind, obj):
        raise ValueError("Wrong shared template")
    field = model(k, lname, "reader")
    requests = [(q.question, q.prefix) for q in qs]
    z, pred, inputs = separate.run(
        wire, "modulated.py", decoder=decoder, requests=requests, public=field
    )
    if len(z) != n or pred != predict(decode(z, decoder), qs):
        raise ArithmeticError("Independent restoration differs")
    values = {method: (z, pred)}
    if kind == "dynamic":
        ref = solve(wire, reference=True, **field)[0]
        ref_pred = predict(decode(ref, decoder), qs)
        audit = compare(z, ref)
        audit.update(
            {
                "panel": panel,
                "method": method,
                "rows": len(z),
                "changed_answers": sum(
                    a.answer != b.answer for a, b in zip(pred, ref_pred, strict=True)
                ),
                "active_signs": int(np.count_nonzero(c)),
            }
        )
        save_json(SCORES / f"check-{panel}-{method}.json", audit)
        values[method + "_reference"] = (ref, ref_pred)
    if intervene:
        for alt in ("shuffle", "remove"):
            z0 = solve(wire, intervention=alt, **field)[0]
            values[f"{method}_{alt}"] = (z0, predict(decode(z0, decoder), qs))
    return values, inputs


def semantic(task, kinds):
    panel = f"task-{task}-test"
    cap = cap_for(task, 2)
    decoder = np.load(READER)
    qs = questions(task, "test")
    truth = list(map(parse, text(task, "test")))
    target = np.load(trajectory_path(task, "test"))
    ids = group_ids(task, "test")
    for kind in kinds:
        for obj in LOSSES:
            outcomes, inputs = restored(panel, cap, decoder, qs, kind, obj, intervene=True)
            for m, (z, pred) in outcomes.items():
                data = group_semantic(z, target, ids, decode(z, decoder), truth, qs, pred)
                packed(SCORES / f"task-{task}-{cap}-{m}.npz", **data, inputs=json.dumps(inputs))
            print("restored", task, kind, obj, flush=True)


def control_methods(task):
    return [
        *SEMANTIC_RIVALS,
        "radix",
        *(["priority", "priority_local"] if task == 5 else []),
        *(method_name("static", o) for o in LOSSES),
    ]


def values_for(task):
    methods = ["flow", *control_methods(task)]
    for obj in LOSSES:
        dyn = method_name("dynamic", obj)
        methods.extend([dyn, dyn + "_reference"])
        for k in KINDS:
            methods.extend([method_name(k, obj) + "_" + alt for alt in ("remove", "shuffle")])
    return methods


def summary():
    rows, comparisons, checks, files = [], [], [], []
    for task in TASKS:
        cap = cap_for(task, 2)
        w = weights(np.zeros(200), SEED + task)
        scores = {"rrse": {}, "answers": {}, "support": {}, "facts": {}}
        for m in values_for(task):
            y = get(SCORES / f"task-{task}-{cap}-{m}.npz")
            scores["rrse"][m] = ratio(w @ y["error"], w @ y["energy"])
            scores["answers"][m] = (w @ y["correct"]) / (w @ y["questions"])
            scores["support"][m] = (w @ y["verified"]) / (w @ y["questions"])
            scores["facts"][m] = (w @ y["fact_match"]) / (w @ y["statements"])
            rows.append(semantic_row(task, cap, m, y))
        for obj in LOSSES:
            dyn = method_name("dynamic", obj)
            rivals = {
                "same_loss": [method_name("static", obj)],
                "strongest": control_methods(task),
                "original": ["flow"],
                "shuffled": [dyn + "_shuffle"],
            }
            for label, controls in rivals.items():
                for metric, data in scores.items():
                    comparisons.append(
                        compare_methods(
                            f"task-{task}",
                            cap,
                            f"{metric}_{label}",
                            data,
                            controls,
                            False,
                            higher=metric != "rrse",
                            candidate=dyn,
                        )
                    )
    panels = [(f"task-{t}-test", cap_for(t, 2)) for t in TASKS]
    cap = json.loads((OUTPUT / "paired-inputs.json").read_text())["cap"]
    panels += [(f"paired-{i}", cap) for i in range(2)]
    for panel, cap in panels:
        for k, obj, m in models():
            info = json.loads((OUTPUT / f"mod-{k}-{obj}.json").read_text())
            wire, item = checked(panel, cap, m)
            n, _, _, c = read(wire)
            files.append(
                {
                    **item,
                    "statements": n,
                    "active": int(np.count_nonzero(c)),
                    "shared_reader": info["reader"]["bytes"],
                    "shared_writer": info["writer"]["bytes"],
                }
            )
            if k == "dynamic":
                checks.append(json.loads((SCORES / f"check-{panel}-{m}.json").read_text()))
    for name, data in (
        ("scores", rows),
        ("comparisons", comparisons),
        ("audit", checks),
        ("records", files),
    ):
        save_csv(OUTPUT / f"modulation-{name}.csv", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", type=int, choices=TASKS, nargs="*", default=TASKS)
    p.add_argument("--kinds", nargs="*", choices=KINDS, default=KINDS)
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    for t in args.tasks:
        semantic(t, args.kinds)
    if args.report:
        summary()
