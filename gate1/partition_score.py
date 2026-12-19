"""Static allocation follow-up and a finite resampling ceiling."""

import json

import numpy as np
from budget import cap_for
from common import OUTPUT, TASKS, save_csv, save_json, verify
from evaluate import SCORES, SEMANTIC_RIVALS, group_semantic, packed, predict
from fit import log_path, record_path
from grade import SEED, compare_methods, get, ratio, semantic_row, weights
from hidden import READER, trajectory_path
from interpreter import decode
from partition_fit import BANK
from separate import run
from stories import group_ids, parse, questions, text


def ceiling(data, w):
    miss = data["questions"] - data["correct"]
    groups = len(miss)
    e = int(np.sum(miss > 0))
    gains = (w[1:] @ miss) / (w[1:] @ data["questions"]) * 100
    return {
        "groups": groups,
        "error_groups": e,
        "errors": int(miss.sum()),
        "mass_without_error_group": float((1 - e / groups) ** groups),
        "observed_zero_gain_draws": int(np.sum(gains == 0)),
        "draws": len(gains),
        "perfect_lower_95": float(np.quantile(gains, 0.025)),
        "perfect_lower_adjusted": float(np.quantile(gains, 0.025 / 7)),
    }


def score():
    grades, charges, contrasts, ceilings = [], [], [], []
    decoder = np.load(READER)
    bank_info = json.loads((OUTPUT / "partition-shared.json").read_text())
    bank = get(verify(BANK, bank_info["sha256"]))
    for task in TASKS:
        cap = cap_for(task, 2)
        panel = f"task-{task}"
        name = panel + "-test"
        w = weights(np.zeros(200), SEED + task)
        x = np.load(trajectory_path(task, "test"))
        ids = group_ids(task, "test")
        truth = list(map(parse, text(task, "test")))
        qs = questions(task, "test")
        requests = [(q.question, q.prefix) for q in qs]
        methods = ["radix", "priority", "priority_local"] if task == 5 else ["radix"]
        for method in methods:
            item = json.loads(log_path(name, cap, method).read_text())
            wire = verify(record_path(name, cap, method), item["sha256"]).read_bytes()
            if method == "priority_local":
                z, pred, inputs = run(
                    wire,
                    "partition_local.py",
                    decoder=decoder,
                    requests=requests,
                    extra=("partition.py",),
                )
                assert "public.npz" not in inputs
                save_json(OUTPUT / "partition-local.json", item["components"])
            else:
                z, pred, inputs = run(
                    wire, "partition.py", decoder=decoder, requests=requests, public=bank
                )
            facts = decode(z, decoder)
            assert pred == predict(facts, qs)
            arr = group_semantic(z, x, ids, facts, truth, qs, pred)
            packed(SCORES / f"{panel}-{cap}-{method}.npz", **arr, inputs=json.dumps(inputs))
            charges.append(
                {k: item[k] for k in ("panel", "method", "cap", "used", "table_bytes", "sha256")}
            )
            ceilings.append({"task": task, "method": method, **ceiling(arr, w)})
        measurements = {"rrse": {}, "answers": {}, "strict": {}}
        for m in [*methods, "flow", *SEMANTIC_RIVALS]:
            data = get(SCORES / f"{panel}-{cap}-{m}.npz")
            measurements["rrse"][m] = ratio(w @ data["error"], w @ data["energy"])
            measurements["answers"][m] = (w @ data["correct"]) / (w @ data["questions"])
            measurements["strict"][m] = (w @ data["verified"]) / (w @ data["questions"])
            grades.append(semantic_row(task, cap, m, data))
        for metric, series in measurements.items():
            for method in methods:
                for rivals, ref in ((SEMANTIC_RIVALS, "previous"), (["flow"], "flow")):
                    contrasts.append(
                        compare_methods(
                            panel,
                            cap,
                            f"{metric}_{ref}",
                            series,
                            rivals,
                            False,
                            higher=metric != "rrse",
                            candidate=method,
                        )
                    )
    for label, rows in [
        ("scores", grades),
        ("bytes", charges),
        ("comparisons", contrasts),
        ("ceiling", ceilings),
    ]:
        save_csv(OUTPUT / f"partition-{label}.csv", rows)
    for row in grades:
        if row["method"] in ("radix", "priority", "priority_local"):
            print(
                *(row[k] for k in ("task", "method", "rrse_pct", "answers", "answer_and_support"))
            )
    print(ceilings[2])


if __name__ == "__main__":
    score()
