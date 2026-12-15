"""What caused the gain of the second forecast under a hard shared budget?"""

import json
import sys
import time

import numpy as np
from catboost import CatBoostRegressor

from src.allowance import gains
from src.data import OUT

from .action_data import CACHE
from .action_eval import read
from .action_fit import Model, axes, inputs
from .aperture_eval import HOME
from .common import bootstrap, write
from .hard_batch import CAPS, CHOICE, PRIMARY, WEIGHTS, facts, groups, observe, route

HEADS = ("dflow", "donce", "dlocal", "qflow", "qonce", "qlocal")
SAVED = OUT / "second_weight.json"


def model_file(head):
    return CACHE / f"evaluate-{head}.cbm"


def attach(panel, part, head):
    with np.load(HOME / f"{part}_{head}_anchors.npz") as f:
        ids = f["ids"][panel["rows"]]
        extra = f["raw"][panel["rows"]]
    with np.load(HOME / f"{part}_main_anchors.npz") as f:
        assert np.array_equal(ids, f["ids"][panel["rows"]])
    if head == "dflow":
        assert np.array_equal(extra, panel["extra"])
    return inputs(dict(panel, extra=extra), "double")


def fit():
    from src.action_cost import changes

    data = read("tune")
    with np.load(axes("double")) as f:
        mean, basis = f["offset"], f["basis"]
    stats = []
    for head in HEADS:
        x, cost, *_ = attach(data, "tune", head)
        y = (changes(data["values"][:, :-1], cost) - mean) @ basis.T
        start = time.perf_counter()
        model = CatBoostRegressor(
            loss_function="MultiRMSE",
            iterations=185,
            depth=5,
            learning_rate=0.064,
            l2_leaf_reg=10,
            thread_count=2,
            verbose=False,
            random_seed=7771,
            allow_writing_files=False,
            border_count=64,
        )
        model.fit(x, y)
        model.save_model(str(model_file(head)))
        if head == "dflow":
            duplicate = Model("double")
            assert np.array_equal(model.predict(x), duplicate.model.predict(x))
        stats.append(
            dict(
                head=head,
                split="tune",
                n=len(x),
                cols=x.shape[-1],
                time=time.perf_counter() - start,
            )
        )
        print(stats[-1], flush=True)
    write("second_fit", stats)


def which(head):
    if head == "single":
        return Model("single")
    m = Model("double")
    m.model = CatBoostRegressor().load_model(str(model_file(head)))
    return m


def forecast(table, split):
    result = {}
    for head in (*HEADS, "single"):
        x, bill, *_ = attach(table, split, head) if head != "single" else inputs(table, "single")
        result[head] = which(head).predict(x, bill)
    return result


def select():
    cfg = {}
    rows = []
    table = read("check")
    queue = groups(table, "check")
    truth, cost, _ = facts(table)
    for head, pred in forecast(table, "check").items():
        cfg[head] = {}
        for cap in CAPS:
            selection = []
            for w in WEIGHTS:
                ids, _ = route(queue, cost, gains(pred, w), cap)
                row = observe(truth, table["late"], queue, cap, ids)
                rows.append(dict(head=head, w=w, **row))
                selection.append((row["f1"] + 0.25 * row["hit"], row["f1"], -row["tokens"], w))
            cfg[head][cap] = max(selection)[-1]
    prior = json.loads(CHOICE.read_text())
    for k in CAPS:
        assert cfg["dflow"][k] == prior[str(k)]["double"]
        assert cfg["single"][k] == prior[str(k)]["single"]
    write("second_select", rows)
    SAVED.write_text(json.dumps(cfg, indent=2) + "\n")


def assess(split):
    panel = read(split)
    y, cost, _ = facts(panel)
    queue = groups(panel, split)
    estimates = forecast(panel, split)
    chosen = json.loads(SAVED.read_text())
    out = []
    stats = []
    for cap in CAPS:
        for mode in ("common", "separate"):
            outputs = {}
            for name, pred in estimates.items():
                weight = chosen["dflow" if mode == "common" else name][str(cap)]
                ids, _ = route(queue, cost, gains(pred, weight), cap)
                result = observe(y, panel["late"], queue, cap, ids)
                outputs[name] = y[np.arange(len(ids)), ids]
                out.append(dict(head=name, mode=mode, weight=weight, **result))
                if cap == PRIMARY:
                    print(
                        split,
                        mode,
                        name,
                        weight,
                        round(result["f1"], 5),
                        round(result["hit"], 5),
                        flush=True,
                    )
            for main in ("dflow", "qflow"):
                for control in (
                    main[0] + "once",
                    main[0] + "local",
                    "single",
                    "qflow" if main == "dflow" else "dflow",
                ):
                    a, b = outputs[main], outputs[control]
                    for field, i in (("f1", 1), ("hit", 2), ("late_hit", 2), ("tokens", 5)):
                        flag = panel["late"] if field == "late_hit" else np.ones(len(a), bool)
                        delta = a[flag, i] - b[flag, i]
                        val, lo, hi = bootstrap(delta, panel["group"][flag], n=3000)
                        stats.append(
                            dict(
                                cap=cap,
                                mode=mode,
                                head=main,
                                control=control,
                                field=field,
                                n=len(delta),
                                diff=val,
                                lo=lo,
                                hi=hi,
                                wins=int((delta > 0).sum()),
                                losses=int((delta < 0).sum()),
                            )
                        )
    write("second_" + split, out)
    write("second_" + split + "_diff", stats)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("fit", "select", "check", "test", "adv")
        if job == "fit":
            fit()
        elif job == "select":
            select()
        else:
            assess(job)
