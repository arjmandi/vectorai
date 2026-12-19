"""An explicitly more expensive front end for the same shared-word contract."""

import argparse
import json
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor

from src.arrival import conditional, decode, features, prefix, prefix_targets
from src.data import OUT
from src.fragment_rank import marks
from src.reading_budget import log_wait

from . import allot_eval as audit
from . import allot_select as grid
from .allot_fit import LAWS, SEED
from .allot_repair import contracts
from .common import write
from .fragment_fit import prediction, rows
from .hop_data import titles
from .race_data import HOME, Volume, gold
from .race_panel import Panel, display, reference, summarize

POLICY = OUT / "allotment-both.json"
SPEC = "full_both"


def weight(law, k):
    return HOME / f"arrival-both-{law}-{k}.cbm"


def result(j):
    return HOME / f"arrival-both-{j}.npz"


def input_data(d):
    prior = np.load(prediction(SPEC, d.j))
    cost = d.words[d.ids]
    order = prefix(prior, cost)
    x = features(prior, cost, order, rows(d.j, SPEC))
    return x, order


def supervised(j):
    if j not in titles("train"):
        raise ValueError("Wrong set")
    d = Volume(j)
    x, order = input_data(d)
    loc, hit, need = marks(gold(j), d.ids)
    u = np.take_along_axis(hit, order[loc], 1)
    f = u.cumsum(1) / need[:, None]
    return x[loc], np.stack([f == 1, f], axis=2)


def train():
    start = time.perf_counter()
    x, y = (np.concatenate(v) for v in zip(*(supervised(j) for j in titles("train")), strict=True))
    t = time.perf_counter()
    logs = []
    m, n, p = x.shape
    print(m, n, p, round(t - start, 3), flush=True)
    for name in LAWS:
        u, w = conditional(y)
        if name == "cdf":
            u = y
            w = np.broadcast_to((1 + np.arange(n)) ** -0.5, (m, n)).copy()[:, :, None].repeat(2, 2)
        if name == "gain":
            u, w = np.diff(y, axis=1, prepend=0.0), np.ones_like(y)
        for k in (0, 1):
            t0 = time.perf_counter()
            sel = w[:, :, k] > 0
            net = (CatBoostRegressor if name == "cdf" else CatBoostClassifier)(
                iterations=210,
                depth=6,
                border_count=80,
                learning_rate=0.075,
                random_seed=SEED,
                verbose=False,
                allow_writing_files=False,
                thread_count=2,
                loss_function="RMSE" if name == "cdf" else "CrossEntropy",
            )
            net.fit(x[sel], u[:, :, k][sel], sample_weight=w[:, :, k][sel])
            net.save_model(str(weight(name, k)))
            logs.append(
                dict(
                    law=name,
                    target=k,
                    requests=m,
                    examples=sel.sum(),
                    columns=p,
                    prepare=t - start,
                    train=time.perf_counter() - t0,
                    bytes=weight(name, k).stat().st_size,
                )
            )
            write("allot_both_fit", logs)
            print(name, k, logs[-1], flush=True)


def apply(part):
    bank = {
        (law, k): (CatBoostRegressor if law == "cdf" else CatBoostClassifier)().load_model(
            str(weight(law, k))
        )
        for law in LAWS
        for k in (0, 1)
    }
    log = []
    for j in titles(part):
        d = Volume(j)
        start = time.perf_counter()
        x, order = input_data(d)
        setup = time.perf_counter() - start
        raw = {}
        for law in LAWS:
            start = time.perf_counter()
            answer = []
            for k in (0, 1):
                y = bank[law, k].predict(
                    x.reshape(-1, x.shape[-1]),
                    prediction_type="RawFormulaVal" if law == "cdf" else "Probability",
                    thread_count=1,
                )
                answer.append((y if y.ndim == 1 else y[:, -1]).reshape(order.shape))
            raw[law] = decode(np.stack(answer, 2), law)
            log.append(
                dict(book=j, n=len(x), method=law, setup=setup, seconds=time.perf_counter() - start)
            )
        np.savez(result(j), order=order, **raw)
        write("allot_both_prediction_" + part, log)
        print(j, len(x), flush=True)


class Informed(grid.Session):
    def __init__(self, j):
        self.d = d = Panel(j)
        d.prior = np.load(prediction(SPEC, j))
        with np.load(result(j)) as v:
            self.data = {law: v[law] for law in LAWS}
            self.order = v["order"]
        self.data["blend"] = (self.data["hazard"] + self.data["gain"]) * 0.5
        assert np.array_equal(self.order, prefix(d.prior, d.cost))
        self.cost = np.take_along_axis(d.cost, self.order, 1)
        self.n = len(self.cost)
        self.supply = self.cost.cumsum(1)
        self.actual = prefix_targets(np.take_along_axis(d.hit, self.order, 1), d.required)


def select():
    values = []
    for j in titles("val"):
        s = Informed(j)
        for name in grid.MODELS:
            for share in [0.0, 0.5, 1.0] if name in s.data else [0.0]:
                for kind in grid.SCHEDULES:
                    setting = dict(plan=kind, source=name, share=share)
                    values.append(dict(**setting, book=j, **grid.score(s, s.policy(setting))))
    keys = ["plan", "source", "share"]
    agg = (
        pd.DataFrame(values)
        .groupby(keys, as_index=False)[
            ["complete", "fraction", "reward", "at1024", "frac1024", "words", "empty"]
        ]
        .mean()
    )
    agg = agg.sort_values(
        ["reward", "complete", "empty", *keys], ascending=[False, False, True, True, True, True]
    )
    write("allot_both_validation", agg.to_dict("records"))

    def best(plans):
        return agg[agg.plan.isin(plans)][keys].to_dict("records")[0]

    choice = {
        "selected": best(grid.SCHEDULES),
        "direct": best(grid.DIRECT),
        "pooled": best(grid.SCHEDULES[:3]),
    }
    POLICY.write_text(json.dumps(choice, sort_keys=True, indent=2) + "\n")
    print(choice, flush=True)
    print(agg.drop_duplicates("plan").round(5).to_string(index=False), flush=True)


def contrasts(mode, sub, cap):
    for name in ("both_selected", "both_mandatory", "both_pooled"):
        for control in (
            "both_direct",
            "both_selected",
            "both_pool_same",
            "both_density",
            "both_prefix",
            "both_uniform_extra",
            "both_limited",
            "both_upper",
            "selected",
            "direct",
            "mandatory",
            "limited",
            "calibrated",
            "prior",
            "reviewed",
            "reviewed_blend",
            "quarter",
            "both_fixed",
        ):
            yield name, control


def run(part):
    locked = json.loads(POLICY.read_bytes())
    proof = []
    all_rows = []
    bills = []
    for j in titles(part):
        s = Informed(j)
        for m, c in locked.items():
            row, work = audit.score(s, ("both_" + m, 32, 4096, True, s.policy(c)))
            all_rows.extend(row)
            bills.extend(work)
        for name, kind in [("pool_same", "pooled"), ("density", "density"), ("next", "next")]:
            p = {**locked["selected"], "plan": kind}
            row, work = audit.score(s, ("both_" + name, 32, 4096, True, s.policy(p)))
            all_rows.extend(row)
            bills.extend(work)
        upper = grid.serve(s.cost, s.gain("oracle", 0.5), "fresh")
        base = (s.supply[:, :, None] <= np.array(grid.CAPS)).sum(1)
        for m, d in [("prefix", base), ("upper", upper)]:
            row, work = audit.score(s, ("both_" + m, 32, 4096, m != "upper", d))
            all_rows.extend(row)
            bills.extend(work)
        # A compulsory opening was defined for the patience-zero pooled plan.
        p = {**locked["pooled"], "plan": "pooled"}
        for changed, data in contracts(s, p, proof):
            row, work = audit.score(changed, ("both_" + data[0], *data[1:]))
            all_rows.extend(row)
            bills.extend(work)
        show = grid.prefix(s.d.prior, s.d.cost, 512)
        assert np.array_equal(show[:, :64], s.order)
        score = s.d.prior.astype("d") - log_wait(s.d.cost, 1024.0)
        a = list(s.d.grade(display(score, s.d.cost, "nested"), "nested", "both_fixed"))
        all_rows.extend({**r, "mode": "batch"} for r in a)
        print(j, len(all_rows), flush=True)
    tag = "allot_both_" + part
    write(tag + "_proof", proof)
    write(tag + "_work", bills)
    others = [
        reference(part, "allot", ["selected", "direct"]),
        reference(part, "allot_repair", ["mandatory", "limited"]),
        *audit.controls(part),
    ]
    res = summarize(all_rows, tag, contrasts, others)
    print(
        res[(res.subset == "primary") & (res.cap == 0)]
        .sort_values("reward", ascending=False)
        .round(5)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("task", choices=["fit", "val", "select", "test", "read-val"])
    cmd = arg.parse_args().task
    if cmd == "fit":
        train()
    elif cmd == "select":
        select()
    elif cmd == "read-val":
        run("val")
    else:
        apply(cmd)
        if cmd == "test":
            run(cmd)
