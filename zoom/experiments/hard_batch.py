"""Question-only allocation, annotation-free batch plans and realized cost audits."""

import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd

from src.allowance import OPTIONS, SCALE, choose, gains, units
from src.data import OUT, RESULTS, squad

from .action_data import METRICS
from .action_eval import read
from .action_fit import HEADS, Model, inputs
from .common import bootstrap, hull, write

CAPS = (32, 48, 64, 80, 96, 112, 128, 144, 160, 192, 224, 256)
WEIGHTS = (0, 0.125, 0.25, 0.5, 1.0)
PRIMARY = 96
BLOCK = 128
CHOICE = OUT / "hard_batch.json"


def groups(panel, split, block=BLOCK):
    records = squad(split)
    key = [hashlib.sha256(records.ids[j].encode()).digest() for j in panel["rows"]]
    seq = np.argsort(key, kind="stable")
    return [seq[i : i + block] for i in range(0, len(seq), block)]


def route(blocks, cost, value, cap, mode="core", collect=False):
    selected = np.full(len(value), -1)
    timing = []
    for idx, batch in enumerate(blocks):
        v, c = value[batch], cost[batch]
        budget = cap * len(batch)
        before = time.perf_counter_ns()
        item = choose(v, c, budget, mode)
        nanos = time.perf_counter_ns() - before
        assert item.spent <= budget
        selected[batch] = item.actions
        if collect:
            timing.append(
                dict(
                    cap=cap,
                    mode=mode,
                    batch=idx,
                    queries=len(batch),
                    budget=budget,
                    tokens=item.spent,
                    nodes=item.active,
                    options=item.candidates,
                    residual=item.residual,
                    gain=item.gain,
                    rounded=item.rounded,
                    upper=item.upper / item.den,
                    price=item.num / item.den,
                    transitions=item.transitions,
                    ns=nanos,
                )
            )
    assert (selected >= 0).all()
    return selected, timing


def conventional(blocks, cost, rank, option, cap):
    """One common verifier family, direct ranking of questions that deserve a check."""
    ids = np.zeros(len(cost), int)
    for batch in blocks:
        left = cap * len(batch)
        for i in batch[np.argsort(-rank[batch], kind="stable")]:
            amount = cost[i, option]
            if amount <= left:
                ids[i] = option
                left -= amount
    return ids


def observe(metrics, late, blocks, cap, ids):
    selection = metrics[np.arange(len(ids)), ids]
    work = selection[:, 5]
    excess = np.array([work[p].sum() - cap * len(p) for p in blocks])
    assert excess.max() <= 0
    return dict(
        n=len(ids),
        cap=cap,
        **dict(zip(METRICS, selection.mean(0), strict=True)),
        max_excess=excess.max(),
        mean_left=-excess.sum() / len(ids),
        skips=(ids == 0).mean(),
        p95=np.quantile(work, 0.95),
        late_n=late.sum(),
        late_hit=selection[late, 2].mean(),
    )


def facts(panel):
    x, fees, _, conf, _, _ = inputs(panel, "single")
    cost = units(fees)
    truth = panel["values"][:, OPTIONS]
    assert np.array_equal(cost, truth[:, :, 5])
    return truth, cost, conf


def forecasts(panel):
    out = {}
    for head in HEADS:
        features, fees, *_ = inputs(panel, head)
        out[head] = Model(head).predict(features, fees)
    return out


def select():
    split = "check"
    panel = read(split)
    blocks = groups(panel, split)
    estimates = forecasts(panel)
    truth, cost, conf = facts(panel)
    choices = {}
    summary = []
    for cap in CAPS:
        items = {}
        for head in HEADS:
            for w in WEIGHTS:
                ids, _ = route(blocks, cost, gains(estimates[head], w), cap)
                items.setdefault(head, []).append((w, ids))
        for option in range(1, len(OPTIONS)):
            for kind, rank in [
                ("conf", -conf),
                ("ratio", -conf / cost[:, option]),
                ("random", np.zeros(len(conf))),
            ]:
                ids = conventional(blocks, cost, rank, option, cap)
                items.setdefault(kind, []).append((option, ids))
        choices[cap] = {}
        for family, options in items.items():
            ranks = []
            for setting, ids in options:
                row = observe(truth, panel["late"], blocks, cap, ids)
                summary.append(dict(family=family, setting=setting, **row))
                ranks.append((row["f1"] + 0.25 * row["hit"], row["f1"], -row["tokens"], setting))
            choices[cap][family] = max(ranks)[-1]
    write("hard_batch_select", summary)
    CHOICE.write_text(json.dumps(choices, indent=2) + "\n")
    print(PRIMARY, choices[PRIMARY], flush=True)


def evaluate(split):
    panel = read(split)
    blocks = groups(panel, split)
    estimates = forecasts(panel)
    truth, cost, conf = facts(panel)
    plan = json.loads(CHOICE.read_text())
    means = truth.mean(0)
    late = panel["late"]
    fixed = panel["values"][:, -1]
    summary, stats = [], []
    static, checks = [], []
    rng = np.random.default_rng(9525)
    for cap in CAPS:
        settings = plan[str(cap)]
        ids = {}
        for head in HEADS:
            v = gains(estimates[head], settings[head])
            # Allocate an equal per-request quota, leaving unspent work idle.
            ids[head + "_uniform"] = np.where(cost <= cap, v, -(10**15)).argmax(1)
            for mode in rng.permutation(
                ["core", "round", "full"] if head == "single" else ["core", "round"]
            ):
                use, timing = route(blocks, cost, v, cap, mode, collect=True)
                name = head if mode == "core" else head + "_" + mode
                ids[name] = use
                if head == "single":
                    stats.extend(timing)
            if head == "single":
                assert np.array_equal(ids[head], ids[head + "_full"])
        for key in ["conf", "ratio", "random"]:
            option = settings[key]
            rank = {"conf": -conf, "ratio": -conf / cost[:, option], "random": np.zeros(len(conf))}[
                key
            ]
            ids[key] = conventional(blocks, cost, rank, option, cap)
        outcomes = {}
        for name, selected in ids.items():
            if name == "single_full":
                continue
            row = observe(truth, late, blocks, cap, selected)
            summary.append(dict(method=name, **row))
            outcomes[name] = truth[np.arange(len(selected)), selected]
        for main in HEADS:
            a = outcomes[main]
            budget = a[:, 5].mean()
            best, i, j, p = hull(means[:, 5], means[:, 1], budget)
            other = p * truth[:, i] + (1 - p) * truth[:, j]
            assert abs(best - other[:, 1].mean()) < 1e-8 and other[:, 5].mean() <= budget + 1e-8
            static.append(
                dict(
                    method=main,
                    cap=cap,
                    budget=budget,
                    f1=a[:, 1].mean(),
                    static=best,
                    gain=a[:, 1].mean() - best,
                    left=OPTIONS[i],
                    right=OPTIONS[j],
                    prob=p,
                    static_hit=other[:, 2].mean(),
                    static_late=other[late, 2].mean(),
                )
            )
            alternatives = dict(**outcomes, fixed8=fixed, static=other)
            for rival, b in alternatives.items():
                if rival == main or (
                    cap != PRIMARY and rival not in ("static", "fixed8", "conf", "ratio")
                ):
                    continue
                for field in ("f1", "hit", "late_hit", "tokens", "reads"):
                    if cap != PRIMARY and field != "f1":
                        continue
                    idx = METRICS.index(field.removeprefix("late_"))
                    selected = late if field == "late_hit" else np.ones(len(a), bool)
                    diff = a[selected, idx] - b[selected, idx]
                    v, lo, hi = bootstrap(diff, panel["group"][selected], n=3000)
                    checks.append(
                        dict(
                            cap=cap,
                            method=main,
                            control=rival,
                            field=field,
                            n=len(diff),
                            difference=v,
                            lo=lo,
                            hi=hi,
                        )
                    )
    tag = "hard_batch_" + split
    write(tag, summary)
    write(tag + "_controls", static)
    write(tag + "_diff", checks)
    z = pd.DataFrame(stats)
    matched = (
        z.groupby(["cap", "mode"])
        .agg(
            batches=("batch", "size"),
            n=("queries", "sum"),
            seconds=("ns", "sum"),
            nodes=("nodes", "mean"),
            transitions=("transitions", "sum"),
            tokens=("tokens", "mean"),
            gain=("gain", "sum"),
            bound=("upper", "sum"),
            rounded=("rounded", "sum"),
            max_residual=("residual", "max"),
        )
        .reset_index()
    )
    matched["seconds"] /= 1e9
    matched["gap"] = (matched.bound - matched.gain) / SCALE / matched.n
    matched["loss"] = (matched.gain - matched.rounded) / SCALE / matched.n
    matched.to_csv(RESULTS / (tag + "_cost.csv"), index=False)
    print(
        split,
        pd.DataFrame(summary)
        .query("cap==96")[["method", "f1", "hit", "reads", "tokens", "skips", "late_hit"]]
        .round(5)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("select", "test", "adv", "check")
        if job == "select":
            select()
        else:
            evaluate(job)
