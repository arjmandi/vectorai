"""Stop a two-window verification workload as soon as its full verdict is forced."""

import json
import sys
from itertools import product

import numpy as np
from catboost import CatBoostClassifier
from scipy.special import softmax

from src.data import OUT
from src.review import cheap, hindsight, inspect

from .common import write
from .consistency_fit import data, evaluate, target
from .nli_score import arrays, controls, report
from .nli_setup import HOME

POLICY = OUT / "nli_budget.json"
LEVELS = (0.001, 0.003, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8)
FRACTIONS = (
    0.0,
    0.02,
    0.05,
    0.1,
    0.15,
    0.2,
    0.25,
    0.3,
    0.35,
    0.4,
    0.45,
    0.5,
    0.55,
    0.6,
    0.65,
    0.7,
    0.75,
    0.8,
    0.85,
    0.9,
    0.92,
    0.95,
    0.98,
    1.0,
)
MODES = ("original", "risk", "pass", "overlap", "adaptive")


def thresholds(lengths, fraction, count):
    return np.minimum(lengths, np.maximum(count, np.ceil(lengths * fraction).astype(int)))


def read(split):
    pos, length, meta, logits = arrays(split)
    d = data(split.removesuffix("_wrong"), split.endswith("_wrong"))
    lang = d["lang"] == "en"
    score = softmax(logits.astype(float), axis=1)[:, 0].reshape(-1, 2)
    loc = np.column_stack(
        [
            np.repeat(lang, np.diff(pos) // 2),
            np.concatenate([cheap(meta[i:j]) for i, j in zip(pos, pos[1:], strict=False)]),
        ]
    )
    return d, pos // 2, length.reshape(-1, 2), score, loc, meta[::2, 6]


def select():
    d, pos, _, score, _, _ = read("valid")
    y = target("valid")
    sizes = np.diff(pos)
    rows = []
    for threshold in LEVELS:
        failed = (score.max(axis=1) < threshold).astype(int)
        count = np.add.reduceat(failed, pos[:-1])
        for frac, k in product(FRACTIONS, (1, 2, 3)):
            if frac > 0 and k > 1:
                continue
            goals = thresholds(sizes, frac, k)
            labels = count >= goals
            ba = evaluate(y, d["length"], labels)
            rows.append(dict(cut=threshold, fraction=frac, count=k, ba=ba, flags=int(labels.sum())))
    best = max(rows, key=lambda a: a["ba"])
    POLICY.write_text(json.dumps(best, indent=2, sort_keys=True) + "\n")
    print(best, flush=True)
    write("nli_budget_choice", rows)


def model(i):
    return str(HOME / f"chance-{i}.cbm")


def fit():
    p = json.loads(POLICY.read_bytes())
    _, _, _, score, x, _ = read("train")
    flags = score >= p["cut"]
    y = np.column_stack([flags, ~flags.any(axis=1)])
    for i in range(y.shape[1]):
        learner = CatBoostClassifier(
            iterations=100,
            depth=5,
            learning_rate=0.11,
            thread_count=2,
            l2_leaf_reg=4.0,
            allow_writing_files=False,
            verbose=False,
            random_seed=188,
            border_count=64,
        )
        learner.fit(x, y[:, i].astype(int))
        learner.save_model(model(i))
        print(i, "train outcomes", int(y[:, i].sum()), len(x), flush=True)


def costsummary(split, trial, classes):
    totals = []
    for mode in ("full", "lower", *MODES):
        z = [v for v in trial if v["method"] == mode]
        a = {k: np.asarray([q[k] for q in z]) for k in z[0] if k != "method"}
        for label, keep in [
            ("all", np.ones(len(z), bool)),
            ("refer", a["flag"] == 1),
            ("accept", a["flag"] == 0),
            *[(str(k), classes == k) for k in np.unique(classes)],
        ]:
            if not keep.any():
                continue
            u = {k: v[keep] for k, v in a.items()}
            row = dict(
                method=mode,
                subset=label,
                n=int(keep.sum()),
                windows=int(u["windows"].sum()),
                all_windows=int(u["full"].sum()),
                tokens=int(u["tokens"].sum()),
                all_tokens=int(u["base"].sum()),
                token_fraction=u["tokens"].sum() / u["base"].sum(),
                mean=u["tokens"].mean(),
                p95=np.quantile(u["tokens"], 0.95),
                early=float((u["tokens"] < u["base"]).mean()),
                mismatch=int(u["mismatch"].sum()),
            )
            totals.append(row)
            if label == "all":
                print(mode, round(row["token_fraction"], 4), row["mismatch"], flush=True)
    write("nli_budget_" + split + "_cost", totals)


def evaluate_cost(split):
    p = json.loads(POLICY.read_bytes())
    d, pos, length, score, x, overlap = read(split)
    y = target(split.removesuffix("_wrong"))
    hit = score >= p["cut"]
    labels = ~hit.any(axis=1)
    sizes = np.diff(pos)
    need = thresholds(sizes, p["fraction"], p["count"])
    failures = np.add.reduceat(labels.astype(int), pos[:-1])
    decision = failures >= need
    a = np.column_stack(
        [
            CatBoostClassifier().load_model(model(i)).predict_proba(x, thread_count=1)[:, 1]
            for i in range(3)
        ]
    )
    checks = np.column_stack([hit, labels])
    calibration = []
    for i in range(3):
        q = a[:, i]
        brier = np.mean((q - checks[:, i]) ** 2)
        for group in range(10):
            keep = np.minimum((q * 10).astype(int), 9) == group
            if keep.any():
                calibration.append(
                    dict(
                        event=i,
                        bin=group,
                        n=int(keep.sum()),
                        predicted=q[keep].mean(),
                        observed=checks[keep, i].mean(),
                        brier=brier,
                    )
                )
    write("nli_budget_" + split + "_calibration", calibration)
    perf = []
    for t, (i, j) in enumerate(zip(pos, pos[1:], strict=False)):
        votes = hit[i:j]
        goal = int(need[t])
        cost = length[i:j]
        value = bool(decision[t])
        total = int(cost.sum())
        lower = hindsight(votes, cost, goal)
        base = dict(case=t, flag=int(value), full=cost.size, base=total)
        perf.append(dict(method="full", **base, windows=cost.size, tokens=total, mismatch=0))
        wmin = 2 * goal if value else j - i - goal + 1
        perf.append(dict(method="lower", **base, windows=wmin, tokens=lower, mismatch=0))
        for mode in MODES:
            likely = a[i:j, 2]
            pass_rates = a[i:j, :2]
            if mode == "overlap":
                likely = 1.0 / (1.0 + np.maximum(0.0, overlap[i:j]))
                pass_rates = np.zeros_like(pass_rates)
            r = inspect(
                lambda k, side, votes=votes: votes[k, side], likely, pass_rates, cost, goal, mode
            )
            assert lower <= r.tokens <= total and wmin <= len(r.read) and r.flag == value
            perf.append(
                dict(
                    method=mode,
                    **base,
                    windows=len(r.read),
                    tokens=r.tokens,
                    mismatch=int(r.flag != value),
                )
            )
    costsummary(split, perf, d["length"])
    values, pred = controls(d)
    values["threshold"] = failures / sizes
    pred["threshold"] = decision
    report(split, "nli_budget", "threshold", d, y, values, pred, ["threshold"])


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "select":
            select()
        elif job == "fit":
            fit()
        else:
            evaluate_cost(job)
