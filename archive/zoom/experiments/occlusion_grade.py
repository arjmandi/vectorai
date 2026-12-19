"""Grade predictions, independently charged alternatives and exact diagnostic ceilings."""

import json
import sys
from time import perf_counter

import numpy as np

from src.data import RESULTS
from src.edge_data import digest
from src.occlusion import THRESHOLD
from src.occlusion_decide import cost_model, optimize
from src.occlusion_limits import foresight
from src.occlusion_scores import accounts, metrics

from .common import write
from .occlusion_fit import ARMS, baseline, design, estimator, path, prices
from .occlusion_panel import base, split_data
from .occlusion_support import evaluate

POLICIES = (
    ("field", 0.5, "ratio"),
    ("margin", 0.5, "ratio"),
    ("plain", 0.5, "ratio"),
    ("focus", 0.5, "ratio"),
    ("mass", 0.5, "ratio"),
    ("field", 0.5, "copy"),
    ("field", 0.5, "error"),
    ("motion", 0, "ratio"),
    ("first", 0, "ratio"),
    ("field", 0, "ratio"),
    ("mass", 0, "ratio"),
    ("depth0", 0.5, "ratio"),
    ("field", 0.5, "weighted"),
    ("focus", 0.5, "weighted"),
)
PRIMARY = ((0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (7, 8), (9, 10), (11, 0), (12, 13))


def classifier(name, table):
    leaf = path(name)
    if digest(leaf) != table[name]["digest"]:
        raise ValueError("Wrong omission model")
    model = estimator()
    model.load_model(leaf)
    return model


def predict(panel, ref):
    table = json.loads((RESULTS / "occlusion_models.json").read_text())
    scores = {"margin": baseline(panel.raw)}
    for arm in ARMS:
        cols, x = design(panel, ref, arm)
        if list(cols) != table[arm]["columns"]:
            raise ValueError("Inference columns differ from training")
        scores[arm] = classifier(arm, table).predict_proba(x, thread_count=1)[:, 1]
        del x
    return scores


def cluster(rows, articles, n):
    cols = [2 * rows["correct"], rows["truth"] + rows["called"]]
    return np.column_stack([np.bincount(articles, weights=x, minlength=n) for x in cols])


def policy_id(key):
    name, frac, mode = key
    return f"{name}_{mode}_{round(frac * 100)}"


def collect(panel, ref, scores, n):
    from src.occlusion_decide import weighted

    group = panel.costs["article"]
    eligible = panel.costs["pairs"] > 0
    full = cost_model(panel.costs["remain"], panel.costs["pairs"])
    clusters = {}
    chosen = {}
    for key in POLICIES:
        name, frac, mode = key
        p = scores[name]
        plan = (
            weighted(p, panel.ptr, eligible, frac, full)
            if mode == "weighted"
            else optimize(p, panel.ptr, eligible, frac, mode)
        )
        depth = ARMS[name][1] if name in ARMS else None
        led = accounts(panel, ref, plan.changed, plan.reads, depth)
        k = policy_id(key)
        clusters[k] = cluster(led, group, n)
        chosen[k] = plan.reads
    return clusters, chosen


def limits(panel, ref, scores):
    blank = np.zeros(panel.size, bool)
    valid = panel.costs["pairs"] > 0
    for frac in [0, 0.25, 0.5, 0.75]:
        for d in (None, 0, 1, 3, 6):
            prediction = (
                np.zeros(len(panel.keys), bool)
                if d is None
                else (ref.margins[d] > THRESHOLD) != (panel.raw > THRESHOLD)
            )
            led = accounts(panel, ref, prediction, blank, d)
            yield dict(name="copy" if d is None else f"last{d}", share=frac, **foresight(led, frac))
        for name, p in scores.items():
            d = ARMS[name][1] if name in ARMS else None
            plan = optimize(p, panel.ptr, valid, frac)
            led = accounts(panel, ref, plan.changed, blank, d)
            actual = metrics(accounts(panel, ref, plan.changed, plan.reads, d))
            lim = foresight(led, frac)
            if (
                actual["f1"] > lim["limit_f1"] + 1e-12
                or actual["recall"] > lim["limit_recall"] + 1e-12
            ):
                raise ArithmeticError("Privilege comparison reversed")
            yield dict(name=name, share=frac, **lim)


def contrasts(performance, human, seed=41377, draws=20000):
    names = [policy_id(k) for k in POLICIES]
    keys = [("changes", names[i], names[j]) for i, j in PRIMARY]
    keys.extend([("human", "predict_field", "focus"), ("human", "drift", "focus")])
    data = {**performance, **human}
    if set(performance) & set(human) or len(keys) != 12:
        raise ValueError("Contrast labels must be distinct")
    index = sorted({x for _, i, j in keys for x in (i, j)})
    packed = np.stack([data[k] for k in index], axis=1)
    n = len(packed)
    aggregate = packed.sum(0)
    means = aggregate[:, 0] / aggregate[:, 1]
    chunks = []
    rng = np.random.default_rng(seed)
    for i in range(0, draws, 1000):
        weights = rng.multinomial(n, np.full(n, 1 / n), min(1000, draws - i))
        values = (weights @ packed.reshape(n, -1)).reshape(-1, len(index), 2)
        if (values[:, :, 1] <= 0).any():
            raise ValueError("Empty comparison")
        chunks.append(values[:, :, 0] / values[:, :, 1])
    sims = np.vstack(chunks)
    report = []
    for k, (measure, m, r) in enumerate(keys, 1):
        a, b = index.index(m), index.index(r)
        delta = sims[:, a] - sims[:, b]
        tail = 0.025 / len(keys)
        lo, hi, c, d = np.quantile(delta, [0.025, 0.975, tail, 1 - tail])
        report.append(
            dict(
                test=k,
                metric=measure,
                method=m,
                reference=r,
                score=means[a],
                control=means[b],
                delta=means[a] - means[b],
                lo=lo,
                hi=hi,
                lower=c,
                upper=d,
                articles=n,
                draws=draws,
                seed=seed,
            )
        )
    return report


def chances(panel, ref, predictions):
    y = ref.flips(panel)
    from sklearn.metrics import average_precision_score, log_loss

    rows = []
    for name, p in predictions.items():
        rows.append(
            dict(
                name=name,
                n=len(y),
                actual=int(y.sum()),
                estimate=p.sum(),
                brier=float(np.square(p - y).mean()),
                average=average_precision_score(y, p),
                nll=log_loss(y, p),
            )
        )
    return rows


def run(key):
    start = perf_counter()
    probe = key == "probe"
    split = "dev" if probe else key
    if split not in ("dev", "test"):
        raise ValueError("Bad panel")
    limit = 100 if probe else None
    panel, ref = split_data(split, limit)
    print("prepared", key, panel.size, len(panel.keys), perf_counter() - start, flush=True)
    if probe:
        # Plumbing only. No fitted model and no new test labels.
        scores = {name: baseline(panel.raw) for name in ("margin", *ARMS)}
    elif split == "dev":
        with np.load(RESULTS / "occlusion_dev_scores.npz") as f:
            scores = {k: f[k] for k in f.files}
    else:
        scores = predict(panel, ref)
    summaries = list(prices(panel, ref, scores))
    direct = base(panel, ref)
    ceilings = list(limits(panel, ref, scores))
    calibration = chances(panel, ref, scores)
    print("decisions", len(summaries), len(ceilings), perf_counter() - start, flush=True)
    screened, human, pairs = evaluate(split, panel, ref, scores, limit)
    grouped, choices = collect(panel, ref, scores, 500)
    print("human", screened, flush=True)
    if probe:
        # The bootstrap unit is the article. Drop the unused tail of the pilot.
        grouped = {k: v[:limit] for k, v in grouped.items()}
        pairs = {k: v[:limit] for k, v in pairs.items()}
    effects = contrasts(grouped, pairs, draws=1000 if probe else 20000)
    print("comparisons", len(effects), perf_counter() - start, flush=True)
    if not probe:
        prefix = f"occlusion_{key}"
        if key == "test":
            write(prefix + "_direct", direct)
            write(prefix + "_estimates", summaries)
            np.savez_compressed(RESULTS / (prefix + "_scores.npz"), **scores)
        write(prefix + "_calibration", calibration)
        write(prefix + "_limits", ceilings)
        write(prefix + "_eligible", [screened])
        write(prefix + "_human", human)
        write(prefix + "_effects", effects)
        np.savez_compressed(RESULTS / (prefix + "_paired.npz"), **grouped, **pairs)
        np.savez_compressed(RESULTS / (prefix + "_choices.npz"), **choices)
        for row in effects:
            print(
                row["test"],
                row["metric"],
                row["method"],
                row["reference"],
                *(round(100 * row[k], 3) for k in ("score", "control", "delta", "lower", "upper")),
                flush=True,
            )


if __name__ == "__main__":
    run(sys.argv[1])
