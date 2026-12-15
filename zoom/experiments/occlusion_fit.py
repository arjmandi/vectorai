"""Train only on development articles. Prices see estimates from the excluded article fold."""

import json
import sys
from time import perf_counter

import numpy as np
from catboost import CatBoostClassifier
from scipy.special import expit
from sklearn.metrics import average_precision_score, log_loss

from src.data import RESULTS
from src.edge_data import DIR, digest
from src.occlusion import THRESHOLD
from src.occlusion_decide import cost_model, optimize, weighted
from src.occlusion_scores import accounts, metrics
from src.occlusion_view import DEPTHS, SCHEMES

from .common import write
from .occlusion_panel import base, split_data

PRICES = (0, 0.25, 0.5, 0.75)
ARMS = {
    **{key: (key, None) for key in SCHEMES},
    **{f"depth{d}": ("focus", d) for d in DEPTHS},
}
THEORY = ("ratio", "copy", "error", "weighted")


def estimator():
    return CatBoostClassifier(
        loss_function="Logloss",
        depth=6,
        iterations=180,
        learning_rate=0.1,
        l2_leaf_reg=4,
        random_seed=41376,
        thread_count=1,
        allow_writing_files=False,
        verbose=False,
    )


def baseline(raw):
    return expit(-np.abs(raw.astype("d") - THRESHOLD))


def path(name):
    if name not in ARMS:
        raise ValueError("Check policy name")
    return DIR / f"delete-{name}.cbm"


def design(panel, ref, name):
    key, paid = ARMS[name]
    return panel.matrix(key, None if paid is None else ref.margins[paid])


def predictors(panel, answers, train_final=False, methods=tuple(ARMS)):
    folds = panel.costs["fold"][panel.group()]
    labels = answers.flips(panel).astype("i")
    if set(np.unique(folds)) != set(range(5)):
        raise ValueError("Incomplete article folds")
    scores = {"margin": baseline(panel.raw)}
    report = []
    checkpoints = {}
    for name in methods:
        start = perf_counter()
        columns, x = design(panel, answers, name)
        p = np.full(len(labels), np.nan)
        for k in range(5 + int(train_final)):
            fit = folds != k
            model = estimator()
            model.fit(x[fit], labels[fit])
            if k < 5:
                p[~fit] = model.predict_proba(x[~fit], thread_count=1)[:, 1]
            else:
                leaf = path(name)
                model.save_model(leaf)
                checkpoints[name] = dict(digest=digest(leaf), columns=columns)
            del model
        if not (np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()):
            raise ArithmeticError("Incomplete estimates")
        scores[name] = p
        item = dict(
            name=name,
            rows=len(labels),
            flips=int(labels.sum()),
            columns=len(columns),
            predicted=float(p.sum()),
            brier=float(np.mean((labels - p) ** 2)),
            average=float(average_precision_score(labels, p)),
            nll=float(log_loss(labels, p)),
            seconds=perf_counter() - start,
        )
        print(
            name,
            *(round(item[k], 6) for k in ("predicted", "average", "nll", "seconds")),
            flush=True,
        )
        report.append(item)
        del x
    return scores, report, checkpoints


def prices(panel, ref, scores, budgets=PRICES, modes=THEORY):
    eligible = panel.costs["pairs"] > 0
    full = cost_model(panel.costs["remain"], panel.costs["pairs"])
    total = full[eligible].sum()
    for name, p in scores.items():
        d = ARMS[name][1] if name in ARMS else None
        before = (
            0.0
            if d is None
            else cost_model(panel.costs["remain"], panel.costs["pairs"], d)[eligible].sum() / total
        )
        for share in budgets:
            for mode in modes:
                if mode == "weighted":
                    choice = weighted(p, panel.ptr, eligible, share, full)
                else:
                    choice = optimize(p, panel.ptr, eligible, share, mode)
                estimates = accounts(panel, ref, choice.changed, choice.reads, d)
                yield dict(
                    name=name,
                    mode=mode,
                    share=share,
                    cost=float(full[choice.reads].sum() / total),
                    upfront=float(before),
                    estimated=choice.value,
                    cut=choice.cut,
                    steps=choice.steps,
                    upper=getattr(choice, "upper", choice.value),
                    **metrics(estimates),
                )


def run(size=None, methods=tuple(ARMS)):
    final = size is None
    if final and tuple(methods) != tuple(ARMS):
        raise ValueError("Full development pass must include every model")
    panel, answers = split_data("dev", size)
    print("shapes", len(panel.keys), panel.size, len(panel.columns), flush=True)
    direct = base(panel, answers)
    estimates, report, models = predictors(panel, answers, final, methods)
    rows = list(prices(panel, answers, estimates))
    prefix = "occlusion_dev" if final else "tmp_dev"
    if final:
        write(prefix + "_direct", direct)
        write(prefix + "_fit", report)
        write(prefix + "_estimates", rows)
        np.savez_compressed(RESULTS / (prefix + "_scores.npz"), **estimates)
        (RESULTS / "occlusion_models.json").write_text(json.dumps(models, indent=2) + "\n")
    else:
        import csv

        with (DIR / (prefix + "_estimates.csv")).open("w") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    for result in rows:
        if result["share"] in (0, 0.5) and result["mode"] == "ratio":
            print(
                result["name"],
                result["share"],
                *(round(result[k], 4) for k in ("f1", "recall", "output_f1", "em", "cost")),
            )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run(int(sys.argv[1]), tuple(sys.argv[2:]) or tuple(ARMS))
    else:
        run()
