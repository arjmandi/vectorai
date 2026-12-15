"""Calibrate checker strength on whole development titles held out of reader training."""

import argparse
import time

import numpy as np
from catboost import CatBoostClassifier, Pool
from scipy.optimize import minimize
from scipy.special import expit

from src.edition_review import CUTS, DEPTHS, LEVELS, Decide, Hist, Study
from src.fragment_rank import marks
from src.race_review import Adjust, Linear, features, regress

from .common import write
from .dictionary_data import FOLDER, read
from .dictionary_fit import score
from .dictionary_scores import path, settings
from .hop_data import titles
from .volume_data import full, gold

HOME = FOLDER / "review"
STUDY = (-1, 0, 1, 2, 3)


def file(kind, fold, suffix):
    return HOME / f"{kind}_{fold}.{suffix}"


def restore(fold):
    return Decide(
        Hist.load(file("hist", fold, "npz")),
        Adjust(
            Linear.load(file("linear", fold, "npz")),
            CatBoostClassifier().load_model(str(file("tree", fold, "cbm"))),
        ),
    )


def load(j):
    name, _ = settings()
    x = full(j)
    ids = read(j, blocks=()).ids
    fee = np.asarray([len(x.split()) for x in x["docs"]], "i")[ids]
    a = np.load(score(name, j)).astype("d")
    with np.load(path(j)) as v:
        assert np.array_equal(np.take_along_axis(ids, v["sel"], 1), v["ids"])
        s = Study(a, fee, v["sel"], v["tokens"])
        z = v["values"]
    s.ordered()
    return s, z, ids


def data(j):
    if j not in (*titles("train"), *titles("val")):
        raise ValueError("Held-out title")
    s, z, ids = load(j)
    row, hit, count = marks(gold(j), ids)
    t = s.subset(row)
    u = hit.sum(1)
    frequencies = np.bincount(count[count == u], minlength=5)[1:]
    parts = []
    head = np.take_along_axis(t.prior, t.positions, 1)
    target = np.take_along_axis(hit, t.positions, 1)
    for k in DEPTHS[1:]:
        f = features(t.prior, t.words, t.positions[:, :k], z[row, :k])
        w = np.full(len(row) * k, 64.0 / (k * (len(DEPTHS) - 1)))
        parts.append((f.reshape(-1, f.shape[-1]), head[:, :k].ravel(), target[:, :k].ravel(), w))
    matrices = tuple(np.concatenate(x) for x in zip(*parts, strict=True))
    return dict(
        observed=(head, target, z[row]),
        base=(t.prior.ravel(), hit.ravel()),
        counts=frequencies,
        cases=len(row),
        fit=matrices,
    )


def calibrate(a, y):
    # All marked and unmarked positions. Scalar logistic recalibration of the score.
    def f(t):
        u = t[0] + a * t[1]
        r = expit(u) - y
        return float((np.logaddexp(0.0, u) - y * u).mean()), np.array([r.mean(), np.mean(r * a)])

    x = minimize(
        f,
        [0.0, 1.0],
        method="L-BFGS-B",
        bounds=[(-4.0, 4.0), (0.35, 2.0)],
        jac=True,
        options=dict(gtol=1.0e-9, ftol=1.0e-13),
    )
    if not x.success:
        raise ArithmeticError(x.message)
    return x.x


def estimate(rows):
    def stack(k):
        return tuple(np.concatenate(x) for x in zip(*(d[k] for d in rows), strict=True))

    head, target, obs = stack("observed")
    h = np.zeros((2, len(CUTS) + 1, len(LEVELS) + 1))
    np.add.at(
        h,
        (
            target.astype(int),
            np.searchsorted(CUTS, head, side="right"),
            np.searchsorted(LEVELS, obs, side="right"),
        ),
        1.0,
    )
    # Smooth each stratum toward its label-conditional development distribution.
    global_ = h.sum(1, keepdims=True) + 1.0
    smooth = h + 16.0 * global_ / global_.sum(-1, keepdims=True)
    b, slope = calibrate(*stack("base"))
    rates = np.sum([d["counts"] for d in rows], 0) / sum(d["cases"] for d in rows)
    law = Hist(smooth / smooth.sum(-1, keepdims=True), b, slope, rates)
    return law, stack("fit")


def fit(rows, fold, report):
    t = time.perf_counter()
    law, (x, o, y, w) = estimate(rows)
    lin = regress(x, o, y, w)
    tree = CatBoostClassifier(
        iterations=116,
        depth=5,
        learning_rate=0.087,
        border_count=64,
        random_seed=4961,
        loss_function="Logloss",
        thread_count=2,
        verbose=False,
        allow_writing_files=False,
        l2_leaf_reg=6.0,
    )
    tree.fit(Pool(x, label=y.astype("i"), weight=w, baseline=o, thread_count=2))
    stop = time.perf_counter()
    law.dump(file("hist", fold, "npz"))
    lin.dump(file("linear", fold, "npz"))
    tree.save_model(str(file("tree", fold, "cbm")))
    d = restore(fold)
    assert np.isclose(d.law.surface, law.surface).all()
    np.testing.assert_allclose(
        d.corrections.change(x[:163], "blend"), Adjust(lin, tree).change(x[:163], "blend")
    )
    report.append(
        dict(
            fold=fold,
            n=sum(d["cases"] for d in rows),
            pairs=len(x),
            marks=y.sum(),
            width=x.shape[1],
            slope=law.slope,
            bias=law.bias,
            share=law.rates.sum(),
            seconds=stop - t,
        )
    )
    print(report[-1], flush=True)


def run(part):
    HOME.mkdir(exist_ok=True, parents=True)
    data_ = {j: data(j) for j in titles(part)}
    report = []
    for f in STUDY if part == "val" else [-2]:
        fit([v for j, v in data_.items() if j % 4 != f], f, report)
        write("edition_fit_" + part, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("val", "train"))
    run(p.parse_args().part)
