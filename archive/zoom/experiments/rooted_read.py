"""Compute all eight conditional logit vectors. This stage never opens the annotations."""

import sys
from time import perf_counter

import numpy as np
from catboost import CatBoostClassifier

from src.edge_data import digest
from src.river_service import compile_tree
from src.rooted_features import PAIRS, SIZE, TYPES
from src.vertex_data import titles

from .common import write
from .rooted_data import MODELS, checks, files, load, store, tab


def models():
    rows = tab("rooted_fits")
    if [v["method"] for v in rows] != ["count", *TYPES]:
        raise ValueError("Check fitted models")
    result = {}
    for row in rows:
        kind = row["method"]
        file = MODELS / f"{kind}.cbm"
        if digest(file) != row["sha256"]:
            raise ValueError("Different neural response or tree")
        model = CatBoostClassifier()
        model.load_model(str(file))
        if int(row["width"]) != len(model.feature_names_) or int(row["classes"]) != len(
            model.classes_
        ):
            raise ValueError("Check model width")
        result[kind] = (model, None if kind == "count" else compile_tree(model))
    return result


def pairs(net, features):
    pi = net.predict_proba(features, thread_count=1)
    ids = np.asarray(net.classes_, int)
    if np.any((ids < 0) | (ids >= len(PAIRS))) or len(np.unique(ids)) != len(ids):
        raise ValueError("Check count model")
    prob = np.full((len(pi), len(PAIRS)), 0.02 / len(PAIRS))
    prob[:, ids] += 0.98 * pi
    if not np.all(prob > 0) or not np.allclose(prob.sum(1), 1.0, rtol=0, atol=1e-10):
        raise ArithmeticError("Invalid count probabilities")
    return prob


def book(x, trees):
    n = len(x.qs)
    s = perf_counter()
    summary = x.summary()
    prob = pairs(trees["count"][0], summary)
    d = dict(pi=prob)
    times = {"counts": perf_counter() - s}
    s = perf_counter()
    lex = x.words()
    times["lexical"] = perf_counter() - s
    cost = np.zeros(4)
    gap = np.zeros(3)
    p = SIZE - 3
    raw = np.empty((n, 10, p))
    for j in range(n):
        t = perf_counter()
        obs = x.sample(summary, lex, np.full(p, j), np.arange(p))
        cost[0] += perf_counter() - t
        for branch in range(10):
            t = perf_counter()
            i = min(2, branch)
            kind = TYPES[i]
            mat = obs.features(kind, None if branch < 2 else branch - 2)
            teacher, engine = trees[kind]
            value = engine.read(np.ascontiguousarray(mat.T, dtype="f"))
            cost[i + 1] += perf_counter() - t
            if j in (0, n - 1):
                expected = teacher.predict(mat, prediction_type="RawFormulaVal", thread_count=1)
                gap[i] = max(gap[i], np.max(np.abs(value - expected)))
            raw[j, branch] = value
    if max(gap) > 1e-10 or not np.isfinite(raw).all():
        raise ArithmeticError("Compiled and original trees disagree")
    times.update(dict(zip(("common", *TYPES), cost, strict=True)))
    return dict(**d, local=raw[:, 0], pairs=raw[:, 1], conditioned=raw[:, 2:]), dict(
        **times, max_error=gap.max()
    )


def main(split):
    if split not in ("val", "test"):
        raise ValueError("Unknown group")
    checks("PLAN", "TRAIN", "EXAMPLES", "FITS", "READER")
    if split == "test":
        checks("SELECTION", "POLICY", "GRADE")
    nets = models()
    rows = []
    for b, item in files(split).items():
        x = load(b, item)
        t = perf_counter()
        parts, d = book(x, nets)
        elapsed = perf_counter() - t
        h = store(f"read-{b}", parts)
        rows.append(
            dict(
                book=b,
                n=len(x.qs),
                tail=len(x.qs) * (SIZE - 3),
                **d,
                wall=elapsed,
                source=item[0],
                prior=item[2],
                sha256=h,
            )
        )
        print("read", b, len(x.qs), d["max_error"], round(elapsed, 3), flush=True)
    if [r["book"] for r in rows] != list(titles(split)):
        raise ValueError("Incomplete panel")
    write(f"rooted_{split}_read", rows)


if __name__ == "__main__":
    main(sys.argv[1])
