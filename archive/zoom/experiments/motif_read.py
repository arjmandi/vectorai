"""Lock one ranking and four nested word masks for each request before grading."""

import json
import sys
import time

import numpy as np
from catboost import CatBoostClassifier
from scipy.special import expit

from src.admission_proof import certificate, quotas
from src.data import RESULTS
from src.motif_rank import GOALS, SCOPES, representation
from src.motif_walk import Network

from .common import write
from .motif_data import location
from .motif_rank import observe, scores, trained
from .motif_select import PLAN, Recipe
from .volume_data import full, titles
from .window_books import LIMITS


def saved(part):
    return RESULTS / f"motif_decisions_{part}.npz"


def menu():
    spec = json.loads(PLAN.read_text())
    out = {
        k: Recipe(**v) for k, v in spec.items() if k not in ("by_first", "balanced", "unlimited")
    }
    assert out["selected"] == Recipe("first", "large")
    out.update(prior=Recipe("prior"))
    for m in SCOPES:
        for g in GOALS:
            out[m + "_" + g] = Recipe(m, g)
    return out


def show(ids, cost, z):
    if ids.shape != z.shape or cost.shape != z.shape or not np.isfinite(z).all():
        raise ValueError("Invalid book scores")
    idx = np.argsort(-z, axis=1, kind="stable").astype("uint16")
    order = np.lexsort((ids, -expit(z.astype("d")) / cost), axis=1)
    rank = ids.shape[1] - np.argsort(order, axis=1).astype("d")
    value = certificate(cost, np.ones((len(ids), 1), "i"), rank, rank, rank, LIMITS, True)
    if value.paid.any():
        raise ArithmeticError("Unexpected call")
    quotas(cost, LIMITS, value.show)
    return idx, np.packbits(value.show, axis=2)


def rotated(f, present):
    y = {k: x.copy() for k, x in f.items()}
    for u, b in enumerate(present):
        idx = np.flatnonzero(b)
        for k in ("common", "related"):
            y[k][u, idx] = np.roll(f[k][u, idx], len(idx) // 2)
    return y


def one(book, ids, term, ok, inputs, f, engine):
    p, w, m, df, _, _ = inputs
    n, L = p.shape
    x = np.zeros((n, L, 6, 3, 4), "f")
    work = 0
    start = time.perf_counter()
    for i, question in enumerate(book["questions"]):
        t, cost = engine.walk(
            ids[i], p[i], m[i].astype(bool), term[i], f["common"][i], ok[i], question, steps=1
        )
        x[i, :, 0] = t[:, 1].transpose(1, 0, 2)
        x[i, :, 5] = t[:, 0].transpose(1, 0, 2)
        work += cost
    return (p, w, m, df, f, x), time.perf_counter() - start, work


def apply(models, values):
    t = time.perf_counter()
    x = representation(*values, "first")
    a = time.perf_counter()
    s = models.predict(x.reshape(-1, x.shape[-1]), prediction_type="RawFormulaVal", thread_count=1)
    return s.reshape(x.shape[:2]).astype("f"), a - t, time.perf_counter() - a


def read(j, methods, model):
    load = time.perf_counter()
    book = full(j)
    with np.load(location(j)) as v, np.load(scores(j)) as y:
        ids = v["ids"]
        term = v["keep"]
        valid = v["present"]
        outcomes = dict(y)
    basis = observe(j)
    f = basis[4]
    a = time.perf_counter()
    engine = Network(book["docs"])
    b = time.perf_counter()
    actual, dt, work = one(book, ids, term, valid, basis, f, engine)
    np.testing.assert_array_equal(actual[-1][:, :, [0, 5]], basis[-1][:, :, [0, 5]])
    first, features, predict = apply(model, actual)
    np.testing.assert_array_equal(first, outcomes["first_large"])
    wrong, _, _ = one(book, ids, term, valid, basis, rotated(f, valid), engine)
    views = {k: r.compute(outcomes) for k, r in methods.items()}
    views["wrong_terms"] = apply(model, wrong)[0]
    change = actual[-1].copy()
    change[:, :, 0] = np.roll(change[:, :, 0], ids.shape[1] // 2, axis=1)
    views["wrong_arrival"] = apply(model, (*actual[:-1], change))[0]
    c = time.perf_counter()
    ranked = []
    displays = []
    for z in views.values():
        idx, mask = show(ids, basis[1], z)
        ranked.append(idx)
        displays.append(mask)
    bill = dict(
        book=j,
        n=len(ids),
        methods=len(views),
        inputs=a - load,
        build=b - a,
        walk=dt,
        edges=work,
        features=features,
        predict=predict,
        postchecks=c - b - dt - features - predict,
        all_plans=time.perf_counter() - c,
    )
    data = dict(
        book=np.full(len(ids), j, "i"),
        request=np.arange(len(ids), dtype="i"),
        ids=ids.astype("i"),
        rank=np.stack(ranked, axis=1),
        shown=np.stack(displays, axis=1),
    )
    return bill, data, list(views)


def main(part):
    rules = menu()
    model = CatBoostClassifier().load_model(str(trained("first", "large")))
    records = []
    data = []
    names = None
    for j in titles(part):
        b, t, k = read(j, rules, model)
        if names is not None and names != k:
            raise ValueError("Inconsistent policies")
        names = k
        data.append(t)
        records.append(b)
        write(f"motif_read_{part}", records)
        print(j, round(b["walk"], 3), round(b["predict"], 3), flush=True)
    pack = {k: np.concatenate([t[k] for t in data]) for k in data[0]}
    np.savez_compressed(saved(part), methods=np.array(names), **pack)
    print("sealed", part, saved(part).stat().st_size)


if __name__ == "__main__":
    main(sys.argv[1])
