"""Estimate the chance that an available quotation set answers the entire question."""

import json
import sys
from time import perf_counter

import numpy as np
from catboost import CatBoostClassifier

from src.absence import HOME, flags
from src.data import RESULTS
from src.edge_data import digest
from src.plural import LEVELS, POLICIES, prepare
from src.rates_view import text

from .absence_data import entries
from .absence_grade import summary
from .common import write
from .plural_input import inputs
from .rates_grade import evaluate, fee


def outcomes(q, data):
    status = np.empty((len(q.options), 2), "B")
    for row, i, j in zip(q.rows, q.ptr[:-1], q.ptr[1:], strict=True):
        x = data[row]
        for k in range(i, j):
            hit = flags(x.answers, text(x.text, q.options[k]))[0]
            status[k] = (hit, int(len(x.answers) > 1))
    return status


def learner():
    return CatBoostClassifier(
        loss_function="Logloss",
        iterations=220,
        depth=5,
        learning_rate=0.08,
        random_seed=41369,
        l2_leaf_reg=5,
        thread_count=1,
        allow_writing_files=False,
        verbose=False,
    )


def weights(fold, method):
    return HOME / f"plural-{fold}-{method}.cbm"


def plan_path(fold):
    return RESULTS / f"plural_{fold}_plan.json"


def fit(fold):
    view = inputs(fold)
    data = list(entries(fold, "check"))
    cut = fee(fold)[0]
    start = perf_counter()
    q = prepare([x.request() for x in data], view, cut)
    preparation = perf_counter() - start
    statuses = outcomes(q, data)
    known = []
    for i, charge in enumerate(LEVELS):
        answers = q.render(q.fixed[:, i], len(data))
        arr, _ = evaluate(data, answers)
        known.append(dict(fold=fold, method=charge, **summary(arr)))
    selected = max(range(len(known)), key=lambda k: known[k]["f1"])
    plan = dict(fold=fold, selected=selected, level=LEVELS[selected], cut=cut, models={})
    table = []
    for style in POLICIES:
        values, mask = q.features(style)
        y, plural = statuses[mask].T
        if style in ("alone", "multiple"):
            y = y * (plural == int(style == "multiple"))
        net = learner()
        begin = perf_counter()
        if np.unique(y).size != 2:
            raise ValueError("Degenerate targets")
        net.fit(values, y)
        duration = perf_counter() - begin
        path = weights(fold, style)
        net.save_model(path)
        key = digest(path)
        plan["models"][style] = key
        record = dict(
            fold=fold,
            style=style,
            n=len(data),
            accepted=len(q.rows),
            options=len(values),
            good=int(y.sum()),
            columns=values.shape[1],
            first=preparation,
            seconds=duration,
            digest=key,
        )
        table.append(record)
        print(fold, style, record["options"], record["good"], round(duration, 2), flush=True)
    write(f"plural_{fold}_fees", known)
    write(f"plural_{fold}_fit", table)
    plan_path(fold).write_text(json.dumps(plan, sort_keys=True, indent=2) + "\n")


def predictions(fold, q, plan):
    scores = {}
    if (
        plan["fold"] != fold
        or plan["level"] != LEVELS[plan["selected"]]
        or plan["cut"] != fee(fold)[0]
    ):
        raise ArithmeticError("Calibration changed")
    for method in POLICIES:
        x, mask = q.features(method)
        path = weights(fold, method)
        if digest(path) != plan["models"][method]:
            raise ValueError("Model changed")
        model = learner()
        model.load_model(path)
        points = np.full(len(q.options), -np.inf)
        points[mask] = model.predict_proba(x, thread_count=1)[:, 1]
        scores[method] = points
    return scores


if __name__ == "__main__":
    for key in sys.argv[1:]:
        fit(int(key))
