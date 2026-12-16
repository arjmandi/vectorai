"""Separate direct, edge, probe and second-answer regressions for a held-out work."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .cube_exact import one
from .cube_features import Message, legal_follow
from .cube_solve import ADD, ARC, D, integrate, walk
from .probes_read import instruments

PROBES = ("d4", "ordered", "grid", "corners")
SCORE = ("direct", "field", "order1", "order2", "order3", "forward", "reverse")
LABELS = (*SCORE, *PROBES)
MODELS = ("direct", "edge", *PROBES)
FIRST = 35


def split_blocks(book, pilot=False):
    """Treat the two development questions as independent smoke checks only."""
    group = np.arange(len(book)) if pilot else np.asarray(book)
    if len(set(group)) < 2:
        raise ValueError("Need at least two training and evaluation groups in all")
    for g in np.unique(group):
        train, test = np.flatnonzero(group != g), np.flatnonzero(group == g)
        if not pilot and set(book[train]) & set(book[test]):
            raise ValueError("Book leakage")
        yield int(g), train, test


def design(screen, kind):
    if kind == "direct":
        return screen.v
    if kind == "edge":
        return screen.edges()
    if kind in PROBES:
        from .probes import designs

        return screen.probes(designs()[kind])
    raise ValueError("Check regression")


def targets(y, kind):
    """Fit on training questions only. No test score, including the anchor, enters here."""
    if y.ndim != 2 or y.shape[1] != 16 or not np.isfinite(y).all():
        raise ValueError("Check training outcomes")
    if kind == "direct":
        return y.copy()
    if kind == "edge":
        return y @ D.T
    if kind in PROBES:
        a = np.asarray(instruments()[kind].matrix, dtype=float)
        return (y[:, 1:] - y[:, :1]) @ a.T
    raise ValueError("Check field type")


def recover(predicted):
    if set(predicted) != set(MODELS):
        raise ValueError("Missing or repeated learner")
    g = predicted["edge"]
    if g.ndim != 2 or g.shape[1] != len(ARC):
        raise ValueError("Incorrect field count")
    z = dict(
        direct=predicted["direct"],
        field=integrate(g),
        **{f"order{k}": integrate(g, degree=k) for k in (1, 2, 3)},
        forward=walk(g),
        reverse=walk(g, True),
    )
    for k in PROBES:
        ls = np.asarray(instruments()[k].ls, dtype=float)
        y = predicted[k] @ ls.T
        z[k] = np.column_stack((np.zeros(len(y)), y))
    if any(v.shape != (len(g), 16) or not np.all(np.isfinite(v)) for v in z.values()):
        raise ArithmeticError("Incorrect score dimensions or predictions")
    return z


def learn(x, y, input_rows):
    """Separate training and forecast clocks. A constant target is possible on the pilot."""
    from catboost import CatBoostRegressor

    if (
        x.ndim != 2
        or input_rows.ndim != 2
        or x.shape[0] != y.size
        or x.shape[1] != input_rows.shape[1]
        or not x.size
        or not all(np.isfinite(v).all() for v in (x, y, input_rows))
    ):
        raise ValueError("Check data matrices")
    tic = perf_counter()
    model = CatBoostRegressor(
        loss_function="RMSE",
        iterations=140,
        depth=5,
        learning_rate=0.06,
        l2_leaf_reg=8.0,
        border_count=64,
        random_seed=9817,
        thread_count=1,
        verbose=False,
        allow_const_label=True,
        allow_writing_files=False,
    )
    model.fit(x, y.ravel())
    mid = perf_counter()
    if model.tree_count_ != 140:
        raise ArithmeticError("Unexpected number of trees")
    prediction = (
        np.asarray(model.predict(input_rows, thread_count=1)) if len(input_rows) else np.empty(0)
    )
    end = perf_counter()
    return prediction, dict(
        training_rows=len(x),
        predicted_rows=len(input_rows),
        columns=x.shape[1],
        constant=int(np.ptp(y) == 0),
        fit_s=mid - tic,
        predict_s=end - mid,
    )


@dataclass(frozen=True)
class Decision:
    index: np.ndarray
    gain: np.ndarray
    seen: np.ndarray
    predict_cost: dict


def after(screens, prices, field, obtain, x, y):
    """Choose, pay, then expose only those replies to the second estimator.

    The caller supplies training arrays from other works. The callback is
    the only access to replies on the destination work. Never pass it to
    learn(), first-stage predictors, or the optimizer.
    """
    tic = perf_counter()
    plan = one(prices, field).choose(int(prices[:, 15].sum()) * FIRST // 100)
    solved = perf_counter()
    features, slots = [], []
    seen = []
    for i, s in enumerate(plan.index):
        answer = obtain(i, int(s))
        if type(answer) is not Message:
            raise ValueError("Need a paid reply")
        seen.append(answer.abstained)
        places, rows = legal_follow(screens[i], int(s), answer)
        features.extend(rows)
        slots.extend((i, t) for t in places)
    open_rows = np.asarray(features, np.float32).reshape(len(features), x.shape[1])
    ready = perf_counter()
    values, clock = learn(x, y, open_rows)
    gain = np.zeros_like(field, dtype=float)
    for (i, t), v in zip(slots, values, strict=True):
        gain[i, t] = v
    clock.update(visible=len(seen), features_s=ready - solved, solve_s=solved - tic)
    return Decision(plan.index, gain, np.array(seen, bool), clock)


def train_follow(screens, f1, observe):
    n = len(screens)
    if f1.shape != (n, 16):
        raise ValueError("Wrong number of training responses")
    x, y = [], []
    for i, screen in enumerate(screens):
        for s in range(1, 15):
            reply = observe(i, s)
            labels, rows = legal_follow(screen, s, reply)
            x.extend(rows)
            y.extend(f1[i, t] - f1[i, s] for t in labels)
    if len(x) != len(ADD) * n:
        raise ArithmeticError("Missing amendments")
    return np.asarray(x, dtype=np.float32), np.asarray(y, dtype=float)
