"""Pagewise learning with identical feature access and deterministic tree budgets."""

import numpy as np

from .guten import check
from .kapok_bank import HOME
from .kapok_response import METHODS
from .sumac_data import table
from .tulip import digest
from .velocity_store import check_seals

SEED = 731927
INITS = ("flat", "evidence")
ROUNDS = (24, 48, 72, 96)
FAMILIES = ("binary", "rank", *METHODS[1:])
CASES = tuple((name, init) for name in FAMILIES for init in INITS)
SPECS = tuple((f, i, r) for f, i in CASES for r in ROUNDS)
MODEL_KEYS = tuple(f"{f}_{i}_{r}" for f, i, r in SPECS)
CONTROL = FAMILIES[:5]


def base(batch, initial):
    check(initial in INITS)
    if initial == "flat":
        return np.full(len(batch.x), -6.4)
    p = batch.column("loc_context").astype("d").clip(1.0e-6, 1.0 - 1.0e-6)
    return (
        0.7 * batch.column("cross_margin").astype("d") + 0.35 * (np.log(p) - np.log1p(-p)) - 0.25
    ).clip(-11.0, 5.0)


def params():
    return dict(
        metric="None",
        num_threads=1,
        verbosity=-1,
        seed=SEED,
        deterministic=True,
        force_col_wise=True,
        boost_from_average=False,
        max_bin=63,
        learning_rate=0.06,
        num_leaves=11,
        max_depth=5,
        min_data_in_leaf=32,
        min_sum_hessian_in_leaf=0.20,
        lambda_l2=2.0,
        max_delta_step=2.0,
        feature_fraction=1.0,
        bagging_fraction=1.0,
        feature_pre_filter=False,
    )


def training(batch, y):
    import lightgbm as gb

    check(y.shape == (len(batch.x),) and ((y == 0) | (y == 1)).all())
    check((np.add.reduceat(y, batch.ptr[:-1]) <= 1).all())
    return gb.Dataset(
        batch.x,
        label=y,
        group=np.diff(batch.ptr),
        feature_name=list(batch.names),
        params=params(),
        free_raw_data=True,
    ).construct()


def fit(batch, y, response, data, case, trees=ROUNDS[-1], trace=False):
    import lightgbm as gb

    method, initial = case
    check(case in CASES and np.array_equal(data.get_label(), y))
    origin = base(batch, initial)
    data.set_init_score(origin)
    par = params()
    par.update(objective="lambdarank" if method == "rank" else "none")
    if method == "rank":
        par.update(label_gain=[0, 1], lambdarank_truncation_level=30)
    model = gb.Booster(params=par, train_set=data)
    rows = []

    def objective(logit, d):
        check(d is data)
        if not rows:
            check(np.array_equal(logit, origin))
        step = response.evaluate(method, logit, y)
        rows.append((float(step.stats[:, 0].sum()), float(step.stats[:, 1].sum())))
        return step.grad, np.maximum(step.hessian, 1.0e-8)

    for it in range(trees):
        exhausted = model.update(fobj=None if method == "rank" else objective)
        check(not exhausted and model.current_iteration() == it + 1)
        if trace and it + 1 in ROUNDS:
            print("trained", *case, it + 1, rows[-1] if rows else "-", flush=True)
    check(model.num_trees() == trees and list(batch.names) == model.feature_name())
    check(len(rows) == (0 if method == "rank" else trees))
    return model, rows


def predict(batch, model, initial, trees):
    check(model.feature_name() == list(batch.names) and 0 < trees <= model.num_trees())
    value = model.predict(batch.x, raw_score=True, num_iteration=trees, num_threads=1)
    check(value.shape == (len(batch.x),) and np.isfinite(value).all())
    return value + base(batch, initial)


def stages(batch, model, initial, rounds=ROUNDS):
    """Reuse the prefix only within one independent application of a tree ensemble."""
    check(model.feature_name() == list(batch.names))
    out = []
    prev = 0
    z = base(batch, initial)
    for end in rounds:
        check(prev < end <= model.num_trees())
        z = z + model.predict(
            batch.x, raw_score=True, start_iteration=prev, num_iteration=end - prev, num_threads=1
        )
        out.append(z)
        prev = end
    return np.column_stack(out)


def path(case):
    check(case in CASES)
    return HOME / ("trees-" + "-".join(case) + ".txt")


def models():
    import lightgbm as gb

    check_seals("KAPOK-LEARN-PLAN", "KAPOK-LEARN", "KAPOK-TRAIN-CODE", "KAPOK-MODELS")
    out = {}
    for c, r in zip(CASES, table("kapok_models"), strict=True):
        check(c == (r["family"], r["start"]) and r["sha"] == digest(path(c)))
        check(r["library"] == gb.__version__ and int(r["trees"]) == ROUNDS[-1])
        m = gb.Booster(model_file=str(path(c)), params={"num_threads": 1})
        check(m.num_trees() == ROUNDS[-1])
        out[c] = m
    return out
