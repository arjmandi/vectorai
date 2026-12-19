"""Hold out each entire task, then purchase a prefix within each new queue."""

import sys
from dataclasses import dataclass
from time import perf_counter as clock

import numpy as np
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.discount_curve import discounts
from src.nano_order import measure
from src.review_discount import WIDTH, Forecast, direct_observations, features, labels, ranks, spend

from .common import write
from .nano_data import DOMAINS, HOME, load
from .nano_rank import STATIC, save
from .nano_review import path

CAPS = (6, 8, 12, 16, 24)
ACTIONS = np.array([4, 8, 16, 24, 32])
GRID = tuple(
    [("bins", x, 0) for x in (1, 2, 4, 8)]
    + [("steps", 16, x) for x in (1, 2, 4, 16, 64, 256, 4096, 1048576)]
)


def cache(task, model):
    return HOME / (task + "-purchases-" + model + ".npz")


def fixed(ids, z):
    result = np.broadcast_to(np.arange(WIDTH), (len(ids), WIDTH + 1, WIDTH)).copy()
    for w in range(1, WIDTH + 1):
        result[:, w, :w] = np.lexsort((ids[:, :w], -z[:, :w]), axis=1)
    return result


def metrics(y, order, count, top):
    hit = np.take_along_axis(y[:, None, :], order[:, :, :10], axis=2)
    d = discounts(10)
    norm = d.cumsum()[np.minimum(count, 10) - 1]
    return np.stack(
        [
            hit @ d / norm[:, None],
            (hit / np.arange(1, 11)).max(2),
            hit.sum(2) / count[:, None],
            np.broadcast_to(top[:, None], hit.shape[:2]),
        ],
        axis=2,
    )


@dataclass
class Panel:
    name: str
    ids: np.ndarray
    x: np.ndarray
    z: np.ndarray
    length: np.ndarray
    y: np.ndarray
    count: np.ndarray
    recall: np.ndarray
    late: np.ndarray
    raw: np.ndarray

    @classmethod
    def read(cls, task, model):
        b = load(task)
        with np.load(save(task)) as f:
            full = f["static"][:, :100]
            ids = full[:, :WIDTH]
            x = features(ranks(ids, [f[k] for k in STATIC]))
        with np.load(path(task, model)) as f:
            np.testing.assert_array_equal(ids, f["ids"])
            z = f["logits"].astype("d")
            length = f["lengths"]
        truth = b.labels()
        seen = np.array([[i in ref for i in row] for row, ref in zip(full, truth, strict=True)])
        y = seen[:, :WIDTH]
        count = np.array([len(row) for row in truth])
        top = seen.sum(1) / count
        order = fixed(ids, z)
        val = metrics(y, order, count, top)
        np.testing.assert_allclose(val[:, 0], measure(full, truth))
        np.testing.assert_allclose(
            val[:, -1],
            measure(np.c_[np.take_along_axis(ids, order[:, -1], 1), full[:, WIDTH:]], truth),
        )
        late = (~y[:, :4].any(1)) & seen.any(1)
        return cls(task, ids, x, z, length, y, count, top, late, val)

    def evaluate(self, order):
        return metrics(self.y, order, self.count, self.recall)


def joined(data):
    parts = [
        np.concatenate([getattr(d, k) for d in data], axis=0)
        for k in ("ids", "x", "z", "length", "y", "count", "recall", "late", "raw")
    ]
    return Panel("development", *parts)


def supervised(train, test, ztrain, start):
    """Fit responses for both actual final ranking rules using only earlier tasks."""
    a = direct_observations(train.x, train.z[:, :start])
    b = direct_observations(test.x, test.z[:, :start])
    v = ztrain - ztrain[:, :1]
    for key, fit in (
        ("ridge", make_pipeline(StandardScaler(), Ridge(alpha=256))),
        (
            "tree",
            CatBoostRegressor(
                iterations=100,
                depth=4,
                l2_leaf_reg=6,
                learning_rate=0.07,
                random_seed=5542,
                loss_function="MultiRMSE",
                verbose=False,
                thread_count=2,
                allow_writing_files=False,
            ),
        ),
    ):
        variable = np.ptp(v, axis=0) > 0
        out = np.broadcast_to(v[0], (len(b), v.shape[1])).copy()
        if variable.any():
            fit.fit(a, v[:, variable])
            out[:, variable] = fit.predict(b).reshape(len(b), -1)
        yield key, out


def manual(score):
    # For equal cost increments, prioritize the least confident queries.
    # Ranks avoid sensitivity to shifts in the units of the heuristic.
    order = np.argsort(np.argsort(-score, kind="stable"), kind="stable")
    return ((len(score) - order) / len(score))[:, None] * np.log(ACTIONS[None] / 4.0)


def timed(test, train, model):
    s = clock()
    forecast = Forecast.fit(train.x, labels(train.y, train.count), train.z)
    a = clock()
    p = forecast.prior(test.x)
    opening = test.z[:, :4]
    predicted = forecast.plan(p, opening, ACTIONS)
    assert np.min(np.diff(predicted, axis=1)) > -1.0e-10
    b = clock()
    paid = spend(predicted, ACTIONS, 8)
    c = clock()
    # Do a causal second pass. Keep this data separate from the complete table used for grading.
    by_order = np.empty_like(test.ids)
    for w in np.unique(paid):
        use = paid == w
        q = forecast.revise(p[use], test.z[use, :w])
        by_order[use] = np.lexsort((test.ids[use], -q[:, :WIDTH]), axis=1)
    h = clock()
    z = forecast.all_ranks(p, test.ids, test.z)
    np.testing.assert_array_equal(z[np.arange(len(z)), paid], by_order)
    post = test.evaluate(z)
    log = dict(
        task=test.name,
        model=model,
        n=len(p),
        fit=a - s,
        planning=b - a,
        allocation=c - b,
        ranking=h - c,
        cases=len(train.z),
        late=int(test.late.sum()),
    )
    # Keep raw floats for numerical and causal controls. Response and loss arrays
    # are used to grade frozen widths, never to choose them (except oracle).
    requests = {}
    outputs = {}
    meta = []
    for rule in ("post", "raw"):
        for w in range(33):
            key = rule + "_fixed_" + str(w)
            requests[key] = np.full(len(p), w)
            outputs[key] = post[:, w] if rule == "post" else test.raw[:, w]

    dt = clock()
    for first in (0, 4):
        heard = test.z[:, :first]
        plans = {"law": predicted if first else forecast.plan(p, heard, ACTIONS)}
        if not first:
            plans["prior"] = manual(1 - p[:, :WIDTH].max(1))
        else:
            top = np.sort(heard, axis=1)
            plans["max"] = manual(-top[:, -1])
            plans["gap"] = manual(top[:, -2] - top[:, -1])
        pt = forecast.prior(train.x)
        ot = forecast.all_ranks(pt, train.ids, train.z)
        tr = train.evaluate(ot)
        for rule, scores, target in (("post", post, tr), ("raw", test.raw, train.raw)):
            methods = dict(plans)
            methods.update(supervised(train, test, target[:, ACTIONS, 0], first))
            if first:
                methods["oracle"] = scores[:, ACTIONS, 0]
            for k, values in methods.items():
                for cap in CAPS:
                    key = f"{rule}_{k}{first}_{cap}"
                    w = spend(values, ACTIONS, cap)
                    requests[key] = w
                    outputs[key] = scores[np.arange(len(w)), w]
    main = requests["post_law4_8"]
    assert np.array_equal(main, paid)
    for first in (2, 8):
        widths = np.unique(np.r_[first, ACTIONS[ACTIONS >= first]])
        v = forecast.plan(p, test.z[:, :first], widths)
        for cap in CAPS:
            if cap < first:
                continue
            w = spend(v, widths, cap)
            name = "post_law" + str(first) + "_" + str(cap)
            requests[name] = w
            outputs[name] = post[np.arange(len(w)), w]
    log["controls"] = clock() - dt
    for axis, n, steps in GRID:
        begin = clock()
        v = forecast.plan(p, opening, ACTIONS, n, steps)
        w = spend(v, ACTIONS, 8)
        run = clock() - begin
        index = forecast.all_ranks(p, test.ids, test.z, n, steps)[np.arange(len(w)), w]
        name = f"{axis}_{n if axis == 'bins' else steps}"
        requests[name] = w
        outputs[name] = test.evaluate(index[:, None, :])[:, 0]
        meta.append(
            dict(
                task=test.name,
                model=model,
                axis=axis,
                bins=n,
                steps=steps,
                seconds=run,
                decisions=(main != w).sum(),
                maxerr=abs(v - predicted).max(),
                error=abs(v - predicted).sum(),
                n=v.size,
                rankings=(by_order[:, :10] != index[:, :10]).any(1).sum(),
                first=(by_order[:, 0] != index[:, 0]).sum(),
            )
        )
    use = list(requests)
    ws = np.stack([requests[key] for key in use], axis=1)
    vals = np.stack([outputs[key] for key in use], axis=1)
    fee = np.take_along_axis(np.column_stack([np.zeros(len(p), "i"), test.length.cumsum(1)]), ws, 1)
    assert np.isfinite(vals).all()
    np.savez_compressed(
        cache(test.name, model),
        names=use,
        width=ws,
        values=vals,
        tokens=fee,
        late=test.late,
        on=forecast.on,
        off=forecast.off,
        beta=forecast.beta,
        posterior=post,
        raw=test.raw,
        prior=p,
        forecast=predicted,
        initial=opening,
        returned=by_order,
        all_order=z,
    )
    return log, meta


def execute(model):
    assert model in ("static", "large")
    data = [Panel.read(task, model) for task in DOMAINS]
    log = []
    refine = []
    for i, test in enumerate(data):
        t = clock()
        train = joined(data[:i] + data[i + 1 :])
        a, b = timed(test, train, model)
        log.append(a)
        refine += b
        print(model, test.name, len(train.x), round(clock() - t, 3), flush=True)
    write("nano_purchase_" + model + "_timing", log)
    write("nano_purchase_" + model + "_mesh", refine)


if __name__ == "__main__":
    for reader in sys.argv[1:]:
        execute(reader)
