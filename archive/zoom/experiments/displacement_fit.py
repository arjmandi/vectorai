"""Train on interventions on recorded replies. The estimator sees only the purchased prefix."""

import sys
import time
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier

from src.data import OUT
from src.displacement import Game
from src.recovery import Context, begin, norm, predict

from .common import write
from .value_read import Calls

SAVE = Path(OUT) / "displacement"
FIRST = ("lift", "extend")
RUNS = {"instant": 0.0, "quarter": 0.25, "all": 1.0}
SECOND = tuple(k + ending for k in RUNS for ending in ("", "_rare"))
STEMS = (*FIRST, *SECOND)


def pair(key):
    if key not in STEMS:
        raise ValueError("Check estimator")
    return [CatBoostClassifier().load_model(str(SAVE / f"{key}_{v}.cbm")) for v in ("up", "down")]


def opening(c, h):
    return c.literal(np.full(c.n, h, "i"))


def observation(c, a, w):
    return begin(c, w, lambda i, j, width: a.raw[i, j, width - 1, :5])


def scores(c, a, w):
    i, j = c.r, c.first
    response = observation(c, a, w)
    y = (0.8 * a.answers[..., 1].astype(float) + 0.2) * a.gold[:, :, None]
    utility = y[i, j, w]
    hi = a.a["prior"] + 1.5 * norm(a.raw[:, :, -1, :5])
    lo = np.where(w, a.a["prior"][i, j] + 1.5 * norm(response), -np.inf)
    game = Game(hi, y[:, :, 4], j, lo, utility)
    idx = np.nonzero(w == 4)[0]
    if not np.all(game.z[idx, j[idx]] == game.w[idx]):
        raise ArithmeticError("Opening disagrees with repeat of same full payment")
    return game, response, utility - y[i, j, 0], y[i, j, 4] - utility


def more(phase, t, key, z, records):
    scale = 16.0 if key.endswith("_rare") else 1.0
    z = z / scale
    if (
        z.shape != (len(t),)
        or not np.isfinite(t).all()
        or not np.isfinite(z).all()
        or np.max(abs(z)) > 1 + 1e-10
    ):
        raise ValueError(key)
    for side, sign in (("up", 1.0), ("down", -1.0)):
        target = np.clip(z * sign, 0, 1)
        if not 0 < target.mean() < 1:
            raise ValueError("Degenerate target")
        learner = CatBoostClassifier(
            iterations=168,
            depth=5,
            learning_rate=0.087,
            border_count=64,
            l2_leaf_reg=4,
            thread_count=2,
            loss_function="CrossEntropy",
            random_seed=42619,
            allow_writing_files=False,
            verbose=False,
        )
        start = time.perf_counter()
        learner.fit(t, target)
        seconds = time.perf_counter() - start
        path = SAVE / f"{key}_{side}.cbm"
        learner.save_model(str(path))
        prior = predict(learner, t)
        records.append(
            dict(
                phase=phase,
                method=key,
                sign=side,
                n=len(t),
                columns=t.shape[1],
                positive=(target > 1e-10).sum(),
                observed=target.mean() * scale,
                predicted=prior.mean() * scale,
                seconds=seconds,
                bytes=path.stat().st_size,
            )
        )
        print(records[-1], flush=True)


def adopt(c, a):
    """The training targets exist on every first width. No model is fit on check or test."""
    x = {"first": [], "second": []}
    target = {k: [] for k in STEMS}
    stress = 1.0 + 3 * a.late + 12 * a.hard
    accuracy = []
    for h in range(5):
        w = opening(c, h)
        g, y, lift, extend = scores(c, a, w)
        x["first"].append(c.open_features(w))
        x["second"].append(c.inputs(w, y))
        target["lift"].append(lift)
        target["extend"].append(extend)
        for key, end in RUNS.items():
            price = g.price(end)
            target[key].append(price.ravel())
            target[key + "_rare"].append((price * stress[:, None]).ravel())
            for count in (1, 2, 3, 4, 8):
                guess = g.price(end, count)
                d = np.abs(guess - price)
                balance = (guess.sum(1) * end + g.v) - g.field(end)[0]
                accuracy.append(
                    dict(
                        width=h,
                        n=c.n,
                        action=key,
                        nodes=count,
                        err=d.mean(),
                        peak=d.max(),
                        residual=np.max(abs(balance)),
                        active=(abs(price) > 1e-10).sum(),
                        harmful=(price < -1e-10).sum(),
                        winner=(price.argmax(1) != guess.argmax(1)).sum(),
                        first=g.v.mean(),
                        final=g.field(end)[0].mean(),
                    )
                )
    return (
        {k: np.concatenate(v) for k, v in x.items()},
        {k: np.concatenate(v) for k, v in target.items()},
        accuracy,
    )


def fit():
    SAVE.mkdir(exist_ok=True)
    a = Calls("tune")
    x, targets, audit = adopt(Context(a.a), a)
    write("displacement_precision", audit)
    results = []
    for k in STEMS:
        branch = "first" if k in FIRST else "second"
        more(branch, x[branch], k, targets[k], results)
    write("displacement_fit", results)


if __name__ == "__main__":
    if sys.argv[1:] != ["train"]:
        raise SystemExit("use train")
    fit()
