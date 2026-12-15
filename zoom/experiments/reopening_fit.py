"""Learn terminal membership and duration on tuning inputs. Calibration and decision splits stay separate."""

from time import perf_counter as clock

import numpy as np
from catboost import CatBoostClassifier

from src.data import OUT
from src.rank_forecast import HEADS, observations, opening, signal
from src.rank_motion import observed

from .common import write
from .value_read import Calls

SAVE = OUT / "reopening"


def names():
    return [s + "_" + k for s in ("blind", "response") for k in HEADS]


def model(k):
    return CatBoostClassifier().load_model(str(SAVE / (k + ".cbm")))


def run():
    x = Calls("tune")
    a = x.a
    initial = opening(a)
    reply = x.raw[np.arange(x.n), initial[:, 0], 3, :5]
    strength = signal(x.raw[:, :, 3])
    base = a["prior"] + 1.5 * strength
    v, changes = observed(base, 2 * a["head"][:, :, 2])
    goals = [
        v[:, :, 0, 0],
        v[:, :, 1, 0],
        x.gold,
        v[:, :, 0, 2],
        v[:, :, 0, 4],
        v[:, :, 1, 2],
        v[:, :, 1, 4],
    ]
    rows = []
    SAVE.mkdir(exist_ok=True)
    for s, known in (("blind", None), ("response", reply)):
        i, j, z = observations(a, initial, known)
        for k, label in zip(HEADS, goals, strict=True):
            target = np.clip(label[i, j], 0.0, 1.0)
            key = s + "_" + k
            pred = CatBoostClassifier(
                iterations=132,
                depth=5,
                learning_rate=0.087,
                border_count=64,
                l2_leaf_reg=4.0,
                thread_count=2,
                loss_function="CrossEntropy",
                random_seed=56277,
                verbose=False,
                allow_writing_files=False,
            )
            t = clock()
            pred.fit(z, target)
            spent = clock() - t
            dest = SAVE / (key + ".cbm")
            pred.save_model(str(dest))
            scores = pred.predict(z, prediction_type="RawFormulaVal", thread_count=2)
            np.testing.assert_allclose(
                scores,
                model(key).predict(z, prediction_type="RawFormulaVal", thread_count=2),
                atol=1e-8,
                rtol=0.0,
            )
            rows.append(
                dict(
                    name=key,
                    questions=x.n,
                    pairs=len(z),
                    features=z.shape[1],
                    positives=target.sum(),
                    fractional=np.count_nonzero((target > 0) & (target < 1)),
                    nll=np.mean(np.logaddexp(0, scores) - scores * target),
                    events=changes[:, 1].sum() // 2,
                    bytes=dest.stat().st_size,
                    seconds=spent,
                )
            )
            print(key, int(target.sum()), round(spent, 2), flush=True)
            write("reopening_fit", rows)


if __name__ == "__main__":
    run()
