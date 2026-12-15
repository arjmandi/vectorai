"""Training-only conditional assessment of the first measurement."""

import time

import numpy as np
from catboost import CatBoostRegressor

from src.data import OUT
from src.second_features import Transfer, features, logistic, posterior
from src.second_offer import Sequence

from .common import write
from .value_read import Calls

FOLDER = OUT / "returns"
LEVELS = (0.0, 0.5, 2.0)


def observe(c, s, w):
    return s.first(c.a, w, c.raw[s.index, s.lead, w - 1])


def train(x, y, tag):
    a = time.perf_counter()
    r = y.reshape(len(x), -1)
    center = r.mean(0)
    target = r - center
    _, eig, basis = np.linalg.svd(target, full_matrices=False)
    depth = 32
    basis = basis[:depth]
    matrix = target @ basis.T
    np.savez(FOLDER / (tag + ".npz"), center=center, basis=basis, shape=y.shape[1:])
    model = CatBoostRegressor(
        loss_function="MultiRMSE",
        iterations=220,
        depth=5,
        learning_rate=0.052,
        l2_leaf_reg=12,
        thread_count=2,
        verbose=False,
        random_seed=3910,
        allow_writing_files=False,
        border_count=64,
    )
    model.fit(x, matrix)
    file = FOLDER / (tag + ".cbm")
    model.save_model(str(file))
    z = Transfer(FOLDER, tag).estimate(x)
    return dict(
        name=tag,
        n=len(x),
        inputs=x.shape[1],
        outputs=len(center),
        dimensions=depth,
        fraction=np.square(eig[:depth]).sum() / np.square(eig).sum(),
        seconds=time.perf_counter() - a,
        rmse=np.mean(np.square(z - y)) ** 0.5,
        bytes=file.stat().st_size + (FOLDER / (tag + ".npz")).stat().st_size,
    )


def main():
    c = Calls("tune")
    s = Sequence.from_inputs(c.a)
    FOLDER.mkdir(exist_ok=True, parents=True)
    records = []
    data = {name: [] for name in ("after", "before")}
    outcomes = []
    first = []
    risk = (c.late.astype("d") + c.hard.astype("d"))[:, None, None]
    np.testing.assert_array_equal((s.mask * c.gold).sum(1), risk[:, 0, 0])
    for width in range(1, 5):
        w = s.start(c.a, width)
        o = observe(c, s, w)
        for tag in data:
            data[tag].append(features(c.a, s, o, tag == "after"))
        first.append(c.outcome(s.lead, w))
        preds = []
        for coefficient in LEVELS:
            j, r = s.observed(o, c.raw, coefficient)
            y = c.outcome(j, r)[:, :, [1, 2]]
            v = y - y[:, :1]
            preds.append(np.concatenate([v, v * risk], 2))
        outcomes.append(np.stack(preds, axis=1))
    first = np.concatenate(first)
    x = np.concatenate(data["after"])
    hit = first[:, 2] == 1
    t = time.perf_counter()
    coef = np.stack([logistic(x, first[:, 2]), logistic(x[hit], first[hit, 1])])
    np.save(FOLDER / "coef.npy", coef)
    y = posterior(x, coef)
    pred = np.column_stack([y[:, 0], y[:, 0] * y[:, 1]])
    records.append(
        dict(
            name="posterior",
            n=len(x),
            inputs=x.shape[1],
            outputs=2,
            dimensions=2,
            fraction=1.0,
            seconds=time.perf_counter() - t,
            rmse=np.mean(np.square(pred - first[:, [2, 3]])) ** 0.5,
            bytes=(FOLDER / "coef.npy").stat().st_size,
        )
    )
    for tag, a in data.items():
        records.append(train(np.concatenate(a), np.concatenate(outcomes), tag))
        print(records[-1], flush=True)
    write("return_fit", records)


if __name__ == "__main__":
    main()
