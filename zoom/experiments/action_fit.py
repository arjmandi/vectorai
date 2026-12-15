"""Train only on tune outcomes, then fix price and quality choices on check."""

import json
import sys
import time

import numpy as np
from catboost import CatBoostRegressor

from src.action_cost import BASE, changes, forecasts, indicators
from src.data import OUT

from .action_data import CACHE, MENU, path
from .common import write

HEADS = ("single", "double")
assert MENU[:-1] == BASE


def inputs(data, head):
    if head not in HEADS:
        raise ValueError(head)
    return indicators(
        data["prior"],
        data["head"],
        data["question"],
        data["length"],
        data["extra"] if head == "double" else None,
    )


def model_path(head):
    return CACHE / f"gain-{head}.cbm"


def axes(head):
    return CACHE / f"axes-{head}.npz"


def fit(head):
    with np.load(path("tune")) as d:
        x, cost, *_ = inputs(d, head)
        response = changes(d["values"][:, :-1], cost)
    t0 = time.perf_counter()
    center = response.mean(0)
    _, s, vh = np.linalg.svd(response - center, full_matrices=False)
    rank = 16
    basis = vh[:rank]
    projection = (response - center) @ basis.T
    np.savez(axes(head), offset=center, basis=basis)
    model = CatBoostRegressor(
        loss_function="MultiRMSE",
        iterations=185,
        depth=5,
        learning_rate=0.064,
        l2_leaf_reg=10,
        thread_count=2,
        verbose=False,
        random_seed=7771,
        allow_writing_files=False,
        border_count=64,
    )
    model.fit(x, projection)
    model.save_model(str(model_path(head)))
    return dict(
        head=head,
        fitting="tune",
        n=len(x),
        columns=x.shape[-1],
        targets=len(s),
        rank=rank,
        retained=np.square(s[:rank]).sum() / np.square(s).sum(),
        seconds=time.perf_counter() - t0,
        bytes=model_path(head).stat().st_size + axes(head).stat().st_size,
    )


class Model:
    def __init__(self, head):
        self.model = CatBoostRegressor().load_model(str(model_path(head)))
        self.head = head
        with np.load(axes(head)) as f:
            self.center, self.basis = f["offset"], f["basis"]

    def predict(self, features, cost):
        y = self.model.predict(features, thread_count=1)
        return forecasts(y @ self.basis + self.center, cost)


def train():
    rows = []
    for name in HEADS:
        row = fit(name)
        rows.append(row)
        print(row, flush=True)
    write("action_training", rows)
    # This file indexes local fitted models by reproducible filenames and sizes.
    (OUT / "actions_training.json").write_text(
        json.dumps(
            [
                dict(name=name, file=model_path(name).name, projection=axes(name).name)
                for name in HEADS
            ],
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1:] != ["fit"]:
        raise ValueError("Use fit")
    train()
