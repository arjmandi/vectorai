"""Learn the value of one more look on a separate training partition within each fold."""

import csv
import sys
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from catboost import CatBoostRegressor

from src.absence import HOME, flags, signature
from src.absence_policy import BUDGETS, Gate, depth, features, project, tariff, together
from src.data import RESULTS

from .absence_data import entries
from .absence_grade import decisions
from .absence_offer import load
from .absence_tokens import where
from .common import write

HEADS = ("flow", "linear")
SEED = 92757


@dataclass
class Panel:
    examples: list
    length: np.ndarray
    chosen: dict
    early: list
    mid: list
    x: np.ndarray
    y: np.ndarray
    both: np.ndarray

    @classmethod
    def read(cls, fold, job, head):
        rows = list(entries(fold, job))
        q = [r.request() for r in rows]
        choices = decisions(fold)
        with np.load(where(fold, job, "joint")) as f:
            length = np.diff(f["ptr"]).astype(np.int64)
        a, b = "early_" + head, "mid_" + head
        first, second = load(fold, job, a), load(fold, job, b)
        x = features(choices[a], first, q, length)
        y = features(choices[b], second, q, length)
        z = together(x, y, first, second)
        return cls(rows, length, choices, first, second, x, y, z)

    def payoffs(self, name, offers, rho):
        d = self.chosen[name]
        r = np.array(
            [
                flags(t.answers, v.answer(t.text, d.cut, d.key, d.many))
                for t, v in zip(self.examples, offers, strict=True)
            ],
            float,
        )
        tp, tn, p, a = r.T
        return 2 * tp - rho * p, 1 - tp - tn


def learn(x, y):
    reg = CatBoostRegressor(
        iterations=125,
        learning_rate=0.087,
        depth=5,
        l2_leaf_reg=6.0,
        loss_function="MultiRMSE",
        allow_const_label=True,  # Some tail bins get no mass on a training fold.
        verbose=False,
        random_seed=SEED,
        thread_count=1,
        allow_writing_files=False,
    )
    return reg.fit(x, y)


def file(fold, head, stage):
    return HOME / f"gate-{fold}-{head}-{stage}.cbm"


def loader(fold, head):
    return Gate(
        *[
            CatBoostRegressor().load_model(str(file(fold, head, stage)))
            for stage in ("first", "second", "skip")
        ]
    )


def fees(fold, head):
    with (RESULTS / f"absence_{fold}_prices_{head}.csv").open() as f:
        return {(r["method"], int(r["budget"])): float(r["price"]) for r in csv.DictReader(f)}


def train(fold, head):
    t0 = perf_counter()
    panel = Panel.read(fold, "check", head)
    with (RESULTS / f"absence_{fold}_decision.csv").open() as f:
        rho = next(float(r["tuned_f1"]) for r in csv.DictReader(f) if r["method"] == "many")
    left, risk = panel.payoffs("early_" + head, panel.early, rho)
    middle, risk_mid = panel.payoffs("mid_" + head, panel.mid, rho)
    last, _ = panel.payoffs("many", load(fold, "check", "many"), rho)
    second = np.column_stack([last - middle, risk_mid])
    hold = np.array([int(signature(t.title), 16) % 4 for t in panel.examples])
    predicted = np.full(len(hold), np.nan)
    for k in range(4):
        out = hold == k
        reg = learn(panel.both[~out], second[~out])
        predicted[out] = Gate.prediction(reg, panel.both[out])[:, 0]
    target = project(predicted.clip(-2.0, 2.0))
    first = np.column_stack([middle - left, last - left, risk, target])
    sizes = {}
    for stage, x, y in (
        ("second", panel.both, second),
        ("first", panel.x, first),
        ("skip", panel.y, second),
    ):
        model = learn(x, y)
        path = file(fold, head, stage)
        model.save_model(str(path))
        sizes[stage] = path.stat().st_size
    elapsed = perf_counter() - t0
    gate = loader(fold, head)
    p = Panel.read(fold, "dev", head)
    data = gate.cutoffs(p.x, p.y, p.both, p.length)
    result = []
    for name, (u, v) in data.items():
        for budget in BUDGETS:
            if name == "middle" and budget < 667:
                continue
            cut, spent, full = tariff(u, v, p.length, budget)
            d = depth(u, v, cut)
            result.append(
                dict(
                    fold=fold,
                    head=head,
                    method=name,
                    budget=budget,
                    price=cut,
                    n=len(p.length),
                    spent=spent,
                    full=full,
                    fraction=spent / full,
                    low=int((d == 1).sum()),
                    mid=int((d == 2).sum()),
                    high=int((d == 3).sum()),
                )
            )
    write(f"absence_{fold}_prices_{head}", result)
    details = dict(
        fold=fold,
        head=head,
        n=len(hold),
        rho=rho,
        first=panel.x.shape[1],
        second=panel.both.shape[1],
        second_sd=float(predicted.std()),
        subjects=len({signature(x.title) for x in panel.examples}),
        training_s=elapsed,
        bytes=sum(sizes.values()),
        selection_s=perf_counter() - t0 - elapsed,
    )
    print(details, flush=True)
    write(f"absence_{fold}_policy_{head}", [details])


def run(fold, head):
    gate = loader(fold, head)
    panel = Panel.read(fold, "test", head)
    schedule = fees(fold, head)
    scores = gate.cutoffs(panel.x, panel.y, panel.both, panel.length)
    arrays = {"tokens": panel.length}
    records = []
    for (name, budget), price in schedule.items():
        d = depth(*scores[name], price).astype("B")
        arrays[name + "_" + str(budget)] = d
        n = panel.length
        records.append(
            dict(
                fold=fold,
                head=head,
                method=name,
                budget=budget,
                price=price,
                n=len(n),
                low=int((d == 1).sum()),
                mid=int((d == 2).sum()),
                high=int((d == 3).sum()),
                layers=int(d.sum() * 4),
                tokens=int(d @ n * 4),
                available=int(n.sum() * 12),
                fraction=float((d @ n) / (3 * n.sum())),
            )
        )
        if budget == 1000 and not (d == 3).all():
            raise ArithmeticError("Full price must permit every input")
    np.savez_compressed(RESULTS / f"absence_{fold}_depths_{head}.npz", **arrays)
    write(f"absence_{fold}_bills_{head}", records)


if __name__ == "__main__":
    for job in sys.argv[2:]:
        for spec in HEADS:
            (train if sys.argv[1] == "fit" else run)(int(job), spec)
