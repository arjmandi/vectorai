"""Resample the same relation together across folds for every declared contrast."""

import numpy as np

from src.data import RESULTS
from src.half import NAMES

from .common import write

REFERENCE = ("many", "ends", "early_flow", "mid_flow", "reserve_500")
KEYS = (*NAMES, *REFERENCE)
PRIMARY = (
    ("taught_ends", "f1"),
    ("plain_many", "f1"),
    ("plain_ends", "f1"),
    ("many", "f1"),
    ("reserve_500", "f1"),
    ("many", "em"),
)
RATES = ("f1", "em", "recall", "precision", "tnr")


def systems(fold):
    with (
        np.load(RESULTS / f"half_{fold}_paired.npz") as student,
        np.load(RESULTS / f"absence_{fold}_paired.npz") as teacher,
        np.load(RESULTS / f"absence_{fold}_schedule_flow.npz") as schedule,
    ):
        arm = {name: student[name][:, :4] for name in NAMES}
        arm.update({name: teacher[name][:, :4] for name in REFERENCE[:-1]})
        exits = np.stack([arm[k] for k in ("early_flow", "mid_flow", "many")], axis=1)
        stages = schedule["reserve_500"]
        if not np.isin(stages, (1, 2, 3)).all():
            raise ValueError("Unsupported exit")
        arm["reserve_500"] = exits[np.arange(len(exits)), stages - 1]
        roles = teacher["role"]
    values = np.stack([arm[name] for name in KEYS], axis=1)
    if not (values[..., 3] == values[:, :1, 3]).all():
        raise ValueError("Gold mismatched")
    return values, roles


def counts(mat, ids):
    field = np.zeros((len(ids), mat.shape[1], 5), "l")
    field[..., :4] = mat
    field[..., 4] = 1
    return {r: field[ids == r].sum(0) for r in np.unique(ids)}


def scores(agg):
    tp, tn, yes, pos, n = np.moveaxis(agg, -1, 0)
    if (n <= 0).any():
        raise ArithmeticError("Empty fold")
    return np.stack(
        [
            2 * tp / np.maximum(1, pos + yes),
            (tp + tn) / n,
            tp / np.maximum(1, pos),
            tp / np.maximum(1, yes),
            tn / np.maximum(1, n - pos),
        ],
        axis=-1,
    ).mean(1)


def bootstrap(panels, draws=5000, seed=619086):
    roles = sorted(set.union(*(set(v) for v in panels)))
    matrix = np.zeros((len(roles), len(panels), len(KEYS), 5), float)
    for fold, data in enumerate(panels):
        for role, value in data.items():
            matrix[roles.index(role), fold] = value
    point = scores(matrix.sum(0)[None])[0]
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(roles), np.full(len(roles), 1 / len(roles)), draws)
    sim = scores((w @ matrix.reshape(len(roles), -1)).reshape(draws, *matrix.shape[1:]))
    contrasts = []
    alpha = 0.025 / len(PRIMARY)
    pairs = [(m, k) for m in NAMES for k in KEYS if m != k]
    for name, other in pairs:
        i, j = KEYS.index(name), KEYS.index(other)
        for h, metric in enumerate(RATES):
            diff = sim[:, i, h] - sim[:, j, h]
            lo, hi, a, b = np.quantile(diff, [0.025, 0.975, alpha, 1 - alpha])
            primary = name == "taught_many" and (other, metric) in PRIMARY
            contrasts.append(
                dict(
                    method=name,
                    reference=other,
                    metric=metric,
                    primary=int(primary),
                    mean=point[i, h],
                    base=point[j, h],
                    diff=point[i, h] - point[j, h],
                    lo=lo,
                    hi=hi,
                    adjusted_lo=a,
                    adjusted_hi=b,
                    groups=len(roles),
                    draws=draws,
                    seed=seed,
                )
            )
    if sum(r["primary"] for r in contrasts) != len(PRIMARY):
        raise ArithmeticError("Wrong family")
    return contrasts


def main():
    panels = []
    counts_detail = []
    for fold in range(10):
        mat, ids = systems(fold)
        panels.append(counts(mat, ids))
        for i, method in enumerate(KEYS):
            for j, baseline in enumerate(KEYS):
                if i == j or method not in NAMES:
                    continue
                a, b = mat[:, i, :2], mat[:, j, :2]
                counts_detail.append(
                    dict(
                        fold=fold,
                        method=method,
                        reference=baseline,
                        n=len(a),
                        tp_gain=int((a[:, 0] > b[:, 0]).sum()),
                        tn_gain=int((a[:, 1] > b[:, 1]).sum()),
                        tp_loss=int((a[:, 0] < b[:, 0]).sum()),
                        tn_loss=int((a[:, 1] < b[:, 1]).sum()),
                    )
                )
    write("half_flips", counts_detail)
    results = bootstrap(panels)
    write("half_effects", results)
    for r in results:
        if r["primary"]:
            print(
                r["reference"],
                r["metric"],
                *(
                    round(100 * r[k], 3)
                    for k in ("mean", "base", "diff", "adjusted_lo", "adjusted_hi")
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
