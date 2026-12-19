"""Reselect the stronger same-work ablation within every paired article draw."""

import numpy as np

from .cashew_grade import METRICS, Panel, difference
from .guten import check
from .sumac import MODES
from .switch import BUDGET, CASES, key

COMPONENTS = ("metrics", "bill", "changed")


def reselect(solve, step, direct, count):
    check(solve.shape == step.shape == direct.shape == count.shape and solve.shape[1] == 4)
    check(
        (count > 0).all()
        and all((v >= 0).all() and (v <= count + 1e-8).all() for v in (solve, step, direct))
    )
    rows = []
    for j, k in enumerate(METRICS[:4]):
        units = count[:, j]
        for name, other in (("step", step), ("direct", direct), ("best", np.maximum(step, direct))):
            a = solve[:, j] / units
            b = other[:, j] / units
            x = difference(BUDGET, name, k, a, b, units[0])
            rows.append(
                dict(
                    mode="solve",
                    **x,
                    step_larger=int((step[1:, j] > direct[1:, j]).sum()),
                    direct_larger=int((step[1:, j] < direct[1:, j]).sum()),
                    tied=int((step[1:, j] == direct[1:, j]).sum()),
                )
            )
    return rows


def reports(reference, stats):
    study = Panel(*(reference[k] for k in ("count", "envelope", "reference", "price", "valid")))
    check(study.valid.all())
    data = [("scores", []), ("paired", []), ("joint", [])]
    rows = dict(data)
    scores = {}
    for m in MODES:
        pair = [tuple(stats[k + "_" + key(m, s)] for k in COMPONENTS) for s in (0, 1)]
        x, y, h = study.summary(BUDGET, *pair)
        for k, r in zip(rows, ([x], y, h), strict=True):
            rows[k].extend(dict(mode=m, **item) for item in r)
        scores[m] = pair[0][0][:, :4]
    uses = np.stack([stats["bill_" + key(m, s)] for m, s in CASES])
    target = study.count[:, 0].astype(int) * BUDGET // 2048
    check((uses == target).all(), "unequal paid work")
    rows["effects"] = reselect(*(scores[m] for m in MODES), study.count)
    hist = []
    for s in (0, 1):
        for k in COMPONENTS:
            a = stats[k + "_" + key("solve", s)]
            b = reference[f"{k}_{BUDGET}_{s}"]
            check(a.shape == b.shape)
            e = abs(a.astype(float) - b.astype(float))
            hist.append(
                dict(
                    shuffle=s,
                    metric=k,
                    changed=int((e.reshape(len(e), -1).max(1) > 1.0e-9).sum()),
                    maximum=float(np.max(e)),
                )
            )
    rows["history"] = hist
    return rows
