"""Choose on archived development scores. Keep labels out of the width estimates."""

import csv
from time import perf_counter

import numpy as np
from scipy.special import ndtr

from src.data import RESULTS
from src.edge_data import digest
from src.last_grade import complete
from src.river import (
    PLANS,
    SIZES,
    M,
    calibration,
    choose,
    heat,
    indices_for,
    prices,
    scales,
    selected,
)
from src.vertex_data import TOTAL, ptr, titles
from src.vertex_study import verify

from .common import write
from .hop_eval import Evidence
from .role_score import file
from .volume_data import full, gold


def read(key):
    with (RESULTS / f"{key}.csv").open(newline="") as src:
        return list(csv.DictReader(src))


def chosen():
    verify("RIVER-CHOICES.sha256")
    return scales(read("river_sigma")), selected(read("river_decisions"))


def inputs(b, record):
    path = file(b)
    if int(record["book"]) != b or digest(path) != record["sha256"]:
        raise ArithmeticError("Unexpected proposals")
    with np.load(path, allow_pickle=False) as t:
        ids = t["ids"].astype("i")
        base, local = t["refit"], t["faces_local"]
    if (
        np.any(np.diff(np.sort(ids, axis=1), axis=1) <= 0)
        or ids.min() < 0
        or base.shape != ids.shape
        or local.shape != ids.shape
        or len(base) != int(record["n"])
        or base.shape[1] != M
        or not np.isfinite(base).all()
        or not np.isfinite(local).all()
    ):
        raise ArithmeticError("Invalid local panel")
    return ids, base, local


def sorted_scores(data):
    ids, base, local = data
    order = np.lexsort((ids, -base), axis=1)
    return tuple(np.take_along_axis(k, order, axis=1) for k in (base, local))


def check_law(cache, scale):
    """Diagnose changes relative to the leave-one-out and common thresholds."""
    rows = []
    for b, data in cache.items():
        fixed, actual = sorted_scores(data)
        for k in SIZES:
            a, z = fixed[:, k - 1 : k], fixed[:, k : k + 1]
            for label, point in (
                ("one", np.where(np.arange(M) < k, z, a)),
                ("dual", 0.5 * (a + z)),
            ):
                inside = fixed >= point
                # Excess includes no linear drift. Empirical mean shift is reported separately.
                crossing = np.where(inside, actual < point, actual > point)
                over = np.maximum(0, np.where(inside, point - actual, actual - point))
                hinge = np.maximum(0, actual - point) - np.maximum(0, fixed - point)
                for shape, s in scale.items():
                    gap = np.abs(fixed - point)
                    predicted = ndtr(-gap / s)
                    expected = heat(gap, s)
                    rows.append(
                        dict(
                            book=b,
                            k=k,
                            rule=label,
                            shape=shape,
                            requests=len(actual),
                            candidates=actual.size,
                            bias=float((actual - fixed).mean()),
                            absolute=float(np.abs(actual - fixed).mean()),
                            rms=float(np.sqrt(np.mean((actual - fixed) ** 2))),
                            predicted=predicted.sum(),
                            crossed=int(crossing.sum()),
                            expected=expected.sum(),
                            excess=over.sum(),
                            hinge=hinge.sum(),
                            squared=((predicted - crossing) ** 2).mean(),
                            absolute_hinge_error=np.abs(hinge.sum(1) - expected.sum(1)).mean(),
                        )
                    )
    return rows


def buy(b, data, widths):
    ids, base, local = data
    lengths = np.diff(ptr(b))[ids]
    n, m = len(ids), len(PLANS)
    count = np.zeros((n, m, 2), "i")
    keys = np.empty((n, m, 8), "i")
    for i, (row, old, updated, cost) in enumerate(zip(ids, base, local, lengths, strict=True)):
        options = {k: prices(old, row, s) for k, s in widths.items()}
        for j, p in enumerate(PLANS.values()):
            order, offers = options[p.width]
            ids_ = indices_for(p, order, offers, row, cost)
            y = old.copy()
            y[ids_] = updated[ids_]
            keys[i, j] = row[np.lexsort((row, -y))[:8]]
            count[i, j] = len(ids_), cost[ids_].sum()
    return keys, count


def main():
    start = perf_counter()
    for name in ("RIVER-PLAN", "RIVER-MATH", "ROLES-VAL"):
        verify(name + ".sha256")
    if set(titles("val")) & set(titles("test")):
        raise ArithmeticError("Study groups must be disjoint")
    data = {b: inputs(b, r) for b, r in zip(titles("val"), read("role_val_records"), strict=True)}
    ordered = [sorted_scores(t) for t in data.values()]
    delta = np.vstack([v - x for x, v in ordered])
    if len(delta) != TOTAL["val"][0]:
        raise ArithmeticError("Unexpected sample count")
    rows = calibration(delta)
    write("river_sigma", rows)
    scale = scales(rows)
    write("river_val_law", check_law(data, scale))
    # Read labels only after determining all addresses and charges.
    calls = {b: buy(b, t, scale) for b, t in data.items()}
    blocks = []
    for b, (keys, work) in calls.items():
        e = Evidence(full(b), gold(b))
        h = []
        for j in range(len(PLANS)):
            hit = complete(keys[:, j, :3], e)[:, 1]
            good = complete(keys[:, j], e)[:, 0]
            h.append(np.column_stack((hit, good, work[:, j])).mean(0))
        blocks.append(h)
    values = np.asarray(blocks).mean(0)
    menu = {
        name: dict(name=name, hit=h, complete=c, depth=d, positions=p)
        for name, (h, c, d, p) in zip(PLANS, values, strict=True)
    }
    write("river_val_options", list(menu.values()))
    choices = choose(menu)
    write("river_decisions", choices)
    print(rows[0], flush=True)
    for name in ("lead_0", "lead_32", "lead_512", *(p.name for p in selected(choices))):
        print(menu[name], flush=True)
    print("seconds", round(perf_counter() - start, 3), flush=True)


if __name__ == "__main__":
    main()
