"""Grade only after all the new width choices and the fixed alternatives are locked."""

import numpy as np

from src.breadth import METHODS as FIXED
from src.edge_data import digest
from src.extent import BASE, BUDGET, LAST, METHODS
from src.extent_grade import FIELDS, comparisons, fixed_choices, grade, ideal, static
from src.reciprocal_grade import populations
from src.vertex_study import verify

from .breadth_grade import gather
from .common import write
from .extent_read import EXTRA, FILE
from .rooted_data import tab

ADAPT = (*METHODS, *("field" + str(k) for k in EXTRA))


def crossing(a):
    indices = np.flatnonzero(a)
    return BUDGET[indices[0]] if len(indices) else 0


def main():
    for k in ("PLAN", "FIT-PLAN", "CODE", "FIT", "READ-CODE", "READ", "GRADE-CODE"):
        verify(f"EXTENT-{k}.sha256")
    verify("BREADTH-RESULTS.sha256")
    if digest(FILE) != tab("extent_display")[0]["sha256"]:
        raise ArithmeticError("Different bills")
    with np.load(FILE) as f:
        orders = {k: f[k] for k in ADAPT}
        book = f["book"]
        if set(f.files) != set(orders) | {"book"}:
            raise ValueError("Missing comparisons")
    batch = gather()
    if not np.array_equal(batch["book"], book) or not np.array_equal(
        np.unique(book), np.arange(24, 44)
    ):
        raise ValueError("Unpaired works")
    masks = populations(batch)
    if len(book) != 1953 or sum(masks["primary"]) != 1861 or sum(masks["four"]) != 480:
        raise ValueError("Wrong populations")
    frozen = {}
    counts = {}
    for k in FIXED:
        a, c = grade(batch["rank_" + k], np.arange(1, LAST + 1)[None, :], book, masks)
        frozen[k] = a
        counts[k] = c[BASE - 1 :]
    for r in tab("breadth_curves"):
        k = r["method"]
        d = int(r["depth"])
        j = 0 if r["subset"] == "primary" else 2
        if d < BASE:
            continue
        if (
            counts[k][d - BASE, j // 2] != int(r["hits"])
            or np.max(
                abs(
                    frozen[k][:, d - 1, j : j + 2].mean(0)
                    - [float(r["complete"]), float(r["fraction"])]
                )
            )
            > 1e-12
        ):
            raise ArithmeticError("Baseline failed")
    common, work = static(frozen)
    target = frozen["paid"][:, -1, :4].mean(0)
    print("target", target, flush=True)
    by_name = {k: a[:, BASE - 1 :] for k, a in frozen.items()}
    bills = []
    for k, width in orders.items():
        by_name[k], counts[k] = grade(batch["rank_incoming"], width, book, masks)
        if not (
            np.array_equal(width.sum(0), len(width) * BUDGET)
            and np.array_equal(by_name[k][:, [0, -1]], by_name["incoming"][:, [0, -1]])
            and np.min(np.diff(by_name[k], axis=1)) >= -1e-11
        ):
            raise ArithmeticError("Broken budget or view guarantee")
        for subset in ("all", "primary", "four", "one", "all_four"):
            use = masks[subset]
            for d in (8, 16, 32, 64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512):
                p = width[use, d - BASE]
                q = np.quantile(p, (0.05, 0.5, 0.95))
                bills.append(
                    dict(
                        method=k,
                        subset=subset,
                        depth=d,
                        n=len(p),
                        places=p.sum(),
                        mean=p.mean(),
                        floor=(p == BASE).sum(),
                        full=(p == LAST).sum(),
                        min=p.min(),
                        p05=q[0],
                        median=q[1],
                        p95=q[2],
                        max=p.max(),
                    )
                )
    if not np.array_equal(by_name["incoming"], by_name["field1"]):
        raise ArithmeticError("Single request parity")
    by_name["by_book"] = work
    interval = comparisons(by_name)
    mean = {k: v.mean(0) for k, v in by_name.items()}
    mean["common"] = common
    table = []
    levels = []
    for k, v in mean.items():
        for i, d in enumerate(BUDGET):
            c = counts[k][i] if k in counts else (-1,) * 3
            table.append(
                dict(
                    method=k,
                    depth=d,
                    hits=c[0],
                    hits4=c[1],
                    hits1=c[2],
                    **dict(zip(FIELDS, v[i], strict=True)),
                )
            )
        for tol in (0.0, 0.01):
            beat = v[:, :4] >= target - tol - 1e-12
            levels.append(
                dict(
                    method=k,
                    tolerance=tol,
                    joint=crossing(beat.all(1)) if k in counts else -1,
                    **{t: crossing(beat[:, i]) for i, t in enumerate(FIELDS[:4])},
                )
            )
        if k in ADAPT or k in ("incoming", "common", "by_book"):
            print(
                k,
                levels[-2]["joint"],
                levels[-1]["joint"],
                np.round(v[[32 - BASE, 128 - BASE, 256 - BASE], :4] * 100, 2).tolist(),
                flush=True,
            )
    limits = []
    mixtures = []
    for system in (*fixed_choices(frozen, book, masks), ideal(batch["rank_incoming"], book, masks)):
        for t in (0.0, 0.01):
            row, selection = system.minimize(target, t)
            print(row["category"], t, row["mean"], row["lower"], flush=True)
            limits.append(row)
            if system.category == "common":
                for i in np.flatnonzero(selection > 1e-12):
                    j, w = divmod(i, len(BUDGET))
                    mixtures.append(
                        dict(tolerance=t, method=FIXED[j], width=BUDGET[w], share=selection[i])
                    )
    write("extent_curves", table)
    write("extent_levels", levels)
    write("extent_costs", bills)
    write("extent_effects", interval)
    write("extent_limits", limits)
    write("extent_mixtures", mixtures)


if __name__ == "__main__":
    main()
