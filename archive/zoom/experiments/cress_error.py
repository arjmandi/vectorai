"""Development forecast error. Precision refers to post-purchase scores, not grades."""

import sys

import numpy as np

from src.azalea_compare import DRAWS, SEED, weights
from src.cress_kg import KERNELS
from src.cress_store import table
from src.guten import check
from src.velocity_store import check_seals

from .common import write


def metrics(values, ids, draw, depth, target):
    d = np.array(
        [
            [
                float(values[(i, k, target, depth)][field])
                for field in (
                    "questions",
                    "empty",
                    "remaining",
                    "squared",
                    "centered",
                    "abs",
                    "avg1",
                    "avg2",
                )
            ]
            for i in ids
            for k in KERNELS
        ]
    ).reshape(len(ids), len(KERNELS), 8)
    check(np.all(d[:, :, :3] == d[:, 0:1, :3]) and np.all(d[:, :, 1] == 0))
    counts = (draw @ d.reshape(len(ids), -1)).reshape(len(draw), len(KERNELS), 8)
    n, _, nodes, x, y, z, u, v = np.moveaxis(counts, -1, 0)
    return dict(
        rmse=np.sqrt(x / nodes),
        centered=np.sqrt(y / nodes),
        mae=z / nodes,
        macro_mae=u / n,
        macro_rmse=np.sqrt(v / n),
    ), int(nodes[0, 0])


def compare(rows, draw):
    keys = ("book", "kernel", "target", "depth")
    data = {tuple(t[k] for k in keys): t for t in rows}
    ids = tuple(dict.fromkeys(t["book"] for t in rows))
    check(len(ids) == draw.shape[1] and len(rows) == len(data) == len(ids) * len(KERNELS) * 8)
    results = []
    for target in ("f1", "hit"):
        for depth in ("0", "1", "3", "8"):
            scores, n = metrics(data, ids, draw, depth, target)
            for metric, loss in scores.items():
                direct = np.column_stack([loss[:, 0], loss[:, 2:]]).min(1)
                for j, k in enumerate(KERNELS[1:], 1):
                    for tag, base in (("independent", loss[:, 0]), ("simple", direct)):
                        if tag == "simple" and j != 1:
                            continue
                        diff = (base - loss[:, j]) * 100
                        lo, hi, a, b = np.quantile(
                            diff[1:], [0.025, 0.975, 0.025 / 12, 1 - 0.025 / 12]
                        )
                        results.append(
                            dict(
                                target=target,
                                depth=depth,
                                metric=metric,
                                method=k,
                                against=tag,
                                books=len(ids),
                                questions=len(ids) * 30,
                                unseen=n,
                                ours=loss[0, j] * 100,
                                other=base[0] * 100,
                                gain=diff[0],
                                lo=lo,
                                hi=hi,
                                sim_lo=a,
                                sim_hi=b,
                                draws=len(draw) - 1,
                                seed=SEED,
                            )
                        )
    return results


def main(action):
    check(action in ("export", "replay"))
    check_seals(
        "CRESS-CHECKS",
        "CRESS-CHECK-CODE",
        "CRESS-KG-CODE",
        "CRESS-ERROR-CODE",
        "AZALEA-REPORT-CODE",
    )
    rows = compare(table("innovations"), weights(16))
    check(all(x["draws"] == DRAWS and (x["depth"] != "0" or x["gain"] == 0.0) for x in rows))
    if action == "export":
        write("cress_error", rows)
    for row, ref in zip(rows, table("error"), strict=True):
        check(row.keys() == ref.keys())
        for k, v in row.items():
            if str(v) != ref[k]:
                check(np.isclose(float(v), float(ref[k]), rtol=1.0e-10, atol=1.0e-9))
    print("verified", action, len(rows), DRAWS)


if __name__ == "__main__":
    main(sys.argv[1])
