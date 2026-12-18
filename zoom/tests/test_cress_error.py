import numpy as np

from experiments.cress_error import compare
from src.cress_kg import KERNELS


def test_reselection_and_denominator():
    rows = []
    for h in range(2):
        for j, k in enumerate(KERNELS):
            for depth in ("0", "1", "3", "8"):
                for t in ("hit", "f1"):
                    val = [4, 2, 0 if not h else 2, 2 if not h else 0, 4, 4][j]
                    nodes = h + 1
                    rows.append(
                        dict(
                            book=str(h),
                            kernel=k,
                            target=t,
                            depth=depth,
                            questions=30,
                            empty=0,
                            remaining=nodes,
                            squared=val,
                            centered=val / 2,
                            abs=val,
                            avg1=val,
                            avg2=val,
                        )
                    )
    x = compare(rows, np.array([[1, 1], [2, 0], [0, 2]]))
    assert len(x) == 240
    c = next(
        r
        for r in x
        if r["metric"] == "rmse" and r["method"] == "power" and r["against"] == "simple"
    )
    assert c["unseen"] == 3 and c["other"] == 100 * np.sqrt(2 / 3)
    assert c["hi"] < c["gain"] < 0
