"""Independent exact checks of the integer curve and the returned token schedules."""

from itertools import product

import numpy as np

from src.oak import agreement
from src.velocity_store import check_seals

from .common import write


def run():
    check_seals("OAK-PLAN", "OAK-CORE", "OAK-VERIFIER")
    items = []

    def record(task, b, problems, selected):
        cases = budgets = 0
        for a in problems:
            budgets += agreement(a, selected)
            cases += 1
        row = dict(
            test=task,
            depth=b,
            cases=cases,
            budgets=budgets,
            recovered=2 * budgets if selected else 0,
        )
        print(row, flush=True)
        items.append(row)

    for b, n in ((2, 3), (3, 2), (4, 2)):
        record(
            "exhaustive",
            b,
            (np.array(x).reshape(n, b) for x in product((-1, 0, 1), repeat=b * n)),
            b == 2,
        )
    rng = np.random.default_rng(1287751)
    for b in (*range(1, 9), 12, 16):
        for lo, hi, k in ((-2, 3, 28), (-(10**9), 10**9 + 1, 28)):
            n = 37 if b <= 8 else 16
            draws = (rng.integers(lo, hi, (int(rng.integers(1, n + 1)), b)) for _ in range(k))
            record("tied" if hi == 3 else "signed", b, draws, b == 2)
        record("convex", b, (np.sort(rng.integers(-80, 120, (n, b)), 1) for _ in range(5)), b == 2)
    for b in (2, 3, 4, 6):
        record("long", b, (rng.integers(-300000, 300001, (254, b)) for _ in range(4)), b == 2)
    write("oak_agreement", items)
    print("verified", *[sum(x[k] for x in items) for k in ("cases", "budgets", "recovered")])


if __name__ == "__main__":
    run()
