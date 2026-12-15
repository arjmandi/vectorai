"""Deposit the numerical requests, then rederive each decision certificate."""

import json
import sys
from time import perf_counter as clock

import numpy as np
import pandas as pd

from src.access_rank import invoice
from src.data import CACHE, OUT, RESULTS
from src.discount_curve import discounts
from src.harmonic_check import Adaptive
from src.harmonic_integer import replay
from src.native import extension

from .common import write
from .conserve_data import load
from .forum_index import TEST
from .harmonic_select import CARD, single
from .rank_select import record


def publish(pilot):
    single()
    a, b = load()
    scheme = json.loads(CARD.read_text())["all"]
    reader = Adaptive(32, a, b, **scheme)
    offered, masks, fees, sizes = [], [], [], []
    if not pilot:
        table = pd.read_csv(RESULTS / "harmonic_receipt.csv")
        table = table.loc[table.method == "adaptive"].set_index("task")
    for task in ("android",) if pilot else TEST:
        x, p, _, target = record(task)
        result = reader.buy(p, x.bcost, invoice(x.bcost, 0.5))
        np.testing.assert_array_equal(result.paid, target)
        if not pilot:
            t = table.loc[task]
            if (
                t.changed
                or t.orders
                or t.paid != result.paid.sum()
                or t.n != len(p)
                or t.tokens != (x.bcost * result.paid).sum()
                or t.nodes != result.examined.sum()
            ):
                raise ValueError("Mismatch with measured calls")
        offered.append(p)
        masks.append(result.paid)
        fees.append(x.bcost)
        sizes.append(len(p))
    dest = (CACHE if pilot else OUT) / "harmonic-numbers.npz"
    np.savez_compressed(
        dest,
        p=np.vstack(offered),
        paid=np.vstack(masks),
        fee=np.vstack(fees),
        sizes=np.asarray(sizes),
        a=a,
        b=b,
        d=discounts(10),
    )
    start = clock()
    extension("harmonic_integer")
    build = clock() - start
    t = clock()
    stats, rows = replay(dest)
    stats.update(wall_s=clock() - t, open_extension_s=build, bytes=dest.stat().st_size)
    print(stats)
    if not pilot:
        write("harmonic_blocks", rows)
        write("harmonic_proof", [stats])
    if stats["blocks"] != stats["certified"]:
        raise ArithmeticError("Some receipts are not proved")


if __name__ == "__main__":
    publish({"test": False, "pilot": True}[sys.argv[1]])
