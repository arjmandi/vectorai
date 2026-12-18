"""Count independent and cumulative views without any inference or answer labels."""

import sys

import numpy as np

from src.bluebell import LEVELS
from src.guten import check
from src.lantana import positions, relative
from src.sumac_data import table
from src.velocity_store import check_seals

from .common import write
from .lantana_inputs import PARTS, compare
from .lantana_read import metadata

KINDS = ("standard", "small", "small_history", "progressive", "full")


def masks(codes):
    prefix = set()
    past = set()
    for c in codes:
        c = int(c)
        prefix.add(c)
        short = {0, c}
        for j in positions(c):
            short.update([1 << j, c ^ (1 << j)])
        past |= short
        full = set(map(int, relative(c)))
        check(len(short) == min(len(full), 2 * c.bit_count() + 2) and past | prefix <= full)
        yield tuple(tuple(sorted(s)) for s in (prefix, short, short | prefix, past, full))


def census(part):
    check_seals("LANTANA-COST-CODE", "LANTANA-INPUTS")
    m, p, length = metadata(part)
    items = [v for v in table("lantana_inputs") if v["part"] == part]
    data = np.zeros((len(m), 4, len(KINDS), 2), "i8")
    n = np.asarray([[int(c).bit_count() for c in row] for row in m])
    for i, seq in enumerate(m):
        for j, menu in enumerate(masks(seq)):
            for k, indices in enumerate(menu):
                data[i, j, k] = len(indices), length[p[i] + np.asarray(indices)].sum()
    out = []
    for j, w in enumerate(LEVELS):
        control = items[j]
        totals = data[:, j].sum(0)
        check(totals[0, 0] == int(control["scores"]))
        for k, cols in ((1, ("small", "small_tokens")), (-1, ("subsets", "tokens"))):
            check(tuple(totals[k]) == tuple(int(control[v]) for v in cols))
        for k, method in enumerate(KINDS):
            counts = data[:, j, k, 0]
            out.append(
                dict(
                    part=part,
                    width=w,
                    menu=method,
                    n=len(m),
                    complete=int((counts == data[:, j, -1, 0]).sum()),
                    at_most_three=int((n[:, j] <= 3).sum()),
                    sequences=totals[k, 0],
                    tokens=totals[k, 1],
                    largest=counts.max(),
                    q90=int(np.quantile(counts, 0.9, method="higher")),
                    q99=int(np.quantile(counts, 0.99, method="higher")),
                )
            )
    return out


if __name__ == "__main__":
    act = sys.argv[1]
    check(act in ("export", "verify"))
    rows = [row for part in PARTS for row in census(part)]
    if act == "export":
        write("lantana_cost", rows)
    else:
        check_seals("LANTANA-COST")
    for d, r in zip(rows, table("lantana_cost"), strict=True):
        compare(d, r)
    print("lantana_cost", act, len(rows))
