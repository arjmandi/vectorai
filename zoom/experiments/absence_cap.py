"""Compute the reservation, then replay each budget without any test labels."""

import csv
import sys
from itertools import product

import numpy as np

from src.absence_cap import BUDGETS, RULES, Allocation, base, extra
from src.absence_policy import depth
from src.absence_work import identifier
from src.data import RESULTS

from .absence_gate import HEADS, Panel, fees, loader
from .absence_service import parts
from .common import write


def schedules(fold, head):
    p = Panel.read(fold, "dev", head)
    gate = loader(fold, head)
    v = gate.cutoffs(p.x, p.y, p.both, p.length)
    price = fees(fold, head)
    records = []
    for rule, budget in product(RULES, BUDGETS):
        where = base(rule)
        cut = price[where, budget]
        d = depth(*v[where], cut)
        n = int(p.length[d >= 2].sum())
        m = int(p.length[d == 3].sum())
        records.append(
            dict(
                fold=fold,
                head=head,
                name=rule,
                budget=budget,
                price=cut,
                first=n,
                second=m,
                ratio=n / (n + m) if n else 1.0,
            )
        )
    write(f"absence_{fold}_cap_{head}", records)


def load(fold, head):
    with (RESULTS / f"absence_{fold}_cap_{head}.csv").open() as f:
        return {
            (r["name"], int(r["budget"])): Allocation(
                r["name"], int(r["budget"]), float(r["ratio"]), float(r["price"])
            )
            for r in csv.DictReader(f)
        }


def ordering(examples):
    return np.argsort(
        np.asarray([identifier(t.request()) for t in examples], dtype="V32"), kind="stable"
    )


def slices(p, gate, order):
    first = gate.prediction(gate.first, p.x)
    second = gate.prediction(gate.second, p.both)
    return tuple(a[order] for a in (first, second, p.x[:, 0], p.y[:, 0], p.length))


def evaluate(a, inputs):
    levels = np.empty(len(inputs[-1]), "B")
    slack = 0
    for i, j in parts(len(levels)):
        costs = inputs[-1][i:j]
        cap = extra(costs, a.budget)
        labels = a.simulate(*(t[i:j] for t in inputs))
        levels[i:j] = labels
        residual = cap - int((labels - 1) @ costs)
        if residual < 0:
            raise ArithmeticError("Batch overrun")
        slack += residual
    return levels, slack


def run(fold, head):
    schedules(fold, head)
    panel = Panel.read(fold, "test", head)
    gate = loader(fold, head)
    order = ordering(panel.examples)
    inputs = slices(panel, gate, order)
    report = []
    table = {}
    for (name, budget), a in load(fold, head).items():
        levels, slack = evaluate(a, inputs)
        raw = np.empty_like(levels)
        raw[order] = levels
        table[name + "_" + str(budget)] = raw
        n = panel.length
        spent = int(raw @ n) * 4
        report.append(
            dict(
                fold=fold,
                head=head,
                method=name,
                budget=budget,
                n=len(n),
                available=int(n.sum() * 12),
                spent=spent,
                slack=slack * 4,
                low=int((raw == 1).sum()),
                mid=int((raw == 2).sum()),
                high=int((raw == 3).sum()),
                fraction=spent / float(12 * n.sum()),
            )
        )
    np.savez_compressed(RESULTS / f"absence_{fold}_schedule_{head}.npz", **table)
    write(f"absence_{fold}_capped_{head}", report)
    for row in report:
        if row["budget"] == 500 and row["method"] in ("reserve", "direct", "share"):
            print(row, flush=True)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        for tag in HEADS:
            run(int(job), tag)
