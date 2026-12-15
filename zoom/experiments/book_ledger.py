"""Exact progressive book reads with priced cross-encoder witnesses and a hindsight lower bound."""

import sys

import numpy as np

from src.checklist import bounds
from src.viewplan import mass

from .common import write
from .hop_policy import VIEWS, Panel
from .ledger import compare


def run(task, part):
    small = part.endswith("1")
    panel = Panel(task, part.rstrip("1"), small)
    rows, details = [], []
    for name in ("small",) if small else ("small", "large", "both"):
        panel.inputs(name)
        a, low, high, x = panel.values
        for cap in (0.5, np.inf):
            lo, hi, _ = bounds(a, low, high, cap)
            truth = mass(np.clip(x, a - cap, a + cap))
            result, tails = compare(
                f"{name}_{cap}", lo, hi, truth, panel.terminal, orders=(VIEWS, (8, 3, 1, 5))
            )
            rows.extend(result)
            details.extend(tails)
            write(task + "_ledger_" + part, rows)
            write(task + "_ledger_" + part + "_tails", details)


if __name__ == "__main__":
    task = sys.argv[1]
    assert task in ("hop", "volume")
    for part in sys.argv[2:]:
        assert part in ("val", "val1", "test")
        run(task, part)
