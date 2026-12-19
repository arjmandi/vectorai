"""Primary and supporting comparisons for known and unseen relationship panels."""

import sys

import numpy as np

from src.absence_stats import effects
from src.data import RESULTS

from .common import write


def pairs(track):
    if track == "closed":
        return [
            ("flow_many", "previous", True),
            ("flow_many", "local_many", True),
            ("flow_many", "flow_ends", True),
            ("flow_many", "flow_one", False),
            ("flow_many", "flow_many_single", False),
            ("flow_many", "previous_tuned", False),
            ("flow_many", "roberta", False),
            ("flow_many", "flow_many_zero", False),
        ]
    if track == "open":
        return [
            ("many", "ends", True),
            ("basis_flow", "basis_local", True),
            ("basis_flow", "basis_joint", True),
            ("many", "many_single", False),
            ("many", "frozen", False),
            ("many", "roberta", False),
            ("many", "basis_flow", False),
            ("many", "many_zero", False),
            ("early_flow", "early_linear", False),
            ("mid_flow", "mid_linear", False),
        ]
    raise KeyError(track)


def run(track):
    closed = track == "closed"
    order = ["closed"] if closed else list(range(10))
    comparisons = pairs(track)
    arms = sorted({m for a, b, _ in comparisons for m in (a, b)})
    groups = dict.fromkeys(("cluster", "subject", "row") if closed else ("role", "subject", "row"))
    values = []
    for k in groups:
        groups[k] = []
    n = 0
    for fold in order:
        with np.load(RESULTS / f"absence_{fold}_paired.npz") as f:
            data = np.stack([f[method][:, :4] for method in arms], axis=1)
            values.append(data)
            for k, labels in groups.items():
                labels.append(np.arange(n, n + len(data)) if k == "row" else f[k])
            n += len(data)
    saved = []
    for i, (tag, g) in enumerate(groups.items()):
        entries = effects(arms, comparisons, values, g, seed=31161 + i)
        for r in entries:
            if r["primary"]:
                print(
                    tag,
                    r["method"],
                    r["reference"],
                    *[round(100 * r[t], 3) for t in ("diff", "adjusted_lo", "adjusted_hi")],
                    flush=True,
                )
            saved.append(dict(track=track, n=n, unit=tag, **r))
    write(f"absence_{track}_effects", saved)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        run(job)
