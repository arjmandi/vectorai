"""Explain the discrepancy between estimated and realized utility without revising choices."""

import numpy as np

from src.referral import PRIMARY, allocation
from src.referral_grade import probabilities
from src.revision_audit import aggregate, finite_case, split
from src.vertex_study import verify

from .common import write
from .revision_grade import read


def main():
    for k in ("RESULTS", "CHECKPLAN", "CHECKCODE"):
        verify("REVISION-" + k + ".sha256")
    data, _, menus, meta, gold, _, views = read()
    pairs = [split(a, b, g) for a, b, g in zip(menus["local"], menus["full"], gold, strict=True)]
    factors, values = map(np.stack, zip(*pairs, strict=True))
    n = len(data)
    charges = {
        name: probabilities(n, p, allocation(n, PRIMARY)) for name, p in meta["orders"].items()
    }
    charges.update(full=np.ones(n), others=1.0 - charges["value"])
    panels = []
    movements = []
    for method, w in charges.items():
        for panel, ids in views.items():
            items, totals = aggregate(factors, values, w * ids)
            panels.append(dict(method=method, panel=panel, **totals))
            movements.extend(dict(method=method, panel=panel, **r) for r in items)
    write("revision_identity", panels)
    write("revision_movements", movements)
    write("revision_binary", finite_case())
    print(n, values[:, 3].sum(), values[:, 4].max(), flush=True)


if __name__ == "__main__":
    main()
