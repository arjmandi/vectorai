"""Separate geometric resolution from a paid decision. Do not rank using labels."""

import sys
from time import perf_counter as clock

import numpy as np

from src.access_rank import blocks, invoice
from src.purchase_cert import conflicts
from src.rank_bracket import SPLITS, bracket

from .access_eval import load
from .common import write
from .forum_index import DEV, TEST
from .rank_select import masks, record


def report(panel):
    if panel not in ("pilot", "dev", "test"):
        raise ValueError(panel)
    net, _ = load()
    a, b = net.off[0], net.on[0]
    rows = []
    for name in DEV[:1] if panel == "pilot" else DEV if panel == "dev" else TEST:
        x, p, y, ref = record(name)
        fee = x.bcost
        scale = fee**0.5
        budget = invoice(fee, 0.5)
        for scheme in SPLITS:
            for bins in (
                (16, 128, 512, 0)
                if scheme != "impact"
                else (1, 4, 16, 32, 64, 96, 128, 256, 512, 1024, 2048, 4096, 0)
            ):
                t = clock()
                left, right, count = bracket(p, a, b, bins, scheme)
                elapsed = clock() - t
                midpoint = 0.5 * (left + right)
                paid = masks(midpoint, fee)
                low, high = left / scale, right / scale
                possible = []
                sizes = []
                for s, c in zip(blocks(len(p)), budget, strict=True):
                    bad = conflicts(
                        low[s].ravel(), high[s].ravel(), fee[s].ravel(), c, paid[s].ravel()
                    )
                    possible.append(bad.reshape(-1, fee.shape[1]))
                    sizes.append(bad.sum())
                risk = np.vstack(possible)
                interval = right - left
                drift = np.maximum(0.0, np.maximum(left - y, y - right))
                err = abs(midpoint - y)
                rows.append(
                    dict(
                        name=name,
                        scheme=scheme,
                        bins=bins,
                        n=len(p),
                        seconds=elapsed,
                        cells=count.sum(),
                        mean_cells=count.mean(),
                        width=interval.mean(),
                        max_width=interval.max(),
                        mae=err.mean(),
                        maximum=err.max(),
                        missed=(drift > 1.0e-10).sum(),
                        drift=drift.max(),
                        changes=(paid != ref).sum(),
                        questions=(paid != ref).any(1).sum(),
                        top=(y.argmax(1) != midpoint.argmax(1)).sum(),
                        potential=risk.sum(),
                        exposed=risk.any(1).sum(),
                        ambiguous=np.count_nonzero(sizes),
                        queues=len(sizes),
                    )
                )
                if not bins:
                    break
            print(name, scheme, len(rows), flush=True)
        write(f"rank_mesh_{panel}", rows)
    if any(v["missed"] or (not v["bins"] and v["maximum"] > 1.0e-10) for v in rows):
        raise ArithmeticError("Enclosure disagreement")


if __name__ == "__main__":
    report(sys.argv[1])
