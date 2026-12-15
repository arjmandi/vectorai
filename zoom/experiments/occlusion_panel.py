"""Replay the numerical inputs and responses from distinct files in the original order."""

import sys

import numpy as np

from src.edge_data import inputs
from src.edge_reader import Packing, pack
from src.occlusion import DEPTHS, THRESHOLD
from src.occlusion_scores import accounts, metrics, targets
from src.occlusion_scores import combine as join
from src.occlusion_view import combine, opportunities

from .common import write
from .edge_fit import margins
from .occlusion_field import read
from .occlusion_write import checkpoint, part, where


def split_data(job, size=None, with_teacher=True):
    if job not in ("dev", "test", "pilot"):
        raise ValueError("Invalid intervention")
    if job == "test":
        for key in ("OCCLUSION-PLAN", "OCCLUSION-READY"):
            checkpoint(key)
    split = "dev" if job == "pilot" else job
    ptr, raw = margins(split)
    docs = inputs(split)
    n = (6 if job == "pilot" else len(docs)) if size is None else size
    if n > len(docs) or not (n == 6 or n == len(docs) or n > 0 and n % 10 == 0):
        raise ValueError("Replay complete chunks")
    panels, refs = [], []
    for i in range(0, n, 10):
        stop = min(n, i + 10)
        curves = read(job, i, stop)
        batch = []
        for j in range(i, stop):
            b = pack(docs[j], Packing())
            p = opportunities(
                docs[j],
                b,
                raw[ptr[j] : ptr[j + 1]],
                curves[j - i],
                j,
                ptr[j],
                limit=2 if job == "pilot" else None,
            )
            batch.append(p)
        panel = combine(batch)
        panels.append(panel)
        if with_teacher:
            with np.load(part(where(job), i)) as records:
                refs.append(targets(panel, records))
    all_rows = combine(panels).check()
    answers = join(refs).verify(all_rows) if with_teacher else None
    return all_rows, answers


def base(p, ref):
    empty = np.zeros(p.size, bool)
    rows = []
    for d in [None, *DEPTHS]:
        change = (
            np.zeros(len(p.keys), bool)
            if d is None
            else (ref.margins[d] > THRESHOLD) != (p.raw > THRESHOLD)
        )
        counts = accounts(p, ref, change, p.costs["pairs"] > 0 if d == 12 else empty, d)
        rows.append(
            dict(
                policy="copy" if d is None else f"last{d}",
                total=p.size,
                candidates=len(p.keys),
                possible=int(p.costs["pairs"].sum() * 96),
                outside=0 if d is None else int(ref.outside[d].sum()),
                **metrics(counts),
            )
        )
    return rows


if __name__ == "__main__":
    data, full = split_data(*([sys.argv[1]] + list(map(int, sys.argv[2:]))))
    report = base(data, full)
    for result in report:
        print(result)
    if len(sys.argv) == 2:
        write("occlusion_" + sys.argv[1] + "_direct", report)
