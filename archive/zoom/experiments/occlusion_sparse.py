"""Check compact head evaluations against the original dense frozen-state response."""

import sys
from time import perf_counter

import numpy as np
import torch

from src.edge_data import inputs
from src.edge_reader import Packing, Reader, pack
from src.occlusion import THRESHOLD
from src.occlusion import write as raw_read
from src.occlusion_scores import targets
from src.occlusion_sparse import all_omissions
from src.occlusion_view import combine, opportunities

from .common import write
from .edge_fit import margins
from .occlusion_field import read
from .occlusion_write import checkpoint, part, where


def audit(job, size=None):
    if job not in ("pilot", "dev", "test"):
        raise ValueError("Check panel")
    if job == "test":
        for key in ("OCCLUSION-PLAN", "OCCLUSION-READY"):
            checkpoint(key)
    split = "dev" if job == "pilot" else job
    ptr, raw = margins(split)
    records = inputs(split)
    until = 6 if job == "pilot" else (size or len(records))
    limit = 2 if job == "pilot" else None
    clock = []
    torch.set_num_threads(1)
    reader = Reader()
    for start in range(0, until, 10):
        stop = min(until, start + 10)
        fields = read(job, start, stop)
        group, scored = [], []
        for j in range(start, stop):
            block = pack(records[j], Packing())
            saved, att, current = raw_read(reader, block, (0,))
            if not np.array_equal(current.numpy(), raw[ptr[j] : ptr[j + 1]]):
                raise ValueError("Replayed writer differs")
            p = opportunities(
                records[j], block, current.numpy(), fields[j - start], j, ptr[j], limit=limit
            )
            a = perf_counter()
            estimate = all_omissions(reader, block, p, saved[0], att, ptr[j], limit)
            clock.append(
                dict(article=j, claims=len(estimate), events=p.size, seconds=perf_counter() - a)
            )
            group.append(p)
            scored.append(estimate)
        panel = combine(group)
        with np.load(part(where(job), start)) as f:
            expected = targets(panel, f).margins[0]
        offset = 0
        for j, x in enumerate(scored, start):
            reference = expected[offset : offset + len(x)]
            delta = np.abs(x - reference)
            clock[j].update(
                peak=float(delta.max(initial=0)),
                total=float(delta.sum()),
                changes=int(np.sum((reference > THRESHOLD) != (x > THRESHOLD))),
            )
            offset += len(x)
    print(
        job,
        until,
        *(sum(r[k] for r in clock) for k in ("claims", "events", "seconds", "changes")),
        max(r["peak"] for r in clock),
        flush=True,
    )
    if size is None:
        write("occlusion_" + job + "_compact", clock)


if __name__ == "__main__":
    audit(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
