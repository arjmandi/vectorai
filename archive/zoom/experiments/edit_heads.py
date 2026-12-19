"""Measure word interactions on the extra calibration papers in the reference environment."""

import csv
import json
import time

import torch

from .ladder_field import CACHE, RESULTS, Reads, process


def run():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    engine = Reads()
    out = []
    start = time.perf_counter()
    for part in ("ladder_edit1", "ladder_edit2", "ladder_edit3"):
        rows = json.loads((CACHE / f"sci-{part}.json").read_bytes())
        for lo in range(0, len(rows), 12):
            stats = process(engine, part, lo, rows[lo : lo + 12])
            out.append(stats)
            if lo % 60 == 0 or lo + 12 >= len(rows):
                print(part, lo, stats["pairs"], round(time.perf_counter() - start, 1), flush=True)
                with (RESULTS / "edit_heads.csv").open("w") as f:
                    writer = csv.DictWriter(f, fieldnames=out[0].keys())
                    writer.writeheader()
                    writer.writerows(out)


if __name__ == "__main__":
    run()
