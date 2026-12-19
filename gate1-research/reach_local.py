"""Check whether keeping the actual spatial attention constraints matters on the first pair."""

from time import perf_counter as clock

import torch
from margin_report import shared
from reach_attention import AtPosition
from reach_box import bounds
from reach_pilot import first
from surface_fit import ROOT

from common import save_json


def main():
    torch.set_num_threads(1)
    p, public = shared()
    out = []
    for c in (896, 768):
        t = clock()
        box, mask = first(p, public, c)
        box.step_counts()
        for _ in range(3):
            box.step_trim()
        for j in range(4):
            detail = {}
            if j:
                a = AtPosition(box)
                detail = a.refine(4.0)
            row = dict(
                c=c, j=j, sites=bounds(box), edits=bounds(box, mask), seconds=clock() - t, **detail
            )
            out.append(row)
            print(
                c,
                j,
                row["sites"]["pass_count"],
                row["edits"]["pass_count"],
                round(row["seconds"], 2),
                detail,
                flush=True,
            )
    save_json(ROOT / "reach-local.json", out)


if __name__ == "__main__":
    main()
