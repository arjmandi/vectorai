"""First source only, frozen observations. No additional fits."""

import json
from time import perf_counter as clock

import numpy as np
import torch
from angular_wire import read
from counter_packets import filename
from margin_report import shared
from reach_box import Reach, bounds
from relation_law import Flow
from surface_fit import ROOT

from common import save_json, verify


def first(p, public, c, i=0, side="before"):
    t = json.loads((ROOT / "counter-screen.json").read_text())
    spec = next(x for x in t["records"] if x["i"] == i and x["cap"] == c)[side]
    w = verify(filename(i, c, side), spec["digest"]).read_bytes()
    pkt = read(w, p)
    f = Flow(pkt, p, public, dtype=torch.float64)
    box = Reach(f)
    focus = np.zeros(len(box.local), bool)
    focus[[d["i"] for d in spec["diagnostics"]]] = True
    return box, focus


def main():
    torch.set_num_threads(1)
    p, public = shared()
    reports = []
    for c in (768, 896):
        begin = clock()
        box, mask = first(p, public, c)
        for stage in range(5):
            details = {}
            if stage == 1:
                box.step_counts()
            elif stage > 1:
                details = box.step_trim()
            item = dict(
                c=c,
                stage=stage,
                sites=bounds(box),
                edits=bounds(box, mask),
                seconds=clock() - begin,
                **details,
            )
            print(
                c,
                stage,
                item["sites"],
                item["edits"]["pass_count"],
                round(item["seconds"], 2),
                flush=True,
            )
            reports.append(item)
    save_json(ROOT / "reach-pilot.json", reports)


if __name__ == "__main__":
    main()
