"""Screen the seven previously seen 896 B development pairs. No held inputs."""

import json
import resource
from time import perf_counter as clock

import torch
from angular_wire import read
from counter_packets import filename
from int_interval import S
from int_tube import Tube
from margin_report import shared
from relation_law import Flow
from surface_fit import ROOT

from common import save_json, verify


def read_pair(p, public, i, side, cap=896, components=False):
    raw = json.loads((ROOT / "counter-screen.json").read_text())
    spec = next(x for x in raw["records"] if x["i"] == i and x["cap"] == cap)[side]
    w = verify(filename(i, cap, side), spec["digest"]).read_bytes()
    f = Flow(read(w, p), p, public, dtype=torch.float64)
    return Tube(f, public[2], components=components), spec["digest"]


def main():
    begin = clock()
    torch.set_num_threads(1)
    p, public = shared()
    rows = []
    for i in [5, 1, 0, 2, 3, 4, 6]:
        for side in ("before", "after"):
            t = clock()
            b, packet = read_pair(p, public, i, side)
            ok, trace, eps = b.run()
            row = dict(
                i=i,
                side=side,
                n=b.n,
                digest=packet,
                success=bool(ok),
                trace=trace,
                elapsed_s=clock() - t,
                peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
            rows.append(row)
            print(i, side, ok, len(trace), trace[-1], round(row["elapsed_s"], 3), flush=True)
            del b
    save_json(ROOT / "int-pilot.json", dict(cap=896, S=S, rows=rows, elapsed_s=clock() - begin))


if __name__ == "__main__":
    main()
