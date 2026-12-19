"""Retain separate bounds on low-mass alternatives when a site-total estimate failed."""

import json
import resource
from time import perf_counter as clock

import torch
from int_interval import S
from int_pilot import read_pair
from margin_report import shared
from surface_fit import ROOT

from common import save_json


def main():
    before = json.loads((ROOT / "int-pilot.json").read_text())
    begin = clock()
    torch.set_num_threads(1)
    p, public = shared()
    rows = []
    for first in before["rows"]:
        if first["success"]:
            continue
        i, side = first["i"], first["side"]
        t = clock()
        b, packet = read_pair(p, public, i, side, components=True)
        ok, trace, eps = b.run()
        rows.append(
            dict(
                i=i,
                side=side,
                n=b.n,
                digest=packet,
                success=bool(ok),
                trace=trace,
                elapsed_s=clock() - t,
                peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
        )
        print(i, side, ok, len(trace), trace[-1], round(clock() - t, 1), flush=True)
        del b
    save_json(ROOT / "int-refine.json", dict(cap=896, S=S, rows=rows, elapsed_s=clock() - begin))


if __name__ == "__main__":
    main()
