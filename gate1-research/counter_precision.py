"""Forward consistency and derivative audit on the first development pair, both budgets."""

import json
import resource
from time import perf_counter as clock

import torch
from angular_wire import read
from counter_packets import filename
from margin_report import shared
from relation_audit import pair
from relation_law import Flow
from surface_fit import ROOT

from common import save_json, verify


def compare(x, y, positions):
    x = x.double()
    diff = x - y
    changes = x.argmax(1) != y.argmax(1)
    return dict(
        relative=float(diff.norm() / y.norm()),
        maximum=float(diff.abs().max()),
        winner=int(changes.sum()),
        edited=int(changes[positions].sum()),
        minimum=float(x.min()),
        mass_error=float((x.sum(1) - 1.0).abs().max()),
    )


def main():
    start = clock()
    torch.set_num_threads(1)
    p, public = shared()
    stages = json.loads((ROOT / "counter-screen.json").read_text())
    rows = []
    for rec in stages["records"]:
        i, c = rec["i"], rec["cap"]
        if i != 0:
            continue
        for side in ("before", "after"):
            data = rec[side]
            positions = [d["i"] for d in data["diagnostics"]]
            w = verify(filename(i, c, side), data["digest"]).read_bytes()
            pkt = read(w, p)
            full = Flow(pkt, p, public, dtype=torch.float64)
            small = Flow(pkt, p, public)
            test = pair(full, site=positions[0])
            cases = {}
            with torch.inference_mode():
                ref = full.integrate(steps=64)
                for f, steps in ((small, 4), (small, 8), (full, 32)):
                    t = clock()
                    out = f.integrate(steps=steps)
                    cases[steps] = dict(**compare(out, ref, positions), seconds=clock() - t)
            rows.append(
                dict(
                    i=i,
                    cap=c,
                    side=side,
                    n=len(pkt["g"]),
                    packet=data["digest"],
                    coupling=test,
                    steps=cases,
                )
            )
            print(c, side, cases[4], flush=True)
    save_json(
        ROOT / "counter-precision.json",
        dict(
            rows=rows,
            elapsed_s=clock() - start,
            writer_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()
