"""Reapply the same interventions after whitening the continuous measurements on development."""

from time import perf_counter as clock

import numpy as np
from drop_pilot import DIV, capacity, summary
from drop_planes import angles, calibrate, inputs, prepared, responses
from surface_fit import ROOT

from common import save_json


def main():
    tok, p, d = inputs()
    cases = prepared(tok)
    bank = calibrate(angles(p, d, 1.0), 6.0)
    records = []
    for i, (doc, z) in enumerate(cases):
        t = clock()
        g, u = z["g"], z["u"]
        score = responses(g, u, d, bank)
        row = dict(i=i, uid=doc.uid, n=len(g), group=doc.group, rates={})
        for b, slope in [(13, 12.0), (16, 6.0), (2048, 6.0)]:
            data = summary(g, score, u, doc.ids, capacity(len(g), b), bank, d, slope)
            data["slope"] = slope
            row["rates"][str(b)] = data
        row["elapsed_s"] = clock() - t
        records.append(row)
        print(i, round(row["elapsed_s"], 2), flush=True)
    for b in (13, 16, 2048):
        rows = [r["rates"][str(b)] for r in records]
        print(b, sum(r["row"] for r in rows), flush=True)
        for div in DIV:
            a = [r["profiles"][str(div)] for r in rows]
            print(
                div,
                {name: sum(v["gain"][name]["correct"] for v in a) for name in a[0]["gain"]},
                flush=True,
            )
    assert np.sum([r["n"] for r in records]) == 5451
    save_json(ROOT / "drop-refit.json", records)


if __name__ == "__main__":
    main()
