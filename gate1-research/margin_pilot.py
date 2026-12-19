"""Seen diagnostic, from immutable original packets."""

import json

import numpy as np
from factor_lab import ROOT, clock, heads, isolated
from held import DEST, RECORDS
from margin import repair
from panel import SOURCES, TMP, docs

from common import save_json, verify
from machine import observations
from phase_score import observe


def main():
    head, word = heads()
    inputs = json.loads((ROOT / "inputs.json").read_text())["sources"]
    result = {}
    with isolated("factor_code") as client:
        for i in SOURCES:
            for d in docs(i):
                if d.order not in ("mixed", "edit42"):
                    continue
                truth = observations.prepare(d, word)
                y = np.load(verify(TMP / f"{d.key}.npy", inputs[d.key]["sha256"]))
                records = json.loads((DEST / f"{d.key}.json").read_text())
                for m in ("factor_ode", "factor_linear", "factor_direct"):
                    base = records[m]
                    wire = verify(RECORDS / d.key / m, base["sha256"]).read_bytes()
                    t = clock()
                    out, trace = repair(y, head, wire)
                    seconds = clock() - t
                    pred = client.request(out)
                    after, _ = observe(pred, truth)
                    result[d.key + "/" + m] = dict(
                        source=i,
                        order=d.order,
                        method=m,
                        trace=trace,
                        seconds=seconds,
                        before={k: base[k] for k in after},
                        after=after,
                    )
        save_json(ROOT / "margin-pilot.json", result)
    for o in ("mixed", "edit42"):
        for m in ("factor_ode", "factor_linear", "factor_direct"):
            a = [r for r in result.values() if r["method"] == m and r["order"] == o]
            print(
                o,
                m,
                [
                    (sum(2520 - v[s]["strict"] for v in a), sum(v[s]["clauses"] for v in a))
                    for s in ("before", "after")
                ],
            )


if __name__ == "__main__":
    main()
