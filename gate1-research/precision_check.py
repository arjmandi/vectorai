"""Previously evaluated records only. Separate truncation, change of decoder and rounding."""

import json

import numpy as np
from factor_lab import ROOT, fc, heads, law
from held import DEST, RECORDS
from panel import ORDERS, SOURCES, TMP, docs

from common import save_csv, save_json, verify
from machine import observations
from phase_score import observe, oracle


def main():
    head, word = heads()
    sources = json.loads((ROOT / "inputs.json").read_text())["sources"]
    allrows = []
    for i in SOURCES:
        for doc in docs(i):
            name = doc.key
            target = np.load(verify(TMP / f"{name}.npy", sources[name]["sha256"]))
            result = json.loads((DEST / f"{name}.json").read_text())["factor_ode"]
            wire = verify(RECORDS / name / "factor_ode", result["sha256"]).read_bytes()
            g, ids, coef, f = fc.read(wire)
            truth = observations.prepare(doc, word)
            proj = g.expand(ids, g.analyze(target)[ids])
            unrounded = law.endpoint(g.expand(ids, g.fit(target, ids, f)), f)
            pred = law.endpoint(g.expand(ids, coef), f)
            base = oracle(target, head, word)
            arrays = []
            for key, x in (("projection", proj), ("float", unrounded), ("wire", pred)):
                read = oracle(x, head, word)
                scores, verified = observe(read, truth)
                row = dict(
                    source=i,
                    order=doc.order,
                    stage=key,
                    bits=result["bits"],
                    membership=result["membership"],
                    sse=float(np.sum((x - target) ** 2)),
                    **scores,
                )
                allrows.append(row)
                arrays.append(
                    (
                        (base["fields"] == read["fields"]).all(1),
                        (base["slots"] == read["slots"]).all(1),
                        verified.verified,
                    )
                )
            assert (
                row["facts"] == result["facts"]
                and row["strict"] == result["strict"]
                and row["clauses"] == result["clauses"]
            )
            for j, k in enumerate(("facts", "clauses", "verified")):
                before, after = arrays[1][j], arrays[2][j]
                row[k + "_new"] = int(np.sum(before & ~after))
                row[k + "_fixed"] = int(np.sum(~before & after))
                row[k + "_both_bad"] = int(np.sum(~before & ~after))
    save_json(ROOT / "precision-check.json", allrows)
    agg = []
    for o in ORDERS:
        for s in ("projection", "float", "wire"):
            arr = [x for x in allrows if x["order"] == o and x["stage"] == s]
            summed = {
                k: sum(r.get(k, 0) for r in arr)
                for k in allrows[-1]
                if k not in ("source", "order", "stage", "bits", "membership")
            }
            agg.append(dict(order=o, stage=s, **summed))
            print(
                o,
                s,
                round(summed["sse"], 1),
                summed["strict"],
                summed["facts_new"],
                summed["facts_fixed"],
                summed["clauses"],
                flush=True,
            )
    save_csv(ROOT / "precision-check.csv", agg)


if __name__ == "__main__":
    main()
