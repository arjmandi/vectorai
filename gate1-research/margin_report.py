"""Apply a source-independent all-depth test and compare with observed initial decisions."""

import json
from time import perf_counter as clock

import numpy as np
import torch
from angular_wire import read
from counter_packets import filename
from drop_planes import inputs
from margin_law import BUFFER, certify
from qa_rate import combine
from relation_fit import loaded as weights
from relation_law import model, posterior
from relation_order_fit import loaded as order
from surface_fit import ROOT
from turn_public import assets

from common import save_json, verify


def shared():
    _, p, d = inputs()
    return combine({**p, **assets(), **order()}), model(d, weights())


def main():
    start = clock()
    torch.set_num_threads(2)
    p, public = shared()
    stages = json.loads((ROOT / "counter-screen.json").read_text())
    rows = []
    for r in stages["records"]:
        i, c = r["i"], r["cap"]
        for label in ("before", "after"):
            t = clock()
            rec = r[label]
            w = verify(filename(i, c, label), rec["digest"]).read_bytes()
            pkt = read(w, p)
            a = certify(pkt, p, public)
            q, _ = posterior(pkt, p, public, "field")
            z, _ = posterior(pkt, p, public, "prior")
            old = z.argmax(1)
            changed = q.argmax(1) != old
            stable = a["passes"]
            places = np.zeros(len(q), bool)
            places[[d["i"] for d in rec["diagnostics"]]] = True
            bad = np.zeros(len(q), bool)
            bad[rec["outcomes"]["prior"]["wrong"]] = True

            def counts(mask, a=a, stable=stable, changed=changed, old=old, bad=bad):
                return dict(
                    n=int(mask.sum()),
                    count_only=int((a["count_only"] & mask).sum()),
                    simple=int((a["simple"] & mask).sum()),
                    stable=int((mask & stable).sum()),
                    observed_changes=int((mask & changed).sum()),
                    violations=int((mask & stable & changed).sum()),
                    precision=int(((old != a["winner"]) & mask).sum()),
                    precision_protected=int(((old != a["winner"]) & mask & stable).sum()),
                    stable_wrong=int((mask & stable & bad).sum()),
                )

            row = dict(
                i=i,
                cap=c,
                version=label,
                digest=rec["digest"],
                all=counts(np.ones(len(q), bool)),
                edits=counts(places),
                percentiles=np.percentile(a["lower"], [0, 25, 50, 75, 100]).tolist(),
                edit_margins=a["lower"][places].tolist(),
                elapsed_s=clock() - t,
            )
            print(
                i,
                c,
                label,
                row["all"]["stable"],
                row["edits"]["stable"],
                round(row["elapsed_s"], 3),
                flush=True,
            )
            rows.append(row)
    summary = {}
    for cap in sorted({r["cap"] for r in rows}):
        section = [r for r in rows if r["cap"] == cap]
        summary[cap] = {
            label: {k: sum(r[label][k] for r in section) for k in rows[0][label]}
            for label in ("edits", "all")
        }
    save_json(
        ROOT / "margin-result.json",
        dict(summary=summary, records=rows, buffer=BUFFER, elapsed_s=clock() - start),
    )
    print(summary, flush=True)


if __name__ == "__main__":
    main()
