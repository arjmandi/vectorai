"""Audit one fixed sequence of comparison bounds on all 28 saved development records."""

import json
import resource
from collections import Counter
from time import perf_counter as clock

import numpy as np
import torch
from angular_wire import read
from counter_packets import filename
from margin_report import shared
from reach_attention import AtPosition
from reach_box import Reach
from relation_law import Flow, posterior
from surface_fit import ROOT

from common import save_csv, save_json, verify

LOCAL = 6


def advance(box):
    yield "global"
    box.step_counts()
    yield "counts"
    for _ in range(3):
        box.step_trim()
    yield "restricted"
    for j in range(LOCAL):
        AtPosition(box).refine(4.0)
        yield f"local{j + 1}"


def one(p, public, c, i, side, case):
    begin = clock()
    digest = case["digest"]
    pkt = read(verify(filename(i, c, side), digest).read_bytes(), p)
    field, _ = posterior(pkt, p, public, "field")
    prior, _ = posterior(pkt, p, public, "prior")
    flow = Flow(pkt, p, public, dtype=torch.float64)
    box = Reach(flow)
    n = len(box.winner)
    edited = np.zeros(n, bool)
    edited[[r["i"] for r in case["diagnostics"]]] = True
    wrong = np.zeros(n, bool)
    wrong[case["outcomes"]["prior"]["wrong"]] = True
    changed = field.argmax(1) != prior.argmax(1)
    disagreement = box.winner != prior.argmax(1)
    stages = []
    old = np.zeros(n, bool)
    for k in advance(box):
        mask = box.passes()
        assert np.all(mask >= old)
        old = mask
        stages.append(
            dict(
                stage=k,
                all=int(mask.sum()),
                edits=int(mask[edited].sum()),
                wrong=int((mask & wrong & ~disagreement).sum()),
                fp=int((mask & disagreement).sum()),
                flip=int((mask & changed).sum()),
                seconds=clock() - begin,
            )
        )
    scores = np.full(n, np.inf)
    np.minimum.at(scores, box.rows, box.gap)
    return dict(
        cap=c,
        i=i,
        side=side,
        digest=digest,
        n=n,
        edited=int(edited.sum()),
        fp=int(disagreement.sum()),
        flip=int(changed.sum()),
        wrong=int(wrong.sum()),
        stages=stages,
        unprotected=np.flatnonzero(~old).tolist(),
        wrong_protected=np.flatnonzero(old & wrong & ~disagreement).tolist(),
        edited_margins=scores[edited].tolist(),
        elapsed_s=clock() - begin,
    )


def main():
    start = clock()
    torch.set_num_threads(1)
    p, public = shared()
    stages = json.loads((ROOT / "counter-screen.json").read_text())
    rows = []
    for rec in stages["records"]:
        i, c = rec["i"], rec["cap"]
        for side in ("before", "after"):
            out = one(p, public, c, i, side, rec[side])
            rows.append(out)
            t = out["stages"][-1]
            print(
                len(rows),
                28,
                c,
                i,
                side,
                t["all"],
                t["edits"],
                t["wrong"],
                t["flip"],
                round(clock() - start, 1),
                flush=True,
            )
    total = []
    for c in (768, 896):
        subset = [r for r in rows if r["cap"] == c]
        assert len(subset) == 14
        for j in range(3 + LOCAL):
            counts = Counter()
            for r in subset:
                s = r["stages"][j]
                counts.update({k: v for k, v in s.items() if k != "stage"})
            total.append(
                dict(
                    cap=c,
                    stage=subset[0]["stages"][j]["stage"],
                    positions=sum(t["n"] for t in subset),
                    changed_sites=sum(t["edited"] for t in subset),
                    **dict(counts),
                )
            )
    save_csv(ROOT / "reach-stages.csv", total)
    save_json(
        ROOT / "reach-results.json",
        dict(
            rows=rows,
            elapsed_s=clock() - start,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()
