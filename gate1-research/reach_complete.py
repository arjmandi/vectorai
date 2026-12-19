"""An instance where the entire hard readout can be compared at every depth."""

import json
from time import perf_counter as clock

import torch
from margin_report import shared
from reach_pilot import first
from reach_sweep import advance
from surface_fit import ROOT

from common import save_json


def main():
    begin = clock()
    torch.set_num_threads(1)
    p, public = shared()
    stages = json.loads((ROOT / "counter-screen.json").read_text())
    rows = []
    for side in ("before", "after"):
        rec = next(t for t in stages["records"] if t["cap"] == 896 and t["i"] == 5)[side]
        box, focus = first(p, public, 896, 5, side)
        passes = []
        for k in advance(box):
            mask = box.passes()
            passes.append(dict(stage=k, all=int(mask.sum()), worst=float(box.gap.min())))
        local = box.local
        i, j, a = box.rows, box.cols, box.wins
        initial = local[i, a] - local[i, j]
        pick = int(box.gap.argmin())
        f = box.flow
        samples = []
        with torch.inference_mode():
            for t in (0.25, 1.0, 3.0, 6.0, 12.0):
                q = f.integrate(steps=int(8 * t), depth=t)
                changed = int((q.numpy().argmax(1) != box.winner).sum())
                samples.append(
                    dict(depth=t, steps=int(8 * t), changed=changed, minimum=float(q.min()))
                )
        assert mask.all() and not rec["outcomes"]["prior"]["errors"]
        assert not rec["outcomes"]["field"]["errors"]
        rows.append(
            dict(
                side=side,
                n=len(local),
                edits=int(focus.sum()),
                packet=rec["digest"],
                passes=passes,
                worst_initial=float(initial.min()),
                worst_logit=float(box.gap[pick]),
                at=int(i[pick]),
                samples=samples,
            )
        )
        print(rows[-1], flush=True)
    save_json(
        ROOT / "reach-complete.json", dict(i=5, cap=896, rows=rows, elapsed_s=clock() - begin)
    )


if __name__ == "__main__":
    main()
