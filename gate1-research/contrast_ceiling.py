"""Observed shortlist coverage under different measurement depths. No fitted answers."""

from time import perf_counter as clock

import numpy as np
import torch
from cavity_wire import predict
from contrast_plan import plan
from qa_report import draws, gain
from scope_sources import prepare
from sketch_build import BITS, name
from sketch_run import read_sheet
from sketch_wire import parse
from string_screen import small
from string_wire import KEYS
from surface_fit import ROOT
from surface_grade import decoded

from common import save_csv, save_json, verify

DEPTHS = (1, 2, 3)
GUIDES = ("single", "prior", "field")


def run():
    start = clock()
    torch.set_num_threads(1)
    tok, p, public, *_ = small()
    docs, meta = prepare(tok)
    cases = read_sheet()
    reports = []
    for row in cases:
        i, v = row["i"], row["version"]
        key = "axis_field"
        w = verify(name(i, v) / key, row["records"][key]["sha256"]).read_bytes()
        pkt, *_ = parse(w, p)
        g = p["groups"][pkt["g"]]
        for guide in GUIDES:
            q, _ = predict(KEYS[guide], pkt, p, public)
            for depth in DEPTHS:
                rank, nb, val = plan(q, BITS, depth)
                labels = np.take_along_axis(g, rank, axis=1)
                active = np.arange(labels.shape[1])[None, :] < (1 << nb[:, None])
                if int(nb.sum()) != BITS:
                    raise ValueError("Wrong allocation")
                raw = docs["dev"][i][v]
                hit = ((labels == raw[:, None]) & active).any(1)
                inside = all(hit[a:b].all() for a, b in meta["dev"][i]["supports"])
                miss = None
                wrong = np.flatnonzero((~hit) & (nb > 0))
                if len(wrong):
                    j = int(wrong[0])
                    miss = dict(
                        j=j,
                        bits=int(nb[j]),
                        target=decoded(tok, raw[j : j + 1]),
                        choices=[decoded(tok, np.asarray([k])) for k in labels[j, active[j]]],
                    )
                reports.append(
                    dict(
                        i=i,
                        version=v,
                        group=row["group"],
                        guide=guide,
                        depth=depth,
                        n=len(hit),
                        covered=int(hit.sum()),
                        support=int(inside),
                        selected=int((nb > 0).sum()),
                        miss=miss,
                        widths=np.bincount(nb, minlength=4).tolist(),
                        base=int((labels[:, 0] == raw).sum()),
                        forecast=float(val[np.arange(len(nb)), nb].sum()),
                        miss_on_measured=len(wrong),
                    )
                )
        print(i, v, round(clock() - start, 1), flush=True)
    save_json(ROOT / "contrast-ceiling.json", dict(seconds=clock() - start, counts=reports))
    return reports


def summarize(rows):
    scores = {}
    table = []
    for guide in GUIDES:
        for depth in DEPTHS:
            seq = [r for r in rows if r["depth"] == depth and r["guide"] == guide]
            if len(seq) != 20:
                raise ValueError("Bad sample")
            w = draws([x["group"] for x in seq], 16241)

            def value(k, seq=seq, w=w):
                return w @ np.array([x[k] for x in seq], float)

            key = guide + str(depth)
            scores[key] = 100 * value("covered") / value("n")
            hist = np.sum([r["widths"] for r in seq], axis=0)
            table.append(
                dict(
                    method=key,
                    **{
                        k: int(value(k)[0])
                        for k in ("base", "covered", "support", "n", "selected", "miss_on_measured")
                    },
                    expected=value("forecast")[0],
                    **{f"n{j}": u for j, u in enumerate(hist)},
                )
            )
    tests = []
    for k in DEPTHS:
        tests.append(
            dict(
                depth=k,
                **gain(
                    scores, "field" + str(k), ["prior" + str(k), "single" + str(k)], 1, len(DEPTHS)
                ),
            )
        )
    save_csv(ROOT / "contrast-ceiling.csv", table)
    save_csv(ROOT / "contrast-ceiling-checks.csv", tests)


if __name__ == "__main__":
    summarize(run())
