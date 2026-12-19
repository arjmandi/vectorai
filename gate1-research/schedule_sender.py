"""Is the source of the spurious repeated word a reciprocal count loop?"""

import json
from time import perf_counter as clock

import numpy as np
import torch
from counter_reader import compatible, probability
from margin_report import shared
from polarity_wire import marker, read
from schedule_cause import Intervention
from scope_pilot import DEST
from scope_sources import prepare
from surface_fit import ROOT, checked

from common import save_json, verify


def seen():
    tok = checked()
    p, public = shared()
    docs, meta = prepare(tok)
    raw = docs["dev"][1]["markers"]
    sha = json.loads((ROOT / "schedule-cause.json").read_text())["digest"]
    blob = verify(DEST / "1-markers-448" / "standard-field", sha).read_bytes()
    pkt, _ = read(blob, p, marker(tok))
    j = meta["dev"][1]["spans"]["adv"][0][0]
    return tok, p, public, raw, pkt, j


def main():
    start = clock()
    torch.set_num_threads(1)
    tok, p, public, raw, pkt, j = seen()
    k = 212
    m = Intervention(pkt, p, public)
    group = m.rows.numpy()
    agree = compatible(p, pkt)

    def word(t):
        return tok.decode([int(t)])

    def extract(q):
        return [word(row[mx]) for row, mx in zip(group[[j, k]], q[[j, k]].argmax(1), strict=True)]

    with torch.inference_mode():
        baseline = {
            key: extract(probability(pkt, p, public, key)[0])
            for key in ("prior", "fast", "single", "field")
        }
        rows = []
        for i in [j, k]:
            choices = np.flatnonzero(agree[i] | (m.local[i].numpy() > 0.001) | (group[i] == raw[i]))
            rows.append(
                dict(
                    i=i,
                    source=word(raw[i]),
                    signs=int((pkt["signs"][i] != 0).sum()),
                    alternatives=[
                        dict(
                            item=word(group[i, a]),
                            prior=float(m.p0[i, a]),
                            local=float(m.local[i, a]),
                            fits=bool(agree[i, a]),
                        )
                        for a in choices
                    ],
                )
            )
        print(baseline, rows, flush=True)
        for t in (k, j):
            if group[t].tolist() != group[j].tolist():
                raise ValueError("Different regions")
        loop = []
        right = int(np.flatnonzero(group[j] == raw[j])[0])
        wrong = int(
            np.flatnonzero(group[j] == tok.encode(" plenty", add_special_tokens=False).ids[0])[0]
        )
        true_k = int(np.flatnonzero(group[k] == raw[k])[0])
        for profile in ("full", "fall", "rise"):
            for block, sources in (
                ("", []),
                ("count", [j]),
                ("attention", [j]),
                ("count+attention", [j]),
                ("count", range(len(raw))),
                ("attention", range(len(raw))),
                ("count+attention", range(len(raw))),
            ):
                m.config(k, block, sources)
                result = m.evolve(profile, 16)
                y = result.numpy()
                trace = [
                    dict(
                        t=3 * z / 16,
                        right=float(q[true_k]),
                        wrong=float(q[wrong]),
                        log_difference=float(a[true_k] - a[wrong]),
                        message=float(b[true_k] - b[wrong]),
                    )
                    for z, (a, b, q) in enumerate(m.trace[::4])
                ]
                row = dict(
                    profile=profile,
                    block=block,
                    sources="all" if len(sources) > 5 else sources,
                    outputs=extract(y),
                    source_mass=float(y[k, true_k]),
                    wrong_mass=float(y[k, wrong]),
                    gap=float(y[j, right] - y[j, wrong]),
                    trace=trace,
                )
                loop.append(row)
                print(profile, block, row["sources"], row["outputs"], row["gap"], flush=True)
    save_json(
        ROOT / "schedule-sender.json",
        dict(local=rows, baseline=baseline, experiments=loop, elapsed_s=clock() - start),
    )


if __name__ == "__main__":
    main()
