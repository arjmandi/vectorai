"""Select the smallest accurate operator allocation from a paid prefix menu."""

import json
import resource
from time import perf_counter as clock

import numpy as np
import torch
from angular_bias import angular, inputs
from angular_wire import write as plain
from counter_reader import probability
from counter_screen import PROFILE
from modifier_fit import MODES
from modifier_wire import dictionary, header, read, tag, write
from relation_assets import shared
from scope_sources import VERSIONS, prepare
from surface_fit import CACHE, ROOT
from surface_public import context, embeddings

from common import digest, save_json

DEST = CACHE / "modifier-select"
MENU = (0, 1, 2, 4, 8)
CAP = 448


def loss(bank, ref, trial):
    diff = ref != trial
    classes = bank[ref, 0] != bank[trial, 0]
    return int(np.count_nonzero(classes)), int(diff.sum())


def search(h, m, p, d, public, bank, cap, methods=MODES, menu=MENU):
    start = clock()
    g, x, labels = angular(inputs(h, m, p, d, False), p, d, 2.0, 0.9, 1.0)
    w, rate = plain(p, g, x, cap, **PROFILE)
    init = clock() - start
    best = {}
    scans = {k: [] for k in methods}
    spent = []
    options = []
    for n in menu:
        t = clock()
        frame, info = write(w, p, bank, x, n, "frequency")
        pkt, plan = read(frame, p, bank)
        if plan != info:
            raise ValueError("Inconsistent choices")
        spent.append(clock() - t)
        options.append(dict(bits=n, unused=plan["unused"], conflicts=plan["conflicts"]))
        for key in methods:
            t = clock()
            buf = tag(frame, key)
            q, _ = probability(pkt, p, public, key)
            proposed = p["groups"][g, q.argmax(1)]
            score = loss(bank, labels, proposed)
            scans[key].append(dict(classes=score[0], all=score[1], seconds=clock() - t))
            if key not in best or score < best[key][0]:
                best[key] = (score, buf)
    chosen = {k: buf for k, (_, buf) in best.items()}
    return (
        chosen,
        dict(init_s=init, shared_s=spent, options=options, scans=scans, rate=rate),
        labels,
    )


def main():
    torch.set_num_threads(1)
    m, tok, p, d, _, _, public = shared()
    bank = dictionary(tok)
    docs, meta = prepare(tok)
    previous = json.loads((ROOT / "modifier-fit.json").read_text())["cases"]
    cases = []
    t0 = clock()
    for i, rec in enumerate(docs["dev"]):
        for v in VERSIONS:
            raw = rec[v]
            t = clock()
            h = context(m, embeddings(m)[raw])
            encoded = clock() - t
            frames, stats, labels = search(h, m, p, d, public, bank, CAP)
            folder = DEST / f"{i}-{v}-{CAP}"
            folder.mkdir(parents=True, exist_ok=True)
            earlier = next(
                r for r in previous if r["i"] == i and r["version"] == v and r["cap"] == CAP
            )
            winners = {}
            for key, buf in frames.items():
                k = header(buf)[2]
                path = folder / key
                path.write_bytes(buf)
                if k == 8 and digest(path) != earlier["profiles"]["freq8"]["files"][key]:
                    raise ValueError("End option changed")
                winners[key] = dict(bits=k, digest=digest(path))
            cases.append(
                dict(
                    i=i,
                    version=v,
                    cap=CAP,
                    target=meta["dev"][i]["uids"][v],
                    encoded_s=encoded,
                    inverse_errors=int((labels != raw).sum()),
                    winners=winners,
                    **stats,
                )
            )
            print(i, v, winners["field"]["bits"], round(clock() - t0, 1), flush=True)
    save_json(
        ROOT / "modifier-select.json",
        dict(
            cases=cases,
            menu=MENU,
            elapsed_s=clock() - t0,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()
