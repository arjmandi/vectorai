"""Grader-side audit of the shortlist, simulated neighbor states and region vote."""

import json
import resource
from time import perf_counter as clock

import numpy as np
from angular_bias import angular, inputs
from qa_flow import probability
from scope_sources import prepare
from surface_fit import ROOT
from surface_grade import decoded
from surface_map import conditional
from surface_public import FIRST, LAST, context, embeddings
from turn_write import shared

from common import save_json


def review(data, bank, h, truth, info):
    m, tok, p, d, *_ = bank
    x, a, e = data
    g, _, inv = angular(data, p, d, 2.0, 0.9, 1.0)
    outside = ~(p["groups"][g] == truth[:, None]).any(1)
    if np.flatnonzero(outside).tolist() != [z["j"] for z in info["rows"]]:
        raise ValueError("Different exclusion list")
    top = embeddings(m)[a]
    prob = probability(32.0 * (d[a] * x[:, None, :]).sum(2))
    nbr = np.einsum("nk,nkd->nd", prob, top)
    real = embeddings(m)[truth]
    conditional_truth = conditional(m, nbr, real[:, None, :])[:, 0]
    clean = conditional(m, real, real[:, None, :])[:, 0]
    ids = np.flatnonzero((inv != truth) | outside)
    scores = x[ids] @ d[FIRST:LAST].T
    table = []
    for j, row in zip(ids, scores, strict=True):
        reference = truth[j]
        rank = int((row > row[int(reference) - FIRST]).sum()) + 1
        trial = float(((conditional_truth[j] - h[j]) ** 2).sum())
        best = int(a[j, e[j].argmin()])
        valid = int(np.any(a[j] == reference))
        contains = bool((p["groups"][g[j]] == reference).any())
        groups = np.flatnonzero(((p["groups"] == reference) & p["valid"]).any(1))
        admits = bool(np.isin(a[j], p["groups"][groups]).any())

        def name(z, tok=tok):
            return decoded(tok, np.array([z]))[:24]

        table.append(
            dict(
                j=int(j),
                rank=rank,
                wanted=name(reference),
                read=name(inv[j]),
                lowest_error=name(best),
                true_shortlist=valid,
                group_on_shortlist=admits,
                group_selected=contains,
                correct_inverse=bool(reference == inv[j]),
                min_error=float(e[j].min()),
                true_trial_error=trial,
                true_better=trial < float(e[j].min()),
                clean_error=float(((clean[j] - h[j]) ** 2).sum()),
            )
        )
    return dict(
        rows=table,
        errors=int((inv != truth).sum()),
        outside=int(outside.sum()),
        clean_error=float(((clean - h) ** 2).sum()),
    )


def main():
    start = clock()
    bank = shared()
    m, tok, *_ = bank
    docs, _ = prepare(tok)
    excluded = json.loads((ROOT / "region-ceiling.json").read_text())
    out = []
    for info in excluded["failures"]:
        if info["version"] != "original" or info["cap"] != 448:
            continue
        i = info["i"]
        raw = docs["dev"][i]["original"]
        h = context(m, embeddings(m)[raw])
        signal = inputs(h, m, bank[2], bank[3], False)
        z = review(signal, bank, h, raw, info)
        out.append(dict(i=i, **z))
        print(i, [(r["j"], r["rank"], r["read"], r["true_better"]) for r in z["rows"]], flush=True)
    save_json(
        ROOT / "region-probe.json",
        dict(
            cases=out,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            elapsed_s=clock() - start,
            scope="seen originals, diagnostic only",
        ),
    )


if __name__ == "__main__":
    main()
