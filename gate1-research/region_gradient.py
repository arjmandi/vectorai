"""Identify the obstacle on two previously analyzed development originals."""

import resource
from time import perf_counter as clock

import numpy as np
from angular_bias import angular, inputs
from inverse_vjp import adjoint, best_changes, candidate_scores
from scope_sources import prepare
from surface_fit import ROOT
from surface_public import FIRST, LAST, context, embeddings
from turn_write import shared, sq

from common import save_json


def review(h, bank):
    m, _, p, d, *_ = bank
    t = clock()
    data = inputs(h, m, p, d, False)
    _, _, base = angular(data, p, d, 2.0, 0.9, 1.0)
    v = embeddings(m)
    x = v[base]
    grad, y = adjoint(m, x, h)
    ref = context(m, x)
    if not np.allclose(y, ref, rtol=1.0e-5, atol=1.0e-6):
        raise ValueError("Forward mismatch")
    error = ((h - y) ** 2).sum(1)
    trial = np.argsort(-error, kind="stable")[:32]
    proposed = best_changes(v, base, grad, trial, 32)
    return dict(
        base=base,
        gradient=grad,
        proposal=proposed,
        ids=trial,
        error=error,
        before=sq(y - h),
        diff=sq(y - ref),
        time=clock() - t,
    )


def assess(obs, truth, bank):
    v = embeddings(bank[0])
    x = obs["base"]
    mistakes = np.flatnonzero(x != truth)
    ranks = 1 + np.argsort(np.argsort(-obs["error"], kind="stable"), kind="stable")
    mat = candidate_scores(v[x[mistakes]], v[FIRST:LAST], obs["gradient"][mistakes])
    mat[np.arange(len(mistakes)), x[mistakes] - FIRST] = -np.inf
    result = []
    for j, line in zip(mistakes, mat, strict=True):
        true = line[int(truth[j]) - FIRST]
        rank = int((line > true).sum()) + 1
        if ranks[j] <= 32 and rank <= 32:
            row = np.flatnonzero(obs["ids"] == j)[0]
            assert truth[j] in obs["proposal"][row]
        result.append(
            dict(
                j=int(j),
                residual=float(obs["error"][j]),
                residual_rank=int(ranks[j]),
                vjp_rank=rank,
                cosine=float(true),
                max_cosine=float(line.max()),
            )
        )
    return dict(
        n=len(x),
        wrong=len(mistakes),
        time=obs["time"],
        sse=obs["before"],
        forward_difference=obs["diff"],
        rows=result,
    )


def main():
    start = clock()
    bank = shared()
    m, tok, *_ = bank
    m.requires_grad_(False)
    docs, _ = prepare(tok)
    cases = []
    for i in [1, 2]:
        raw = docs["dev"][i]["original"]
        h = context(m, embeddings(m)[raw])
        est = review(h, bank)
        stats = assess(est, raw, bank)
        cases.append(dict(i=i, **stats))
        print(i, [(a["j"], a["residual_rank"], a["vjp_rank"]) for a in stats["rows"]], flush=True)
    save_json(
        ROOT / "region-gradient.json",
        dict(
            cases=cases,
            elapsed_s=clock() - start,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()
