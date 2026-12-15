"""Numerical audit of the actual gradient flow on sections from each held-out book."""

import numpy as np

from src.library_search import MiniBook
from src.source_terms import dictionary, learn, length, queries
from src.term_curve import Curve, transfer

from .common import write
from .library_fit import path
from .volume_data import full, titles


def ranking(a):
    return np.argsort(-a, axis=1, kind="stable")


def counts(rank, reference, depth):
    x = np.sort(rank[:, :depth], axis=1)
    y = np.sort(reference[:, :depth], axis=1)
    return (x != y).any(1)


def report(j, model, h, limit, score, ref, alg, t, n, distance, err, cert=None):
    a = ranking(score)
    b = ranking(ref)
    c = ranking(limit)
    changed = {}
    for k in (1, 8, 32):
        wrong = counts(a, b, k)
        changed[f"changed{k}"] = wrong.sum()
        changed[f"limit{k}"] = counts(a, c, k).sum()
        if cert is not None:
            ok = cert(k)
            assert not (ok & wrong).any()
            changed[f"cert{k}"] = ok.sum()
        else:
            changed[f"cert{k}"] = np.nan
    return dict(
        book=j,
        model=model,
        algorithm=alg,
        t=t,
        steps=n,
        n=len(score),
        radius=h.rates.max(),
        distance=distance,
        error=err,
        smax=np.abs(score - ref).max(),
        zero=np.sum(np.linalg.norm(score, axis=1) < 1e-14),
        **changed,
    )


def audit(j):
    b = MiniBook.load(path(j), "dense")
    rows = np.linspace(0, len(b.words) - 1, 128, dtype=int)
    x = dictionary(b.saved["tfidf"])[rows].astype("d")
    # Keep one vocabulary and all real questions. Empty intersections have exact ties.
    q = queries(b, full(j)["questions"]).astype("d")
    for model in ("bge", "sse"):
        d = b.bank[model][rows].astype("d")
        h = Curve(x, d, q)
        eq = transfer(h.rates)
        bound = np.sqrt(np.dot(h.distance2, eq**2))
        value = h.score(eq)
        for t in (0.125, 1.0, 4.0, 16.0):
            goal = transfer(h.rates, t)
            ref = h.score(goal)
            yield report(j, model, h, value, ref, ref, "flow", t, 0, h.error(goal, eq) / bound, 0.0)
            base = int(np.ceil(t * h.rates.max()))
            for n in sorted(
                set(
                    [
                        base,
                        *[
                            k
                            for k in (1, 2, 4, 8, 16, 32, 64, 256, 1024, 4096, 65536, 1048576)
                            if k >= base
                        ],
                    ]
                )
            ):
                f = transfer(h.rates, t, n)
                yield report(
                    j,
                    model,
                    h,
                    value,
                    h.score(f),
                    ref,
                    "euler",
                    t,
                    n,
                    h.error(f, eq) / bound,
                    h.error(f, goal) / bound,
                    lambda k, h=h, f=f, goal=goal: h.verify(f, goal, k),
                )
        actual = h.table(eq)
        for result in learn(x, d, 1.0, (1, 8, 32)):
            z = (q @ result.h) @ d.T
            dist = length(result.h - actual)
            assert dist <= result.error_bound + 5e-10
            yield report(
                j, model, h, value, z, value, "cg", 0.0, result.step, dist / bound, dist / bound
            )


if __name__ == "__main__":
    ledger = []
    for j in titles("test"):
        ledger.extend(audit(j))
        print(j, len(ledger), flush=True)
    write("lexicon_field", ledger)
