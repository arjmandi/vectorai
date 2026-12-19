"""Literal view bank and an independent calculation of the mass actually shown."""

from functools import lru_cache

import numpy as np

from .azalea_display import SOLVERS, decode
from .guten import check
from .mimosa import KEEP
from .mimosa_closure import NAMES, QUANTUM, geometry, integrate, menu, place
from .mimosa_fit import HEADS
from .mimosa_forecast import MAIN
from .mimosa_spans import joint
from .mimosa_teach import PARTS

MODELS = tuple(k + "_" + h for k in PARTS for h in HEADS)
PLANS = tuple(k + "_" + j for k in MODELS for j in NAMES)
POLICIES = tuple(k + "__" + s for k in PLANS for s in SOLVERS)
PRIME = MAIN + "_sentences_all__coupled"
CHECKS = (
    "possible",
    "groups",
    "nonzero",
    "cells",
    "expansions",
    "calls",
    "states",
    "independent",
    "greedy",
    "achieved",
    "upper",
    "unresolved",
)
MASS = ("empty", "large", "legal", "retained", "omitted", "rounding")


def value_of(y, logits, option, i, logz):
    """Sum the original unrounded probabilities of all intervals inside each visible run.

    Re-evaluate the exact integral on the selected subpassages. The normalized logits
    of a fixed pair depend on its own extent and the original question partition.
    """
    x, b, d = logits
    spans = []
    for j in range(i * KEEP, (i + 1) * KEEP):
        start = int(y.anchor[j])
        spans.append((j, start, start + int(y.ptr[j + 1] - y.ptr[j]), int(y.ptr[j]) - start))

    @lru_cache(maxsize=256)
    def mass(a, z):
        total = 0.0
        for j, start, stop, delta in spans:
            left = max(a, start)
            right = min(z, stop)
            if right > left:
                part = x[left + delta : right + delta]
                s, p = joint(part, [0, len(part)], b[j : j + 1], d, 1, option.formula)[:2]
                total += float(np.exp(s[0, 1] - logz) * p[0])
        return total

    def covered(runs):
        return sum(mass(a, z) for a, z in runs)

    return covered


def display(y, guard, option, logits, result):
    summary, _, top = result
    check(len(summary) == 30 and len(y.z) == 30 * KEEP)
    boundary = geometry(y, guard)
    checked = []
    for i, stats in enumerate(summary):
        row = []
        whole = integrate(y, logits, option, boundary, i, stats[1])
        credit = value_of(y, logits, option, i, stats[1])
        for h, (scope, order, spans, cost, n, legal, large) in enumerate(
            menu(y, guard, top[i], whole, stats[2])
        ):
            check(scope + "_" + order == NAMES[h])
            views, cert = place(guard, scope, spans, cost)
            cert["possible"] = n
            proof = [cert[k] for k in CHECKS]
            removed = max(0.0, legal - cert["retained"])
            charges = [stats[2], large, legal, cert["retained"], removed, cert["rounding"]]
            all_runs = []
            amounts = []
            for j, s in enumerate(SOLVERS):
                path = views[s]
                true = [credit(runs) for runs in path]
                loss = np.asarray(true) - cert["gains"][j] / QUANTUM
                check(min(true) >= 0 and max(true) <= legal + 2e-8)
                tol = cert["rounding"] + 2e-8
                check(loss.min() >= -tol and loss.max() <= removed + tol)
                all_runs.append(path)
                amounts.append(true)
            row.append((proof, charges, cert["gains"], amounts, all_runs))
        check(len(row) == len(NAMES))
        checked.append(row)
    return checked


def pack(bank):
    models = tuple(bank)
    names = tuple(k + "_" + j + "__" + s for k in models for j in NAMES for s in SOLVERS)
    n = len(names)
    proof, shares, gains, actual, items = [], [], [], [], []
    for i in range(30):
        for model in models:
            for info, account, g, a, paths in bank[model][i]:
                proof.append(info)
                shares.append(account)
                gains.append(g)
                actual.append(a)
                for path in paths:
                    items.extend(path)
    out = dict(
        names=np.asarray(names),
        proof=np.array(proof, "i8").reshape(30, -1, len(CHECKS)),
        mass=np.array(shares, float).reshape(30, -1, len(MASS)),
        gain=np.array(gains, "i8").reshape(30, n, 3),
        actual=np.array(actual, float).reshape(30, n, 3),
        pieces=np.array([len(runs) for runs in items], "i").reshape(30, n, 3),
        coords=np.array([pair for runs in items for pair in runs], "i").reshape(-1, 2),
    )
    check(items == [r for *_, path in decode(out, names) for r in path])
    return verify(out, names)


def verify(out, names=POLICIES):
    k = len(names) // len(SOLVERS)
    proof, gain, prob, amounts = out["proof"], out["gain"], out["mass"], out["actual"]
    check(tuple(out["names"]) == names and proof.shape == (30, k, len(CHECKS)))
    check(prob.shape == (30, k, len(MASS)) and amounts.shape == gain.shape == (30, len(names), 3))
    check((gain >= 0).all() and (amounts >= 0).all() and (amounts <= 1 + 2e-8).all())
    q = {s: proof[:, :, j] for j, s in enumerate(CHECKS)}
    check((q["independent"] >= q["upper"]).all() and (q["upper"] >= q["achieved"]).all())
    check((q["achieved"] >= q["greedy"]).all())
    check(np.array_equal(q["unresolved"], q["upper"] > q["achieved"]))
    for s, target in (("coupled", "achieved"), ("independent", "independent")):
        j = SOLVERS.index(s)
        check(np.array_equal(q[target], gain[:, j :: len(SOLVERS)].sum(2)))
    check(np.all(np.abs(prob[:, :, :3].sum(2) - 1) < 2e-8))
    check(np.all(np.abs(prob[:, :, 2] - prob[:, :, 3] - prob[:, :, 4]) < 2e-8))
    check((prob[:, :, 5] <= q["groups"] / (2 * QUANTUM) + 1e-14).all())
    delta = (amounts - gain / QUANTUM).reshape(30, k, len(SOLVERS), 3)
    tol = prob[:, :, 5] + 2e-8
    check((delta.min((2, 3)) >= -tol).all() and (delta.max((2, 3)) <= prob[:, :, 4] + tol).all())
    check(out["pieces"].shape == gain.shape and out["coords"].shape == (out["pieces"].sum(), 2))
    return out
