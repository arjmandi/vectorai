"""Differentiation checks, complete supervised likelihood and reproducible model weights."""

import sys
import time
from itertools import batched, islice

import numpy as np

from src.data import RESULTS
from src.guten import check
from src.lupine import Space
from src.lupine_fit import Problem, fitting
from src.lupine_inputs import START
from src.lupine_model import METHODS, WIDTH, restrictions
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import write


def verify(page, s):
    a = s.layout
    allowed = Space.make([a])
    y = allowed.solve(s.prior, START[None], decode=True)
    balance = allowed.verify(y)
    w = np.zeros((len(page.ids), 2))
    w[a.position] = np.exp(s.prior)
    part = page.field.mass(30, *w.T, np.ones(len(page.ids), bool))[0] * np.exp(START)
    residual = abs(y.logz[0] - np.log(part.sum()))
    delta = np.abs(y.probabilities[0] - part / part.sum()).max()
    check(delta < 1e-12 and residual < 1e-12)
    total = 0
    for k in np.flatnonzero(np.isfinite(y.best[0, 1:])) + 1:
        v = y.choice(a, 0, 0, k)
        check(page.witness(v, 30))
        m = a.convert(v)
        z = s.prior[m[:, 0], 0].sum() + s.prior[m[:, 1], 1].sum() + START[k]
        check(abs(z - y.best[0, k]) < 1e-11)
        total += 1
    return np.array([balance, delta, residual]), total


def inputs(pilot):
    stats = dict(
        questions=0,
        positions=0,
        windows=0,
        literal=0,
        multiple=0,
        supported=0,
        lists=0,
        audited=0,
        paths=0,
    )
    worst = np.zeros(3)

    def feed():
        stream = islice(fitting(), 96 if pilot else None)
        for group in batched(stream, 48):
            out = []
            for page, s, y, t in group:
                if pilot or stats["questions"] % 29 == 0:
                    err, paths = verify(page, s)
                    stats["audited"] += 1
                    stats["paths"] += paths
                    np.maximum(worst, err, out=worst)
                stats["questions"] += 1
                stats["positions"] += len(s.layout.position)
                stats["windows"] += len(page.windows)
                stats["literal"] += int(bool(t.text))
                stats["multiple"] += int(bool(t.text) and len(t.text[0]) > 1)
                stats["supported"] += int(bool(len(y)))
                stats["lists"] += int(len(y) > 1)
                out.append((s, y))
            yield out

    problem = Problem.make(feed())
    check(stats["questions"] == problem.n == (96 if pilot else 2615))
    stats.update(balance=worst[0], mass=worst[1], residual=worst[2])
    return problem, stats


def diagnostic(problem):
    rng = np.random.default_rng(721)
    rows = []
    for mode in METHODS:
        allowed = restrictions(mode) > 0
        beta = rng.normal(size=WIDTH) * 0.08 * allowed
        f, g = problem.loss(beta, mode)
        err = 0.0
        probes = 10
        for _ in range(probes):
            v = rng.normal(size=WIDTH) * allowed
            v /= np.linalg.norm(v)
            h = 1e-5
            lft = problem.loss(beta - h * v, mode)[0]
            rgt = problem.loss(beta + h * v, mode)[0]
            err = max(err, abs((rgt - lft) / (2 * h) - g @ v))
        check(err < 1e-6)
        rows.append(dict(mode=mode, n=problem.n, probes=probes, objective=f, error=err))
    return rows


def run(stage, action):
    check(stage in ("pilot", "fit") and action in ("export", "verify"))
    check_seals("LUPINE-MODEL", "LUPINE-FIT-CODE")
    if action != "export":
        check_seals("LUPINE-" + ("PILOT" if stage == "pilot" else "FITTED"))
    start = time.perf_counter()
    if stage == "pilot":
        p, stats = inputs(True)
        out = dict(pilot_inputs=[stats], pilot=diagnostic(p))
    else:
        check_seals("LUPINE-PILOT")
        p, stats = inputs(False)
        print("inputs", stats, round(time.perf_counter() - start, 2), flush=True)
        weights = {}
        summary = []
        for mode in METHODS:
            weights[mode], row = p.fit(mode, True)
            summary.append(row)
            print("trained", mode, row, round(time.perf_counter() - start, 2), flush=True)
        path = RESULTS / "lupine_weights.npz"
        check(action == "export" or path.exists())
        sha = save(path, weights)
        out = dict(inputs=[dict(**stats, sha=sha)], models=summary)
    for k, rows in out.items():
        name = "lupine_" + k
        if action == "export":
            write(name, rows)
        check(table(name) == [{k: str(v) for k, v in row.items()} for row in rows])
        print(
            "verified",
            name,
            action,
            len(rows),
            rows[-1],
            round(time.perf_counter() - start, 2),
            flush=True,
        )


if __name__ == "__main__":
    run(*sys.argv[1:])
