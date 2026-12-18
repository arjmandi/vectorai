"""Replay both original question-to-address routes. No reference labels enter search."""

import sys

import numpy as np
import torch

from src.field import WEIGHTS, analytic, basis, exact_root, generate, load, solve_grid
from src.memory import coefficients, get_level, rotation, unit
from src.response import Response

from .attribution import NODES, check, get, pooled, record, verify_plan
from .common import BOOKS, OUT


def response_scores(states, cuts, code):
    return unit(pooled(states, cuts)) @ rotation() @ unit(coefficients(code)).T


def memory_read(b):
    queries = get("queries_" + b)
    memory = Response(b)
    q = queries["q"].astype("f")
    cuts = queries["cuts"]
    code = np.load(OUT / f"{b}-flow-address.npy")
    d = memory(q, method="softmax")
    answers = {"direct": d}
    scores = {"direct": response_scores(d, cuts, code)}
    for r in NODES:
        for name, method in (("draw", "ddim"), ("analytic", "grid")):
            key = f"{name}{r}"
            y = memory(q, r, method)
            answers[key] = y
            scores[key] = response_scores(y, cuts, code)
        print(b, "attention", r, flush=True)
    return scores, answers, cuts, code


def check_error(answers, full):
    # The teacher is opened only after all compact predictions are computed.
    # Per-head sums let us replay every old comparison before any aggregation.
    def energy(x):
        return np.sum(x.astype("d").reshape(-1, 12, 32) ** 2, axis=(0, 2))

    errors = {"full": energy(full), "direct": energy(answers["direct"])}
    for key, y in answers.items():
        errors["full_" + key] = energy(y - full)
        errors["direct_" + key] = energy(y - answers["direct"])
    return errors


def grids(params, coeff, r, cap=2_097_152):
    """Match the original DDIM noise rows before tiling. Keep only the final states."""
    flat = params.reshape(-1, 4)
    coeff = coeff.reshape(-1, 9)
    check(cap >= r and len(flat) == len(coeff))
    matrix = basis(r)
    x = np.linspace(-1, 1, r, dtype="f")
    block = min(len(flat), cap // r)
    gen, ref = [], []
    for i in range(0, len(flat), block):
        part = slice(i, i + block)
        gen.append(solve_grid(coeff[part] @ matrix))
        ref.append(solve_grid(analytic(flat[part, None, :], x)))
    return tuple(np.concatenate(a).reshape(params.shape[:-1]) for a in (gen, ref))


def contextual_read(b):
    level = get_level(b)
    check(np.array_equal(level.anchors, np.arange(len(level.code))))
    q = np.load(OUT / f"{b}-queries.npy")
    s, bias = level.params(q)
    coeff = generate(load(), bias)
    exact = exact_root(bias)
    rows = dict(cosine=s, weighted=bias @ WEIGHTS, equilibrium=exact)
    for r in NODES:
        draw, ref = grids(bias, coeff, r)
        for key, val in (("draw", draw), ("analytic", ref)):
            residual = np.abs(analytic(bias, val))
            check(np.all(np.abs(val - exact) <= residual / 0.55 + 1e-6))
            rows[f"{key}{r}"] = val
        print(b, "contextual", r, flush=True)
    return rows


def run(mode):
    verify_plan()
    torch.set_num_threads(1)
    for b in BOOKS:
        record("context_" + b, contextual_read(b), mode)
        scores, answers, cuts, code = memory_read(b)
        record("compressed_" + b, scores, mode)
        full = get("teacher_" + b)["full"]
        data = check_error(answers, full)
        data["teacher"] = response_scores(full, cuts, code)
        record("reference_" + b, data, mode)
        del answers


if __name__ == "__main__":
    run(sys.argv[1])
