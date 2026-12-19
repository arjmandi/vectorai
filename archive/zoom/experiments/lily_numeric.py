"""Synthetic tests for a reusable positive-length F1 kernel, with exact integer certificates."""

import sys
from fractions import Fraction
from time import perf_counter as clock

import numpy as np

from src.lily import components, fraction, interpolation, occurrences, peak, sequence, spaced
from src.velocity_store import check_seals

from .common import write
from .rooted_data import tab

BOUND = Fraction(1, 10**6)
LEVELS = (128, 1024, 10**12)
RANKS = (1, 2, 4, 6, 8, 12, 16, 24)
REPETITIONS = 4096
SEED = 874200


def numeric(name, rows, verify):
    tag = "lily_" + name
    if not verify:
        write(tag, rows)
    old = tab(tag)
    if len(old) != len(rows):
        raise ValueError("Incomplete output")
    for x, y in zip(old, rows, strict=True):
        if list(x) != list(y):
            raise ValueError("Column change")
        for k, r in y.items():
            if isinstance(r, (float, np.floating)):
                if abs(float(x[k]) - r) > 1.0e-10:
                    raise ArithmeticError("Numerical mismatch")
            elif x[k] != str(r):
                raise ValueError("Discrete discrepancy")


def certified():
    out = []
    cost = []
    for limit in LEVELS:
        started = clock()
        total = 0
        selected = []
        for nodes, witness, risk, work in sequence(limit, 128):
            rank = len(nodes)
            selected.append((rank, nodes, witness, risk, work))
            total += work
            if rank >= max(RANKS) and risk <= BOUND:
                break
        elapsed = clock() - started
        cost.append(dict(limit=limit, rank=rank, queries=total, seconds=elapsed))
        print("sequence", limit, rank, elapsed, total, flush=True)
        for rank, nodes, witness, risk, work in selected:
            cases = [("greedy", nodes, witness, risk, work)]
            for grid in ("linear", "log"):
                q = spaced(limit, rank, grid)
                cases.append((grid, q, *peak(limit, q)))
                if grid == "log":
                    cases.append(("interpolate", q, *interpolation(limit, q), 0))
            for tag, key, x, err, n in cases:
                if limit <= 1024 and tag != "interpolate":
                    values = [fraction(u, key) for u in range(1, limit + 1)]
                    if err != max(values) or x != 1 + values.index(err):
                        raise ArithmeticError("Search not exact")
                out.append(
                    dict(
                        limit=limit,
                        rank=rank,
                        method=tag,
                        last=key[-1],
                        where=x,
                        relative=float(err),
                        checks=n,
                        passes=int(err <= BOUND),
                        numerator=str(err.numerator),
                        denominator=str(err.denominator),
                    )
                )
    return out, cost


def synthetic():
    # The reference is drawn from a small explicit mixture of plans of different lengths.
    # Shared topic words couple the token events and lengths. No token is independent by construction.
    rng = np.random.default_rng(SEED)
    chain = list(sequence(128, max(RANKS)))[-1][0]
    features, _ = components(np.arange(1, 129), chain)
    limits = np.array([float(v[2]) for v in sequence(128, len(chain))])
    sample = []
    for i in range(REPETITIONS):
        words = 37
        loc = rng.dirichlet(np.full(words, 0.55), size=4)
        weight = rng.integers(1, 25, size=7)
        weight = weight / weight.sum()
        lengths = rng.integers(1, 61, size=7)
        if i % 7 == 0:
            lengths[0] = 0
        reference = [tuple(rng.choice(words, k, p=loc[j % 4])) for j, k in enumerate(lengths)]
        sizes = rng.integers(1, 47, size=8)
        sizes[0] = 0
        topic = rng.integers(0, 4, size=len(sizes))
        replies = [tuple(rng.choice(words, k, p=loc[j])) for k, j in zip(sizes, topic, strict=True)]
        ids = [set(occurrences(a)) for a in replies]
        target = [set(occurrences(b)) for b in reference]
        u = sorted(set.union(*ids))
        guesses = np.array([[w in a for w in u] for a in ids], float)
        gold = np.array([[w in b for w in u] for b in target], float)
        shared = guesses @ gold.T
        direct = (2 * shared / np.maximum(1, sizes[:, None] + lengths)) @ weight
        base = features[np.maximum(1, sizes) - 1]
        hidden = features[np.maximum(1, lengths) - 1]
        moment = gold.T @ (hidden * weight[:, None])
        independence = 2 * (shared @ weight) / np.maximum(1, sizes + lengths @ weight)
        factored = 2 * (shared @ weight) * ((1 / np.maximum(1, sizes[:, None] + lengths)) @ weight)
        winners = int(direct.argmax())
        gap = direct.max() - np.partition(direct, -2)[-2]

        def observe(method, r, v, bound, direct=direct, winners=winners, gap=gap):
            pick = int(v.argmax())
            loss = direct.max() - direct[pick]
            err = np.max(abs(v - direct))
            return (
                method,
                r,
                err,
                loss,
                int(pick != winners),
                int(loss > 1.0e-12),
                int(gap > 2 * bound),
            )

        sample.append(observe("length_mean", 0, independence, 1.0))
        sample.append(observe("independent", 0, factored, 1.0))
        for mode, dtype in (("fp64", np.float64), ("fp32", np.float32), ("fp16", np.float16)):
            packed = moment.astype(dtype).astype(float)
            answers = np.cumsum(2 * (guesses @ packed) * base, axis=1)
            for rank in RANKS:
                approx = answers[:, rank - 1]
                storage = 2 * np.max(
                    np.sum(
                        abs(base[:, :rank])
                        * (guesses @ np.abs(packed[:, :rank] - moment[:, :rank])),
                        1,
                    )
                )
                e = limits[rank - 1] + storage
                if np.any(np.abs(approx - direct) > limits[rank - 1] * direct + storage + 1.0e-12):
                    raise ArithmeticError("Storage and field bound exceeded")
                record = observe(mode, rank, approx, e)
                if record[-1] and record[-3]:
                    raise ArithmeticError("Winner changed")
                sample.append(record)
    aggregate = []
    for k, j in dict.fromkeys(v[:2] for v in sample):
        a = np.array([v[2:] for v in sample if v[:2] == (k, j)])
        if len(a) != REPETITIONS:
            raise ValueError("Different simulation")
        aggregate.append(
            dict(
                method=k,
                rank=j,
                n=len(a),
                seed=SEED,
                absolute=a[:, 0].mean(),
                worst=a[:, 0].max(),
                regret=a[:, 1].mean(),
                largest=a[:, 1].max(),
                changed=int(a[:, 2].sum()),
                inferior=int(a[:, 3].sum()),
                certified=int(a[:, 4].sum()),
            )
        )
    return aggregate


def main(verify):
    check_seals("LILY-PLAN", "LILY-NUMERICAL", "LILY-MATH-CODE")
    values, cost = certified()
    numeric("bounds", values, verify)
    if not verify:
        write("lily_cost", cost)
    trials = synthetic()
    numeric("simulations", trials, verify)
    print("verified", len(values), len(trials))


if __name__ == "__main__":
    main("--verify" in sys.argv)
