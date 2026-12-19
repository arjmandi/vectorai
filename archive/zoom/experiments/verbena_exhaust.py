"""Exhaustive completions on small alphabets. Never reads the book or model caches."""

import csv
import sys
from io import StringIO
from itertools import combinations, product
from pathlib import Path

import numpy as np

from src.guten import check
from src.velocity_store import check_seals
from src.verbena import UNIT, paths, scales, scores, solver


def sets(n, cap):
    return [s for k in range(cap + 1) for s in combinations(range(n), k)]


def level_cases(weights, cap):
    # Observed atoms are 0 and 1. The maximizer can add cap fresh atoms.
    alphabet = sets(2, cap)
    extra = sets(2 + cap, cap)
    n = len(weights)
    links = ([[1] for _ in range(n)], [[1]])
    stats = dict(histories=0, comparisons=0, completions=0, reduced=0, winners=0, strict=0)
    for partial in product([None] + alphabet, repeat=n):
        obs = [i for i, x in enumerate(partial) if x is not None]
        if not obs:
            continue
        stats["histories"] += 1
        unobs = [i for i, x in enumerate(partial) if x is None]
        o = solver([weights, [1], [1]], links, cap)
        for i in obs:
            o.observe(0, i, partial[i])
        blank = scores([a or () for a in partial], weights)
        best = [[-sum(weights) * UNIT] * n for _ in obs]
        for extra_items in product(extra, repeat=len(unobs)):
            full = list(partial)
            for i, x in zip(unobs, extra_items, strict=True):
                full[i] = x
            y = scores(full, weights)
            for r, q in zip(best, obs, strict=True):
                for i, z in enumerate(y):
                    r[i] = max(r[i], z - y[q])
            stats["completions"] += 1
        for q, r in zip(obs, best, strict=True):
            z, a = o.bounds(0, q, True)
            _, b = o.bounds(0, q, False)
            check(z == blank and a == r and all(u <= v for u, v in zip(a, b, strict=True)))
            stats["comparisons"] += n
            stats["reduced"] += sum(u < v for u, v in zip(a, b, strict=True))
            wins = a.index(max(a)) == q
            stats["winners"] += int(wins)
            stats["strict"] += int(wins and b.index(max(b)) != q)
    return stats


def matrix(x):
    return [[bool(x & (1 << (2 * i + j))) for j in range(2)] for i in range(2)]


def completions(weights):
    # Cap one. Three atoms for completions (two old and one fresh) plus a blank.
    alphabet = sets(3, 1)
    values = []
    for w, s in zip(weights, scales(weights), strict=True):
        flat = [scores(a, w) for a in product(alphabet, repeat=2)]
        values.append(np.asarray(flat, dtype=np.int64).reshape(4, 4, 2) * s)
    # At the small masses used here even the three-width sum fits in one word.
    check(max(map(sum, weights)) <= 12)
    return {
        (i, j, k): values[0][:, :, i, None, None, None, None]
        + values[1][None, None, :, :, j, None, None]
        + values[2][None, None, None, None, :, :, k]
        for i, j, k in product(range(2), repeat=3)
    }


def all_paths(weights, materials, graphs):
    specs = []
    for p in product(range(-1, 3), repeat=6):
        incident = [(i // 2, i % 2, materials[t]) for i, t in enumerate(p) if t >= 0]
        index = tuple(v if v >= 0 else slice(None) for v in p)
        specs.append((incident, index, p))
    full = completions(weights)
    blank = (0,) * 6
    stats = dict(
        graphs=0,
        histories=0,
        completions=0,
        stops=0,
        early=0,
        unit=0,
        improved=0,
        undeliverable=0,
        ties=0,
    )
    for one, two in graphs:
        edges = matrix(one), matrix(two)
        menu = list(paths(edges))
        if not menu:
            continue
        stats["graphs"] += 1
        scores_all = np.stack([full[z] for z in menu], axis=0)
        wins = scores_all.argmax(0)
        check(wins[blank] == 0)
        for observed, idx, p in specs:
            s = solver(weights, edges, 1)
            for h, j, answer in observed:
                s.observe(h, j, answer)
            ok, a, due, r, gaps, _ = s.status(True)
            cheap, b, *_ = s.status(False)
            base = tuple(max(v, 0) for v in p)
            choice = int(wins[base])
            check(tuple(a) == menu[choice] and a == b)
            lookup = wins[idx]
            fixed = bool((lookup == choice).all())
            bought = all(p[2 * i + j] >= 0 for i, j in enumerate(a))
            check(any(due) == (not bought) and ok == (bought and fixed) and (not cheap or ok))
            stats["histories"] += 1
            stats["completions"] += int(lookup.size)
            stats["stops"] += int(ok)
            stats["early"] += int(ok and len(observed) < 6)
            stats["unit"] += int(cheap)
            stats["improved"] += int(ok and not cheap)
            stats["undeliverable"] += int(fixed and not bought)
            if bought and not ok:
                v = sum(z * t for z, t in zip(gaps, scales(weights), strict=True))
                check(v > 0 or (v == 0 and tuple(reversed(r)) < tuple(reversed(a))))
                stats["ties"] += int(v == 0)
    return stats


def commit(mode, name, rows):
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    path = Path(__file__).resolve().parents[1] / "results" / ("verbena_" + name + ".csv")
    raw = output.getvalue().encode()
    if mode == "export":
        path.write_bytes(raw)
    check(raw == path.read_bytes())


def run(mode):
    check(mode in ("export", "verify"))
    check_seals("VERBENA-PLAN", "VERBENA-CORE", "VERBENA-EXHAUST-CODE")
    rows = []
    for k, w in (("unit", [1, 1, 1, 1]), ("varied", [1, 2, 4, 6]), ("large", [109, 2, 1, 108])):
        for cap in (1, 2, 3):
            r = level_cases(w, cap)
            print(k, cap, r, flush=True)
            rows.append(dict(weights=k, cap=cap, **r))
    commit(mode, "bounds", rows)
    rows = []
    for key, weights in (("unit", [[1, 1]] * 3), ("varied", [[1, 3], [2, 1], [4, 2]])):
        r = all_paths(weights, sets(2, 1), product(range(16), repeat=2))
        print(key, r, flush=True)
        rows.append(dict(weights=key, **r))
    commit(mode, "paths", rows)


if __name__ == "__main__":
    run(*sys.argv[1:])
