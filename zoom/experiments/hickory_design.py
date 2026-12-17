"""Numerical resolution, stress tests and unlabeled article menus."""

import math
import sys
import time

import numpy as np

from src.hickory import Design, Law, count

from .common import write

STEPS = (0, 1, 2, 4, 8, 16)


def support(n, k, seed):
    """Irregular synthetic choices with two guaranteed links in each direction."""
    if k < 4 or n < 2:
        raise ValueError("Check synthetic dimensions")
    rng = np.random.default_rng(seed)
    q = np.arange(k)
    steps = []
    for _ in range(n - 1):
        g = rng.random((k, k)) < np.linspace(0.1, 5.0, k)[:, None] / k
        g[q, q] = True
        g[q, (q + 1) % k] = True
        steps.append(g[rng.permutation(k)][:, rng.permutation(k)])
    return tuple(steps)


def study(links, part, i, ident, paths):
    size = sum(g.size for g in links)
    n = len(links) + 1
    v = links[0].shape[0] + sum(g.shape[1] for g in links)
    before = time.perf_counter()
    first = Law.create(links)
    design = Design.on(first)
    wall = time.perf_counter() - before
    population = sum(g.size for g in first.pair)
    active = sum(np.count_nonzero(g) for g in first.pair)
    live = sum(np.count_nonzero(m) for m in first.marginal)
    start = time.perf_counter()
    for j, _law, info in design.trace(first, STEPS[-1]):
        if not j:
            baseline = info.logdet
        if j in STEPS:
            elapsed = time.perf_counter() - start
            yield dict(
                part=part,
                index=i,
                id=ident,
                levels=n,
                vertices=v,
                live=live,
                paths=paths,
                log10=math.log10(paths),
                slots=size,
                active=active,
                pair_bytes=population * 8,
                rank=info.rank,
                iteration=j,
                logdet=info.logdet,
                gain=(info.logdet - baseline) / info.rank,
                peak=info.peak,
                relative=info.relative,
                efficiency=1 / info.relative,
                trace_error=abs(info.mean / info.rank - 1),
                setup=wall,
                elapsed=elapsed,
            )
            start = time.perf_counter() - elapsed


def scale():
    sizes = [
        (3, 8),
        (3, 32),
        (3, 128),
        (3, 256),
        (3, 512),
        (8, 32),
        (16, 32),
        (32, 32),
        (64, 32),
        (128, 32),
        (256, 32),
        (512, 32),
        (1024, 32),
        (2048, 32),
    ]
    rows = []
    for i, (n, k) in enumerate(sizes):
        links = support(n, k, 20261217 + i)
        total = count(links)
        rows.extend(study(links, "synthetic", i, f"{n}x{k}", total))
        print(n, k, math.log10(total), rows[-1]["relative"], rows[-1]["elapsed"], flush=True)
    if max(r["log10"] for r in rows) < 100.0:
        raise ArithmeticError("Insufficient design scale")
    write("hickory_scale", rows)


def menus():
    from .edit_build import available
    from .edit_data import FIT
    from .ladder_data import VALID

    elements = []
    summary = []
    for label, parts, length in [("fit", FIT, 1263), ("valid", VALID, 384)]:
        numbers = []
        for j, row in enumerate(available(parts)):
            links = (row.paths.left, row.paths.right)
            group = list(study(links, row.part, row.i, row.identifier, row.paths.count))
            elements.extend(group)
            numbers.append([r["relative"] for r in group])
            if j % 150 == 0:
                print(label, j, group[0]["relative"], group[-1]["relative"], flush=True)
        a = np.array(numbers)
        if a.shape != (length, len(STEPS)):
            raise ArithmeticError("Missing or repeated article")
        for i, k in enumerate(STEPS):
            r = a[:, i]
            fold = a[:, 0] / r
            summary.append(
                dict(
                    group=label,
                    n=length,
                    iteration=k,
                    median=np.median(r),
                    p10=np.quantile(r, 0.1),
                    p90=np.quantile(r, 0.9),
                    worst=r.max(),
                    max_eff_loss=1 - 1 / r.max(),
                    median_fold=np.median(fold),
                    ratio_medians=np.median(a[:, 0]) / np.median(r),
                    passed=np.sum(r < 1.10),
                    improved=np.sum(fold > 1 + 1e-8),
                    doubled=np.sum(fold >= 2.0),
                )
            )
        print(summary[-1], flush=True)
    write("hickory_design", elements)
    write("hickory_design_summary", summary)


if __name__ == "__main__":
    {"scale": scale, "menus": menus}[sys.argv[1]]()
