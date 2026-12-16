"""Price all addresses, including an independently checkable asymmetric example."""

import math
import sys
import time

import numpy as np

from src.native import extension
from src.scatter import gradient, inputs
from src.scatter_fit import initial
from src.scatter_policy import buy, prefix
from src.shore import TOL, integrate, rule
from src.strips_depth import integrate as previous
from src.strips_depth import nodes
from src.strips_scale import LAWS, external, make
from src.vertex_study import verify

from .common import write

METHODS = ("fast_five", "fast_sinc", "lattice", "packed", "stable")
SIZES = (512, 2048, 8192, 65536, 262144, 1048576)


def skew(n):
    v = np.tile([0.0, 1.0], (n, 1))
    p = np.tile([63 / 64, 1 / 64], (n, 1))
    return np.full(n, 0.5), np.full(n, 1 / 64), v, p, np.zeros(n, bool)


def case(name, n):
    args = skew(n) if name == "skew" else make(name, n)
    start, stop = external(args)
    delta = stop - start
    if name not in ("skew", "symmetric"):
        return args, delta, None
    alpha, scale = (0.5, 2.0) if name == "symmetric" else (1 / 64, 1.0)
    exact = scale * ((1 - (1 - 0.5 * alpha) ** n) - alpha * (1 - 0.5**n))
    if abs(delta - exact) > 1e-12:
        raise ArithmeticError("Endpoint check failed")
    return args, exact, np.full(n, exact / n)


def windows():
    from src.role_grade import PRIMARY

    from .scatter_fit import restore
    from .scatter_panel import panels
    from .scatter_test import options, rebuild

    for dep in ("SCATTER-MODELS", "SCATTER-FINAL", "SCATTER-RESULTS"):
        verify(dep + ".sha256")
    rules, _ = options()
    models = restore()
    for b, data, z, price in panels("test"):
        thin = {k: v[:1] for k, v in data.items()}
        s, words = thin[PRIMARY], thin["words"]
        fee = price[:1]
        fixed = initial(s)
        _, dist = rebuild(thin, fee, np.where(fixed, z[:1], np.nan), models, rules["bins"])
        current = dist.revise(fixed, z[:1][fixed])
        args = tuple(t[0] for t in inputs(words, current, dist, fixed))
        credit = int(fee[prefix(s, 64) & ~fixed].sum()) // 2
        bill = ((~fixed) & (words <= 1024), fee, credit)
        values, _ = gradient(*(a[None] for a in args), np.array([0.0, 1.0]))
        delta = float(values[0, 1] - values[0, 0])
        yield b, args, delta, bill


def measure(args, method, grids):
    start = time.perf_counter_ns()
    if method in grids:
        price, info = integrate(args, grids[method], method == "stable")
    else:
        price, info = previous(args, method)
    cost = (time.perf_counter_ns() - start) * 1e-9
    return price, info, cost


def assess(name, b, args, target, reference, rng, bill=None):
    n = len(args[0])
    methods = (*METHODS, "full") if n <= 2048 else METHODS
    grids = {k: rule(n, packed=(k != "lattice")) for k in ("packed", "stable", "lattice")}
    cycles = 3 if n <= 8192 else 1
    data = {}
    elapsed = {k: [] for k in methods}
    for key in methods:
        if key not in grids:
            nodes(key, n)
    for _ in range(cycles):
        for j in rng.permutation(len(methods)):
            k = methods[j]
            price, info, cost = measure(args, k, grids)
            if k in data and not np.array_equal(price, data[k][0]):
                raise ArithmeticError("Serving values changed")
            if not np.all(np.isfinite(price)) or cost <= 0:
                raise ArithmeticError("Invalid service results")
            elapsed[k].append(cost)
            data[k] = (price, info)
    if reference is not None:
        kind = "analytic"
    elif "full" in methods:
        kind = "gauss"
        reference = data["full"][0]
    else:
        kind = "lattice"
        reference = data["lattice"][0]
    if bill:
        allowed, fee, credit = bill

        def choose(p):
            return buy(np.maximum(p, 0.0)[None] / fee, allowed, fee, credit)

        base = choose(reference)
    height = max(float(args[1].max()), float(args[2].max()))
    for k in methods:
        price, info = data[k]
        entry = np.abs(price - reference)
        discrepancy = abs(math.fsum(price) - target)
        row = dict(
            problem=name,
            book=b,
            n=n,
            method=k,
            reference=kind,
            target=target,
            total=math.fsum(price),
            gap=discrepancy,
            height=height,
            tol=height * TOL,
            l1=math.fsum(entry),
            maximum=entry.max(),
            minimum=price.min(),
            packed_gap=float(np.sum(abs(price - data["packed"][0]))),
            stable_gap=float(np.sum(abs(price - data["stable"][0]))),
            nodes=info["nodes"],
            events=info["events"],
            sorted=info["sorted"],
            visits=info["visits"],
            cutoff=info["cutoff"],
            trials=cycles,
            seconds=np.median(elapsed[k]),
            fast=min(elapsed[k]),
            slow=max(elapsed[k]),
        )
        if bill:
            pick = choose(price)
            row.update(
                oracle=int(base.sum()),
                chosen=int(pick.sum()),
                same=int(np.array_equal(pick, base)),
                shared=int((pick & base).sum()),
                cost=int(fee[pick].sum()),
                credit=credit,
            )
        yield row


def main(stage):
    if stage not in ("pilot", "test"):
        raise ValueError("Check stage")
    for item in ("shore", "strips_depth", "scatter"):
        extension(item)
    rng = np.random.default_rng(12503)
    short = make("random", 99)
    for m in (*METHODS, "full"):
        measure(short, m, {k: rule(99) for k in ("lattice", "stable", "packed")})
    data = []
    for n in SIZES if stage == "test" else SIZES[:3]:
        for key in (*LAWS, "skew"):
            args, target, exact = case(key, n)
            results = list(assess(key, -1, args, target, exact, rng))
            print(n, key, *[f"{a['gap']:.3g}" for a in results], flush=True)
            data.extend(results)
    if stage == "test":
        write("shore_vectors", data)
        rows = []
        for b, args, target, bill in windows():
            rows.extend(assess("book", b, args, target, None, rng, bill))
            print("book", b, flush=True)
        if len(rows) != 20 * (len(METHODS) + 1):
            raise ValueError("Missing edition")
        write("shore_books", rows)


if __name__ == "__main__":
    main(sys.argv[1])
