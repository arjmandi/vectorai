"""Independent exact-order, finite-resolution and circuit comparisons."""

import gc
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

from src.native import extension
from src.scatter import inputs
from src.scatter_fit import initial
from src.scatter_policy import buy, prefix
from src.strips import solve
from src.strips_depth import TOL, integrate, logistic, magnitude, nodes
from src.strips_scale import LAWS, METHODS, SEED, SIZES, external, make, resolution
from src.vertex_study import verify

from .common import write


def measure(args, method):
    t = time.perf_counter_ns()
    if method == "circuit":
        root = solve(*args)
        p = root.prices
        info = root.info
    else:
        p, info = integrate(args, method)
    elapsed = time.perf_counter_ns() - t
    if not np.isfinite(p).all() or elapsed <= 0:
        raise ArithmeticError("Invalid measured answer")
    return p, info, elapsed


def every(args, rng, repeat, full):
    n = len(args[0])
    jobs = (*METHODS, "full") if full else METHODS
    for m in jobs:
        if m != "circuit":
            nodes(m, n)
    answers = {}
    clocks = {k: [] for k in jobs}
    for _ in range(repeat):
        for j in rng.permutation(len(jobs)):
            method = jobs[j]
            p, info, t = measure(args, method)
            if method in answers:
                np.testing.assert_array_equal(answers[method][0], p)
            else:
                answers[method] = (p, info)
            clocks[method].append(t)
    return answers, clocks


def assess(name, book, args, rng, bill=None):
    n = len(args[0])
    full = n <= 2048
    times = 3 if n <= 8192 else 1
    answers, clocks = every(args, rng, times, full)
    mag = magnitude(args)
    if book >= 0:
        reference = answers["full"][0]
        # Independent check of endpoint value using the original ascending sweep.
        from src.scatter import gradient

        v, _ = gradient(*(a[None] for a in args), np.array([0.0, 1.0]))
        delta = float(v[0, 1] - v[0, 0])
    else:
        start, end = external(args)
        delta = end - start
        if name == "symmetric":
            exact = 2 * (1 - 0.75**n) - (1 - 0.5**n)
            if abs(delta - exact) > 1e-12:
                raise ArithmeticError("Analytic reference failed")
            reference = np.full(n, exact / n)
        else:
            reference = answers["full" if full else "circuit"][0]
    if bill:
        allowed, price, credit = bill

        def purchase(y):
            return buy(np.maximum(y, 0.0)[None] / price, allowed, price, credit)

        control = purchase(reference)
    for k, (p, info) in answers.items():
        error = np.abs(p - reference)
        table = clocks[k]
        row = dict(
            problem=name,
            book=book,
            n=n,
            outcomes=args[2].shape[1],
            method=k,
            full=int(full),
            repeats=times,
            seconds=np.median(table) / 1e9,
            low=min(table) / 1e9,
            high=max(table) / 1e9,
            total=p.sum(),
            expected=delta,
            total_error=abs(p.sum() - delta),
            l1=error.sum(),
            maximum=error.max(),
            minimum=p.min(),
            excess=np.max(p - mag / 2),
            max_bound=mag.max() / 2,
            mean_scale=mag.mean(),
            total_scale=mag.sum(),
            fixed=int(args[-1].sum()),
            events=info["events"],
            nodes=info.get("nodes", 0),
            sorted=info.get("sorted", info["events"]),
            visits=info.get("visits", 0),
            cutoff=info.get("cutoff", 0.0),
            degree=info.get("degree", 0),
            tape=info.get("tape", 0),
            fft=info.get("fast", 0),
            terms=info.get("varying", 0),
        )
        if bill:
            picked = purchase(p)
            row.update(
                reference=int(control.sum()),
                bought=int(picked.sum()),
                shared=int((picked & control).sum()),
                same=int(np.array_equal(picked, control)),
                price=int(price[picked].sum()),
                credit=credit,
            )
        yield row


def books(rng):
    from src.role_grade import PRIMARY

    from .scatter_fit import restore
    from .scatter_panel import panels
    from .scatter_test import options, rebuild

    rules, _ = options()
    models = restore()
    for b, data, z, price in panels("test"):
        data0 = {k: v[:1] for k, v in data.items()}
        s, words = data0[PRIMARY], data0["words"]
        fee = price[:1]
        fixed = initial(s)
        _, dist = rebuild(data0, fee, np.where(fixed, z[:1], np.nan), models, rules["bins"])
        current = dist.revise(fixed, z[:1][fixed])
        args = tuple(t[0] for t in inputs(words, current, dist, fixed))
        credit = int(fee[prefix(s, 64) & ~fixed].sum()) // 2
        bill = ((~fixed) & (words <= 1024), fee, credit)
        yield from assess("book", b, args, rng, bill)
        print("book", b, flush=True)


def memory(rng):
    for j in rng.permutation(len(METHODS)):
        method = METHODS[j]
        raw = subprocess.check_output(
            [sys.executable, "-m", "experiments.strips_memory", method], text=True
        )
        detail = json.loads(raw)
        if detail["method"] != method or detail["n"] != max(SIZES):
            raise ValueError("Check memory sample")
        print("memory", method, detail["peak"], flush=True)
        yield detail


def run(tag):
    if tag not in ("pilot", "test"):
        raise ValueError("Check stage")
    for item in ("STRIPS", "STRIPS-CLOCK", "STRIPS-EXACT", "STRIPS-NATIVE", "STRIPS-MEASURE"):
        verify(item + ".sha256")
    if tag == "test":
        for env in [
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "OPENBLAS_NUM_THREADS",
        ]:
            if os.environ.get(env) != "1":
                raise ValueError("Require one numerical thread")
        verify("SCATTER-RESULTS.sha256")
        verify("SCATTER-MODELS.sha256")
        verify("SCATTER-FINAL.sha256")
    for ext in ("strips", "strips_depth", "scatter"):
        extension(ext)
    args = make("random", 99)
    for m in (*METHODS, "full"):
        measure(args, m)
    rng = np.random.default_rng(SEED)
    sample = logistic()
    scales = SIZES if tag == "test" else SIZES[:3]
    rows = []
    for n in scales:
        for name in LAWS:
            t = time.perf_counter()
            rows.extend(assess(name, -1, make(name, n), rng))
            print(name, n, round(time.perf_counter() - t, 4), flush=True)
            gc.collect()
    print("Sinc", len(sample.t), sample.bound, flush=True)
    if tag == "pilot":
        print("Circuit errors", max(v["maximum"] for v in rows if v["method"] == "circuit"))
        print("Sinc errors", max(v["maximum"] for v in rows if v["method"] == "fast_sinc"))
        return
    write("strips_scale", rows)
    write("strips_memory", list(memory(rng)))
    write("strips_books", list(books(rng)))
    path, accuracy = resolution()
    write("strips_boundary", path)
    write("strips_resolution", accuracy)
    write(
        "strips_hardware",
        [
            dict(
                arch=platform.machine(),
                os=platform.system(),
                python=platform.python_version(),
                numpy=np.__version__,
                threads=1,
                seed=SEED,
                step=sample.step,
                nodes=len(sample.t),
                d=sample.height,
                alias=sample.alias,
                tails=sample.tails,
                bound=sample.bound,
                cut=TOL,
            )
        ],
    )


if __name__ == "__main__":
    run(sys.argv[1])
